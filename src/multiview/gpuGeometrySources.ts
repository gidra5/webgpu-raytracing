import structs from '../shaders/structs';
import coordinates from '../shaders/multiviewCoordinates';
import { createBufferPages, clearPages, type BufferPages } from './pages';
import type { CacheLayout } from './projection';

/** Geometry discoveries outlive lighting retention. Hash keys are oriented
 * plane + instance/triangle + the complete layer-cell path, not sample IDs.
 * New hash entries initially reference immutable input observations. A later
 * pass writes source payloads, then publishes their allocated slots. No reader
 * can see a half-written source, and overflow leaves pending inputs intact.
 */
export function createGpuGeometrySources(
  device: GPUDevice,
  layout: CacheLayout,
  capacity: number,
  input: {
    samples: BufferPages;
    work: BufferPages;
    sampleCapacity: number;
    exportCapacity: number;
    geometryCapacity: number;
    parameters: GPUBuffer;
    world: GPUBuffer;
    inverse: GPUBuffer;
    faces: GPUBuffer;
    models: GPUBuffer;
    sampleBankWords?: number;
  },
  options: { tag?: (buffer: GPUBuffer) => GPUBuffer } = {}
) {
  const candidates =
      input.geometryCapacity +
      3 * (input.sampleCapacity + input.exportCapacity),
    hashSize = 2 * (capacity + candidates) + 1;
  if (
    !Number.isSafeInteger(capacity) ||
    capacity < 1 ||
    candidates >= 0x80000000 ||
    16 + capacity * 32 > device.limits.maxStorageBufferBindingSize ||
    candidates * 4 > device.limits.maxStorageBufferBindingSize
  )
    throw Error(
      'Geometry discovery reservation exceeds GPU addressing/storage limits'
    );
  const first = Array.from(
    { length: 30 },
    (_, i) =>
      layout.layers.find((d) => d.view * 5 + d.plane === i && d.layer === 0)
        ?.index ?? 0xffffffff
  );
  const made: GPUBuffer[] = [];
  const make = (words: number, label: string, usage: number) => {
    const b = device.createBuffer({
      label,
      size: Math.max(16, words * 4),
      usage,
    });
    made.push(b);
    return options.tag?.(b) ?? b;
  };
  let buffer: GPUBuffer,
    mapping: GPUBuffer,
    hash: BufferPages,
    group: GPUBindGroup,
    pipelines: Record<
      'existing' | 'propose' | 'materialize' | 'publish',
      GPUComputePipeline
    >;
  const width = device.limits.maxComputeWorkgroupsPerDimension;
  try {
    buffer = make(
      4 + capacity * 8,
      'Known geometry discoveries',
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    );
    mapping = make(
      candidates,
      'Pending geometry source slots',
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    );
    hash = createBufferPages(
      hashSize,
      Math.min(
        device.limits.maxStorageBufferBindingSize,
        device.limits.maxBufferSize
      ),
      'Geometry discovery keys',
      GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
      make
    );
    const code = /*wgsl*/ `
      ${structs}
      struct Words{v:array<u32>}struct AtomicWords{v:array<atomic<u32>>}
      struct MVParameters{c:array<vec4u,16>,views:array<vec4f,24>,datasets:array<vec4u,1920>}
      struct Discovery{p:vec3f,face:u32,object:u32,view:u32,plane:u32,valid:bool}
      @group(0) @binding(0) var<storage,read> samples:Words;
      @group(0) @binding(1) var<storage,read> samples1:Words;
      @group(0) @binding(2) var<storage,read> work:Words;
      @group(0) @binding(3) var<storage,read> work1:Words;
      @group(0) @binding(4) var<storage,read_write> sources:AtomicWords;
      @group(0) @binding(5) var<storage,read_write> hash:AtomicWords;
      @group(0) @binding(6) var<storage,read_write> hash1:AtomicWords;
      @group(0) @binding(7) var<storage,read_write> mapping:Words;
      @group(0) @binding(8) var<storage,read> faces:array<Face>;
      @group(0) @binding(9) var<storage,read> models:array<Model>;
      @group(0) @binding(10) var<uniform> mvParameters:MVParameters;
      @group(0) @binding(11) var<uniform> viewMatrix:mat4x4f;
      @group(0) @binding(12) var<uniform> viewInvMatrix:mat4x4f;
      ${coordinates}
      const FIRST=array<u32,30>(${first.map((v) => v + 'u').join(',')});
      fn sampleWord(i:u32)->u32{let at=i+${input.sampleBankWords === undefined ? '0u' : `workWord(6u)*${input.sampleBankWords}u`};if at<${input.samples.pageWords}u{return samples.v[at];}return samples1.v[at-${input.samples.pageWords}u];}
      fn workWord(i:u32)->u32{if i<${input.work.pageWords}u{return work.v[i];}return work1.v[i-${input.work.pageWords}u];}
      fn hashWord(i:u32)->u32{if i<${hash.pageWords}u{return atomicLoad(&hash.v[i]);}return atomicLoad(&hash1.v[i-${hash.pageWords}u]);}
      fn minimize(i:u32,value:u32){if i<${hash.pageWords}u{atomicMin(&hash.v[i],value);}else{atomicMin(&hash1.v[i-${hash.pageWords}u],value);}}
      fn claim(i:u32,value:u32)->vec2u{if i<${hash.pageWords}u{let r=atomicCompareExchangeWeak(&hash.v[i],0u,value);return vec2u(r.old_value,u32(r.exchanged));}let r=atomicCompareExchangeWeak(&hash1.v[i-${hash.pageWords}u],0u,value);return vec2u(r.old_value,u32(r.exchanged));}
      fn publishWord(i:u32,value:u32){if i<${hash.pageWords}u{atomicStore(&hash.v[i],value);}else{atomicStore(&hash1.v[i-${hash.pageWords}u],value);}}
      fn mix(h:u32,v:u32)->u32{var x=v;x=(x^(x>>16u))*2246822519u;x=(x^(x>>13u))*3266489917u;return (h^(x^(x>>16u)))*16777619u;}
      fn validSurface(face:u32,object:u32)->bool{if object>=arrayLength(&models)||face>=arrayLength(&faces){return false;}let range=models[object].faces;return face>=range.offset&&face<range.offset+range.count;}
      fn candidateCount()->u32{return min(workWord(mvParameters.c[8].x),${input.geometryCapacity}u)+3u*(min(sampleWord(0u),${input.sampleCapacity}u)+min(workWord(mvParameters.c[7].x),${input.exportCapacity}u));}
      fn candidate(i:u32)->Discovery{
        var result:Discovery;let geometry=min(workWord(mvParameters.c[8].x),${input.geometryCapacity}u);
        if i<geometry{let at=mvParameters.c[8].y+i*10u;let dataset=workWord(at);if dataset>=mvParameters.c[4].x{return result;}let d=mvParameters.datasets[dataset*4u];result.p=bitcast<vec3f>(vec3u(workWord(at+2u),workWord(at+3u),workWord(at+4u)));result.face=workWord(at+8u);result.object=workWord(at+9u);result.view=d.x;result.plane=d.y;}
        else{
          let index=(i-geometry)/3u;let axis=(i-geometry)%3u;let count=min(sampleWord(0u),${input.sampleCapacity}u);
          if index<count{if ${input.sampleBankWords === undefined ? 'sampleWord(mvParameters.c[12].z+index)==0u||' : ''}sampleWord(mvParameters.c[1].z+index)==0u{return result;}let at=mvParameters.c[1].x+index*3u;result.p=bitcast<vec3f>(vec3u(sampleWord(at),sampleWord(at+1u),sampleWord(at+2u)));result.face=sampleWord(mvParameters.c[1].y+index*2u);let object=sampleWord(mvParameters.c[1].y+index*2u+1u);result.object=select(object&0x7fffffffu,object,object==0xffffffffu);}
          else{let at=mvParameters.c[7].y+(index-count)*mvParameters.c[7].w+1u;result.p=bitcast<vec3f>(vec3u(workWord(at),workWord(at+1u),workWord(at+2u)));result.face=workWord(at+3u);let object=workWord(at+7u);result.object=select(object&0x7fffffffu,object,object==0xffffffffu);}
          if !validSurface(result.face,result.object){return result;}
          let camera=mvCamera(result.p,1);result.view=mvViewOwner(camera);let local=mvView(camera,result.view);result.plane=select(select(select(4u,3u,local.x>=0.0),select(2u,1u,local.y>=0.0),axis==1u),0u,axis==0u);
          let normal=normalize(transpose(mat3x3f(models[result.object].inverseWorld[0].xyz,models[result.object].inverseWorld[1].xyz,models[result.object].inverseWorld[2].xyz))*faces[result.face].plane);
          let n=mvView(mvCamera(normal,0),result.view);let direction=vec3f(local.xy/local.z,1);let bounds=mvParameters.views[result.view*4u];let map=mvParameters.views[result.view*4u+1u];let axes=mvParameters.views[result.view*4u+2u];
          var score=select(select(abs(n.x),abs(n.y),axis==1u),abs(dot(n,direction))/length(direction),axis==0u);
          if mvParameters.c[12].x==0u{score=select(select(abs(local.z*n.x)*2.0*bounds.x/axes.x,abs(local.z*n.y)*2.0*bounds.y/axes.y,axis==1u),abs(dot(n,direction)*(map.x+local.z)*map.y)/axes.z,axis==0u);}
          if !(score>1e-12){return result;}
        }
        if !validSurface(result.face,result.object)||!all(abs(result.p)<vec3f(3.402823e38)){return result;}
        let camera=mvCamera(result.p,1);let local=mvView(camera,result.view);let bounds=mvParameters.views[result.view*4u];let first=FIRST[result.view*5u+result.plane];
        if first==0xffffffffu||mvViewOwner(camera)!=result.view||local.z<bounds.z||local.z>bounds.w{return result;}
        let q=mvPlaneCoordinates(local,result.view,result.plane);let d=mvParameters.datasets[first*4u];let e=mvParameters.datasets[first*4u+1u];if any(mvCell(q,d,e)<vec2i(0)){return result;}
        result.valid=true;return result;
      }
      fn stored(i:u32)->Discovery{let at=4u+i*8u;return Discovery(bitcast<vec3f>(vec3u(atomicLoad(&sources.v[at]),atomicLoad(&sources.v[at+1u]),atomicLoad(&sources.v[at+2u]))),atomicLoad(&sources.v[at+3u]),atomicLoad(&sources.v[at+4u]),atomicLoad(&sources.v[at+5u]),atomicLoad(&sources.v[at+6u]),true);}
      fn entry(value:u32)->Discovery{if (value&0x80000000u)!=0u{return candidate(value&0x7fffffffu);}return stored(value-1u);}
      fn hashKey(value:Discovery)->u32{
        let local=mvView(mvCamera(value.p,1),value.view);let q=mvPlaneCoordinates(local,value.view,value.plane);var h=mix(mix(mix(2166136261u,value.object),value.face),value.view*5u+value.plane);
        for(var dataset=FIRST[value.view*5u+value.plane];dataset<mvParameters.c[4].x;dataset++){let d=mvParameters.datasets[dataset*4u];if d.x!=value.view||d.y!=value.plane{break;}let xy=mvCell(q,d,mvParameters.datasets[dataset*4u+1u]);h=mix(mix(h,bitcast<u32>(xy.x)),bitcast<u32>(xy.y));}return h;
      }
      fn same(a:Discovery,b:Discovery)->bool{
        if a.object!=b.object||a.face!=b.face||a.view!=b.view||a.plane!=b.plane{return false;}
        let q=mvPlaneCoordinates(mvView(mvCamera(a.p,1),a.view),a.view,a.plane);let r=mvPlaneCoordinates(mvView(mvCamera(b.p,1),b.view),b.view,b.plane);
        for(var dataset=FIRST[a.view*5u+a.plane];dataset<mvParameters.c[4].x;dataset++){let d=mvParameters.datasets[dataset*4u];if d.x!=a.view||d.y!=a.plane{break;}let e=mvParameters.datasets[dataset*4u+1u];if any(mvCell(q,d,e)!=mvCell(r,d,e)){return false;}}return true;
      }
      fn insert(value:Discovery,reference:u32){var cell=hashKey(value)%${hashSize}u;for(var probes=0u;probes<${hashSize}u;){var old=hashWord(cell);if old==0u{let result=claim(cell,reference);if result.y!=0u{return;}old=result.x;if old==0u{continue;}}if same(value,entry(old)){minimize(cell,reference);return;}cell=(cell+1u)%${hashSize}u;probes++;}atomicAdd(&sources.v[1],1u);}
      fn find(value:Discovery)->u32{var cell=hashKey(value)%${hashSize}u;for(var probes=0u;probes<${hashSize}u;probes++){let old=hashWord(cell);if old==0u||same(value,entry(old)){return cell;}cell=(cell+1u)%${hashSize}u;}return 0xffffffffu;}
      fn invocation(id:vec3u)->u32{return id.x+id.y*${width}u*64u;}
      @compute @workgroup_size(64) fn existing(@builtin(global_invocation_id) id:vec3u){let i=invocation(id);if i>=min(atomicLoad(&sources.v[0]),${capacity}u){return;}insert(stored(i),i+1u);}
      @compute @workgroup_size(64) fn propose(@builtin(global_invocation_id) id:vec3u){let i=invocation(id);if i>=candidateCount(){return;}mapping.v[i]=0u;let value=candidate(i);if value.valid{insert(value,i|0x80000000u);}}
      @compute @workgroup_size(64) fn materialize(@builtin(global_invocation_id) id:vec3u){let i=invocation(id);if i>=candidateCount(){return;}let value=candidate(i);if !value.valid{return;}let cell=find(value);if cell==0xffffffffu||hashWord(cell)!=(i|0x80000000u){return;}
        var count=atomicLoad(&sources.v[0]);var slot=0xffffffffu;loop{if count>=${capacity}u{atomicAdd(&sources.v[1],1u);return;}let result=atomicCompareExchangeWeak(&sources.v[0],count,count+1u);if result.exchanged{slot=count;break;}count=result.old_value;}
        let at=4u+slot*8u;atomicStore(&sources.v[at],bitcast<u32>(value.p.x));atomicStore(&sources.v[at+1u],bitcast<u32>(value.p.y));atomicStore(&sources.v[at+2u],bitcast<u32>(value.p.z));atomicStore(&sources.v[at+3u],value.face);atomicStore(&sources.v[at+4u],value.object);atomicStore(&sources.v[at+5u],value.view);atomicStore(&sources.v[at+6u],value.plane);mapping.v[i]=slot+1u;
      }
      @compute @workgroup_size(64) fn publish(@builtin(global_invocation_id) id:vec3u){let i=invocation(id);if i>=candidateCount()||mapping.v[i]==0u{return;}let value=candidate(i);let cell=find(value);if cell!=0xffffffffu{publishWord(cell,mapping.v[i]);}}
    `;
    const binding = device.createBindGroupLayout({
      entries: Array.from({ length: 13 }, (_, binding) => ({
        binding,
        visibility: GPUShaderStage.COMPUTE,
        buffer:
          binding >= 10
            ? { type: 'uniform' }
            : {
                type:
                  binding >= 4 && binding <= 7
                    ? 'storage'
                    : 'read-only-storage',
              },
      })),
    });
    const pipelineLayout = device.createPipelineLayout({
        bindGroupLayouts: [binding],
      }),
      module = device.createShaderModule({
        label: 'Geometry source registry',
        code,
      });
    pipelines = Object.fromEntries(
      ['existing', 'propose', 'materialize', 'publish'].map((entry) => [
        entry,
        device.createComputePipeline({
          label: 'Geometry sources ' + entry,
          layout: pipelineLayout,
          compute: { module, entryPoint: entry },
        }),
      ])
    ) as typeof pipelines;
    group = device.createBindGroup({
      layout: binding,
      entries: [
        ...input.samples.buffers,
        ...input.work.buffers,
        buffer,
        ...hash.buffers,
        mapping,
        input.faces,
        input.models,
        input.parameters,
        input.world,
        input.inverse,
      ].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  } catch (error) {
    made.forEach((b) => b.destroy());
    throw error;
  }
  let disposed = false;
  return {
    buffer,
    hash,
    capacity,
    encode(encoder: GPUCommandEncoder, { reset = false, rehash = false } = {}) {
      if (disposed) throw Error('Geometry source registry is disposed');
      encoder.clearBuffer(buffer, 4, 4);
      if (reset) encoder.clearBuffer(buffer, 0, 16);
      if (reset || rehash) clearPages(encoder, hash, 0, hash.size);
      for (const [entry, count] of [
        ...(rehash && !reset ? [['existing', capacity] as const] : []),
        ['propose', candidates],
        ['materialize', candidates],
        ['publish', candidates],
      ] as const) {
        const groups = Math.ceil(count / 64),
          y = Math.ceil(groups / width);
        if (y > width)
          throw Error('Geometry discovery dispatch exceeds device limits');
        const pass = encoder.beginComputePass({
          label: 'Geometry sources ' + entry,
        });
        pass.setPipeline(pipelines[entry]);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.min(groups, width), y);
        pass.end();
      }
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      made.forEach((b) => b.destroy());
    },
  };
}
