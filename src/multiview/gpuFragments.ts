import structs from '../shaders/structs';
import coordinates from '../shaders/multiviewCoordinates';
import footprint from '../shaders/multiviewFootprint';
import { createBufferPages, clearPages, type BufferPages } from './pages';
import { createGpuOrder } from './gpuOrder';
import { createGpuBucketWorklist } from './gpuWorklist';
import { createGpuBucketSelection } from './gpuSelection';
import type { CacheLayout } from './projection';

/** Geometry-only staging. Sources are immutable GPU records: count+three
 * reserved words, then (position.xyz,face,object,view,plane,pad). They include
 * explicit plane-ray hits and known sample fragments, never lighting work.
 * Dense cell scratch is compacted into the persistent sparse map by the owner.
 */
export function createGpuFragmentBuilder(
  device: GPUDevice,
  layout: CacheLayout,
  sources: GPUBuffer,
  sourceCapacity: number,
  faces: GPUBuffer,
  models: GPUBuffer,
  world: GPUBuffer,
  inverse: GPUBuffer,
  options: {
    tolerance?: number;
    pageLimit?: number;
    tag?: (buffer: GPUBuffer) => GPUBuffer;
  } = {}
) {
  const parameterBytes = 256 + 384 + 480 * 64;
  if (
    device.limits.maxStorageBuffersPerShaderStage < 13 ||
    device.limits.maxUniformBufferBindingSize < parameterBytes
  )
    throw Error(
      'GPU fragment building requires 13 storage bindings and a 31 KiB uniform binding'
    );
  if (
    !Number.isSafeInteger(sourceCapacity) ||
    sourceCapacity < 1 ||
    sources.size < 16 + sourceCapacity * 32 ||
    16 + sourceCapacity * 32 > device.limits.maxStorageBufferBindingSize
  )
    throw Error('Invalid GPU geometry source reservation');
  const starts: number[] = [];
  let cellsCount = 0;
  for (const d of layout.layers) {
    starts.push(cellsCount);
    cellsCount += d.width * d.height;
  }
  if (!cellsCount) throw Error('Enable at least one cache plane');
  const levels = Math.max(...layout.layers.map((d) => d.layer)) + 1;
  const floor = 8 + cellsCount * 4,
    words = floor + cellsCount,
    width = device.limits.maxComputeWorkgroupsPerDimension;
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
  let cells: BufferPages,
    keys: GPUBuffer,
    assignments: GPUBuffer,
    parameters: GPUBuffer,
    passes: GPUBuffer;
  let order: ReturnType<typeof createGpuOrder> | undefined,
    work: ReturnType<typeof createGpuBucketWorklist> | undefined,
    selection: ReturnType<typeof createGpuBucketSelection> | undefined;
  let pipelines: Record<
      'floorCells' | 'candidates' | 'assign' | 'resolve',
      GPUComputePipeline
    >,
    group: GPUBindGroup;
  try {
    const limit = Math.min(
      device.limits.maxBufferSize,
      device.limits.maxStorageBufferBindingSize,
      options.pageLimit ?? Infinity
    );
    cells = createBufferPages(
      words,
      limit,
      'Proposed geometry cells',
      GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
      make
    );
    keys = make(
      4 + sourceCapacity * 6,
      'Geometry candidate keys',
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    );
    assignments = make(
      4 + sourceCapacity,
      'Geometry candidate cells',
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    );
    parameters = make(
      parameterBytes / 4,
      'Geometry map descriptors',
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    );
    passes = make(
      levels * 64,
      'Geometry layer passes',
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    );
    const cfg = new Uint32Array(parameterBytes / 4),
      f = new Float32Array(cfg.buffer);
    cfg[16] = layout.layers.length;
    f.set([layout.a, layout.b, layout.near, layout.far], 44);
    f[54] = options.tolerance ?? 1e-3;
    for (const v of layout.views)
      f.set(
        [
          v.halfU,
          v.halfV,
          v.near,
          v.far,
          v.b,
          v.logRange,
          v.scale,
          0,
          v.axes.u,
          v.axes.v,
          v.axes.w,
          0,
          0,
          0,
          0,
          0,
        ],
        64 + v.id * 16
      );
    for (const d of layout.layers) {
      const previous = d.layer ? d.index - 1 : 0xffffffff;
      cfg.set(
        [
          d.view,
          d.plane,
          d.layer,
          d.width,
          d.height,
          d.capacity,
          0,
          0,
          0,
          0,
          0,
          0,
          starts[d.index],
          previous,
          0,
          0,
        ],
        160 + d.index * 16
      );
    }
    const passData = new Uint32Array(levels * 64);
    for (let level = 0; level < levels; level++) passData[level * 64] = level;
    device.queue.writeBuffer(parameters, 0, cfg);
    device.queue.writeBuffer(passes, 0, passData);
    order = createGpuOrder(device, sourceCapacity, 6, { tag: options.tag });
    work = createGpuBucketWorklist(device, cellsCount, sourceCapacity, {
      tag: options.tag,
    });
    selection = createGpuBucketSelection(device, work, {
      tag: options.tag,
      constantLimit: 1,
    });
    const code = /*wgsl*/ `
      ${structs}
      struct AtomicWords{v:array<atomic<u32>>}struct Words{v:array<u32>}
      struct MVParameters{c:array<vec4u,16>,views:array<vec4f,24>,datasets:array<vec4u,1920>}
      struct Pass{layer:u32,pad0:u32,pad1:u32,pad2:u32}
      @group(0) @binding(0) var<storage,read_write> cells:AtomicWords;
      @group(0) @binding(1) var<storage,read_write> cells1:AtomicWords;
      @group(0) @binding(2) var<storage,read> sources:Words;
      @group(0) @binding(3) var<storage,read_write> keys:Words;
      @group(0) @binding(4) var<storage,read_write> assignments:Words;
      @group(0) @binding(5) var<storage,read> ordered:Words;
      @group(0) @binding(6) var<storage,read> ordered1:Words;
      @group(0) @binding(7) var<storage,read> work:Words;
      @group(0) @binding(8) var<storage,read> work1:Words;
      @group(0) @binding(9) var<storage,read> selected:Words;
      @group(0) @binding(10) var<storage,read> selected1:Words;
      @group(0) @binding(11) var<storage,read> faces:array<Face>;
      @group(0) @binding(12) var<storage,read> models:array<Model>;
      @group(0) @binding(13) var<uniform> mvParameters:MVParameters;
      @group(0) @binding(14) var<uniform> viewMatrix:mat4x4f;
      @group(0) @binding(15) var<uniform> viewInvMatrix:mat4x4f;
      @group(0) @binding(16) var<uniform> layerPass:Pass;
      ${coordinates}${footprint}
      const FIRST=array<u32,30>(${first.map((v) => v + 'u').join(',')});
      fn load(i:u32)->u32{if i<${cells.pageWords}u{return atomicLoad(&cells.v[i]);}return atomicLoad(&cells1.v[i-${cells.pageWords}u]);}
      fn store(i:u32,x:u32){if i<${cells.pageWords}u{atomicStore(&cells.v[i],x);}else{atomicStore(&cells1.v[i-${cells.pageWords}u],x);}}
      fn sorted(i:u32)->u32{if i<${order.pages.pageWords}u{return ordered.v[i];}return ordered1.v[i-${order.pages.pageWords}u];}
      fn workWord(i:u32)->u32{if i<${work.pages.pageWords}u{return work.v[i];}return work1.v[i-${work.pages.pageWords}u];}
      fn chosen(i:u32)->u32{if i<${selection.pages.pageWords}u{return selected.v[i];}return selected1.v[i-${selection.pages.pageWords}u];}
      fn invocation(id:vec3u)->u32{return id.x+id.y*${width}u*64u;}
      fn datasetForCell(cell:u32)->u32{var low=0u;var high=mvParameters.c[4].x;while low<high{let mid=(low+high)/2u;let d=mvParameters.datasets[mid*4u];let e=mvParameters.datasets[mid*4u+1u];let first=mvParameters.datasets[mid*4u+3u].x;if first+d.w*e.x<=cell{low=mid+1u;}else{high=mid;}}return low;}
      fn point(i:u32)->vec3f{let at=4u+i*8u;return bitcast<vec3f>(vec3u(sources.v[at],sources.v[at+1u],sources.v[at+2u]));}
      fn triangle(i:u32)->array<vec3f,3>{let at=4u+i*8u;let face=faces[sources.v[at+3u]];let matrix=models[sources.v[at+4u]].world;return array<vec3f,3>((matrix*vec4f(face.p0,1)).xyz,(matrix*vec4f(face.p0+face.e1,1)).xyz,(matrix*vec4f(face.p0+face.e2,1)).xyz);}
      fn validSurface(i:u32)->bool{let at=4u+i*8u;let object=sources.v[at+4u];let face=sources.v[at+3u];if object>=arrayLength(&models)||face>=arrayLength(&faces){return false;}let range=models[object].faces;return face>=range.offset&&face<range.offset+range.count;}
      @compute @workgroup_size(64) fn floorCells(@builtin(global_invocation_id) id:vec3u){
        let cell=invocation(id);if cell>=${cellsCount}u{return;}let dataset=datasetForCell(cell);let d=mvParameters.datasets[dataset*4u];let e=mvParameters.datasets[dataset*4u+1u];let extra=mvParameters.datasets[dataset*4u+3u];if d.z!=layerPass.layer{return;}
        let xy=vec2u((cell-extra.x)%d.w,(cell-extra.x)/d.w);var maximum=0.0;
        if layerPass.layer>0u{let p=mvParameters.datasets[extra.y*4u];let q=mvParameters.datasets[extra.y*4u+1u];let first=mvParameters.datasets[extra.y*4u+3u].x;
          let low=xy*vec2u(p.w,q.x)/vec2u(d.w,e.x);let high=((xy+vec2u(1))*vec2u(p.w,q.x)+vec2u(d.w,e.x)-vec2u(1))/vec2u(d.w,e.x);
          for(var y=low.y;y<high.y;y++){for(var x=low.x;x<high.x;x++){maximum=max(maximum,bitcast<f32>(load(${floor}u+first+x+y*p.w)));}}
        }
        store(${floor}u+cell,bitcast<u32>(maximum));store(8u+cell*4u+1u,0xffffffffu);
      }
      @compute @workgroup_size(64) fn candidates(@builtin(global_invocation_id) id:vec3u){
        let i=invocation(id);if i==0u{keys.v[0]=sources.v[0];if sources.v[0]>${sourceCapacity}u{atomicOr(&cells.v[0],1u);}}
        if i>=min(sources.v[0],${sourceCapacity}u){return;}let row=4u+i*6u;keys.v[row]=1u;for(var k=1u;k<6u;k++){keys.v[row+k]=0xffffffffu;}
        let at=4u+i*8u;let view=sources.v[at+5u];let plane=sources.v[at+6u];if view>=6u||plane>=5u||!validSurface(i){return;}
        let first=FIRST[view*5u+plane];if first==0xffffffffu{return;}let dataset=first+layerPass.layer;if dataset>=mvParameters.c[4].x{return;}
        let d=mvParameters.datasets[dataset*4u];let e=mvParameters.datasets[dataset*4u+1u];if d.x!=view||d.y!=plane||d.z!=layerPass.layer{return;}
        let p=point(i);if !all(abs(p)<vec3f(3.402823e38)){return;}let camera=mvCamera(p,1);if mvViewOwner(camera)!=view{return;}let local=mvView(camera,view);let bounds=mvParameters.views[view*4u];if local.z<bounds.z||local.z>bounds.w{return;}
        if (plane==1u&&local.y<0.0)||(plane==2u&&local.y>=0.0)||(plane==3u&&local.x<0.0)||(plane==4u&&local.x>=0.0){return;}
        let q=mvPlaneCoordinates(local,view,plane);let xy=mvCell(q,d,e);if any(xy<vec2i(0)){return;}
        let world=triangle(i);var localTriangle:array<vec3f,3>;for(var k=0u;k<3u;k++){localTriangle[k]=mvView(mvCamera(world[k],1),view);}
        let interval=mvTriangleInterval(localTriangle,view,plane,vec2u(d.w,e.x),vec2u(xy));if interval.z==0.0{return;}
        let cell=mvParameters.datasets[dataset*4u+3u].x+u32(xy.x)+u32(xy.y)*d.w;
        let minimumZ=mvDepthInverse(select(f32(xy.y)/f32(e.x),interval.x,plane==0u),view);
        let map=mvParameters.views[view*4u+1u];let tolerance=bitcast<f32>(mvParameters.c[13].z);
        let gap=max(1e-7,select(tolerance/minimumZ,tolerance/((map.x+minimumZ)*map.y),plane==0u));
        if layerPass.layer>0u&&interval.x<=bitcast<f32>(load(${floor}u+cell))+gap{return;}
        keys.v[row]=0u;keys.v[row+1u]=cell;keys.v[row+2u]=bitcast<u32>(interval.x);keys.v[row+3u]=bitcast<u32>(interval.y);keys.v[row+4u]=sources.v[at+4u];keys.v[row+5u]=sources.v[at+3u];
      }
      @compute @workgroup_size(64) fn assign(@builtin(global_invocation_id) id:vec3u){let i=invocation(id);if i==0u{assignments.v[0]=keys.v[0];}if i>=min(keys.v[0],${sourceCapacity}u){return;}let source=sorted(${order.layout.sorted}u+i);let at=4u+source*6u;assignments.v[4u+i]=select(0xffffffffu,keys.v[at+1u],keys.v[at]==0u);}
      @compute @workgroup_size(64) fn resolve(@builtin(global_invocation_id) id:vec3u){
        let cell=invocation(id);if cell>=${cellsCount}u{return;}if cell==0u{atomicOr(&cells.v[0],chosen(0u)|workWord(0u)|sorted(0u));}
        let dataset=datasetForCell(cell);if mvParameters.datasets[dataset*4u].z!=layerPass.layer{return;}
        let start=chosen(${selection.layout.starts}u+cell);let end=chosen(${selection.layout.starts}u+cell+1u);if start==end{return;}
        let rank=chosen(${selection.layout.winners}u+start);let winner=sorted(${order.layout.sorted}u+rank);let row=4u+winner*6u;let object=keys.v[row+4u];let face=keys.v[row+5u];var minimum=bitcast<f32>(keys.v[row+2u]);var maximum=bitcast<f32>(keys.v[row+3u]);
        let t=triangle(winner);let normal=normalize(cross(t[1]-t[0],t[2]-t[0]));let tolerance=bitcast<f32>(mvParameters.c[13].z);
        let first=workWord(${work.layout.starts}u+cell);let last=workWord(${work.layout.starts}u+cell+1u);
        for(var reference=first;reference<last;reference++){let otherRank=workWord(${work.layout.items}u+reference);let other=sorted(${order.layout.sorted}u+otherRank);let at=4u+other*6u;if keys.v[at+4u]!=object{continue;}var compatible=keys.v[at+5u]==face;
          if !compatible{let s=triangle(other);let n=normalize(cross(s[1]-s[0],s[2]-s[0]));let p=point(other);let scale=max(1.0,max(max(max(abs(p.x),abs(p.y)),abs(p.z)),max(max(abs(t[0].x),abs(t[0].y)),abs(t[0].z))));let threshold=min(tolerance,2e-7*scale);
            compatible=abs(dot(normal,n))>=1.0-1e-6&&abs(dot(normal,p-t[0]))<=threshold;
            for(var k=0u;k<3u;k++){compatible=compatible&&abs(dot(normal,s[k]-t[0]))<=threshold;}
          }
          if compatible{minimum=min(minimum,bitcast<f32>(keys.v[at+2u]));maximum=max(maximum,bitcast<f32>(keys.v[at+3u]));}
        }
        let at=8u+cell*4u;store(at,face);store(at+1u,object);store(at+2u,bitcast<u32>(minimum));store(at+3u,bitcast<u32>(maximum));store(${floor}u+cell,bitcast<u32>(max(maximum,bitcast<f32>(load(${floor}u+cell)))));
      }
    `;
    const binding = device.createBindGroupLayout({
      entries: Array.from({ length: 17 }, (_, binding) => ({
        binding,
        visibility: GPUShaderStage.COMPUTE,
        buffer:
          binding >= 13
            ? {
                type: 'uniform',
                ...(binding === 16
                  ? { hasDynamicOffset: true, minBindingSize: 16 }
                  : {}),
              }
            : {
                type:
                  binding < 2 || binding === 3 || binding === 4
                    ? 'storage'
                    : 'read-only-storage',
              },
      })),
    });
    const pipelineLayout = device.createPipelineLayout({
        bindGroupLayouts: [binding],
      }),
      module = device.createShaderModule({
        label: 'Geometry map construction',
        code,
      });
    pipelines = Object.fromEntries(
      ['floorCells', 'candidates', 'assign', 'resolve'].map((entry) => [
        entry,
        device.createComputePipeline({
          label: 'Geometry ' + entry,
          layout: pipelineLayout,
          compute: { module, entryPoint: entry },
        }),
      ])
    ) as typeof pipelines;
    group = device.createBindGroup({
      layout: binding,
      entries: [
        ...cells.buffers,
        sources,
        keys,
        assignments,
        ...order.pages.buffers,
        ...work.pages.buffers,
        ...selection.pages.buffers,
        faces,
        models,
        parameters,
        world,
        inverse,
        passes,
      ].map((buffer, binding) => ({
        binding,
        resource: binding === 16 ? { buffer, size: 16 } : { buffer },
      })),
    });
  } catch (error) {
    selection?.dispose();
    work?.dispose();
    order?.dispose();
    made.forEach((b) => b.destroy());
    throw error;
  }
  let disposed = false;
  return {
    cells,
    starts,
    floor,
    cellsCount,
    encode(encoder: GPUCommandEncoder) {
      if (disposed) throw Error('GPU fragment builder is disposed');
      clearPages(encoder, cells, 0, 32);
      const dispatch = (
        entry: keyof typeof pipelines,
        count: number,
        level: number
      ) => {
        const groups = Math.ceil(count / 64),
          y = Math.ceil(groups / width);
        if (y > width) throw Error('Geometry dispatch exceeds device limits');
        const pass = encoder.beginComputePass({ label: 'Geometry ' + entry });
        pass.setPipeline(pipelines[entry]);
        pass.setBindGroup(0, group, [level * 256]);
        pass.dispatchWorkgroups(Math.min(groups, width), y);
        pass.end();
      };
      for (let level = 0; level < levels; level++) {
        dispatch('floorCells', cellsCount, level);
        dispatch('candidates', sourceCapacity, level);
        order!.encode(encoder, keys);
        dispatch('assign', sourceCapacity, level);
        work!.encode(encoder, assignments);
        selection!.encode(encoder, assignments);
        dispatch('resolve', cellsCount, level);
      }
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      selection!.dispose();
      work!.dispose();
      order!.dispose();
      made.forEach((b) => b.destroy());
    },
  };
}
