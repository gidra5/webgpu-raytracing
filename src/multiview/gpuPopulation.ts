import structs from '../shaders/structs';
import coordinates from '../shaders/multiviewCoordinates';
import { createBufferPages, clearPages, type BufferPages } from './pages';
import { createGpuOrder } from './gpuOrder';
import { createGpuBucketWorklist } from './gpuWorklist';
import { createGpuBucketSelection } from './gpuSelection';
import { createGpuKernels } from './gpuKernels';
import { cacheCellLayout } from './descriptors';
import type { CacheLayout } from './projection';
import type { createGpuFragmentBuilder } from './gpuFragments';

/** Diffuse reference migration/admission. Previous payloads stay immutable;
 * accepted references are written to the other bank. The controller publishes
 * that bank only after its sparse index has also been built successfully.
 * Retention is the CPU oracle's ordered greedy rule, separated into inherited
 * and fresh phases. Each view owns disjoint buckets, so the six greedy walks
 * need neither locks nor cross-workgroup synchronization.
 */
export function createGpuPopulation(
  device: GPUDevice,
  layout: CacheLayout,
  input: {
    samples: BufferPages;
    sampleCapacity: number;
    sampleBankWords: number;
    frameWork: BufferPages;
    exportCapacity: number;
    rawGeometryCapacity: number;
    geometryCapacity: number;
    geometry: ReturnType<typeof createGpuFragmentBuilder>;
    discoveries: GPUBuffer;
    parameters: GPUBuffer;
    world: GPUBuffer;
    inverse: GPUBuffer;
    faces: GPUBuffer;
    models: GPUBuffer;
  },
  settings: { policy: number; lens: boolean },
  options: { tag?: (buffer: GPUBuffer) => GPUBuffer } = {}
) {
  const spatial = cacheCellLayout(layout),
    capacity = input.sampleCapacity + input.exportCapacity,
    potentialCapacity = capacity * spatial.choices,
    hashSize = capacity * 2 + 1;
  const reservoir = settings.policy === 1,
    keyWords = 1 + (reservoir ? 2 : 1) + 6 + (settings.lens ? 2 : 0);
  let words = 16;
  const reserve = (n: number) => {
    const start = words;
    words += n;
    return start;
  };
  const memory = {
    hash: reserve(hashSize),
    bucketCounts: reserve(spatial.buckets),
    duplicates: reserve(capacity),
    average: reserve(capacity * 3),
    bad: reserve(capacity),
    views: reserve(capacity),
    kinds: reserve(capacity),
    assigned: reserve(capacity),
    choiceCount: reserve(capacity),
    destinationBucket: reserve(input.sampleCapacity),
  };
  if (
    !Number.isSafeInteger(potentialCapacity) ||
    potentialCapacity >= 0xffffffff ||
    16 + potentialCapacity * 4 > device.limits.maxStorageBufferBindingSize
  )
    throw Error(
      'Sample choices exceed GPU worklist addressing; reduce cache axes/layers/capacities'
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
  let scratch: BufferPages,
    keys: GPUBuffer,
    potential: GPUBuffer,
    limits: GPUBuffer;
  let order: ReturnType<typeof createGpuOrder> | undefined,
    work: ReturnType<typeof createGpuBucketWorklist> | undefined,
    selection: ReturnType<typeof createGpuBucketSelection> | undefined,
    kernels: ReturnType<typeof createGpuKernels>;
  const width = device.limits.maxComputeWorkgroupsPerDimension;
  try {
    scratch = createBufferPages(
      words,
      Math.min(
        device.limits.maxBufferSize,
        device.limits.maxStorageBufferBindingSize
      ),
      'Cache migration scratch',
      GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
      make
    );
    keys = make(
      4 + capacity * keyWords,
      'Sample retention keys',
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    );
    potential = make(
      4 + potentialCapacity,
      'Sample bucket choices',
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    );
    limits = make(
      spatial.buckets * 2,
      'Cache nominal and inherited capacities',
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    );
    order = createGpuOrder(device, capacity, keyWords, { tag: options.tag });
    work = createGpuBucketWorklist(device, spatial.buckets, potentialCapacity, {
      tag: options.tag,
    });
    selection = createGpuBucketSelection(device, work, {
      tag: options.tag,
      reserveOnly: true,
    });
    const code = /*wgsl*/ `
      ${structs}
      struct Words{v:array<u32>}struct AtomicWords{v:array<atomic<u32>>}
      struct MVParameters{c:array<vec4u,16>,views:array<vec4f,24>,datasets:array<vec4u,1920>}
      struct Observation{p:vec3f,face:u32,radiance:vec3f,object:u32,birth:u32,priority:u32,side:u32,preferred:u32,lens:vec2f,valid:bool,old:bool}
      @group(0) @binding(0) var<storage,read_write> samples:AtomicWords;
      @group(0) @binding(1) var<storage,read_write> samples1:AtomicWords;
      @group(0) @binding(2) var<storage,read_write> frameWork:AtomicWords;
      @group(0) @binding(3) var<storage,read_write> frameWork1:AtomicWords;
      @group(0) @binding(4) var<storage,read> geometry:Words;
      @group(0) @binding(5) var<storage,read> geometry1:Words;
      @group(0) @binding(6) var<storage,read_write> keys:Words;
      @group(0) @binding(7) var<storage,read_write> potential:Words;
      @group(0) @binding(8) var<storage,read_write> limits:Words;
      @group(0) @binding(9) var<storage,read_write> scratch:AtomicWords;
      @group(0) @binding(10) var<storage,read_write> scratch1:AtomicWords;
      @group(0) @binding(11) var<storage,read> ordered:Words;
      @group(0) @binding(12) var<storage,read> ordered1:Words;
      @group(0) @binding(13) var<storage,read_write> selected:AtomicWords;
      @group(0) @binding(14) var<storage,read_write> selected1:AtomicWords;
      @group(0) @binding(15) var<storage,read> faces:array<Face>;
      @group(0) @binding(16) var<storage,read> models:array<Model>;
      @group(0) @binding(17) var<storage,read> discoveries:Words;
      @group(0) @binding(18) var<uniform> mvParameters:MVParameters;
      @group(0) @binding(19) var<uniform> viewMatrix:mat4x4f;
      @group(0) @binding(20) var<uniform> viewInvMatrix:mat4x4f;
      ${coordinates}
      const FIRST=array<u32,30>(${spatial.first.map((v) => v + 'u').join(',')});const BACKGROUND=array<u32,6>(${spatial.backgrounds.map((v) => v + 'u').join(',')});
      fn invocation(id:vec3u)->u32{return id.x+id.y*${width}u*64u;}
      fn word(i:u32)->u32{if i<${scratch.pageWords}u{return atomicLoad(&scratch.v[i]);}return atomicLoad(&scratch1.v[i-${scratch.pageWords}u]);}
      fn put(i:u32,x:u32){if i<${scratch.pageWords}u{atomicStore(&scratch.v[i],x);}else{atomicStore(&scratch1.v[i-${scratch.pageWords}u],x);}}
      fn add(i:u32,x:u32)->u32{if i<${scratch.pageWords}u{return atomicAdd(&scratch.v[i],x);}return atomicAdd(&scratch1.v[i-${scratch.pageWords}u],x);}
      fn exchange(i:u32,old:u32,value:u32)->vec2u{if i<${scratch.pageWords}u{let r=atomicCompareExchangeWeak(&scratch.v[i],old,value);return vec2u(r.old_value,u32(r.exchanged));}let r=atomicCompareExchangeWeak(&scratch1.v[i-${scratch.pageWords}u],old,value);return vec2u(r.old_value,u32(r.exchanged));}
      fn minimum(i:u32,value:u32){if i<${scratch.pageWords}u{atomicMin(&scratch.v[i],value);}else{atomicMin(&scratch1.v[i-${scratch.pageWords}u],value);}}
      fn frameWord(i:u32)->u32{if i<${input.frameWork.pageWords}u{return atomicLoad(&frameWork.v[i]);}return atomicLoad(&frameWork1.v[i-${input.frameWork.pageWords}u]);}
      fn framePut(i:u32,x:u32){if i<${input.frameWork.pageWords}u{atomicStore(&frameWork.v[i],x);}else{atomicStore(&frameWork1.v[i-${input.frameWork.pageWords}u],x);}}
      fn sampleRaw(i:u32)->u32{if i<${input.samples.pageWords}u{return atomicLoad(&samples.v[i]);}return atomicLoad(&samples1.v[i-${input.samples.pageWords}u]);}
      fn samplePut(i:u32,x:u32){if i<${input.samples.pageWords}u{atomicStore(&samples.v[i],x);}else{atomicStore(&samples1.v[i-${input.samples.pageWords}u],x);}}
      fn sampleAdd(i:u32,x:u32)->u32{if i<${input.samples.pageWords}u{return atomicAdd(&samples.v[i],x);}return atomicAdd(&samples1.v[i-${input.samples.pageWords}u],x);}
      fn sampleWord(i:u32)->u32{return sampleRaw(i+frameWord(6u)*${input.sampleBankWords}u);}
      fn geometryWord(i:u32)->u32{if i<${input.geometry.cells.pageWords}u{return geometry.v[i];}return geometry1.v[i-${input.geometry.cells.pageWords}u];}
      fn sorted(i:u32)->u32{if i<${order.pages.pageWords}u{return ordered.v[i];}return ordered1.v[i-${order.pages.pageWords}u];}
      fn choiceWord(i:u32)->u32{if i<${selection.pages.pageWords}u{return atomicLoad(&selected.v[i]);}return atomicLoad(&selected1.v[i-${selection.pages.pageWords}u]);}
      fn choicePut(i:u32,x:u32){if i<${selection.pages.pageWords}u{atomicStore(&selected.v[i],x);}else{atomicStore(&selected1.v[i-${selection.pages.pageWords}u],x);}}
      fn sourceCount()->u32{return min(sampleWord(0u),${input.sampleCapacity}u)+min(frameWord(mvParameters.c[7].x),${input.exportCapacity}u);}
      fn source(i:u32)->Observation{
        var s:Observation;let count=min(sampleWord(0u),${input.sampleCapacity}u);s.old=i<count;s.preferred=0xffffffffu;var object=0xffffffffu;
        if s.old{let p=mvParameters.c[1].x+i*3u;s.p=bitcast<vec3f>(vec3u(sampleWord(p),sampleWord(p+1u),sampleWord(p+2u)));s.face=sampleWord(mvParameters.c[1].y+i*2u);object=sampleWord(mvParameters.c[1].y+i*2u+1u);let c=mvParameters.c[1].w+i*3u;s.radiance=bitcast<vec3f>(vec3u(sampleWord(c),sampleWord(c+1u),sampleWord(c+2u)));s.birth=sampleWord(mvParameters.c[1].z+i);s.preferred=sampleWord(mvParameters.c[2].w+i);
          ${reservoir ? 's.priority=sampleWord(mvParameters.c[2].x+i);' : ''}${settings.lens ? 'let l=mvParameters.c[2].z+i*2u;s.lens=bitcast<vec2f>(vec2u(sampleWord(l),sampleWord(l+1u)));' : ''}
        }else{let at=mvParameters.c[7].y+(i-count)*mvParameters.c[7].w+1u;s.p=bitcast<vec3f>(vec3u(frameWord(at),frameWord(at+1u),frameWord(at+2u)));s.face=frameWord(at+3u);s.radiance=bitcast<vec3f>(vec3u(frameWord(at+4u),frameWord(at+5u),frameWord(at+6u)));object=frameWord(at+7u);s.birth=frameWord(at+8u);${reservoir ? 's.priority=frameWord(at+9u);' : ''}${settings.lens ? 's.lens=bitcast<vec2f>(vec2u(frameWord(at+14u),frameWord(at+15u)));' : ''}}
        s.object=select(object&0x7fffffffu,object,object==0xffffffffu);s.side=select(object>>31u,0u,object==0xffffffffu);s.valid=s.birth!=0u&&all(abs(s.p)<vec3f(3.402823e38))&&all(abs(s.radiance)<vec3f(3.402823e38));return s;
      }
      fn mix(h:u32,value:u32)->u32{var x=value;x=(x^(x>>16u))*2246822519u;x=(x^(x>>13u))*3266489917u;return (h^(x^(x>>16u)))*16777619u;}
      fn canonical(x:f32)->u32{return select(bitcast<u32>(x),0u,x==0.0);}
      fn sourceHash(s:Observation)->u32{var h=2166136261u;h=mix(mix(mix(h,canonical(s.p.x)),canonical(s.p.y)),canonical(s.p.z));h=mix(mix(mix(h,s.object),s.face),s.side);h=mix(mix(h,s.birth),s.priority);${settings.lens ? 'h=mix(mix(h,canonical(s.lens.x)),canonical(s.lens.y));' : ''}return h;}
      fn same(a:Observation,b:Observation)->bool{return a.object==b.object&&a.face==b.face&&a.side==b.side&&all(a.p==b.p)&&a.birth==b.birth&&a.priority==b.priority${settings.lens ? '&&all(a.lens==b.lens)' : ''};}
      fn owner(s:Observation)->u32{var cell=sourceHash(s)%${hashSize}u;for(var probe=0u;probe<${hashSize}u;probe++){let value=word(${memory.hash}u+cell);if value==0u{return 0xffffffffu;}if same(s,source(value-1u)){return value-1u;}cell=(cell+1u)%${hashSize}u;}return 0xffffffffu;}
      @compute @workgroup_size(64) fn claim(@builtin(global_invocation_id) id:vec3u){let i=invocation(id);if i>=sourceCount(){return;}let s=source(i);if !s.valid{add(2u,1u);return;}var cell=sourceHash(s)%${hashSize}u;
        for(var probe=0u;probe<${hashSize}u;){var old=word(${memory.hash}u+cell);if old==0u{let result=exchange(${memory.hash}u+cell,0u,i+1u);if result.y!=0u{return;}old=result.x;if old==0u{continue;}}if same(s,source(old-1u)){minimum(${memory.hash}u+cell,i+1u);return;}cell=(cell+1u)%${hashSize}u;probe++;}put(9u,1u);
      }
      @compute @workgroup_size(64) fn duplicates(@builtin(global_invocation_id) id:vec3u){let i=invocation(id);if i>=sourceCount(){return;}let s=source(i);if !s.valid{return;}let o=owner(s);if o!=0xffffffffu{add(${memory.duplicates}u+o,1u);}}
      @compute @workgroup_size(64) fn average(@builtin(global_invocation_id) id:vec3u){let i=invocation(id);if i>=sourceCount(){return;}let s=source(i);if !s.valid{return;}let o=owner(s);if o==0xffffffffu{return;}let count=word(${memory.duplicates}u+o);if count==0u{return;}
        for(var c=0u;c<3u;c++){let at=${memory.average}u+o*3u+c;var old=word(at);loop{let value=bitcast<f32>(old)+s.radiance[c]/f32(count);if !(abs(value)<3.402823e38){put(${memory.bad}u+o,1u);break;}let result=exchange(at,old,bitcast<u32>(value));if result.y!=0u{break;}old=result.x;}}
      }
      fn floatOrder(x:f32)->u32{let bits=canonical(x);return select(bits^0x80000000u,~bits,(bits&0x80000000u)!=0u);}
      fn priority(s:Observation)->u32{var x=s.priority^(s.birth*747796405u+2891336453u);x=(x^(x>>16u))*2246822519u;x=(x^(x>>13u))*3266489917u;return x^(x>>16u);}
      @compute @workgroup_size(64) fn retentionKeys(@builtin(global_invocation_id) id:vec3u){let i=invocation(id);if i==0u{keys.v[0]=sourceCount();put(0u,sourceCount());}if i>=sourceCount(){return;}let at=4u+i*${keyWords}u;keys.v[at]=1u;let s=source(i);if !s.valid||owner(s)!=i||word(${memory.bad}u+i)!=0u{return;}
        keys.v[at]=0u;${reservoir ? 'keys.v[at+1u]=priority(s);keys.v[at+2u]=s.birth;' : `keys.v[at+1u]=${settings.policy === 0 ? '~s.birth' : 's.birth'};`}
        let base=at+${reservoir ? 3 : 2}u;keys.v[base]=floatOrder(s.p.x);keys.v[base+1u]=floatOrder(s.p.y);keys.v[base+2u]=floatOrder(s.p.z);keys.v[base+3u]=s.object;keys.v[base+4u]=s.face;keys.v[base+5u]=s.side;${settings.lens ? 'keys.v[base+6u]=floatOrder(s.lens.x);keys.v[base+7u]=floatOrder(s.lens.y);' : ''}add(1u,1u);
      }
      fn datasetForCell(cell:u32)->u32{var low=0u;var high=mvParameters.c[4].x;while low<high{let mid=(low+high)/2u;let d=mvParameters.datasets[mid*4u];let e=mvParameters.datasets[mid*4u+1u];if mvParameters.datasets[mid*4u+3u].x+d.w*e.x<=cell{low=mid+1u;}else{high=mid;}}return low;}
      @compute @workgroup_size(64) fn bucketLimits(@builtin(global_invocation_id) id:vec3u){let b=invocation(id);if b>=${spatial.buckets}u{return;}var nominal=1u;
        if b<${spatial.cells}u{let ds=datasetForCell(b);nominal=mvParameters.datasets[ds*4u+1u].y;if geometryWord(8u+b*4u+1u)!=0xffffffffu{add(5u,1u);}}
        else{for(var v=0u;v<6u;v++){let first=BACKGROUND[v];if first==0xffffffffu{continue;}let ds=FIRST[v*5u];let d=mvParameters.datasets[ds*4u];let e=mvParameters.datasets[ds*4u+1u];if b>=first&&b<first+d.w*e.x{nominal=e.y;break;}}}
        limits.v[b]=nominal*${layout.settings.reprojectionCapacityScale}u;limits.v[${spatial.buckets}u+b]=nominal;
      }
      fn triangle(face:u32,object:u32)->array<vec3f,3>{let f=faces[face];let m=models[object].world;return array<vec3f,3>((m*vec4f(f.p0,1)).xyz,(m*vec4f(f.p0+f.e1,1)).xyz,(m*vec4f(f.p0+f.e2,1)).xyz);}
      fn compatible(cell:u32,s:Observation,t:array<vec3f,3>,n:vec3f)->bool{let at=8u+cell*4u;let object=geometryWord(at+1u);let face=geometryWord(at);if object!=s.object{return false;}if face==s.face{return true;}let other=triangle(face,object);let normal=normalize(cross(other[1]-other[0],other[2]-other[0]));let scale=max(1.0,max(max(max(abs(s.p.x),abs(s.p.y)),abs(s.p.z)),max(max(abs(other[0].x),abs(other[0].y)),abs(other[0].z))));let threshold=min(bitcast<f32>(mvParameters.c[13].z),2e-7*scale);if abs(dot(n,normal))<1.0-1e-6||abs(dot(normal,s.p-other[0]))>threshold{return false;}for(var i=0u;i<3u;i++){if abs(dot(normal,t[i]-other[0]))>threshold{return false;}}return true;}
      @compute @workgroup_size(64) fn choices(@builtin(global_invocation_id) id:vec3u){let rank=invocation(id);let count=word(1u);if rank==0u{potential.v[0]=count*${spatial.choices}u;}if rank>=count{return;}let sourceId=sorted(${order.layout.sorted}u+rank);let s=source(sourceId);put(${memory.kinds}u+rank,u32(s.old));put(${memory.views}u+rank,6u);
        let base=4u+rank*${spatial.choices}u;for(var i=0u;i<${spatial.choices}u;i++){potential.v[base+i]=0xffffffffu;}
        let camera=mvCamera(s.p,select(1.0,0.0,s.object==0xffffffffu));let view=mvViewOwner(camera);let local=mvView(camera,view);let bounds=mvParameters.views[view*4u];
        if s.object==0xffffffffu{let ds=FIRST[view*5u];if ds==0xffffffffu{put(${memory.kinds}u+rank,u32(s.old)|4u);return;}let d=mvParameters.datasets[ds*4u];let e=mvParameters.datasets[ds*4u+1u];let xy=mvCell(vec3f(local.xy/local.z,0),d,e);if any(xy<vec2i(0)){put(${memory.kinds}u+rank,u32(s.old)|4u);return;}potential.v[base]=BACKGROUND[view]+u32(xy.x)+u32(xy.y)*d.w;put(${memory.choiceCount}u+rank,1u);put(${memory.views}u+rank,view);return;}
        if local.z<bounds.z||local.z>bounds.w||s.object>=arrayLength(&models)||s.face>=arrayLength(&faces){put(${memory.kinds}u+rank,u32(s.old)|4u);return;}
        let range=models[s.object].faces;if s.face<range.offset||s.face>=range.offset+range.count{put(${memory.kinds}u+rank,u32(s.old)|8u);return;}
        let t=triangle(s.face,s.object);let normal=normalize(cross(t[1]-t[0],t[2]-t[0]));let n=mvView(mvCamera(normal,0),view);let direction=vec3f(local.xy/local.z,1);let map=mvParameters.views[view*4u+1u];let axes=mvParameters.views[view*4u+2u];
        var scores=array<f32,3>(abs(dot(n,direction))/length(direction),abs(n.y),abs(n.x));var threshold=bitcast<f32>(mvParameters.c[13].x)/sqrt(3.0);
        if mvParameters.c[12].x==0u{scores=array<f32,3>(abs(dot(n,direction)*(map.x+local.z)*map.y)/axes.z,abs(local.z*n.y)*2.0*bounds.y/axes.y,abs(local.z*n.x)*2.0*bounds.x/axes.x);threshold=bitcast<f32>(mvParameters.c[13].y)*max(scores[0],max(scores[1],scores[2]));}
        let ids=array<u32,3>(0u,select(2u,1u,local.y>=0.0),select(4u,3u,local.x>=0.0));var ranked=array<u32,3>(0u,1u,2u);
        for(var i=0u;i<3u;i++){for(var j=i+1u;j<3u;j++){let a=ranked[i];let b=ranked[j];if scores[b]>scores[a]||(scores[b]==scores[a]&&b<a){ranked[i]=b;ranked[j]=a;}}}
        var planes:array<u32,3>;var planeCount=0u;
        if FIRST[view*5u]!=0xffffffffu&&scores[0]>1e-12&&scores[0]>=threshold{planes[planeCount]=0u;planeCount++;}
        for(var i=0u;i<3u;i++){let axis=ranked[i];if axis!=0u&&FIRST[view*5u+ids[axis]]!=0xffffffffu&&scores[axis]>1e-12&&scores[axis]>=threshold{planes[planeCount]=ids[axis];planeCount++;}}
        for(var i=0u;i<3u;i++){let axis=ranked[i];if FIRST[view*5u+ids[axis]]!=0xffffffffu&&scores[axis]>1e-12&&scores[axis]<threshold{planes[planeCount]=ids[axis];planeCount++;}}
        if s.preferred!=0xffffffffu&&s.preferred/8u==view{let prior=s.preferred%8u;for(var i=0u;i<planeCount;i++){if planes[i]==prior{for(var j=i;j>0u;j--){planes[j]=planes[j-1u];}planes[0]=prior;break;}}}
        var total=0u;for(var p=0u;p<planeCount;p++){let plane=planes[p];let q=mvPlaneCoordinates(local,view,plane);for(var ds=FIRST[view*5u+plane];ds<mvParameters.c[4].x;ds++){let d=mvParameters.datasets[ds*4u];let e=mvParameters.datasets[ds*4u+1u];if d.x!=view||d.y!=plane{break;}let xy=mvCell(q,d,e);if any(xy<vec2i(0)){continue;}let cell=mvParameters.datasets[ds*4u+3u].x+u32(xy.x)+u32(xy.y)*d.w;if compatible(cell,s,t,normal){potential.v[base+total]=cell;total++;}}}
        put(${memory.choiceCount}u+rank,total);put(${memory.views}u+rank,view);
      }
      fn winnerStart(bucket:u32)->u32{return choiceWord(${selection.layout.starts}u+bucket);}
      fn winnerCount(bucket:u32)->u32{return choiceWord(${selection.layout.starts}u+bucket+1u)-winnerStart(bucket);}
      @compute @workgroup_size(1) fn greedy(@builtin(global_invocation_id) id:vec3u){let view=id.x;if view>=6u{return;}let count=word(1u);
        // Inherited points may grow into grace space. Input ranks already follow policy.
        for(var rank=0u;rank<count;rank++){if word(${memory.views}u+rank)!=view||(word(${memory.kinds}u+rank)&1u)==0u{continue;}let choices=word(${memory.choiceCount}u+rank);
          for(var c=0u;c<choices;c++){let bucket=potential.v[4u+rank*${spatial.choices}u+c];let n=word(${memory.bucketCounts}u+bucket);if n<winnerCount(bucket){choicePut(${selection.layout.winners}u+winnerStart(bucket)+n,rank);put(${memory.bucketCounts}u+bucket,n+1u);put(${memory.assigned}u+rank,bucket+1u);break;}}
        }
        // Fresh points can replace above N, but cannot grow an overfull bucket.
        for(var rank=0u;rank<count;rank++){if word(${memory.views}u+rank)!=view||(word(${memory.kinds}u+rank)&1u)!=0u{continue;}let choices=word(${memory.choiceCount}u+rank);
          for(var c=0u;c<choices;c++){let bucket=potential.v[4u+rank*${spatial.choices}u+c];let n=word(${memory.bucketCounts}u+bucket);let start=${selection.layout.winners}u+winnerStart(bucket);var length=n;
            if n>=limits.v[${spatial.buckets}u+bucket]{let worst=choiceWord(start+n-1u);if rank>=worst{continue;}put(${memory.assigned}u+worst,0u);length--;}
            var low=0u;var high=length;while low<high{let mid=(low+high)/2u;if choiceWord(start+mid)<rank{low=mid+1u;}else{high=mid;}}
            for(var k=length;k>low;k--){choicePut(start+k,choiceWord(start+k-1u));}choicePut(start+low,rank);put(${memory.bucketCounts}u+bucket,length+1u);put(${memory.assigned}u+rank,bucket+1u);break;
          }
        }
      }
      @compute @workgroup_size(64) fn tally(@builtin(global_invocation_id) id:vec3u){let i=invocation(id);if i>=word(1u){return;}if word(${memory.assigned}u+i)!=0u{add(3u,1u);return;}let kind=word(${memory.kinds}u+i);if ((kind&4u)!=0u){add(8u,1u);}else if ((kind&8u)!=0u){add(2u,1u);}else if word(${memory.choiceCount}u+i)>0u{add(6u,1u);}else{add(7u,1u);}}
      @compute @workgroup_size(1) fn beginCommit(){let pending=word(3u)>${input.sampleCapacity}u||word(5u)>${input.geometryCapacity}u||discoveries.v[1]!=0u||frameWord(mvParameters.c[8].x)>${input.rawGeometryCapacity}u||frameWord(mvParameters.c[7].x)>${input.exportCapacity}u||word(9u)!=0u;framePut(7u,u32(pending));if pending{return;}let bank=(1u-frameWord(6u))*${input.sampleBankWords}u;for(var i=0u;i<8u;i++){samplePut(bank+i,0u);}}
      @compute @workgroup_size(64) fn copyAccepted(@builtin(global_invocation_id) id:vec3u){let rank=invocation(id);if rank>=word(1u)||frameWord(7u)!=0u{return;}let assigned=word(${memory.assigned}u+rank);if assigned==0u{return;}let sourceId=sorted(${order.layout.sorted}u+rank);let s=source(sourceId);let bank=(1u-frameWord(6u))*${input.sampleBankWords}u;let slot=sampleAdd(bank,1u);if slot>=${input.sampleCapacity}u{return;}
        let p=bank+mvParameters.c[1].x+slot*3u;samplePut(p,bitcast<u32>(s.p.x));samplePut(p+1u,bitcast<u32>(s.p.y));samplePut(p+2u,bitcast<u32>(s.p.z));let surface=bank+mvParameters.c[1].y+slot*2u;samplePut(surface,s.face);samplePut(surface+1u,select(s.object|(s.side<<31u),s.object,s.object==0xffffffffu));samplePut(bank+mvParameters.c[1].z+slot,s.birth);
        let color=bank+mvParameters.c[1].w+slot*3u;for(var c=0u;c<3u;c++){samplePut(color+c,word(${memory.average}u+sourceId*3u+c));}
        ${reservoir ? 'samplePut(bank+mvParameters.c[2].x+slot,s.priority);' : ''}${settings.lens ? 'samplePut(bank+mvParameters.c[2].z+slot*2u,bitcast<u32>(s.lens.x));samplePut(bank+mvParameters.c[2].z+slot*2u+1u,bitcast<u32>(s.lens.y));' : ''}
        let bucket=assigned-1u;let view=word(${memory.views}u+rank);var plane=0u;if bucket<${spatial.cells}u{plane=mvParameters.datasets[datasetForCell(bucket)*4u].y;}samplePut(bank+mvParameters.c[2].w+slot,view*8u+plane);put(${memory.destinationBucket}u+slot,bucket);
      }
    `;
    kernels = createGpuKernels(
      device,
      code,
      {
        samples: { buffer: input.samples.buffers[0] },
        samples1: { buffer: input.samples.buffers[1] },
        frameWork: { buffer: input.frameWork.buffers[0] },
        frameWork1: { buffer: input.frameWork.buffers[1] },
        geometry: { buffer: input.geometry.cells.buffers[0] },
        geometry1: { buffer: input.geometry.cells.buffers[1] },
        keys: { buffer: keys },
        potential: { buffer: potential },
        limits: { buffer: limits },
        scratch: { buffer: scratch.buffers[0] },
        scratch1: { buffer: scratch.buffers[1] },
        ordered: { buffer: order.pages.buffers[0] },
        ordered1: { buffer: order.pages.buffers[1] },
        selected: { buffer: selection.pages.buffers[0] },
        selected1: { buffer: selection.pages.buffers[1] },
        faces: { buffer: input.faces },
        models: { buffer: input.models },
        discoveries: { buffer: input.discoveries },
        mvParameters: { buffer: input.parameters },
        viewMatrix: { buffer: input.world },
        viewInvMatrix: { buffer: input.inverse },
      },
      'Sample cache migration'
    );
  } catch (error) {
    selection?.dispose();
    work?.dispose();
    order?.dispose();
    made.forEach((b) => b.destroy());
    throw error;
  }
  let disposed = false;
  return {
    scratch,
    memory,
    spatial,
    capacity,
    encode(encoder: GPUCommandEncoder) {
      if (disposed) throw Error('GPU population is disposed');
      clearPages(encoder, scratch, 0, scratch.size);
      for (const entry of ['claim', 'duplicates', 'average', 'retentionKeys'])
        kernels.encode(encoder, entry, capacity);
      order!.encode(encoder, keys);
      kernels.encode(encoder, 'bucketLimits', spatial.buckets);
      kernels.encode(encoder, 'choices', capacity);
      work!.encode(encoder, potential);
      selection!.encode(encoder, potential, limits);
      clearPages(
        encoder,
        scratch,
        memory.bucketCounts * 4,
        spatial.buckets * 4
      );
      kernels.encode(encoder, 'greedy', 6, 1);
      kernels.encode(encoder, 'tally', capacity);
      kernels.encode(encoder, 'beginCommit', 1, 1);
      kernels.encode(encoder, 'copyAccepted', capacity);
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
