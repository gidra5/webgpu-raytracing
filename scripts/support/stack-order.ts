import type { RasterExperiment } from '../../src/rasterWork';
import { viewBasisWGSL } from '../../src/cacheViews';
import structs from '../../src/shaders/structs';

// Stable counting sort of the compacted list. Each 128-chunk block records
// four membership words per bucket so that arrival order never breaks ties.
export function depthOrder({
  gpu,
  work,
  scene,
  own,
}: Parameters<RasterExperiment>[0]) {
  const n = work.chunks.instanceCount,
    planes = work.projections.length,
    groups = Math.ceil(n / 128);
  if (work.direct) throw Error('Depth ordering needs indirect draws');
  const alloc = (size: number, label: string) => {
    const buf = gpu.tagResource(
      gpu.createStorageBuffer(size, 'Depth ordering ' + label),
      'acceleration'
    );
    own(buf);
    return buf;
  };
  const items = alloc(8 * n * planes, 'keys');
  const offsets = alloc(4 * 32 * groups * planes, 'offsets');
  const histogram = gpu.computePipeline({
    entryPoint: 'chunkDepthBuckets',
    shader: (b) => `
    ${structs}
    ${viewBasisWGSL}
    struct Chunk{lo:vec3f,first:u32,hi:vec3f,count:u32}
    struct Projection{bounds:vec4f,map:vec4f,dims:vec4u,origin:vec4u,planes:array<vec4f,7>}
    ${b.bindVarBuffer('read-only-storage', 'chunks:array<Chunk>', work.chunks.chunks)}
    ${b.bindVarBuffer('read-only-storage', 'refs:array<vec2u>', work.chunks.instances)}
    ${b.bindVarBuffer('read-only-storage', 'models:array<Model>', scene.modelsBuffer)}
    ${b.bindVarBuffer('read-only-storage', 'projections:array<Projection>', work.domains)}
    ${b.bindVarBuffer('read-only-storage', 'draws:array<vec4u>', work.arguments)}
    ${b.bindVarBuffer('read-only-storage', 'visible:array<u32>', work.candidates(0))}
    ${b.bindVarBuffer('uniform', 'camera:mat4x4f', work.inverse)}
    ${b.bindVarBuffer('storage', 'items:array<vec2u>', items)}
    ${b.bindVarBuffer('storage', 'counts:array<u32>', offsets)}
    var<workgroup> membership:array<atomic<u32>,128>;
    @compute @workgroup_size(128)fn chunkDepthBuckets(@builtin(local_invocation_index)i:u32,@builtin(workgroup_id)g:vec3u){
      let draw=draws[g.y]; let index=128u*g.x+i;
      var key=0u;var bucket=0u;
      if index<draw.y{
        key=visible[draw.w+index];let pair=refs[key];let c=chunks[pair.x];
        let p=projections[g.y];
        let q=camera*(models[pair.y].world*vec4f(.5*(c.lo+c.hi),1.));
        let v=cacheViewPoint(vec3f(q.xy,-q.z),p.dims.z);
        let z=max(v.z,p.bounds.z);let kind=p.dims.w;
        var d=log((p.map.x+z)/(p.map.x+p.bounds.z))/p.map.y;
        if kind>0u{d=select(v.x/p.bounds.x,v.y/p.bounds.y,kind<3u)*select(-1.,1.,kind%2u==1u)/z;}
        bucket=u32(clamp(32.*d,0.,31.));
        atomicOr(&membership[bucket*4u+i/32u],1u<<(i%32u));
      }
      workgroupBarrier();
      if i<32u{
        var total=0u;
        for(var j=0u;j<4u;j++){total+=countOneBits(atomicLoad(&membership[4u*i+j]));}
        counts[(32u*g.y+i)*${groups}u+g.x]=total;
      }
      if index<draw.y{
        var rank=0u;
        for(var j=0u;j<i/32u;j++){rank+=countOneBits(atomicLoad(&membership[bucket*4u+j]));}
        rank+=countOneBits(atomicLoad(&membership[4u*bucket+i/32u])&((1u<<(i%32u))-1u));
        items[draw.w+index]=vec2u(key,128u*bucket+rank);
      }
    }`,
  });
  const prefix = gpu.computePipeline({
    entryPoint: 'depthPrefix',
    shader: (b) => `
    ${b.bindVarBuffer('storage', 'counts:array<u32>', offsets)}
    var<workgroup> sums:array<u32,32>;
    @compute @workgroup_size(32)fn depthPrefix(@builtin(local_invocation_index)i:u32,@builtin(workgroup_id)g:vec3u){
      var total=0u;let base=(32u*g.y+i)*${groups}u;
      for(var j=0u;j<${groups}u;j++){let x=counts[base+j];counts[base+j]=total;total+=x;}
      sums[i]=total;workgroupBarrier();
      var prior=0u;
      for(var j=0u;j<i;j++){prior+=sums[j];}
      for(var j=0u;j<${groups}u;j++){counts[base+j]+=prior;}
    }`,
  });
  const scatter = gpu.computePipeline({
    entryPoint: 'depthScatter',
    shader: (b) => `
    ${b.bindVarBuffer('read-only-storage', 'items:array<vec2u>', items)}
    ${b.bindVarBuffer('read-only-storage', 'offsets:array<u32>', offsets)}
    ${b.bindVarBuffer('read-only-storage', 'draws:array<vec4u>', work.arguments)}
    ${b.bindVarBuffer('storage', 'visible:array<u32>', work.candidates(0))}
    @compute @workgroup_size(128)fn depthScatter(@builtin(global_invocation_id)id:vec3u){
      let draw=draws[id.y];if id.x>=draw.y{return;}
      let pair=items[draw.w+id.x];
      let base=offsets[(32u*id.y+pair.y/128u)*${groups}u+id.x/128u];
      visible[draw.w+base+pair.y%128u]=pair.x;
    }`,
  });
  return (e: GPUCommandEncoder) => {
    for (const stage of [histogram, prefix, scatter])
      gpu.computePass(e, { label: 'Depth order chunk scatter' }, (pass) => {
        pass.setPipeline(stage.pipeline);
        stage.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
        pass.dispatchWorkgroups(stage === prefix ? 1 : groups, planes);
      });
  };
}
