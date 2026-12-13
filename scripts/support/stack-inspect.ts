import type { RasterExperiment } from '../../src/rasterWork';
import { viewBasisWGSL } from '../../src/cacheViews';
import structs from '../../src/shaders/structs';
import type { LabScene } from './stack-chunks';

// Dispatch only for untimed diagnostic builds. Measure every survivor of
// compaction, including partial chunks, in its destination projection.
export function inspectChunks(
  { gpu, work, scene }: Parameters<RasterExperiment>[0],
  source: number,
  stats: GPUBuffer
) {
  const permutation = (scene as LabScene).faceOrder;
  const n = work.chunks.instanceCount;
  const pipeline = gpu.computePipeline({
    entryPoint: 'diagnose',
    shader: (b) => `
 ${structs}
 ${viewBasisWGSL}
 struct Chunk{lo:vec3f,first:u32,hi:vec3f,count:u32}
 struct Projection{bounds:vec4f,map:vec4f,dims:vec4u,origin:vec4u,planes:array<vec4f,7>}
 ${b.bindVarBuffer('read-only-storage', 'chunks:array<Chunk>', work.chunks.chunks)}
 ${b.bindVarBuffer('read-only-storage', 'refs:array<vec2u>', work.chunks.instances)}
 ${b.bindVarBuffer('read-only-storage', 'models:array<Model>', scene.modelsBuffer)}
 ${b.bindVarBuffer('read-only-storage', 'faces:array<Face>', scene.facesBuffer)}
 ${b.bindVarBuffer('read-only-storage', 'projections:array<Projection>', work.domains)}
 ${b.bindVarBuffer('read-only-storage', 'draws:array<vec4u>', work.arguments)}
 ${b.bindVarBuffer('read-only-storage', 'visible:array<u32>', work.candidates(0))}
 ${permutation ? b.bindVarBuffer('read-only-storage', 'order:array<u32>', permutation) : ''}
 ${b.bindVarBuffer('storage', 'stats:array<atomic<u32>>', stats)}
 ${b.bindVarBuffer('uniform', 'camera:mat4x4f', work.inverse)}
 fn add64(index:u32,value:u32){
 let prior=atomicAdd(&stats[index],value);
 if prior+value<prior{atomicAdd(&stats[index+1u],1u);}
 }
 @compute @workgroup_size(64)fn diagnose(@builtin(global_invocation_id)id:vec3u){
 let p=projections[id.y];if p.origin.z!=${source}u||id.x>=${n}u{return;}
 let instanceRef=refs[id.x];atomicAdd(&stats[1104],1u);
 atomicAdd(&stats[1105],chunks[instanceRef.x].count);
 let draw=draws[id.y];
 if id.x>=${work.direct ? n + 'u' : 'draw.y'}{return;}
 let key=${work.direct ? 'id.x' : 'visible[draw.w+id.x]'};
 let pair=refs[key];let c=chunks[pair.x];let m=camera*models[pair.y].world;
 atomicAdd(&stats[1106],1u);atomicAdd(&stats[1107],c.count);
 var lo=vec2f(1e30);var hi=-lo;
 let dims=vec2f(p.dims.xy);
 for(var i=0u;i<8u;i++){
 let v=select(c.lo,c.hi,(vec3u(i)&vec3u(1,2,4))!=vec3u(0));
 let q=m*vec4f(v,1);let a=cacheViewPoint(vec3f(q.xy,-q.z),p.dims.z);
 if a.z<=p.bounds.z{lo=vec2f(0);hi=dims;break;}
 var uv=a.xy/(a.z*p.bounds.xy)*.5+.5;
 if p.dims.w>0u{uv=vec2f(select(uv.y,uv.x,p.dims.w<3u),log((p.map.x+a.z)/(p.map.x+p.bounds.z))/p.map.y);}
 let xy=clamp(uv,vec2f(0),vec2f(1))*dims;lo=min(lo,xy);hi=max(hi,xy);
 }
 let extent=ceil(hi)-floor(lo);
 add64(1108u,u32(extent.x*extent.y));
 var degenerate=0u;
 for(var i=0u;i<c.count;i++){let f=faces[${permutation ? 'order[c.first+i]' : 'c.first+i'}];degenerate+=u32(f.area<=0.);}
 atomicAdd(&stats[1110],degenerate);
 if any(extent<=vec2f(0))||degenerate==c.count{atomicAdd(&stats[1111],1u);}
 ${(scene as LabScene).ends?.length === 3 ? 'atomicAdd(&stats[1112u+u32(key>=' + (scene as LabScene).ends![0] + 'u)+u32(key>=' + (scene as LabScene).ends![1] + 'u)],c.count);' : ''}
 }`,
  });
  return (e: GPUCommandEncoder) =>
    gpu.computePass(e, { label: 'Inspect chunk footprints' }, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
      pass.dispatchWorkgroups(Math.ceil(n / 64), work.projections.length);
    });
}
