import { tileBindings, classifyTiles } from './adaptive-tiles';
import { viewBasisWGSL } from '../../src/cacheViews';
import { RASTER_CHUNK_TRIANGLES } from '../../src/rasterChunks';
import { peelLimitWGSL } from '../../src/shaders/geometryMaps';
import structs from '../../src/shaders/structs';

// Geometry benchmark only. Both policies discover depths first and recover
// primitive IDs with one final draw, optionally filtered by marks.
export type DepthPolicy = 'compact' | 'anchored';

export function depthRefine(
  common: string,
  policy: DepthPolicy,
  metrics: boolean,
  hybrid = false,
  fast = false,
  population = false
) {
  return /*wgsl*/ `
${common}
@group(0)@binding(0)var<uniform> params:Params;
@group(0)@binding(1)var<storage,read_write> bins:array<Bin>;
@group(0)@binding(2)var<storage,read_write> depths:array<u32>;
@group(0)@binding(3)var<storage,read_write> status:array<Pixel>;
${metrics ? '@group(0)@binding(4)var<storage,read_write> stats:array<atomic<u32>>;' : ''}
 ${hybrid ? '@group(0)@binding(5)var<storage,read_write> marks:array<atomic<u32>>;' : ''}
${fast ? tileBindings : ''}
fn keep(base:u32,n:u32,d:u32)->u32{
 let capacity=depthCount(base);var i=n;
 while i>0u && depths[depthAt(base,i-1u,params.size)]>d{i--;}
 if i==capacity || (i>0u && depths[depthAt(base,i-1u,params.size)]==d){return n;}
 for(var a=min(capacity-1u,n);a>i;a--){depths[depthAt(base,a,params.size)]=depths[depthAt(base,a-1u,params.size)];}
 depths[depthAt(base,i,params.size)]=d;return min(n+1u,capacity);
}
fn score(v:vec2u)->f32{
 let a=bitcast<f32>(v.x);return (bitcast<f32>(v.y)-a)/(1.+a);
}
fn classify(id:vec3u){
 if any(id.xy>=params.size){return;}
 let px=id.y*params.size.x+id.x;let base=px;
 let live=binCount(px);if live==0u{return;}let capacity=depthCount(px);
 if params.index!=0u && bins[binAt(px,0u,params.size)].hi==0u{return;}
 var n=status[px].count;var reserved=status[px].uncertain;
 ${population ? 'var loads:array<u32,B>;' : ''}
 var next:array<vec2u,B>;var open=0u;var occupied=false;
 for(var i=0u;i<live;i++){
  let j=binAt(px,i,params.size);let count=atomicLoad(&bins[j].n);bins[j].hi=0u;
  if count==0u{continue;}
  occupied=true;
  let lo=~atomicLoad(&bins[j].low);let hi=atomicLoad(&bins[j].high);
  ${
    hybrid
      ? `
  // Third and later arrivals already marked all potential extrema. Only
  // keep the first two tickets if they still match a final endpoint.
  for(var t=0u;t<min(count,2u);t++){
   let h=bins[j].hits[t];
   if h.x==lo || h.x==hi{atomicOr(&marks[h.y>>5u],1u<<(h.y&31u));}
  }`
      : ''
  }
  let unresolved=count>2u && hi>lo+1u;
  // Anchored bins keep their capacity once resolved. Revisit a crowded
  // interval including its endpoints. Compact frees all bins for interiors.
  if ${policy === 'anchored'} && unresolved && (params.phase&1u)==0u{
   next[open]=vec2u(lo,hi+1u);open++;continue;
  }
  // Initial bins are disjoint and ordered. Only retry intervals need
  // merging into an existing, sorted prefix.
  if ${fast} && params.index==0u{
   depths[depthAt(base,n,params.size)]=lo;n++;
   if hi>lo && n<capacity{depths[depthAt(base,n,params.size)]=hi;n++;}
  }else{
   n=keep(base,n,lo);if hi>lo{n=keep(base,n,hi);}
  }
  if unresolved{${population ? 'loads[open]=count-2u;' : ''}next[open]=vec2u(lo+1u,hi);open++;}
  else if ${policy === 'anchored'}{reserved++;}
 }
 status[px]=Pixel(n,reserved);
 if n==capacity{
  var used=0u;for(var i=0u;i<open;i++){
   if next[i].x<depths[depthAt(base,capacity-1u,params.size)]{next[used]=next[i];${population ? 'loads[used]=loads[i];' : ''}used++;}
  }open=used;
 }
 ${
   metrics
     ? `if occupied{atomicAdd(&stats[params.index*4u],1u);}
 if open!=0u{atomicAdd(&stats[params.index*4u+1u],1u);}`
     : ''
 }
 if (params.phase&1u)!=0u || open==0u{return;}
 while open+reserved<live{
  var best=0u;for(var i=1u;i<open;i++){
   let wider=score(next[i])>score(next[best]);
   if ${population ? 'loads[i]>loads[best] || (loads[i]==loads[best] && wider)' : 'wider'}{best=i;}
  }
  let v=next[best];let mid=bitcast<u32>((bitcast<f32>(v.x)+bitcast<f32>(v.y))*.5);
  if mid<=v.x||mid>=v.y{break;}
  ${population ? 'loads[open]=loads[best]/2u;loads[best]-=loads[open];' : ''}
  next[best].y=mid;next[open]=vec2u(mid,v.y);open++;
 }
 for(var i=0u;i<live;i++){
  ${fast ? 'if i<open{atomicMax(&nearBits,~next[i].x);atomicMax(&farBits,next[i].y);}' : ''}
  let j=binAt(px,i,params.size);bins[j].lo=next[i].x;bins[j].hi=next[i].y;
  atomicStore(&bins[j].n,0u);atomicStore(&bins[j].low,0u);atomicStore(&bins[j].high,0u);
 }
}
@compute @workgroup_size(8,8)fn ${metrics ? 'measureBins' : 'refine'}(@builtin(workgroup_id)group:vec3u,@builtin(local_invocation_id)lane:vec3u){
 ${fast ? classifyTiles : 'classify(group*8u+lane);'}
}`;
}

export function depthFinish(common: string, packed: boolean) {
  return /*wgsl*/ `
${common}
${structs}
${viewBasisWGSL}
struct Projection{bounds:vec4f,map:vec4f,dims:vec4u,origin:vec4u,planes:array<vec4f,7>}
struct Chunk{lo:vec3f,first:u32,hi:vec3f,count:u32}
@group(0)@binding(0)var<uniform> params:Params;
@group(0)@binding(1)var<storage,read> winners:array<u32>;
@group(0)@binding(2)var<storage,read> depths:array<u32>;
@group(0)@binding(3)var<storage,read> status:array<Pixel>;
@group(0)@binding(4)var<storage,read> domains:array<Projection>;
@group(0)@binding(5)var<storage,read> chunks:array<Chunk>;
@group(0)@binding(6)var<storage,read> refs:array<vec2u>;
@group(0)@binding(7)var<storage,read> faces:array<Face>;
@group(0)@binding(8)var<storage,read> models:array<Model>;
@group(0)@binding(9)var<uniform> cameraInverse:mat4x4f;
@group(0)@binding(10)var front:texture_2d<${packed ? 'u32' : 'f32'}>;
@group(0)@binding(11)var outputMap:texture_storage_2d_array<${packed ? 'rgba32uint' : 'rgba32float'},write>;
${packed ? '' : '@group(0)@binding(12)var outputIds:texture_storage_2d_array<rg32uint,write>;'}
// Supply the same projection fields used by the raster separation function.
struct Config{bounds:vec4f,map:vec4f,dims:vec4u,pad:vec4u,planes:array<vec4u,4>}
struct PassConfig{plane:u32}
var<private>config:Config;
var<private>raster:PassConfig;
${peelLimitWGSL(packed)}
@compute @workgroup_size(8,8)fn finish(@builtin(global_invocation_id)id:vec3u){
 if any(id.xy>=params.size){return;}
 let px=id.y*params.size.x+id.x;let base=px;let p=vec2i(id.xy);
 let head=textureLoad(front,p,0);
 let fd=${packed ? 'head.x' : 'bitcast<u32>(max(0.,head.w))'};
 var n=select(status[px].count,0u,${packed ? 'head.z==INVALID' : 'dot(head.xyz,head.xyz)==0.'});
 var pixel=vec2f(0.);
 if n>1u{
  for(var i=0u;i<arrayLength(&domains);i++){
   let a=domains[i];let xy=id.xy-a.origin.xy;
   if a.origin.z!=params.index || any(xy>=a.dims.xy){continue;}
   pixel=vec2f(xy)+.5;config.bounds=a.bounds;config.map=a.map;config.pad.x=a.dims.z;
   raster.plane=select(a.dims.w-1u,4u,a.dims.w==0u);
   if raster.plane<4u{
    config.planes[raster.plane]=a.dims;
    // Each auxiliary grid spans one camera axis and the depth axis.
    // span() reads dims.x for horizontal grids and dims.y for vertical.
    config.dims=vec4u(a.dims.x,a.dims.x,a.dims.y,K);
   }
   break;
  }
 }
 var limit=fd;
 if n>1u{limit=${packed ? 'head.w' : 'bitcast<u32>(peelLimit(pixel,head.w,head.xyz))'};}
 var i=0u;
 for(var layer=0u;layer<K-1u;layer++){
  var h=vec4u(0u,INVALID,INVALID,0u);var normal=vec3f(0.);
  while i<n{
   let at=depthAt(base,i,params.size);i++;let d=depths[at];if d<=limit{continue;}
   let token=~winners[at];if token==INVALID{continue;}
   let refId=refs[token/${RASTER_CHUNK_TRIANGLES}u];
   let face=chunks[refId.x].first+token%${RASTER_CHUNK_TRIANGLES}u;
   let m=models[refId.y].inverseWorld;
   normal=normalize(transpose(mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz))*faces[face].plane.xyz);
   limit=bitcast<u32>(peelLimit(pixel,bitcast<f32>(d),normal));
   h=vec4u(d,face,refId.y,select(limit,0u,layer==K-2u));break;
  }
  ${
    packed
      ? 'textureStore(outputMap,p,layer,h);'
      : `textureStore(outputMap,p,layer,vec4f(normal,bitcast<f32>(h.x)));
  textureStore(outputIds,p,layer,vec4u(h.yz,0u,0u));`
  }
 }
}`;
}
