export { depthFinish } from '../../src/shaders/fragmentStack';
import { tileBindings, classifyTiles } from './adaptive-tiles';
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
