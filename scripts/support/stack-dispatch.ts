import { atlasWGSL } from './stack-atlas';
import { viewBasisWGSL } from '../../src/cacheViews';
import { warpProjection } from './adaptive-shaders';
import type { Lab } from './stack-lab';

export function predictionWGSL(o: Lab, packed: boolean) {
  return `
${viewBasisWGSL}
struct Projection{bounds:vec4f,map:vec4f,dims:vec4u,origin:vec4u,planes:array<vec4f,7>}
@group(0)@binding(0)var<uniform> region:vec4u;
@group(0)@binding(1)var<storage,read> domains:array<Projection>;
@group(0)@binding(2)var old:texture_2d_array<${packed ? 'u32' : 'f32'}>;
@group(0)@binding(3)var<uniform> delta:mat4x4f;
@group(0)@binding(4)var<storage,read_write> prediction:array<u32>;
${warpProjection}
${o.scaling ? '@group(0)@binding(5)var<storage,read> requests:array<' + (o.pack ? 'vec2u' : 'u32') + '>;' + (o.pack ? atlasWGSL : '') : ''}
 fn oldDepth(at:vec2u,i:u32)->f32{
 ${o.scaling ? 'if i>0u&&(requests[at.y*region.x+at.x]' + (o.pack ? '.x' : '') + '& (1u<<i))==0u{return 0.;}' : ''}
 let pos=${o.pack ? 'packedLayer(at,i,textureDimensions(old))' : 'vec3u(at,i)'};
 let v=textureLoad(old,vec2i(pos.xy),pos.z,0);
 return ${packed ? 'select(bitcast<f32>(v.x),0.,v.z==0xffffffffu)' : 'v.w'};
}
const K=${o.k}u;const B=${o.bins}u;
@compute @workgroup_size(8,8) fn predict(@builtin(global_invocation_id)id:vec3u){
 if any(id.xy>=region.xy){return;}
 let absolute=id.xy+vec2u(0,region.w);
 let px=id.x+id.y*region.x;
 ${
   o.history
     ? `
 // Previous deepest requested surface provides a padded far cutoff.
 // Cold frames, invalid history and large pose changes keep all fragments.
 prediction[px]=0xffffffffu;
 if delta[3].w==0.{return;}
 let mask=requests[absolute.x+absolute.y*region.x]${o.pack ? '.x' : ''};
 if mask==0u{return;}
 let depth=oldDepth(absolute,31u-countLeadingZeros(mask));
 if depth<=0.{return;}
 ${o.warpBound ? '' : `prediction[px]=bitcast<u32>(depth*${o.margin}+0.0001);return;`}`
     : ''
 }
 ${
   o.history && !o.warpBound
     ? ''
     : `
 for(var d=0u;d<arrayLength(&domains);d++){
 let plane=domains[d];let xy=absolute-plane.origin.xy;
 if plane.origin.z!=region.z||any(xy>=plane.dims.xy){continue;}
 let size=vec2f(plane.dims.xy);
 let uv=(vec2f(xy)+.5)/size;
 ${
   o.history
     ? `
 let targetUV=warp(plane,uv,depth,false);
 if targetUV.z>0. && all(abs(targetUV.xy-uv)<vec2f(.012)){
   prediction[px]=bitcast<u32>(targetUV.z*${o.margin}+0.0001);
 }
 `
     : `
 let camera=plane.dims.w==0u;
 let lo=select(0.,plane.bounds.z,camera);
 let hi=select(select(plane.bounds.x,plane.bounds.y,plane.dims.w<3u),plane.bounds.w,camera);
 var z:array<f32,${o.k}>;
 var n=0u;
 if delta[3].w!=0. {
  let anchor=oldDepth(absolute,0u);
  var src=xy;
  if anchor>0.{
    let inv=warp(plane,uv,anchor,true);
    if inv.z>0.&&all(inv.xy>=vec2f(0))&&all(inv.xy<vec2f(1)){src=min(plane.dims.xy-1u,vec2u(inv.xy*size));}
  }
  let offsets=array<vec2i,9>(vec2i(0),vec2i(-1,0),vec2i(1,0),vec2i(0,1),vec2i(0,-1),vec2i(-1,-1),vec2i(-1,1),vec2i(1,-1),vec2i(1,1));
  var donor=src;
  if oldDepth(src+plane.origin.xy,min(2u,K-1u))<=0.{
   var best=1e30;
   for(var i=1u;i<9u;i++){
    let q=vec2u(vec2i(src)+offsets[i]);
    if any(q>=plane.dims.xy)||oldDepth(q+plane.origin.xy,min(2u,K-1u))<=0.{continue;}
    let cost=abs(oldDepth(q+plane.origin.xy,0u)-anchor);
    if cost<best{donor=q;best=cost;}
   }
  }
  for(var i=0u;i<K;i++){
   let depth=oldDepth(donor+plane.origin.xy,i);if depth<=0.{continue;}
   let v=warp(plane,(vec2f(donor)+.5)/size,depth,false);
   if !(v.z>lo&&v.z<hi)||any(v.xy<vec2f(0))||any(v.xy>=vec2f(1)){continue;}
   var j=n;
   while j>0u && z[j-1u]>v.z {z[j]=z[j-1u];j--;}
   z[j]=v.z;n++;
  }
 }
 let start=select(lo,z[max(1u,n)-1u],n>=2u);
 for(var i=1u;i<B;i++){
  var edge=0.;
  if i<n{edge=${o.upper ? 'max(z[i-1u],z[i]-max(1e-6,abs(z[i])*1e-6))' : 'select((z[i-1u]+z[i])*.5,sqrt(z[i-1u]*z[i]),camera)'};}
  else{
    let base=select(0u,n-1u,n>=2u);let f=f32(i-base)/f32(B-base);
    edge=mix(start,hi,f);if camera{edge=start*pow(hi/start,f);}
  }
  // K occupied nearer intervals need a separate tail interval.
 ${o.bins > o.k ? 'if n==K&&i==K{edge=min(hi,start+max(1e-5,(start-z[K-2u])*.25));}' : ''}
 prediction[px*(B-1u)+i-1u]=bitcast<u32>(edge);
 }
 `
 }
 break;
 }
 `
 }
}`;
}

export function tileWGSL(o: Lab) {
  return `
 @group(0)@binding(0)var<uniform> region:vec4u;
 @group(0)@binding(1)var<storage,read> headers:array<u32>;
 @group(0)@binding(2)var<storage,read_write> workTiles:array<u32>;
 @group(0)@binding(3)var<storage,read_write> args:array<atomic<u32>>;
 var<workgroup> maxCount:atomic<u32>;
 @compute @workgroup_size(8,8)fn classify(@builtin(global_invocation_id)id:vec3u,@builtin(local_invocation_index)i:u32,@builtin(workgroup_id)wg:vec3u){
 if all(id.xy<region.xy){atomicMax(&maxCount,headers[(id.x+region.x*id.y)*${o.header / 4}u]);}
 workgroupBarrier();
 if i==0u{
 let bucket=u32(atomicLoad(&maxCount)>8u);
 let dest=atomicAdd(&args[bucket*3u],1u);
 workTiles[bucket*(arrayLength(&workTiles)/2u)+dest]=wg.x|(wg.y<<16u);
 }
 }`;
}
