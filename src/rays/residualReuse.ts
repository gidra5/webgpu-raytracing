import { patchLayout } from '../gaussian';

// Two banks in a single binding. The previous bank is frozen for the whole
// dispatch. Keep signed RGB offsets separate from proposal selection.
export const reuseBytes = 2 * 28;

export function residualReuseShader(words: number) {
  const f = patchLayout(words);
  return /*wgsl*/ `
struct Reuse {
 guide:u32, stamp:u32, weight:f32, mass:f32, rg:u32, blue:u32, anchor:u32
}
struct Resampling {
 guide:u32, weight:f32, mass:f32, targetValue:f32, correction:vec3f, confidence:f32
}
fn reuseValid(p:u32)->bool{
 return p<pointPool.capacity&&pointPoolReferenced(p)&&!pointPoolReconstructed(p);
}
fn reuseStamp(p:u32)->u32{
 let stamp=pointPoolRecordWord(p,${f.temporal + 22}u);
 if stamp!=0u{return stamp;}
 var h=residualHash(pointPoolRecordWord(p,8u)^residualHash(pointPoolRecordWord(p,3u))^pointPoolRecordWord(p,7u));
 for(var k=0u;k<3u;k++){
   h=residualHash(h^pointPoolRecordWord(p,k));h=residualHash(h^pointPoolRecordWord(p,${f.direction + 8}u+k));
 }
 return max(h,1u);
}
fn reuseTarget(p:u32,center:vec3f,towards:vec3f)->f32{
 let outgoing=residualRGB(p,${f.direction + 8}u);
 let energy=min(length(residualRGB(p,4u)),100.);
 let dist=distance(residualRGB(p,0u),center);
 return (.02+energy)*(.05+max(dot(towards,outgoing),0.))/(1.+dist);
}
fn gatherReuse(i:u32,p:u32)->Resampling{
 var r:Resampling;
 if !reuseValid(p){return r;}
 let center=residualRGB(p,0u);
 let towards=residualRGB(p,${f.direction + 8}u);
 r.guide=p;r.targetValue=reuseTarget(p,center,towards);r.weight=r.targetValue;r.mass=1.;
 let q=(reuseView*vec4f(center,1)).xyz;
 if q.z>=-1e-6{return r;}
 let scale=2./(cameraFilmCoordinates(vec2f(1)).x-cameraFilmCoordinates(vec2f(0)).x);
 let screen=.5*(viewportf+q.xy*(cameraRayZ*scale/q.z));
 if !all(screen>=vec2f(0))||!all(screen<viewportf){return r;}
 let bank=(guideFrame[0].x&1u)*viewport.x*viewport.y;
 let stamp=reuseStamp(p);
 let face=pointPoolRecordWord(p,3u);let obj=pointPoolRecordWord(p,7u);
 let offsets=array<vec2i,5>(vec2i(0),vec2i(1,0),vec2i(-1,0),vec2i(0,1),vec2i(0,-1));
 for(var k=0u;k<5u;k++){
   let xy=vec2i(screen)+offsets[k];
   if any(xy<vec2i(0))||any(xy>=vec2i(viewport)){continue;}
   let old=reuseBank[bank+u32(xy.y)*viewport.x+u32(xy.x)];
   let a=old.guide;
   if old.mass<=0.||!reuseValid(a)||old.stamp==0u||reuseStamp(a)!=old.stamp||
      pointPoolRecordWord(a,3u)!=face||pointPoolRecordWord(a,7u)!=obj{continue;}
   let m=min(old.mass,select(2.,8.,k==0u));
   let t=reuseTarget(a,center,towards);
   let w=t*m*old.weight;
   if !(w>0.&&w<1e16){continue;}
   r.weight+=w;r.mass+=m;
   let u=residualHash(i^seed^(0xa6e9d315u*(k+1u)));
   if f32(u>>8u)*r.weight<16777216.*w{r.guide=a;r.targetValue=t;}
   // Reuse the control offset only at the same anchor. The prior remains
   // a prediction even when that anchor has moved to a different pixel.
   if k==0u&&stamp!=0u&&stamp==old.anchor{
      let rgb=vec3f(unpack2x16float(old.rg),unpack2x16float(old.blue).x);
      if all(abs(rgb)<vec3f(65000.)){r.correction=rgb;r.confidence=clamp(unpack2x16float(old.blue).y,0.,.75);}
   }
 }
 return r;
}
fn saveReuse(i:u32,p:u32,r:Resampling,signal:vec3f,confidence:f32){
 var record:Reuse;
 if r.mass>0.&&r.weight>0.&&r.targetValue>0.{
   record.guide=r.guide;record.stamp=reuseStamp(r.guide);
   record.mass=r.mass;record.weight=r.weight/(r.mass*r.targetValue);
   record.rg=pack2x16float(signal.xy);
   record.blue=pack2x16float(vec2f(signal.z,confidence));record.anchor=reuseStamp(p);
 }
 let bank=(1u-(guideFrame[0].x&1u))*viewport.x*viewport.y;
 reuseBank[bank+i]=record;
}
`;
}
