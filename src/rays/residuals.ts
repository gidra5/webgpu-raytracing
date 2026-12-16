import { patchLayout } from '../gaussian';
import type { RendererSettings } from '../store';

// A parallel record, never part of the patch fit or the admission weight.
// RGB means are signed and untonemapped. m2 / (count - 1) is the sample variance.
export const RESIDUAL_BYTES = 64;
export function readResidual(data: ArrayBuffer, index: number) {
  const v = new Float32Array(data, index * RESIDUAL_BYTES, 16);
  const u = new Uint32Array(data, index * RESIDUAL_BYTES, 16);
  const count = u[3];
  const rgb = (at: number) => Array.from(v.slice(at, at + 3));
  return {
    count,
    stamp: u[7],
    probes: u[11],
    mean: rgb(0),
    variance: rgb(4).map((x) => (count > 1 ? x / (count - 1) : 0)),
    baseline: rgb(8),
    corrected: rgb(8).map((x, k) => x + v[k]),
    latest: rgb(12),
    probability: v[15],
  };
}
export const residualMomentsWGSL = /*wgsl*/ `
struct Residual {
 mean:vec3f,count:u32,
 m2:vec3f,stamp:u32,
 baseline:vec3f,probes:u32,
 latest:vec3f,probability:f32,
}
fn residualHash(v:u32)->u32{
 var h=v;h=(h^(h>>16u))*0x7feb352du;h=(h^(h>>15u))*0x846ca68bu;return h^(h>>16u);
}
fn residualUpdate(previous:Residual,key:u32,base:vec3f,difference:vec3f,hits:u32)->Residual{
 var r=previous;
 if r.stamp!=key{r=Residual();}
 r.stamp=key;
 r.count++;r.probes+=hits;
 let alpha=1./f32(r.count);
 let d=difference-r.mean;
 r.mean+=alpha*d;
 r.m2+=d*(difference-r.mean);
 r.baseline+=alpha*(base-r.baseline);
 return r;
}
// A small graph prior stabilizes single observations. Rebase the correction
// when the graph estimate changes, instead of adding a stale difference.
fn residualCalibrate(r:Residual,base:vec3f)->vec3f{
 return mix(base,r.baseline+r.mean,f32(r.count)/(4.+f32(r.count)));
}
fn residualRate(r:Residual,base:vec3f,rate:f32,importance:f32)->f32{
 if rate>=1.||r.count<2u{return ceil(rate*16777216.)/16777216.;}
 let sigma=sqrt(max(vec3f(0),r.m2/f32(r.count-1u)));
 let relative=(length(sigma)+length(r.mean))/max(.01,length(base));
 let p=rate*(.5+.5*clamp(importance+relative,0.,1.));
 return ceil(p*16777216.)/16777216.;
}
`;

export function residualPointKey(words: number) {
  const f = patchLayout(words);
  return /*wgsl*/ `
fn residualKey(p:u32)->u32{
 let stamp=pointPoolRecordWord(p,${f.temporal + 22}u);
 if stamp!=0u{return stamp;}
 var h=residualHash(pointPoolRecordWord(p,8u)^residualHash(pointPoolRecordWord(p,3u))^pointPoolRecordWord(p,7u));
 for(var j=0u;j<3u;j++){
   h=residualHash(h^pointPoolRecordWord(p,j));
   h=residualHash(h^pointPoolRecordWord(p,${f.direction + 8}u+j));
 }
 return max(1u,h);
}
fn residualPoint(p:u32,base:vec3f)->vec3f{
 let r=graphResidual[p];
 if r.count==0u||r.stamp!=residualKey(p){return base;}
 return residualCalibrate(r,base);
}
`;
}

// A fitted patch can have a nonzero conditional slope contribution even
// at its original anchor. Only the offset there is measured by the probe.
export const residualPatchWGSL = /*wgsl*/ `
fn residualPatch(p:u32,s:HistorySample,value:vec3f)->vec3f{
 let r=graphResidual[p];
 if r.count==0u||r.stamp!=residualKey(p){return value;}
 let anchor=patchRadiance(s,s.position,s.directionOutgoing);
 return max(vec3f(0),value+(residualCalibrate(r,anchor)-anchor));
}
`;

export function residualTracer(s: RendererSettings, words: number) {
  const d = patchLayout(words).direction;
  return /*wgsl*/ `
struct ReferenceSampleContext{vertex:u32}
var<private> sampleContext:ReferenceSampleContext;
fn independent1D(d:u32)->f32{return random_1();}
fn sample2D(d:u32)->vec2f{return random_2();}
var<private> residualAnchor:BVHIntersectionResult;
var<private> guidePoint:u32;
var<private> guideAxis:vec3f;
var<private> guideMix:f32;
fn residualRGB(p:u32,k:u32)->vec3f{
 return bitcast<vec3f>(vec3u(pointPoolRecordWord(p,k),pointPoolRecordWord(p,k+1u),pointPoolRecordWord(p,k+2u)));
}
// Keep the native sampler for delta lobes. The guide is a continuous density,
// never a discrete atom at the patch's stored incident direction.
fn residualSetGuide(hit:BVHIntersectionResult,s:Surface){
 let p=guidePoint;
 if p>=pointPool.capacity||pointPoolRecordWord(p,3u)!=hit.faceIdx||
    (pointPoolRecordWord(p,7u)&0x7fffffffu)!=hit.objectIdx{return;}
 if s.metallic>=0.&&(s.transmission>0.||(s.metallic>=1.&&s.roughness<=.001)){return;}
 // The weighted incident chart includes verified incoming connections and
 // cluster deliveries. At zero mass use the original scattering direction.
 var axis=residualRGB(p,${d}u);
 if bitcast<f32>(pointPoolRecordWord(p,${d + 15}u))>0.{
   let chart=residualRGB(p,${d + 22}u).xy;
   var n=vec3f(chart,1.-abs(chart.x)-abs(chart.y));
   let t=max(-n.z,0.);n.x+=select(t,-t,n.x>=0.);n.y+=select(t,-t,n.y>=0.);
   axis=normalize(n);
 }
 if dot(axis,s.normal)>.01&&abs(dot(axis,axis)-1.)<.01{
    guideAxis=normalize(axis);guideMix=f32(${s.residuals.guidePercent / 100});
 }
}
fn residualPDF(s:Surface,v:vec3f,l:vec3f,bounce:u32)->f32{
 let pdf=bsdfPDF(s,v,l);
 if bounce!=0u||guideMix==0.{return pdf;}
 return mix(pdf,max(0.,dot(l,guideAxis))*INV_PI,guideMix);
}
fn residualSample(s:Surface,v:vec3f,bounce:u32)->BSDFSample{
 if bounce!=0u||guideMix==0.{return sampleBSDF(s,v);}
 var l:vec3f;
 if random_1()<guideMix{l=sample_cosine_weighted_hemisphere(random_2(),1,guideAxis);}
 else{let b=sampleBSDF(s,v);if !(b.pdf>0.){return b;}l=b.direction;}
 let pdf=residualPDF(s,v,l,0u);
 let cosine=max(0.,dot(s.normal,l));
 if !(pdf>0.&&cosine>0.){return BSDFSample(l,vec3f(0),0.,false);}
 return BSDFSample(l,brdf(s,v,l)*cosine/pdf,pdf,false);
}
fn residualDraw(i:u32,p:f32,stream:u32)->bool{
 let id=residualHash(i^stream)^seed;
 rng_state=residualHash(id^0xde48a5d1u);
 return f32(residualHash(id^0x8a34e1b7u)>>8u)<p*16777216.;
}
`;
}

export function patchResidualShader(
  words: number,
  percent: number,
  guided = false
) {
  const d = patchLayout(words).direction;
  return /*wgsl*/ `
@compute @workgroup_size(64)
fn probePatches(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) groups:vec3u){
 let p=id.x+id.y*groups.x*64u;
 if p>=min(pointPoolHighWater(),pointPool.capacity){return;}
 if !pointPoolReferenced(p)||pointPoolReconstructed(p)||pointPoolRecordWord(p,7u)==0xffffffffu||
    pointPoolRecordWord(p,${d + 7}u)==0u{graphResidual[p]=Residual();return;}
 let stamp=residualKey(p);
 var r=graphResidual[p];if r.stamp!=stamp{r=Residual();}
 let base=residualRGB(p,${d + 4}u)+residualRGB(p,${d + 11}u);
 let energy=length(base);
 let probability=residualRate(r,base,${guided ? 'budget.x' : 'f32(' + percent / 100 + ')'},energy/(1.+energy));
 // Zero means there is no fresh reference for a path or cluster this round.
 graphResidual[p].probability=0.;
 if !residualDraw(p,probability,0x91ce3a85u){
   if r.count==0u{graphResidual[p]=Residual();}
   return;
 }
 let position=residualRGB(p,0u);let wo=residualRGB(p,${d + 8}u);
 let faceIdx=pointPoolRecordWord(p,3u);let object=pointPoolRecordWord(p,7u)&0x7fffffffu;
 let f=faces[faceIdx];let n=cross(f.e1,f.e2);
 let q=(models[object].inverseWorld*vec4f(position,1.)).xyz-f.p0;
 if !(dot(n,n)>1e-30&&dot(wo,wo)>.5){return;}
 let uv=vec2f(dot(cross(q,f.e2),n),dot(cross(f.e1,q),n))/dot(n,n);
 residualAnchor=BVHIntersectionResult(true,vec3f(0,uv),faceIdx,object);
 guidePoint=p;
 var hit:BVHIntersectionResult;
 let value=tracePath(&hit,Ray(position,-normalize(wo)));
 r=residualUpdate(r,stamp,base,value-base,1u);
 r.latest=value;r.probability=probability;graphResidual[p]=r;
}
`;
}

export function imageResidualShader(
  s: RendererSettings,
  normalized: boolean,
  pointOffset?: number,
  guided = false
) {
  return /*wgsl*/ `
@compute @workgroup_size(8,8)
fn probeImage(@builtin(global_invocation_id) id:vec3u){
 if any(id.xy>=viewport){return;}
 let i=id.x+viewport.x*id.y;
 let raw=textureLoad(controlImage,id.xy,0);
 let base=raw.rgb${normalized ? '' : '/max(1.,raw.w)'};
 let r=pixelResidual[i];
 let other=textureLoad(controlImage,min(viewport-vec2u(1),id.xy+vec2u(1)),0);
 let contrast=length(other.rgb${normalized ? '' : '/max(1.,other.w)'}-base)/max(.01,length(base));
 let p=residualRate(r,base,${guided ? 'budget.y' : 'f32(' + s.residuals.imagePercent / 100 + ')'},select(contrast,1.,raw.w${normalized ? '<' : '<='}0.));
 let chosen=residualDraw(i,p,0xc691a21fu);
 var delta=vec3f(0);
 if chosen{
   guidePoint=${pointOffset === undefined ? '0xffffffffu' : 'presentedCacheWords[' + pointOffset + 'u+i]'};
   let ray=cameraRay(cameraSampleFilm(id.xy,random_2(),f32(${s.camera.jitterStrength})),viewMatrix);
   var hit:BVHIntersectionResult;
   delta=(tracePath(&hit,ray)-base)/p;
 }
 // Every frame participates, including skipped probes. Never divide by
 // selected samples or clamp negative corrections in linear HDR.
 var next=residualUpdate(r,1u,base,delta,u32(chosen));
 next.latest=delta;next.probability=p;pixelResidual[i]=next;
 textureStore(correctedImage,id.xy,0,vec4f(next.baseline+next.mean,1));
}
`;
}
