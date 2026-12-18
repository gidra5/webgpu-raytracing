import { kernelProbe } from './patchKernel';
import { guideShader } from './guiding';
import { patchLayout } from '../gaussian';
import { MeshLightSampling, type RendererSettings } from '../store';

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
    kernel: v[15] < 0,
    probability: Math.abs(v[15]),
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

export function residualIdentity(words: number) {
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
`;
}
export function residualPointKey(words: number) {
  return (
    residualIdentity(words) +
    /*wgsl*/ `
fn residualPoint(p:u32,base:vec3f)->vec3f{
 let r=graphResidual[p];
 if r.count==0u||r.stamp!=residualKey(p){return base;}
 // Freeze the control before this frame's probe. In particular, a cluster
 // member's own probe cannot affect the baseline of its inverse-rate term.
 let current=u32(r.probability!=0.);
 let oldN=f32(r.count-current);
 let sum=(r.baseline+r.mean)*f32(r.count)-f32(current)*r.latest;
 return (4.*base+sum)/(4.+oldN);
}
`
  );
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

// Draw the residual of one secondary tail. Given frozen estimate B,
// survival p and the continuation X, the returned pair (offset,scale)
// represents B + I/p * (X-B). The caller multiplies both by throughput.
export const residualTailWGSL = /*wgsl*/ `
fn residualTail(control:vec4f,draw:f32)->vec4f{
 let p=ceil(control.w*16777216.)/16777216.;
 if draw>=p{return vec4f(control.rgb,0);}
 return vec4f(control.rgb*(1.-1./p),1./p);
}
`;
export function residualTracer(
  s: RendererSettings,
  words: number,
  table = false,
  independent = false
) {
  return /*wgsl*/ `
${residualTailWGSL}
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
${guideShader(words, independent ? 0 : s.residuals.guidePercent, table, table && !independent && s.pathCache.percent > 0)}
fn residualPDF(s:Surface,v:vec3f,l:vec3f,bounce:u32)->f32{
 let pdf=bsdfPDF(s,v,l);
 if guideMix==0.{return pdf;}
 return mix(pdf,guidePDF(l),guideMix);
}
fn residualSample(s:Surface,v:vec3f,bounce:u32)->BSDFSample{
 if guideMix==0.{return sampleBSDF(s,v);}
 var l:vec3f;
 if random_1()<guideMix{l=drawGuide();}
 else{let b=sampleBSDF(s,v);if !(b.pdf>0.){return b;}l=b.direction;}
 let pdf=residualPDF(s,v,l,bounce);
 let cosine=max(0.,dot(s.normal,l));
 if !(pdf>0.&&cosine>0.){return BSDFSample(l,vec3f(0),0.,false);}
 return BSDFSample(l,brdf(s,v,l)*cosine/pdf,pdf,false);
}
${residualDrawWGSL}
`;
}

export const residualDrawWGSL = /* wgsl */ `
fn residualDraw(i:u32,p:f32,stream:u32)->bool{
 let id=residualHash(i^stream)^seed;
 rng_state=residualHash(id^0xde48a5d1u);
 return f32(residualHash(id^0x8a34e1b7u)>>8u)<p*16777216.;
}
`;

export function patchResidualShader(
  words: number,
  percent: number,
  guided = false
) {
  const d = patchLayout(words).direction;
  return /*wgsl*/ `
${kernelProbe(words)}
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
 let shift=sampleKernel(p,uv,r.count);
 let delta=(models[object].world*vec4f(f.e1*shift.uv.x+f.e2*shift.uv.y,0)).xyz;
 residualAnchor=BVHIntersectionResult(true,vec3f(0,uv+shift.uv),faceIdx,object);
 guidePoint=p;
 var hit:BVHIntersectionResult;
 let value=tracePath(&hit,Ray(position+delta,-normalize(wo)))-shift.control;
 let rate=select(probability,.5*probability,r.count>0u);
 r=residualUpdate(r,stamp,base,value-base,1u);
 // A negative tag is a kernel trial. Only anchor trials feed exact
 // point predictions in parent solves, using their joint inclusion rate.
 r.latest=value;r.probability=select(rate,-rate,shift.kernel);graphResidual[p]=r;
}
`;
}

// A sparse probe still launches a lane for every pixel. Bound both the grid
// and the expected reference segments per submission, in whole workgroups.
export function imageProbeRows(
  width: number,
  height: number,
  percent: number,
  depth: number,
  warm = false
) {
  // Warm automatic budgets can select fewer than 1 pixel in 400. Combine
  // at most four grids when that sparse, still bounding expected segments.
  const grid = warm && percent <= 0.25 ? 4194304 : 1048576;
  const pixels = Math.min(grid, 262144 / (percent * 0.01 * depth));
  const groups = Math.floor(pixels / (Math.ceil(width / 8) * 64));
  return Math.min(height, Math.max(1, groups) * 8);
}

export const probeGroupSize = 128;
export const probeQueueWGSL = /* wgsl */ `
struct ProbeQueue {
 groups:atomic<u32>, y:u32, z:u32, count:atomic<u32>, pixels:array<u32>,
}
`;

export function imageResidualShader(
  s: RendererSettings,
  normalized: boolean,
  pointOffset?: number,
  guided = false,
  reuse = false,
  sliced = false,
  mode: 'direct' | 'select' | 'trace' = 'direct',
  spread = '1u'
) {
  const history = reuse && pointOffset !== undefined;
  const trace = mode === 'trace';
  const select = mode === 'select';
  return /*wgsl*/ `
${
  s.meshLightSampling === MeshLightSampling.Resampled
    ? `
// Nested 2x2, 4x4, 8x8 and 16x16 film strata. Randomize the digital
// shift independently of the probe gate and ray RNG. Advance on skipped
// frames too so selection cannot stall on the same subpixel.
fn residualFilm(pixel:u32,index:u32)->vec2f{
 let shift=residualHash(filmSequence.x^residualHash(pixel)^residualHash(index>>8u)^0x914c25cbu);
 var cell=vec2u(0);
 for(var i=0u;i<4u;i++){
    cell=2u*cell+((vec2u(index^shift)>>vec2u(2u*i,2u*i+1u))&vec2u(1));
 }
 return (vec2f(cell)+random_2())/16.;
}`
    : ''
}
${
  trace
    ? `@compute @workgroup_size(32)
fn traceImage(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32,@builtin(num_workgroups) dims:vec3u){
 // X counts blocks of 128. Split each block into four warps and
 // optionally spread divergent paths across more independent groups.
 let width=32u/dims.z;
 let slot=group.x*${probeGroupSize}u+group.y*32u+group.z*width+lane;
 if lane>=width||slot>=atomicLoad(&probeQueue.count){return;}
 let i=probeQueue.pixels[slot];
 let id=vec3u(i%viewport.x,i/viewport.x,0u);`
    : `@compute @workgroup_size(8,8)
fn ${select ? 'selectImage' : 'probeImage'}(@builtin(global_invocation_id) localId:vec3u){
 let id=localId${sliced ? '+vec3u(0u,probeFirstRow,0u)' : ''};
 if any(id.xy>=viewport){return;}
 let i=id.x+viewport.x*id.y;`
}
 let raw=textureLoad(controlImage,id.xy,0);
 let control=raw.rgb${normalized ? '' : '/max(1.,raw.w)'};
 let anchorPoint=${pointOffset === undefined ? '0xffffffffu' : 'presentedCacheWords[' + pointOffset + 'u+i]'};
 let r=pixelResidual[i];
 ${
   history
     ? `let prior=gatherReuse(i,anchorPoint);
 // Prediction is fixed before selecting the current trial. Even a wrong
 // prior cancels in expectation. Limit its variance on a disocclusion.
 let bound=abs(control)+.05;
 let offset=clamp(prior.correction,-bound,bound)*prior.confidence;
 let base=control+offset;`
     : 'let base=control;'
 }
 ${
   trace
     ? `// Restore the same per-pixel ray RNG independently of queue order.
 let p=r.probability;
 _=residualDraw(i,p,0xc691a21fu);
 let chosen=true;`
     : `let other=textureLoad(controlImage,min(viewport-vec2u(1),id.xy+vec2u(1)),0);
 let contrast=length(other.rgb${normalized ? '' : '/max(1.,other.w)'}-base)/max(.01,length(base));
 let p=residualRate(r,base,${guided ? 'budget.y' : 'f32(' + s.residuals.imagePercent / 100 + ')'},select(contrast,1.,raw.w${normalized ? '<' : '<='}0.));
 let chosen=residualDraw(i,p,0xc691a21fu);`
 }
 var delta=vec3f(0);
 if chosen{
   ${
     select
       ? `// The list fits the entire strip even if every pixel is chosen.
   let slot=atomicAdd(&probeQueue.count,1u);
   if slot==0u{probeQueue.y=4u;probeQueue.z=${spread};}
   if slot%${probeGroupSize}u==0u{atomicAdd(&probeQueue.groups,1u);}
   probeQueue.pixels[slot]=i;
   pixelResidual[i].probability=p;
   return;`
       : `guidePoint=${history ? 'select(anchorPoint,prior.guide,prior.mass>0.)' : 'anchorPoint'};
   let ray=cameraRay(cameraSampleFilm(id.xy,${s.meshLightSampling === MeshLightSampling.Resampled ? 'residualFilm(i,r.count)' : 'random_2()'},f32(${s.camera.jitterStrength})),viewMatrix);
   var hit:BVHIntersectionResult;
   delta=(tracePath(&hit,ray)-base)/p;`
   }
 }
 // Every frame participates, including skipped probes. Never divide by
 // selected samples or clamp negative corrections in linear HDR.
 var next=residualUpdate(r,1u,base,delta,u32(chosen));
 next.latest=delta;next.probability=p;pixelResidual[i]=next;
 ${history ? `saveReuse(i,anchorPoint,prior,next.mean+next.baseline-control,f32(next.probes)/(4.+f32(next.probes)));` : ''}
 textureStore(correctedImage,id.xy,0,vec4f(next.baseline+next.mean,1));
}
`;
}
