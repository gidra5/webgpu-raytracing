import { patchCodec } from '../gaussian';
import { packDirectionWGSL } from './directionalSamples';
import { patchMergeShader } from './gaussianPatch';

// Camera-only motion needs no geometry refit. Each pixel samples an
// independent exposure time in the current stratum. Animated geometry uses
// disjoint time intervals and interpolates scene state within the interval.
export const shutterWGSL = /* wgsl */ `
struct ShutterCamera{
 view:mat4x4f,
 startQ:vec4f, endQ:vec4f,
 origin:vec4f, displacement:vec4f,
 timeline:vec4f,
 mode:u32, stream:u32, cohort:u32, strata:u32,
}
var<private> motionView:mat4x4f;
var<private> shutterTime:f32;
var<private> shutterLocal:f32;
fn shutterHash(v:u32)->u32{
 var x=v;x=(x^(x>>16u))*0x7feb352du;x=(x^(x>>15u))*0x846ca68bu;return x^(x>>16u);
}
fn shutterRotation(a:vec4f,b:vec4f,t:f32)->vec4f{
 let d=dot(a,b);let q=select(b,-b,d<0.);
 if abs(d)>.99999{return normalize(mix(a,q,t));}
 let angle=acos(abs(d));
 return normalize(a*sin((1.-t)*angle)+q*sin(t*angle));
}
fn shutterColumn(q:vec4f,v:vec3f)->vec4f{
 return vec4f(v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v),0.);
}
fn selectExposure(cam:ShutterCamera,index:u32,time:f32)->bool{
 motionView=cam.view;shutterTime=time;
 if cam.mode==0u{return true;}
 let bits=shutterHash(index^cam.stream);
 if cam.mode==2u{return (bits&3u)==cam.cohort;}
 if cam.mode==3u&&bits%u32(cam.timeline.z)!=cam.cohort%u32(cam.timeline.z){return false;}
 shutterLocal=f32(bits>>8u)/16777216.;
 shutterTime=(f32(cam.cohort)+shutterLocal)/f32(cam.strata);
 let t=select(1.+(shutterTime-.5)*cam.displacement.w,shutterLocal,cam.mode==3u);
 let q=shutterRotation(cam.startQ,cam.endQ,t);
 motionView=mat4x4f(shutterColumn(q,vec3f(1,0,0)),shutterColumn(q,vec3f(0,1,0)),shutterColumn(q,vec3f(0,0,1)),vec4f(cam.origin.xyz+t*cam.displacement.xyz,1));
 return true;
}
`;
// A canonical point is in only one pixel's intrusive list. Only that pixel
// can write its representative, and successive strata are separate passes.
export function shutterPatchShader(words: number, offset: number) {
  return /*wgsl*/ `
 ${patchCodec('exposure', words)}
 ${packDirectionWGSL}
 ${patchMergeShader(false)}
 fn recordExposure(pixel:vec2u,ray:Ray,hit:BVHIntersectionResult,color:vec3f){
   if !hit.hit||layer!=0u||!all(abs(color)<vec3f(1e18)){return;}
   let point=presentedCacheWords[${offset}u+pixel.x+pixel.y*viewport.x];
   if point>=pointPool.capacity{return;}
   let a=exposureDecode(pointPoolReadRecord(point,${words}u));
   if a.directionUpdates==0u||a.faceIdx!=hit.faceIdx||a.objectIdx!=hit.objectIdx||
      a.frontFace!=shutterSide||dot(-ray.dir,a.directionOutgoing)<select(.9,.9998,a.directionPDF<0.){return;}
   var b:HistorySample;
   let wi=directionalPack(shutterIncident);let wo=directionalPack(-ray.dir);
   let t=shutter.timeline.x+(shutterTime-.5)*shutter.timeline.y;
   b.patchMean=array<f32,7>(hit.barycentric.y,hit.barycentric.z,wi.x,wi.y,wo.x,wo.y,t);
   b.patchGain=shutterGain;
   b.patchWeight=max(shutterGain.x,max(shutterGain.y,shutterGain.z));
   b.patchWeight2=b.patchWeight*b.patchWeight;
   b.directionDirect=shutterDirect;
   b.directionTransport=color-shutterDirect;
   b.transmitMass=select(0.,1.,shutterTransmission);b.transmitGain=b.transmitMass*b.patchGain;b.transmitLight=b.transmitMass*b.directionTransport;
   b.contribution=select(vec3f(0),b.directionTransport/max(shutterGain,vec3f(1e-20)),shutterGain>vec3f(0));
   b.patchEvidence=1.;b.directionUpdates=1u;b.directionObservations=1u;
   if !all(abs(b.contribution)<vec3f(1e18))||!(b.patchWeight2<1e30){return;}
   pointPoolWrite(point,exposureEncode(patchMerge(a,b)));
 }
 `;
}
