import { gainWGSL } from './lightingDelta';
import { pathIdentity } from './pathShader';
import { temporalWGSL } from './temporal';

// Two passes straddle the scene upload. Only the old direct estimate and
// material coordinates cross that boundary. No old BLAS or skin is needed.
export function motionShader(words: number, mesh: boolean, sun: boolean) {
  return /* wgsl */ `
${temporalWGSL}
${pathIdentity}
${gainWGSL}
fn motionLighting(i:u32,s:HistorySample,surface:Surface)->vec3f{
 let origin=offsetRay(s.position,directionalNormal(s));let view=s.directionOutgoing;
 var result=surface.emission+punctualRadiance(surface,origin,view,true);
 ${
   mesh
     ? `let u=vec3f(editHash(i+1u),editHash(i+2173u),editHash(i+4493u));
 result+=emitterRadiance(surface,origin,view,u,true);`
     : ''
 }
 ${
   sun
     ? `let sunDir=normalize(lightingParameters.sun.xyz);
 let cosine=max(0.,dot(surface.normal,sunDir));
 if cosine>0.&&!sceneAnyHit(Ray(origin,sunDir),f32max){
   result+=brdf(surface,view,sunDir)*PI*cosine*lightingParameters.sun.w;
 }`
     : ''
 }
 return result;
}
fn motionFrame(s:HistorySample)->mat3x3f{
 let f=faces[s.faceIdx];let model=models[s.objectIdx];
 let x=normalize((model.world*vec4f(f.e1,0)).xyz);
 let y=(model.world*vec4f(f.e2,0)).xyz;
 let z=normalize(cross(x,y));
 return mat3x3f(x,cross(z,x),z);
}
// Rotate a direction chart and its covariance cross terms. A chart fold
// makes the derivative unreliable, so reset just those two axes there.
fn moveChart(s:ptr<function,HistorySample>,m:mat3x3f,a:u32){
 let b=a+1u;
 let p=vec2f((*s).patchMean[a],(*s).patchMean[b]);
 let q=directionalPack(m*directionalUnpack(p));
 var dx=(directionalPack(m*directionalUnpack(p+vec2f(.0005,0)))-q)*2000.;
 var dy=(directionalPack(m*directionalUnpack(p+vec2f(0,.0005)))-q)*2000.;
 if !(dot(dx,dx)+dot(dy,dy)<32.){dx=vec2f(0);dy=vec2f(0);}
 (*s).patchMean[a]=q.x;(*s).patchMean[b]=q.y;
 let j=mat2x2f(dx,dy);
 let xy=(*s).patchCov[patchIndex(a,b)];
 let c=mat2x2f(vec2f((*s).patchCov[patchIndex(a,a)],xy),vec2f(xy,(*s).patchCov[patchIndex(b,b)]));
 let r=j*c*transpose(j);
 (*s).patchCov[patchIndex(a,a)]=r[0].x;(*s).patchCov[patchIndex(a,b)]=r[0].y;
 (*s).patchCov[patchIndex(b,b)]=r[1].y;
 for(var k=0u;k<10u;k++){
   if k==a||k==b{continue;}
   let u=patchIndex(k,a);let v=patchIndex(k,b);
   let d=j*vec2f((*s).patchCov[u],(*s).patchCov[v]);
   (*s).patchCov[u]=d.x;(*s).patchCov[v]=d.y;
 }
}
fn motionDirections(s:ptr<function,HistorySample>,m:mat3x3f){
 (*s).direction=normalize(m*(*s).direction);
 (*s).directionOutgoing=normalize(m*(*s).directionOutgoing);
 moveChart(s,m,2u);moveChart(s,m,4u);
}
@compute @workgroup_size(64) fn movePatch(@builtin(global_invocation_id) id:vec3u){
 let i=id.x+65535u*64u*id.y;
 if i>=min(pointPoolHighWater(),pointPool.capacity)||!pointPoolReferenced(i){return;}
 var s=auxSparseDecode(pointPoolReadRecord(i,${words}u));
 if s.objectIdx==MISS_OBJECT{return;}
 let moving=motionParams.y!=0.;
 if motionParams.z==0.{
   s.anchorStamp=pathStamp(s);
   let surface=directionalSurface(s);
   s.previousLight=motionLighting(i,s,surface);
   s.previousGain=editGain(surface,s);
   if moving{
     let uv=patchUV(s.position,s.faceIdx,s.objectIdx);
     motionDirections(&s,transpose(motionFrame(s)));
     s.position=vec3f(uv,0.);
     pointPoolInvalidateClassification(i);
   }
 }else{
   if moving{
     let f=faces[s.faceIdx];
     let p=f.p0+f.e1*s.position.x+f.e2*s.position.y;
     s.position=(models[s.objectIdx].world*vec4f(p,1.)).xyz;
     motionDirections(&s,motionFrame(s));
     if !all(abs(s.position)<vec3f(1e18))||!(dot(s.direction,s.direction)>.9){
       pointPoolRecordStore(i,7u,MISS_OBJECT);return;
     }
   }
   let surface=directionalSurface(s);
   let local=motionLighting(i,s,surface);
   let light=s.directionDirect+s.directionTransport;
   // A fitted patch's average gain need not equal its anchor's BSDF.
   // Apply only the measured relative change, preserving the product moment.
   let anchor=editGain(surface,s);
   let ratioG=anchor/max(vec3f(1e-12),s.previousGain);
   let measuredGain=select(anchor,ratioG*s.patchGain,s.previousGain>vec3f(1e-12));
   let gain=select(s.patchGain,measuredGain,moving&&s.directionUpdates!=0u);
   let product=select(gain*s.contribution,s.directionTransport*(gain/max(vec3f(1e-12),s.patchGain)),s.patchGain>vec3f(1e-12));
   let measured=s.directionDirect+(local-s.previousLight)+product;
   let next=temporalStep(s.patchGain,light,gain,measured,s.trend,motionParams.x);
   // Reuse the paired lighting scratch for the residuals needed to amend
   // this same gradient observation when a connection revises the input.
   s.previousGain=vec3f(0);s.previousLight=vec3f(0);
   if next.trend[15]>0.{
     for(var k=0u;k<3u;k++){
       s.previousGain[k]=(gain[k]-s.patchGain[k])/motionParams.x-next.trend[k];
       s.previousLight[k]=(measured[k]-light[k])/motionParams.x-next.trend[3u+k];
     }
   }
   let oldMass=max(s.patchGain.x,max(s.patchGain.y,s.patchGain.z));
   let newMass=max(next.gain.x,max(next.gain.y,next.gain.z));
   let ratio=newMass/max(1e-12,oldMass);
   let n=s.patchEvidence;
   s.patchWeight=select(newMass*n,s.patchWeight*ratio,oldMass>1e-12);
   s.patchWeight2=select(newMass*newMass*n,s.patchWeight2*ratio*ratio,oldMass>1e-12);
   s.trend=next.trend;
   s.directionTransport=product+(next.gain-gain)*s.contribution;
   let rescale=next.gain/max(s.patchGain,vec3f(1e-12));
   s.transmitGain*=rescale;s.transmitLight*=rescale;
   s.patchGain=next.gain;
   s.directionDirect=next.light-s.directionTransport;
   if motionParams.x>0.&&motionParams.x<=.25{s.patchMean[6]+=motionParams.x;}
   if !all(abs(next.light)<vec3f(1e18))||!all(abs(s.directionTransport)<vec3f(1e30))||!(s.patchWeight2<1e35){
     pointPoolRecordStore(i,7u,MISS_OBJECT);return;
   }
 }
 pointPoolWrite(i,auxSparseEncode(s));
}
`;
}
