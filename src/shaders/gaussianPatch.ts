import { directionalSurfaceWGSL } from './directionalSamples';
import { removeSpecularSlotWGSL } from './specularAdmission';

// One finite BSDF observation per scattering event. Geometry is the immutable
// anchor of the cache slot. Statistical means can move within its footprint.
export function gaussianPatchShader(gi: boolean, pbr: boolean) {
  return (
    directionalSurfaceWGSL.replace(
      'surface.metallic=-1.;',
      pbr ? '' : 'surface.metallic=-1.;'
    ) +
    /*wgsl*/ `
const SPECULAR_UPDATE=0x80000000u;
fn patchIndex(i:u32,j:u32)->u32{
 let a=min(i,j);return (a*(19u-a))/2u+max(i,j);
}
// A face-local UV chart remains defined on untextured meshes.
fn patchUV(position:vec3f,faceIdx:u32,objectIdx:u32)->vec2f{
 let f=faces[faceIdx];
 let p=(models[objectIdx].inverseWorld*vec4f(position,1.)).xyz-f.p0;
 let n=cross(f.e1,f.e2);
 return vec2f(dot(cross(p,f.e2),n),dot(cross(f.e1,p),n))/max(dot(n,n),1e-30);
}
fn patchObserve(input:HistorySample,throughput:vec3f)->HistorySample{
 var s=input;
 let uv=patchUV(s.position,s.faceIdx,s.objectIdx);
 let wi=directionalPack(s.direction);let wo=directionalPack(s.directionOutgoing);
 s.patchMean=array<f32,7>(uv.x,uv.y,wi.x,wi.y,wo.x,wo.y,frame.sceneTime);
 // Collapse RGB throughput to a nonnegative importance for fitting. Keep
 // the actual per-channel Monte Carlo product alongside the incident mean.
 let w=max(throughput.x,max(throughput.y,throughput.z));
 s.patchEvidence=1.;s.patchWeight=w;s.patchWeight2=w*w;s.patchGain=throughput;
 s.directionTransport=throughput*s.contribution;
 s.directionUpdates=1u;s.directionObservations=1u;
 let transmits=dot(directionalNormal(s),s.direction)<0.;
 s.directionPDF=select(1.,-1.,s.directionPDF<0.)*select(1.,2.,transmits);
 return s;
}
fn patchSurface(a:HistorySample,b:HistorySample)->bool{
 return a.objectIdx==b.objectIdx&&a.faceIdx==b.faceIdx&&a.frontFace==b.frontFace;
}
fn cacheExact(a:HistorySample,b:HistorySample)->bool{
 return patchSurface(a,b)&&all(a.position==b.position)&&all(a.direction==b.direction)&&all(a.directionOutgoing==b.directionOutgoing)&&a.directionPDF==b.directionPDF;
}
fn specularUpdateMatches(a:HistorySample,b:HistorySample,handle:u32)->bool{
 return (a.directionObservations&0x7fffffffu)==handle && a.birth==b.birth && patchSurface(a,b)&&all(a.position==b.position);
}
// Receiver compatibility is independent of the random incident direction
// and Fresnel branch. The likelihood handles displacement within the cell.
fn patchCompatible(a:HistorySample,b:HistorySample)->bool{
 return patchSurface(a,b)&&patchSupports(a,b.directionOutgoing);
}
// Condition assignment on the observed ray and time, never on how bright
// its random lighting estimate was. H supplies a finite footprint even for a
// singleton. Cholesky whitening gives both d^2 and log det(Sigma + H).
fn patchLikelihood(a:HistorySample,b:HistorySample)->vec2f{
 let bandwidth=array<f32,7>(.02,.02,.25,.25,.05,.05,.0333333);
 var L:array<f32,49>;var y:array<f32,7>;
 var distance2=0.;var logScale=0.;
 for(var i=0u;i<7u;i++){
   var residual=b.patchMean[i]-a.patchMean[i];
   for(var j=0u;j<=i;j++){
     var v=a.patchCov[patchIndex(i,j)];
     for(var k=0u;k<j;k++){v-=L[i*7u+k]*L[j*7u+k];}
     if i==j{
       let sigma=sqrt(max(0.,v)+bandwidth[i]*bandwidth[i]);
       L[i*7u+i]=sigma;logScale+=log(sigma/bandwidth[i]);
       y[i]=residual/sigma;distance2+=y[i]*y[i];
     }else{
       L[i*7u+j]=v/L[j*7u+j];residual-=L[i*7u+j]*y[j];
     }
   }
 }
 // An all-zero-throughput patch still represents real lighting trials.
 let prior=select(a.patchEvidence,a.patchWeight,a.patchWeight>0.);
 return vec2f(log(max(1e-20,prior))-logScale-.5*distance2,distance2);
}
fn patchFraction(input:HistorySample,rho:f32)->HistorySample{
 var s=input;
 s.patchWeight*=rho;s.patchWeight2*=rho*rho;s.patchEvidence=rho;
 return s;
}
fn patchMerge(a:HistorySample,b:HistorySample)->HistorySample{
 if a.directionUpdates==0u{var first=b;first.position=a.position;first.birth=a.birth;first.priority=a.priority;return first;}
 let na=select(f32(a.directionUpdates),a.patchEvidence,a.patchEvidence>0.);
 let nb=select(f32(b.directionUpdates),b.patchEvidence,b.patchEvidence>0.);
 let beta=nb/(na+nb);
 let mass=a.patchWeight+b.patchWeight;
 let t=select(beta,b.patchWeight/max(mass,1e-30),mass>0.);
 var s=a;
 var delta:array<f32,10>;
 for(var i=0u;i<7u;i++){delta[i]=b.patchMean[i]-a.patchMean[i];s.patchMean[i]+=t*delta[i];}
 for(var i=0u;i<3u;i++){delta[i+7u]=b.contribution[i]-a.contribution[i];}
 // Parallel weighted Welford merge, storing population covariance.
 var k=0u;
 for(var i=0u;i<10u;i++){
   for(var j=i;j<10u;j++){
     let v=mix(a.patchCov[k],b.patchCov[k],t)+t*(1.-t)*delta[i]*delta[j];
     if !(abs(v)<3.402823e38){return a;}
     s.patchCov[k]=v;k++;
   }
 }
 s.patchEvidence=na+nb;s.patchWeight=mass;s.patchWeight2+=b.patchWeight2;
 s.contribution=mix(a.contribution,b.contribution,t);
 s.patchGain=mix(a.patchGain,b.patchGain,beta);
 s.directionTransport=mix(a.directionTransport,b.directionTransport,beta);
 s.directionDirect=mix(a.directionDirect,b.directionDirect,beta);
 s.directionUpdates=min(0x7fffffffu,a.directionUpdates+b.directionUpdates);
 // Only independently traced observations can originate another transfer.
 s.directionObservations=min(0x7fffffffu,a.directionObservations+b.directionObservations);
 ${
   gi
     ? `s.gi.updates=s.directionUpdates;s.gi.lastUpdate=frame.counter+1u;
 s.giError=mix(a.giError,length(b.contribution-a.contribution),giParameters.errorRate);`
     : ''
 }
 return s;
}
// Conditional incident RGB, given position, one angular chart and time.
// LDL^T with a diagonal bandwidth also handles rank-zero delta events.
fn patchConditional(s:HistorySample,uv:vec2f,omega:vec3f,outgoing:bool)->vec3f{
 if s.directionUpdates<2u||s.patchWeight<=0.{return s.contribution;}
 let dir=directionalPack(omega);
 let d=select(2u,4u,outgoing);
 var idx=array<u32,5>(0u,1u,d,d+1u,6u);
 var rhs=array<f32,5>(uv.x,uv.y,dir.x,dir.y,frame.sceneTime);
 var floorVar=array<f32,5>(1e-6,1e-6,1e-4,1e-4,1e-4);
 var l:array<f32,25>;var diag:array<f32,5>;
 for(var i=0u;i<5u;i++){
   rhs[i]-=s.patchMean[idx[i]];
   for(var j=0u;j<=i;j++){
     var v=s.patchCov[patchIndex(idx[i],idx[j])];
     for(var k=0u;k<j;k++){v-=l[i*5u+k]*l[j*5u+k]*diag[k];}
     if j==i{diag[i]=max(v+floorVar[i],floorVar[i]);}
     else{l[i*5u+j]=v/diag[j];rhs[i]-=l[i*5u+j]*rhs[j];}
   }
 }
 var correction=vec3f(0);var distance2=0.;
 for(var j=5u;j>0u;j--){
   let i=j-1u;
   distance2+=rhs[i]*rhs[i]/diag[i];
   rhs[i]/=diag[i];
   for(var k=i+1u;k<5u;k++){rhs[i]-=l[k*5u+i]*rhs[k];}
   for(var c=0u;c<3u;c++){correction[c]+=s.patchCov[patchIndex(idx[i],7u+c)]*rhs[i];}
 }
 if !(distance2<=25.)||!all(abs(correction)<vec3f(1e20)){return s.contribution;}
 return max(vec3f(0),s.contribution+correction);
}
fn patchRadiance(s:HistorySample,p:vec3f,wo:vec3f)->vec3f{
 let base=s.directionDirect+s.directionTransport;
 if s.directionUpdates<2u{return base;}
 let value=patchConditional(s,patchUV(p,s.faceIdx,s.objectIdx),wo,true);
 return max(vec3f(0),base+s.patchGain*(value-s.contribution));
}
fn directionalSameView(s:HistorySample)->bool{
 return dot(normalize(viewMatrix[3].xyz-s.position),s.directionOutgoing)>.999999;
}
fn directionalHasCurrentDirect(s:HistorySample)->bool{return true;}
fn patchSupports(s:HistorySample,wo:vec3f)->bool{
 return s.directionPDF!=0. && (${pbr ? 'dot(wo,s.directionOutgoing)>select(.9,.9998,s.directionPDF<0.)' : 'true'});
}
fn directionalEligible(s:HistorySample)->bool{
 return patchSupports(s,normalize(viewMatrix[3].xyz-s.position));
}
fn directionalEligibility(s:HistorySample)->u32{return u32(directionalEligible(s));}
fn directionalPresented(s:HistorySample)->vec3f{
 return patchRadiance(s,s.position,normalize(viewMatrix[3].xyz-s.position));
}
fn cacheDirectionalAdd(s:HistorySample){
 if !directionalEligible(s){return;}
 let weight=select(1.,s.patchEvidence,s.patchEvidence>0.);
 cacheSum+=directionalPresented(s)*weight;cacheObservationWeight+=weight;cacheWeight+=1.;
}
fn directionalInitialize(point:HistorySample)->HistorySample{
 var s=point;let wo=normalize(viewMatrix[3].xyz-point.position);
 s.frontFace=u32(dot(worldNormalForGeometry(Geometry(point.position,1.,point.faceIdx,point.objectIdx)),wo)>0.);
 let surface=directionalSurface(s);let next=sampleBSDF(surface,wo);
 s.direction=next.direction;s.directionOutgoing=wo;s.directionPDF=select(next.pdf,-next.pdf,next.delta);
 s.directionDirect=surface.emission;
 s=patchObserve(s,next.weight);
 s.directionUpdates=0u;s.directionObservations=0u;s.patchEvidence=0.;s.patchWeight=0.;s.patchWeight2=0.;
 return s;
}
${removeSpecularSlotWGSL}
`
  );
}
