import { directionalSurfaceWGSL } from './directionalSamples';
import { removeSpecularSlotWGSL } from './specularAdmission';

// The outgoing point and pixel queries use the same five axes. Static
// indices let the compiler discard unused covariance loads. The pixel query
// also needs the footprint covariance and mixture weight from patchFit.
export function outgoingFit(footprint = false) {
  const axes = [0, 1, 4, 5, 6];
  const query = ['q.x', 'q.y', 'q.z', 'q.w', 'frame.sceneTime'];
  const cov = (a: number, b: number) => `s.patchCov[patchIndex(${a}u,${b}u)]`;
  const lines: string[] = [];
  for (const [i, a] of axes.entries()) {
    lines.push(`var x${i}=${query[i]}-s.patchMean[${a}u];`);
    for (let j = 0; j <= i; j++) {
      let v = cov(a, axes[j]);
      if (footprint && i < 4)
        v += `+(basis[0][${i}]*basis[0][${j}]+basis[1][${i}]*basis[1][${j}])`;
      for (let k = 0; k < j; k++) v += `-l${i}${k}*l${j}${k}*d${k}`;
      if (i === j) {
        const floor = i < 2 ? '1e-6' : '1e-4';
        lines.push(`let d${i}=max(${v}+${floor},${floor});`);
      } else {
        lines.push(`let l${i}${j}=(${v})/d${j};x${i}-=l${i}${j}*x${j};`);
      }
    }
  }
  lines.push('var distance2=0.;var correction=vec3f(0);');
  if (footprint) lines.push('var density=1.;');
  for (let i = axes.length - 1; i >= 0; i--) {
    if (footprint) lines.push(`density*=${i < 2 ? '1e-6' : '1e-4'}/d${i};`);
    lines.push(`distance2+=x${i}*x${i}/d${i};x${i}/=d${i};`);
    for (let k = i + 1; k < axes.length; k++)
      lines.push(`x${i}-=l${k}${i}*x${k};`);
    const rgb = [7, 8, 9].map((b) => cov(axes[i], b)).join(',');
    lines.push(`correction+=vec3f(${rgb})*x${i};`);
  }
  return lines.join('\n ');
}

// One finite BSDF observation per scattering event. Geometry is the immutable
// anchor of the cache slot. Statistical means can move within its footprint.
export function gaussianPatchShader(gi: boolean, lensRadius = 0) {
  return (
    directionalSurfaceWGSL +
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
 s.transmitMass=select(0.,1.,transmits&&s.directionPDF<0.);
 s.transmitGain=throughput*s.transmitMass;s.transmitLight=s.directionTransport*s.transmitMass;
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
// A fresh observation can cross a planar triangulation seam. Keep the
// original surface identity for migration, visibility and graph ownership.
// Restrict sharing to an actual common edge on an untextured material.
// Coincident planes alone can be disconnected islands.
fn patchNeighbor(a:HistorySample,b:HistorySample)->bool{
 if a.faceIdx==b.faceIdx{return patchCompatible(a,b);}
 if a.objectIdx!=b.objectIdx||a.objectIdx==0xffffffffu||a.frontFace!=b.frontFace||
    !patchSupports(a,b.directionOutgoing){return false;}
 let f=faces[a.faceIdx];let g=faces[b.faceIdx];
 if f.materialIdx!=g.materialIdx||any(materials[f.materialIdx].textureLayers>=vec4i(0))||
    dot(f.plane,g.plane)<.99999{return false;}
 let v=array<vec3f,3>(f.p0,f.p0+f.e1,f.p0+f.e2);
 let w=array<vec3f,3>(g.p0,g.p0+g.e1,g.p0+g.e2);
 let tol=1e-10*min(min(dot(f.e1,f.e1),dot(f.e2,f.e2)),min(dot(g.e1,g.e1),dot(g.e2,g.e2)));
 for(var i=0u;i<3u;i++){
   for(var j=0u;j<3u;j++){
     let x=v[i]-w[(j+1u)%3u];let y=v[(i+1u)%3u]-w[j];
     if dot(x,x)<=tol&&dot(y,y)<=tol{return true;}
   }
 }
 return false;
}
// Only singleton observations enter from a different chart. Accumulated
// statistics would also require transforming the spatial covariance.
fn patchChart(a:HistorySample,b:HistorySample)->HistorySample{
 if a.faceIdx==b.faceIdx{return b;}
 var s=b;
 let uv=patchUV(b.position,a.faceIdx,a.objectIdx);
 s.patchMean[0]=uv.x;s.patchMean[1]=uv.y;
 s.faceIdx=a.faceIdx;
 return s;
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
// Two redundant smooth components can share one sufficient statistic when
// an unsupported mode arrives. Never select using the new observation's RGB.
fn patchCanCoalesce(a:HistorySample,b:HistorySample,input:HistorySample)->bool{
 if !patchSurface(a,b)||!patchSurface(a,input)||a.directionPDF<=0.||
    a.directionPDF!=b.directionPDF||a.directionPDF!=input.directionPDF||
    min(a.patchEvidence,b.patchEvidence)<4.{return false;}
 // Compare in both metrics. A broad component cannot absorb an unrelated
 // narrow lobe just because the broad covariance admits its mean.
 return patchLikelihood(a,b).y<1.&&patchLikelihood(b,a).y<1.;
}
fn patchFraction(input:HistorySample,rho:f32)->HistorySample{
 var s=input;
 s.patchWeight*=rho;s.patchWeight2*=rho*rho;s.patchEvidence=rho;
 return s;
}
${patchMergeShader(gi)}
// Conditional incident RGB, given position, one angular chart and time.
// LDL^T with a diagonal bandwidth also handles rank-zero delta events.
// RGB and the unnormalized likelihood of the observed coordinates. The
// constant bandwidth-volume factor cancels between mixture members.
fn patchRegression(s:HistorySample,uv:vec2f,omega:vec3f,outgoing:bool)->vec4f{
 return patchConvolution(s,vec4f(uv,directionalPack(omega)),outgoing,mat2x4f());
}
fn patchConvolution(s:HistorySample,q:vec4f,outgoing:bool,basis:mat2x4f)->vec4f{
 return patchFit(s,q,outgoing,basis,false);
}
fn patchFit(s:HistorySample,q:vec4f,outgoing:bool,basis:mat2x4f,strict:bool)->vec4f{
 let d=select(2u,4u,outgoing);
 var idx=array<u32,5>(0u,1u,d,d+1u,6u);
 var rhs=array<f32,5>(q.x,q.y,q.z,q.w,frame.sceneTime);
 var floorVar=array<f32,5>(1e-6,1e-6,1e-4,1e-4,1e-4);
 var l:array<f32,25>;var diag:array<f32,5>;
 for(var i=0u;i<5u;i++){
   rhs[i]-=s.patchMean[idx[i]];
   for(var j=0u;j<=i;j++){
     var v=s.patchCov[patchIndex(idx[i],idx[j])];
     if i<4u{v+=basis[0][i]*basis[0][j]+basis[1][i]*basis[1][j];}
     for(var k=0u;k<j;k++){v-=l[i*5u+k]*l[j*5u+k]*diag[k];}
     if j==i{diag[i]=max(v+floorVar[i],floorVar[i]);}
     else{l[i*5u+j]=v/diag[j];rhs[i]-=l[i*5u+j]*rhs[j];}
   }
 }
 var correction=vec3f(0);var distance2=0.;var density=1.;
 for(var j=5u;j>0u;j--){
   let i=j-1u;
   density*=floorVar[i]/diag[i];
   distance2+=rhs[i]*rhs[i]/diag[i];
   rhs[i]/=diag[i];
   for(var k=i+1u;k<5u;k++){rhs[i]-=l[k*5u+i]*rhs[k];}
   for(var c=0u;c<3u;c++){correction[c]+=s.patchCov[patchIndex(idx[i],7u+c)]*rhs[i];}
 }
 // Bound the extrapolation and leave a finite fallback weight for an
 // isolated sample outside fitted support. Zero-energy trials still count.
 let valid=distance2<=25.&&all(abs(correction)<vec3f(1e20))&&s.directionUpdates>=2u&&s.patchWeight>0.;
 let weight=sqrt(density)*exp(-.5*min(distance2,25.));
 // A traced ray can continue on a miss. Never propagate the presentation
 // fallback or its nonzero weight outside of a component's support.
 if strict{
   if !valid||!(weight>0.){return vec4f(0);}
   return vec4f(max(vec3f(0),s.contribution+correction),weight);
 }
 return vec4f(max(vec3f(0),s.contribution+select(vec3f(0),correction,valid)),max(1e-8,weight));
}
fn patchConditional(s:HistorySample,uv:vec2f,omega:vec3f,outgoing:bool)->vec3f{
 if s.directionUpdates<2u||s.patchWeight<=0.{return s.contribution;}
 return patchRegression(s,uv,omega,outgoing).rgb;
}
fn patchOutgoing(s:HistorySample,q:vec4f)->vec3f{
 if s.directionUpdates<2u||s.patchWeight<=0.{return s.contribution;}
 ${outgoingFit()}
 let valid=distance2<=25.&&all(abs(correction)<vec3f(1e20))&&s.patchWeight>0.;
 return max(vec3f(0),s.contribution+select(vec3f(0),correction,valid));
}
fn patchRadiance(s:HistorySample,p:vec3f,wo:vec3f)->vec3f{
 let base=s.directionDirect+s.directionTransport;
 if s.directionUpdates<2u{return base;}
 let value=patchOutgoing(s,vec4f(patchUV(p,s.faceIdx,s.objectIdx),directionalPack(wo)));
 return max(vec3f(0),base+s.patchGain*(value-s.contribution));
}
fn patchEyeDirection(s:HistorySample)->vec3f{
 let eye=${lensRadius > 0 ? `(viewMatrix*vec4f(s.lens*${lensRadius},0,1)).xyz` : 'viewMatrix[3].xyz'};
 return normalize(eye-s.position);
}
fn directionalSameView(s:HistorySample)->bool{
 return dot(patchEyeDirection(s),s.directionOutgoing)>.999999;
}
fn directionalHasCurrentDirect(s:HistorySample)->bool{return true;}
fn patchSupports(s:HistorySample,wo:vec3f)->bool{
 return s.directionPDF!=0. && (dot(wo,s.directionOutgoing)>select(.9,.9998,s.directionPDF<0.));
}
fn directionalEligible(s:HistorySample)->bool{
 return patchSupports(s,patchEyeDirection(s));
}
fn directionalEligibility(s:HistorySample)->u32{return u32(directionalEligible(s));}
fn directionalPresented(s:HistorySample)->vec3f{
 return patchRadiance(s,s.position,patchEyeDirection(s));
}
fn patchPresentation(s:HistorySample)->vec4f{
 let wo=patchEyeDirection(s);
 let fit=patchRegression(s,patchUV(s.position,s.faceIdx,s.objectIdx),wo,true);
 let base=s.directionDirect+s.directionTransport;
 let value=max(vec3f(0),base+s.patchGain*(fit.rgb-s.contribution));
 return vec4f(value,fit.w*select(1.,s.patchEvidence,s.patchEvidence>0.));
}
fn cacheDirectionalAdd(s:HistorySample){
 if !directionalEligible(s){return;}
 let observation=patchPresentation(s);
 cacheSum+=observation.rgb*observation.w;cacheObservationWeight+=observation.w;cacheWeight+=1.;
}
// Discovery and gap filling already selected a side from the raster cell.
// A hidden receiver can face away from the eye. Seed its outward hemisphere
// so a subsequent hit on this side can find and use the patch.
fn patchSeedOutgoing(position:vec3f,normal:vec3f)->vec3f{
 let eye=viewMatrix[3].xyz-position;
 if dot(normal,eye)>0.{return normalize(eye);}
 return normal;
}
fn directionalInitialize(point:HistorySample)->HistorySample{
 var s=point;let wo=patchSeedOutgoing(point.position,directionalNormal(point));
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

export const patchMergeShader = (
  gi: boolean
) => /*wgsl*/ `fn patchMerge(a:HistorySample,b:HistorySample)->HistorySample{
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
 s.transmitMass=mix(a.transmitMass,b.transmitMass,beta);
 s.transmitGain=mix(a.transmitGain,b.transmitGain,beta);
 s.transmitLight=mix(a.transmitLight,b.transmitLight,beta);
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
`;
