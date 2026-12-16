import { patchLayout } from '../gaussian';
import type { ReconstructionOptions } from '../store';

// Differentiate the Gaussian conditional mean at fixed scene time. Factor
// the same regularized covariance once for both image-space displacements.
function patchSlopes(words: number, offset: number) {
  const f = patchLayout(words);
  return /* wgsl */ `
fn domainFloat(p:u32,k:u32)->f32{return bitcast<f32>(pointPoolRecordWord(p,k));}
fn domainRGB(p:u32,k:u32)->vec3f{
  return vec3f(domainFloat(p,k),domainFloat(p,k+1u),domainFloat(p,k+2u));
}
fn domainCov(p:u32,i:u32,j:u32)->f32{
  let a=min(i,j);
  return domainFloat(p,${f.covariance}u+a*(19u-a)/2u+max(i,j));
}
fn domainDir(v:vec3f)->vec2f{
  let d=v.xy/max(1e-30,abs(v.x)+abs(v.y)+abs(v.z));
  return select(d,(1.-abs(d.yx))*select(vec2f(-1),vec2f(1),d>=vec2f(0)),v.z<0.);
}
fn domainFit(pixel:u32,s:HistorySample,q:array<HistorySample,2>,base:vec3f)->array<vec4f,2>{
  var fitted:array<vec4f,2>;
  let p=presentedCacheWords[${offset}u+pixel];
  if p>=pointPool.capacity{return fitted;}
  let mass=domainFloat(p,${f.mass}u);
  let n=mass*mass/max(1e-20,domainFloat(p,${f.mass2}u));
  if !(n>1.01){return fitted;}
  let f=faces[s.faceIdx];let m=models[s.objectIdx].inverseWorld;
  let normal=cross(f.e1,f.e2);let norm=dot(normal,normal);
  if !(norm>1e-25){return fitted;}
  let eye=viewMatrix[3].xyz;
  var rhs:array<vec2f,5>;
  for(var a=0u;a<2u;a++){
    if q[a].birth==0u||q[a].objectIdx!=s.objectIdx||q[a].faceIdx!=s.faceIdx{continue;}
    let dp=(m*vec4f(q[a].position-s.position,0)).xyz;
    rhs[0][a]=dot(cross(dp,f.e2),normal)/norm;
    rhs[1][a]=dot(cross(f.e1,dp),normal)/norm;
    let dw=domainDir(eye-q[a].position)-domainDir(eye-s.position);
    rhs[2][a]=dw.x;rhs[3][a]=dw.y;
    // rhs[4] is zero. Both points are evaluated at the same time.
  }
  let axes=array<u32,5>(0u,1u,4u,5u,6u);
  let floors=array<f32,5>(1e-6,1e-6,1e-4,1e-4,1e-4);
  var l:array<f32,25>;var diag:array<f32,5>;
  for(var i=0u;i<5u;i++){
    for(var j=0u;j<=i;j++){
      var v=domainCov(p,axes[i],axes[j]);
      for(var k=0u;k<j;k++){v-=l[i*5u+k]*l[j*5u+k]*diag[k];}
      if j==i{diag[i]=max(v+floors[i],floors[i]);}
      else{l[i*5u+j]=v/diag[j];rhs[i]-=l[i*5u+j]*rhs[j];}
    }
  }
  var distance2=vec2f(0);var slopes:array<vec3f,2>;
  for(var k=5u;k>0u;k--){
    let i=k-1u;
    distance2+=rhs[i]*rhs[i]/diag[i];
    rhs[i]/=diag[i];
    for(var j=i+1u;j<5u;j++){rhs[i]-=l[j*5u+i]*rhs[j];}
    let cov=vec3f(domainCov(p,axes[i],7u),domainCov(p,axes[i],8u),domainCov(p,axes[i],9u));
    slopes[0]+=cov*rhs[i].x;slopes[1]+=cov*rhs[i].y;
  }
  let gain=domainRGB(p,${f.gain}u);
  // Variance of dL - incident*dG, using the joint rate distribution.
  // Compare one nominal 60 Hz step of uncertainty with the local signal.
  let incident=domainRGB(p,4u);
  let vG=domainRGB(p,${f.temporal + 6}u);let vL=domainRGB(p,${f.temporal + 9}u);
  let crossGL=domainRGB(p,${f.temporal + 12}u);
  let variance=max(vec3f(0),vL+incident*(incident*vG-2.*crossGL));
  let reliability=(n-1.)/(n+1.)/(1.+length(sqrt(variance))/(60.*max(.01,length(base))));
  for(var a=0u;a<2u;a++){
    let rgb=gain*slopes[a];
    if q[a].faceIdx==s.faceIdx&&distance2[a]<=25.&&all(abs(rgb)<vec3f(65000.)){
      fitted[a]=vec4f(rgb,reliability/(1.+.1*distance2[a]));
    }
  }
  return fitted;
}
`;
}

export function domainEdgeShader(
  o: ReconstructionOptions,
  words: number,
  offset?: number
) {
  return /* wgsl */ `
${offset === undefined ? '' : patchSlopes(words, offset)}
// Store each undirected edge once, oriented toward increasing x or y.
// The fourth component is the strength of its constraint.
fn domainEdges(id:vec3u,pixel:u32,s:HistorySample,raw:vec4f){
  domainField[pixel]=vec4u(0);
  if !(raw.w>0.)||s.birth==0u||s.objectIdx==MISS_OBJECT{return;}
  let base=raw.rgb/max(1.,raw.w);
  let n=normalAt(s);
  let footprint=max(1e-5,length(s.position-viewMatrix[3].xyz)/f32(min(viewport.x,viewport.y)));
  var q:array<HistorySample,2>;var delta:array<vec3f,2>;var trust:array<f32,2>;
  for(var a=0u;a<2u;a++){
    var xy=id.xy;xy[a]++;
    if any(xy>=viewport){continue;}
    let sample=textureLoad(rawImage,xy,id.z);if !(sample.w>0.){continue;}
    let other=representative(index(xy,id.z));
    if other.birth==0u||s.objectIdx!=other.objectIdx||s.frontFace!=other.frontFace{continue;}
    let v=other.position-s.position;
    if dot(n,normalAt(other))<.95||abs(dot(n,v))>.5*footprint||length(v)>6.*footprint{continue;}
    let color=sample.rgb/max(1.,sample.w);
    let diff=color-base;
    let relative=length(diff)/max(.01,max(length(color),length(base)));
    let t=relative/f32(${o.poissonContrast});
    // A robust, soft-thresholded difference supplies the prior for singletons
    // and other renderers. Large contrasts keep their measured gradient.
    let w=1./(1.+t*t*t*t);
    delta[a]=diff*(1.-w);
    trust[a]=w;
    q[a]=other;
  }
  if trust[0]<=0.&&trust[1]<=0.{return;}
  ${offset === undefined ? '' : `let fit=domainFit(pixel,s,q,base);`}
  var packed=vec4u(0);
  for(var a=0u;a<2u;a++){
    if trust[a]<=0.{continue;}
    var g=delta[a];
    ${offset === undefined ? '' : `g=mix(g,fit[a].rgb,fit[a].w*trust[a]);`}
    if !all(abs(g)<vec3f(65000.)){continue;}
    packed[2u*a]=pack2x16float(g.xy);
    packed[2u*a+1u]=pack2x16float(vec2f(g.z,trust[a]));
  }
  domainField[pixel]=packed;
}
`;
}

// Damped Jacobi on the screened Poisson system. Every edge participates in
// two equations with opposite signs. The unfiltered anchor stays immutable.
export function poissonShader(screen: number) {
  return /* wgsl */ `
 @compute @workgroup_size(8,8)
 fn main(@builtin(global_invocation_id) id:vec3u){
   let size=textureDimensions(inputImage);
   if any(id.xy>=size){return;}
   let pixel=id.x+size.x*(id.y+size.y*id.z);
   let raw=textureLoad(rawImage,id.xy,id.z);
   let anchor=raw.rgb/max(1.,raw.w);
   if !(raw.w>0.){textureStore(outputImage,id.xy,id.z,vec4f(anchor,-1.));return;}
   let center=textureLoad(inputImage,id.xy,id.z);
   var weight=f32(${screen});var sum=anchor*weight;
   for(var j=0u;j<4u;j++){
     let axis=j&1u;let forward=j<2u;
     var xy=vec2i(id.xy);xy[axis]+=select(-1,1,forward);
     if any(xy<vec2i(0))||any(xy>=vec2i(size)){continue;}
     let idx=u32(xy.x)+size.x*(u32(xy.y)+size.y*id.z);
     let edge=domainField[select(idx,pixel,forward)];
     let zw=unpack2x16float(edge[2u*axis+1u]);
     if zw.y<=0.{continue;}
     let g=vec3f(unpack2x16float(edge[2u*axis]),zw.x);
     sum+=zw.y*(textureLoad(inputImage,xy,id.z).rgb+select(g,-g,forward));
     weight+=zw.y;
   }
   let result=max(vec3f(0),mix(center.rgb,sum/weight,.8));
   textureStore(outputImage,id.xy,id.z,vec4f(result,0.));
 }
 `;
}
