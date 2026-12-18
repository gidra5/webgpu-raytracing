// Two angular means, two symmetric covariances and Cov(out,in). Each
// endpoint stays in its own octahedral chart. Shared position and scene
// time are conditioned out at the actual anchor before connecting paths.
export const PATH_GAUSSIAN_BYTES = 64;
export const pathGaussianWGSL = /*wgsl*/ `
struct PathGaussian {
 mean:vec4f,
 incident:mat2x2f,
 exit:mat2x2f,
 coupling:mat2x2f,
}
fn pathCov(s:HistorySample,x:u32,y:u32)->f32{
 let i=min(x,y);return s.patchCov[(i*(19u-i))/2u+max(x,y)];
}
fn symmetric2(a:mat2x2f)->mat2x2f{
 let x=max(0.,a[0].x);let y=max(0.,a[1].y);let r=sqrt(x*y);
 let c=clamp(.5*(a[0].y+a[1].x),-r,r);
 return mat2x2f(x,c,c,y);
}
fn pathPrecision(a:mat2x2f,v:f32)->mat2x2f{
 let x=a[0].x+v;let y=a[1].y+v;let c=a[0].y;
 return mat2x2f(y,-c,-c,x)*(1./max(v*v,x*y-c*c));
}
fn pathDistribution(s:HistorySample)->PathGaussian{
 let center=vec4f(directionalPack(s.direction),directionalPack(s.directionOutgoing));
 if s.directionUpdates<2u||s.patchWeight<=0.{
   var single:PathGaussian;single.mean=center;return single;
 }
 let uv=patchUV(s.position,s.faceIdx,s.objectIdx);
 var mean=vec4f(s.patchMean[2],s.patchMean[3],s.patchMean[4],s.patchMean[5]);
 // Sequential scalar conditioning is block Gaussian elimination. The
 // bandwidth on (u,v,time) keeps static and singular patches usable.
 var coord=array<u32,3>(0u,1u,6u);var bandwidth=vec3f(.0004,.0004,1./900.);
 var x=vec3f(uv,frame.sceneTime)-vec3f(s.patchMean[0],s.patchMean[1],s.patchMean[6]);
 var sigma:mat3x3f;var crossBlock:mat3x4f;var cov:mat4x4f;
 for(var j=0u;j<3u;j++){
   for(var i=0u;i<3u;i++){sigma[j][i]=pathCov(s,coord[i],coord[j]);}
   for(var i=0u;i<4u;i++){crossBlock[j][i]=pathCov(s,i+2u,coord[j]);}
 }
 for(var j=0u;j<4u;j++){for(var i=0u;i<4u;i++){cov[j][i]=pathCov(s,i+2u,j+2u);}}
 for(var k=0u;k<3u;k++){
   let inv=1./(max(0.,sigma[k][k])+bandwidth[k]);
   let a=crossBlock[k];let b=sigma[k];
   mean+=a*(x[k]*inv);
   for(var j=0u;j<4u;j++){cov[j]-=a*(a[j]*inv);}
   for(var j=k+1u;j<3u;j++){
     let t=b[j]*inv;
     x[j]-=x[k]*t;sigma[j]-=b*t;crossBlock[j]-=a*t;
   }
 }
 return PathGaussian(clamp(mean,vec4f(-1),vec4f(1)),
  symmetric2(mat2x2f(cov[0].xy,cov[1].xy)),
  symmetric2(mat2x2f(cov[2].zw,cov[3].zw)),mat2x2f(cov[0].zw,cov[1].zw));
}
// The antipodal map swaps the two octahedral axes, with a quadrant
// dependent sign. Linearize around the verified connection direction.
fn pathFlip(d:vec3f)->mat2x2f{
 let s=select(-1.,1.,d.x*d.y>=0.);return mat2x2f(0.,s,s,0.);
}
fn pathJoin(a:PathGaussian,b:PathGaussian,d:vec3f)->PathGaussian{
 let x=directionalPack(d);let y=directionalPack(-d);let j=pathFlip(d);
 // First condition A's outgoing ray on the geometric seam, then condition
 // both distributions on J*(A_out-x) = B_in-y. Preserve cross moments.
 let p=pathPrecision(a.exit,.0025);
 let u=x-a.mean.zw;
 let mi=a.mean.xy+transpose(a.coupling)*p*u;
 let mo=a.mean.zw+a.exit*p*u;
 let vi=a.incident-transpose(a.coupling)*p*a.coupling;
 let vo=symmetric2(a.exit-a.exit*p*a.exit);
 let c=j*(a.coupling-a.exit*p*a.coupling);
 let q=pathPrecision(j*vo*transpose(j)+b.incident,.0001);
 let e=b.mean.xy-y-j*(mo-x);
 let m=vec4f(mi+transpose(c)*q*e,b.mean.zw-b.coupling*q*e);
 return PathGaussian(clamp(m,vec4f(-1),vec4f(1)),
   symmetric2(vi-transpose(c)*q*c),symmetric2(b.exit-b.coupling*q*transpose(b.coupling)),
   b.coupling*q*c);
}
// Posterior for the connecting ray in the receiver chart. Each term is
// positive semidefinite. A singleton at either end has no angular extent.
fn seamCovariance(a:PathGaussian,b:PathGaussian,d:vec3f)->vec3f{
 let j=pathFlip(d);
 let v=symmetric2(j*(a.exit-a.exit*pathPrecision(a.exit,.0025)*a.exit)*transpose(j));
 let u=symmetric2(v-v*pathPrecision(v+b.incident,.0001)*v);
 if b.incident[0].x+b.incident[1].y<=0.{return vec3f(0);}
 return vec3f(u[0],u[1].y);
}
fn pathMismatch(a:PathGaussian,b:PathGaussian,d:vec3f)->f32{
 let x=directionalPack(d)-a.mean.zw;let y=directionalPack(-d)-b.mean.xy;
 return dot(x,pathPrecision(a.exit,.0025)*x)+dot(y,pathPrecision(b.incident,.0625)*y);
}
`;
