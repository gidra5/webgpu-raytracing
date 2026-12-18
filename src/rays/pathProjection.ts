// Condition a connection on the camera-side branch, then intersect the
// required direction with the donor chart. The stored displacement is a
// barycentric offset. It follows deformation without moving the anchor.
export const pathProjectionWGSL = /*wgsl*/ `
fn pathBasis(s:HistorySample)->mat2x3f{
 let f=faces[s.faceIdx];let m=models[s.objectIdx].world;
 return mat2x3f((m*vec4f(f.e1,0)).xyz,(m*vec4f(f.e2,0)).xyz);
}
fn shiftedOrigin(s:HistorySample,offset:vec2f)->vec3f{
 if all(offset==vec2f(0)){return s.position;}
 return s.position+pathBasis(s)*offset;
}
// Return the hit in chart coordinates, or a negative distance on failure.
fn projectSeam(x:vec3f,basis:mat2x3f,uv:vec2f,eye:vec3f,wi:vec3f)->vec3f{
 let n=cross(basis[0],basis[1]);let den=dot(wi,n);
 if !(abs(den)>1e-6*length(n)){return vec3f(0,0,-1);}
 let t=dot(n,x-eye)/den;
 let q=eye+t*wi-x;
 let local=vec2f(dot(n,cross(q,basis[1])),dot(n,cross(basis[0],q)))/dot(n,n);
 let hit=uv+local;
 if !all(hit>=vec2f(0))||hit.x+hit.y>1.{return vec3f(0,0,-1);}
 return vec3f(local,t);
}
fn donorShift(p:HistorySample,q:HistorySample)->vec2f{
 if q.directionPDF>=0.||p.directionPDF<0.||p.directionUpdates<2u{return vec2f(0);}
 let m=directionalSurface(q);
 let uv=patchUV(p.position,p.faceIdx,p.objectIdx);
 let basis=pathBasis(p);
 let metric=pathPrecision(symmetric2(mat2x2f(pathCov(p,0u,0u),pathCov(p,0u,1u),pathCov(p,0u,1u),pathCov(p,1u,1u))),1e-7);
 var best=9.;var offset=vec2f(0);
 for(var branch=0u;branch<2u;branch++){
   if branch==1u&&!splitGlass(q){break;}
   let refracts=(q.directionPDF== -2.)!=(branch==1u);
   let wi=specularDirection(m.normal,q.directionOutgoing,m.eta,refracts);
   if dot(wi,wi)<.5{continue;}
   let shift=projectSeam(p.position,basis,uv,q.position,wi);
   if !(shift.z>1e-5&&dot(-wi,p.directionOutgoing)>.98){continue;}
   let cost=dot(shift.xy,metric*shift.xy);
   if cost<best{best=cost;offset=shift.xy;}
 }
 return offset;
}
// Local affine response in (u,v,wo.x,wo.y,time). Eliminate one coordinate
// at a time, tracking the squared Mahalanobis displacement.
struct ExitFit {shift:vec3f,moments:array<f32,16>}
fn exitAdjustment(s:HistorySample,duv:vec2f,wo:vec3f,seam:vec3f)->ExitFit{
 var result:ExitFit;
 if s.directionPDF<0.||s.directionUpdates<2u||s.patchWeight<=0.{return result;}
 let a=directionalPack(wo)-directionalPack(s.directionOutgoing);
 let dt=frame.sceneTime-s.patchMean[6];
 var delta=array<f32,5>(duv.x,duv.y,a.x,a.y,dt);
 var axis=array<u32,5>(0u,1u,4u,5u,6u);
 var width=array<f32,5>(1e-7,1e-7,1e-4,1e-4,.001);
 var l:array<f32,25>;var v:array<vec3f,5>;var d:array<f32,5>;
 var value=vec3f(0);var radius=0.;
 for(var i=0u;i<5u;i++){
   let k=axis[i];var c=vec3f(pathCov(s,k,7u),pathCov(s,k,8u),pathCov(s,k,9u));
   for(var j=0u;j<=i;j++){
      var t=pathCov(s,k,axis[j]);
      for(var h=0u;h<j;h++){t-=l[5u*i+h]*l[5u*j+h]*d[h];}
      if i==j{d[i]=width[i]+max(0.,t);}
      else{
        let f=t/d[j];l[5u*i+j]=f;
        delta[i]-=f*delta[j];c-=f*v[j];
      }
   }
   v[i]=c;value+=c*(delta[i]/d[i]);radius+=delta[i]*delta[i]/d[i];
 }
 if radius>25.||!all(abs(value)<vec3f(1e18)){return result;}
 result.shift=s.patchGain*max(-s.contribution,value);
 // Differentiate the triangular solve with respect to wo. UV and time
 // are fixed by this seam. Its angular distribution is in the receiver's
 // opposite chart. Push it through the affine map and retain Cov(wi,RGB).
 let dy=v[3]/d[3]-v[4]*(l[23]/d[4]);
 let dx=v[2]/d[2]-dy*l[17]-v[4]*(l[22]/d[4]);
 let j=mat2x3f(s.patchGain*dx,s.patchGain*dy)*pathFlip(wo);
 let crossMoment=j*mat2x2f(seam.x,seam.y,seam.y,seam.z);
 let mapped=crossMoment*transpose(j);
 var offset=6u;
 for(var i=0u;i<3u;i++){
   result.moments[i]=crossMoment[0][i];result.moments[3u+i]=crossMoment[1][i];
   for(var k=i;k<3u;k++){
     var residual=pathCov(s,7u+i,7u+k);
     for(var h=0u;h<5u;h++){residual-=v[h][i]*v[h][k]/d[h];}
     if i==k{residual=max(0.,residual);}
     let c=s.patchGain[i]*s.patchGain[k]*residual+mapped[i][k];
     if !(abs(c)<1e28){return ExitFit();}
     result.moments[offset]=c;offset++;
   }
 }
 return result;
}
`;
