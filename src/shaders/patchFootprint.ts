import { outgoingFit } from './gaussianPatch';

// Approximate the uniform pixel by a Gaussian with the same covariance.
// The two columns map horizontal and vertical film offsets into the joint
// triangle and exit-direction chart, including their cross covariance.
export const footprintShader = /*wgsl*/ `
fn patchFootprintFit(s:HistorySample,q:vec4f,basis:mat2x4f)->vec4f{
 ${outgoingFit(true)}
 let valid=distance2<=25.&&all(abs(correction)<vec3f(1e20))&&s.directionUpdates>=2u&&s.patchWeight>0.;
 let weight=sqrt(density)*exp(-.5*min(distance2,25.));
 return vec4f(max(vec3f(0),s.contribution+select(vec3f(0),correction,valid)),max(1e-8,weight));
}
fn patchFilmRay(pixel:vec2f,lens:vec2f)->Ray{
 let uv=cameraFilmCoordinates(pixel);
 var r=thinLensRay(cameraRayDirection(uv),lens);
 r.pos+=cameraRayPosition(uv);
 return ray_transform(r,viewMatrix);
}
fn patchFilmOffset(r:Ray,x:vec3f,e:vec3f,f:vec3f,n:vec3f)->vec4f{
 let c=dot(n,r.dir);
 if abs(c)<1e-5*length(n){return vec4f(1e8);}
 let t=dot(n,x-r.pos)/c;
 if !(t>0.){return vec4f(1e8);}
 let h=(r.pos-x)+r.dir*t;
 let delta=vec2f(dot(n,cross(h,f)),dot(n,cross(e,h)))/max(1e-30,dot(n,n));
 return vec4f(delta,directionalPack(-r.dir));
}
fn patchFootprint(s:HistorySample,pixel:vec2u,lens:vec2f)->vec4f{
 let uv=patchUV(s.position,s.faceIdx,s.objectIdx);
 var query=vec4f(uv,directionalPack(patchEyeDirection(s)));
 var basis=mat2x4f();
 if s.directionUpdates>1u&&s.patchWeight>0.{
   let tri=faces[s.faceIdx];let world=models[s.objectIdx].world;
   let e=(world*vec4f(tri.e1,0)).xyz;
   let f=(world*vec4f(tri.e2,0)).xyz;
   let n=cross(e,f);
   let center=vec2f(pixel)+.5;
   let a=patchFilmOffset(patchFilmRay(center,lens),s.position,e,f,n);
   let dx=patchFilmOffset(patchFilmRay(center+vec2f(.5,0),lens),s.position,e,f,n)-a;
   let dy=patchFilmOffset(patchFilmRay(center+vec2f(0,.5),lens),s.position,e,f,n)-a;
   let mid=uv+a.xy;
   let extent=abs(dx)+abs(dy);
   // Clip support at chart edges. Fall back to the actual visible sample
   // when linearizing the pixel would blend across a silhouette or seam.
   if all(mid>=extent.xy)&&mid.x+mid.y+abs(dx.x+dx.y)+abs(dy.x+dy.y)<=1.&&
      all(extent.zw<vec2f(.1))&&all(abs(a.zw-query.zw)<vec2f(.1)){
     basis=mat2x4f(dx,dy)*.57735026919;
     query=vec4f(mid,a.zw);
   }
 }
 let fit=patchFootprintFit(s,query,basis);
 let base=s.directionDirect+s.directionTransport;
 return vec4f(max(vec3f(0),base+s.patchGain*(fit.rgb-s.contribution)),fit.w*select(1.,s.patchEvidence,s.patchEvidence>0.));
}
`;
