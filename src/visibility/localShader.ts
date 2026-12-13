import type { visibilityLayout } from './types';

/** Addressed query only. Models are emitted and quad-exchanged directly by
 * the G-buffer fragment shader; there are no local compute build entries. */
export function localVisibilityShader(
  layout: ReturnType<typeof visibilityLayout>
) {
  return /*wgsl*/ `
struct VLLocal { edge:VDBoundary, plane:vec4f, center:vec4f, bounds:VDBounds }
@compute @workgroup_size(64) fn vlQuery(@builtin(global_invocation_id) id:vec3u){
 let i=id.x+id.y*65535u*64u;if i>=vdConfig.count{return;}
 let q=vdQueries[i];let cell=bitcast<u32>(q.b.w);var result:VDResult;
 result.value=vec4f(-1.,0.,3.402823e38,bitcast<f32>(225u));result.identity=vec4u(0xffffffffu);
 if cell>=${layout.cells}u{vdResults[i]=result;return;}
 let m=vlRasterModel(q);let state=m.edge.identity.w;
 if state==0u||state==3u{if state==3u{result.value.w=bitcast<f32>(227u|select(0u,8u,m.edge.inside.w>0.));}vdResults[i]=result;return;}
 var a=q.a.xyz;var b=q.b.xyz;let delta=b-a;let lengthD=length(delta);
 if !(lengthD>1e-8){result.value.w=bitcast<f32>(229u);vdResults[i]=result;return;}
 let direction=delta/lengthD;
 if dot(q.normalA.xyz,q.normalA.xyz)>.5{a=offsetRay(a,select(-q.normalA.xyz,q.normalA.xyz,dot(q.normalA.xyz,direction)>=0.));}
 if dot(q.normalB.xyz,q.normalB.xyz)>.5{b=offsetRay(b,select(q.normalB.xyz,-q.normalB.xyz,dot(q.normalB.xyz,direction)>=0.));}
 let d=b-a;let divisor=dot(m.plane.xyz,d);
 if abs(divisor)<1e-8||q.a.w>m.center.w{vdResults[i]=result;return;}
 let t=(m.plane.w-dot(m.plane.xyz,a))/divisor;let hit=a+t*d;
 if t<=1e-5||t>=1.-1e-5||any(hit<m.bounds.lo.xyz)||any(hit>m.bounds.hi.xyz){vdResults[i]=result;return;}
 var flags=65u;var visible=0.;
 if state==1u{result.value=vec4f(0.,0.,3.402823e38,bitcast<f32>(flags|select(0u,32u,q.a.w==0.)));vdResults[i]=result;return;}
 result.identity=m.edge.identity;let closest=vdClosest(a,b,m.edge);visible=select(0.,1.,dot(hit-m.edge.a.xyz,m.edge.inside.xyz)<0.);
 result.a=m.edge.a;result.b=m.edge.b;result.value=vec4f(visible,visible,closest.distance,0);result.detail=vec4f(closest.signed,closest.s,closest.t,0);
 if q.a.w>0.&&closest.valid&&((closest.signed>=0.)==(visible==1.)){
  let u=clamp(closest.signed/q.a.w,-1.,1.);let root=sqrt(max(0.,1.-u*u));result.value.y=.5+(asin(u)+u*root)/3.141592653589793;
  let derivative=2.*root/(3.141592653589793*q.a.w);result.ga=vec4f(closest.n*derivative*(1.-closest.s),0);result.gb=vec4f(closest.n*derivative*closest.s,0);
 }else{flags|=32u;}
 result.value.w=bitcast<f32>(flags);vdResults[i]=result;
}
`;
}
