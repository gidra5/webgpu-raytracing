/** Flat specular interfaces use exact ray geometry, in the existing 84-word
 * coefficient payload. Curved/continuous events retain the local jet model. */
export const planarPathTypesWGSL = /*wgsl*/ `
const OPTICAL_PLANAR_MAGIC=0x504c4e31u;
const OPTICAL_PLANAR_WEIGHT_MAGIC=0x50575431u;
// Only fresh scratch event headers carry this immutable escape tag. Stable
// decode strips it; terminal kind 2 (escape) / 3 (roulette) persists in data.
const OPTICAL_ENVIRONMENT_TAG=0x100u;
const OPTICAL_ROULETTE_TAG=0x200u;
fn planarTerminationKind(event:u32)->u32{return select(select(0u,3u,(event&OPTICAL_ROULETTE_TAG)!=0u),2u,(event&OPTICAL_ENVIRONMENT_TAG)!=0u);}
fn opticalIsPlanar(m:OpticalPath)->bool{return (m.signature&0x80000000u)!=0u&&m.data[83]==OPTICAL_PLANAR_MAGIC&&m.data[0]>0u&&m.data[0]<=18u;}
`;

/** Visibility belongs to scene validation, outside the geometry-only solver.
 * Offsetting both endpoints excludes their own triangles without skipping a
 * relative fraction of the segment, which would miss nearby occluders. */
export const planarVisibilityWGSL = /*wgsl*/ `
fn planarSegmentVisible(p:vec3f,n:vec3f,d:vec3f,endpoint:vec3f,targetNormal:vec3f)->bool{
  let origin=offsetRay(p,select(-n,n,dot(n,d)>=0.));
  let end=offsetRay(endpoint,select(targetNormal,-targetNormal,dot(targetNormal,d)>=0.));
  let limit=dot(end-origin,d);return limit>0.&&!sceneAnyHit(Ray(origin,d),limit);
}
fn planarPrefixVisible(model:OpticalPath,position:vec3f,outgoing:vec3f)->bool{
  if !opticalIsPlanar(model){return false;}
  var p=position;var d=-outgoing;var previousNormal=vec3f(0);
  for(var k=0u;k<model.data[0];k++){
    let face=model.data[1u+k*3u];let packed=model.data[2u+k*3u];let object=packed&0x0fffffffu;let side=packed>>31u;let event=(packed>>28u)&7u;
    let n=planarNormal(face,object,side);let denominator=dot(d,n);if denominator>=-1e-5{return false;}
    if k>0u{
      let travel=dot(planarPoint(face,object)-p,n)/denominator;if travel<=1e-5{return false;}
      let next=p+travel*d;if !planarSegmentVisible(p,previousNormal,d,next,n){return false;}p=next;
    }
    previousNormal=n;
    if event==3u{let material=materials[faces[face].materialIdx];let eta=select(max(1.0001,material.ior),1./max(1.0001,material.ior),side!=0u);let next=refract(d,n,eta);if dot(next,next)<.5{return false;}d=normalize(next);}
    else{d=reflect(d,n);}
  }
  // A roulette-terminated observation has no terminal scene segment. Its
  // zero suffix is still a real observation and must not be mistaken for sky.
  if model.data[60]==0u||model.data[60]==3u{return true;}
  if model.data[60]==2u{return !sceneAnyHit(Ray(offsetRay(p,select(-previousNormal,previousNormal,dot(previousNormal,d)>=0.)),d),f32max);}
  let face=model.data[58];let packed=model.data[59];let object=packed&0x7fffffffu;let n=planarNormal(face,object,packed>>31u);
  let denominator=dot(d,n);if denominator>=-1e-5{return false;}
  let anchor=bitcast<vec3f>(vec3u(model.data[55],model.data[56],model.data[57]));let travel=dot(anchor-p,n)/denominator;if travel<=1e-5{return false;}
  let endpoint=p+travel*d;
  return planarOnFace(endpoint,face,object)&&planarSegmentVisible(p,previousNormal,d,endpoint,n);
}
fn planarVisible(model:OpticalPath,position:vec3f,outgoing:vec3f)->bool{return model.data[60]!=0u&&planarPrefixVisible(model,position,outgoing);}
`;
export const planarPathWGSL = /*wgsl*/ `
fn planarNormal(face:u32,object:u32,side:u32)->vec3f{
  let f=faces[face];let m=models[object].inverseWorld;return normalize(transpose(mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz))*f.plane.xyz)*select(-1.,1.,side!=0u);
}
fn planarInterface(face:u32,object:u32,event:u32)->bool{
  let f=faces[face];let m=materials[f.materialIdx];
  if event<1u||event>3u||object>=0x10000000u||any(m.textureLayers>=vec4i(0)){return false;}
  if event==1u&&(m.metallic<1.||m.transmission>0.||m.roughness>.001){return false;}
  if event>1u&&m.transmission<=0.{return false;}
  if u32(lightingParameters.shading.y)==1u{
    let geometric=normalize(f.plane.xyz);
    for(var k=0u;k<3u;k++){let n=faceVertexNormal(f,k);if dot(n,n)<1e-20||dot(normalize(n)-geometric,normalize(n)-geometric)>1e-12{return false;}}
  }return true;
}
fn planarBary(p:vec3f,face:u32,object:u32)->vec3f{
  let f=faces[face];let q=(models[object].inverseWorld*vec4f(p,1)).xyz-f.p0;
  let xx=dot(f.e1,f.e1);let xy=dot(f.e1,f.e2);let yy=dot(f.e2,f.e2);let det=xx*yy-xy*xy;
  if det<=1e-25{return vec3f(-1);}let uv=vec2f(dot(q,yy*f.e1-xy*f.e2),dot(q,xx*f.e2-xy*f.e1))/det;return vec3f(uv,1.-uv.x-uv.y);
}
fn planarPoint(face:u32,object:u32)->vec3f{return (models[object].world*vec4f(faces[face].p0,1)).xyz;}
fn planarOnFace(p:vec3f,face:u32,object:u32)->bool{
  return abs(dot(p-planarPoint(face,object),planarNormal(face,object,1u)))<=2e-5*max(1.,length(p))&&all(planarBary(p,face,object)>=vec3f(-2e-6));
}
// Derived reference-query throughput occupies unused inline words, outside
// the path's merge identity (0..62). It excludes the root event and contains
// no roulette or accumulated-observation compensation.
fn planarHasReference(model:OpticalPath)->bool{return model.data[82]==OPTICAL_PLANAR_WEIGHT_MAGIC;}
fn planarCacheReference(model:OpticalPath,weight:vec3f)->OpticalPath{
  var m=model;m.data[82]=0u;
  if opticalIsPlanar(m)&&all(abs(weight)<vec3f(3.402823e38)){m.data[64]=bitcast<u32>(weight.x);m.data[65]=bitcast<u32>(weight.y);m.data[66]=bitcast<u32>(weight.z);m.data[82]=OPTICAL_PLANAR_WEIGHT_MAGIC;}
  return m;
}
fn planarRoot(s:HistorySample)->OpticalPath{
  var m:OpticalPath;let event=s.optical.event;if !planarInterface(s.faceIdx,s.objectIdx,event){return m;}
  m.signature=0x80000000u|max(1u,((s.faceIdx*0x9e3779b9u)^(s.objectIdx*0x85ebca6bu)^event)&0x7fffffffu);
  m.radius=.025;m.event=event;m.data[0]=1u;m.data[1]=s.faceIdx;m.data[2]=s.objectIdx|(event<<28u)|(s.frontFace<<31u);m.data[3]=bitcast<u32>(s.directionPDF);m.data[83]=OPTICAL_PLANAR_MAGIC;return planarCacheReference(m,vec3f(1));
}
fn planarAppend(model:OpticalPath,face:u32,object:u32,side:u32,event:u32,pdf:f32,local:vec3f)->OpticalPath{
  var m=model;m.data[82]=0u;let count=m.data[0];if !opticalIsPlanar(m)||count>=18u||!planarInterface(face,object,event)||any(local!=vec3f(0)){m.signature=0u;return m;}
  m.data[1u+count*3u]=face;m.data[2u+count*3u]=object|(event<<28u)|(side<<31u);m.data[3u+count*3u]=bitcast<u32>(pdf);m.data[0]++;m.data[60]=0u;
  m.signature=0x80000000u|max(1u,((m.signature*0x01000193u)^face^(object*0x9e3779b9u)^(event<<24u))&0x7fffffffu);return m;
}
fn planarAnchor(model:OpticalPath,point:vec3f,face:u32,object:u32,side:u32,kind:u32)->OpticalPath{
  var m=model;m.data[55]=bitcast<u32>(point.x);m.data[56]=bitcast<u32>(point.y);m.data[57]=bitcast<u32>(point.z);m.data[58]=face;m.data[59]=object|(side<<31u);m.data[60]=kind;return m;
}
struct PlanarRay{valid:bool,origin:vec3f,direction:vec3f,weight:vec3f,rootDirection:vec3f,rootWeight:vec3f,pu:vec3f,pv:vec3f,du:vec3f,dv:vec3f}
fn planarNormalizeDerivative(v:vec3f,d:vec3f)->vec3f{let n=normalize(v);return (d-n*dot(n,d))/length(v);}
fn planarWalk(model:OpticalPath,position:vec3f,outgoing:vec3f,pu:vec3f,pv:vec3f,du:vec3f,dv:vec3f,bounds:bool)->PlanarRay{
  var r:PlanarRay;r.origin=position;r.direction=-outgoing;r.weight=vec3f(1);r.pu=pu;r.pv=pv;r.du=du;r.dv=dv;
  for(var k=0u;k<model.data[0];k++){
    let face=model.data[1u+k*3u];let packed=model.data[2u+k*3u];let object=packed&0x0fffffffu;let side=packed>>31u;let event=(packed>>28u)&7u;let pdf=abs(bitcast<f32>(model.data[3u+k*3u]));
    if !planarInterface(face,object,event)||pdf<1e-20{return r;}
    let n=planarNormal(face,object,side);let den=dot(r.direction,n);if den>=-1e-5{return r;}
    if k>0u{
      let travel=dot(planarPoint(face,object)-r.origin,n)/den;if travel<=1e-5{return r;}
      let tu=-(dot(r.pu,n)+travel*dot(r.du,n))/den;let tv=-(dot(r.pv,n)+travel*dot(r.dv,n))/den;
      r.pu+=tu*r.direction+travel*r.du;r.pv+=tv*r.direction+travel*r.dv;r.origin+=travel*r.direction;
    }
    if bounds&&!planarOnFace(r.origin,face,object){return r;}
    let material=materials[faces[face].materialIdx];var weight=material.color;
    if event==3u{
      let eta=select(max(1.0001,material.ior),1./max(1.0001,material.ior),side!=0u);let c=-den;let sin2=eta*eta*(1.-c*c);if sin2>=1.-1e-5{return r;}
      let ct=sqrt(1.-sin2);let cu=-dot(r.du,n);let cv=-dot(r.dv,n);let rs=(eta*c-ct)/(eta*c+ct);let rp=(c-eta*ct)/(c+eta*ct);let f=.5*(rs*rs+rp*rp);
      let direction=eta*r.direction+(eta*c-ct)*n;
      r.du=planarNormalizeDerivative(direction,eta*r.du+(eta-eta*eta*c/ct)*cu*n);r.dv=planarNormalizeDerivative(direction,eta*r.dv+(eta-eta*eta*c/ct)*cv*n);r.direction=normalize(direction);
      weight=material.color*(eta*eta*material.transmission*(1.-f)/pdf);
    }else{
      if event==2u{
        let eta=select(max(1.0001,material.ior),1./max(1.0001,material.ior),side!=0u);let c=-den;let sin2=eta*eta*(1.-c*c);var f=1.;
        if sin2<1.-1e-5{let ct=sqrt(1.-sin2);let rs=(eta*c-ct)/(eta*c+ct);let rp=(c-eta*ct)/(c+eta*ct);f=.5*(rs*rs+rp*rp);}else if sin2<1.+1e-5{return r;}
        weight=vec3f(material.transmission*f/pdf);
      }
      r.direction=reflect(r.direction,n);r.du=reflect(r.du,n);r.dv=reflect(r.dv,n);
    }
    if k==0u{r.rootDirection=r.direction;r.rootWeight=weight;}else{r.weight*=weight;}
  }r.valid=true;return r;
}
fn planarRay(model:OpticalPath,position:vec3f,outgoing:vec3f)->PlanarRay{return planarWalk(model,position,outgoing,vec3f(0),vec3f(0),vec3f(0),vec3f(0),true);}
fn planarAligned(model:OpticalPath,ray:PlanarRay)->bool{
  if model.data[60]==0u{return false;}let anchor=bitcast<vec3f>(vec3u(model.data[55],model.data[56],model.data[57]));var d=anchor;if model.data[60]==1u{d-=ray.origin;}
  if dot(d,d)<1e-12{return false;}let delta=normalize(d)-ray.direction;return dot(delta,delta)<1e-8;
}
struct PlanarReference{weight:vec3f,valid:bool}
fn planarReference(s:HistorySample,bounds:bool)->PlanarReference{
  if planarHasReference(s.optical){return PlanarReference(bitcast<vec3f>(vec3u(s.optical.data[64],s.optical.data[65],s.optical.data[66])),true);}
  let ray=planarWalk(s.optical,s.position,s.directionOutgoing,vec3f(0),vec3f(0),vec3f(0),vec3f(0),bounds);return PlanarReference(ray.weight,ray.valid);
}
fn planarPayloadWeight(s:HistorySample,mapped:PlanarRay)->vec3f{
  let original=planarReference(s,true);var compensation=vec3f(1);
  for(var c=0u;c<3u;c++){if abs(original.weight[c])>1e-12{compensation[c]=s.connection.weight[c]/original.weight[c];}}
  return mapped.weight*compensation;
}
struct PlanarProjection{valid:bool,position:vec3f,outgoing:vec3f,ray:PlanarRay}
struct PlanarResidual{valid:bool,error:vec2f,j0:vec2f,j1:vec2f,ray:PlanarRay}
fn planarResidual(model:OpticalPath,p:vec3f,camera:vec3f,pu:vec3f,pv:vec3f,anchor:vec3f,axis:vec3f,basis:mat3x3f)->PlanarResidual{
  var result:PlanarResidual;let v=p-camera;if dot(v,v)<1e-12{return result;}let d=normalize(v);
  var ray=planarWalk(model,p,-d,pu,pv,planarNormalizeDerivative(v,pu),planarNormalizeDerivative(v,pv),false);if !ray.valid{return result;}
  let den=dot(ray.direction,axis);if abs(den)<1e-5{return result;}let travel=dot(anchor-ray.origin,axis)/den;if travel<0.{return result;}
  let tu=-(dot(ray.pu,axis)+travel*dot(ray.du,axis))/den;let tv=-(dot(ray.pv,axis)+travel*dot(ray.dv,axis))/den;
  let q=ray.origin+travel*ray.direction-anchor;let qu=ray.pu+tu*ray.direction+travel*ray.du;let qv=ray.pv+tv*ray.direction+travel*ray.dv;
  result.error=vec2f(dot(q,basis[0]),dot(q,basis[1]));result.j0=vec2f(dot(qu,basis[0]),dot(qu,basis[1]));result.j1=vec2f(dot(qv,basis[0]),dot(qv,basis[1]));result.ray=ray;result.valid=true;return result;
}
fn planarSolve(s:HistorySample,camera:vec3f,bounds:bool)->PlanarProjection{
  var r:PlanarProjection;if !opticalIsPlanar(s.optical)||s.optical.data[60]==0u{return r;}
  let model=s.optical;let anchor=bitcast<vec3f>(vec3u(model.data[55],model.data[56],model.data[57]));let finite=model.data[60]==1u;
  var virtualAnchor=anchor;var mirrors=true;
  for(var k=model.data[0];k>0u;k--){
    let packed=model.data[2u+(k-1u)*3u];let event=(packed>>28u)&7u;let face=model.data[1u+(k-1u)*3u];let object=packed&0x0fffffffu;let n=planarNormal(face,object,1u);
    if event==3u{mirrors=false;if !finite{let material=materials[faces[face].materialIdx];let eta=select(max(1.0001,material.ior),1./max(1.0001,material.ior),(packed>>31u)!=0u);let reversed=refract(-virtualAnchor,-planarNormal(face,object,packed>>31u),1./eta);if dot(reversed,reversed)<.5{return r;}virtualAnchor=-normalize(reversed);}}
    else if finite{virtualAnchor-=2.*dot(virtualAnchor-planarPoint(face,object),n)*n;}else{virtualAnchor=reflect(virtualAnchor,n);}
  }
  let face=model.data[1];let object=model.data[2]&0x0fffffffu;let n=planarNormal(face,object,1u);
  var d=virtualAnchor;if finite{d-=camera;}if dot(d,d)<1e-12{return r;}d=normalize(d);let den=dot(d,n);if abs(den)<1e-5{return r;}
  let travel=dot(planarPoint(face,object)-camera,n)/den;if travel<=1e-5{return r;}var p=camera+travel*d;
  if finite&&!mirrors{
    let root=faces[face];let world=models[object].world;let pu=(world*vec4f(root.e1,0)).xyz;let pv=(world*vec4f(root.e2,0)).xyz;
    let axis=planarNormal(model.data[58],model.data[59]&0x7fffffffu,1u);let basis=opticalBasis(axis);
    for(var iteration=0u;iteration<10u;iteration++){
      let e=planarResidual(model,p,camera,pu,pv,anchor,axis,basis);if !e.valid{return r;}if dot(e.error,e.error)<1e-12{break;}
      let det=e.j0.x*e.j1.y-e.j1.x*e.j0.y;if abs(det)<1e-15{return r;}
      let step=vec2f(e.j1.y*e.error.x-e.j1.x*e.error.y,-e.j0.y*e.error.x+e.j0.x*e.error.y)/det;
      var accepted=false;var scale=1.;for(var attempt=0u;attempt<5u;attempt++){
        let candidate=p-scale*(pu*step.x+pv*step.y);let next=planarResidual(model,candidate,camera,pu,pv,anchor,axis,basis);
        if next.valid&&dot(next.error,next.error)<dot(e.error,e.error){p=candidate;accepted=true;break;}scale*=.5;
      }if !accepted{return r;}
    }
  }
  r.position=p;r.outgoing=normalize(camera-p);r.ray=planarWalk(model,p,r.outgoing,vec3f(0),vec3f(0),vec3f(0),vec3f(0),bounds);r.valid=r.ray.valid&&planarAligned(model,r.ray);return r;
}
fn planarProject(s:HistorySample,camera:vec3f)->PlanarProjection{return planarSolve(s,camera,true);}
fn planarTrace(s:HistorySample)->OpticalTrace{
  var t=opticalRoot(s);
  for(var k=1u;k<s.optical.data[0];k++){
    let face=s.optical.data[1u+k*3u];let packed=s.optical.data[2u+k*3u];let object=packed&0x0fffffffu;let side=packed>>31u;let event=(packed>>28u)&7u;let pdf=bitcast<f32>(s.optical.data[3u+k*3u]);
    let n=planarNormal(face,object,side);let travel=dot(planarPoint(face,object)-ovValue(t.p),n)/dot(ovValue(t.d),n);let p=ovValue(t.p)+travel*ovValue(t.d);
    var sample:HistorySample;sample.position=p;sample.faceIdx=face;sample.objectIdx=object;sample.frontFace=side;sample.optical.event=event;sample.directionPDF=pdf;let scatter=opticalScatterValue(sample,p,-ovValue(t.d));
    t=opticalExtend(t,p,face,object,side,scatter.direction,pdf,vec3f(0),event,scatter.weight);
  }
  let base=ovValue(t.w);var scale=vec3f(1);for(var c=0u;c<3u;c++){if abs(base[c])>1e-12{scale[c]=s.connection.weight[c]/base[c];}}t.w=ovMul(t.w,ov(scale));t.a=ov(s.connection.direct);return t;
}
`;
