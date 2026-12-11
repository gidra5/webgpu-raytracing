/** Four input coordinates: mesh UV (barycentrics for collapsed UVs), and a
 * fixed stereographic chart of the direction toward the preceding vertex.
 * Each of {endpoint origin, endpoint direction, prefix W, prefix A} has four
 * first and ten symmetric second derivatives. Storage uses paired f16;
 * differentiation and evaluation use f32. No fitted lighting coefficients are
 * part of this model or its merge identity. */
import { planarPathTypesWGSL, planarPathWGSL } from './planarPath';
export const OPTICAL_PATH_WORDS = 87;
export const opticalPathTypeWGSL = /*wgsl*/ `
struct OpticalPath{signature:u32,radius:f32,event:u32,data:array<u32,84>}
${planarPathTypesWGSL}
`;

export const opticalJetWGSL = /*wgsl*/ `
struct OpticalNumber{v:f32,g:vec4f,h:mat4x4f}
struct OpticalVector{x:OpticalNumber,y:OpticalNumber,z:OpticalNumber}
fn oj(v:f32)->OpticalNumber{var a:OpticalNumber;a.v=v;return a;}
fn ojVariable(v:f32,k:u32)->OpticalNumber{var a=oj(v);a.g[k]=1.;return a;}
fn ojAdd(a:OpticalNumber,b:OpticalNumber)->OpticalNumber{var r=oj(a.v+b.v);r.g=a.g+b.g;r.h=a.h+b.h;return r;}
fn ojScale(a:OpticalNumber,b:f32)->OpticalNumber{var r=oj(a.v*b);r.g=a.g*b;r.h=a.h*b;return r;}
fn ojSub(a:OpticalNumber,b:OpticalNumber)->OpticalNumber{return ojAdd(a,ojScale(b,-1.));}
fn opticalOuter(a:vec4f,b:vec4f)->mat4x4f{return mat4x4f(a*b.x,a*b.y,a*b.z,a*b.w);}
fn ojMul(a:OpticalNumber,b:OpticalNumber)->OpticalNumber{var r=oj(a.v*b.v);r.g=a.g*b.v+b.g*a.v;r.h=a.h*b.v+b.h*a.v+opticalOuter(a.g,b.g)+opticalOuter(b.g,a.g);return r;}
fn ojUnary(a:OpticalNumber,v:f32,d:f32,dd:f32)->OpticalNumber{var r=oj(v);r.g=a.g*d;r.h=a.h*d+opticalOuter(a.g,a.g)*dd;return r;}
fn ojInv(a:OpticalNumber)->OpticalNumber{let v=1./a.v;return ojUnary(a,v,-v*v,2.*v*v*v);}
fn ojDiv(a:OpticalNumber,b:OpticalNumber)->OpticalNumber{return ojMul(a,ojInv(b));}
fn ojSqrt(a:OpticalNumber)->OpticalNumber{let v=sqrt(a.v);return ojUnary(a,v,.5/v,-.25/(a.v*v));}
fn ov(v:vec3f)->OpticalVector{return OpticalVector(oj(v.x),oj(v.y),oj(v.z));}
fn ovValue(a:OpticalVector)->vec3f{return vec3f(a.x.v,a.y.v,a.z.v);}
fn ovAdd(a:OpticalVector,b:OpticalVector)->OpticalVector{return OpticalVector(ojAdd(a.x,b.x),ojAdd(a.y,b.y),ojAdd(a.z,b.z));}
fn ovSub(a:OpticalVector,b:OpticalVector)->OpticalVector{return ovAdd(a,ovScale(b,oj(-1.)));}
fn ovScale(a:OpticalVector,b:OpticalNumber)->OpticalVector{return OpticalVector(ojMul(a.x,b),ojMul(a.y,b),ojMul(a.z,b));}
fn ovMul(a:OpticalVector,b:OpticalVector)->OpticalVector{return OpticalVector(ojMul(a.x,b.x),ojMul(a.y,b.y),ojMul(a.z,b.z));}
fn ovDot(a:OpticalVector,b:OpticalVector)->OpticalNumber{return ojAdd(ojAdd(ojMul(a.x,b.x),ojMul(a.y,b.y)),ojMul(a.z,b.z));}
fn ovNormalize(a:OpticalVector)->OpticalVector{return ovScale(a,ojInv(ojSqrt(ovDot(a,a))));}
fn ovCross(a:OpticalVector,b:OpticalVector)->OpticalVector{return OpticalVector(ojSub(ojMul(a.y,b.z),ojMul(a.z,b.y)),ojSub(ojMul(a.z,b.x),ojMul(a.x,b.z)),ojSub(ojMul(a.x,b.y),ojMul(a.y,b.x)));}
fn ovTransform(m:mat3x3f,a:OpticalVector)->OpticalVector{return ovAdd(ovAdd(ovScale(ov(m[0]),a.x),ovScale(ov(m[1]),a.y)),ovScale(ov(m[2]),a.z));}
fn opticalPair(k:u32)->vec2u{let pairs=array<vec2u,10>(vec2u(0,0),vec2u(0,1),vec2u(0,2),vec2u(0,3),vec2u(1,1),vec2u(1,2),vec2u(1,3),vec2u(2,2),vec2u(2,3),vec2u(3,3));return pairs[k];}
fn opticalCoefficient(a:OpticalNumber,k:u32)->f32{if k<4u{return a.g[k];}let ij=opticalPair(k-4u);return a.h[ij.x][ij.y];}
fn opticalTaylor(a:OpticalNumber,d:vec4f)->f32{return a.v+dot(a.g,d)+.5*dot(d,a.h*d);}
fn opticalBound(a:OpticalNumber,margin:f32)->f32{let slope=dot(abs(a.g),vec4f(1));let curve=.5*dot(abs(a.h[0])+abs(a.h[1])+abs(a.h[2])+abs(a.h[3]),vec4f(1));return min(.05,max(0.,margin)/(2.*slope+sqrt(max(0.,2.*curve*margin))+1e-20));}
`;

export const opticalPathWGSL = /*wgsl*/ `
${opticalJetWGSL}
struct OpticalTrace{p:OpticalVector,d:OpticalVector,w:OpticalVector,a:OpticalVector,radius:f32,signature:u32,event:u32}
struct OpticalEvent{d:OpticalVector,w:OpticalVector,pdf:f32,valid:bool,radius:f32}
fn opticalAxis(n:vec3f)->vec3f{return select(vec3f(0,1,0),vec3f(1,0,0),abs(n.y)>.99);}
fn opticalBasis(n:vec3f)->mat3x3f{let t=normalize(cross(opticalAxis(n),n));return mat3x3f(t,cross(n,t),n);}
fn opticalBary(p:OpticalVector,face:u32,object:u32)->OpticalVector{
  let f=faces[face];let m=models[object].inverseWorld;
  let local=ovSub(ovAdd(ovTransform(mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz),p),ov(m[3].xyz)),ov(f.p0));
  let xx=dot(f.e1,f.e1);let xy=dot(f.e1,f.e2);let yy=dot(f.e2,f.e2);let den=xx*yy-xy*xy;
  let u=ovDot(local,ov((yy*f.e1-xy*f.e2)/den));let v=ovDot(local,ov((xx*f.e2-xy*f.e1)/den));
  return OpticalVector(u,v,ojSub(oj(1.),ojAdd(u,v)));
}
fn opticalNormal(p:OpticalVector,face:u32,object:u32,side:u32)->OpticalVector{
  let f=faces[face];let uv=opticalBary(p,face,object);var n=ov(f.plane.xyz);
  if u32(lightingParameters.shading.y)==1u{
    n=ovAdd(ovAdd(ovScale(ov(faceVertexNormal(f,0u)),uv.z),ovScale(ov(faceVertexNormal(f,1u)),uv.x)),ovScale(ov(faceVertexNormal(f,2u)),uv.y));
    if dot(ovValue(n),ovValue(n))<1e-20{n=ov(f.plane.xyz);}
  }
  let m=models[object].inverseWorld;n=ovNormalize(ovTransform(transpose(mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz)),n));
  if side==0u{n=ovScale(n,oj(-1.));}return n;
}
fn opticalSmith(c:OpticalNumber,rough:f32)->OpticalNumber{let a=rough*rough;return ojDiv(ojScale(c,2.),ojAdd(c,ojSqrt(ojAdd(oj(a*a),ojScale(ojMul(c,c),1.-a*a)))));}
fn opticalNormalValue(position:vec3f,face:u32,object:u32,side:u32)->vec3f{let f=faces[face];let m=models[object].inverseWorld;let p=(m*vec4f(position,1)).xyz-f.p0;let xx=dot(f.e1,f.e1);let xy=dot(f.e1,f.e2);let yy=dot(f.e2,f.e2);let uv=vec2f(dot(p,yy*f.e1-xy*f.e2),dot(p,xx*f.e2-xy*f.e1))/(xx*yy-xy*xy);var n=f.plane.xyz;if u32(lightingParameters.shading.y)==1u{let interpolatedNormal=faceVertexNormal(f,0u)*(1.-uv.x-uv.y)+faceVertexNormal(f,1u)*uv.x+faceVertexNormal(f,2u)*uv.y;if dot(interpolatedNormal,interpolatedNormal)>1e-20{n=normalize(interpolatedNormal);}}return normalize(transpose(mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz))*n)*select(-1.,1.,side!=0u);}
fn opticalLocalDirection(sample:HistorySample,event:u32)->vec3f{let n=opticalNormalValue(sample.position,sample.faceIdx,sample.objectIdx,sample.frontFace);var direction=sample.direction;if event==4u{direction=normalize(sample.directionOutgoing+sample.direction);}return transpose(opticalBasis(n))*direction;}
fn opticalFresnel(c:OpticalNumber,eta:f32)->OpticalNumber{
  let ct=ojSqrt(ojSub(oj(1.),ojScale(ojSub(oj(1.),ojMul(c,c)),eta*eta)));
  let ec=ojScale(c,eta);let et=ojScale(ct,eta);
  let rs=ojDiv(ojSub(ec,ct),ojAdd(ec,ct));let rp=ojDiv(ojSub(c,et),ojAdd(c,et));return ojScale(ojAdd(ojMul(rs,rs),ojMul(rp,rp)),.5);
}
// event: 1 mirror, 2 dielectric reflection, 3 transmission, 4 GGX reflection,
// 5 cosine proposal. Glossy samples preserve their sampled local half-vector.
// The discrete
// branch proposal stays frozen at the original sample; Fresnel changes enter
// its transport multiplier instead of silently changing represented mass.
fn opticalScatter(p:OpticalVector,arriving:OpticalVector,face:u32,object:u32,side:u32,event:u32,oldPDF:f32,localDirection:vec3f)->OpticalEvent{
  var r:OpticalEvent;r.radius=.025;let m=materials[faces[face].materialIdx];
  if event==0u||event>5u||any(m.textureLayers>=vec4i(0)){return r;}
  let n=opticalNormal(p,face,object,side);let c=ojScale(ovDot(n,arriving),-1.);
  if !(c.v>1e-4){return r;}r.radius=min(r.radius,opticalBound(c,c.v-1e-4));
  if event>=4u{
    r.radius=min(r.radius,opticalBound(n.y,abs(abs(n.y.v)-.99)));
    let axis=opticalAxis(ovValue(n));let tangent=ovNormalize(ovCross(ov(axis),n));let bitangent=ovCross(n,tangent);
    let sampled=ovNormalize(ovAdd(ovAdd(ovScale(tangent,oj(localDirection.x)),ovScale(bitangent,oj(localDirection.y))),ovScale(n,oj(localDirection.z))));
    r.d=sampled;if event==4u{r.d=ovNormalize(ovSub(arriving,ovScale(sampled,ojScale(ovDot(arriving,sampled),2.))));}
    let v=ovScale(arriving,oj(-1.));let nl=ovDot(n,r.d);if nl.v<=1e-5{return r;}
    let h=ovNormalize(ovAdd(v,r.d));let nh=ovDot(n,h);let vh=ovDot(v,h);let nv=c;
    let rough=max(.045,m.roughness);let a=rough*rough;let a2=a*a;let divisor=ojAdd(ojScale(ojMul(nh,nh),a2-1.),oj(1.));let distribution=ojDiv(oj(a2/PI),ojMul(divisor,divisor));
    let gl=opticalSmith(nl,rough);let gv=opticalSmith(nv,rough);let base=m.color;let f0=mix(vec3f(.04),base,m.metallic);
    let om=ojSub(oj(1.),vh);let pow5=ojMul(ojMul(om,om),ojMul(ojMul(om,om),om));let fresnel=ovAdd(ov(f0),ovScale(ov(vec3f(1)-f0),pow5));
    let spec=ovScale(fresnel,ojDiv(ojMul(ojMul(distribution,gl),gv),ojScale(ojMul(nl,nv),4.)));
    let diffuse=ovScale(ovMul(ovSub(ov(vec3f(1)),fresnel),ov(base)),oj((1.-m.metallic)/PI));
    let probability=select(.5,1.,m.metallic>=1.);let pdf=ojScale(ojAdd(ojScale(nl,(1.-probability)/PI),ojScale(ojDiv(ojMul(distribution,nh),ojScale(vh,4.)),probability)),1.-m.transmission);
    if pdf.v<=1e-8{return r;}r.w=ovScale(ovAdd(diffuse,spec),ojDiv(ojScale(nl,1.-m.transmission),pdf));r.pdf=pdf.v;r.valid=true;r.radius=min(r.radius,min(opticalBound(nl,nl.v-1e-5),opticalBound(vh,vh.v-1e-5)));return r;
  }
  let ior=max(1.0001,m.ior);let eta=select(ior,1./ior,side!=0u);
  let sin2=ojScale(ojSub(oj(1.),ojMul(c,c)),eta*eta);
  if event==2u||event==3u{r.radius=min(r.radius,opticalBound(sin2,abs(1.-sin2.v)-1e-5));}
  var f=oj(1.);if sin2.v<1.-1e-5{f=opticalFresnel(c,eta);}else if sin2.v<1.+1e-5{return r;}
  if event==3u{
    if sin2.v>=1.-1e-5{return r;}
    let ct=ojSqrt(ojSub(oj(1.),sin2));r.d=ovNormalize(ovAdd(ovScale(arriving,oj(eta)),ovScale(n,ojSub(ojScale(c,eta),ct))));
    r.pdf=m.transmission*(1.-f.v);r.w=ovScale(ov(m.color*eta*eta),ojScale(ojSub(oj(1.),f),m.transmission/max(abs(oldPDF),1e-20)));
  }else{
    r.d=ovNormalize(ovAdd(arriving,ovScale(n,ojScale(c,2.))));r.pdf=1.;r.w=ov(m.color);
    if event==2u{r.pdf=m.transmission*f.v;r.w=ovScale(ov(vec3f(1)),ojScale(f,m.transmission/max(abs(oldPDF),1e-20)));}
  }
  r.valid=r.pdf>1e-8;return r;
}
fn opticalRoot(sample:HistorySample)->OpticalTrace{
  var t:OpticalTrace;t.radius=.025;t.signature=1u;
  if any(materials[faces[sample.faceIdx].materialIdx].textureLayers>=vec4i(0)){t.signature=0u;return t;}
  let face=faces[sample.faceIdx];let uv0=faceVertexTexture(face,0u);let a=faceVertexTexture(face,1u)-uv0;let b=faceVertexTexture(face,2u)-uv0;
  let det=a.x*b.y-a.y*b.x;var pu=face.e1;var pv=face.e2;
  if abs(det)>max(1e-20,length(a)*length(b)*1e-6){pu=(face.e1*b.y-face.e2*a.y)/det;pv=(face.e2*a.x-face.e1*b.x)/det;}
  let m=models[sample.objectIdx].world;pu=(m*vec4f(pu,0)).xyz;pv=(m*vec4f(pv,0)).xyz;
  t.p=ovAdd(ov(sample.position),ovAdd(ovScale(ov(pu),ojVariable(0.,0u)),ovScale(ov(pv),ojVariable(0.,1u))));
  let basis=opticalBasis(sample.directionOutgoing);let x=ojVariable(0.,2u);let y=ojVariable(0.,3u);let r2=ojAdd(ojMul(x,x),ojMul(y,y));let den=ojInv(ojAdd(oj(1.),r2));
  let outgoing=ovTransform(basis,OpticalVector(ojScale(ojMul(x,den),2.),ojScale(ojMul(y,den),2.),ojMul(ojSub(oj(1.),r2),den)));
  let n=opticalNormal(t.p,sample.faceIdx,sample.objectIdx,sample.frontFace);let material=materials[face.materialIdx];
  t.event=sample.optical.event;if t.event==0u{t.event=select(select(1u,2u,material.transmission>0.),3u,dot(ovValue(n),sample.direction)<0.);}
  let scatter=opticalScatter(t.p,ovScale(outgoing,oj(-1.)),sample.faceIdx,sample.objectIdx,sample.frontFace,t.event,sample.directionPDF,opticalLocalDirection(sample,t.event));
  if !scatter.valid||distance(ovValue(scatter.d),sample.direction)>1e-4||distance(ovValue(scatter.w),sample.directionTransport)>1e-4{t.signature=0u;return t;}
  t.radius=min(t.radius,scatter.radius);t.d=scatter.d;t.w=ov(vec3f(1));t.a=ov(vec3f(0));
  let bary=opticalBary(t.p,sample.faceIdx,sample.objectIdx);t.radius=min(t.radius,min(opticalBound(bary.x,bary.x.v),min(opticalBound(bary.y,bary.y.v),opticalBound(bary.z,bary.z.v))));
  t.signature=max(1u,(sample.faceIdx*0x9e3779b9u)^(sample.objectIdx*0x85ebca6bu)^t.event);return t;
}
fn opticalLoad(sample:HistorySample)->OpticalTrace{
  if opticalIsPlanar(sample.optical){return planarTrace(sample);}
  var t:OpticalTrace;t.p=ov(sample.connection.origin);t.d=ov(sample.connection.direction);t.w=ov(sample.connection.weight);t.a=ov(sample.connection.direct);t.radius=sample.optical.radius;t.signature=sample.optical.signature;t.event=sample.optical.event;
  var components=array<OpticalNumber,12>(t.p.x,t.p.y,t.p.z,t.d.x,t.d.y,t.d.z,t.w.x,t.w.y,t.w.z,t.a.x,t.a.y,t.a.z);
  for(var c=0u;c<12u;c++){for(var k=0u;k<14u;k++){let index=c*14u+k;let value=unpack2x16float(sample.optical.data[index/2u])[index%2u];if k<4u{components[c].g[k]=value;}else{let ij=opticalPair(k-4u);components[c].h[ij.x][ij.y]=value;components[c].h[ij.y][ij.x]=value;}}}
  t.p=OpticalVector(components[0],components[1],components[2]);t.d=OpticalVector(components[3],components[4],components[5]);t.w=OpticalVector(components[6],components[7],components[8]);t.a=OpticalVector(components[9],components[10],components[11]);return t;
}
fn opticalStore(t:OpticalTrace)->OpticalPath{
  var result:OpticalPath;if t.signature==0u||!(t.radius>1e-7){return result;}
  result.signature=t.signature;result.radius=t.radius;result.event=t.event;
  let components=array<OpticalNumber,12>(t.p.x,t.p.y,t.p.z,t.d.x,t.d.y,t.d.z,t.w.x,t.w.y,t.w.z,t.a.x,t.a.y,t.a.z);
  for(var c=0u;c<12u;c++){for(var k=0u;k<7u;k++){let v=vec2f(opticalCoefficient(components[c],2u*k),opticalCoefficient(components[c],2u*k+1u));if !all(abs(v)<vec2f(65000.)){result.signature=0u;return result;}result.data[c*7u+k]=pack2x16float(v);}}return result;
}
fn opticalExtend(t0:OpticalTrace,point:vec3f,face:u32,object:u32,side:u32,direction:vec3f,pdf:f32,local:vec3f,eventKind:u32,transport:vec3f)->OpticalTrace{
  var t=t0;if t.signature==0u{return t;}
  let n=worldNormalForGeometry(Geometry(point,1.,face,object));let den=ovDot(t.d,ov(n));
  if abs(den.v)<1e-4{t.signature=0u;return t;}
  let travel=ojDiv(ovDot(ovSub(ov(point),t.p),ov(n)),den);let p=ovAdd(t.p,ovScale(t.d,travel));
  let bary=opticalBary(p,face,object);t.radius=min(t.radius,min(opticalBound(bary.x,bary.x.v),min(opticalBound(bary.y,bary.y.v),opticalBound(bary.z,bary.z.v))));
  let material=materials[faces[face].materialIdx];let normal=opticalNormal(p,face,object,side);
  var event=eventKind;if event==0u{event=select(select(1u,2u,material.transmission>0.),3u,dot(ovValue(normal),direction)<0.);}
  var referenceSample:HistorySample;referenceSample.position=point;referenceSample.faceIdx=face;referenceSample.objectIdx=object;referenceSample.frontFace=side;referenceSample.direction=direction;referenceSample.directionOutgoing=-ovValue(t.d);
  let scatter=opticalScatter(p,t.d,face,object,side,event,pdf,opticalLocalDirection(referenceSample,event));
  if !scatter.valid||distance(ovValue(scatter.d),direction)>1e-4||distance(ovValue(scatter.w),transport)>1e-4{t.signature=0u;return t;}
  t.radius=min(t.radius,min(scatter.radius,opticalBound(den,abs(den.v)-1e-4)));t.a=ovAdd(t.a,ovMul(t.w,ov(local)));t.w=ovMul(t.w,scatter.w);t.p=p;t.d=scatter.d;
  t.signature=(t.signature*0x01000193u)^face^(object*0x9e3779b9u)^(event<<24u);return t;
}
fn opticalDelta(sample:HistorySample,position:vec3f,outgoing:vec3f)->vec4f{
  let f=faces[sample.faceIdx];let local=(models[sample.objectIdx].inverseWorld*vec4f(position-sample.position,0)).xyz;
  let xx=dot(f.e1,f.e1);let xy=dot(f.e1,f.e2);let yy=dot(f.e2,f.e2);let determinant=xx*yy-xy*xy;
  let bary=vec2f(dot(local,yy*f.e1-xy*f.e2),dot(local,xx*f.e2-xy*f.e1))/determinant;
  let a=faceVertexTexture(f,1u)-faceVertexTexture(f,0u);let b=faceVertexTexture(f,2u)-faceVertexTexture(f,0u);var uv=bary;
  if abs(a.x*b.y-a.y*b.x)>max(1e-20,length(a)*length(b)*1e-6){uv=a*bary.x+b*bary.y;}
  let basis=opticalBasis(sample.directionOutgoing);let q=transpose(basis)*outgoing;if q.z<=0.{return vec4f(1e30);}
  return vec4f(uv,q.xy/(1.+q.z));
}
fn opticalCanReproject(sample:HistorySample,position:vec3f,outgoing:vec3f)->bool{
  if sample.optical.signature==0u||!specularComplete(sample){return false;}
  let local=all(abs(opticalDelta(sample,position,outgoing))<=vec4f(sample.optical.radius));
  if opticalIsPlanar(sample.optical){let ray=planarRay(sample.optical,position,outgoing);return ray.valid&&(local||planarAligned(sample.optical,ray));}
  return local;
}

struct OpticalValueEvent{direction:vec3f,weight:vec3f,valid:bool}
fn opticalScatterValue(sample:HistorySample,position:vec3f,outgoing:vec3f)->OpticalValueEvent{
 var result:OpticalValueEvent;let m=materials[faces[sample.faceIdx].materialIdx];let n=opticalNormalValue(position,sample.faceIdx,sample.objectIdx,sample.frontFace);let c=dot(n,outgoing);if c<=1e-4{return result;}let event=sample.optical.event;let ior=max(1.0001,m.ior);let eta=select(ior,1./ior,sample.frontFace!=0u);
 if event>=4u{let basis=opticalBasis(n);let sampled=normalize(basis*opticalLocalDirection(sample,event));result.direction=sampled;if event==4u{result.direction=reflect(-outgoing,sampled);}
 let nl=dot(n,result.direction);if nl<=1e-5{return result;}let h=normalize(outgoing+result.direction);let nh=max(0.,dot(n,h));let vh=max(1e-8,dot(outgoing,h));let a=pow(max(.045,m.roughness),2.);let a2=a*a;let d=a2/(PI*pow(nh*nh*(a2-1.)+1.,2.));let gl=2.*nl/(nl+sqrt(a2+(1.-a2)*nl*nl));let gv=2.*c/(c+sqrt(a2+(1.-a2)*c*c));let f0=mix(vec3f(.04),m.color,m.metallic);let f=f0+(vec3f(1)-f0)*pow(1.-vh,5.);let probability=select(.5,1.,m.metallic>=1.);let pdf=((1.-probability)*nl/PI+probability*d*nh/(4.*vh))*(1.-m.transmission);if pdf<=1e-8{return result;}
 result.weight=((vec3f(1)-f)*(1.-m.metallic)*m.color/PI+f*d*gl*gv/(4.*nl*c))*(1.-m.transmission)*nl/pdf;result.valid=true;return result;}
 let sin2=eta*eta*(1.-c*c);var f=1.;if sin2<1.-1e-5{let ct=sqrt(1.-sin2);let rs=(eta*c-ct)/(eta*c+ct);let rp=(c-eta*ct)/(c+eta*ct);f=.5*(rs*rs+rp*rp);}else if sin2<1.+1e-5{return result;}
 result.direction=reflect(-outgoing,n);result.weight=m.color;
 if event==2u{result.weight=vec3f(m.transmission*f/max(abs(sample.directionPDF),1e-20));}
 if event==3u{if sin2>=1.-1e-5{return result;}result.direction=normalize(refract(-outgoing,n,eta));result.weight=m.color*(eta*eta*m.transmission*(1.-f)/max(abs(sample.directionPDF),1e-20));}
 result.valid=true;return result;
}

// Keep the geometric eligibility decision alongside the evaluated value so
// presentation can preserve its fallback without walking the map a second time.
struct OpticalEvaluation{valid:bool,eligible:bool,radiance:vec3f,connection:SpecularConnection}
fn opticalEvaluate(sample:HistorySample,position:vec3f,outgoing:vec3f)->OpticalEvaluation{
  var result:OpticalEvaluation;if sample.optical.signature==0u||!specularComplete(sample){return result;}
  if opticalIsPlanar(sample.optical){
    let mapped=planarRay(sample.optical,position,outgoing);if !mapped.valid{return result;}
    let local=all(abs(opticalDelta(sample,position,outgoing))<=vec4f(sample.optical.radius));if !local&&!planarAligned(sample.optical,mapped){return result;}
    result.eligible=true;
    let root=opticalScatterValue(sample,position,outgoing);if !root.valid{return result;}
    let weight=planarPayloadWeight(sample,mapped);var tail=vec3f(0);for(var c=0u;c<3u;c++){if abs(sample.connection.weight[c])>1e-12{tail[c]=(sample.contribution[c]-sample.connection.direct[c])/sample.connection.weight[c];}}
    result.radiance=sample.directionDirect+root.weight*(sample.connection.direct+weight*tail);result.connection=sample.connection;result.connection.origin=mapped.origin;result.connection.direction=mapped.direction;result.connection.direct=sample.directionDirect+root.weight*sample.connection.direct;result.connection.weight=root.weight*weight;result.valid=true;return result;
  }
  let delta=opticalDelta(sample,position,outgoing);if !all(abs(delta)<=vec4f(sample.optical.radius)){return result;}result.eligible=true;
  var values=array<vec3f,4>(sample.connection.origin,sample.connection.direction,sample.connection.weight,sample.connection.direct);var features:array<f32,14>;for(var i=0u;i<4u;i++){features[i]=delta[i];}var k=4u;for(var i=0u;i<4u;i++){for(var j=i;j<4u;j++){features[k]=select(1.,.5,i==j)*delta[i]*delta[j];k++;}}
  for(var i=0u;i<4u;i++){for(var c=0u;c<3u;c++){for(var j=0u;j<7u;j++){let coefficient=unpack2x16float(sample.optical.data[(i*3u+c)*7u+j]);values[i][c]+=dot(coefficient,vec2f(features[j*2u],features[j*2u+1u]));}}if !all(abs(values[i])<vec3f(f32max)){return result;}}
  let rootScatter=opticalScatterValue(sample,position,outgoing);if !rootScatter.valid{return result;}
  // Retain the original endpoint lighting estimate; geometry and transport
  // move analytically. Endpoint lighting is deliberately a zeroth-order fit.
  var tail=vec3f(0);for(var c=0u;c<3u;c++){if abs(sample.connection.weight[c])>1e-12{tail[c]=(sample.contribution[c]-sample.connection.direct[c])/sample.connection.weight[c];}}
  let rootWeight=rootScatter.weight;let suffix=values[3]+values[2]*tail;
  result.radiance=sample.directionDirect+rootWeight*suffix;result.connection=sample.connection;result.connection.origin=values[0];result.connection.direction=normalize(values[1]);result.connection.direct=sample.directionDirect+rootWeight*values[3];result.connection.weight=rootWeight*values[2];
  result.valid=all(abs(result.radiance)<vec3f(f32max))&&dot(values[1],values[1])>.5;return result;
}
${planarPathWGSL}
`;
