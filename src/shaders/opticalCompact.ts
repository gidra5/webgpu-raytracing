import { opticalJetWGSL, opticalPathWGSL } from './opticalPath';

/** A full 4D second-order jet made the tracing kernel spill several KiB per
 * invocation. Ten scalar directional jets recover the same four gradients and
 * ten Hessian terms, without keeping twelve matrices live through the BSDF.
 * Axis directions give gradients/diagonals; polarization gives mixed terms.
 * The matrix implementation remains the independent GPU regression reference. */
const compactJet = /*wgsl*/ `
var<private> opticalSeed:vec4f;
struct OpticalNumber{v:f32,g:f32,h:f32}
struct OpticalVector{x:OpticalNumber,y:OpticalNumber,z:OpticalNumber}
fn oj(v:f32)->OpticalNumber{return OpticalNumber(v,0.,0.);}
fn ojVariable(v:f32,k:u32)->OpticalNumber{return OpticalNumber(v,opticalSeed[k],0.);}
fn ojAdd(a:OpticalNumber,b:OpticalNumber)->OpticalNumber{return OpticalNumber(a.v+b.v,a.g+b.g,a.h+b.h);}
fn ojScale(a:OpticalNumber,b:f32)->OpticalNumber{return OpticalNumber(a.v*b,a.g*b,a.h*b);}
fn ojSub(a:OpticalNumber,b:OpticalNumber)->OpticalNumber{return ojAdd(a,ojScale(b,-1.));}
fn ojMul(a:OpticalNumber,b:OpticalNumber)->OpticalNumber{return OpticalNumber(a.v*b.v,a.g*b.v+a.v*b.g,a.h*b.v+a.v*b.h+2.*a.g*b.g);}
fn ojUnary(a:OpticalNumber,v:f32,d:f32,dd:f32)->OpticalNumber{return OpticalNumber(v,d*a.g,d*a.h+dd*a.g*a.g);}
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
fn opticalBound(a:OpticalNumber,margin:f32)->f32{return min(.05,max(0.,margin)/(8.*abs(a.g)+sqrt(max(0.,32.*abs(a.h)*margin))+1e-20));}
fn opticalMode(mode:u32){opticalSeed=vec4f(0);if mode<4u{opticalSeed[mode]=1.;return;}let pairs=array<vec2u,6>(vec2u(0,1),vec2u(0,2),vec2u(0,3),vec2u(1,2),vec2u(1,3),vec2u(2,3));let ij=pairs[mode-4u];opticalSeed[ij.x]=1.;opticalSeed[ij.y]=1.;}
fn opticalPackedSet(model:ptr<function,OpticalPath>,c:u32,k:u32,value:f32){let at=c*7u+k/2u;var pair=unpack2x16float((*model).data[at]);pair[k%2u]=value;(*model).data[at]=pack2x16float(pair);}
fn opticalCollect(t:OpticalTrace,model:ptr<function,OpticalPath>,diagonal:ptr<function,array<vec4f,12>>,mode:u32){
  if mode==0u{(*model).signature=t.signature;(*model).radius=t.radius;(*model).event=t.event;}
  (*model).radius=min((*model).radius,t.radius);
  if t.signature==0u||!(t.radius>1e-7){(*model).signature=0u;return;}
  let components=array<OpticalNumber,12>(t.p.x,t.p.y,t.p.z,t.d.x,t.d.y,t.d.z,t.w.x,t.w.y,t.w.z,t.a.x,t.a.y,t.a.z);
  let diagonalAt=array<u32,4>(4u,8u,11u,13u);let mixedAt=array<u32,6>(5u,6u,7u,9u,10u,12u);
  let pairs=array<vec2u,6>(vec2u(0,1),vec2u(0,2),vec2u(0,3),vec2u(1,2),vec2u(1,3),vec2u(2,3));
  for(var c=0u;c<12u;c++){
    let a=components[c];if !(abs(a.g)<65000.)||!(abs(a.h)<130000.){(*model).signature=0u;return;}
    if mode<4u{if !(abs(a.h)<65000.){(*model).signature=0u;return;}(*diagonal)[c][mode]=a.h;opticalPackedSet(model,c,mode,a.g);opticalPackedSet(model,c,diagonalAt[mode],a.h);}
    else{let ij=pairs[mode-4u];let h=.5*(a.h-(*diagonal)[c][ij.x]-(*diagonal)[c][ij.y]);if !(abs(h)<65000.){(*model).signature=0u;return;}opticalPackedSet(model,c,mixedAt[mode-4u],h);}
  }
}
`;

function replaceFunction(source: string, name: string, replacement: string) {
  const start = source.indexOf('fn ' + name + '(');
  if (start < 0) throw Error('Missing optical function: ' + name);
  let at = source.indexOf('{', start),
    depth = 1;
  for (at++; depth; at++) {
    if (source[at] === '{') depth++;
    if (source[at] === '}') depth--;
  }
  return source.slice(0, start) + replacement + source.slice(at);
}

let source = opticalPathWGSL.replace(opticalJetWGSL, compactJet);
source = replaceFunction(source, 'opticalStore', '');
source = replaceFunction(
  source,
  'opticalLoad',
  /*wgsl*/ `
fn opticalLoad(sample:HistorySample)->OpticalTrace{
  if opticalIsPlanar(sample.optical){return planarTrace(sample);}
  var t:OpticalTrace;t.radius=sample.optical.radius;t.signature=sample.optical.signature;t.event=sample.optical.event;
  let values=array<vec3f,4>(sample.connection.origin,sample.connection.direction,sample.connection.weight,sample.connection.direct);var components:array<OpticalNumber,12>;
  for(var c=0u;c<12u;c++){
    var a=oj(values[c/3u][c%3u]);
    for(var k=0u;k<4u;k++){let pair=unpack2x16float(sample.optical.data[c*7u+k/2u]);a.g+=pair[k%2u]*opticalSeed[k];}
    for(var k=0u;k<10u;k++){let index=k+4u;let pair=unpack2x16float(sample.optical.data[c*7u+index/2u]);let ij=opticalPair(k);a.h+=select(2.,1.,ij.x==ij.y)*pair[index%2u]*opticalSeed[ij.x]*opticalSeed[ij.y];}
    components[c]=a;
  }
  t.p=OpticalVector(components[0],components[1],components[2]);t.d=OpticalVector(components[3],components[4],components[5]);t.w=OpticalVector(components[6],components[7],components[8]);t.a=OpticalVector(components[9],components[10],components[11]);return t;
}`
);
export const opticalCompactWGSL = source;
