import { octDerivativeWGSL } from './materialConstraint';
import { patchLayout } from '../gaussian';
import { directionalSurfaceWGSL } from '../shaders/directionalSamples';

// A proposal index, not a second cache. Slots may survive a move or be
// overwritten in any order. Validate the live record before every use.
export const guideSlots = 4 * 65536;
export const guideKey = /*wgsl*/ `
fn guideHash(face:u32,obj:u32)->u32{
 var h=face^(obj*0x9e3779b9u);
 h=(h^(h>>16u))*0x7feb352du;return ((h>>16u)^h)&65535u;
}
`;
export const indexGuides =
  guideKey +
  /*wgsl*/ `
@compute @workgroup_size(64)
fn updateGuides(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) groups:vec3u){
 let p=8u*(id.x+id.y*groups.x*64u)+(seed&7u);
 if p>=min(pointPoolHighWater(),pointPool.capacity)||!pointPoolReferenced(p)||pointPoolReconstructed(p){return;}
 let obj=pointPoolRecordWord(p,7u);if obj==0xffffffffu{return;}
 let key=guideHash(pointPoolRecordWord(p,3u),obj&0x7fffffffu);
 let slot=((p>>3u)^(seed>>4u))&3u;
 atomicStore(&guideIndex[4u*key+slot],p+1u);
}
`;

/** Scalar Schur complements, unrolled to keep the 28 distinct covariance
 * entries in registers. First condition on surface, scene time and exit.
 * Last two coordinates are the incident chart. */
function conditionalGuide(mean: number, covariance: number) {
  const order = [0, 1, 6, 4, 5, 2, 3];
  const obs = [
    'uv.x',
    'uv.y',
    'bitcast<f32>(guideFrame[2].z)',
    'exit.x',
    'exit.y',
  ];
  const variance = ['.0004', '.0004', '(1./900.)', '.0025', '.0025'];
  const lines: string[] = [];
  for (const [i, x] of order.entries()) {
    lines.push(`var m${i}=guideField(p,${mean + x}u);`);
    for (const [j, y] of order.entries()) {
      if (j < i) continue;
      const k = Math.min(x, y);
      lines.push(
        `var c${i}${j}=guideField(p,${covariance + (k * (19 - k)) / 2 + Math.max(x, y)}u);`
      );
    }
  }
  for (let i = 0; i < 5; i++) {
    lines.push(
      `let r${i}=1./(max(0.,c${i}${i})+${variance[i]});let z${i}=(${obs[i]}-m${i})*r${i};`
    );
    for (let j = i + 1; j < 7; j++) {
      lines.push(`m${j}+=c${i}${j}*z${i};`);
      for (let k = j; k < 7; k++)
        lines.push(`c${j}${k}-=c${i}${j}*c${i}${k}*r${i};`);
    }
  }
  return /*wgsl*/ `
 struct GuideMoment{chart:vec2f,cov:mat2x2f}
 fn guidePosterior(p:u32,uv:vec2f,exit:vec2f)->GuideMoment{
  ${lines.join('\n')}
  return GuideMoment(vec2f(m5,m6),mat2x2f(c55,c56,c56,c66));
 }
 `;
}

export function guideShader(
  words: number,
  percent: number,
  table: boolean,
  connections = false
) {
  const { direction: d, covariance } = patchLayout(words);
  return (
    guideKey +
    directionalSurfaceWGSL.slice(
      0,
      directionalSurfaceWGSL.indexOf('fn directionalNormal')
    ) +
    /*wgsl*/ `
var<private> guideTail:vec4f;
var<private> guideT:vec3f;
var<private> guideB:vec3f;
var<private> guideWidth:f32;
var<private> guideShape:vec3f;
${octDerivativeWGSL}
${conditionalGuide(d + 20, covariance)}
fn guideField(p:u32,i:u32)->f32{return bitcast<f32>(pointPoolRecordWord(p,i));}
fn guideValid(p:u32,hit:BVHIntersectionResult)->bool{
 return p<pointPool.capacity&&pointPoolReferenced(p)&&!pointPoolReconstructed(p)&&
 pointPoolRecordWord(p,3u)==hit.faceIdx&&(pointPoolRecordWord(p,7u)&0x7fffffffu)==hit.objectIdx;
}
// Reservoir selection happens before drawing the continuous proposal. Both
// MIS techniques then evaluate the same conditional mixture for this vertex.
fn residualSetGuide(hit:BVHIntersectionResult,s:Surface,v:vec3f,bounce:u32){
 guideMix=0.;guideTail=vec4f(0);
 if ${!percent}||(s.metallic>=0.&&(s.transmission>0.||(s.metallic>=1.&&s.roughness<=.001))){return;}
 ${
   connections
     ? `
 // Select a proposal before direct lighting and BSDF continuation. The
 // actual sample and both MIS PDFs all use this same frozen density.
 let bucket=${guideSlots}u+4u*guideHash(hit.faceIdx,hit.objectIdx);
 let start=u32(random_1()*4.)&3u;
 if random_1()<.5{
    for(var k=0u;k<4u;k++){
       let ticket=guideIndex[bucket+((start+k)&3u)];
       if ticket==0u{continue;}
       let dir=directionalUnpack(vec2f(vec2u(ticket,ticket>>10u)&vec2u(1023u))*(2./1023.)-1.);
       if dot(dir,s.normal)<=.01{continue;}
       guideAxis=dir;
       guideT=normalize(cross(select(vec3f(0,1,0),vec3f(1,0,0),abs(dir.y)>.99),dir));
       guideB=cross(dir,guideT);
       guideWidth=clamp(.15+.3*s.roughness,.15,.45);
       guideShape=vec3f(guideWidth,0.,guideWidth);
       guideMix=f32(${percent / 100});return;
    }
 }`
     : ''
 }
 var p=select(0xffffffffu,guidePoint,bounce==0u);
 ${
   table
     ? `
 if !guideValid(p,hit){
   let base=4u*guideHash(hit.faceIdx,hit.objectIdx);
   var total=0.;
   for(var k=0u;k<4u;k++){
     let candidate=guideIndex[base+k]-1u;if !guideValid(candidate,hit){continue;}
     let radiance=residualRGB(candidate,4u);
     let wo=residualRGB(candidate,${d + 8}u);
     let importance=(.01+min(length(radiance),1e4))*(.1+max(0.,dot(wo,v)));
     total+=importance;
     if random_1()*total<importance{p=candidate;}
   }
 }`
     : ''
 }
 if !guideValid(p,hit){return;}
 // A frozen conditional control at an actual secondary interaction. Use
 // only well-sampled, local, low-scatter predictions. Its accuracy affects
 // variance, while the signed continuation corrects any discrepancy.
 if bounce>0u&&pointPoolRecordWord(p,${d + 7}u)>=8u&&
    dot(residualRGB(p,${d + 8}u),v)>.97&&
    distance(vec2f(guideField(p,${d + 20}u),guideField(p,${d + 21}u)),hit.barycentric.yz)<.04{
    let base=residualRGB(p,${d + 4}u)+residualRGB(p,${d + 11}u);
    let uncertainty=vec3f(guideField(p,${covariance + 49}u),guideField(p,${covariance + 52}u),guideField(p,${covariance + 54}u));
    let gain=residualRGB(p,${d + 17}u);
    let noise=dot(gain*gain,max(vec3f(0),uncertainty));
    let energy=dot(base,base);
    if energy>1e-8&&energy<1e12&&noise<energy{
       guideTail=vec4f(base,.75+.25*noise/energy);
    }
 }
 var axis=residualRGB(p,${d}u);
 var angular:mat2x2f;
 var chart=vec2f(0);
 var learned=false;
 if guideField(p,${d + 15}u)>0.&&pointPoolRecordWord(p,${d + 7}u)>1u{
   let g=guidePosterior(p,hit.barycentric.yz,directionalPack(v));
   chart=g.chart;
   if !all(abs(chart)<=vec2f(1)){return;}
   axis=directionalUnpack(chart);angular=g.cov;learned=true;
 }
 let glossy=s.metallic>=1.&&dot(axis,s.normal)>.01;
 let lobe=max(.0004,4.*pow(max(0.,s.roughness),4.));
 var jac:mat2x3f;
 if learned{jac=octDerivative(chart,axis);}
 if glossy{
   let mirror=reflect(-v,s.normal);
   let world=jac*angular;
   let variance=select(.65*.65,max(.0004,.5*(dot(world[0],jac[0])+dot(world[1],jac[1]))),learned);
   let m=axis*lobe+mirror*variance;
   if dot(m,m)>1e-12{axis=normalize(m);}
 }
 if dot(axis,s.normal)>.01&&abs(dot(axis,axis)-1.)<.01{
   guideAxis=normalize(axis);
   guideT=normalize(cross(select(vec3f(0,1,0),vec3f(1,0,0),abs(guideAxis.y)>.99),guideAxis));
   guideB=cross(guideAxis,guideT);
   var a=.65*.65;var b=0.;var c=a;
   if learned{
     let j=transpose(mat2x3f(guideT,guideB))*jac;
     let cov=j*angular*transpose(j);
     a=clamp(cov[0].x+.0025,.0025,1.);
     c=clamp(cov[1].y+.0025,.0025,1.);
     let limit=.98*sqrt(a*c);b=clamp(cov[0].y,-limit,limit);
   }
   if glossy{
     // Fuse the tangent covariance with an isotropic half-vector lobe.
     let det=a*c-b*b;
     let scale=lobe/(det+(a+c+lobe)*lobe);
     a=(det+a*lobe)*scale;c=(det+c*lobe)*scale;b*=lobe*scale;
   }
   guideWidth=sqrt(a);
   let off=b/guideWidth;
   guideShape=vec3f(guideWidth,off,sqrt(max(1e-8,c-off*off)));
   if all(abs(guideShape)<vec3f(2)){guideMix=f32(${percent / 100});}
 }
}
// Spherical density for a Gaussian in tangent slopes, including the
// slope-to-solid-angle Jacobian. Directions below the surface score zero
// transport, without rejection sampling or renormalizing this proposal.
fn guidePDF(l:vec3f)->f32{
 let z=dot(l,guideAxis);if z<=1e-5{return 0.;}
 let x=dot(l,guideT)/(z*guideShape.x);let q=vec2f(x,(dot(l,guideB)/z-guideShape.y*x)/guideShape.z);
 return exp(-.5*dot(q,q))/(2.*PI*guideShape.x*guideShape.z*z*z*z);
}
fn drawGuide()->vec3f{
 let u=random_2();let phi=2.*PI*u.x;
 let r=sqrt(-2.*log(max(1e-10,1.-u.y)));
 return normalize(guideAxis+r*(guideT*(guideShape.x*cos(phi))+guideB*(guideShape.y*cos(phi)+guideShape.z*sin(phi))));
}
`
  );
}
