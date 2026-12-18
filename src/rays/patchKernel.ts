import { patchLayout } from '../gaussian';

// Randomly draw a point inside a shrinking Gaussian footprint. Rejecting
// both signs together preserves symmetry at triangle boundaries. Subtract
// the known first-order response from the traced radiance. The expectation
// of that odd function is zero, even for anisotropic or rank-one kernels.
export function kernelProbe(words: number) {
  const f = patchLayout(words);
  return /*wgsl*/ `
struct ProbeOffset{uv:vec2f,control:vec3f,kernel:bool}
fn sampleKernel(p:u32,uv:vec2f,sequence:u32)->ProbeOffset{
 // Keep half of all probes exactly on the anchor for parent calibration.
 if sequence<1u||random_1()>=.5{return ProbeOffset();}
 let center=ProbeOffset(vec2f(0),vec3f(0),true);
 if pointPoolRecordWord(p,${f.direction + 7}u)<2u{return center;}
 let xx=max(0.,guideField(p,${f.covariance}u));
 let yy=max(0.,guideField(p,${f.covariance + 10}u));
 if !(xx+yy>1e-15){return center;}
 let x=sqrt(xx);let y=sqrt(yy);
 let xy=clamp(guideField(p,${f.covariance + 1}u),-x*y,x*y);
 let off=xy/max(x,1e-15);
 let sampleR=random_2();
 let theta=6.28318530718*sampleR.x;
 let r=sqrt(-2.*log(max(1e-10,1.-sampleR.y)))*pow(1.+f32(sequence),-1./6.);
 let a=r*cos(theta);let b=r*sin(theta);
 let d=vec2f(a*x,a*off+b*sqrt(max(0.,yy-off*off)));
 if any(abs(d)>uv)||abs(d.x+d.y)>1.-uv.x-uv.y||!all(abs(d)<vec2f(.05)){return center;}
 let c=xx+1e-8;let e=yy+1e-8;
 let beta=mat2x2f(e,-xy,-xy,c)*d/max(1e-16,c*e-xy*xy);
 let u=residualRGB(p,${f.covariance + 7}u);
 let v=residualRGB(p,${f.covariance + 17}u);
 let shift=(beta.x*u+beta.y*v)*residualRGB(p,${f.gain}u);
 if !all(abs(shift)<vec3f(1e16)){return center;}
 return ProbeOffset(d,shift,true);
}
`;
}
