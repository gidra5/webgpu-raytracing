export const octDerivativeWGSL = /*wgsl*/ `
// Differentiate the piecewise-linear octahedron followed by normalization.
// Use the one-sided derivative at a fold, without wrapping across a chart cut.
fn octDerivative(p:vec2f,d:vec3f)->mat2x3f{
 let sign2=select(vec2f(-1),vec2f(1),p>=vec2f(0));
 var x=vec3f(1,0,-sign2.x);var y=vec3f(0,1,-sign2.y);
 if abs(p.x)+abs(p.y)>1.{
   x=vec3f(0.,-sign2.x*sign2.y,x.z);y=vec3f(x.y,0.,y.z);
 }
 let inv=dot(abs(d),vec3f(1));
 return mat2x3f((x-d*dot(x,d))*inv,(y-d*dot(y,d))*inv);
}
`;
// Material constraints act on a temporary angular marginal. They never shrink
// the learned patch, nor do they modify the probability of a residual trace.
export const angularConstraintWGSL = /*wgsl*/ `
fn angularCondition(g:PathGaussian,hi:mat2x2f,ho:mat2x2f,error:vec2f,variance:f32)->PathGaussian{
 // H=[hi ho], coupling=Cov(out,in). Eliminate two scalar constraints together.
 let u=g.incident*transpose(hi)+transpose(g.coupling)*transpose(ho);
 let v=g.coupling*transpose(hi)+g.exit*transpose(ho);
 let p=pathPrecision(symmetric2(hi*u+ho*v),max(1e-8,variance));
 let mean=g.mean-vec4f(u*p*error,v*p*error);
 if !all(abs(mean)<=vec4f(1.)){return g;}
 return PathGaussian(mean,symmetric2(g.incident-u*p*transpose(u)),
    symmetric2(g.exit-v*p*transpose(v)),g.coupling-v*p*transpose(u));
}
${octDerivativeWGSL}
fn halfConstraint(g:PathGaussian,n:vec3f,eta:f32,width:f32)->PathGaussian{
 var posterior=g;
 let axis=select(vec3f(0,1,0),vec3f(1,0,0),abs(n.y)>.99);
 let t=normalize(cross(axis,n));
 let project=transpose(mat2x3f(t,cross(n,t)));
 // Both directions point away from the interface. Reflection uses eta=1.
 // Iterated conditioning relinearizes against the original prior. Feeding
 // the posterior back as a prior would count the constraint multiple times.
 for(var step=0u;step<4u;step++){
   let p=posterior.mean;
   let wi=directionalUnpack(p.xy);let wo=directionalUnpack(p.zw);
   let h=wi+eta*wo;
   let a=project*octDerivative(p.xy,wi);
   let b=(project*octDerivative(p.zw,wo))*eta;
   let e=project*h+a*(g.mean.xy-p.xy)+b*(g.mean.zw-p.zw);
   posterior=angularCondition(g,a,b,e,width*width*dot(h,h));
   let d=posterior.mean-p;
   if dot(d,d)<1e-10{break;}
 }
 return posterior;
}
fn specularDirection(n:vec3f,wo:vec3f,eta:f32,transmit:bool)->vec3f{
 if dot(n,wo)<=0.{return vec3f(0);}
 if transmit{return refract(-wo,n,eta);}
 return reflect(-wo,n);
}
`;

export const materialConstraintWGSL = /*wgsl*/ `
${angularConstraintWGSL}
fn pathMaterialDistribution(s:HistorySample)->PathGaussian{
 let g=pathDistribution(s);
 if s.directionUpdates<2u{return g;}
 let m=directionalSurface(s);
 if m.metallic<0.{return g;}
 if s.directionPDF<0.{
   // A patch may contain trials of both Fresnel branches. Linearize about
   // the actual branch, never the average of transmitted and reflected rays.
   var local=g;
   local.mean=vec4f(directionalPack(s.direction),directionalPack(s.directionOutgoing));
   return halfConstraint(local,m.normal,select(1.,m.eta,s.directionPDF== -2.),0.);
 }
 // A mixed diffuse/glossy observation does not carry a unique lobe tag.
 if m.metallic<1.{return g;}
 return halfConstraint(g,m.normal,1.,m.roughness*m.roughness);
}
fn pathDeltaFits(s:HistorySample,wi:vec3f,wo:vec3f)->bool{
 if s.directionPDF>=0.{return true;}
 let m=directionalSurface(s);
 let transmits=dot(m.normal,wi)<0.;
 if transmits&&(m.transmission<=0.||(s.transmitMass<=0.&&s.directionPDF!= -2.)){return false;}
 if !transmits&&s.transmitMass>=1.{return false;}
 let required=specularDirection(m.normal,wo,m.eta,transmits);
 // Total internal reflection returns a zero transmission vector.
 return dot(required,wi)>.99999;
}
// Each branch stores its unconditional contribution, including frequency.
// Only the selected branch is driven by the new input. The other keeps
// its observed product term, including correlation with incident light.
fn splitGlass(s:HistorySample)->bool{
 return s.directionPDF<0.&&s.transmitMass>0.&&s.transmitMass<1.;
}
fn pathOtherLight(s:HistorySample,wi:vec3f)->vec3f{
 if !splitGlass(s){return vec3f(0);}
 return select(s.transmitLight,s.directionTransport-s.transmitLight,dot(directionalNormal(s),wi)<0.);
}
fn pathMaterialGain(s:HistorySample,wi:vec3f,wo:vec3f)->vec3f{
 if s.directionPDF<0.{
   if !splitGlass(s){return s.patchGain;}
   return select(max(vec3f(0),s.patchGain-s.transmitGain),s.transmitGain,dot(directionalNormal(s),wi)<0.);
 }
 let m=directionalSurface(s);
 if m.metallic<1.||m.roughness<=.001{return s.patchGain;}
 // Re-evaluate the smooth metal's BSDF estimator at the connecting ray.
 let pdf=bsdfPDF(m,wo,wi);
 if !(pdf>0.){return vec3f(0);}
 let weight=brdf(m,wo,wi)*(max(0.,dot(m.normal,wi))/pdf);
 return select(s.patchGain,weight,all(abs(weight)<vec3f(1e18)));
}
`;
