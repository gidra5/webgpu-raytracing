export const gainWGSL = /* wgsl */ `
fn editGain(surface:Surface,s:HistorySample)->vec3f{
 if surface.metallic<0.{return surface.base;}
 if s.directionPDF<0.{
   if abs(s.directionPDF)>1.{return surface.base*(surface.eta*surface.eta);}
   if surface.transmission>0.{return vec3f(1);}
   return surface.base;
 }
 let d=s.direction;let v=s.directionOutgoing;
 return brdf(surface,v,d)*max(0.,dot(surface.normal,d))/max(bsdfPDF(surface,v,d),1e-8);
}
fn editHash(v:u32)->f32{
 var h=v;h=(h^(h>>16u))*0x7feb352du;h=(h^(h>>15u))*0x846ca68bu;
 return f32((h^(h>>16u))>>8u)*(1./16777216.);
}
`;
// Only compiled for a lighting edit.
export function lightingDeltaShader(
  words: number,
  materialCount: number,
  lightCount: number,
  mesh: boolean,
  sun: boolean
) {
  return /* wgsl */ `
${gainWGSL}
@compute @workgroup_size(64) fn updatePatchLighting(@builtin(global_invocation_id) id:vec3u){
 let i=id.x+65535u*64u*id.y;
 if i>=min(pointPoolHighWater(),pointPool.capacity)||!pointPoolReferenced(i)||pointPoolReconstructed(i){return;}
 var s=auxSparseDecode(pointPoolReadRecord(i,${words}u));
 if s.directionUpdates==0u{return;}
 let face=faces[s.faceIdx];let old=previousMaterials[face.materialIdx];
 let surface=directionalSurface(s);
 var before=surface;
 let uv=faceTexture(face,patchUV(s.position,s.faceIdx,s.objectIdx));
 before.base=old.color*srgb_to_linear(materialTexture(old,0u,uv).rgb);
 before.emission=old.emission*srgb_to_linear(materialTexture(old,3u,uv).rgb);
 if surface.metallic>=0.{
   let mr=materialTexture(old,2u,uv);
   before.metallic=old.metallic*mr.b;
   before.roughness=select(clamp(old.roughness*mr.g,.045,1.),0.,before.metallic>=1.&&old.roughness*mr.g<=.001);
 }
 let changed=any(before.base!=surface.base)||before.metallic!=surface.metallic||before.roughness!=surface.roughness;
 let point=offsetRay(s.position,directionalNormal(s));let view=s.directionOutgoing;
 var direct=surface.emission-before.emission;
 ${
   lightCount
     ? `for(var k=${materialCount}u;k<${materialCount + lightCount}u;k++){
   let a=previousMaterials[k];let b=materials[k];
   direct+=punctualAt(surface,point,view,b,true)-punctualAt(before,point,view,a,true);
 }`
     : ''
 }
 ${
   mesh
     ? `// Use identical triangle, barycentrics and visibility on both sides.
 let u=vec3f(editHash(i+1u),editHash(i+2173u),editHash(i+4493u));
 direct+=emitterEstimate(surface,point,view,u,true,before,true);`
     : ''
 }
 ${
   sun
     ? `if changed{
   let d=normalize(lightingParameters.sun.xyz);let cosine=max(dot(d,surface.normal),0.);
   if cosine>0.&&!sceneAnyHit(Ray(point,d),f32max){
     direct+=(brdf(surface,view,d)-brdf(before,view,d))*PI*cosine*lightingParameters.sun.w;
   }
 }`
     : ''
 }
 if !changed&&all(direct==vec3f(0)){return;}
 if changed{
   // Transport is a separate product moment. Preserve the measured
   // gain/radiance correlation where the channel had nonzero support.
   let a=editGain(before,s);let b=editGain(surface,s);
   let ratio=b/max(a,vec3f(1e-12));
   var gain=select(b,s.patchGain*ratio,a>vec3f(1e-12));
   if s.transmitMass>0.&&s.directionPDF<0.{
     let scale=surface.base/max(before.base,vec3f(1e-12));
     gain=s.patchGain-s.transmitGain+s.transmitGain*scale;
     s.directionTransport+=s.transmitLight*(scale-1.);
     s.transmitGain*=scale;s.transmitLight*=scale;
   }else{s.directionTransport=select(b*s.contribution,s.directionTransport*ratio,a>vec3f(1e-12));}
   let mass=max(gain.x,max(gain.y,gain.z));
   let previous=max(s.patchGain.x,max(s.patchGain.y,s.patchGain.z));
   let factor=mass/max(previous,1e-12);
   let n=s.patchEvidence;
   s.patchWeight=select(mass*n,s.patchWeight*factor,previous>1e-12);
   s.patchWeight2=select(mass*mass*n,s.patchWeight2*factor*factor,previous>1e-12);
   s.patchGain=gain;
 }
 s.directionDirect+=direct;s.trend=array<f32,16>();
 if all(abs(s.directionDirect)<vec3f(1e30))&&all(abs(s.directionTransport)<vec3f(1e30))&&s.patchWeight2<1e35{
   pointPoolWrite(i,auxSparseEncode(s));
 }
}
`;
}
