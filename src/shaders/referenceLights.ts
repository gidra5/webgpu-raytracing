// Each shading point has its own ephemeral reservoir, independent of the graph.
// Evaluate N potential mesh-light samples cheaply, then trace one shadow
// ray. The continuation is a second technique for the same direct integral.
export function referenceLights(
  offset: number,
  count: number,
  candidates: number,
  guided = false,
  indexed = true
) {
  return /* wgsl */ `
fn referenceCandidates(bounce:u32)->u32{
 return select(${Math.max(1, candidates / 2)}u,${candidates}u,bounce==0u);
}
// Balance weights use pre-resampling densities. Conditional on all proposals,
// the weighted reservoir estimates the full arithmetic mean over the N draws.
fn referenceMesh(s:Surface,p:vec3f,v:vec3f,bounce:u32,hasContinuation:bool)->vec3f{
 let n=referenceCandidates(bounce);
 let rotation=${indexed ? 'sample1D(7u)' : 'random_1()'};let shift=${indexed ? 'sample2D(8u)' : 'random_2()'};
 var sum=0.;var direction=vec3f(0);var far=0.;var chroma=vec3f(0);
 for(var i=0u;i<n;i++){
   let choice=(f32(i)+rotation)/f32(n);
   let selected=emitterIdentity(min(choice,.99999994))-1u;
   let base=${offset}u+selected*4u;
   let obj=bvhFaces[base];let f=faces[bvhFaces[base+1u]];
   let uv=sample_intriangle(fract(shift+f32(i)*vec2f(.754877666,.569840296)));
   let model=models[obj];
   let delta=(model.world*vec4f(facePoint(f,uv),1)).xyz-p;
   let dist=length(delta);let l=delta/max(dist,1e-20);
   let cosine=dot(s.normal,l);if cosine<=0.||dist<=min_dist{continue;}
   let m=materials[f.materialIdx];let inv=model.inverseWorld;
   let normal=normalize(transpose(mat3x3f(inv[0].xyz,inv[1].xyz,inv[2].xyz))*f.plane.xyz);
   let facing=dot(normal,-l);let lc=select(facing,abs(facing),m.doubleSided!=0u);
   if lc<=0.||!visibleMaterial(f,uv,true){continue;}
   let density=emitterSolidAnglePDF(selected,dist,lc);
   if !(density>0.){continue;}
   let competing=select(0.,${guided ? 'residualPDF(s,v,l,bounce)' : 'bsdfPDF(s,v,l)'},hasContinuation);
   let emission=m.emission*srgb_to_linear(materialTexture(m,3u,faceTexture(f,uv)).rgb);
   let estimate=brdf(s,v,l)*emission*(cosine/(f32(n)*density+competing));
   let w=max(estimate.x,max(estimate.y,estimate.z));
   if !(w>0.){continue;}
   sum+=w;
   if random_1()*sum<w{
     chroma=estimate/w;direction=l;far=dist-.0001;
   }
 }
 if sum<=0.||sceneAnyHit(Ray(p,direction),far){return vec3f(0);}
 return chroma*sum;
}
fn referenceEmitterHit(hit:BVHIntersectionResult,normal:vec3f,ray:Ray,bounce:u32,pdf:f32,lod:f32)->vec3f{
 let f=faces[hit.faceIdx];let m=materials[f.materialIdx];
 if all(m.emission==vec3f(0)){return vec3f(0);}
 let index=emitterForHit(hit.objectIdx,hit.faceIdx);
 if index>=${count}u{return vec3f(0);}
 let density=emitterSolidAnglePDF(index,hit.barycentric.x,abs(dot(normal,ray.dir)));
 // Match the regular light sampler's texture footprint at the receiver.
 let saved=surfaceLod;surfaceLod=lod;
 let emission=m.emission*srgb_to_linear(materialTexture(m,3u,faceTexture(f,hit.barycentric.yz)).rgb);
 surfaceLod=saved;
 return emission*(pdf/(pdf+f32(referenceCandidates(bounce-1u))*density));
}
`;
}
