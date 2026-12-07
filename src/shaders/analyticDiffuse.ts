/** Exact cosine integral for uniform-emission polygon lights. Clip in receiver
 * space before normalizing: edges then follow the correct great-circle arcs. */
export const triangleCosineIntegralWGSL = /* wgsl */ `
  fn diffuseTriangleCosineIntegral(point:vec3f,normal:vec3f,a:vec3f,b:vec3f,c:vec3f)->f32 {
    let vertices=array<vec3f,3>(a-point,b-point,c-point);
    var clipped:array<vec3f,4>;var count=0u;
    var previous=vertices[2];var previousHeight=dot(normal,previous);
    for(var i=0u;i<3u;i++){
      let current=vertices[i];let height=dot(normal,current);
      if (height>0.)!=(previousHeight>0.) {
        clipped[count]=mix(previous,current,previousHeight/(previousHeight-height));count++;
      }
      if height>0.{clipped[count]=current;count++;}
      previous=current;previousHeight=height;
    }
    if count<3u{return 0.;}
    var vector=vec3f(0);
    for(var i=0u;i<count;i++){
      let p=clipped[i];let q=clipped[(i+1u)%count];
      let pLength=length(p);let qLength=length(q);
      if pLength<1e-20||qLength<1e-20{continue;}
      let u=p/pLength;let v=q/qLength;let edge=cross(u,v);let sine=length(edge);
      if sine>1e-12{vector+=edge*(atan2(sine,clamp(dot(u,v),-1.,1.))/sine);}
    }
    return clamp(abs(dot(normal,vector))*.5,0.,PI);
  }
`;
export default triangleCosineIntegralWGSL +
  /* wgsl */ `
  fn analyticEmitterEligible(face:Face)->bool {
    let material=materials[face.materialIdx];
    return material.textureLayers.w<0&&material.alphaCutoff<0.;
  }
`;
