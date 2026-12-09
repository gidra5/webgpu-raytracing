/** The same finite-fragment transfer factor is used by both transport paths. */
export const diffuseConnectionWGSL = /* wgsl */ `
  fn diffuseConnectionFactor(base:vec3f,receiverNormal:vec3f,sourceNormal:vec3f,delta:vec3f,sourceArea:f32,pdf:f32)->vec3f{
    let squared=dot(delta,delta);
    if !(squared>1e-10&&sourceArea>0.&&pdf>0.){return vec3f(0);}
    let direction=delta/sqrt(squared);
    let cosine=max(0.,dot(receiverNormal,direction))*max(0.,dot(sourceNormal,-direction));
    return base*INV_PI*cosine*sourceArea/(squared*pdf);
  }
`;
