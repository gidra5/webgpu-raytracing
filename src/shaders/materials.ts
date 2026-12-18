import { SampleDimension } from '../sampling/types';
export function textureSamplingModule(arrayCount = 1) {
  const names = Array.from({ length: arrayCount }, (_, i) =>
    i ? 'materialTextures' + i : 'materialTextures'
  );
  const maximum = names
    .map((name) => `f32(textureDimensions(${name}).x)`)
    .reduce((a, b) => `max(${a},${b})`);
  return /* wgsl */ `
  fn materialTextureMaxDimension()->f32 {return ${maximum};}
  fn readMaterialTexture(index:i32,coord:vec2f,lod:f32)->vec4f {
    let group=u32(index)>>16u;let layer=i32(u32(index)&65535u);
    ${names
      .map(
        (name, i) => `if group==${i}u {
      let adjusted=max(0.0,lod+log2(f32(textureDimensions(${name}).x)/materialTextureMaxDimension()));
      return textureSampleLevel(${name},materialSampler,coord,layer,adjusted);
    }`
      )
      .join('\n')}
    return vec4f(1);
  }
  var<private> surfaceLod:f32 = 0.0;
  fn wrapCoordinate(x:f32,mode:u32)->f32 {
    if mode==33071u {return clamp(x,0.0,1.0);}
    if mode==33648u {return 1.0-abs(1.0-(x-floor(x/2.0)*2.0));}
    return fract(x);
  }
  fn materialTexture(m:Material,slot:u32,uv:vec2f)->vec4f {
    let index=m.textureLayers[slot]; if index<0{return vec4f(1);}
    let t=m.textureTransforms[slot];let angle=m.textureRotation[slot];
    let scaled=uv*t.zw;
    var coord=vec2f(cos(angle)*scaled.x-sin(angle)*scaled.y,sin(angle)*scaled.x+cos(angle)*scaled.y)+t.xy;
    coord=vec2f(wrapCoordinate(coord.x,m.textureWrapping[slot].x),wrapCoordinate(coord.y,m.textureWrapping[slot].y));
    return readMaterialTexture(index,coord,surfaceLod);
  }
`;
}
export const textureSamplingWGSL = textureSamplingModule();
const materialBody = (
  indexed: boolean,
  hasMaterialTextures: boolean
) => /* wgsl */ ` fn worldNormalForGeometry(g:Geometry)->vec3f {
    let inverse=models[g.objectIdx].inverseWorld;
    return normalize(transpose(mat3x3f(inverse[0].xyz,inverse[1].xyz,inverse[2].xyz))*faces[g.faceIdx].plane.xyz);
  }
  // UV density and world area determine texel density; distance alone over-blurs buildings.
  fn textureLOD(hit:BVHIntersectionResult,ray:Ray)->f32 {
    ${
      hasMaterialTextures
        ? /* wgsl */ `
    let face=faces[hit.faceIdx];let model=models[hit.objectIdx];
    let a=(model.world*vec4f(face.e1,0)).xyz;let b=(model.world*vec4f(face.e2,0)).xyz;
    let duv1=faceVertexTexture(face,1u)-faceVertexTexture(face,0u);
    let duv2=faceVertexTexture(face,2u)-faceVertexTexture(face,0u);
    let uvArea=abs(duv1.x*duv2.y-duv1.y*duv2.x);
    let area=max(1e-20,length(cross(a,b)));let normal=normalize(cross(a,b));
    var sensorPixels=viewportf.x;
    if fovOrientation==1 {sensorPixels=viewportf.y;}
    if fovOrientation==2 {sensorPixels=length(viewportf);}
    var footprint=2.0*tan(cameraFovAngle*0.5)*hit.barycentric.x/sensorPixels;
    if projectionType==3 {footprint=2.0*cameraFovDistance/sensorPixels;}
    let grazing=sqrt(max(0.05,abs(dot(normal,ray.dir))));
    return max(0.0,log2(max(1e-8,materialTextureMaxDimension()*footprint*sqrt(uvArea/area)/grazing)));
    `
        : 'return 0.;'
    }
  }
  fn visibleMaterial(face:Face,uv:vec2f,front:bool)->bool {
    let m=materials[face.materialIdx];
    if !front && m.doubleSided==0u {return false;}
    if m.alphaCutoff<0.0 {return true;}
    let previousLod=surfaceLod;surfaceLod=0.0;
    let alpha=m.opacity*materialTexture(m,0u,faceTexture(face,uv)).a;
    surfaceLod=previousLod;
    return alpha>=m.alphaCutoff;
  }
  struct Surface {base:vec3f,emission:vec3f,normal:vec3f,metallic:f32,roughness:f32,transmission:f32,eta:f32}
  fn surfaceAt(hit:BVHIntersectionResult,ray:Ray)->Surface {
    let face=faces[hit.faceIdx];
    let mr=materialTexture(materials[face.materialIdx],2u,faceTexture(face,hit.barycentric.yz));
    return surfaceWithMR(hit,ray,mr);
  }
  fn surfaceWithMR(hit:BVHIntersectionResult,ray:Ray,mr:vec4f)->Surface {
    let face=faces[hit.faceIdx];let m=materials[face.materialIdx];let uv=faceTexture(face,hit.barycentric.yz);
    let model=models[hit.objectIdx];
    let normalMatrix=transpose(mat3x3f(model.inverseWorld[0].xyz,model.inverseWorld[1].xyz,model.inverseWorld[2].xyz));
    var n=normalize(normalMatrix*faceNormal(face,hit.barycentric.yz));
    if (m.doubleSided!=0u||m.transmission>0.)&&dot(n,ray.dir)>0.0 {n=-n;}
    if m.textureLayers.y>=0 {
      let duv1=faceVertexTexture(face,1u)-faceVertexTexture(face,0u);let duv2=faceVertexTexture(face,2u)-faceVertexTexture(face,0u);
      let det=duv1.x*duv2.y-duv1.y*duv2.x;
      if abs(det)>1e-8 {
        let rawT=(model.world*vec4f((face.e1*duv2.y-face.e2*duv1.y)/det,0)).xyz;
        let projected=rawT-n*dot(n,rawT);
        let fallback=cross(select(vec3f(0,1,0),vec3f(1,0,0),abs(n.y)>0.99),n);
        let tangent=normalize(select(fallback,projected,dot(projected,projected)>1e-20));let bitangent=cross(n,tangent)*sign(det);
        let value=materialTexture(m,1u,uv).xyz*2.0-1.0;
        let mapped=mat3x3f(tangent,bitangent,n)*vec3f(value.xy*m.normalScale,value.z);
        if dot(mapped,mapped)>1e-20 {n=normalize(mapped); }
      }
    }
    let entering=dot(worldNormalForGeometry(Geometry(ray.pos+ray.dir*hit.barycentric.x,1.,hit.faceIdx,hit.objectIdx)),ray.dir)<0.;
    let ior=max(1.0001,m.ior);
    let roughness=select(clamp(m.roughness*mr.g,.045,1.),0.,m.metallic*mr.b>=1.&&m.roughness*mr.g<=.001);
    return Surface(m.color*srgb_to_linear(materialTexture(m,0u,uv).rgb),m.emission*srgb_to_linear(materialTexture(m,3u,uv).rgb),n,m.metallic*mr.b,roughness,m.transmission,select(ior,1./ior,entering));
  }
  fn fresnel(f0:vec3f,cosine:f32)->vec3f{return f0+(vec3f(1)-f0)*pow(1.0-clamp(cosine,0.0,1.0),5.0);}
  fn ggxD(nh:f32,roughness:f32)->f32 {let a=roughness*roughness;let a2=a*a;let d=nh*nh*(a2-1.0)+1.0;return a2/(PI*d*d);}
  fn smithG(nv:f32,roughness:f32)->f32 {let a=roughness*roughness;return 2.0*nv/max(1e-8,nv+sqrt(a*a+(1.0-a*a)*nv*nv));}
  fn brdf(s:Surface,v:vec3f,l:vec3f)->vec3f {
    let nl=max(0.0,dot(s.normal,l));if nl<=0.0{return vec3f(0);}
    // Cached diffuse radiance belongs to the surface hemisphere, independent
    // of which camera peel observes the point. Only explicit two-sided
    // materials orient that hemisphere toward the incident camera ray.
    if s.metallic<0.0{return s.base*INV_PI;}
    if s.transmission>=1.||(s.metallic>=1.&&s.roughness<=.001){return vec3f(0);}
    let nv=max(0.0,dot(s.normal,v));if nv<=0.0{return vec3f(0);}
    let h=normalize(v+l);let nh=max(0.0,dot(s.normal,h));let vh=max(0.0,dot(v,h));
    let f=fresnel(mix(vec3f(0.04),s.base,s.metallic),vh);
    let spec=f*ggxD(nh,s.roughness)*smithG(nl,s.roughness)*smithG(nv,s.roughness)/max(1e-8,4.0*nl*nv);
    return ((vec3f(1)-f)*(1.0-s.metallic)*s.base*INV_PI+spec)*(1.-s.transmission);
  }
  fn bsdfPDF(s:Surface,v:vec3f,direction:vec3f)->f32 {
    let nl=max(0.0,dot(s.normal,direction));if nl<=0.0{return 0.0;}if s.metallic<0.0{return nl*INV_PI;}
    if s.transmission>=1.||(s.metallic>=1.&&s.roughness<=.001){return 0.;}
    let probability=select(0.5,1.,s.metallic>=1.);let h=normalize(v+direction);
    let specPdf=ggxD(max(0.0,dot(s.normal,h)),s.roughness)*max(0.0,dot(s.normal,h))/max(1e-8,4.0*abs(dot(v,h)));
    return ((1.0-probability)*nl*INV_PI+probability*specPdf)*(1.-s.transmission);
  }
  struct BSDFSample {direction:vec3f,weight:vec3f,pdf:f32,delta:bool}
  fn dielectricFresnel(cosine:f32,eta:f32)->f32{
    let sin2=eta*eta*max(0.,1.-cosine*cosine);if sin2>=1.{return 1.;}
    let ct=sqrt(max(0.,1.-sin2));
    let rs=(eta*cosine-ct)/max(eta*cosine+ct,1e-8);let rp=(cosine-eta*ct)/max(cosine+eta*ct,1e-8);
    return clamp(.5*(rs*rs+rp*rp),0.,1.);
  }
  fn sampleBSDF(s:Surface,v:vec3f)->BSDFSample {
    return sampleBSDFCore(s,v,${indexed ? `sample2D(${SampleDimension.BSDF}u)` : 'random_2()'},${indexed});
  }
  fn sampleBSDFWithUV(s:Surface,v:vec3f,u:vec2f)->BSDFSample {
    return sampleBSDFCore(s,v,u,false);
  }
  fn sampleBSDFCore(s:Surface,v:vec3f,u:vec2f,nativeDiffuse:bool)->BSDFSample {
    let lobe=${indexed ? `independent1D(${SampleDimension.Lobe}u)` : 'random_1()'};
    if s.metallic>=0.{
      if lobe<s.transmission{
        let cosine=clamp(dot(s.normal,v),0.,1.);let f=dielectricFresnel(cosine,s.eta);
        if lobe/max(s.transmission,1e-8)<f{return BSDFSample(reflect(-v,s.normal),vec3f(1),s.transmission*f,true);}
        let direction=refract(-v,s.normal,s.eta);
        return BSDFSample(normalize(direction),s.base*(s.eta*s.eta),s.transmission*(1.-f),true);
      }
      if s.metallic>=1.&&s.roughness<=.001{return BSDFSample(reflect(-v,s.normal),s.base,1.,true);}
    }
    let probability=select(select(0.5,1.,s.metallic>=1.),0.0,s.metallic<0.0);
    var direction=sample_cosine_weighted_hemisphere(u,1,s.normal);
    ${indexed ? 'if nativeDiffuse{direction=sampleDiffuseDirection(s.normal);}' : ''}
    if select(lobe,(lobe-s.transmission)/max(1e-8,1.-s.transmission),s.metallic>=0.)<probability {
      let u=${indexed ? 'u' : 'random_2()'};let a=s.roughness*s.roughness;
      let cosTheta=sqrt((1.0-u.x)/(1.0+(a*a-1.0)*u.x));let sinTheta=sqrt(max(0.0,1.0-cosTheta*cosTheta));let phi=2.0*PI*u.y;
      let axis=select(vec3f(0,1,0),vec3f(1,0,0),abs(s.normal.y)>0.99);
      let t=normalize(cross(axis,s.normal));let b=cross(s.normal,t);
      let h=normalize(t*cos(phi)*sinTheta+b*sin(phi)*sinTheta+s.normal*cosTheta);
      direction=reflect(-v,h);
    }
    let nl=max(0.0,dot(s.normal,direction));if nl<=0.0{return BSDFSample(direction,vec3f(0),0.0,false);}
    let pdf=bsdfPDF(s,v,direction);
    return BSDFSample(direction,brdf(s,v,direction)*nl/max(pdf,1e-8),pdf,false);
  }
`;
export const materialModule = (
  arrayCount = 1,
  indexed = false,
  hasMaterialTextures = true
) =>
  textureSamplingModule(arrayCount) +
  materialBody(indexed, hasMaterialTextures);
export default materialModule();
