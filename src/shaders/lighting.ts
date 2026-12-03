import { SampleDimension } from '../sampling/types';
export default (
  materialCount: number,
  lightCount: number,
  emitterOffset: number,
  emitterCount: number,
  indexed = false
) => /* wgsl */ `
  fn emitterIdentity(choice:f32)->u32 {
    var low=0u;var high=${emitterCount}u;
    while low<high{let mid=(low+high)/2u;let cdf=bitcast<f32>(bvhFaces[${emitterOffset}u+mid*4u+2u]);if cdf<choice{low=mid+1u;}else{high=mid;}}
    return min(low,${Math.max(0, emitterCount - 1)}u)+1u;
  }
  fn punctualRadiance(surface:Surface,point:vec3f,view:vec3f,visibility:bool)->vec3f {
    var color=vec3f(0);
    for(var i=0u;i<${lightCount}u;i++) {
      let light=materials[${materialCount}u+i];let kind=u32(light.metallic);
      var direction=-light.textureTransforms[0].xyz;var distance=1e30;var attenuation=light.roughness;
      if kind>0u {let delta=light.emission-point;distance=length(delta);direction=delta/max(distance,1e-8);attenuation/=max(distance*distance,1e-6);
        if light.opacity>0.0{attenuation*=pow(clamp(1.0-pow(distance/light.opacity,4.0),0.0,1.0),2.0);}
        if kind==2u {let cosine=dot(-direction,normalize(light.textureTransforms[0].xyz));attenuation*=smoothstep(light.normalScale,light.alphaCutoff,cosine);}
      }
      let cosine=max(0.0,dot(surface.normal,direction));
      if cosine>0.0 {if !visibility || !sceneAnyHit(Ray(point,direction),distance-0.0001){color+=brdf(surface,view,direction)*cosine*light.color*attenuation;}}
    }
    return color;
  }
  fn emitterRadiance(surface:Surface,point:vec3f,view:vec3f,random:vec3f,visibility:bool)->vec3f {
    var color=vec3f(0);
    if ${emitterCount}u>0u {
      let choice=min(random.x,0.9999999);var low=0u;var high=${emitterCount}u;
      while low<high {let mid=(low+high)/2u;let cdf=bitcast<f32>(bvhFaces[${emitterOffset}u+mid*4u+2u]);if cdf<choice{low=mid+1u;}else{high=mid;}}
      let selected=min(low,${Math.max(0, emitterCount - 1)}u);let base=${emitterOffset}u+selected*4u;
      let objectIdx=bvhFaces[base];let face=faces[bvhFaces[base+1u]];let area=bitcast<f32>(bvhFaces[base+3u]);
      let previous=select(0.0,bitcast<f32>(bvhFaces[${emitterOffset}u+max(1u,selected)*4u-2u]),selected>0u);
      let probability=bitcast<f32>(bvhFaces[base+2u])-previous;
      let uv=sample_intriangle(random.yz);let lightPoint=(models[objectIdx].world*vec4f(facePoint(face,uv),1)).xyz;
      let inverse=models[objectIdx].inverseWorld;
      let lightNormal=normalize(transpose(mat3x3f(inverse[0].xyz,inverse[1].xyz,inverse[2].xyz))*face.plane.xyz);
      let delta=lightPoint-point;let distance=length(delta);let direction=delta/max(distance,1e-8);
      let lightMaterial=materials[face.materialIdx];
      let lightCosine=select(max(0.0,dot(lightNormal,-direction)),abs(dot(lightNormal,-direction)),lightMaterial.doubleSided!=0u);
      let surfaceCosine=max(0.0,dot(surface.normal,direction));
      if surfaceCosine>0.0&&lightCosine>0.0&&probability>0.0&&visibleMaterial(face,uv,true) {if !visibility || !sceneAnyHit(Ray(point,direction),distance-0.0001) {
        let emission=lightMaterial.emission*srgb_to_linear(materialTexture(lightMaterial,3u,faceTexture(face,uv)).rgb);
        color+=brdf(surface,view,direction)*emission*surfaceCosine*lightCosine*area/max(1e-10,distance*distance*probability);
      }}
    }
    return color;
  }
  fn directRadiance(surface:Surface,point:vec3f,view:vec3f)->vec3f {
    var color=punctualRadiance(surface,point,view,true);
    if ${emitterCount}u>0u {let choice=${indexed ? `independent1D(${SampleDimension.LightChoice}u)` : 'random_1()'};let uv=${indexed ? `sample2D(${SampleDimension.LightPoint}u)` : 'random_2()'};color+=emitterRadiance(surface,point,view,vec3f(choice,uv),true);}
    return color;
  }
`;
