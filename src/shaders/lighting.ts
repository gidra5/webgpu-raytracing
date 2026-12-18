import { SampleDimension } from '../sampling/types';
import analyticDiffuse, { triangleCosineIntegralWGSL } from './analyticDiffuse';
import {
  MeshLightSampling,
  VisibilityMode,
  type RendererSettings,
} from '../store';
export function visibilityOptions(
  settings: RendererSettings,
  runtime = false
): [number | string, VisibilityMode] {
  const mode =
    settings.sampling.visibilityMode >= VisibilityMode.RatioRR
      ? VisibilityMode.Off
      : settings.sampling.visibilityMode;
  return [
    mode === VisibilityMode.Off
      ? 1
      : runtime
        ? 'lightingParameters.visibility.x'
        : settings.sampling.visibilityCheckProbability,
    mode,
  ];
}
export const effectiveMeshSampling = (s: RendererSettings) =>
  s.meshLightSampling === MeshLightSampling.AnalyticDiffuse
    ? MeshLightSampling.Area
    : s.meshLightSampling;
export default (
  materialCount: number,
  lightCount: number,
  emitterOffset: number,
  emitterCount: number,
  indexed = false,
  method = MeshLightSampling.Area,
  visibilityCheckProbability: number | string = 1,
  visibilityMode = VisibilityMode.AssumeVisible,
  edit = false,
  diffuseControl = false
) => /* wgsl */ `
  // Next-event estimation: mesh emitters use a world-area × luminance CDF,
  // then a uniform point on the selected triangle. Punctual lights are delta
  // sources evaluated explicitly. Both estimators use the same cutout-aware BVH.
  fn emitterVisibility(ray:Ray,distance:f32)->vec3f {
    ${
      (typeof visibilityCheckProbability === 'string' ||
        visibilityCheckProbability < 1) &&
      visibilityMode === VisibilityMode.AssumeVisible
        ? `
    if ${indexed ? `independent1D(${SampleDimension.Visibility}u)` : 'random_1()'}>=${visibilityCheckProbability}{return vec3f(1);}
    // Signed control-variate correction. Never clamp individual observations.
    return vec3f(1.-f32(sceneAnyHit(ray,distance))/${visibilityCheckProbability});
    `
        : 'return vec3f(select(1.,0.,sceneAnyHit(ray,distance)));'
    }
  }
  fn emitterIdentity(choice:f32)->u32 {
    var low=0u;var high=${emitterCount}u;
    while low<high{let mid=(low+high)/2u;let cdf=bitcast<f32>(bvhFaces[${emitterOffset}u+mid*4u+2u]);if cdf<=choice{low=mid+1u;}else{high=mid;}}
    return min(low,${Math.max(0, emitterCount - 1)}u)+1u;
  }
  fn punctualLightRadiance(surface:Surface,point:vec3f,view:vec3f,i:u32,visibility:bool)->vec3f {
    return punctualAt(surface,point,view,materials[${materialCount}u+i],visibility);
  }
  fn punctualAt(surface:Surface,point:vec3f,view:vec3f,light:Material,visibility:bool)->vec3f {
      var color=vec3f(0);
      let kind=u32(light.metallic);
      var direction=-light.textureTransforms[0].xyz;var distance=1e30;var attenuation=light.roughness;
      if kind>0u {let delta=light.emission-point;distance=length(delta);direction=delta/max(distance,1e-8);attenuation/=max(distance*distance,1e-6);
        if light.opacity>0.0{attenuation*=pow(clamp(1.0-pow(distance/light.opacity,4.0),0.0,1.0),2.0);}
        if kind==2u {let cosine=dot(-direction,normalize(light.textureTransforms[0].xyz));attenuation*=smoothstep(light.normalScale,light.alphaCutoff,cosine);}
      }
      let cosine=max(0.0,dot(surface.normal,direction));
      if cosine>0.0 {if !visibility || !sceneAnyHit(Ray(point,direction),distance-0.0001){color+=brdf(surface,view,direction)*cosine*light.color*attenuation;}}
    return color;
  }
  fn punctualRadiance(surface:Surface,point:vec3f,view:vec3f,visibility:bool)->vec3f {
    var color=vec3f(0);
    for(var i=0u;i<${lightCount}u;i++){color+=punctualLightRadiance(surface,point,view,i,visibility);}
    return color;
  }
  ${diffuseControl ? triangleCosineIntegralWGSL : ''}
  fn emitterRadiance(surface:Surface,point:vec3f,view:vec3f,random:vec3f,visibility:bool)->vec3f {
    return emitterEstimate(surface,point,view,random,visibility${edit ? ',surface,false' : ''});
  }
  fn emitterEstimate(surface:Surface,point:vec3f,view:vec3f,random:vec3f,visibility:bool${edit ? ',before:Surface,difference:bool' : ''})->vec3f {
    var color=vec3f(0);
    if ${emitterCount}u>0u {
      let choice=min(random.x,0.9999999);var low=0u;var high=${emitterCount}u;
      while low<high {let mid=(low+high)/2u;let cdf=bitcast<f32>(bvhFaces[${emitterOffset}u+mid*4u+2u]);if cdf<=choice{low=mid+1u;}else{high=mid;}}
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
      ${
        diffuseControl
          ? `// Per-emitter zero-mean control. Integrate the unoccluded cosine
      // lobe even when this particular draw is below the receiver horizon.
      // All sampled visibility, Fresnel and glossy terms remain in the estimator.
      if probability>0.&&lightCosine>0.&&lightMaterial.alphaCutoff<0.&&surface.metallic<1.&&surface.transmission<1. {
        let world=models[objectIdx].world;
        let a=(world*vec4f(face.p0,1)).xyz;
        let b=a+(world*vec4f(face.e1,0)).xyz;
        let c=a+(world*vec4f(face.e2,0)).xyz;
        let integral=diffuseTriangleCosineIntegral(point,surface.normal,a,b,c);
        let sample=surfaceCosine*lightCosine*area/max(1e-20,distance*distance);
        let diffuse=select(.96*(1.-surface.metallic)*(1.-surface.transmission),1.,surface.metallic<0.);
        // Freeze a single texture value for the entire triangle. Using the
        // random endpoint to scale this difference would bias textured lights.
        let centroid=faceTexture(face,vec2f(1./3.));
        let tint=srgb_to_linear(materialTexture(lightMaterial,3u,centroid).rgb);
        color+=surface.base*lightMaterial.emission*tint*(diffuse*INV_PI*(integral-sample)/probability);
      }`
          : ''
      }
      if surfaceCosine>0.0&&lightCosine>0.0&&probability>0.0&&visibleMaterial(face,uv,true) {
        // Reduce the live material/receiver payload across the shadow traversal
        // to its unoccluded RGB weight. Visibility still multiplies it afterward.
        let texel=srgb_to_linear(materialTexture(lightMaterial,3u,faceTexture(face,uv)).rgb);
        var reflected=brdf(surface,view,direction)*(lightMaterial.emission*texel);
        ${
          edit
            ? `if difference{
          reflected-=brdf(before,view,direction)*(previousMaterials[face.materialIdx].emission*texel);
          if all(reflected==vec3f(0)){return vec3f(0);}
        }`
            : ''
        }
        let unoccludedWeight=reflected*surfaceCosine*lightCosine*area/max(1e-10,distance*distance*probability);
        ${edit ? 'if difference{return select(unoccludedWeight,vec3f(0),sceneAnyHit(Ray(point,direction),distance-0.0001));}' : ''}
        var visibilityWeight=vec3f(1);if visibility{visibilityWeight=emitterVisibility(Ray(point,direction),distance-0.0001);}
        if any(visibilityWeight!=vec3f(0)) {
        color+=unoccludedWeight*visibilityWeight;
      }}
    }
    return color;
  }
  // Records are ordered by (instance, triangle), independently of their CDF.
  // This evaluates the same emitter proposal at a BRDF-generated endpoint.
  fn emitterForHit(objectIdx:u32,faceIdx:u32)->u32 {
    var low=0u;var high=${emitterCount}u;
    while low<high {
      let mid=(low+high)/2u;let base=${emitterOffset}u+mid*4u;
      let object=bvhFaces[base];let face=bvhFaces[base+1u];
      if object<objectIdx || (object==objectIdx && face<faceIdx){low=mid+1u;}else{high=mid;}
    }
    if low<${emitterCount}u {
      let base=${emitterOffset}u+low*4u;
      if bvhFaces[base]==objectIdx && bvhFaces[base+1u]==faceIdx{return low;}
    }
    return ${emitterCount}u;
  }
  fn emitterSolidAnglePDF(selected:u32,distance:f32,lightCosine:f32)->f32 {
    let base=${emitterOffset}u+selected*4u;
    let area=bitcast<f32>(bvhFaces[base+3u]);
    let previous=select(0.0,bitcast<f32>(bvhFaces[${emitterOffset}u+max(1u,selected)*4u-2u]),selected>0u);
    let probability=bitcast<f32>(bvhFaces[base+2u])-previous;
    if area<=0.0 || probability<=0.0 || lightCosine<=0.0{return 0.0;}
    return probability*distance*distance/(area*lightCosine);
  }
  fn mixtureEmitterRadiance(surface:Surface,point:vec3f,view:vec3f,random:vec3f)->vec3f {
    // One-sample balance MIS: choose a proposal, then divide by its complete
    // 50/50 mixture density in solid angle. There is only one visibility ray.
    var selected=${emitterCount}u;var objectIdx=0u;var faceIdx=0u;
    var uv=vec2f(0);var direction=vec3f(0);var distance=0.0;
    let fromArea=random.x<0.5;
    if fromArea {
      selected=emitterIdentity(min(2.0*random.x,0.9999999))-1u;
      let base=${emitterOffset}u+selected*4u;objectIdx=bvhFaces[base];faceIdx=bvhFaces[base+1u];
      uv=sample_intriangle(random.yz);
      let lightPoint=(models[objectIdx].world*vec4f(facePoint(faces[faceIdx],uv),1)).xyz;
      let delta=lightPoint-point;distance=length(delta);direction=delta/max(distance,1e-8);
    } else {
      let sample=sampleBSDFWithUV(surface,view,random.yz);
      if sample.pdf<=0.0||sample.delta{return vec3f(0);}
      direction=sample.direction;
      // Opaque backfaces still occlude light; alpha cutouts remain transparent.
      let hit=rayGeometryIntersectBVH(Ray(point,direction),Interval(0.00001,f32max));
      if !hit.hit{return vec3f(0);}
      objectIdx=hit.objectIdx;faceIdx=hit.faceIdx;uv=hit.barycentric.yz;distance=hit.barycentric.x;
      selected=emitterForHit(objectIdx,faceIdx);
      if selected==${emitterCount}u{return vec3f(0);}
    }
    let face=faces[faceIdx];let material=materials[face.materialIdx];
    let inverse=models[objectIdx].inverseWorld;
    let normal=normalize(transpose(mat3x3f(inverse[0].xyz,inverse[1].xyz,inverse[2].xyz))*face.plane.xyz);
    let lightCosine=select(max(0.0,dot(normal,-direction)),abs(dot(normal,-direction)),material.doubleSided!=0u);
    let cosine=max(0.0,dot(surface.normal,direction));
    if cosine<=0.0 || lightCosine<=0.0 || !visibleMaterial(face,uv,true){return vec3f(0);}
    let pdf=0.5*(emitterSolidAnglePDF(selected,distance,lightCosine)+bsdfPDF(surface,view,direction));
    if !(pdf>0.0){return vec3f(0);}
    var visibilityWeight=vec3f(1);if fromArea {visibilityWeight=emitterVisibility(Ray(point,direction),distance-0.0001);if all(visibilityWeight==vec3f(0)){return vec3f(0);}}
    let emission=material.emission*srgb_to_linear(materialTexture(material,3u,faceTexture(face,uv)).rgb);
    return brdf(surface,view,direction)*emission*cosine/pdf*visibilityWeight;
  }
  ${
    visibilityMode >= VisibilityMode.RatioRR ||
    method === MeshLightSampling.AnalyticDiffuse
      ? analyticDiffuse +
        /*wgsl*/ `
  fn analyticUnoccluded(surface:Surface,point:vec3f)->vec3f {
    var sum=vec3f(0);
    for(var i=0u;i<${emitterCount}u;i++){
      let at=${emitterOffset}u+i*4u;let object=bvhFaces[at];let face=faces[bvhFaces[at+1u]];
      if !analyticEmitterEligible(face){continue;}
      let material=materials[face.materialIdx];let model=models[object];
      let a=(model.world*vec4f(face.p0,1)).xyz;
      let b=(model.world*vec4f(face.p0+face.e1,1)).xyz;
      let c=(model.world*vec4f(face.p0+face.e2,1)).xyz;
      let inverse=model.inverseWorld;
      let normal=transpose(mat3x3f(inverse[0].xyz,inverse[1].xyz,inverse[2].xyz))*face.plane.xyz;
      if material.doubleSided==0u&&dot(normal,point-a)<=0.{continue;}
      sum+=material.emission*diffuseTriangleCosineIntegral(point,surface.normal,a,b,c);
    }
    return surface.base*INV_PI*sum;
  }
  fn analyticRatioRadiance(surface:Surface,point:vec3f,view:vec3f,random:vec3f)->vec3f {
    ${visibilityMode >= VisibilityMode.RatioRR ? 'let prediction=visibilityPrediction(point,surface.normal);let ratio=prediction.ratio;let warm=prediction.warm;' : 'let ratio=vec3f(1);let warm=true;'}
    // A cold predictor must not seed Keep-first records with U-F residuals
    // that would only cancel across future observations. At p=1, use ordinary
    // shadow-tested NEE as well: blocked connections then contribute exactly 0.
    let fullyTraced=${visibilityMode === VisibilityMode.RatioScale ? 'false' : `f32(${visibilityCheckProbability})>=1.${visibilityMode === VisibilityMode.RatioRR || visibilityMode === VisibilityMode.AdaptiveRatioRR ? '||!warm' : ''}`};
    var analytic=vec3f(0);if !fullyTraced{analytic=analyticUnoccluded(surface,point);}
    let baseline=analytic*ratio;
    let selected=emitterIdentity(min(random.x,.9999999))-1u;
    let at=${emitterOffset}u+selected*4u;let object=bvhFaces[at];let face=faces[bvhFaces[at+1u]];
    // Paired estimates: this exact F (including its light-selection PDF) is
    // added to both denominator and visible numerator on checked observations.
    let unoccluded=emitterRadiance(surface,point,view,random,false);
    if !any(unoccluded>vec3f(0)){return baseline;}
    let uv=sample_intriangle(random.yz);
    let endpoint=(models[object].world*vec4f(facePoint(face,uv),1)).xyz;
    let delta=endpoint-point;let distance=length(delta);let ray=Ray(point,delta/max(distance,1e-8));
    if !analyticEmitterEligible(face){
      // Textured/cutout lights retain their full stochastic estimate, outside U.
      if sceneAnyHit(ray,distance-.0001){return baseline;}return baseline+unoccluded;
    }
    ${
      visibilityMode === VisibilityMode.AdaptiveRatioRR
        ? `
    // For binary visibility with a frozen local mean r, expected squared
    // miss is r*(1-r). Retain an exploration floor for changed occluders.
    let uncertainty=ratio*(vec3f(1)-ratio);
    let observations=f32(visibilityCache[prediction.slot].frozenCount);
    let risk=clamp(sqrt(4.*max(uncertainty.x,max(uncertainty.y,uncertainty.z))+1./max(1.,observations)),0.,1.);
    let p=select(1.,mix(f32(${visibilityCheckProbability}),1.,risk),warm);`
        : `let p=select(1.,f32(${visibilityCheckProbability}),warm);`
    }
    var checked=true;if p<1.{checked=${indexed ? `independent1D(${SampleDimension.Visibility}u)` : 'random_1()'}<p;}
    var visible=1.;if checked{
      visible=select(1.,0.,sceneAnyHit(ray,distance-.0001));
      ${visibilityMode >= VisibilityMode.RatioRR ? 'visibilityObserve(prediction,unoccluded,visible>0.,p);' : ''}
    }
    if fullyTraced{return unoccluded*visible;}
    ${
      visibilityMode === VisibilityMode.RatioScale
        ? `
    if !warm&&checked{
      // N=1 paired ratio in observed channels, until past sums are available.
      return analytic*select(ratio,vec3f(visible),unoccluded>vec3f(0));
    }
    return baseline;
    `
        : `
    // Analytic control variate with an independently frozen learned ratio:
    // U*r + R/p * F*(V-r). Unbiased when U is the exact unoccluded integral.
    if checked{return baseline+unoccluded*(vec3f(visible)-ratio)/p;}
    return baseline;
    `
    }
  }
  `
      : ''
  }
  fn meshRadiance(surface:Surface,point:vec3f,view:vec3f,random:vec3f)->vec3f {
    if ${emitterCount}u==0u{return vec3f(0);}
    return ${visibilityMode >= VisibilityMode.RatioRR || method === MeshLightSampling.AnalyticDiffuse ? 'analyticRatioRadiance(surface,point,view,random)' : method === MeshLightSampling.Area ? 'emitterRadiance(surface,point,view,random,true)' : 'mixtureEmitterRadiance(surface,point,view,random)'};
  }
  fn directRadiance(surface:Surface,point:vec3f,view:vec3f)->vec3f {
    var color=punctualRadiance(surface,point,view,true);
    if ${emitterCount}u>0u {let choice=${indexed ? `independent1D(${SampleDimension.LightChoice}u)` : 'random_1()'};let uv=${indexed ? `sample2D(${SampleDimension.LightPoint}u)` : 'random_2()'};color+=meshRadiance(surface,point,view,vec3f(choice,uv));}
    return color;
  }
`;
