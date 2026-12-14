import type { RendererSettings } from '../store';
import { SkyboxType, usesSharedGI } from '../store';

export const diffuseTypes = /* wgsl */ `
  struct DiffuseGuide {albedo:vec4f,emission:vec4f,direct:vec4f,source:vec4f}
`;

/** A diffuse-only control-variate decomposition of the retained radiance.
 * Re-evaluated direct lighting uses stable random numbers and a geometry cache.
 * The signed residual must remain signed: direct + residual equals the original
 * estimate before filtering. No new samples are inserted into retained history.
 */
export function diffusePrepareShader(
  settings: RendererSettings,
  environment: boolean,
  runtime = false,
  presented = false
) {
  const gi = usesSharedGI(settings) && !presented;
  const observation = presented
    ? `var s=loadPresentedGeometry(bucket);
      let raw=textureLoad(presentedSignal,id.xy,id.z);
      s.weight=1.;s.contribution=raw.rgb/max(raw.w,1.);
      if s.birth==0u&&raw.w>0.{s.birth=1u;s.objectIdx=MISS_OBJECT;}`
    : 'let s=loadCurrentSample(bucket*SAMPLE_CAPACITY+i);';
  return /* wgsl */ `
  ${diffuseTypes}
  fn diffuseWord(h:u32,v:u32)->u32{return (h^v)*16777619u;}
  fn diffuseSurface(s:HistorySample)->Surface {
    let face=faces[s.faceIdx];let m=models[s.objectIdx];
    let p=(m.inverseWorld*vec4f(s.position,1)).xyz-face.p0;
    let xx=dot(face.e1,face.e1);let xy=dot(face.e1,face.e2);let yy=dot(face.e2,face.e2);
    let denominator=max(xx*yy-xy*xy,1e-30);
    let uv=vec2f((yy*dot(p,face.e1)-xy*dot(p,face.e2))/denominator,(xx*dot(p,face.e2)-xy*dot(p,face.e1))/denominator);
    var normal=normalize(transpose(mat3x3f(m.inverseWorld[0].xyz,m.inverseWorld[1].xyz,m.inverseWorld[2].xyz))*face.plane.xyz)*select(1.0,-1.0,materials[faces[s.faceIdx].materialIdx].doubleSided!=0u&&s.frontFace==0u);
    let ray=Ray(viewMatrix[3].xyz,normalize(s.position-viewMatrix[3].xyz));
    let hit=BVHIntersectionResult(true,vec3f(distance(s.position,viewMatrix[3].xyz),uv),s.faceIdx,s.objectIdx);
    surfaceLod=textureLOD(hit,ray);
    var surface=surfaceAt(hit,Ray(s.position+normal,-normal));surface.metallic=-1.0;return surface;
  }
  fn diffuseDirect(s:HistorySample,surface:Surface)->vec3f {
    let normal=worldNormalForGeometry(Geometry(s.position,1,s.faceIdx,s.objectIdx))*select(1.0,-1.0,materials[faces[s.faceIdx].materialIdx].doubleSided!=0u&&s.frontFace==0u);
    let point=offsetRay(s.position,normal);let view=normalize(viewMatrix[3].xyz-s.position);
    var value=directRadiance(surface,point,view);
    ${
      settings.skybox === SkyboxType.Plain
        ? `
    let direction=normalize(${runtime ? 'lightingParameters.sun.xyz' : `vec3f(${settings.sunDirection.join(',')})`});
    if !sceneAnyHit(Ray(point,direction),f32max){value+=surface.base*max(0.0,dot(surface.normal,direction))*${runtime ? 'lightingParameters.sun.w' : settings.sunIntensity};}
    `
        : ''
    }
    ${
      environment
        ? `
    let light=importanceSampleSkybox(random_2());let direction=uv_to_direction(light.xy);
    let cosine=max(0.0,dot(surface.normal,direction));
    if light.z>0.0&&cosine>0.0&&!sceneAnyHit(Ray(point,direction),f32max){value+=surface.base*INV_PI*sampleSkyboxTexture(light.xy)*cosine/light.z;}
    `
        : ''
    }
    return value;
  }
  @compute @workgroup_size(8,8)
  fn prepareDiffuse(@builtin(global_invocation_id) id:vec3u){
    if any(id.xy>=viewport){return;}layer=id.z;counter=frame.counter;
    let bucket=id.x+id.y*viewport.x+id.z*viewport.x*viewport.y;
    var total=vec3f(0);var weight=0.0;var geometryKey=0u;var progress=0u;
    for(var i=0u;i<${presented ? '1u' : 'SAMPLE_CAPACITY'};i++){
      ${observation}
      if s.birth==0u${gi ? '||(s.gi.flags&GI_SECONDARY)!=0u' : ''}{continue;}
      total+=s.contribution*s.weight;weight+=s.weight;${gi ? 'progress+=s.gi.updates;' : ''}
      var h=diffuseWord(2166136261u,s.birth);h=diffuseWord(h,s.objectIdx);h=diffuseWord(h,s.faceIdx);
      h=diffuseWord(h,bitcast<u32>(s.position.x));h=diffuseWord(h,bitcast<u32>(s.position.y));h=diffuseWord(h,bitcast<u32>(s.position.z));
      h=diffuseWord(h,bitcast<u32>(s.weight));geometryKey+=h;
    }
    if weight==0.0{
      var empty:DiffuseGuide;empty.albedo=vec4f(1);currentDiffuseGuides[bucket]=empty;
      textureStore(directSignal,id.xy,id.z,vec4f(0));textureStore(indirectSignal,id.xy,id.z,vec4f(0));return;
    }
    geometryKey=(geometryKey&0x7f7fffffu)|1u;
    var guide=previousDiffuseGuides[bucket];
    let reuse=counter>0u&&guide.source.y>0.0&&bitcast<u32>(guide.source.x)==geometryKey&&frame.motion==0u;
    if !reuse||guide.source.z!=f32(progress) {
      var albedo=vec3f(0);var emission=vec3f(0);var direct=vec3f(0);
      for(var i=0u;i<${presented ? '1u' : 'SAMPLE_CAPACITY'};i++){
        ${observation}
        if s.birth==0u${gi ? '||(s.gi.flags&GI_SECONDARY)!=0u' : ''}{continue;}
        if s.objectIdx==MISS_OBJECT{albedo+=vec3f(s.weight);direct+=s.contribution*s.weight;continue;}
        let surface=diffuseSurface(s);albedo+=surface.base*s.weight;emission+=surface.emission*s.weight;
        rng_state=diffuseWord(diffuseWord(diffuseWord(geometryKey,s.birth),i),u32(select(0.0,guide.source.w,reuse)));
        direct+=diffuseDirect(s,surface)*s.weight;
      }
      var mean=direct/weight;var variance=0.0;var batches=1.0;
      if reuse {
        let n=guide.source.w;batches=n+1.0;
        let factor=max(albedo/weight,vec3f(0.0001));
        let oldLum=dot(guide.direct.rgb/factor,vec3f(0.2126,0.7152,0.0722));
        let newLum=dot(mean/factor,vec3f(0.2126,0.7152,0.0722));
        mean=mix(guide.direct.rgb,mean,1.0/batches);
        let meanLum=dot(mean/factor,vec3f(0.2126,0.7152,0.0722));
        let m2=guide.direct.w*n*max(0.0,n-1.0)+(newLum-oldLum)*(newLum-meanLum);
        variance=max(0.0,m2/(batches*(batches-1.0)));
      }
      guide=DiffuseGuide(vec4f(albedo/weight,1),vec4f(emission/weight,0),vec4f(mean,variance),vec4f(bitcast<f32>(geometryKey),1,f32(progress),batches));
    }
    currentDiffuseGuides[bucket]=guide;
    let factor=max(guide.albedo.rgb,vec3f(0.0001));
    let direct=guide.direct.rgb/factor;
    let residual=(total/weight-guide.emission.rgb-guide.direct.rgb)/factor;
    textureStore(directSignal,id.xy,id.z,vec4f(direct*weight,weight));
    textureStore(indirectSignal,id.xy,id.z,vec4f(residual*weight,weight));
  }
`;
}

export const diffuseComposeShader = /* wgsl */ `
  ${diffuseTypes}
  @compute @workgroup_size(8,8)
  fn main(@builtin(global_invocation_id) id:vec3u){
    let size=textureDimensions(directImage);if any(id.xy>=size){return;}
    let idx=id.x+id.y*size.x+id.z*size.x*size.y;
    let direct=textureLoad(directImage,id.xy,id.z);let indirect=textureLoad(indirectImage,id.xy,id.z);
    let guide=guides[idx];var result=vec4f(0,0,0,-1);
    if direct.w>=0.0&&indirect.w>=0.0&&guide.source.y>0.0{
      result=vec4f((direct.rgb+indirect.rgb)*guide.albedo.rgb+guide.emission.rgb,direct.w+indirect.w);
    }
    textureStore(outputImage,id.xy,id.z,result);
  }
`;
