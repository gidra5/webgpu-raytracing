import { specularCommitWGSL } from './connections';
import { SampleDimension } from '../sampling/types';
import { SkyboxType, VisibilityMode } from '../store';
import { GISampleFlags } from '../shaders/sampleHistory';

export type WaveIntegratorOptions = {
  bounces: number;
  progressive: boolean;
  lightCount: number;
  emitterCount: number;
  environment: boolean;
  skybox: SkyboxType;
  visibilityMode: VisibilityMode;
  coherent?: boolean;
  directional?: boolean;
  physicalDirectional?: boolean;
  optical?: boolean;
};

export function rayObservationLayout(
  bounces: number,
  progressive: boolean,
  physical = false
) {
  if (!Number.isInteger(bounces) || bounces < 1 || bounces > 64)
    throw new Error('Unsupported job bounce count');
  const vertices = bounces + Number(progressive);
  // Every field has a multiple-of-16 footprint. Jobs finish their light queries
  // immediately; no deferred light state or in-flight path storage is needed.
  return { vertices, words: 64 + vertices * (physical ? 28 : 20) };
}

/** Conservative static traversal bound used only to bound the shader loop.
 * It does not reserve credits or change the configured job dispatch budget. */
export function completeJobQueryBound(
  options: Pick<
    WaveIntegratorOptions,
    | 'bounces'
    | 'progressive'
    | 'lightCount'
    | 'emitterCount'
    | 'environment'
    | 'skybox'
  >
) {
  const { vertices } = rayObservationLayout(
    options.bounces,
    options.progressive
  );
  if (!Number.isSafeInteger(options.lightCount) || options.lightCount < 0)
    throw Error('Invalid complete job light count');
  const lights =
    options.lightCount +
    Number(options.emitterCount > 0) +
    Number(options.environment) +
    Number(options.skybox === SkyboxType.Plain);
  return vertices * (1 + lights);
}

/** Every complete job finishes its local shading and query stages here. */
export function completeJobStepBound(
  options: Parameters<typeof completeJobQueryBound>[0]
) {
  return (
    4 * completeJobQueryBound(options) +
    8 * rayObservationLayout(options.bounces, options.progressive).vertices +
    8
  );
}

/**
 * A complete job evaluates a root and its local suffixes in one invocation.
 * Query callbacks perform actual traversals and read cached endpoint radiance;
 * the commit hook receives only complete root and secondary observations.
 *
 * Hooks: raySeedTarget(slot,serial)->bool initializes sampling/ray/stage and may
 * start from an exact known surface (stage.x=1); rayCachedRadiance(hit,ray)
 * returns RayCachedRadiance; rayPublishObservation(slot) admits/commits suffixes
 * by exact point key, never by the old cache offset.
 */
export function completeJobIntegratorWGSL(options: WaveIntegratorOptions) {
  const o = options;
  const { vertices } = rayObservationLayout(
    o.bounces,
    o.progressive,
    o.physicalDirectional
  );
  return /* wgsl */ `
struct WavePathVertex {
  point:vec4f,identity:vec4u,local:vec4f,edge:vec4f,emission:vec4f,
  ${o.physicalDirectional ? 'outgoing:vec4f,transport:vec4f,' : ''}
}
${o.optical ? 'fn opticalVertexTag(job:WaveObservation,index:u32)->OpticalPath{var result:OpticalPath;if job.stage.z==0u{result.event=u32(job.vertices[index].outgoing.w)|select(0u,OPTICAL_ENVIRONMENT_TAG,job.stage.x==0u&&job.hitIds.z==0u);}return result;}' : ''}
struct WaveObservation {
  ray:Ray,interval:vec4f,
  hit:vec4f,hitIds:vec4u,surface:Surface,point:vec4f,geometric:vec4f,
  throughput:vec4f,terminal:vec4f,local:vec4f,
  stage:vec4u,metadata:vec4u,
  vertices:array<WavePathVertex,${vertices}>,
}
struct RayCachedRadiance{found:bool,radiance:vec3f}
struct RayDirectSeed{ray:Ray,point:vec4f,identity:vec4u,kind:u32,receiver:u32${o.directional ? ',direction:vec3f,pdf:f32' : ''}${o.physicalDirectional ? ',outgoing:vec3f,transport:vec3f' : ''}}
struct RayDirectSurface{surface:Surface,ray:Ray,point:vec4f,geometric:vec4f}
struct RayDirectVertex{point:vec4f,identity:vec4u,value:vec3f}
fn waveSeed(slot:u32,serial:u32)->bool {
  var empty:WaveObservation;rayJob.data=empty;
  ${o.physicalDirectional ? 'rayConnectionActive=false;' : ''}
  if !raySeedTarget(slot,serial){return false;}
  var job=rayJob.data;job.throughput=vec4f(1,1,1,0);${o.physicalDirectional ? 'if rayConnectionActive{job.throughput.w=select(1.,-1.,(rayConnectionSource.connection.state&CONNECTION_DELTA)!=0u);}' : ''}
  if job.stage.x==0u{let interval=primaryCameraInterval(job.ray);job.interval=vec4f(interval.min,interval.max,0,0);rayJob.state=WAVE_CLOSEST;}
  else{rayJob.state=WAVE_SHADE;}
  rayJob.data=job;return true;
}
fn waveClosest(slot:u32){
  var job=rayJob.data;
  var hit:BVHIntersectionResult;
  if job.stage.y==0u${o.physicalDirectional ? '&&!rayConnectionActive' : ''}{hit=primaryScene(job.ray,Interval(job.interval.x,job.interval.y));}
  else{hit=scene(job.ray,Interval(min_dist,f32max));}
  job.hit=vec4f(hit.barycentric,0);job.hitIds=vec4u(hit.faceIdx,hit.objectIdx,u32(hit.hit),0u);
  rayJob.data=job;rayJob.state=WAVE_SHADE;
}
// Compatibility hook for the generic job driver. Complete jobs never suspend
// for shadow queries: each light estimator performs its traversal directly.
fn waveShadow(slot:u32){rayJob.state=WAVE_COMPLETE;}
fn waveEnvironment(job:ptr<function,WaveObservation>)->vec3f {
  ${
    o.environment
      ? `
  var uv=sample2D(${SampleDimension.Environment}u);
  ${o.coherent ? 'if (*job).stage.y==0u{uv=giCoherent2(uv,sampleContext.pixel,(*job).metadata.z,sampleContext.depthLayer,vec2u(viewport.x,(*job).metadata.w),0x91e10da5u);}' : ''}
  let light=importanceSampleSkybox(uv);
  let direction=uv_to_direction(light.xy);let cosine=max(0.,dot((*job).surface.normal,direction));
  if cosine<=0.||light.z<=0.{return vec3f(0);}
  if sceneAnyHit(Ray((*job).point.xyz,direction),f32max){return vec3f(0);}
  let competing=(*job).stage.y+1u<${o.bounces}u${o.progressive ? `||(*job).stage.y<${o.bounces}u` : ''};
  let weight=select(1.,light.z/max(1e-10,light.z+bsdfPDF((*job).surface,-(*job).ray.dir,direction)),competing);
  return brdf((*job).surface,-(*job).ray.dir,direction)*sampleSkyboxTexture(light.xy)*cosine/light.z*weight;`
      : 'return vec3f(0);'
  }
}
fn waveSun(job:ptr<function,WaveObservation>)->vec3f {
  ${
    o.skybox === SkyboxType.Plain
      ? `
  let direction=normalize(lightingParameters.sun.xyz);
  let cosine=max(0.,dot((*job).surface.normal,direction));if cosine<=0.{return vec3f(0);}
  var visible=false;
  if ((*job).hitIds.w&${GISampleFlags.SunVisibilityKnown}u)!=0u{visible=((*job).hitIds.w&${GISampleFlags.SunVisible}u)!=0u;}
  else{
    visible=!sceneAnyHit(Ray((*job).point.xyz,direction),f32max);
    (*job).hitIds.w=${GISampleFlags.SunVisibilityKnown}u|select(0u,${GISampleFlags.SunVisible}u,visible);
  }
  if visible{return brdf((*job).surface,-(*job).ray.dir,direction)*PI*cosine*lightingParameters.sun.w;}
  return vec3f(0);`
      : 'return vec3f(0);'
  }
}
fn waveShadeStep(slot:u32){
  var job=rayJob.data;
  sampleContext.vertex=job.stage.y;
  surfaceLod=job.geometric.w;
  let bounce=job.stage.y;${o.physicalDirectional ? 'rayCacheScale=1.;rayCacheOffset=vec3f(0);' : ''}
  if job.stage.x==0u {
    let hit=BVHIntersectionResult(job.hitIds.z!=0u,job.hit.xyz,job.hitIds.x,job.hitIds.y);
    // Known-fragment targets bypass camera queries altogether.
    if bounce==0u&&hit.hit&&job.metadata.y>0u{
      job.metadata.y--;job.interval.x=hit.barycentric.x+.00001;
      rayJob.data=job;rayJob.state=WAVE_CLOSEST;return;
    }
    if !hit.hit {
      // A resumed connection starts at job vertex zero, but remains a secondary
      // ray. Preserve its environment/MIS treatment across the job boundary.
      if bounce==0u${o.physicalDirectional ? '&&!rayConnectionActive' : ''} {
        job.terminal=vec4f(sampleSkyboxBackground(job.ray.dir),0);
      }else{
        var incoming=sampleSkybox(job.ray.dir);
        ${o.environment ? `if job.throughput.w>0.{let lightPDF=environmentPDF(job.ray.dir);incoming*=job.throughput.w/max(1e-10,job.throughput.w+lightPDF);}` : ''}
        job.terminal=vec4f(incoming,0);
      }
      rayJob.data=job;rayJob.state=WAVE_COMPLETE;return;
    }
    ${
      o.progressive || o.physicalDirectional
        ? `if bounce>0u{
      let cached=rayCachedRadiance(hit,job.ray);
      if cached.found{job.terminal=vec4f(cached.radiance,0);job.stage.z=1u;rayJob.data=job;rayJob.state=WAVE_COMPLETE;return;}
    }`
        : ''
    }
    let face=faces[hit.faceIdx];let inverse=models[hit.objectIdx].inverseWorld;
    var geometric=normalize(transpose(mat3x3f(inverse[0].xyz,inverse[1].xyz,inverse[2].xyz))*face.plane.xyz);
    let material=materials[face.materialIdx];
    if material.doubleSided==0u&&bounce>0u&&dot(geometric,job.ray.dir)>0.{
      rayJob.state=WAVE_COMPLETE;return;
    }
    job.hitIds.w=0u;
    let front=u32(dot(geometric,job.ray.dir)<0.);
    if material.doubleSided!=0u&&front==0u{geometric=-geometric;}
    surfaceLod=textureLOD(hit,job.ray);job.surface=surfaceAt(hit,job.ray);${o.physicalDirectional ? '' : 'job.surface.metallic=-1.;'}
    let position=job.ray.pos+job.ray.dir*hit.barycentric.x;
    job.geometric=vec4f(geometric,surfaceLod);
    job.point=vec4f(offsetRay(position,geometric),0);
    job.vertices[bounce].point=vec4f(position,surfaceLod);
    job.vertices[bounce].identity=vec4u(hit.faceIdx,hit.objectIdx,front,0u);
    job.stage.x=1u;
  }
  // Known exact roots enter here with their material/geometry already loaded.
  // Evaluate each estimator once, including its visibility query. The former
  // deferred path replayed the complete light proposal after every traversal.
  job.local=vec4f(0);
  if (bounce==0u${o.physicalDirectional ? '&&!rayConnectionActive' : ''})||${o.emitterCount}u==0u${o.physicalDirectional ? '||job.throughput.w<0.' : ''}{job.local=vec4f(job.surface.emission,0);}
  for(var light=0u;light<${o.lightCount}u;light++){
    job.local+=vec4f(punctualLightRadiance(job.surface,job.point.xyz,-job.ray.dir,light,true),0);
  }
  ${
    o.emitterCount > 0
      ? `{
    let choice=independent1D(${SampleDimension.LightChoice}u);let uv=sample2D(${SampleDimension.LightPoint}u);
    job.local+=vec4f(meshRadiance(job.surface,job.point.xyz,-job.ray.dir,vec3f(choice,uv)),0);
  }`
      : ''
  }
  job.local+=vec4f(waveEnvironment(&job),0);
  job.local+=vec4f(waveSun(&job),0);
  ${o.physicalDirectional ? 'job.local=vec4f(job.local.xyz*rayCacheScale+rayCacheOffset,0);' : ''}
  {
    job.vertices[bounce].local=vec4f(job.local.xyz,${o.directional ? 'job.vertices[bounce].local.w' : '0.'});
    job.vertices[bounce].emission=vec4f(job.surface.emission,${o.directional ? 'job.vertices[bounce].emission.w' : '0.'});
    job.vertices[bounce].identity.w=job.hitIds.w;
    job.stage.w=bounce+1u;
    if bounce+1u>=${vertices}u${o.physicalDirectional ? '&&!connectionReflective(job.vertices[bounce].identity.x)' : ''}{rayJob.data=job;rayJob.state=WAVE_COMPLETE;return;}
    ${o.coherent ? `var uv=sample2D(${SampleDimension.BSDF}u);if bounce==0u{uv=giCoherent2(uv,sampleContext.pixel,job.metadata.z,sampleContext.depthLayer,vec2u(viewport.x,job.metadata.w),0x735a2d97u);}var next=sampleBSDFWithUV(job.surface,-job.ray.dir,uv);` : 'var next=sampleBSDF(job.surface,-job.ray.dir);'}
    ${
      o.directional
        ? `if bounce==0u&&rayJob.selected!=0xffffffffu&&abs(job.vertices[0].edge.w)>0.{
      next.direction=directionalUnpack(vec2f(job.vertices[0].local.w,job.vertices[0].emission.w));next.pdf=abs(job.vertices[0].edge.w);
      next.weight=brdf(job.surface,-job.ray.dir,next.direction)*max(0.,dot(job.surface.normal,next.direction))/next.pdf;
      ${o.physicalDirectional ? 'next.delta=job.vertices[0].edge.w<0.;if next.delta{next.weight=job.vertices[0].transport.xyz;}' : ''}
    }`
        : ''
    }
    ${o.physicalDirectional ? 'next.weight*=rayCacheScale;' : ''}
    var edge=next.weight;let throughput=job.throughput.xyz*edge;
    if !(next.pdf>0.)||!all(abs(throughput)<vec3f(f32max))${o.directional ? (o.physicalDirectional ? '||all(next.weight==vec3f(0))' : '') : '||max(throughput.x,max(throughput.y,throughput.z))<1e-8'}{
      ${o.directional ? `let packed=directionalPack(job.geometric.xyz);job.vertices[bounce].edge=vec4f(0,0,0,${o.physicalDirectional ? '-1' : '1'});job.vertices[bounce].local.w=packed.x;job.vertices[bounce].emission.w=packed.y;` : ''}
      ${o.physicalDirectional ? 'job.vertices[bounce].outgoing=vec4f(-job.ray.dir,0);job.vertices[bounce].transport=vec4f(0);' : ''}
      rayJob.data=job;rayJob.state=WAVE_COMPLETE;return;
    }
    if bounce>=2u${o.directional ? '&&false' : ''}{
      let survive=clamp(max(throughput.x,max(throughput.y,throughput.z)),.05,.95);
      if independent1D(${SampleDimension.Roulette}u)>survive{
        rayJob.data=job;rayJob.state=WAVE_COMPLETE;return;
      }edge/=survive;
    }
    job.vertices[bounce].edge=vec4f(edge,${o.directional ? (o.physicalDirectional ? 'select(next.pdf,-next.pdf,next.delta)' : 'next.pdf') : '0.'});
    ${o.physicalDirectional ? `job.vertices[bounce].outgoing=vec4f(-job.ray.dir,0);job.vertices[bounce].transport=vec4f(next.weight,0);${o.optical ? `let lobe=independent1D(${SampleDimension.Lobe}u);let material=job.surface;var event=select(5u,4u,(lobe-material.transmission)/max(1e-8,1.-material.transmission)<select(.5,1.,material.metallic>=1.));if next.delta{event=select(select(1u,2u,material.transmission>0.),3u,dot(material.normal,next.direction)<0.);}job.vertices[bounce].outgoing.w=f32(event);` : ''}` : ''}
    ${o.directional ? 'let packedDirection=directionalPack(next.direction);job.vertices[bounce].local.w=packedDirection.x;job.vertices[bounce].emission.w=packedDirection.y;' : ''}
    job.throughput=vec4f(job.throughput.xyz*edge,${o.physicalDirectional ? 'select(next.pdf,-next.pdf,next.delta)' : 'next.pdf'});
    ${o.physicalDirectional ? 'let offsetNormal=select(-job.geometric.xyz,job.geometric.xyz,dot(job.geometric.xyz,next.direction)>=0.);job.point=vec4f(offsetRay(job.vertices[bounce].point.xyz,offsetNormal),0);' : ''}
    job.ray=Ray(job.point.xyz,next.direction);job.stage=vec4u(0u,bounce+1u,0u,job.stage.w);
    rayJob.state=WAVE_CLOSEST;
    ${o.physicalDirectional ? `if bounce+1u>=${vertices}u||(rayConnectionActive&&bounce==0u&&connectionReflective(job.vertices[bounce].identity.x)){rayJob.state=WAVE_COMPLETE;}` : ''}
  }
  rayJob.data=job;
}
fn waveShade(slot:u32){
  waveShadeStep(slot);
}
${
  o.physicalDirectional
    ? specularCommitWGSL(vertices, o.emitterCount, o.optical)
    : o.directional
      ? `fn waveCommit(slot:u32){
  var job=rayJob.data;var suffix=job.terminal.xyz;
  for(var n=job.stage.w;n>0u;n--){let vertex=job.vertices[n-1u];let incoming=suffix;
    suffix=vertex.local.xyz+vertex.edge.xyz*incoming;
    job.vertices[n-1u].local=vec4f(incoming,vertex.local.w);
    ${o.physicalDirectional && o.emitterCount > 0 ? 'var direct=vertex.local.xyz;if n>1u&&job.vertices[n-2u].edge.w>=0.{direct+=vertex.emission.xyz;}job.vertices[n-1u].emission=vec4f(direct,vertex.emission.w);' : 'job.vertices[n-1u].emission=vec4f(vertex.local.xyz,vertex.emission.w);'}
  }
  job.terminal=vec4f(suffix,0);rayJob.data=job;rayPublishObservation(slot);
}
`
      : `fn waveCommit(slot:u32){
  var job=rayJob.data;
  var suffix=job.terminal.xyz;
  for(var n=job.stage.w;n>0u;n--){
    let vertex=job.vertices[n-1u];suffix=vertex.local.xyz+vertex.edge.xyz*suffix;
    var value=suffix;
    if n>1u&&${o.emitterCount}u>0u{value+=vertex.emission.xyz;}
    job.vertices[n-1u].local=vec4f(value,0);
  }
  // Miss observations have no surface suffix, but still carry complete RGB.
  job.terminal=vec4f(suffix,0);rayJob.data=job;
  rayPublishObservation(slot);
}
`
}
${o.bounces === 1 && o.progressive ? directOneBounceWGSL(o) : ''}
`;
}

/** A root and one endpoint need no resumable path or dynamically indexed array. */
function directOneBounceWGSL(o: WaveIntegratorOptions) {
  return /* wgsl */ `
fn rayDirectNormal(hit:BVHIntersectionResult)->vec3f{
  let inverse=models[hit.objectIdx].inverseWorld;
  return normalize(transpose(mat3x3f(inverse[0].xyz,inverse[1].xyz,inverse[2].xyz))*faces[hit.faceIdx].plane.xyz);
}
fn rayDirectHitSurface(hit:BVHIntersectionResult,ray:Ray,normal:vec3f)->RayDirectSurface{
  surfaceLod=textureLOD(hit,ray);var surface=surfaceAt(hit,ray);surface.metallic=-1.;
  return RayDirectSurface(surface,ray,vec4f(offsetRay(ray.pos+ray.dir*hit.barycentric.x,normal),0),vec4f(normal,surfaceLod));
}
fn rayDirectLighting(data:RayDirectSurface,root:bool,flags:ptr<function,u32>)->vec3f{
  var value=vec3f(0);if root||${o.emitterCount}u==0u{value=data.surface.emission;}
  for(var light=0u;light<${o.lightCount}u;light++){value+=punctualLightRadiance(data.surface,data.point.xyz,-data.ray.dir,light,true);}
  ${o.emitterCount > 0 ? `let choice=independent1D(${SampleDimension.LightChoice}u);let uv=sample2D(${SampleDimension.LightPoint}u);value+=meshRadiance(data.surface,data.point.xyz,-data.ray.dir,vec3f(choice,uv));` : ''}
  ${
    o.environment
      ? `{
    var uv=sample2D(${SampleDimension.Environment}u);
    ${o.coherent ? 'if root{uv=giCoherent2(uv,sampleContext.pixel,seed,sampleContext.depthLayer,viewport,0x91e10da5u);}' : ''}
    let light=importanceSampleSkybox(uv);let direction=uv_to_direction(light.xy);let cosine=max(0.,dot(data.surface.normal,direction));
    if cosine>0.&&light.z>0.&&!sceneAnyHit(Ray(data.point.xyz,direction),f32max){
      let weight=select(1.,light.z/max(1e-10,light.z+bsdfPDF(data.surface,-data.ray.dir,direction)),root);
      value+=brdf(data.surface,-data.ray.dir,direction)*sampleSkyboxTexture(light.xy)*cosine/light.z*weight;
    }
  }`
      : ''
  }
  ${
    o.skybox === SkyboxType.Plain
      ? `{
    let direction=normalize(lightingParameters.sun.xyz);let cosine=max(0.,dot(data.surface.normal,direction));
    if cosine>0.{
      var visible=false;if ((*flags)&${GISampleFlags.SunVisibilityKnown}u)!=0u{visible=((*flags)&${GISampleFlags.SunVisible}u)!=0u;}
      else{visible=!sceneAnyHit(Ray(data.point.xyz,direction),f32max);(*flags)=${GISampleFlags.SunVisibilityKnown}u|select(0u,${GISampleFlags.SunVisible}u,visible);}
      if visible{value+=brdf(data.surface,-data.ray.dir,direction)*PI*cosine*lightingParameters.sun.w;}
    }
  }`
      : ''
  }
  return value;
}
fn waveRunDirect(slot:u32,serial:u32){
  let initial=raySeedDirect(slot,serial);if initial.kind==0xffffffffu{return;}
  var root:RayDirectVertex;var data:RayDirectSurface;
  sampleContext.vertex=0u;
  if initial.point.w==1.{
    data=rayDirectKnownSurface(initial);root.point=vec4f(initial.point.xyz,data.geometric.w);root.identity=initial.identity;
  }else{
    let ray=initial.ray;let hit=primaryScene(ray,primaryCameraInterval(ray));
    if !hit.hit{rayReleaseObservation(initial.kind,serial);return;}
    var normal=rayDirectNormal(hit);let front=u32(dot(normal,ray.dir)<0.);
    if materials[faces[hit.faceIdx].materialIdx].doubleSided!=0u&&front==0u{normal=-normal;}
    data=rayDirectHitSurface(hit,ray,normal);root.point=vec4f(ray.pos+ray.dir*hit.barycentric.x,data.geometric.w);root.identity=vec4u(hit.faceIdx,hit.objectIdx,front,0u);
  }
  surfaceLod=data.geometric.w;var rootFlags=root.identity.w;
  root.value=rayDirectLighting(data,true,&rootFlags);root.identity.w=rootFlags;
  ${o.coherent ? `var uv=sample2D(${SampleDimension.BSDF}u);uv=giCoherent2(uv,sampleContext.pixel,seed,sampleContext.depthLayer,viewport,0x735a2d97u);let next=sampleBSDFWithUV(data.surface,-data.ray.dir,uv);` : 'let next=sampleBSDF(data.surface,-data.ray.dir);'}
  var endpoint:RayDirectVertex;var publishEndpoint=false;
  if next.pdf>0.&&all(abs(next.weight)<vec3f(f32max))&&max(next.weight.x,max(next.weight.y,next.weight.z))>=1e-8{
    let ray=Ray(data.point.xyz,next.direction);let hit=scene(ray,Interval(min_dist,f32max));sampleContext.vertex=1u;
    if !hit.hit{
      var incoming=sampleSkybox(ray.dir);
      ${o.environment ? 'incoming*=next.pdf/max(1e-10,next.pdf+environmentPDF(ray.dir));' : ''}
      root.value+=next.weight*incoming;
    }else{
      let cached=rayCachedRadiance(hit,ray);
      if cached.found{root.value+=next.weight*cached.radiance;}
      else{
        var normal=rayDirectNormal(hit);let material=materials[faces[hit.faceIdx].materialIdx];
        if !(material.doubleSided==0u&&dot(normal,ray.dir)>0.){
          let front=u32(dot(normal,ray.dir)<0.);if material.doubleSided!=0u&&front==0u{normal=-normal;}
          let shaded=rayDirectHitSurface(hit,ray,normal);var flags=0u;let local=rayDirectLighting(shaded,false,&flags);
          root.value+=next.weight*local;
          endpoint.point=vec4f(ray.pos+ray.dir*hit.barycentric.x,shaded.geometric.w);endpoint.identity=vec4u(hit.faceIdx,hit.objectIdx,front,flags);
          endpoint.value=local${o.emitterCount > 0 ? '+shaded.surface.emission' : ''};publishEndpoint=true;
        }
      }
    }
  }
  rayReleaseObservation(initial.kind,serial);
  rayPublishVertex(slot,0u,initial.kind,initial.receiver,serial,root.point,root.identity,root.value);
  if publishEndpoint{rayPublishVertex(slot,1u,initial.kind,initial.receiver,serial,endpoint.point,endpoint.identity,endpoint.value);}
}
`;
}
