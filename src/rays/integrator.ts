import { SampleDimension } from '../sampling/types';
import { SkyboxType, VisibilityMode } from '../store';
import { GISampleFlags } from '../shaders/sampleHistory';

import {
  deltaInterface,
  deltaRouletteStart,
  maxDeltaSteps,
} from '../shaders/deltaContinuation';

export type WaveIntegratorOptions = {
  bounces: number;
  progressive: boolean;
  lightCount: number;
  emitterCount: number;
  resampled?: boolean;
  keepInterface?: boolean;
  environment: boolean;
  skybox: SkyboxType;
  visibilityMode: VisibilityMode;
  coherent?: boolean;
};

export function rayObservationLayout(bounces: number, progressive: boolean) {
  if (!Number.isInteger(bounces) || bounces < 1 || bounces > 64)
    throw new Error('Unsupported job bounce count');
  const vertices = bounces + Number(progressive);
  // Every field has a multiple-of-16 footprint. Jobs finish their light queries
  // immediately; no deferred light state or in-flight path storage is needed.
  return { vertices, words: 64 + vertices * 28 };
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
  options: Parameters<typeof completeJobQueryBound>[0] & { deltaTail?: boolean }
) {
  return (
    (options.deltaTail ? 2 * maxDeltaSteps : 0) +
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
  // Give resampled runs the same first pair of specular vertices even
  // with zero graph jobs. Otherwise switching the graph on changes both
  // the camera integrator and its shader specialization.
  const keepInterface = (o.resampled || o.keepInterface) && o.bounces >= 3;
  const { vertices } = rayObservationLayout(o.bounces, o.progressive);
  return /* wgsl */ `
struct WavePathVertex {
  point:vec4f,identity:vec4u,local:vec4f,edge:vec4f,emission:vec4f,
  outgoing:vec4f,transport:vec4f,
}
struct WaveObservation {
  ray:Ray,interval:vec4f,
  hit:vec4f,hitIds:vec4u,surface:Surface,point:vec4f,geometric:vec4f,
  throughput:vec4f,terminal:vec4f,local:vec4f,
  stage:vec4u,metadata:vec4u,
  vertices:array<WavePathVertex,${vertices}>,
}
struct RayCachedRadiance{found:bool,radiance:vec3f}
struct RayDirectSeed{ray:Ray,point:vec4f,identity:vec4u,kind:u32,receiver:u32,direction:vec3f,pdf:f32,outgoing:vec3f,transport:vec3f}
fn waveSeed(slot:u32,serial:u32)->bool {
  var empty:WaveObservation;rayJob.data=empty;

  if !raySeedTarget(slot,serial){return false;}
  var job=rayJob.data;job.throughput=vec4f(1,1,1,0);
  if job.stage.x==0u{let interval=primaryCameraInterval(job.ray);job.interval=vec4f(interval.min,interval.max,0,0);rayJob.state=WAVE_CLOSEST;}
  else{rayJob.state=WAVE_SHADE;}
  rayJob.data=job;return true;
}
fn waveClosest(slot:u32){
  var job=rayJob.data;
  var hit:BVHIntersectionResult;
  if job.stage.y==0u{hit=primaryScene(job.ray,Interval(job.interval.x,job.interval.y));}
  else{hit=scene(job.ray,Interval(min_dist,f32max));}
  job.hit=vec4f(hit.barycentric,0);job.hitIds=vec4u(hit.faceIdx,hit.objectIdx,u32(hit.hit),0u);
  rayJob.data=job;rayJob.state=WAVE_SHADE;
}
// Compatibility hook for the generic job driver. Complete jobs never suspend
// for shadow queries: each light estimator performs its traversal directly.
fn waveShadow(slot:u32){rayJob.state=WAVE_COMPLETE;}
fn waveEnvironment(job:ptr<function,WaveObservation>,hasIndirect:bool)->vec3f {
  ${
    o.environment
      ? `
  var uv=sample2D(${SampleDimension.Environment}u);
  ${o.coherent ? 'if (*job).stage.y==0u{uv=giCoherent2(uv,sampleContext.pixel,(*job).metadata.z,sampleContext.depthLayer,vec2u(viewport.x,(*job).metadata.w),0x91e10da5u);}' : ''}
  let light=importanceSampleSkybox(uv);
  let direction=uv_to_direction(light.xy);let cosine=max(0.,dot((*job).surface.normal,direction));
  if cosine<=0.||light.z<=0.{return vec3f(0);}
  if sceneAnyHit(Ray((*job).point.xyz,direction),f32max){return vec3f(0);}
  let competing=hasIndirect||(*job).stage.y+1u<${o.bounces}u${o.progressive ? `||(*job).stage.y<${o.bounces}u` : ''};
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
  sampleContext.vertex=job.stage.y+job.stage.z;
  surfaceLod=job.geometric.w;
  let bounce=job.stage.y;
  ${o.progressive ? 'var cached:RayCachedRadiance;' : ''}
  if job.stage.x==0u {
    let hit=BVHIntersectionResult(job.hitIds.z!=0u,job.hit.xyz,job.hitIds.x,job.hitIds.y);
    // Known-fragment targets bypass camera queries altogether.
    if bounce==0u&&hit.hit&&job.metadata.y>0u{
      job.metadata.y--;job.interval.x=hit.barycentric.x+.00001;
      rayJob.data=job;rayJob.state=WAVE_CLOSEST;return;
    }
    if !hit.hit {
      if bounce==0u {
        job.terminal=vec4f(sampleSkyboxBackground(job.ray.dir),0);
      }else{
        var incoming=sampleSkybox(job.ray.dir);
        ${o.environment ? `if job.throughput.w>0.{let lightPDF=environmentPDF(job.ray.dir);incoming*=job.throughput.w/max(1e-10,job.throughput.w+lightPDF);}` : ''}
        job.terminal=vec4f(incoming,0);
      }
      rayJob.data=job;rayJob.state=WAVE_COMPLETE;return;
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
    surfaceLod=textureLOD(hit,job.ray);job.surface=surfaceAt(hit,job.ray);
    ${
      o.progressive
        ? `// Trace ideal interfaces to the actual lighting endpoint. Even a
    // close direction on a mirror can see a completely different object.
    if bounce>0u&&job.metadata.x!=4u&&!(${deltaInterface('job.surface')}){
      // Record the first lighting receiver even when this is the
      // terminal vertex or no compatible patch exists yet.
      if job.interval.w>0.{
        let receiver=job.ray.pos+job.ray.dir*hit.barycentric.x;
        rayRequestReceiver(rayReceiverKey(receiver,viewMatrix[3].xyz,hit.faceIdx,hit.objectIdx),frame.counter);
        job.interval.w=0.;
      }
      if bounce+1u>=${vertices}u{
        // There is no fresh continuation at the depth limit. Query a
        // receiver-sized footprint here even for a one-bounce update.
        let p=job.ray.pos+job.ray.dir*hit.barycentric.x;
        let pixel=length(cameraFilmCoordinates(vec2f(1,0))-cameraFilmCoordinates(vec2f(0)))/abs(cameraRayZ);
        // interval.z tracks distance through an unbroken delta chain.
        // A reflected pixel grows with the entire path to its receiver.
        let range=select(distance(p,viewMatrix[3].xyz),job.interval.z+hit.barycentric.x,job.interval.z>0.);
        let width=pixel*range;
        let fit=rayReceiver(hit,job.ray,job.surface,width,false);
        cached=RayCachedRadiance(fit.w>0.,fit.rgb);
      }else{cached=rayCachedRadiance(hit,job.ray);}
    }`
        : ''
    }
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
  ${o.resampled && o.emitterCount && !o.progressive ? 'var sharedEmission=vec3f(0);' : ''}
  if (bounce==0u)||${o.emitterCount}u==0u||job.throughput.w<0.{job.local=vec4f(job.surface.emission,0);}
  ${
    o.resampled && o.emitterCount && !o.progressive
      ? `else{
    let endpoint=BVHIntersectionResult(true,job.hit.xyz,job.hitIds.x,job.hitIds.y);
    sharedEmission=referenceEmitterHit(endpoint,job.geometric.xyz,job.ray,bounce,job.throughput.w,job.vertices[bounce-1u].point.w);
    job.local=vec4f(sharedEmission,0);
  }`
      : ''
  }

  // The first surface is always retained. Subsequent lossless or tinted
  // delta interfaces have no continuous BRDF. Fold their gains into the
  // incident segment without spending the next diffuse/glossy lighting
  // vertex. Emissive interfaces still need their own additive term.
  // Resampled lighting and balanced graphs use the ordinary second slot for the first mirror or
  // glass join. Always leave a slot for the lighting beyond it.
  if bounce>0u${keepInterface ? '&&!(bounce==1u&&job.stage.z==0u&&job.vertices[0].edge.w<0.)' : ''}&&${deltaInterface('job.surface')}{
    let priorIndex=bounce-1u;
    let gain=job.vertices[priorIndex].edge.xyz;
    let next=sampleBSDF(job.surface,-job.ray.dir);
    var carried=gain*next.weight;
    if job.stage.z>=${maxDeltaSteps}u||!next.delta||!(next.pdf>0.)||!all(abs(carried)<vec3f(1e20))||all(carried==vec3f(0)){
      rayJob.data=job;rayJob.state=WAVE_COMPLETE;return;
    }
    // Keep ordinary mirror chains deterministic. Thin the very long tail
    // with compensated roulette to bound expected work in facing mirrors.
    if job.stage.z>=${deltaRouletteStart}u{
      let survive=clamp(max(carried.x,max(carried.y,carried.z)),.5,.96);
      if independent1D(${SampleDimension.Roulette}u)>=survive{rayJob.data=job;rayJob.state=WAVE_COMPLETE;return;}
      carried/=survive;
    }

    // Preserve the original PDF and local BSDF gain for patch publication.
    job.vertices[priorIndex].edge=vec4f(carried,job.vertices[priorIndex].edge.w);
    job.vertices[priorIndex].transport.w=1.;
    let normal=select(-job.geometric.xyz,job.geometric.xyz,dot(job.geometric.xyz,next.direction)>=0.);
    job.ray=Ray(offsetRay(job.vertices[bounce].point.xyz,normal),next.direction);
    ${o.progressive ? 'if job.interval.z>0.{job.interval.z+=job.hit.x;}' : ''}
    job.throughput.w=-next.pdf;
    job.stage=vec4u(0u,bounce,job.stage.z+1u,bounce);
    rayJob.data=job;rayJob.state=WAVE_CLOSEST;return;
  }
  for(var light=0u;light<${o.lightCount}u;light++){
    job.local+=vec4f(punctualLightRadiance(job.surface,job.point.xyz,-job.ray.dir,light,true),0);
  }
  ${
    o.emitterCount > 0 && o.resampled
      ? `// A progressive lookup can end without tracing a continuation.
    job.local+=vec4f(referenceMesh(job.surface,job.point.xyz,-job.ray.dir,bounce,${o.progressive ? 'false' : `bounce+1u<${vertices}u`}),0);`
      : o.emitterCount > 0
        ? `{
    let choice=independent1D(${SampleDimension.LightChoice}u);let uv=sample2D(${SampleDimension.LightPoint}u);
    job.local+=vec4f(meshRadiance(job.surface,job.point.xyz,-job.ray.dir,vec3f(choice,uv)),0);
  }`
        : ''
  }
  job.local+=vec4f(waveEnvironment(&job,${o.progressive ? 'cached.found' : 'false'}),0);
  job.local+=vec4f(waveSun(&job),0);
  ${
    o.progressive
      ? `// Keep emission and direct shadowing at the actual intersection.
  // Reuse only the conditional indirect term, without re-publishing the
  // donor as an independent measurement at the endpoint.
  if cached.found{
    job.terminal=vec4f(job.local.xyz+cached.radiance,0);
    rayJob.data=job;rayJob.state=WAVE_COMPLETE;return;
  }`
      : ''
  }
  {
    job.vertices[bounce].local=vec4f(job.local.xyz,job.vertices[bounce].local.w);
    // At a cached vertex retain full self-emission. Only its parent uses MIS.
    job.vertices[bounce].emission=vec4f(job.surface.emission${o.resampled && o.emitterCount && !o.progressive ? '-sharedEmission' : ''},job.vertices[bounce].emission.w);
    job.vertices[bounce].identity.w=job.hitIds.w;
    job.stage.w=bounce+1u;
    if bounce+1u>=${vertices}u{rayJob.data=job;rayJob.state=WAVE_COMPLETE;return;}
    ${o.coherent ? `var uv=sample2D(${SampleDimension.BSDF}u);if bounce==0u{uv=giCoherent2(uv,sampleContext.pixel,job.metadata.z,sampleContext.depthLayer,vec2u(viewport.x,job.metadata.w),0x735a2d97u);}var next=sampleBSDFWithUV(job.surface,-job.ray.dir,uv);` : 'var next=sampleBSDF(job.surface,-job.ray.dir);'}
    var edge=next.weight;let throughput=job.throughput.xyz*edge;
    if !(next.pdf>0.)||!all(abs(throughput)<vec3f(f32max))||all(next.weight==vec3f(0)){
      // Keep zero outcomes in the average. A rejected glossy draw is
      // still continuous, even when it is the first draw for this patch.
      let packed=directionalPack(job.geometric.xyz);
      job.vertices[bounce].edge=vec4f(0,0,0,select(1.,-1.,next.delta));
      job.vertices[bounce].local.w=packed.x;job.vertices[bounce].emission.w=packed.y;
      job.vertices[bounce].outgoing=vec4f(-job.ray.dir,0);job.vertices[bounce].transport=vec4f(0);
      rayJob.data=job;rayJob.state=WAVE_COMPLETE;return;
    }
    job.vertices[bounce].edge=vec4f(vec3f(1),select(next.pdf,-next.pdf,next.delta));
    job.vertices[bounce].outgoing=vec4f(-job.ray.dir,0);job.vertices[bounce].transport=vec4f(next.weight,0);
    let packedDirection=directionalPack(next.direction);job.vertices[bounce].local.w=packedDirection.x;job.vertices[bounce].emission.w=packedDirection.y;
    job.throughput=vec4f(job.throughput.xyz*edge,select(next.pdf,-next.pdf,next.delta));
    let offsetNormal=select(-job.geometric.xyz,job.geometric.xyz,dot(job.geometric.xyz,next.direction)>=0.);job.point=vec4f(offsetRay(job.vertices[bounce].point.xyz,offsetNormal),0);
    ${
      o.progressive
        ? `if bounce==0u{
      let camera=job.metadata.x==0u||job.metadata.x==3u||job.interval.w>0.;
      let specular=next.delta||job.surface.metallic>.5||job.surface.transmission>0.;
      job.interval.w=select(0.,1.,camera&&specular);
      job.interval.z=select(0.,distance(job.vertices[0].point.xyz,viewMatrix[3].xyz),next.delta);
    }`
        : ''
    }
    job.ray=Ray(job.point.xyz,next.direction);job.stage=vec4u(0u,bounce+1u,job.stage.z,job.stage.w);
    rayJob.state=WAVE_CLOSEST;
  }
  rayJob.data=job;
}
fn waveShade(slot:u32){
  waveShadeStep(slot);
}
fn waveCommit(slot:u32){
  var job=rayJob.data;var suffix=job.terminal.xyz;
  for(var n=job.stage.w;n>0u;n--){let vertex=job.vertices[n-1u];let incoming=vertex.edge.xyz*suffix;
    suffix=vertex.local.xyz+vertex.transport.xyz*incoming;
    job.vertices[n-1u].local=vec4f(incoming,vertex.local.w);
    ${o.emitterCount > 0 ? `var direct=vertex.local.xyz;if n>1u&&job.vertices[n-2u].edge.w>=0.&&job.vertices[n-2u].transport.w==0.{direct+=vertex.emission.xyz;}job.vertices[n-1u].emission=vec4f(direct,vertex.emission.w);` : 'job.vertices[n-1u].emission=vec4f(vertex.local.xyz,vertex.emission.w);'}
  }
  job.terminal=vec4f(suffix,0);rayJob.data=job;rayPublishObservation(slot);
}
`;
}
