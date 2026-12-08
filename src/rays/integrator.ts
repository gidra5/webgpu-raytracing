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
};

export function rayObservationLayout(bounces: number, progressive: boolean) {
  if (!Number.isInteger(bounces) || bounces < 1 || bounces > 64)
    throw new Error('Unsupported job bounce count');
  const vertices = bounces + Number(progressive);
  // Every field has a multiple-of-16 footprint. GPU reflection is regression
  // tested against this size, including its temporary sampler and light query.
  return { vertices, words: 100 + vertices * 20 };
}

/** Reserve before starting a complete job, independently of its random result.
 * Each light component issues at most one query per evaluated surface; mesh
 * area/BRDF MIS chooses one proposal. Known roots skip the camera query and
 * cache hits skip further local lighting, so unused credits are returned. */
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
 * Hooks: raySeedTarget(slot,serial)->bool initializes address/ray/stage and may
 * start from an exact known surface (stage.x=1); rayCachedRadiance(hit,ray)
 * returns RayCachedRadiance; rayPublishObservation(slot) admits/commits suffixes
 * by exact point key, never by the old cache offset.
 */
export function completeJobIntegratorWGSL(options: WaveIntegratorOptions) {
  const o = options;
  const { vertices } = rayObservationLayout(o.bounces, o.progressive);
  return /* wgsl */ `
struct WavePathVertex {
  point:vec4f,identity:vec4u,local:vec4f,edge:vec4f,emission:vec4f,
}
struct WaveObservation {
  address:RaySampleAddress,ray:Ray,query:DeferredLightState,
  hit:vec4f,hitIds:vec4u,surface:Surface,point:vec4f,geometric:vec4f,
  throughput:vec4f,terminal:vec4f,local:vec4f,
  stage:vec4u,metadata:vec4u,
  vertices:array<WavePathVertex,${vertices}>,
}
struct RayCachedRadiance{found:bool,radiance:vec3f}
fn waveSeed(slot:u32,serial:u32)->bool {
  var empty:WaveObservation;rayJob.data=empty;
  if !raySeedTarget(slot,serial){return false;}
  var job=rayJob.data;job.throughput=vec4f(1,1,1,0);
  if job.stage.x==0u{let interval=primaryCameraInterval(job.ray);job.query.minimum=interval.min;job.query.maximum=interval.max;rayJob.state=WAVE_CLOSEST;}
  else{rayJob.state=WAVE_SHADE;}
  rayJob.data=job;return true;
}
fn waveClosest(slot:u32){
  var job=rayJob.data;
  if job.query.kind==2u {
    let hit=rayGeometryIntersectBVH(job.query.ray,Interval(job.query.minimum,job.query.maximum));
    job.query.hit=u32(hit.hit);job.query.barycentric=hit.barycentric;
    job.query.face=hit.faceIdx;job.query.object=hit.objectIdx;job.query.ready=1u;
  }else{
    var hit:BVHIntersectionResult;
    if job.stage.y==0u{hit=primaryScene(job.ray,Interval(job.query.minimum,job.query.maximum));}
    else{hit=scene(job.ray,Interval(min_dist,f32max));}
    job.hit=vec4f(hit.barycentric,0);job.hitIds=vec4u(hit.faceIdx,hit.objectIdx,u32(hit.hit),0u);
  }
  rayJob.data=job;rayJob.state=WAVE_SHADE;
}
fn waveShadow(slot:u32){
  var job=rayJob.data;
  job.query.hit=u32(sceneAnyHit(job.query.ray,job.query.maximum));job.query.ready=1u;
  rayJob.data=job;rayJob.state=WAVE_SHADE;
}
fn waveRequestLight(slot:u32,job:ptr<function,WaveObservation>)->bool {
  if (*job).query.blocked==0u{return false;}
  rayJob.state=(*job).query.kind;return true;
}
fn waveClearLight(job:ptr<function,WaveObservation>){var empty:DeferredLightState;(*job).query=empty;}
fn waveEnvironment(job:ptr<function,WaveObservation>)->vec3f {
  ${
    o.environment
      ? `
  var uv=sample2D(${SampleDimension.Environment}u);
  ${o.coherent ? 'if (*job).stage.y==0u{uv=giCoherent2(uv,(*job).address.context.pixel,(*job).metadata.z,(*job).address.context.depthLayer,vec2u((*job).address.width,(*job).metadata.w),0x91e10da5u);}' : ''}
  let light=importanceSampleSkybox(uv);
  let direction=uv_to_direction(light.xy);let cosine=max(0.,dot((*job).surface.normal,direction));
  if cosine<=0.||light.z<=0.{return vec3f(0);}
  deferredLight=(*job).query;deferredLight.blocked=0u;
  let blocked=deferredShadowQuery(Ray((*job).point.xyz,direction),f32max);
  (*job).query=deferredLight;if blocked{return vec3f(0);}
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
    deferredLight=(*job).query;deferredLight.blocked=0u;
    visible=!deferredShadowQuery(Ray((*job).point.xyz,direction),f32max);
    (*job).query=deferredLight;
    if (*job).query.blocked==0u{(*job).hitIds.w=${GISampleFlags.SunVisibilityKnown}u|select(0u,${GISampleFlags.SunVisible}u,visible);}
  }
  if visible{return brdf((*job).surface,-(*job).ray.dir,direction)*PI*cosine*lightingParameters.sun.w;}
  return vec3f(0);`
      : 'return vec3f(0);'
  }
}
fn waveShadeStep(slot:u32){
  var job=rayJob.data;
  rayResumeSampling(job.address);sampleContext.vertex=job.stage.y;
  surfaceLod=job.geometric.w;
  let bounce=job.stage.y;
  if job.stage.x==0u {
    let hit=BVHIntersectionResult(job.hitIds.z!=0u,job.hit.xyz,job.hitIds.x,job.hitIds.y);
    // Camera peels are independent closest queries, never a hidden loop inside
    // one credit. Known-fragment targets bypass camera queries altogether.
    if bounce==0u&&hit.hit&&job.metadata.y>0u{
      job.metadata.y--;job.query.minimum=hit.barycentric.x+.00001;
      rayJob.data=job;rayJob.state=WAVE_CLOSEST;return;
    }
    if !hit.hit {
      if bounce==0u {
        ${o.skybox === SkyboxType.Exr ? 'job.terminal=vec4f(sampleSkyboxBackground(job.ray.dir),0);' : ''}
      }else{
        var incoming=sampleSkybox(job.ray.dir);
        ${o.environment ? 'let lightPDF=environmentPDF(job.ray.dir);incoming*=job.throughput.w/max(1e-10,job.throughput.w+lightPDF);' : ''}
        job.terminal=vec4f(incoming,0);
      }
      rayJob.data=job;rayJob.state=WAVE_COMPLETE;return;
    }
    ${
      o.progressive
        ? `if bounce>0u{
      let cached=rayCachedRadiance(hit,job.ray);
      if cached.found{job.terminal=vec4f(cached.radiance,0);rayJob.data=job;rayJob.state=WAVE_COMPLETE;return;}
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
    surfaceLod=textureLOD(hit,job.ray);job.surface=surfaceAt(hit,job.ray);job.surface.metallic=-1.;
    let position=job.ray.pos+job.ray.dir*hit.barycentric.x;
    job.geometric=vec4f(geometric,surfaceLod);
    job.point=vec4f(offsetRay(position,geometric),0);
    job.vertices[bounce].point=vec4f(position,surfaceLod);
    job.vertices[bounce].identity=vec4u(hit.faceIdx,hit.objectIdx,front,0u);
    job.stage.x=1u;waveClearLight(&job);
  }
  if job.stage.x==1u {
    // Known exact roots enter here with their material/geometry already loaded.
    if job.stage.z==0u{
      job.local=vec4f(0);
      if bounce==0u||${o.emitterCount}u==0u{job.local=vec4f(job.surface.emission,0);}
    }
    if job.stage.z<${o.lightCount}u{
      let value=deferredPunctual(job.surface,job.point.xyz,-job.ray.dir,job.stage.z,&job.query);
      if waveRequestLight(slot,&job){rayJob.data=job;return;}
      job.local+=vec4f(value,0);job.stage.z++;waveClearLight(&job);
    }else{job.stage.x=2u;}
  }else if job.stage.x==2u {
    ${
      o.visibilityMode >= VisibilityMode.RatioRR
        ? `if job.query.kind==0u&&job.query.ready==0u{
      let prediction=visibilityPrediction(job.point.xyz,job.surface.normal);
      job.query.ratio=prediction.ratio;job.query.predictionWarm=u32(prediction.warm);
      job.query.predictionSlot=prediction.slot;job.query.predictionKey=prediction.key;
    }`
        : ''
    }
    let choice=independent1D(${SampleDimension.LightChoice}u);let uv=sample2D(${SampleDimension.LightPoint}u);
    let value=deferredMesh(job.surface,job.point.xyz,-job.ray.dir,vec3f(choice,uv),&job.query);
    if waveRequestLight(slot,&job){rayJob.data=job;return;}
    job.local+=vec4f(value,0);job.stage.x=3u;waveClearLight(&job);
  }else if job.stage.x==3u {
    let value=waveEnvironment(&job);
    if waveRequestLight(slot,&job){rayJob.data=job;return;}
    job.local+=vec4f(value,0);job.stage.x=4u;waveClearLight(&job);
  }else if job.stage.x==4u {
    let value=waveSun(&job);
    if waveRequestLight(slot,&job){rayJob.data=job;return;}
    job.local+=vec4f(value,0);job.stage.x=5u;waveClearLight(&job);
  }else{
    job.vertices[bounce].local=job.local;
    job.vertices[bounce].emission=vec4f(job.surface.emission,0);
    job.vertices[bounce].identity.w=job.hitIds.w;
    job.stage.w=bounce+1u;
    if bounce+1u>=${vertices}u{rayJob.data=job;rayJob.state=WAVE_COMPLETE;return;}
    ${o.coherent ? `var uv=sample2D(${SampleDimension.BSDF}u);if bounce==0u{uv=giCoherent2(uv,job.address.context.pixel,job.metadata.z,job.address.context.depthLayer,vec2u(job.address.width,job.metadata.w),0x735a2d97u);}let next=sampleBSDFWithUV(job.surface,-job.ray.dir,uv);` : 'let next=sampleBSDF(job.surface,-job.ray.dir);'}
    var edge=next.weight;let throughput=job.throughput.xyz*edge;
    if !(next.pdf>0.)||!all(abs(throughput)<vec3f(f32max))||max(throughput.x,max(throughput.y,throughput.z))<1e-8{
      rayJob.data=job;rayJob.state=WAVE_COMPLETE;return;
    }
    if bounce>=2u{
      let survive=clamp(max(throughput.x,max(throughput.y,throughput.z)),.05,.95);
      if independent1D(${SampleDimension.Roulette}u)>survive{
        rayJob.data=job;rayJob.state=WAVE_COMPLETE;return;
      }edge/=survive;
    }
    job.vertices[bounce].edge=vec4f(edge,0);
    job.throughput=vec4f(job.throughput.xyz*edge,next.pdf);
    job.ray=Ray(job.point.xyz,next.direction);job.stage=vec4u(0u,bounce+1u,0u,job.stage.w);
    waveClearLight(&job);rayJob.state=WAVE_CLOSEST;
  }
  job.address=raySaveSampling();rayJob.data=job;
}
fn waveShade(slot:u32){
  // Advance cheap material/light stages in one invocation. Stop at the next
  // actual traversal request, keeping all field reads within this dispatch.
  // A uniform bound prevents native compilers from cloning the full material
  // and thirty-plane GI lookup eight times through constant loop unrolling.
  for(var step=0u;step<min(${Math.min(64, o.lightCount + 8)}u,waveParameters.shadeSteps);step++){
    waveShadeStep(slot);if rayJob.state!=WAVE_SHADE{return;}
  }
}
fn waveCommit(slot:u32){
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
`;
}
