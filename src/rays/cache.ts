import { SampleRetention, usesLegacyGI, type RendererSettings } from '../store';
import { SampleDimension, SamplingPass } from '../sampling/types';
import { GISampleFlags } from '../shaders/sampleHistory';

export function rayCacheWGSL(
  s: RendererSettings,
  capacity: number,
  vertices: number,
  native: boolean,
  emitterCount = 0
) {
  const gi = usesLegacyGI(s);
  return /*wgsl*/ `
  fn rayCoverageWeight(index:u32)->f32{
    // Analytic background display needs no retained directional history.
    // Camera exploration still covers subpixel geometry absent from this map.
    if primaryRasterSurface(vec2u(index%viewport.x,index/viewport.x),0u).object==MISS_OBJECT{return 0.;}
    let count=atomicLoad(&rescueInput.inverse[index])&0x7fffffffu;
    return f32(${s.gBuffer.samples}u-min(${s.gBuffer.samples}u,count));
  }
  fn rayRefinementSlot(index:u32)->u32{
    ${gi ? 'return select(CACHE_NONE,index|0x80000000u,pointPoolReferenced(index));' : 'return CACHE_NONE;'}
  }
  fn rayRefinementWeight(index:u32)->f32{
    ${
      gi
        ? `giNodesReady=true;if giParameters.paused!=0u{return 0.;}
    let slot=rayRefinementSlot(index);if slot==CACHE_NONE||currentNodeSlot(slot)!=slot||!giValid(slot){return 0.;}
    let sample=giLoad(slot);let visible=(((sample.gi.flags>>4u)&31u)-1u)==0u;
    return rayRefinementPriority(sample.gi.updates,sample.giError,frame.counter-min(frame.counter,sample.gi.lastUpdate),visible);`
        : 'return 0.;'
    }
  }
  fn rayDiscoveryWeight(cell:u32)->f32 {
    if cacheCoreCount(cell)>0u{return 0.;}
    return select(0.,1.,cacheAnchorFor(cell).point.w==1u);
  }
  fn rayPointOnFragment(cell:u32,uv:vec2f)->HistorySample{
    var sample:HistorySample;sample.objectIdx=MISS_OBJECT;
    let anchor=cacheAnchorFor(cell);if anchor.point.w!=1u{return sample;}
    let info=cacheInfo(cell);let identity=cacheIdentity(cell);if identity.y==MISS_OBJECT{return sample;}
    ${native ? 'let config=cachePlaneConfig(info.x,false);let kind=cacheKind(info.x);' : 'let config=rescueConfig;let kind=info.x;'}
    let p=footprintPoint(kind,vec2f(info.yz)+uv,cacheEquation(cell),config.bounds,config.map.xy,config.dims.xyz);
    if p.w==0.{return sample;}
    ${native ? 'let world=cacheWorld(p.xyz,info.x);' : 'let world=(viewMatrix*vec4f(p.xy,-p.z,1)).xyz;'}
    let face=faces[identity.x];let local=(models[identity.y].inverseWorld*vec4f(world,1)).xyz-face.p0;
    let xx=dot(face.e1,face.e1);let xy=dot(face.e1,face.e2);let yy=dot(face.e2,face.e2);let denominator=xx*yy-xy*xy;
    if abs(denominator)<1e-30{return sample;}
    let bary=vec2f((yy*dot(local,face.e1)-xy*dot(local,face.e2))/denominator,(xx*dot(local,face.e2)-xy*dot(local,face.e1))/denominator);
    if any(bary<vec2f(0))||bary.x+bary.y>1.||!visibleMaterial(face,bary,true){return sample;}
    sample.position=world;sample.faceIdx=identity.x;sample.objectIdx=identity.y;sample.frontFace=1u;
    if materials[face.materialIdx].doubleSided!=0u{
      var direction=normalize(p.xyz);
      if kind>0u{direction=select(vec3f(1,0,0),vec3f(0,1,0),kind<3u)*select(-1.,1.,kind%2u==1u);}
      ${native ? 'direction=normalize(cacheWorld(p.xyz+direction,info.x)-world);' : 'direction=normalize((viewMatrix*vec4f(direction.xy,-direction.z,0)).xyz);'}
      sample.frontFace=u32(dot(worldNormalForGeometry(Geometry(world,1.,identity.x,identity.y)),direction)<0.);
    }
    if !cacheContains(sample,cell){sample.objectIdx=MISS_OBJECT;}return sample;
  }
  fn rayUseSurface(slot:u32,sample:HistorySample){
    var normal=worldNormalForGeometry(Geometry(sample.position,1.,sample.faceIdx,sample.objectIdx));
    if materials[faces[sample.faceIdx].materialIdx].doubleSided!=0u&&sample.frontFace==0u{normal=-normal;}
    let face=faces[sample.faceIdx];let local=(models[sample.objectIdx].inverseWorld*vec4f(sample.position,1)).xyz-face.p0;
    let xx=dot(face.e1,face.e1);let xy=dot(face.e1,face.e2);let yy=dot(face.e2,face.e2);let denominator=max(xx*yy-xy*xy,1e-30);
    let bary=vec2f((yy*dot(local,face.e1)-xy*dot(local,face.e2))/denominator,(xx*dot(local,face.e2)-xy*dot(local,face.e1))/denominator);
    let ray=Ray(sample.position+normal,-normal);let hit=BVHIntersectionResult(true,vec3f(1,bary),sample.faceIdx,sample.objectIdx);
    var lod=hit;lod.barycentric.x=distance(sample.position,viewMatrix[3].xyz);
    surfaceLod=textureLOD(lod,Ray(viewMatrix[3].xyz,normalize(sample.position-viewMatrix[3].xyz)));
    var surface=surfaceAt(hit,ray);surface.metallic=-1.;
    rayJob.data.ray=ray;rayJob.data.surface=surface;
    rayJob.data.point=vec4f(offsetRay(sample.position,normal),0);
    rayJob.data.geometric=vec4f(normal,surfaceLod);
    rayJob.data.vertices[0].point=vec4f(sample.position,surfaceLod);
    rayJob.data.vertices[0].identity=vec4u(sample.faceIdx,sample.objectIdx,sample.frontFace,0u);
    rayJob.data.hitIds.w=${gi ? 'sample.gi.flags&6u' : '0u'};
    rayJob.data.stage.x=1u;
  }
  fn raySeedTarget(slot:u32,serial:u32)->bool {
    counter=frame.counter;layer=0u;${gi ? 'giNodesReady=true;if giParameters.paused!=0u{return false;}' : ''}
    if frame.retainedOnly!=0u{return false;}
    let selection=rayChooseTarget(serial^seed,serial+1u);if selection.kind==CACHE_NONE{return false;}
    raySamplingResumed=false;
    var pixel=vec2u(selection.index%viewport.x,(selection.index/viewport.x)%viewport.y);
    var sample:HistorySample;var receiver=CACHE_NONE;
    if selection.kind==1u{
      receiver=rayRefinementSlot(selection.index);${gi ? 'if receiver==CACHE_NONE{return false;}sample=giLoad(receiver);' : 'return false;'}
    }
    if selection.kind<=1u||selection.kind==3u{beginSampling(pixel,0u,${SamplingPass.Camera}u,serial);}
    else{let info=cacheInfo(selection.index);pixel=info.yz%viewport;beginSampling(pixel,info.w^(info.x<<8u),${SamplingPass.GIObservation}u,serial);}
    rng_state=seed^serial;
    rayJob.selected=receiver;rayJob.data.metadata=vec4u(selection.kind,0u,seed,viewport.y);
    if selection.kind==2u{
      sample=rayPointOnFragment(selection.index,sample2D(${SampleDimension.Film}u));if sample.objectIdx==MISS_OBJECT{return false;}
    }
    if selection.kind==1u||selection.kind==2u{rayUseSurface(slot,sample);}
    else{
      let film=cameraSampleFilm(pixel,sample2D(${SampleDimension.Film}u),${s.camera.jitterStrength});
      rayJob.data.ray=cameraRay(film,viewMatrix);
    }
    rayJob.data.address=raySaveSampling();return true;
  }
  fn rayCachedRadiance(hit:BVHIntersectionResult,ray:Ray)->RayCachedRadiance{
    ${
      gi
        ? `giNodesReady=true;let found=giLookupResult(hit,ray).slot;if found!=CACHE_NONE{
      let cached=giLoad(found);return RayCachedRadiance(true,cached.contribution${emitterCount > 0 ? '-giEmission(cached)' : ''});}`
        : ''
    }
    return RayCachedRadiance(false,vec3f(0));
  }
  fn rayPublishObservation(slot:u32){
    
    counter=frame.counter;${gi ? 'giNodesReady=true;' : ''}
    let job=rayJob.data;
    let pixel=job.address.context.pixel;let index=pixel.x+pixel.y*job.address.width;
    rayReleaseTarget(RayTarget(job.metadata.x,index,rayJob.serial+1u));
    for(var vertex=0u;vertex<job.stage.w;vertex++){
      let v=job.vertices[vertex];let value=v.local.xyz;
      if !all(abs(value)<vec3f(f32max)){continue;}
      var sample:HistorySample;sample.position=v.point.xyz;sample.faceIdx=v.identity.x;sample.objectIdx=v.identity.y;
      sample.frontFace=v.identity.z;sample.contribution=value;sample.weight=1.;sample.birth=frame.counter+1u;
      sample.priority=${s.gBuffer.policy === SampleRetention.UniformReservoir ? 'rayTargetHash(rayJob.serial^vertex)' : '0u'};
      ${
        gi
          ? `
      sample.giError=1.;sample.gi=GIState(1u,0u,0u,v.identity.w|select(0u,${GISampleFlags.Secondary}u,vertex>0u||job.metadata.x==2u));
      var found=CACHE_NONE;if vertex==0u&&job.metadata.x==1u{found=rayJob.selected;}else{found=giFind(sample);}if found!=CACHE_NONE{let previous=giLoad(found);giPublish(found,giAlpha(previous.gi.updates,giParameters.gain,giParameters.offset,giParameters.exponent)*(value-previous.contribution));continue;}
      if giParameters.warmStart!=0u{let prior=giRetainedPrior(sample,false);if prior.found{let initial=max(prior.radiance,giEmission(sample));sample.contribution=initial+giAlpha(1u,giParameters.gain,giParameters.offset,giParameters.exponent)*(value-initial);}}
      `
          : ''
      }
      let destination=select(${capacity}u+slot*${Math.max(1, vertices - 1)}u+vertex-1u,slot,vertex==0u);
      rescueWriteFresh(destination,sample);
    }
  }
  fn rayAtomicOutput(pixel:u32,channel:u32,value:f32){
    let at=pixel*10u+channel;var old=atomicLoad(&rayPriorities.output[at]);
    loop{let sum=bitcast<f32>(old)+value;if !(abs(sum)<f32max){return;}let result=atomicCompareExchangeWeak(&rayPriorities.output[at],old,bitcast<u32>(sum));if result.exchanged{return;}old=result.old_value;}
  }
  @compute @workgroup_size(64) fn rayAccumulateFresh(@builtin(global_invocation_id) id:vec3u){
    let fresh=rescueInvocation(id);if fresh>=${capacity * vertices}u{return;}let sample=rescueFresh(fresh);if !rescueValid(sample){return;}
    counter=frame.counter;let projected=projectHistorySample(sample);
    if projected.z<=0.||any(projected.xy<vec2f(0))||any(projected.xy>=viewportf)||!all(abs(projected)<vec3f(f32max)){return;}
    if visibleSampleLayer(sample,CACHE_NONE)!=0u{return;}
    let xy=vec2u(floor(projected.xy));let pixel=xy.x+xy.y*viewport.x;
    for(var channel=0u;channel<3u;channel++){rayAtomicOutput(pixel,channel,sample.contribution[channel]);}
    atomicAdd(&rayPriorities.output[pixel*10u+3u],1u);
    var owns=false;
    loop{let claim=atomicCompareExchangeWeak(&rayPriorities.output[pixel*10u+9u],0u,1u);if claim.exchanged{owns=true;break;}if claim.old_value!=0u{break;}}
    if owns{
      for(var k=0u;k<3u;k++){atomicStore(&rayPriorities.output[pixel*10u+4u+k],bitcast<u32>(sample.position[k]));}
      atomicStore(&rayPriorities.output[pixel*10u+7u],sample.faceIdx);
      atomicStore(&rayPriorities.output[pixel*10u+8u],sample.objectIdx|(sample.frontFace<<31u));
    }
  }
  @compute @workgroup_size(64) fn rayComposeFresh(@builtin(global_invocation_id) id:vec3u){
    let pixel=rescueInvocation(id);if pixel>=viewport.x*viewport.y{return;}
    let xy=vec2u(pixel%viewport.x,pixel/viewport.x);
    let count=atomicLoad(&rayPriorities.output[pixel*10u+3u]);
    if atomicLoad(&rescueInput.inverse[pixel])!=CACHE_NONE||count==0u{return;}
    let color=vec3f(bitcast<f32>(atomicLoad(&rayPriorities.output[pixel*10u])),bitcast<f32>(atomicLoad(&rayPriorities.output[pixel*10u+1u])),bitcast<f32>(atomicLoad(&rayPriorities.output[pixel*10u+2u])));
    textureStore(imageTexture,xy,0,vec4f(color,f32(count)));
  }
  `;
}
