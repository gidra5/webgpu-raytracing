import { patchLayout } from '../gaussian';
import { rayPressureWGSL } from './pressure';
import {
  usesSharedGI,
  usesDirectionalPBR,
  cacheRecordWords,
  type RendererSettings,
} from '../store';
import { SampleDimension, SamplingPass } from '../sampling/types';
import { GISampleFlags } from '../shaders/sampleHistory';
import { rayTargetOrderedCDFEnabled } from './targets';
import { sparseRecordFields } from '../sparseHistory';

export function cameraCellWeightWGSL(samples: number, checkView = false) {
  return /*wgsl*/ `
  fn rayFreeSlots(cell:u32)->f32{
    return f32(${samples}u-min(${samples}u,cacheCoreCount(cell)));
  }
  fn rayCoverageWeight(index:u32)->f32{
    let pixel=vec2u(index%viewport.x,index/viewport.x);
    if primaryRasterSurface(pixel,0u).object==MISS_OBJECT{return 0.;}
    // Only the own quota is writable by a camera sample. Neighbor and grace
    // slots cannot fill it, even when they project to this display pixel.
    ${
      checkView
        ? `let cell=cacheCell(0u,pixel,0u);
    let count=cacheCoreCount(cell);
    var available=${samples}u;
    for(var k=0u;k<count;k++){
      if directionalEligible(cacheQuerySample(cacheBase(cell)+k)){available--;}
    }
    return f32(available);`
        : 'return rayFreeSlots(cacheCell(0u,pixel,0u));'
    }
  }
`;
}

export function rayCacheWGSL(
  s: RendererSettings,
  capacity: number,
  vertices: number,
  native: boolean,
  emitterCount = 0,
  _classifiedPresentation = false,
  singleDisplay = false,
  residuals = false
) {
  const gi = usesSharedGI(s);
  const physical = true;
  const pbr = usesDirectionalPBR(s);
  const words = cacheRecordWords(s);
  const fields = sparseRecordFields(words);
  return /*wgsl*/ `
  ${pbr ? rayPressureWGSL(words, capacity, s.gBuffer.samples, singleDisplay) : ''}
  ${
    !gi
      ? `fn rayUninitializedPoint(cell:u32)->u32{
    let n=cacheCount(cell);
    let range=cacheCurrentCellPoints(cell);
    for(var k=0u;k<n;k++){let handle=cacheCurrentCellPoint(range,k);if handle!=0u&&pointPoolReferenced(handle-1u)&&pointPoolReconstructed(handle-1u){return handle-1u;}}
    return CACHE_NONE;
  }`
      : ''
  }
  ${cameraCellWeightWGSL(s.gBuffer.samples, pbr)}
  fn rayRefinementSlot(index:u32)->u32{
    ${gi || physical ? 'return select(CACHE_NONE,index|0x80000000u,pointPoolReferenced(index));' : 'return CACHE_NONE;'}
  }
  fn rayRefinementWeight(index:u32)->f32{
    ${gi ? 'if giParameters.paused!=0u{return 0.;}' : ''}
    if !pointPoolReferenced(index){return 0.;}
    let n=pointPoolRecordWord(index,${fields.direction + 7}u);
    let weight=bitcast<f32>(pointPoolRecordWord(index,${fields.direction + 15}u));
    let w2=bitcast<f32>(pointPoolRecordWord(index,${fields.direction + 16}u));
    let evidence=bitcast<f32>(pointPoolRecordWord(index,${patchLayout(words).evidence}u));
    let effective=min(evidence,weight*weight/max(1e-20,w2));
    let mark=pointPoolLoad(pointPool.capacity*${words}u+index);
    let peel=(mark>>4u)&15u;
    ${
      gi
        ? `let sample=giRefinementSample(index|0x80000000u);
    if n==0u&&pointPoolReconstructed(index){return 1.;}
    if !giSampleValid(sample){return 0.;}
    let range=select(0.,distance(sample.position,viewMatrix[3].xyz)/max(rescueConfig.map.x,1e-5),(mark&256u)!=0u);
    return rayRefinementPriority(u32(effective),sample.giError,frame.counter-min(frame.counter,sample.gi.lastUpdate),peel,range);`
        : `return inverseSqrt(1.+effective)/(1.+f32(peel));`
    }
  }
  fn rayDiscoveryWeight(cell:u32)->f32 {
    ${!gi ? 'if rayUninitializedPoint(cell)!=CACHE_NONE{return 1.;}' : ''}
    let free=rayFreeSlots(cell);if free==0.{return 0.;}
    return select(0.,free,cacheAnchorFor(cell).point.w==1u);
  }
  fn rayPointOnFragment(cell:u32,uv:vec2f)->HistorySample{
    var sample:HistorySample;sample.objectIdx=MISS_OBJECT;
    let anchor=cacheAnchorFor(cell);if anchor.point.w!=1u{return sample;}
    let info=cacheInfo(cell);let identity=cacheIdentity(cell);if identity.y==MISS_OBJECT{return sample;}
    ${native ? 'let config=cachePlaneConfig(info.x,false);let kind=cacheKind(info.x);' : 'let config=rescueConfig;let kind=info.x;'}
    let p=footprintPoint(kind,vec2f(info.yz)+uv,cacheEquation(cell),config.bounds,config.map.xy,cacheLayerDims(info.x,info.w,config.dims.xyz));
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
    var ray=${physical ? 'Ray(sample.position+sample.directionOutgoing,-sample.directionOutgoing)' : 'Ray(sample.position+normal,-normal)'};${physical ? 'if dot(sample.directionOutgoing,sample.directionOutgoing)<.5{ray=Ray(viewMatrix[3].xyz,normalize(sample.position-viewMatrix[3].xyz));}' : ''}let hit=BVHIntersectionResult(true,vec3f(1,bary),sample.faceIdx,sample.objectIdx);
    var lod=hit;lod.barycentric.x=distance(sample.position,viewMatrix[3].xyz);
    surfaceLod=textureLOD(lod,Ray(viewMatrix[3].xyz,normalize(sample.position-viewMatrix[3].xyz)));
    ${physical ? 'let rawNormal=worldNormalForGeometry(Geometry(sample.position,1.,sample.faceIdx,sample.objectIdx));let front=u32(dot(rawNormal,ray.dir)<0.);normal=rawNormal;if materials[face.materialIdx].doubleSided!=0u&&front==0u{normal=-normal;}' : ''}
    var surface=surfaceAt(hit,ray);${pbr ? '' : 'surface.metallic=-1.;'}
    rayJob.data.ray=ray;rayJob.data.surface=surface;
    rayJob.data.point=vec4f(offsetRay(sample.position,normal),0);
    rayJob.data.geometric=vec4f(normal,surfaceLod);
    rayJob.data.vertices[0].point=vec4f(sample.position,surfaceLod);
    rayJob.data.vertices[0].identity=vec4u(sample.faceIdx,sample.objectIdx,${physical ? 'front' : 'sample.frontFace'},0u);
    rayJob.data.hitIds.w=${gi ? 'sample.gi.flags&6u' : '0u'};
    rayJob.data.stage.x=1u;
  }
  fn raySeedDirect(slot:u32,serial:u32)->RayDirectSeed {
    var result:RayDirectSeed;result.kind=CACHE_NONE;result.receiver=CACHE_NONE;
    counter=frame.counter;layer=0u;${gi ? 'if giParameters.paused!=0u{return result;}' : ''}
    if frame.retainedOnly!=0u{return result;}
    ${rayTargetOrderedCDFEnabled() ? 'rayConfigureTargetCDF(slot,rayDispatch.batchCount,seed^rayTargetHash(frame.counter));' : ''}
    let selection=rayChooseTarget(serial^seed,serial+1u);if selection.kind==CACHE_NONE{return result;}
    var pixel=vec2u(selection.index%viewport.x,(selection.index/viewport.x)%viewport.y);
    var sample:HistorySample;var receiver=CACHE_NONE;
    if selection.kind==1u{
      receiver=rayRefinementSlot(selection.index);if receiver==CACHE_NONE{return result;}
      sample=auxSparseDecode(pointPoolReadRecord(selection.index,${words}u));
    }
    if selection.kind<=1u||selection.kind==3u{beginSampling(pixel,0u,${SamplingPass.Camera}u,serial);}
    else{let info=cacheInfo(selection.index);pixel=info.yz%viewport;beginSampling(pixel,info.w^(info.x<<8u),${SamplingPass.GIObservation}u,serial);}
    rng_state=seed^serial;
    if selection.kind==2u{
      ${
        !gi
          ? `let physical=rayUninitializedPoint(selection.index);
      if physical!=CACHE_NONE{
        receiver=physical|0x80000000u;sample=auxSparseDecode(pointPoolReadRecord(physical,${fields.optical || fields.gradient}u));
      }else{sample=rayPointOnFragment(selection.index,sample2D(${SampleDimension.Film}u));}`
          : `sample=rayPointOnFragment(selection.index,sample2D(${SampleDimension.Film}u));`
      }
      if sample.objectIdx==MISS_OBJECT{return result;}
    }
    if selection.kind==1u||selection.kind==2u{
      result.point=vec4f(sample.position,1);result.identity=vec4u(sample.faceIdx,sample.objectIdx,sample.frontFace,${gi ? 'sample.gi.flags&6u' : '0u'});
    }
    else{
      let film=cameraSampleFilm(pixel,sample2D(${SampleDimension.Film}u),${s.camera.jitterStrength});
      result.ray=cameraRay(film,viewMatrix);
    }
    result.direction=sample.direction;result.pdf=sample.directionPDF;
    ${physical ? 'result.outgoing=sample.directionOutgoing;result.transport=sample.directionTransport;' : ''}
    result.kind=selection.kind;result.receiver=receiver;return result;
  }
  fn raySeedTarget(slot:u32,serial:u32)->bool {
    let initial=raySeedDirect(slot,serial);if initial.kind==CACHE_NONE{return false;}
    rayJob.selected=initial.receiver;rayJob.data.metadata=vec4u(initial.kind,0u,seed,viewport.y);
    if initial.point.w==1.{
      var sample:HistorySample;sample.position=initial.point.xyz;sample.faceIdx=initial.identity.x;sample.objectIdx=initial.identity.y;sample.frontFace=initial.identity.z;
      sample.direction=initial.direction;sample.directionPDF=initial.pdf;
      ${physical ? 'sample.directionOutgoing=initial.outgoing;sample.directionTransport=initial.transport;' : ''}
      ${gi ? 'sample.gi.flags=initial.identity.w;' : ''}
      rayUseSurface(slot,sample);
    }else{rayJob.data.ray=initial.ray;}
    return true;
  }
  fn rayCachedRadiance(hit:BVHIntersectionResult,ray:Ray)->RayCachedRadiance{
    ${
      gi
        ? `let lookup=giLookupResult(hit,ray);
    if lookup.slot!=CACHE_NONE{
      let s=giLoad(lookup.slot);
      if s.directionUpdates>0u&&patchSupports(s,-ray.dir){
        var value=patchRadiance(s,ray.pos+ray.dir*hit.barycentric.x,-ray.dir);
        ${residuals ? 'value=residualPatch(giPhysical(lookup.slot),s,value);' : ''}
        ${emitterCount > 0 ? 'if rayJob.data.throughput.w>=0.{value-=directionalSurface(s).emission;}' : ''}
        if all(abs(value)<vec3f(f32max)){return RayCachedRadiance(true,value);}
      }
    }`
        : ''
    }
    return RayCachedRadiance(false,vec3f(0));
  }
  fn rayReleaseObservation(kind:u32,serial:u32){let pixel=sampleContext.pixel;rayReleaseTarget(RayTarget(kind,pixel.x+pixel.y*viewport.x,serial+1u));}
  fn rayPublishVertex(slot:u32,vertex:u32,kind:u32,receiver:u32,serial:u32,point:vec4f,identity:vec4u,value:vec3f,direction:vec3f,pdf:f32,direct:vec3f,outgoing:vec3f,transport:vec3f){
    counter=frame.counter;
    if !all(abs(value)<vec3f(1e18))||!all(abs(direct)<vec3f(1e18))||!all(abs(transport)<vec3f(1e16)){return;}
    var sample:HistorySample;sample.position=point.xyz;sample.faceIdx=identity.x;sample.objectIdx=identity.y;
    sample.frontFace=identity.z;sample.direction=direction;sample.directionPDF=pdf;
    sample.directionDirect=direct;sample.directionOutgoing=outgoing;
    sample.contribution=value;sample.weight=1.;sample.birth=frame.counter+1u;
    sample.priority=0u;
    sample=patchObserve(sample,transport);
    ${gi ? `sample.giError=1.;sample.gi=GIState(1u,frame.counter+1u,0u,identity.w|select(0u,${GISampleFlags.Secondary}u,vertex>0u||kind==2u));` : ''}
    if vertex==0u&&receiver!=CACHE_NONE{
      let index=receiver&0x7fffffffu;
      let old=auxSparseDecode(pointPoolReadRecord(index,${words}u));
      // A refinement samples the same receiver. The random incident
      // direction, Fresnel branch and even zero-throughput outcomes are
      // observations of that receiver, never admission criteria.
      if patchSurface(old,sample)&&all(old.position==sample.position){
        sample.directionObservations=SPECULAR_UPDATE|(index+1u);sample.birth=old.birth;
      }
    }
    let destination=select(${capacity}u+slot*${Math.max(1, vertices - 1)}u+vertex-1u,slot,vertex==0u);
    rescueWriteFresh(destination,sample);
  }
  fn rayPublishObservation(slot:u32){
    let job=rayJob.data;rayReleaseObservation(job.metadata.x,rayJob.serial);
    for(var vertex=0u;vertex<job.stage.w;vertex++){
      let v=job.vertices[vertex];if !(abs(v.edge.w)>0.){continue;}rayPublishVertex(slot,vertex,job.metadata.x,rayJob.selected,rayJob.serial,v.point,v.identity,v.local.xyz,directionalUnpack(vec2f(v.local.w,v.emission.w)),v.edge.w,v.emission.xyz,v.outgoing.xyz,v.transport.xyz);
    }
  }
  fn rayAtomicOutput(pixel:u32,channel:u32,value:f32){
    let at=pixel*10u+channel;var old=atomicLoad(&rayPriorities.output[at]);
    loop{let sum=bitcast<f32>(old)+value;if !(abs(sum)<f32max){return;}let result=atomicCompareExchangeWeak(&rayPriorities.output[at],old,bitcast<u32>(sum));if result.exchanged{return;}old=result.old_value;}
  }
  @compute @workgroup_size(64) fn rayAccumulateFresh(@builtin(global_invocation_id) id:vec3u){
    let fresh=rescueInvocation(id);if fresh>=${capacity * vertices}u{return;}
    if rescueInput.fresh[fresh*${cacheRecordWords(s)}u+8u]==0u{return;}
    let sample=rescueFresh(fresh);if !rescueValid(sample){return;}
    ${physical ? 'if (sample.directionObservations&SPECULAR_UPDATE)!=0u||!directionalEligible(sample){return;}' : ''}
    counter=frame.counter;let projected=projectHistorySample(sample);
    if projected.z<=0.||any(projected.xy<vec2f(0))||any(projected.xy>=viewportf)||!all(abs(projected)<vec3f(f32max)){return;}
    let xy=vec2u(floor(projected.xy));let pixel=xy.x+xy.y*viewport.x;

    // Earlier batches may still have pressure counts in the inverse column.
    ${singleDisplay ? 'if atomicLoad(&rescueInput.stats[10])!=0u&&atomicLoad(&rescueInput.inverse[pixel])!=CACHE_NONE{return;}' : ''}
    ${singleDisplay ? 'cacheDisplayLayer=displayPeel(xy);if cacheDisplayLayer==CACHE_NONE||visibleSampleLayer(sample,CACHE_NONE)!=cacheDisplayLayer{return;}' : 'if visibleSampleLayer(sample,CACHE_NONE)!=0u{return;}'}
    let value=directionalPresented(sample);
    for(var channel=0u;channel<3u;channel++){rayAtomicOutput(pixel,channel,value[channel]);}
    atomicAdd(&rayPriorities.output[pixel*10u+3u],1u);
    var owns=false;
    loop{let claim=atomicCompareExchangeWeak(&rayPriorities.output[pixel*10u+9u],0u,1u);if claim.exchanged{owns=true;break;}if claim.old_value!=0u{break;}}
    if owns{
      for(var k=0u;k<3u;k++){atomicStore(&rayPriorities.output[pixel*10u+4u+k],bitcast<u32>(sample.position[k]));}
      atomicStore(&rayPriorities.output[pixel*10u+7u],sample.faceIdx);
      atomicStore(&rayPriorities.output[pixel*10u+8u],sample.objectIdx|(sample.frontFace<<31u));
    }
  }
  ${
    singleDisplay
      ? `
  // Only the gather pass publishes valid point IDs. Concurrent fresh writes
  // change NONE to another sentinel, so estimates cannot feed each other.
  fn rayPatchEstimate(xy:vec2u)->vec4f{
    let peel=displayPeel(xy);if peel==CACHE_NONE{return vec4f(0);}
    let surface=primaryRasterSurface(xy,peel);if surface.object==MISS_OBJECT{return vec4f(0);}
    let wo=normalize(viewMatrix[3].xyz-surface.position);
    let front=u32(dot(surface.normal,wo)>0.);
    let limit=min(32u,max(viewport.x,viewport.y));
    for(var step=1u;step<=limit;step*=2u){
      var total=0.;var color=vec3f(0.);
      for(var i=0;i<9;i++){
        if i==4{continue;}
        let offset=vec2i(i%3-1,i/3-1)*i32(step);
        let p=vec2u(vec2i(xy)+offset);if any(p>=viewport){continue;}
        let point=atomicLoad(&rescueInput.inverse[p.x+p.y*viewport.x]);
        if point>=pointPool.capacity{continue;}
        let s=auxSparseDecode(pointPoolReadRecord(point,${words}u));
        if s.objectIdx!=surface.object||s.frontFace!=front||s.directionUpdates==0u||!patchSupports(s,wo){continue;}
        if s.faceIdx!=surface.face{
          // Allow a triangulation seam on the same planar material.
          if faces[s.faceIdx].materialIdx!=faces[surface.face].materialIdx{continue;}
          let normal=worldNormalForGeometry(Geometry(s.position,1.,s.faceIdx,s.objectIdx));
          if dot(normal,surface.normal)<.99999||abs(dot(s.position-surface.position,surface.normal))>1e-5*max(1.,length(surface.position)){continue;}
        }
        let uv=patchUV(surface.position,s.faceIdx,s.objectIdx);
        let d=uv-vec2f(s.patchMean[0],s.patchMean[1]);
        // Whiten the displacement using the regularized 2D marginal.
        // A singleton has a one-pixel footprint, widened only in sparse areas.
        let radius2=dot(vec2f(offset),vec2f(offset));
        let delta=uv-patchUV(s.position,s.faceIdx,s.objectIdx);
        let pixelVar=max(1e-16,dot(delta,delta)/radius2);
        let h=pixelVar*f32(step*step);
        let xx=h+s.patchCov[0];let regression=s.patchCov[1]/xx;
        let yy=h+max(0.,s.patchCov[10]-regression*s.patchCov[1]);
        let dy=d.y-regression*d.x;
        let distance2=d.x*d.x/xx+dy*dy/yy;
        let weight=exp(-.5*distance2)*s.patchEvidence*h/sqrt(xx*yy);
        if !(weight>0.){continue;}
        var value=patchRadiance(s,surface.position,wo);
        ${residuals ? 'value=residualPatch(point,s,value);' : ''}
        if !all(abs(value)<vec3f(1e30)){continue;}
        color+=weight*value;total+=weight;
      }
      if total>0.{return vec4f(color/total,1.);}
    }
    return vec4f(0);
  }`
      : ''
  }
  @compute @workgroup_size(64) fn rayComposeFresh(@builtin(global_invocation_id) id:vec3u){
    let pixel=rescueInvocation(id);if pixel>=viewport.x*viewport.y{return;}
    let xy=vec2u(pixel%viewport.x,pixel/viewport.x);
    let count=atomicLoad(&rayPriorities.output[pixel*10u+3u]);
    if atomicLoad(&rescueInput.inverse[pixel])!=CACHE_NONE{return;}
    if count==0u{
      ${
        singleDisplay
          ? `let estimate=rayPatchEstimate(xy);
      if estimate.w>0.{textureStore(imageTexture,xy,0,estimate);}`
          : ''
      }
      return;
    }
    let color=vec3f(bitcast<f32>(atomicLoad(&rayPriorities.output[pixel*10u])),bitcast<f32>(atomicLoad(&rayPriorities.output[pixel*10u+1u])),bitcast<f32>(atomicLoad(&rayPriorities.output[pixel*10u+2u])));
    textureStore(imageTexture,xy,0,vec4f(color,f32(count)));
    // A real fresh observation can be displayed without a retained source.
    // Distinguish it from a hole while preserving the geometry fallback.
    atomicStore(&rescueInput.inverse[pixel],0xfffffffeu);
  }
  `;
}
