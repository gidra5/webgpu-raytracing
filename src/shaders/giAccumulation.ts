import { giSurfaceModule } from './giSurface';
import { SampleRetention, type RendererSettings } from '../store';
import giMath, { giAtomicWGSL } from './giMath';
import giNodes from './giNodes';
import { SamplingPass } from '../sampling/types';
export const GI_WORKGROUP_SIZE = 8;
export const GI_STAGES = [
  {
    entryPoint: 'giIndexNodes',
    title: 'GI node indexing',
    workgroup: 16,
    perSample: true,
    fence: false,
  },
  {
    entryPoint: 'giResolveNodes',
    title: 'GI node ownership',
    workgroup: 16,
    perSample: true,
    fence: false,
  },
  {
    entryPoint: 'giInitializeNodes',
    title: 'GI node initialization',
    workgroup: 16,
    perSample: true,
    fence: false,
  },
  {
    entryPoint: 'giUpdateRoot',
    title: 'GI BRDF updates',
    workgroup: GI_WORKGROUP_SIZE,
    perSample: false,
    fence: true,
  },
  {
    entryPoint: 'giUpdateNodes',
    title: 'GI node updates',
    workgroup: 16,
    perSample: true,
    fence: false,
  },
  {
    entryPoint: 'giCommit',
    title: 'GI shared commit',
    workgroup: 16,
    perSample: false,
    fence: false,
  },
] as const;
/** Compatibility GI: one progressive BRDF gather per selected receiver. */
export default (settings: RendererSettings) => {
  return /* wgsl */ `
  ${giMath}
  ${giSurfaceModule(settings)}
  fn giValid(slot:u32)->bool {

    if slot>=HISTORY_PIXELS*SAMPLE_CAPACITY{return false;}
    if currentSampleBirth(slot)==0u||currentHistory.surfaces[slot].y==0xffffffffu{return false;}
    let state=currentHistory.states[currentNodeSlot(slot)];
    return all(abs(loadCurrentRadiance(slot))<vec3f(3.402823e38))&&((state.flags&GI_SECONDARY)==0u||state.lastUpdate!=0u);
  }
  fn giHasPrimary(selected:ptr<function,array<HistorySample,${settings.gBuffer.samples}>>,count:u32)->bool {
    for(var i=0u;i<count;i++){if giPrimary((*selected)[i]){return true;}}return false;
  }
  fn giMergeReference(selected:ptr<function,array<HistorySample,${settings.gBuffer.samples}>>,count:u32,s:HistorySample)->bool {
    for(var i=0u;i<count;i++) {
      var previous=(*selected)[i];
      if !giSamePoint(previous,s)${settings.camera.circleOfConfusion > 0 ? '||any(previous.lens!=s.lens)' : ''}{continue;}
      if giFindPrevious(s)==0xffffffffu {
        let weight=previous.weight+s.weight;
        previous.contribution=(previous.contribution*previous.weight+s.contribution*s.weight)/weight;previous.weight=weight;
      }
      if giPrimary(s){previous.gi.flags=previous.gi.flags&~GI_SECONDARY;}
      (*selected)[i]=previous;return true;
    }return false;
  }
  fn giRetainReference(selected:ptr<function,array<HistorySample,${settings.gBuffer.samples}>>,count:ptr<function,u32>,s:HistorySample) {
    if giMergeReference(selected,*count,s){return;}
    retainSample(selected,count,s);
  }
  fn giRetainPrimary(selected:ptr<function,array<HistorySample,${settings.gBuffer.samples}>>,count:ptr<function,u32>,s:HistorySample) {
    if giMergeReference(selected,*count,s){return;}
    if *count>=SAMPLE_CAPACITY&&!giHasPrimary(selected,*count){(*selected)[*count-1u]=s;}
    else{retainSample(selected,count,s);}
  }
  fn giTryPending(selected:ptr<function,array<HistorySample,${settings.gBuffer.samples}>>,count:ptr<function,u32>,bucket:u32,pixel:vec2u,oldLayer:u32) {
    if !pixelRenders(pixel)||frame.retainedOnly!=0u||(giParameters.paused!=0u&&counter>0u&&frame.motion==0u){return;}
    if atomicLoad(&previousHistory.giCandidates[bucket].claimed)==0u{return;}
    ${settings.gBuffer.policy === SampleRetention.KeepFirst ? 'if *count>=SAMPLE_CAPACITY{atomicAdd(&currentHistory.giMetrics[9],1u);return;}' : ''}
    let s=unpackCandidate(previousHistory.giCandidates[bucket].sample);
    let projected=projectHistorySample(s);
    if !(projected.z>0.0)||!all(projected.xy>=vec2f(0))||!all(projected.xy<viewportf)||any(vec2u(floor(projected.xy))!=pixel){return;}
    if visibleSampleLayer(s,oldLayer)!=layer{return;}
    if *count>=SAMPLE_CAPACITY&&sampleBefore((*selected)[*count-1u],s){atomicAdd(&currentHistory.giMetrics[9],1u);return;}
    giRetainReference(selected,count,s);atomicAdd(&currentHistory.giMetrics[8],1u);
  }
  // Preparation owns this record. Initialize new secondary nodes here, before
  // publishing the frozen field, instead of launching an N-slots-wide ray pass.
  fn giInitializeSample(s0:HistorySample,slot:u32)->HistorySample {
    var s=s0;
    if s.birth==0u||s.objectIdx==MISS_OBJECT||giPrimary(s)||s.gi.lastUpdate!=0u{return s;}
    if frame.retainedOnly!=0u||(giParameters.paused!=0u&&counter>0u&&frame.motion==0u){return s;}
    rng_state=seed^(slot*747796405u)^0x2d783b19u;
    beginSampling(giPixel(slot),layer,${SamplingPass.GIInitialization}u,slot%SAMPLE_CAPACITY);
    let info=giSurface(s);var firstHit:BVHIntersectionResult;
    let observation=tracePathFromSurface(&firstHit,info);
    atomicAdd(&currentHistory.giMetrics[2],1u);
    if !all(abs(observation)<vec3f(3.402823e38)){atomicAdd(&currentHistory.giMetrics[13],1u);return s;}
    s.contribution=observation;s.gi.lastUpdate=counter+1u;return s;
  }
  ${giAtomicWGSL}
  ${giNodes()}
  fn giAdmissionFull(bucket:u32)->bool {
    ${
      settings.gBuffer.policy === SampleRetention.KeepFirst
        ? `
    // Preparation writes currentHistory concurrently. Only inspect the frozen
    // previous population, and only while reprojection cannot move its records.
    return frame.counter>0u&&frame.motion==0u&&previousSampleBirth((bucket+1u)*SAMPLE_CAPACITY-1u)!=0u;`
        : 'return false;'
    }
  }
  fn giQueue(s0:HistorySample,radiance:vec3f) {
    if s0.objectIdx==MISS_OBJECT || !all(abs(radiance)<vec3f(3.402823e38)){return;}

    let projected=projectHistorySample(s0);
    if projected.z<=0.0||any(projected.xy<vec2f(0))||any(projected.xy>=viewportf){return;}
    let pixel=vec2u(projected.xy);let pixelIndex=pixel.x+pixel.y*viewport.x;
    if !pixelRenders(pixel){return;}
    if giNodesReady {
      let node=giFindCurrent(s0);
      if node!=0xffffffffu {
        if giParameters.paused==0u {let old=loadCurrentSample(node);giPublish(node,giAlpha(old.gi.updates,giParameters.gain,giParameters.offset,giParameters.exponent)*(radiance-old.contribution));}
        return;
      }
    }
    var available=false;
    for(var depth=0u;depth<${settings.gBuffer.layers}u;depth++) {
      let bucket=pixelIndex+depth*viewport.x*viewport.y;
      if !giAdmissionFull(bucket)&&atomicLoad(&currentHistory.giCandidates[bucket].claimed)==0u{available=true;}
    }
    if !available{return;}
    var s=s0;s.birth=counter+1u;
    let depth=visibleSampleLayer(s,0u);if depth>=${settings.gBuffer.layers}u{return;}
    let bucket=pixelIndex+depth*viewport.x*viewport.y;
    if giAdmissionFull(bucket){return;}
    if atomicCompareExchangeWeak(&currentHistory.giCandidates[bucket].claimed,0u,1u).exchanged {
      s.priority=${settings.gBuffer.policy === SampleRetention.UniformReservoir ? 'random_1u()' : '0u'};atomicAdd(&currentHistory.giMetrics[15],1u);
      s.contribution=radiance;s.weight=1.0;s.gi=GIState(0u,0u,0u,s0.gi.flags|GI_SECONDARY);
      currentHistory.giCandidates[bucket].sample=packCandidate(s);
    }

  }




  // Reasons: 0 matched, 1 outside the retained view, 2 missing surface, 3 wrong side.
  struct GILookup {slot:u32,reason:u32}
  fn giLookupResult(hit:BVHIntersectionResult,ray:Ray)->GILookup {
    if !hit.hit{return GILookup(0xffffffffu,2u);}

    var point:HistorySample;point.position=ray.pos+ray.dir*hit.barycentric.x;point.objectIdx=hit.objectIdx;
    let projected=projectHistorySample(point);
    if projected.z<=0.0||any(projected.xy<vec2f(0))||any(projected.xy>=viewportf){return GILookup(0xffffffffu,1u);}
    let pixel=vec2u(projected.xy);var best=0xffffffffu;var separation=3.402823e38;var reason=2u;
    for(var depth=0u;depth<${settings.gBuffer.layers}u;depth++) {
      let bucket=pixel.x+pixel.y*viewport.x+depth*viewport.x*viewport.y;
      for(var k=0u;k<SAMPLE_CAPACITY;k++) {
        let slot=bucket*SAMPLE_CAPACITY+k;let s=loadCurrentSample(slot);
        if !giValid(slot)||s.objectIdx!=hit.objectIdx||s.faceIdx!=hit.faceIdx{continue;}
        let ng=worldNormalForGeometry(Geometry(s.position,1,s.faceIdx,s.objectIdx));
        if u32(dot(ng,ray.dir)<0.0)!=s.frontFace{reason=3u;continue;}
        let distance=length(s.position-point.position);if distance<separation{separation=distance;best=slot;}
      }
    }return GILookup(best,select(reason,0u,best!=0xffffffffu));
  }
  fn giLookup(hit:BVHIntersectionResult,ray:Ray)->u32 {
    return giLookupResult(hit,ray).slot;
  }
  fn giSlotRenders(slot:u32)->bool {

    return pixelRenders(giPixel(slot));
  }
  fn giPixel(slot:u32)->vec2u {

    let xy=(slot/SAMPLE_CAPACITY)%(viewport.x*viewport.y);
    return vec2u(xy%viewport.x,xy/viewport.x);
  }
  fn giPublishSelected(slot:u32,delta:vec3f) {

    if slot>=HISTORY_PIXELS*SAMPLE_CAPACITY||!all(abs(delta)<vec3f(3.402823e38)){atomicAdd(&currentHistory.giMetrics[13],1u);return;}
    if !giSlotRenders(slot){return;}
    giPublish(currentNodeSlot(slot),delta);
  }
  fn giRoot(pixel:vec2u)->u32 {
    if any(pixel>=viewport){return 0xffffffffu;}
    if frame.retainedOnly!=0u || giParameters.paused!=0u{return 0xffffffffu;}
    if !pixelRenders(pixel){return 0xffffffffu;}
    let bucket=pixel.x+pixel.y*viewport.x+layer*viewport.x*viewport.y;
    rng_state=seed^(bucket*277803737u)^0x735a2d97u;
    var count=0u;for(var k=0u;k<SAMPLE_CAPACITY;k++){if giValid(bucket*SAMPLE_CAPACITY+k){count++;}}
    if count==0u{return 0xffffffffu;}
    var ordinal=counter%count;var root=0xffffffffu;
    for(var k=0u;k<SAMPLE_CAPACITY;k++){if giValid(bucket*SAMPLE_CAPACITY+k){if ordinal==0u{root=bucket*SAMPLE_CAPACITY+k;break;}ordinal--;}}
    return root;
  }
  // The one-point case uses the same gather and damped correction without
  // allocating the multi-node walk's private arrays for every invocation.
  @compute @workgroup_size(${GI_WORKGROUP_SIZE},${GI_WORKGROUP_SIZE})
  fn giUpdateRoot(@builtin(global_invocation_id) id:vec3u) {
    giNodesReady=true;layer=id.z;counter=frame.counter;
    let root=giRoot(id.xy+frame.offset);if root==0xffffffffu{return;}
    let s=loadCurrentSample(root);let info=giSurface(s);
    let initial=s.contribution-info.surface.emission;
    var firstHit:BVHIntersectionResult;
    let observation=traceGIFromSurface(&firstHit,info,id.xy+frame.offset,root%SAMPLE_CAPACITY)-info.surface.emission;
    atomicAdd(&currentHistory.giMetrics[2],1u);
    atomicAdd(&currentHistory.giMetrics[0],transportQueries.x);atomicAdd(&currentHistory.giMetrics[1],transportQueries.y);
    if !all(abs(observation)<vec3f(3.402823e38)){atomicAdd(&currentHistory.giMetrics[13],1u);return;}
    let updated=initial+giAlpha(s.gi.updates,giParameters.gain,giParameters.offset,giParameters.exponent)*(observation-initial);
    giPublishSelected(root,updated-initial);
  }
  @compute @workgroup_size(16,16)
  fn giCommit(@builtin(global_invocation_id) id:vec3u) {
    giNodesReady=true;
    let pixel=id.xy+frame.offset;if any(pixel>=viewport){return;}
    let bucket=pixel.x+pixel.y*viewport.x+id.z*viewport.x*viewport.y;
    var sum=vec3f(0);var weight=0.0;
    for(var k=0u;k<SAMPLE_CAPACITY;k++) {
      let slot=bucket*SAMPLE_CAPACITY+k;if currentSampleBirth(slot)==0u{continue;}
      if (currentHistory.states[slot].flags&GI_SECONDARY)==0u{sum+=loadCurrentRadiance(slot);weight+=1.0;}
    }
    textureStore(imageTexture,pixel,id.z,vec4f(sum,weight));
  }
  `;
};
