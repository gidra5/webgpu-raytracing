import {
  stableCacheGIAddress,
  stableCacheGISeeds,
  stableCacheGIUpdate,
} from './cacheGIStable';
import { giPriorShader } from './giPrior';
import { cacheGIPublishLookup } from './cacheGIPublishLookup';
import { cacheGIAddress, cacheGIWorkset } from './cacheGIAddress';
import type { RendererSettings } from '../store';
import { SampleRetention, usesSixViewRescue } from '../store';
import { SamplingPass } from '../sampling/types';
import { raySchedulerActive } from '../rays/settings';
import math, { giAtomicWGSL } from './giMath';
import { giSurfaceModule } from './giSurface';
import { cacheCellSignaturesEnabled } from './cacheCellSignature';
import { rotationVisibilityWGSL } from '../visibilityReuse';
import { sparseRecordFields } from '../sparseHistory';
import { cacheReconstructionMathWGSL } from './cacheReconstruction';

// Diagnostic A/B selection is read while generating a renderer's pipelines.
// Both visit orders select the same nearest point, including exact ties.
let ownerFirstLookup = false;
export function setCacheGILookupOwnerFirst(enabled: boolean) {
  if (import.meta.env.DEV) ownerFirstLookup = enabled;
}
export const cacheGILookupOwnerFirstEnabled = () =>
  import.meta.env.DEV && ownerFirstLookup;

export type CacheGILayout = {
  primarySlots: number;
  recordWords: number;
  primaryFresh: number;
  queueSlots: number;
};
/** Progressive diffuse BRDF gathering over retained points in every cache view. */
export function cacheGIShader(
  s: RendererSettings,
  r: CacheGILayout,
  freshCreators = false
) {
  const stable = raySchedulerActive(s);
  const native = usesSixViewRescue(s);
  const ownerFirst = native && cacheGILookupOwnerFirstEnabled();
  const cellSignatures = stable && cacheCellSignaturesEnabled();
  const gradients = sparseRecordFields(r.recordWords).derivatives;
  const bounded = stable && gradients;
  return /*wgsl*/ `
  ${math}
  ${bounded ? cacheReconstructionMathWGSL : ''}
  ${giSurfaceModule(s)}
  var<private> giNodesReady:bool;
  var<private> giInitializing:bool;
  var<private> giDiscardCandidates:bool;
  fn sampleHash(word:u32)->u32{var x=word;x=(x^(x>>16u))*2246822519u;x=(x^(x>>13u))*3266489917u;return x^(x>>16u);}
  fn giSamePoint(a:HistorySample,b:HistorySample)->bool{return a.objectIdx==b.objectIdx&&a.faceIdx==b.faceIdx&&a.frontFace==b.frontFace&&all(a.position==b.position);}
  fn giSampleValid(sample:HistorySample)->bool{return sample.birth!=0u&&sample.objectIdx!=MISS_OBJECT&&all(abs(sample.contribution)<vec3f(3.402823e38))&&sample.gi.lastUpdate!=0u;}
  fn giPointHash(s:HistorySample)->u32{
    let p=select(bitcast<vec3u>(s.position),vec3u(0),s.position==vec3f(0));
    return (sampleHash(p.x^sampleHash(p.y)^sampleHash(p.z)^sampleHash(s.objectIdx)^sampleHash(s.faceIdx)^s.frontFace)|1u);
  }
  ${
    stable
      ? stableCacheGIAddress(r.recordWords)
      : `  ${cacheGIAddress(r.recordWords, r.primarySlots)}
  ${cacheGIWorkset}
  fn giFind(s:HistorySample)->u32{
    var cell=giPointHash(s)%giHashCount();
    for(var i=0u;i<giHashCount();i++){
      let entry=atomicLoad(&cacheGI.values[cell]);if entry==0u{return CACHE_NONE;}
      if giSamePoint(s,giGeometry(entry-1u)){return entry-1u;}
      cell=(cell+1u)%giHashCount();
    }return CACHE_NONE;
  }

  fn currentNodeSlot(slot:u32)->u32{if !giNodesReady{return slot;}let owner=atomicLoad(&cacheGI.values[giOwnerWord(giPhysical(slot))]);return select(slot,owner-1u,owner!=0u);}
  fn giLoad(slot:u32)->HistorySample{var sample=giRaw(slot);let owner=currentNodeSlot(slot);if owner!=slot{let node=giRaw(owner);sample.contribution=node.contribution;sample.gi=node.gi;sample.giError=node.giError;}return sample;}
  fn giValid(slot:u32)->bool{if slot>=CACHE_SOURCE_COUNT{return false;}let sample=giLoad(slot);return sample.birth!=0u&&sample.objectIdx!=MISS_OBJECT&&all(abs(sample.contribution)<vec3f(3.402823e38))&&sample.gi.lastUpdate!=0u;}
`
  }
  ${giAtomicWGSL
    .replaceAll(
      /currentHistory\.giAccum\[slot\]\.values\[([^\]]+)\]/g,
      'cacheGI.values[giAccumWord(physical,$1)]'
    )
    .replace(
      'fn giAtomicAdd(slot:u32,component:u32,value:f32) {',
      'fn giAtomicAdd(slot:u32,component:u32,value:f32) {let physical=giPhysical(slot);'
    )
    .replace(
      'fn giPublish(slot:u32,delta:vec3f) {',
      'fn giPublish(slot:u32,delta:vec3f) {let physical=giPhysical(slot);'
    )}
  // Bits 0..2 belong to GI/sun visibility. The remaining bits cache exact
  // display visibility: known, five-bit (peel + 1), and a 23-bit frame stamp.
  // Classification refreshes every retained point, including offscreen ones.
  // Movement requires this frame, unless the same immutable point segment and
  // clipping bounds preserve a previous layer-zero visibility proof.
  ${rotationVisibilityWGSL(s.reprojection.pointAccuracy, s.camera.near)}
  fn giDisplayLayer(sample:HistorySample)->u32{
    if (sample.gi.flags&8u)!=0u&&(frame.motion==0u||(sample.gi.flags>>9u)==(frame.counter&0x7fffffu)){
      return ((sample.gi.flags>>4u)&31u)-1u;
    }
    if reuseRotationLayerZero(sample){return 0u;}
    return visibleSampleLayer(sample,CACHE_NONE);
  }
  fn giDisplayFlags(flags:u32,visible:u32)->u32{
    return (flags&7u)|8u|(((visible+1u)&31u)<<4u)|((frame.counter&0x7fffffu)<<9u);
  }
  // A tangent-plane match cannot prove subpixel visibility at a silhouette.
  // Only an exact visible point in this pixel/peel can stop camera sampling.
  fn giHasPrimaryForCell(cell:u32,selected:ptr<function,array<HistorySample,SAMPLE_CAPACITY>>,count:u32)->bool{
    for(var i=0u;i<count;i++){
      var sample=(*selected)[i];if !(giPrimary(sample)||sample.gi.lastUpdate!=0u)||!cacheCore(sample,cell){continue;}
      let visible=giDisplayLayer(sample);(*selected)[i].gi.flags=giDisplayFlags(sample.gi.flags,visible);
      if visible==layer{return true;}
    }return false;
  }
  fn giInitializeSample(sample:HistorySample,slot:u32)->HistorySample{return sample;}
  fn giPixel(slot:u32)->vec2u{let cell=slot/SAMPLE_CAPACITY;return vec2u(cell%viewport.x,(cell/viewport.x)%viewport.y);}
  fn giSlotRenders(slot:u32)->bool{return pixelRenders(giPixel(slot));}
  fn giQueue(s0:HistorySample,radiance:vec3f){
    if giDiscardCandidates{return;}
    if s0.objectIdx==MISS_OBJECT||!all(abs(radiance)<vec3f(3.402823e38)){return;}
    if giNodesReady&&!giInitializing{let found=giFind(s0);if found!=CACHE_NONE{if giParameters.paused==0u{let old=giLoad(found);giPublish(found,${stable ? 'giObservationDelta(old,radiance)' : 'giAlpha(old.gi.updates,giParameters.gain,giParameters.offset,giParameters.exponent)*(radiance-old.contribution)'});}return;}}
    if giParameters.paused!=0u||frame.retainedOnly!=0u{return;}
    let index=atomicAdd(&cacheGI.queueCount,1u);if index>=${r.queueSlots}u{return;}
    var sample=s0;sample.birth=frame.counter+1u;sample.priority=${s.gBuffer.policy === SampleRetention.UniformReservoir ? 'random_1u()' : '0u'};sample.weight=1.;sample.contribution=radiance;
    sample.giError=1.;sample.gi=GIState(0u,${s.gi.bouncesDepth === 1 ? '0u' : 'frame.counter+1u'},0u,s0.gi.flags|GI_SECONDARY);
    rescueWriteFresh(${r.primaryFresh}u+index,sample);
  }
  ${giPriorShader(stable, native, cellSignatures, gradients, bounded)}
  ${stable ? cacheGIPublishLookup(r.recordWords, native, cellSignatures, bounded) : ''}
  @compute @workgroup_size(64) fn cacheGISeedPriors(@builtin(global_invocation_id) id:vec3u){
    giNodesReady=true;let slot=giWorkSlot(id);if slot==CACHE_NONE||currentNodeSlot(slot)!=slot||giParameters.warmStart==0u||giParameters.paused!=0u||frame.retainedOnly!=0u{return;}
    let sample=giLoad(slot);if sample.birth!=frame.counter+1u||sample.gi.updates!=0u||!giSlotRenders(slot){return;}
    let prior=giRetainedPrior(sample,true);if !prior.found{return;}let at=giPhysical(slot);
    for(var c=0u;c<3u;c++){atomicStore(&cacheGI.values[giAccumWord(at,c)],bitcast<u32>(prior.radiance[c]));}
    atomicStore(&cacheGI.values[giAccumWord(at,3u)],1u);
  }
  @compute @workgroup_size(64) fn cacheGIApplyPriors(@builtin(global_invocation_id) id:vec3u){
    giNodesReady=true;let slot=giWorkSlot(id);if slot==CACHE_NONE||currentNodeSlot(slot)!=slot{return;}let at=giPhysical(slot);
    if atomicLoad(&cacheGI.values[giAccumWord(at,3u)])==0u{return;}
    var prior:vec3f;for(var c=0u;c<3u;c++){prior[c]=bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(at,c)]));atomicStore(&cacheGI.values[giAccumWord(at,c)],0u);}
    atomicStore(&cacheGI.values[giAccumWord(at,3u)],0u);
    var sample=giLoad(slot);sample.contribution=max(prior,giEmission(sample));sample.gi.updates=1u;sample.gi.lastUpdate=frame.counter+1u;giStore(slot,sample);
  }
  // Probing already fetched the winning RGB and location. Keep that payload
  // for the integrator instead of decoding the whole record a second time.
  struct GILookup{slot:u32,reason:u32,frontFace:u32,radiance:vec3f,position:vec3f}
  fn giLookupResult(hit:BVHIntersectionResult,ray:Ray)->GILookup{
    if !hit.hit{return GILookup(CACHE_NONE,2u,0u,vec3f(0),vec3f(0));}
    var point:HistorySample;point.position=ray.pos+ray.dir*hit.barycentric.x;point.objectIdx=hit.objectIdx;point.faceIdx=hit.faceIdx;
    if !cacheInDomain(point){return GILookup(CACHE_NONE,1u,0u,vec3f(0),vec3f(0));}
    point.frontFace=u32(dot(worldNormalForGeometry(Geometry(point.position,1,hit.faceIdx,hit.objectIdx)),ray.dir)<0.);
    ${cellSignatures ? 'let triangleBit=cacheTriangleBit(point.faceIdx,point.objectIdx);' : ''}
    var best=CACHE_NONE;var separation=3.402823e38;var reason=2u;var radiance=vec3f(0);var position=vec3f(0);
    ${bounded ? 'var support=CacheReconstructionSupport(vec3f(3.402823e38),vec3f(0),vec3f(1),vec3f(0),0u);' : ''}
    ${native ? `let camera=rescueLocal(point.position);${ownerFirst ? 'let ownerView=cacheViewOwner(camera,rescueConfig.bounds.xy);var bestOrder=0xffffffffu;' : ''}` : ''}
    // Keep this loop uniform-driven. Specializing/unrolling all thirty planes
    // inside each traced bounce causes excessive native shader compilation.
    ${ownerFirst ? 'for(var visit=0u;visit<rescueConfig.pad.w;visit++){let plane=cacheLookupPlane(visit,ownerView);' : 'for(var plane=0u;plane<rescueConfig.pad.w;plane++){'}
      ${
        native
          ? `let config=cachePlaneConfig(plane,false);let local=cacheViewPoint(camera,cachePlaneKinds[plane].x);let tolerance=cachePlaneDistanceTolerance(local,config);
      if cachePlaneDistanceLowerBound(local,plane,config)>separation+tolerance{continue;}
      let q=cacheCoordinatesLocal(local,plane,config);`
          : 'let q=cacheCoordinates(point,plane,false);'
      }if !(q.z>0.)||!all(abs(q)<vec3f(3.402823e38)){continue;}
      for(var depth=0u;depth<cacheGIPlaneLayers(plane);depth++){
        let size=cacheLayerSize(plane,depth);let mid=vec2i(floor(cacheLayerXY(q.xy,plane,depth)));
        for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
          let xy=mid+vec2i(x,y);if any(xy<vec2i(0))||any(xy>=vec2i(size)){continue;}
          let cell=cacheCell(plane,vec2u(xy),depth);${cellSignatures ? 'let packed=cachePackedCounts(cell);let count=cacheCountFromPacked(packed);if count==0u||!cacheSignatureAllows(packed,triangleBit){continue;}' : 'let count=cacheCount(cell);if count==0u{continue;}'}
          ${native ? 'if cacheCellDepthDistanceLowerBound(local,cacheKind(plane),cacheDepthInterval(cell))>separation+tolerance{continue;}' : ''}
          ${stable ? 'let range=cacheCurrentCellPoints(cell);' : 'let base=cacheBase(cell);'}
          for(var k=0u;k<count;k++){
            ${
              ownerFirst
                ? `// Existing limits: 16 layers and three quotas of at most 64 samples.
            // The key preserves the old plane/y/x/layer/slot tie order.
            let order=(plane<<16u)|(u32((y+1)*3+x+1)<<12u)|(depth<<8u)|k;`
                : ''
            }
            ${
              stable
                ? `let candidate=giProbeHandle(cacheCurrentCellPoint(range,k),point,separation,false,0xffffffffu,0u,0xffffffffu);
            ${bounded ? 'if candidate.slot!=CACHE_NONE{cacheReconstructionSupportAdd(&support,candidate.radiance);}' : ''}
            if candidate.reason==3u{reason=3u;}if candidate.slot!=CACHE_NONE&&(candidate.metric<separation${ownerFirst ? '||(best!=CACHE_NONE&&candidate.metric==separation&&order<bestOrder)' : ''}){separation=candidate.metric;best=candidate.slot;radiance=candidate.radiance;position=candidate.position;${ownerFirst ? 'bestOrder=order;' : ''}}`
                : `let slot=base+k;if !giValid(slot){continue;}let sample=giLoad(slot);
            if sample.objectIdx!=point.objectIdx||sample.faceIdx!=point.faceIdx{continue;}
            if sample.frontFace!=point.frontFace{reason=3u;continue;}
            let d=distance(sample.position,point.position);if d<separation${ownerFirst ? '||(best!=CACHE_NONE&&d==separation&&order<bestOrder)' : ''}{separation=d;best=currentNodeSlot(slot);radiance=sample.contribution;position=sample.position;${ownerFirst ? 'bestOrder=order;' : ''}}`
            }
          }
        }
      }}
    }${gradients ? `if best!=CACHE_NONE{${bounded ? 'let baseline=radiance;' : ''}radiance=${stable ? 'radianceGradientPointAt(best,radiance,position,point.position,point.faceIdx,point.objectIdx)' : 'radianceGradientSampleAt(giLoad(best),point.position)'};${bounded ? 'if all(baseline>=vec3f(0)){radiance=cacheReconstructionBound(support,baseline,radiance).xyz;}' : ''}}` : ''}return GILookup(best,select(reason,0u,best!=CACHE_NONE),point.frontFace,radiance,position);
  }


  ${
    stable
      ? ''
      : `  @compute @workgroup_size(64) fn cacheGIIndex(@builtin(global_invocation_id) id:vec3u){
    let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS{return;}
    let base=cacheBase(cell);for(var k=0u;k<cacheCount(cell);k++){
      let slot=base+k;var sample=giRaw(slot);if !rescueValid(sample){continue;}
      atomicStore(&cacheGI.values[giNodeWord(giPhysical(slot))],slot+1u);var at=giPointHash(sample)%giHashCount();
      for(var probe=0u;probe<giHashCount();probe++){
        var entry=atomicLoad(&cacheGI.values[at]);
        loop {
          if entry!=0u{let other=giRaw(entry-1u);if !giSamePoint(sample,other){break;}if other.gi.updates>sample.gi.updates||(other.gi.updates==sample.gi.updates&&other.gi.lastUpdate>sample.gi.lastUpdate)||(other.gi.updates==sample.gi.updates&&other.gi.lastUpdate==sample.gi.lastUpdate&&entry-1u<=slot){break;}}
          let result=atomicCompareExchangeWeak(&cacheGI.values[at],entry,slot+1u);if result.exchanged{break;}entry=result.old_value;
        }
        if entry==0u||giSamePoint(sample,giRaw(entry-1u)){break;}at=(at+1u)%giHashCount();
      }
    }
  }
`
  }
  fn giWorkSlot(id:vec3u)->u32{let i=rescueInvocation(id);if i>=giWorkSize(){return CACHE_NONE;}${stable ? 'if !pointPoolReferenced(i){return CACHE_NONE;}return i|0x80000000u;' : 'let entry=atomicLoad(&cacheGI.values[giNodeWord(i)]);return select(CACHE_NONE,entry-1u,entry!=0u);'}}
  @compute @workgroup_size(64) fn cacheGISeedCandidates(@builtin(global_invocation_id) id:vec3u){
    let i=rescueInvocation(id);if i>=min(${r.queueSlots}u,atomicLoad(&cacheGI.queueCount)){return;}
    var sample=rescueFresh(${r.primaryFresh}u+i);if !rescueValid(sample)||sample.gi.lastUpdate!=0u{return;}
    giDiscardCandidates=true;counter=frame.counter;rng_state=seed^sampleHash(i);layer=0u;beginSampling(vec2u(i%viewport.x,(i/viewport.x)%viewport.y),0u,${SamplingPass.GIInitialization}u,i);
    let info=giSurface(sample);var hit:BVHIntersectionResult;let value=tracePathFromSurface(&hit,info);
    if all(abs(value)<vec3f(3.402823e38)){sample.contribution=value;sample.gi.lastUpdate=counter+1u;sample.gi.flags=(sample.gi.flags&GI_SECONDARY)|giTraceSunFlags;rescueWriteFresh(${r.primaryFresh}u+i,sample);}else{sample.birth=0u;rescueWriteFresh(${r.primaryFresh}u+i,sample);}

  }
  // A rejected camera observation can still be the only visible subpixel
  // surface this frame. Give it the same progressive continuation as a stored
  // node, rather than repeatedly presenting a direct-only seed in shadow.
  @compute @workgroup_size(64) fn cacheGIShadeUnretained(@builtin(global_invocation_id) id:vec3u){
    let i=rescueInvocation(id);if i>=${r.primaryFresh}u{return;}let source=CACHE_SOURCE_COUNT+i;
    if cacheOwnerState(cacheMetadata(source,false))==1u{return;}var sample=rescueFresh(i);
    if !rescueValid(sample)||sample.birth!=frame.counter+1u{return;}
    let destination=rescueValue(4u+cacheMetadata(source,false));
    if destination==CACHE_NONE||atomicLoad(&rescueInput.transient[rescueOfferIndex(destination)])!=0u{return;}
    // Late admission can change the point hash. Geometric lookup reads the
    // frozen, committed cell payloads directly and needs no hash/owner mapping.
    giNodesReady=false;giDiscardCandidates=true;counter=frame.counter;layer=i/(viewport.x*viewport.y*${s.gi.samplesPerBounce}u);
    let pixel=vec2u((i/${s.gi.samplesPerBounce}u)%viewport.x,((i/${s.gi.samplesPerBounce}u)/viewport.x)%viewport.y);
    rng_state=seed^sampleHash(i);let info=giSurface(sample);var hit:BVHIntersectionResult;
    let value=traceGIFromSurface(&hit,info,pixel,i);
    if all(abs(value)<vec3f(3.402823e38)){
      var estimate=value;let prior=giRetainedPrior(sample,false);
      if prior.found{let initial=max(prior.radiance,info.surface.emission);estimate=initial+giAlpha(1u,giParameters.gain,giParameters.offset,giParameters.exponent)*(value-initial);}
      sample.contribution=estimate;rescueWriteFresh(i,sample);
    }else{}

  }
  @compute @workgroup_size(64) fn cacheGICountCandidates(@builtin(global_invocation_id) id:vec3u){
    let i=rescueInvocation(id);if i>=min(${r.queueSlots}u,atomicLoad(&cacheGI.queueCount)){return;}
    let source=CACHE_SOURCE_COUNT+${r.primaryFresh}u+i;if cacheBirth(source,true)==0u{return;}
    if cacheOwnerState(cacheMetadata(source,false))==1u{}else{}
  }
  ${
    stable
      ? stableCacheGISeeds(r.recordWords, freshCreators)
      : `  @compute @workgroup_size(64) fn cacheGIResolve(@builtin(global_invocation_id) id:vec3u){let slot=giWorkSlot(id);if slot==CACHE_NONE{return;}var sample=giRaw(slot);atomicStore(&cacheGI.values[giOwnerWord(giPhysical(slot))],giFind(sample)+1u);${raySchedulerActive(s) ? '' : 'if giPrimary(sample)&&sample.gi.lastUpdate==0u{sample.gi.lastUpdate=frame.counter+1u;}'}giStore(slot,sample);}
  // Complete estimates of a new exact point are pooled before it becomes a
  // readable node. updates temporarily counts those estimates, then becomes
  // one completed commit. Existing aliases never inflate that count.
  @compute @workgroup_size(64) fn cacheGISeedCounts(@builtin(global_invocation_id) id:vec3u){
    giNodesReady=true;let slot=giWorkSlot(id);if slot==CACHE_NONE{return;}let sample=giRaw(slot);
    if sample.birth!=frame.counter+1u||sample.gi.lastUpdate!=0u{return;}
    let owner=currentNodeSlot(slot);atomicAdd(&cacheGI.values[giAccumWord(giPhysical(owner),3u)],sample.gi.updates);
  }
  @compute @workgroup_size(64) fn cacheGISeedMeans(@builtin(global_invocation_id) id:vec3u){
    giNodesReady=true;let slot=giWorkSlot(id);if slot==CACHE_NONE{return;}let sample=giRaw(slot);
    if sample.birth!=frame.counter+1u||sample.gi.lastUpdate!=0u{return;}
    let owner=currentNodeSlot(slot);let total=atomicLoad(&cacheGI.values[giAccumWord(giPhysical(owner),3u)]);if total==0u{return;}
    let weighted=sample.contribution*(f32(sample.gi.updates)/f32(total));for(var c=0u;c<3u;c++){giAtomicAdd(owner,c,weighted[c]);}
  }
  @compute @workgroup_size(64) fn cacheGIFinishSeeds(@builtin(global_invocation_id) id:vec3u){
    giNodesReady=true;let slot=giWorkSlot(id);if slot==CACHE_NONE||currentNodeSlot(slot)!=slot{return;}var sample=giRaw(slot);
    if sample.birth!=frame.counter+1u||sample.gi.lastUpdate!=0u{return;}
    let at=giPhysical(slot);var value:vec3f;for(var c=0u;c<3u;c++){value[c]=bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(at,c)]));}
    if !all(abs(value)<vec3f(3.402823e38)){return;}sample.contribution=value;sample.gi.updates=1u;sample.gi.lastUpdate=frame.counter+1u;giStore(slot,sample);
  }
`
  }
  @compute @workgroup_size(64) fn cacheGIInitialize(@builtin(global_invocation_id) id:vec3u){
    giNodesReady=true;giInitializing=true;counter=frame.counter;let slot=giWorkSlot(id);if slot==CACHE_NONE||currentNodeSlot(slot)!=slot{return;}
    var sample=giLoad(slot);if sample.gi.lastUpdate!=0u||giParameters.paused!=0u||frame.retainedOnly!=0u||!giSlotRenders(slot){return;}
    rng_state=seed^sampleHash(slot);layer=cacheInfo(slot/SAMPLE_CAPACITY).w;beginSampling(giPixel(slot),layer,${SamplingPass.GIInitialization}u,slot);
    let info=giSurface(sample);var hit:BVHIntersectionResult;let value=tracePathFromSurface(&hit,info);
    if all(abs(value)<vec3f(3.402823e38)){sample.contribution=value;sample.gi.lastUpdate=frame.counter+1u;giStore(slot,sample);}else{}
  }
  @compute @workgroup_size(64) fn cacheGIWalk(@builtin(global_invocation_id) id:vec3u){
    giNodesReady=true;counter=frame.counter;let root=giWorkSlot(id);if root==CACHE_NONE||currentNodeSlot(root)!=root||!giValid(root)||giParameters.paused!=0u||frame.retainedOnly!=0u||!giSlotRenders(root){return;}
    layer=cacheInfo(root/SAMPLE_CAPACITY).w;rng_state=seed^sampleHash(root)^sampleHash(frame.counter);let pixel=giPixel(root);beginSampling(pixel,layer,${SamplingPass.GIWalk}u,root);
    let sample=giLoad(root);let info=giSurface(sample);var hit:BVHIntersectionResult;
    let observation=traceGIFromSurface(&hit,info,pixel,root);

    if all(abs(observation)<vec3f(3.402823e38)){
      giPublish(root,${stable ? 'giObservationDelta(sample,observation)' : 'giAlpha(sample.gi.updates,giParameters.gain,giParameters.offset,giParameters.exponent)*(observation-sample.contribution)'});
    }else{}

  }
  ${
    stable
      ? stableCacheGIUpdate(r.recordWords, s.gi.layerPairPropagation)
      : `
  @compute @workgroup_size(64) fn cacheGIUpdate(@builtin(global_invocation_id) id:vec3u){
    giNodesReady=true;let slot=giWorkSlot(id);if slot==CACHE_NONE||currentNodeSlot(slot)!=slot{return;}let at=giPhysical(slot);let count=atomicLoad(&cacheGI.values[giAccumWord(at,3)]);
    if count==0u||atomicLoad(&cacheGI.values[giAccumWord(at,7)])!=0u{return;}var sample=giLoad(slot);
    let delta=vec3f(bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(at,0)])),bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(at,1)])),bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(at,2)])))/f32(count);let value=sample.contribution+delta;if !all(abs(value)<vec3f(3.402823e38)){return;}
    let alpha=giAlpha(sample.gi.updates,giParameters.gain,giParameters.offset,giParameters.exponent);let residual=delta/max(alpha,1e-8);let error=giResidualError(sample.contribution,residual);sample.giError=mix(sample.giError,error,giParameters.errorRate);sample.contribution=value;sample.gi.updates++;sample.gi.lastUpdate=frame.counter+1u;giStore(slot,sample);
  }`
  }
  ${
    stable
      ? ''
      : `  @compute @workgroup_size(64) fn cacheGICommit(@builtin(global_invocation_id) id:vec3u){
    giNodesReady=true;let slot=giWorkSlot(id);if slot==CACHE_NONE||currentNodeSlot(slot)==slot{return;}var sample=giRaw(slot);let node=giLoad(slot);sample.contribution=node.contribution;sample.gi.updates=node.gi.updates;sample.gi.lastUpdate=node.gi.lastUpdate;sample.giError=node.giError;
    giStore(slot,sample);
  }`
  }
  `;
}
