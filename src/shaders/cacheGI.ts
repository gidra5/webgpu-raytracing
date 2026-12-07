import { giPriorWGSL } from './giPrior';
import { cacheGIAddress, cacheGIWorkset } from './cacheGIAddress';
import type { RendererSettings } from '../store';
import { SampleRetention } from '../store';
import { SamplingPass } from '../sampling/types';
import math, { giAtomicWGSL } from './giMath';
import { giSurfaceModule } from './giSurface';

export type CacheGILayout = {
  primarySlots: number;
  recordWords: number;
  primaryFresh: number;
  queueSlots: number;
};
/** The same diffuse field and stochastic pair equations, addressed through
 * sparse cells in all views. Only transient indexing/corrections use a workset.
 * Neighbor proposals store point hashes, never persistent allocation offsets;
 * every proposed connection is checked against current geometry. */
export function cacheGIShader(s: RendererSettings, r: CacheGILayout) {
  const neighbors = s.gi.cacheSize,
    walk = Math.min(16, s.gi.walkDepth);
  return /*wgsl*/ `
  ${math}
  ${giSurfaceModule(s)}
  var<private> giNodesReady:bool;
  var<private> giInitializing:bool;
  var<private> giDiscardCandidates:bool;
  fn sampleHash(word:u32)->u32{var x=word;x=(x^(x>>16u))*2246822519u;x=(x^(x>>13u))*3266489917u;return x^(x>>16u);}
  fn giSamePoint(a:HistorySample,b:HistorySample)->bool{return a.objectIdx==b.objectIdx&&a.faceIdx==b.faceIdx&&a.frontFace==b.frontFace&&all(a.position==b.position);}
  fn giPointHash(s:HistorySample)->u32{
    let p=select(bitcast<vec3u>(s.position),vec3u(0),s.position==vec3f(0));
    return (sampleHash(p.x^sampleHash(p.y)^sampleHash(p.z)^sampleHash(s.objectIdx)^sampleHash(s.faceIdx)^s.frontFace)|1u);
  }
  ${cacheGIAddress(r.recordWords, r.primarySlots)}
  ${cacheGIWorkset}
  fn giFind(s:HistorySample)->u32{
    var cell=giPointHash(s)%giHashCount();
    for(var i=0u;i<giHashCount();i++){
      let entry=atomicLoad(&cacheGI.values[cell]);if entry==0u{return CACHE_NONE;}
      if giSamePoint(s,giGeometry(entry-1u)){return entry-1u;}
      cell=(cell+1u)%giHashCount();
    }return CACHE_NONE;
  }
  fn giByHash(key:u32)->u32{
    var cell=key%giHashCount();
    for(var i=0u;i<giHashCount();i++){
      let entry=atomicLoad(&cacheGI.values[cell]);if entry==0u{return CACHE_NONE;}
      if giPointHash(giGeometry(entry-1u))==key{return entry-1u;}
      cell=(cell+1u)%giHashCount();
    }return CACHE_NONE;
  }
  fn currentNodeSlot(slot:u32)->u32{if !giNodesReady{return slot;}let owner=giWord(giAddress(slot),12u);return select(slot,owner-1u,owner!=0u);}
  fn giLoad(slot:u32)->HistorySample{var sample=giRaw(slot);let owner=select(slot,sample.gi.owner-1u,giNodesReady&&sample.gi.owner!=0u);if owner!=slot{let node=giRaw(owner);sample.contribution=node.contribution;sample.gi=node.gi;${neighbors ? 'sample.giConnections=node.giConnections;' : ''}}return sample;}
  fn giValid(slot:u32)->bool{if slot>=CACHE_SOURCE_COUNT{return false;}let sample=giLoad(slot);return sample.birth!=0u&&sample.objectIdx!=MISS_OBJECT&&all(abs(sample.contribution)<vec3f(3.402823e38))&&sample.gi.lastUpdate!=0u;}
  ${giAtomicWGSL
    .replaceAll('currentHistory.giMetrics', 'cacheGI.metrics')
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
  // An unchanged camera may reuse the result; movement requires this frame.
  fn giDisplayLayer(sample:HistorySample)->u32{
    if (sample.gi.flags&8u)!=0u&&(frame.motion==0u||(sample.gi.flags>>9u)==(frame.counter&0x7fffffu)){
      return ((sample.gi.flags>>4u)&31u)-1u;
    }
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
    if giNodesReady&&!giInitializing{let found=giFind(s0);if found!=CACHE_NONE{if giParameters.paused==0u{let old=giLoad(found);giPublish(found,giAlpha(old.gi.updates,giParameters.gain,giParameters.offset,giParameters.exponent)*(radiance-old.contribution));}return;}}
    if giParameters.paused!=0u||frame.retainedOnly!=0u{return;}
    let index=atomicAdd(&cacheGI.metrics[15],1u);if index>=${r.queueSlots}u{atomicAdd(&cacheGI.metrics[9],1u);return;}
    var sample=s0;sample.birth=frame.counter+1u;sample.priority=${s.gBuffer.policy === SampleRetention.UniformReservoir ? 'random_1u()' : '0u'};sample.weight=1.;sample.contribution=radiance;
    sample.gi=GIState(0u,${s.gi.progressive && s.gi.bouncesDepth === 1 ? '0u' : 'frame.counter+1u'},0u,s0.gi.flags|GI_SECONDARY);
    rescueWriteFresh(${r.primaryFresh}u+index,sample);
  }
  ${giPriorWGSL}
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
  struct GILookup{slot:u32,reason:u32}
  fn giLookupResult(hit:BVHIntersectionResult,ray:Ray)->GILookup{
    if !hit.hit{return GILookup(CACHE_NONE,2u);}
    var point:HistorySample;point.position=ray.pos+ray.dir*hit.barycentric.x;point.objectIdx=hit.objectIdx;point.faceIdx=hit.faceIdx;
    if !cacheInDomain(point){return GILookup(CACHE_NONE,1u);}
    point.frontFace=u32(dot(worldNormalForGeometry(Geometry(point.position,1,hit.faceIdx,hit.objectIdx)),ray.dir)<0.);
    var best=CACHE_NONE;var separation=3.402823e38;var reason=2u;
    // Keep this loop uniform-driven. Specializing/unrolling all thirty planes
    // inside each traced bounce causes excessive native shader compilation.
    for(var plane=0u;plane<rescueConfig.pad.w;plane++){
      let q=cacheCoordinates(point,plane,false);if !(q.z>0.)||!all(abs(q)<vec3f(3.402823e38)){continue;}
      let size=cacheGIPlaneSize(plane);let mid=vec2i(floor(q.xy));
      for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
        let xy=mid+vec2i(x,y);if any(xy<vec2i(0))||any(xy>=vec2i(size)){continue;}
        for(var depth=0u;depth<cacheGIPlaneLayers(plane);depth++){
          let cell=cacheCell(plane,vec2u(xy),depth);let base=cacheBase(cell);
          for(var k=0u;k<cacheCount(cell);k++){
            let slot=base+k;if !giValid(slot){continue;}let sample=giLoad(slot);
            if sample.objectIdx!=point.objectIdx||sample.faceIdx!=point.faceIdx{continue;}
            if sample.frontFace!=point.frontFace{reason=3u;continue;}
            let d=distance(sample.position,point.position);if d<separation{separation=d;best=currentNodeSlot(slot);}
          }
        }
      }}
    }return GILookup(best,select(reason,0u,best!=CACHE_NONE));
  }
  fn giVisible(a:u32,b:u32)->bool{
    if a==b||!giValid(b){return false;}let first=giLoad(a);let second=giLoad(b);let sa=giSurface(first);let sb=giSurface(second);
    let delta=second.position-first.position;let extent=length(delta);if extent<1e-5{return false;}let direction=delta/extent;
    if dot(sa.surface.normal,direction)<=0.||dot(sb.surface.normal,-direction)<=0.{return false;}
    let origin=offsetRay(first.position,sa.geometric);let edge=second.position-origin;let length=length(edge);atomicAdd(&cacheGI.metrics[6],1u);
    return !sceneAnyHit(Ray(origin,edge/length),max(min_dist,length-.0001));
  }
  fn giConnection(source:u32)->u32{
    ${neighbors ? `let sample=giLoad(source);for(var k=0u;k<${neighbors}u;k++){let key=sample.giConnections[(k+frame.counter)%${neighbors}u];if key!=0u{let slot=giByHash(key);if slot!=CACHE_NONE&&giVisible(source,slot){atomicAdd(&cacheGI.metrics[5],1u);return slot;}}}` : ''}
    for(var i=0u;i<8u;i++){let physical=min(u32(random_1()*f32(giWorkSize())),giWorkSize()-1u);let entry=atomicLoad(&cacheGI.values[giNodeWord(physical)]);if entry!=0u{let slot=currentNodeSlot(entry-1u);if giVisible(source,slot){atomicAdd(&cacheGI.metrics[7],1u);return slot;}}}return CACHE_NONE;
  }
  @compute @workgroup_size(64) fn cacheGIIndex(@builtin(global_invocation_id) id:vec3u){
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
  fn giWorkSlot(id:vec3u)->u32{let i=rescueInvocation(id);if i>=giWorkSize(){return CACHE_NONE;}let entry=atomicLoad(&cacheGI.values[giNodeWord(i)]);return select(CACHE_NONE,entry-1u,entry!=0u);}
  @compute @workgroup_size(64) fn cacheGISeedCandidates(@builtin(global_invocation_id) id:vec3u){
    let i=rescueInvocation(id);if i>=min(${r.queueSlots}u,atomicLoad(&cacheGI.metrics[15])){return;}
    var sample=rescueFresh(${r.primaryFresh}u+i);if !rescueValid(sample)||sample.gi.lastUpdate!=0u{return;}
    giDiscardCandidates=true;counter=frame.counter;rng_state=seed^sampleHash(i);layer=0u;beginSampling(vec2u(i%viewport.x,(i/viewport.x)%viewport.y),0u,${SamplingPass.GIInitialization}u,i);
    let info=giSurface(sample);var hit:BVHIntersectionResult;let value=tracePathFromSurface(&hit,info);atomicAdd(&cacheGI.metrics[2],1u);
    if all(abs(value)<vec3f(3.402823e38)){sample.contribution=value;sample.gi.lastUpdate=counter+1u;sample.gi.flags=(sample.gi.flags&GI_SECONDARY)|giTraceSunFlags;rescueWriteFresh(${r.primaryFresh}u+i,sample);}else{atomicAdd(&cacheGI.metrics[13],1u);sample.birth=0u;rescueWriteFresh(${r.primaryFresh}u+i,sample);}
    atomicAdd(&cacheGI.metrics[0],transportQueries.x);atomicAdd(&cacheGI.metrics[1],transportQueries.y);
  }
  // A rejected camera observation can still be the only visible subpixel
  // surface this frame. Give it the same progressive continuation as a stored
  // node, rather than repeatedly presenting a direct-only seed in shadow.
  @compute @workgroup_size(64) fn cacheGIShadeUnretained(@builtin(global_invocation_id) id:vec3u){
    let i=rescueInvocation(id);if i>=${r.primaryFresh}u{return;}let source=CACHE_SOURCE_COUNT+i;
    if atomicLoad(&rescueInput.owners[source])==1u{return;}var sample=rescueFresh(i);
    if !rescueValid(sample)||sample.birth!=frame.counter+1u{return;}
    let destination=rescueInput.values[4u+source];
    if destination==CACHE_NONE||atomicLoad(&rescueInput.offers[destination])!=0u{return;}
    // Late admission can change the point hash. Geometric lookup reads the
    // frozen, committed cell payloads directly and needs no hash/owner mapping.
    giNodesReady=false;giDiscardCandidates=true;counter=frame.counter;layer=i/(viewport.x*viewport.y*${s.gi.samplesPerBounce}u);
    let pixel=vec2u((i/${s.gi.samplesPerBounce}u)%viewport.x,((i/${s.gi.samplesPerBounce}u)/viewport.x)%viewport.y);
    rng_state=seed^sampleHash(i);let info=giSurface(sample);var hit:BVHIntersectionResult;
    let value=traceGIFromSurface(&hit,info,pixel,i);atomicAdd(&cacheGI.metrics[2],1u);
    if all(abs(value)<vec3f(3.402823e38)){
      var estimate=value;let prior=giRetainedPrior(sample,false);
      if prior.found{let initial=max(prior.radiance,info.surface.emission);estimate=initial+giAlpha(1u,giParameters.gain,giParameters.offset,giParameters.exponent)*(value-initial);}
      sample.contribution=estimate;rescueWriteFresh(i,sample);
    }else{atomicAdd(&cacheGI.metrics[13],1u);}
    atomicAdd(&cacheGI.metrics[0],transportQueries.x);atomicAdd(&cacheGI.metrics[1],transportQueries.y);
  }
  @compute @workgroup_size(64) fn cacheGICountCandidates(@builtin(global_invocation_id) id:vec3u){
    let i=rescueInvocation(id);if i>=min(${r.queueSlots}u,atomicLoad(&cacheGI.metrics[15])){return;}
    let source=CACHE_SOURCE_COUNT+${r.primaryFresh}u+i;if cacheBirth(source,true)==0u{return;}
    if atomicLoad(&rescueInput.owners[source])==1u{atomicAdd(&cacheGI.metrics[8],1u);}else{atomicAdd(&cacheGI.metrics[9],1u);}
  }
  @compute @workgroup_size(64) fn cacheGIResolve(@builtin(global_invocation_id) id:vec3u){let slot=giWorkSlot(id);if slot==CACHE_NONE{return;}var sample=giRaw(slot);sample.gi.owner=giFind(sample)+1u;if giPrimary(sample)&&sample.gi.lastUpdate==0u{sample.gi.lastUpdate=frame.counter+1u;}giStore(slot,sample);}
  @compute @workgroup_size(64) fn cacheGIInitialize(@builtin(global_invocation_id) id:vec3u){
    giNodesReady=true;giInitializing=true;counter=frame.counter;let slot=giWorkSlot(id);if slot==CACHE_NONE||currentNodeSlot(slot)!=slot{return;}
    var sample=giLoad(slot);if sample.gi.lastUpdate!=0u||giParameters.paused!=0u||frame.retainedOnly!=0u||!giSlotRenders(slot){return;}
    rng_state=seed^sampleHash(slot);layer=cacheInfo(slot/SAMPLE_CAPACITY).w;beginSampling(giPixel(slot),layer,${SamplingPass.GIInitialization}u,slot);
    let info=giSurface(sample);var hit:BVHIntersectionResult;let value=tracePathFromSurface(&hit,info);atomicAdd(&cacheGI.metrics[2],1u);
    if all(abs(value)<vec3f(3.402823e38)){sample.contribution=value;sample.gi.lastUpdate=frame.counter+1u;giStore(slot,sample);}else{atomicAdd(&cacheGI.metrics[13],1u);}
  }
  @compute @workgroup_size(64) fn cacheGIWalk(@builtin(global_invocation_id) id:vec3u){
    giNodesReady=true;counter=frame.counter;let root=giWorkSlot(id);if root==CACHE_NONE||currentNodeSlot(root)!=root||!giValid(root)||giParameters.paused!=0u||frame.retainedOnly!=0u||!giSlotRenders(root){return;}
    layer=cacheInfo(root/SAMPLE_CAPACITY).w;rng_state=seed^sampleHash(root)^sampleHash(frame.counter);let pixel=giPixel(root);beginSampling(pixel,layer,${SamplingPass.GIWalk}u,root);
    var slots:array<u32,${walk}>;var path:array<u32,${walk}>;var initial:array<vec3f,${walk}>;var local:array<vec3f,${walk}>;var observed:array<vec3f,${walk}>;var steps:array<f32,${walk}>;var surfaces:array<Surface,${walk}>;var sampled:array<bool,${walk}>;
    var unique=1u;var length=1u;slots[0]=root;
    for(var edge=1u;edge<min(giParameters.walkDepth,${walk}u);edge++){
      let source=slots[path[edge-1u]];var next=CACHE_NONE;if random_1()<giParameters.layerProbability{next=giConnection(source);}
      if next==CACHE_NONE{let sample=giLoad(source);let info=giSurface(sample);let direction=sampleBSDF(info.surface,-info.ray.dir);let ray=Ray(offsetRay(sample.position,info.geometric),direction.direction);let hit=scene(ray,Interval(min_dist,f32max));let lookup=giLookupResult(hit,ray);if lookup.slot!=CACHE_NONE&&giVisible(source,lookup.slot){next=lookup.slot;}}
      if next==CACHE_NONE{break;}${neighbors ? 'if edge==1u{atomicStore(&cacheGI.values[giAccumWord(giPhysical(source),4)],giPointHash(giGeometry(next)));}' : ''}var found=unique;for(var i=0u;i<unique;i++){if slots[i]==next{found=i;break;}}if found==unique{slots[unique]=next;unique++;}path[edge]=found;length++;
    }
    let probability=min(1.,giParameters.references/f32(unique));
    for(var k=0u;k<unique;k++){
      let sample=giLoad(slots[k]);let info=giSurface(sample);surfaces[k]=info.surface;initial[k]=sample.contribution-info.surface.emission;local[k]=initial[k];observed[k]=initial[k];steps[k]=giAlpha(sample.gi.updates,giParameters.gain,giParameters.offset,giParameters.exponent);
      if random_1()<probability&&giSlotRenders(slots[k]){var hit:BVHIntersectionResult;let value=traceGIFromSurface(&hit,info,giPixel(slots[k]),slots[k]+k)-info.surface.emission;atomicAdd(&cacheGI.metrics[2],1u);if all(abs(value)<vec3f(3.402823e38)){sampled[k]=true;${s.gi.progressive ? 'observed[k]=value;' : 'observed[k]+=(value-initial[k])/probability;'}}else{atomicAdd(&cacheGI.metrics[13],1u);}}
    }
    ${
      s.gi.progressive
        ? `for(var k=0u;k<unique;k++){if sampled[k]{local[k]+=steps[k]*(observed[k]-local[k]);giPublish(slots[k],local[k]-initial[k]);}}`
        : `
    if length==1u{local[0]+=steps[0]*(observed[0]-local[0]);}else{for(var edge=length-1u;edge>0u;edge--){let i=path[edge-1u];let j=path[edge];if i==j{continue;}let direction=normalize(giLoad(slots[j]).position-giLoad(slots[i]).position);let geometry=max(0.,dot(surfaces[i].normal,direction))*max(0.,dot(surfaces[j].normal,-direction))*giParameters.coupling;let a=clamp(surfaces[i].base,vec3f(0),vec3f(.99))*geometry;let c=clamp(surfaces[j].base,vec3f(0),vec3f(.99))*geometry;let correction=giPairCorrection(a,c,observed[i]-local[i],observed[j]-local[j]);var safety=1.;if correction.accelerated!=0u{safety=1.-sqrt(max((a*c).x,max((a*c).y,(a*c).z)));}else{atomicAdd(&cacheGI.metrics[10],1u);}local[i]+=steps[i]*safety*correction.first;local[j]+=steps[j]*safety*correction.second;atomicAdd(&cacheGI.metrics[3],1u);}}for(var k=0u;k<unique;k++){giPublish(slots[k],local[k]-initial[k]);}`
    }
    atomicAdd(&cacheGI.metrics[0],transportQueries.x);atomicAdd(&cacheGI.metrics[1],transportQueries.y);
  }
  @compute @workgroup_size(64) fn cacheGIUpdate(@builtin(global_invocation_id) id:vec3u){
    giNodesReady=true;let slot=giWorkSlot(id);if slot==CACHE_NONE||currentNodeSlot(slot)!=slot{return;}let at=giPhysical(slot);let count=atomicLoad(&cacheGI.values[giAccumWord(at,3)]);var sample=giLoad(slot);
    if count>0u&&atomicLoad(&cacheGI.values[giAccumWord(at,7)])==0u{let delta=vec3f(bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(at,0)])),bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(at,1)])),bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(at,2)])))/f32(count);let value=sample.contribution+delta;if all(abs(value)<vec3f(3.402823e38)){sample.contribution=value;sample.gi.updates++;sample.gi.lastUpdate=frame.counter+1u;}else{atomicAdd(&cacheGI.metrics[13],1u);}}
    ${neighbors ? `let connection=atomicLoad(&cacheGI.values[giAccumWord(at,4)]);if connection!=0u{sample.giConnections[frame.counter%${neighbors}u]=connection;}` : ''}
    if any(sample.contribution<vec3f(-1e-6)){atomicAdd(&cacheGI.metrics[14],1u);}giStore(slot,sample);
  }
  @compute @workgroup_size(64) fn cacheGICommit(@builtin(global_invocation_id) id:vec3u){
    giNodesReady=true;let slot=giWorkSlot(id);if slot==CACHE_NONE||currentNodeSlot(slot)==slot{return;}var sample=giRaw(slot);let node=giLoad(slot);sample.contribution=node.contribution;sample.gi.updates=node.gi.updates;sample.gi.lastUpdate=node.gi.lastUpdate;
    ${neighbors ? `sample.giConnections=node.giConnections;` : ''}giStore(slot,sample);
  }
  @compute @workgroup_size(64) fn cacheGIFinish(@builtin(global_invocation_id) id:vec3u){let slot=giWorkSlot(id);if slot==CACHE_NONE{return;}var sample=giRaw(slot);sample.gi.owner=0u;giStore(slot,sample);}
  `;
}
