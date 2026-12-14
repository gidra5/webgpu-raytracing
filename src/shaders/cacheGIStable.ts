import { sparseRecordFields } from '../sparseHistory';

/** A prediction is a starting value, not an accumulated observation. Its first
 * real estimate is published absolutely to avoid subtracting a large guess. */
export const stableCacheGIObservation = /*wgsl*/ `
  fn giObservationDelta(previous:HistorySample,estimate:vec3f)->vec3f{
    if previous.gi.updates==0u{return estimate;}
    return giAlpha(previous.gi.updates,giParameters.gain,giParameters.offset,giParameters.exponent)*(estimate-previous.contribution);
  }
`;

/** Jobs may use a tagged stable handle; spatial queries may use a cell slot.
 * The address tag is temporary shader state, not a stored point identity. */
export function stableCacheGIAddress(words: number) {
  const fields = sparseRecordFields(words);
  return `
  fn giPhysical(slot:u32)->u32{if (slot&0x80000000u)!=0u{return slot&0x7fffffffu;}return cacheCurrentPointHandle(slot)-1u;}
  fn giRaw(slot:u32)->HistorySample{
    let point=giPhysical(slot);var words:array<u32,${words}>;
    if point<pointPool.capacity{for(var k=0u;k<${words}u;k++){words[k]=pointPoolLoad(point*${words}u+k);}}
    return auxSparseDecode(words);
  }
  fn giSetFlags(slot:u32,flags:u32){let point=giPhysical(slot);if point<pointPool.capacity{pointPoolStore(point*${words}u+${fields.flags}u,flags);}}
  fn giMatchesDirection(point:HistorySample,index:u32)->bool{
    return cacheExact(point,auxSparseDecode(pointPoolReadRecord(index,${fields.optical || fields.gradient}u)));
  }
  // Only borrow an incident-light estimate from a similar sampled direction.
  fn giCompatibleDirection(point:HistorySample,index:u32)->bool{
    let d=index*${words}u+${fields.direction}u;
    let incoming=bitcast<vec3f>(vec3u(pointPoolLoad(d),pointPoolLoad(d+1u),pointPoolLoad(d+2u)));
    return dot(point.direction,incoming)>=.95;
  }
  fn giFind(sample:HistorySample)->u32{let slot=cacheFindExact(sample);if slot==CACHE_NONE{return CACHE_NONE;}return giPhysical(slot)|0x80000000u;}
  fn giPublishObservation(slot:u32,previous:HistorySample,incoming:vec3f,direct:vec3f){
    let delta=giObservationDelta(previous,incoming);
    var local=direct;
    if previous.gi.updates>0u&&previous.gi.lastUpdate!=0u{
      local=giAlpha(previous.gi.updates,giParameters.gain,giParameters.offset,giParameters.exponent)*(direct-previous.directionDirect);
    }
    if !all(abs(local)<vec3f(f32max))||!all(abs(delta)<vec3f(f32max)){return;}
    for(var c=0u;c<3u;c++){giAtomicAdd(slot,c+4u,local[c]);}
    giPublish(slot,select(incoming,delta,previous.gi.lastUpdate!=0u));
  }
  fn giAccumWord(physical:u32,component:u32)->u32{return physical*8u+component;}
  fn giLoad(slot:u32)->HistorySample{return giRaw(slot);}
  ${stableCacheGIObservation}
  // A spatial search rejects most records. Read identity and position before
  // touching the field estimate; neither a different surface nor a farther
  // compatible point can replace the current nearest valid result.
  struct GIProbe{slot:u32,metric:f32,radiance:vec3f,reason:u32,position:vec3f}
  fn giProbeHandle(handle:u32,point:HistorySample,limit:f32,squared:bool,maxBirth:u32,minUpdates:u32,maxUpdate:u32)->GIProbe{
    var result=GIProbe(CACHE_NONE,limit,vec3f(0),2u,vec3f(0));
    if handle==0u{return result;}let at=handle-1u;if !pointPoolReferenced(at)||pointPoolReconstructed(at){return result;}
    let base=at*${words}u;let identity=pointPoolLoad(base+7u);
    if identity==MISS_OBJECT||(identity&0x7fffffffu)!=point.objectIdx||pointPoolLoad(base+3u)!=point.faceIdx{return result;}
    if (identity>>31u)!=point.frontFace{result.reason=3u;return result;}
    let position=bitcast<vec3f>(vec3u(pointPoolLoad(base),pointPoolLoad(base+1u),pointPoolLoad(base+2u)));
    let delta=position-point.position;var metric=dot(delta,delta);if !squared{metric=sqrt(metric);}
    if !(metric<=limit){return result;}
    let birth=pointPoolLoad(base+8u);let updated=pointPoolLoad(base+${fields.state + 1}u);
    if birth==0u||birth>maxBirth||updated==0u||updated>maxUpdate{return result;}
    ${fields.gi ? `if minUpdates>0u&&pointPoolLoad(base+${fields.state}u)<minUpdates{return result;}` : ''}
    let radiance=bitcast<vec3f>(vec3u(pointPoolLoad(base+4u),pointPoolLoad(base+5u),pointPoolLoad(base+6u)));
    if !all(abs(radiance)<vec3f(3.402823e38)){return result;}
    return GIProbe(at|0x80000000u,metric,radiance,0u,position);
  }
  // Target priority uses position for secondary-plane distance.
  // rayRefinementSlot has already checked that the stable point is live.
  fn giRefinementSample(slot:u32)->HistorySample{
    var sample:HistorySample;let point=giPhysical(slot);if point>=pointPool.capacity{return sample;}
    let base=point*${words}u;let identity=pointPoolLoad(base+7u);
    sample.position=bitcast<vec3f>(vec3u(pointPoolLoad(base),pointPoolLoad(base+1u),pointPoolLoad(base+2u)));sample.faceIdx=pointPoolLoad(base+3u);
    sample.objectIdx=select(identity&0x7fffffffu,MISS_OBJECT,identity==MISS_OBJECT);
    sample.birth=pointPoolLoad(base+8u);
    sample.contribution=bitcast<vec3f>(vec3u(pointPoolLoad(base+4u),pointPoolLoad(base+5u),pointPoolLoad(base+6u)));
    ${fields.gi ? `sample.gi=GIState(pointPoolLoad(base+${fields.state}u),pointPoolLoad(base+${fields.state + 1}u),0u,pointPoolLoad(base+${fields.flags}u));sample.giError=bitcast<f32>(pointPoolLoad(base+${fields.error}u));` : ''}
    return sample;
  }
  `;
}
/** New observations of one exact point are pooled before its first update. */
export function stableCacheGISeeds(words: number, freshCreators = false) {
  const fields = sparseRecordFields(words);
  return /*wgsl*/ `
  @compute @workgroup_size(64) fn cacheGIFinishSeeds(@builtin(global_invocation_id) id:vec3u){
    ${
      freshCreators
        ? `// Only the fresh source that allocated this point owns its first commit.
    // Exact-match aliases carry state1 without a creator handle.
    let fresh=rescueInvocation(id);if fresh>=CACHE_INPUT_COUNT-CACHE_SOURCE_COUNT{return;}
    let metadata=1u+rescueInput.metadata.x+rescueInput.metadata.y+fresh;
    let creator=cacheOwnerPacked(metadata);if (creator&3u)!=1u||creator>>2u==0u{return;}
    let point=(creator>>2u)-1u;if point>=pointPool.capacity{return;}`
        : 'let point=rescueInvocation(id);if point>=pointPool.capacity{return;}'
    }
    let base=point*${words}u;
    ${fields.physical ? `if pointPoolLoad(base+${fields.connection + 14}u)!=0u{return;}` : ''}
    // Almost every point is already established. Reject it using just its
    // birth word, without loading geometry, radiance or the reference mark.
    if pointPoolLoad(base+8u)!=frame.counter+1u{return;}
    if pointPoolLoad(base+${fields.state + 1}u)!=0u||!pointPoolReferenced(point)||pointPoolReconstructed(point){return;}
    let extra=atomicLoad(&cacheGI.values[giAccumWord(point,3u)]);
    if extra>0u&&atomicLoad(&cacheGI.values[giAccumWord(point,7u)])==0u{
      let sum=vec3f(bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(point,0u)])),bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(point,1u)])),bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(point,2u)])));
      let initial=bitcast<vec3f>(vec3u(pointPoolLoad(base+4u),pointPoolLoad(base+5u),pointPoolLoad(base+6u)));
      let updates=pointPoolLoad(base+${fields.state}u);
      let value=(initial*f32(updates)+sum)/f32(updates+extra);
      for(var c=0u;c<3u;c++){
        let at=base+${fields.direction + 4}u+c;let old=bitcast<f32>(pointPoolLoad(at));
        let local=bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(point,4u+c)]));
        pointPoolStore(at,bitcast<u32>((old*f32(updates)+local)/f32(updates+extra)));
      }
      for(var c=0u;c<3u;c++){pointPoolStore(base+4u+c,bitcast<u32>(value[c]));}
    }
    pointPoolStore(base+${fields.state}u,1u);
    pointPoolStore(base+${fields.state + 1}u,frame.counter+1u);
  }
  `;
}

/** Corrections never change a point's geometry, identity or visibility flags. */
export function stableCacheGIUpdate(words: number) {
  const fields = sparseRecordFields(words);
  return /*wgsl*/ `
  @compute @workgroup_size(64) fn cacheGIUpdate(@builtin(global_invocation_id) id:vec3u){
    let point=rescueInvocation(id);if point>=pointPool.capacity{return;}
    // The dense correction count is enough to skip unchanged points. In the
    // common zero-correction case, do not even touch the point record or marks.
    let pending=atomicLoad(&cacheGI.values[giAccumWord(point,3u)]);
    if pending==0u||atomicLoad(&cacheGI.values[giAccumWord(point,7u)])!=0u{return;}
    let count=pending;
    if !pointPoolReferenced(point){return;}let base=point*${words}u;
    if pointPoolLoad(base+${fields.state + 1}u)==0u{return;}
    let updates=pointPoolLoad(base+${fields.state}u);
    let initial=bitcast<vec3f>(vec3u(pointPoolLoad(base+4u),pointPoolLoad(base+5u),pointPoolLoad(base+6u)));
    let delta=vec3f(bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(point,0u)])),bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(point,1u)])),bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(point,2u)])))/f32(count);
    var value=delta;if updates>0u{value=initial+delta;}if !all(abs(value)<vec3f(3.402823e38)){return;}
    let alpha=giAlpha(updates,giParameters.gain,giParameters.offset,giParameters.exponent);
    var oldDirect=vec3f(0);var local=vec3f(0);
    for(var c=0u;c<3u;c++){
      oldDirect[c]=bitcast<f32>(pointPoolLoad(base+${fields.direction + 4}u+c));
      local[c]=bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(point,4u+c)]))/f32(count);
    }
    let direct=select(local,oldDirect+local,updates>0u);
    if !all(abs(direct)<vec3f(f32max)){return;}
    for(var c=0u;c<3u;c++){pointPoolStore(base+${fields.direction + 4}u+c,bitcast<u32>(direct[c]));}
    let error=max(giResidualError(initial,delta/max(alpha,1e-8)),giResidualError(oldDirect,local/max(alpha,1e-8)));
    let previousError=bitcast<f32>(pointPoolLoad(base+${fields.error}u));
    pointPoolStore(base+${fields.error}u,bitcast<u32>(mix(previousError,error,giParameters.errorRate)));
    for(var c=0u;c<3u;c++){pointPoolStore(base+4u+c,bitcast<u32>(value[c]));}
    pointPoolStore(base+${fields.state}u,updates+1u);
    pointPoolStore(base+${fields.state + 1}u,frame.counter+1u);
    ${fields.derivatives ? `if updates==0u{for(var k=${fields.gradient}u;k<${words}u;k++){pointPoolStore(base+k,0u);}}` : ''}
    pointPoolSetReconstructed(point,false);
  }
  `;
}
