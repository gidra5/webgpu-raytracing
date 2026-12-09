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
    if point<pointPool.capacity{for(var k=0u;k<${words}u;k++){words[k]=pointPool.values[point*${words}u+k];}}
    return auxSparseDecode(words);
  }
  fn giGeometry(slot:u32)->HistorySample{return giRaw(slot);}
  fn giSetFlags(slot:u32,flags:u32){let point=giPhysical(slot);if point<pointPool.capacity{pointPool.values[point*${words}u+${fields.flags}u]=flags;}}
  fn giStore(slot:u32,sample:HistorySample){let point=giPhysical(slot);if point>=pointPool.capacity{return;}let words=auxSparseEncode(sample);
    for(var k=4u;k<${words}u;k++){if k>=7u&&k<${9 + Number(fields.priority)}u{continue;}pointPool.values[point*${words}u+k]=words[k];}
  }
  fn giFind(sample:HistorySample)->u32{let slot=cacheFindExact(sample);if slot==CACHE_NONE{return CACHE_NONE;}return giPhysical(slot)|0x80000000u;}
  fn giWorkSize()->u32{return pointPool.capacity;}
  fn giAccumWord(physical:u32,component:u32)->u32{return physical*5u+select(component,4u,component==7u);}
  fn currentNodeSlot(slot:u32)->u32{return slot;}
  fn giLoad(slot:u32)->HistorySample{return giRaw(slot);}
  ${stableCacheGIObservation}
  fn giValid(slot:u32)->bool{let point=giPhysical(slot);return pointPoolReferenced(point)&&giSampleValid(giRaw(point|0x80000000u));}
  // A spatial search rejects most records. Read identity and position before
  // touching the field estimate; neither a different surface nor a farther
  // compatible point can replace the current nearest valid result.
  struct GIProbe{slot:u32,metric:f32,radiance:vec3f,reason:u32,position:vec3f}
  fn giProbeHandle(handle:u32,point:HistorySample,limit:f32,squared:bool,maxBirth:u32,minUpdates:u32,maxUpdate:u32)->GIProbe{
    var result=GIProbe(CACHE_NONE,limit,vec3f(0),2u,vec3f(0));
    if handle==0u{return result;}let at=handle-1u;if !pointPoolReferenced(at)||pointPoolReconstructed(at){return result;}
    let base=at*${words}u;let identity=pointPool.values[base+7u];
    if identity==MISS_OBJECT||(identity&0x7fffffffu)!=point.objectIdx||pointPool.values[base+3u]!=point.faceIdx{return result;}
    if (identity>>31u)!=point.frontFace{result.reason=3u;return result;}
    let position=bitcast<vec3f>(vec3u(pointPool.values[base],pointPool.values[base+1u],pointPool.values[base+2u]));
    let delta=position-point.position;var metric=dot(delta,delta);if !squared{metric=sqrt(metric);}
    if !(metric<=limit){return result;}
    let birth=pointPool.values[base+8u];let updated=pointPool.values[base+${fields.state + 1}u];
    if birth==0u||birth>maxBirth||updated==0u||updated>maxUpdate{return result;}
    ${fields.gi ? `if minUpdates>0u&&pointPool.values[base+${fields.state}u]<minUpdates{return result;}` : ''}
    let radiance=bitcast<vec3f>(vec3u(pointPool.values[base+4u],pointPool.values[base+5u],pointPool.values[base+6u]));
    if !all(abs(radiance)<vec3f(3.402823e38)){return result;}
    return GIProbe(at|0x80000000u,metric,radiance,0u,position);
  }
  // Target priority does not need position, triangle, weight or priority.
  // rayRefinementSlot has already checked that the stable point is live.
  fn giRefinementSample(slot:u32)->HistorySample{
    var sample:HistorySample;let point=giPhysical(slot);if point>=pointPool.capacity{return sample;}
    let base=point*${words}u;let identity=pointPool.values[base+7u];
    sample.objectIdx=select(identity&0x7fffffffu,MISS_OBJECT,identity==MISS_OBJECT);
    sample.birth=pointPool.values[base+8u];
    sample.contribution=bitcast<vec3f>(vec3u(pointPool.values[base+4u],pointPool.values[base+5u],pointPool.values[base+6u]));
    ${fields.gi ? `sample.gi=GIState(pointPool.values[base+${fields.state}u],pointPool.values[base+${fields.state + 1}u],0u,pointPool.values[base+${fields.flags}u]);sample.giError=bitcast<f32>(pointPool.values[base+${fields.error}u]);` : ''}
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
    // Almost every point is already established. Reject it using just its
    // birth word, without loading geometry, radiance or the reference mark.
    if pointPool.values[base+8u]!=frame.counter+1u{return;}
    if pointPool.values[base+${fields.state + 1}u]!=0u||!pointPoolReferenced(point)||pointPoolReconstructed(point){return;}
    let extra=atomicLoad(&cacheGI.values[giAccumWord(point,3u)]);
    if extra>0u&&atomicLoad(&cacheGI.values[giAccumWord(point,4u)])==0u{
      let sum=vec3f(bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(point,0u)])),bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(point,1u)])),bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(point,2u)])));
      let initial=bitcast<vec3f>(vec3u(pointPool.values[base+4u],pointPool.values[base+5u],pointPool.values[base+6u]));
      let updates=pointPool.values[base+${fields.state}u];
      let value=(initial*f32(updates)+sum)/f32(updates+extra);
      for(var c=0u;c<3u;c++){pointPool.values[base+4u+c]=bitcast<u32>(value[c]);}
    }
    pointPool.values[base+${fields.state}u]=1u;
    pointPool.values[base+${fields.state + 1}u]=frame.counter+1u;
  }
  `;
}

/** Corrections never change a point's geometry, identity or visibility flags. */
export function stableCacheGIUpdate(words: number, layerPairs = false) {
  const fields = sparseRecordFields(words);
  return /*wgsl*/ `
  @compute @workgroup_size(64) fn cacheGIUpdate(@builtin(global_invocation_id) id:vec3u){
    let point=rescueInvocation(id);if point>=pointPool.capacity{return;}
    // The dense correction count is enough to skip unchanged points. In the
    // common zero-correction case, do not even touch the point record or marks.
    let pending=atomicLoad(&cacheGI.values[giAccumWord(point,3u)]);
    if pending==0u||atomicLoad(&cacheGI.values[giAccumWord(point,7u)])!=0u{return;}
    let count=${layerPairs ? 'pending&0x3fffffffu' : 'pending'};
    if !pointPoolReferenced(point){return;}let base=point*${words}u;
    if pointPool.values[base+${fields.state + 1}u]==0u{return;}
    let updates=pointPool.values[base+${fields.state}u];
    ${layerPairs ? 'if updates==0u&&count==0u{return;}' : ''}
    let initial=bitcast<vec3f>(vec3u(pointPool.values[base+4u],pointPool.values[base+5u],pointPool.values[base+6u]));
    let delta=vec3f(bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(point,0u)])),bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(point,1u)])),bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(point,2u)])))/f32(${layerPairs ? 'max(count,1u)' : 'count'});
    var value=delta;if updates>0u{value=initial+delta;}if !all(abs(value)<vec3f(3.402823e38)){return;}
    let alpha=giAlpha(updates,giParameters.gain,giParameters.offset,giParameters.exponent);
    let error=giResidualError(initial,delta/max(alpha,1e-8));
    let previousError=bitcast<f32>(pointPool.values[base+${fields.error}u]);
    ${layerPairs ? 'if count>0u{' : ''}pointPool.values[base+${fields.error}u]=bitcast<u32>(mix(previousError,error,giParameters.errorRate));${layerPairs ? '}' : ''}
    for(var c=0u;c<3u;c++){pointPool.values[base+4u+c]=bitcast<u32>(value[c]);}
    pointPool.values[base+${fields.state}u]=updates+${layerPairs ? 'u32(count>0u)' : '1u'};
    pointPool.values[base+${fields.state + 1}u]=frame.counter+1u;
    ${fields.derivatives ? `if updates==0u{for(var k=${fields.gradient}u;k<${words}u;k++){pointPool.values[base+k]=0u;}}` : ''}
    ${layerPairs ? 'if count>0u{' : ''}pointPoolSetReconstructed(point,false);${layerPairs ? '}' : ''}
  }
  `;
}
