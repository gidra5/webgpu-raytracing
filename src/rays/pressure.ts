import { sparseRecordFields } from '../sparseHistory';

/** Bounded pool eviction uses the existing camera-deficit pyramid, one spare
 * release counter and the now-idle migration dispatch arguments. */
export function rayPressureWGSL(
  words: number,
  capacity: number,
  samples: number,
  singleDisplay = false
) {
  const f = sparseRecordFields(words);
  return /*wgsl*/ `
fn patchSameReceiver(a:HistorySample,b:HistorySample)->bool{
  return patchSurface(a,b)&&all(a.position==b.position)&&all(a.directionOutgoing==b.directionOutgoing);
}
@compute @workgroup_size(64) fn rayPreparePressure(@builtin(global_invocation_id) id:vec3u){
  if rescueInvocation(id)!=0u{return;}
  let available=atomicLoad(&pointPool.freeCount)+pointPool.capacity-min(pointPool.capacity,atomicLoad(&pointPool.highWater));
  let wanted=u32(min(f32(min(${capacity}u,pressureBudget.x)),ceil(rayCoverageTotal())));
  // With a full pool, refining a live receiver preserves its accumulated
  // lighting and needs no new record. Reserve before evicting donors.
  let shortfall=wanted-min(wanted,available);
  let planned=select(0u,shortfall-(shortfall+7u)/8u,rayRefinementTotal()>0.);
  rayPriorities.control.plannedRefinements=planned;
  let release=shortfall-planned;
  atomicStore(&rayPriorities.control.pressureRemaining,release);
  let groups=(CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS+63u)/64u;
  rescueInput.transientControl[0]=select(0u,min(groups,256u),release>0u);
  rescueInput.transientControl[1]=select(1u,(groups+255u)/256u,release>0u);
  rescueInput.transientControl[2]=1u;
}
// Rank pressure candidates using the compact query header and current raster.
// The second word is the pixel whose estimated coverage this point protects.
// No dependence on the previous frame's classification or on path radiance.
fn rayPressureCandidate(slot:u32,handle:u32)->vec2u{
  if handle==0u{return vec2u(CACHE_NONE);}
  let sample=cacheQuerySample(slot);
  let p=projectHistorySample(sample);
  if !(p.z>0.&&all(p.xy>=vec2f(0))&&all(p.xy<viewportf)){return vec2u(0u,CACHE_NONE);}
  let xy=vec2u(p.xy);
  let peel=${singleDisplay ? 'displayPeel(xy)' : '0u'};
  if peel==CACHE_NONE{return vec2u(0u,CACHE_NONE);}
  let surface=primaryRasterSurface(xy,peel);
  let matches=surface.object==sample.objectIdx&&surface.face==sample.faceIdx;
  let same=directionalSameView(sample);
  let weak=slot>=CACHE_PRIMARY_CELLS*SAMPLE_CAPACITY||peel!=0u;
  if !matches{return vec2u(select(1u,0u,weak),CACHE_NONE);}
  if !same&&bitcast<f32>(pointPoolRecordWord(handle-1u,${f.direction + 3}u))<0.{return vec2u(0u,CACHE_NONE);}
  return vec2u(select(3u,2u,weak||!same),xy.x+u32(viewportf.x)*xy.y);
}
// This census runs only on pool pressure. The ordinary presentation pass
// clears and repopulates inverse with exact results after admission.
@compute @workgroup_size(64) fn rayCountPressure(@builtin(global_invocation_id) id:vec3u){
  // rayPreparePressure already dispatches zero groups when no release is
  // needed. Avoid millions of reads of one atomic counter on sparse grids.
  let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS{return;}
  let count=cacheCount(cell);if count==0u{return;}let base=cacheBase(cell);
  for(var k=0u;k<count;k++){
    let candidate=rayPressureCandidate(base+k,cachePointHandle(base+k,true));
    if candidate.y!=CACHE_NONE{atomicAdd(&rescueInput.inverse[candidate.y],1u);}
  }
}
@compute @workgroup_size(64) fn rayReleasePressure(@builtin(global_invocation_id) id:vec3u){
  rayReleaseCell(rescueInvocation(id),false);
}
@compute @workgroup_size(64) fn rayReleaseSurplus(@builtin(global_invocation_id) id:vec3u){
  rayReleaseCell(rescueInvocation(id),true);
}
fn rayReleaseCell(cell:u32,surplus:bool){
  if cell>=CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS{return;}
  let count=cacheCount(cell);if count==0u{return;}
  if atomicLoad(&rayPriorities.control.pressureRemaining)==0u{return;}
  let base=cacheBase(cell);var slot=CACHE_NONE;var worst:HistorySample;var rank=CACHE_NONE;
  for(var k=0u;k<count;k++){
    let handle=cachePointHandle(base+k,true);
    let candidate=rayPressureCandidate(base+k,handle);
    if candidate.x==CACHE_NONE||candidate.x>rank{continue;}
    if candidate.y!=CACHE_NONE{
      if !surplus||atomicLoad(&rescueInput.inverse[candidate.y])<=${samples}u{continue;}
    }
    var key:HistorySample;key.birth=pointPoolRecordWord(handle-1u,8u);${f.priority ? `key.priority=pointPoolRecordWord(handle-1u,9u);` : ''}
    if candidate.x<rank||sampleBefore(worst,key){rank=candidate.x;slot=k;worst=key;}
  }
  if slot==CACHE_NONE{return;}
  let query=cacheQuerySample(base+slot);var slots=0u;var visible=0u;var destination=CACHE_NONE;
  // Remove a complete query group, never one realized branch of a mixture.
  for(var k=0u;k<count;k++){
    if !patchSameReceiver(query,cacheQuerySample(base+k)){continue;}
    let candidate=rayPressureCandidate(base+k,cachePointHandle(base+k,true));
    if candidate.x==CACHE_NONE{return;}slots++;
    if candidate.y!=CACHE_NONE{if !surplus{return;}visible++;destination=candidate.y;}
  }
  var remaining=atomicLoad(&rayPriorities.control.pressureRemaining);
  var claimed=0u;
  loop{if remaining==0u{return;}claimed=min(remaining,slots);let claim=atomicCompareExchangeWeak(&rayPriorities.control.pressureRemaining,remaining,remaining-claimed);
    if claim.exchanged{break;}remaining=claim.old_value;
  }
  // A crowded visible pixel can donate surplus points too. Claim its coverage
  // atomically so concurrent cell writers cannot remove its last N records.
  if visible>0u{
    var packed=atomicLoad(&rescueInput.inverse[destination]);
    loop{
      if (packed&0x7fffffffu)<visible+${samples}u{atomicAdd(&rayPriorities.control.pressureRemaining,claimed);return;}
      let next=(packed&0x80000000u)|((packed&0x7fffffffu)-visible);
      let claim=atomicCompareExchangeWeak(&rescueInput.inverse[destination],packed,next);
      if claim.exchanged{break;}packed=claim.old_value;
    }
  }
  for(var k=count;k>0u;k--){
    if !patchSameReceiver(query,cacheQuerySample(base+k-1u)){continue;}
    let handle=cachePointHandle(base+k-1u,true);cacheRemoveSpecular(cell,k-1u);pointPoolRelease(handle-1u);
  }
}
`;
}
