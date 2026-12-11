import { sparseRecordFields } from '../sparseHistory';

/** Bounded pool eviction uses the existing camera-deficit pyramid, one spare
 * priority-control word and the now-idle migration dispatch arguments. */
export function rayPressureWGSL(
  words: number,
  capacity: number,
  samples: number
) {
  const f = sparseRecordFields(words);
  return /*wgsl*/ `
@compute @workgroup_size(64) fn rayPreparePressure(@builtin(global_invocation_id) id:vec3u){
  if rescueInvocation(id)!=0u{return;}
  let available=atomicLoad(&pointPool.freeCount)+pointPool.capacity-min(pointPool.capacity,atomicLoad(&pointPool.highWater));
  let wanted=u32(min(f32(min(${capacity}u,pressureBudget.x)),ceil(rayCoverageTotal())));
  let release=wanted-min(wanted,available);
  atomicStore(&rayPriorities.control.pressureRemaining,release);
  let groups=(CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS+63u)/64u;
  rescueInput.transientControl[0]=select(0u,min(groups,256u),release>0u);
  rescueInput.transientControl[1]=select(1u,(groups+255u)/256u,release>0u);
  rescueInput.transientControl[2]=1u;
}
fn rayPressureProtected(handle:u32)->bool{
  // Classification already checked visibility and directional eligibility.
  let destination=rescueValue(4u+handle);
  if destination!=CACHE_NONE{return (atomicLoad(&rescueInput.inverse[destination])&0x7fffffffu)<=${samples}u;}
  let at=(handle-1u)*${words}u;let state=pointPoolLoad(at+${f.connection + 14}u);
  if state==0u||(state&(CONNECTION_CLOSED|CONNECTION_RESOLVED))!=0u{return false;}
  // A current-view unfinished path is coverage in progress, not an eviction
  // candidate just because it has not produced its first radiance observation.
  var sample:HistorySample;
  sample.position=bitcast<vec3f>(vec3u(pointPoolLoad(at),pointPoolLoad(at+1u),pointPoolLoad(at+2u)));
  sample.directionOutgoing=bitcast<vec3f>(vec3u(pointPoolLoad(at+${f.direction + 8}u),pointPoolLoad(at+${f.direction + 9}u),pointPoolLoad(at+${f.direction + 10}u)));
  if !directionalSameView(sample){return false;}
  let p=projectHistorySample(sample);if p.z<=0.||any(p.xy<vec2f(0))||any(p.xy>=viewportf){return false;}
  let surface=primaryRasterSurface(vec2u(p.xy),0u);
  return surface.face==pointPoolLoad(at+3u)&&surface.object==(pointPoolLoad(at+7u)&0x7fffffffu);
}
@compute @workgroup_size(64) fn rayReleasePressure(@builtin(global_invocation_id) id:vec3u){
  let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS||atomicLoad(&rayPriorities.control.pressureRemaining)==0u{return;}
  let count=cacheCount(cell);let base=cacheBase(cell);var slot=CACHE_NONE;var worst:HistorySample;
  for(var k=0u;k<count;k++){
    let handle=cachePointHandle(base+k,true);if handle==0u||rayPressureProtected(handle){continue;}
    let at=(handle-1u)*${words}u;var key:HistorySample;key.birth=pointPoolLoad(at+8u);${f.priority ? `key.priority=pointPoolLoad(at+${f.priority}u);` : ''}
    if slot==CACHE_NONE||sampleBefore(worst,key){slot=k;worst=key;}
  }
  if slot==CACHE_NONE{return;}
  let query=cacheCurrent(base+slot);var slots=0u;var visible=0u;var destination=CACHE_NONE;
  // Evict a complete radiance-query group. Removing only one realized branch
  // would change the represented reflection/refraction mixture.
  for(var k=0u;k<count;k++){
    if !specularSameQuery(query,cacheCurrent(base+k)){continue;}
    let handle=cachePointHandle(base+k,true);if rayPressureProtected(handle){return;}slots++;
    let pixelDestination=rescueValue(4u+handle);if pixelDestination!=CACHE_NONE{visible++;destination=pixelDestination;}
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
    if !specularSameQuery(query,cacheCurrent(base+k-1u)){continue;}
    let handle=cachePointHandle(base+k-1u,true);cacheRemoveSpecular(cell,k-1u);pointPoolRelease(handle-1u);
  }
}
`;
}
