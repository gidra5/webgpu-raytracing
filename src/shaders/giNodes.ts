import type { RendererSettings } from '../store';
import { multiviewActive } from '../multiview/resources';

/** Exact oriented-surface keys select one owner among the frame's camera references.
 * Previous-frame geometry stays immutable until every retained node is remapped.
 */
export default (
  settings: RendererSettings,
  neighbors: boolean,
  multiview = multiviewActive(settings)
) => {
  const stride = Math.max(1, settings.gi.cacheSize);
  return /* wgsl */ `
  const GI_HASH_SIZE=HISTORY_PIXELS*SAMPLE_CAPACITY*2u+1u;
  fn giSamePoint(a:HistorySample,b:HistorySample)->bool {
    return a.objectIdx==b.objectIdx&&a.faceIdx==b.faceIdx&&a.frontFace==b.frontFace&&all(a.position==b.position);
  }
  fn giHashWord(h:u32,word:u32)->u32 {
    var x=word; x=(x^(x>>16u))*2246822519u;x=(x^(x>>13u))*3266489917u;
    return (h^(x^(x>>16u)))*16777619u;
  }
  fn giPointHash(s:HistorySample)->u32 {
    // Numeric equality treats signed zero alike; the hash must do the same.
    let p=select(bitcast<vec3u>(s.position),vec3u(0),s.position==vec3f(0));
    var h=giHashWord(2166136261u,p.x);h=giHashWord(h,p.y);h=giHashWord(h,p.z);
    h=giHashWord(h,s.objectIdx);h=giHashWord(h,s.faceIdx);return giHashWord(h,s.frontFace);
  }
  fn giFindCurrent(s:HistorySample)->u32 {
    var cell=giPointHash(s)%GI_HASH_SIZE;
    for(var probe=0u;probe<GI_HASH_SIZE;probe++) {
      let entry=atomicLoad(&currentHistory.nodeHash[cell]);if entry==0u{return 0xffffffffu;}
      if giSamePoint(s,loadCurrentGeometry(entry-1u)){return entry-1u;}
      cell=(cell+1u)%GI_HASH_SIZE;
    }return 0xffffffffu;
  }
  fn giFindPrevious(s:HistorySample)->u32 {
    ${
      multiview
        ? 'let archived=mvFind(s,false);return select(0xffffffffu,archived|MV_FLAG,archived!=MV_NONE);'
        : `
    if frame.counter==0u{return 0xffffffffu;}
    var cell=giPointHash(s)%GI_HASH_SIZE;
    for(var probe=0u;probe<GI_HASH_SIZE;probe++) {
      let entry=atomicLoad(&previousHistory.nodeHash[cell]);if entry==0u{return 0xffffffffu;}
      if giSamePoint(s,loadPreviousGeometry(entry-1u)){return entry-1u;}
      cell=(cell+1u)%GI_HASH_SIZE;
    }return 0xffffffffu;`
    }
  }
  fn giInvocationSlot(id:vec3u)->u32 {
    let pixel=id.xy+frame.offset;if any(pixel>=viewport){return 0xffffffffu;}
    return (pixel.x+pixel.y*viewport.x+(id.z/SAMPLE_CAPACITY)*viewport.x*viewport.y)*SAMPLE_CAPACITY+id.z%SAMPLE_CAPACITY;
  }
  @compute @workgroup_size(16,16)
  fn giIndexNodes(@builtin(global_invocation_id) id:vec3u) {
    let slot=giInvocationSlot(id);if slot==0xffffffffu||currentSampleBirth(slot)==0u{return;}
    let s=loadCurrentGeometry(slot);if s.objectIdx==MISS_OBJECT{return;}
    var cell=giPointHash(s)%GI_HASH_SIZE;
    for(var probe=0u;probe<GI_HASH_SIZE;probe++) {
      loop {
        let insertion=atomicCompareExchangeWeak(&currentHistory.nodeHash[cell],0u,slot+1u);
        if insertion.exchanged{return;}
        if insertion.old_value==0u{continue;}
        if giSamePoint(s,loadCurrentGeometry(insertion.old_value-1u)) {
          atomicMin(&currentHistory.nodeHash[cell],slot+1u);return;
        }break;
      }
      cell=(cell+1u)%GI_HASH_SIZE;
    }
  }
  @compute @workgroup_size(16,16)
  fn giResolveNodes(@builtin(global_invocation_id) id:vec3u) {
    let slot=giInvocationSlot(id);if slot==0xffffffffu||currentSampleBirth(slot)==0u{return;}
    let s=loadCurrentGeometry(slot);
    if s.objectIdx==MISS_OBJECT{currentHistory.states[slot].owner=slot+1u;return;}
    let owner=giFindCurrent(s);currentHistory.states[slot].owner=owner+1u;
    let previous=giFindPrevious(s);
    if previous!=0xffffffffu {
      if slot==owner {
        storeCurrentRadiance(owner,loadPreviousRadiance(previous));
        let old=${multiview ? 'mvState(previous&MV_MASK)' : 'previousHistory.states[previousNodeSlot(previous)]'};
        currentHistory.states[owner].updates=old.updates;
        currentHistory.states[owner].lastUpdate=old.lastUpdate;
        ${neighbors && !multiview ? `previousHistory.giRemap[previous]=owner+1u;` : ''}
      }
    }else{
      // Initial finite-depth seeds initialize a new node only. Feeding them
      // repeatedly into an evolved progressive node would erase cached bounces.
      let count=max(1u,atomicLoad(&currentHistory.giAccum[slot].values[5]));
      let value=loadRawCurrentRadiance(slot)*f32(count);
      giAtomicAdd(owner,0u,value.x);giAtomicAdd(owner,1u,value.y);giAtomicAdd(owner,2u,value.z);
      atomicAdd(&currentHistory.giAccum[owner].values[3],count);
      if slot==owner{currentHistory.states[owner].updates=0u;}
    }
    ${
      neighbors
        ? `
    if slot==owner {
      for(var n=0u;n<${stride}u;n++) {
        var entry=GINeighbor(0u,0u);
        if previous!=0xffffffffu${multiview ? '' : '&&frame.inheritNeighbors!=0u'}{entry=${multiview ? 'mvNeighbor(previous,n)' : `previousHistory.giNeighbors[previous*${stride}u+n]`};}
        currentHistory.giNeighbors[owner*${stride}u+n]=entry;
      }
    }`
        : ''
    }
  }
  @compute @workgroup_size(16,16)
  fn giInitializeNodes(@builtin(global_invocation_id) id:vec3u) {
    giNodesReady=true;
    let slot=giInvocationSlot(id);if slot==0xffffffffu||currentSampleBirth(slot)==0u||currentNodeSlot(slot)!=slot{return;}
    let count=atomicLoad(&currentHistory.giAccum[slot].values[3]);
    if count>0u {
      let value=vec3f(bitcast<f32>(atomicLoad(&currentHistory.giAccum[slot].values[0])),bitcast<f32>(atomicLoad(&currentHistory.giAccum[slot].values[1])),bitcast<f32>(atomicLoad(&currentHistory.giAccum[slot].values[2])))/f32(count);
      if atomicLoad(&currentHistory.giAccum[slot].values[7])==0u&&all(abs(value)<vec3f(3.402823e38)){storeCurrentRadiance(slot,value);}
      currentHistory.states[slot].lastUpdate=frame.counter+1u;
    }
    for(var k=0u;k<4u;k++){atomicStore(&currentHistory.giAccum[slot].values[k],0u);}
    atomicStore(&currentHistory.giAccum[slot].values[7],0u);
  }
  @compute @workgroup_size(16,16)
  fn giUpdateNodes(@builtin(global_invocation_id) id:vec3u) {
    giNodesReady=true;
    let slot=giInvocationSlot(id);if slot==0xffffffffu||currentSampleBirth(slot)==0u||currentNodeSlot(slot)!=slot{return;}
    let contributors=atomicLoad(&currentHistory.giAccum[slot].values[3]);
    if contributors>0u&&atomicLoad(&currentHistory.giAccum[slot].values[7])==0u {
      let delta=vec3f(bitcast<f32>(atomicLoad(&currentHistory.giAccum[slot].values[0])),bitcast<f32>(atomicLoad(&currentHistory.giAccum[slot].values[1])),bitcast<f32>(atomicLoad(&currentHistory.giAccum[slot].values[2])))/f32(contributors);
      let next=loadRawCurrentRadiance(slot)+delta;
      if all(abs(next)<vec3f(3.402823e38)) {
        storeCurrentRadiance(slot,next);currentHistory.states[slot].updates++;currentHistory.states[slot].lastUpdate=frame.counter+1u;
      }else{atomicAdd(&currentHistory.giMetrics[13],1u);}
    }
    if any(loadRawCurrentRadiance(slot)<vec3f(-1e-6)){atomicAdd(&currentHistory.giMetrics[14],1u);}
    ${
      neighbors
        ? `
    let neighbor=atomicLoad(&currentHistory.giAccum[slot].values[4]);
    if neighbor>0u {
      var destination=frame.counter%${settings.gi.cacheSize}u;
      for(var n=0u;n<${settings.gi.cacheSize}u;n++){let e=currentHistory.giNeighbors[slot*${stride}u+n];if e.valid==0u||e.slot==neighbor-1u{destination=n;break;}}
      currentHistory.giNeighbors[slot*${stride}u+destination]=GINeighbor(neighbor-1u,1u);
    }`
        : ''
    }
  }
  `;
};
