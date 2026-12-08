import { sparseRecordFields } from '../sparseHistory';

/** Jobs may use a tagged stable handle; spatial queries may use a cell slot.
 * The address tag is temporary shader state, not a stored point identity. */
export function stableCacheGIAddress(words: number) {
  const fields = sparseRecordFields(words);
  return `
  fn giPhysical(slot:u32)->u32{if (slot&0x80000000u)!=0u{return slot&0x7fffffffu;}return cacheCurrentPointHandle(slot)-1u;}
  fn giRaw(slot:u32)->HistorySample{
    let point=giPhysical(slot);var words:array<u32,${words}>;
    if point<pointPool.capacity{for(var k=0u;k<${words}u;k++){words[k]=atomicLoad(&pointPool.values[point*${words}u+k]);}}
    return auxSparseDecode(words);
  }
  fn giGeometry(slot:u32)->HistorySample{return giRaw(slot);}
  fn giSetFlags(slot:u32,flags:u32){let point=giPhysical(slot);if point<pointPool.capacity{atomicStore(&pointPool.values[point*${words}u+${fields.flags}u],flags);}}
  fn giStore(slot:u32,sample:HistorySample){let point=giPhysical(slot);if point>=pointPool.capacity{return;}let words=auxSparseEncode(sample);
    for(var k=4u;k<${words}u;k++){if k>=7u&&k<${9 + Number(fields.priority)}u{continue;}atomicStore(&pointPool.values[point*${words}u+k],words[k]);}
  }
  fn giFind(sample:HistorySample)->u32{let slot=cacheFindExact(sample);if slot==CACHE_NONE{return CACHE_NONE;}return giPhysical(slot)|0x80000000u;}
  fn giWorkSize()->u32{return pointPool.capacity;}
  fn giAccumWord(physical:u32,component:u32)->u32{return physical*5u+select(component,4u,component==7u);}
  fn currentNodeSlot(slot:u32)->u32{return slot;}
  fn giLoad(slot:u32)->HistorySample{return giRaw(slot);}
  fn giValid(slot:u32)->bool{let point=giPhysical(slot);if !pointPoolReferenced(point){return false;}let sample=giRaw(slot);return sample.birth!=0u&&sample.objectIdx!=MISS_OBJECT&&all(abs(sample.contribution)<vec3f(3.402823e38))&&sample.gi.lastUpdate!=0u;}
  `;
}
/** New observations of one exact point are pooled before its first update. */
export const stableCacheGISeeds = /*wgsl*/ `
  @compute @workgroup_size(64) fn cacheGIFinishSeeds(@builtin(global_invocation_id) id:vec3u){
    let slot=giWorkSlot(id);if slot==CACHE_NONE{return;}var sample=giLoad(slot);
    if sample.birth!=frame.counter+1u||sample.gi.lastUpdate!=0u{return;}
    let point=giPhysical(slot);let extra=atomicLoad(&cacheGI.values[giAccumWord(point,3u)]);
    if extra>0u&&atomicLoad(&cacheGI.values[giAccumWord(point,4u)])==0u{
      let sum=vec3f(bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(point,0u)])),bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(point,1u)])),bitcast<f32>(atomicLoad(&cacheGI.values[giAccumWord(point,2u)])));
      sample.contribution=(sample.contribution*f32(sample.gi.updates)+sum)/f32(sample.gi.updates+extra);
    }
    sample.gi.updates=1u;sample.gi.lastUpdate=frame.counter+1u;giStore(slot,sample);
  }
  `;
