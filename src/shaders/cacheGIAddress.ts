import { sparseRecordFields } from '../sparseHistory';
import type { SparseHistoryLayout } from '../sparseHistory';

export function cacheGIDescriptors(
  primary: SparseHistoryLayout,
  aux: SparseHistoryLayout,
  capacities: { total: number; primary: number }
) {
  const data = new Uint32Array(12 + aux.planes.length * 4);
  data.set([
    primary.payload - primary.lookup,
    aux.payload - aux.lookup,
    primary.dense,
    aux.dense,
  ]);
  data.set(
    [primary.planes[0].width, primary.planes[0].height, aux.planes.length, 0],
    4
  );
  data.set([capacities.total, capacities.primary, 0, 0], 8);
  aux.planes.forEach((p, i) =>
    data.set([p.first, p.dense, p.width, p.height], 12 + i * 4)
  );
  return data;
}
/** GI accesses sparse payloads repeatedly inside traced walks. Read a compact
 * grid descriptor table instead of expanding every grid's addressing code at
 * each call site. Descriptors are immutable during the frame. Addresses below
 * are relative to each buffer's plain values array, after its atomic directory.
 */
export function cacheGIAddress(words: number, primarySlots: number) {
  const fields = sparseRecordFields(words);
  return /*wgsl*/ `
  fn giPayloadBase(primary:bool)->u32{
    if primary{return cacheGI.payloads.x+(cacheGI.payloads.z+atomicLoad(&currentHistory.allocation[2]))*SAMPLE_CAPACITY;}
    return cacheGI.payloads.y+(cacheGI.payloads.w+atomicLoad(&rescueCurrent.allocation[2]))*SAMPLE_CAPACITY;
  }
  fn giAddress(slot:u32)->vec2u{
    let primary=slot<${primarySlots}u;var cell=slot/SAMPLE_CAPACITY;
    var row=vec4u(0u,0u,cacheGI.dimensions.xy);var payload=cacheGI.payloads.x;var dense=cacheGI.payloads.z;
    if !primary{
      cell=(slot-${primarySlots}u)/SAMPLE_CAPACITY;var lo=0u;var hi=cacheGI.dimensions.z;
      while lo+1u<hi{let mid=(lo+hi)/2u;if cacheGI.planes[mid].x<=cell{lo=mid;}else{hi=mid;}}
      row=cacheGI.planes[lo];payload=cacheGI.payloads.y;dense=cacheGI.payloads.w;
    }
    let area=row.z*row.w;let local=cell-row.x;var record=row.y+local%area;
    if local>=area{
      let directory=cell-row.y-area;var handle=0u;
      if primary{handle=currentHistory.values[directory];}else{handle=rescueCurrent.values[directory];}
      if handle==0u||handle==0xffffffffu{return vec2u(u32(primary),0xffffffffu);}record=dense+handle-1u;
    }
    let index=payload+record*SAMPLE_CAPACITY+slot%SAMPLE_CAPACITY;var point=0u;
    if primary{point=currentHistory.values[index];}else{point=rescueCurrent.values[index];}
    if point==0u{return vec2u(u32(primary),0xffffffffu);}
    return vec2u(u32(primary),giPayloadBase(primary)+(point-1u)*${words}u);
  }
  fn giWord(address:vec2u,word:u32)->u32{
    if address.y==0xffffffffu{return 0u;}if address.x!=0u{return currentHistory.values[address.y+word];}return rescueCurrent.values[address.y+word];
  }
  fn giRaw(slot:u32)->HistorySample{
    let address=giAddress(slot);var words:array<u32,${words}>;
    for(var k=0u;k<${words}u;k++){words[k]=giWord(address,k);}return auxSparseDecode(words);
  }
  fn giGeometry(slot:u32)->HistorySample{
    let address=giAddress(slot);var words:array<u32,${words}>;
    for(var k=0u;k<4u;k++){words[k]=giWord(address,k);}words[7]=giWord(address,7u);return auxSparseDecode(words);
  }
  fn giPhysical(slot:u32)->u32{
    let address=giAddress(slot);if address.y==0xffffffffu{return 0xffffffffu;}
    if address.x!=0u{return (address.y-giPayloadBase(true))/${words}u;}
    return cacheGI.capacities.y+(address.y-giPayloadBase(false))/${words}u;
  }
  // Only radiance/state may change during GI passes. Surface keys stay frozen
  // while hash probes, initialization and ownership resolution run in parallel.
  // Presentation changes only its visibility bits, never the shared field.
  fn giSetFlags(slot:u32,flags:u32){
    let address=giAddress(slot);if address.y==0xffffffffu{return;}
    if address.x!=0u{currentHistory.values[address.y+${fields.flags}u]=flags;}else{rescueCurrent.values[address.y+${fields.flags}u]=flags;}
  }
  fn giStore(slot:u32,sample:HistorySample){
    let address=giAddress(slot);if address.y==0xffffffffu{return;}
    let words=auxSparseEncode(sample);
    for(var k=4u;k<${words}u;k++){
      if k>=7u&&k<${9 + Number(fields.priority)}u{continue;}
      if address.x!=0u{currentHistory.values[address.y+k]=words[k];}else{rescueCurrent.values[address.y+k]=words[k];}
    }
  }
`;
}

/** Dynamic workset bounds keep sparse arena growth out of shader source. */
export const cacheGIWorkset = /*wgsl*/ `
  fn giWorkSize()->u32{return cacheGI.capacities.x;}
  fn giHashCount()->u32{return giWorkSize()*2u+1u;}
  fn giNodeWord(physical:u32)->u32{return giHashCount()+physical;}
  fn giOwnerWord(physical:u32)->u32{return giHashCount()+giWorkSize()+physical;}
  fn giAccumWord(physical:u32,component:u32)->u32{return giHashCount()+giWorkSize()*2u+physical*8u+component;}
`;
