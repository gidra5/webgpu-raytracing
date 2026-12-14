export const removeSpecularSlotWGSL = /*wgsl*/ `
fn cacheRemoveSpecular(cell:u32,slot:u32){
  let base=cacheBase(cell);var n=cacheCounts(cell);let count=n.x+n.y+n.z;
  let retired=cachePointHandle(base+slot,true);if retired!=0u{pointPoolUnmark(retired-1u);}
  for(var k=slot;k+1u<count;k++){cacheReference(cell,k,cachePointHandle(base+k+1u,true));}
  cacheReference(cell,count-1u,0u);
  let group=select(select(2u,1u,slot<n.x+n.y),0u,slot<n.x);n[group]--;cacheSetCounts(cell,n);
}
`;
/** Single cell-writer operations. No point payloads or queues are added. */
export const specularAdmissionWGSL = /*wgsl*/ `
fn specularUpdateMatches(update:HistorySample,previous:HistorySample,handle:u32)->bool{
  return (update.directionObservations&SPECULAR_UPDATE)!=0u&&(update.directionObservations&0x7fffffffu)==handle&&update.birth==previous.birth&&specularSameQuery(update,previous);
}
${removeSpecularSlotWGSL}
fn cacheMergeSpecularAt(cell:u32,slot:u32,updated:HistorySample){
  var destinationSlot=slot;let base=cacheBase(cell);let handle=cachePointHandle(base+destinationSlot,true);if handle==0u{return;}
  var value=updated;
  if specularComplete(value){
    // Each iteration consumes one original slot, including when removal shifts the tail.
    var k=0u;let original=cacheCount(cell);
    for(var visited=0u;visited<original;visited++){
      if k==destinationSlot{k++;continue;}
      if !specularSameQuery(value,cacheQuerySample(base+k)){k++;continue;}
      let other=cacheCurrent(base+k);
      if !specularEquivalent(value,other){k++;continue;}
      value=specularMerge(value,other);cacheRemoveSpecular(cell,k);if k<destinationSlot{destinationSlot--;}
    }
  }
  // Pending updates still need committing; the caller no longer writes first.
  pointPoolWrite(handle-1u,auxSparseEncode(value));
}
fn cacheResampleSpecular(cell:u32,slot:u32,candidate:HistorySample,source:u32){
  let base=cacheBase(cell);let count=cacheCount(cell);var handle=cachePointHandle(base+slot,true);
  var mass=f32(specularMass(candidate));
  for(var k=0u;k<count;k++){let old=cacheCurrent(base+k);if specularSameQuery(old,candidate){mass+=f32(specularMass(old));}}
  var key:HistorySample;key.birth=frame.counter+1u;key.priority=seed^source^(cell*0x9e3779b9u);
  var choice=f32(samplePriority(key)>>8u)/16777216.*mass;
  var selected=candidate;var selectedSlot=slot;choice-=f32(specularMass(candidate));
  if choice>=0.{
    for(var k=0u;k<count;k++){let old=cacheCurrent(base+k);if !specularSameQuery(old,candidate){continue;}
      selected=old;selectedSlot=k;choice-=f32(specularMass(old));if choice<0.{break;}}
  }
  // Keep the winning old handle, so a staged update for a discarded path
  // cannot accidentally update a different old path born in the same frame.
  if selectedSlot!=slot{let winner=cachePointHandle(base+selectedSlot,true);cacheReference(cell,selectedSlot,handle);cacheReference(cell,slot,winner);handle=winner;}
  // The representative carries all represented observation mass, even when
  // their realized branches differ. Selection never inspects RGB or completion.
  selected.directionObservations=u32(min(mass,2147483520.));
  for(var k=count;k>slot+1u;k--){if specularSameQuery(cacheCurrent(base+k-1u),candidate){cacheRemoveSpecular(cell,k-1u);}}
  pointPoolWrite(handle-1u,auxSparseEncode(selected));pointPoolSetReconstructed(handle-1u,false);
}
`;
