/** Shared signed accumulation; publication is consumed only by a later dispatch. */
export const giAtomicWGSL = /* wgsl */ `
  fn giAtomicAdd(slot:u32,component:u32,value:f32) {
    // Zero channels still count as observations, but need no accumulator CAS.
    if value==0.||!(abs(value)<3.402823e38){return;}
    var old=atomicLoad(&cacheGI.values[giAccumWord(giPhysical(slot),component)]);
    loop {
      let sum=bitcast<f32>(old)+value;
      if !(abs(sum)<3.402823e38) {
        // Reject the whole slot's correction at commit if any channel overflows.
        atomicStore(&cacheGI.values[giAccumWord(giPhysical(slot),7)],1u);
        return;
      }
      let exchange=atomicCompareExchangeWeak(&cacheGI.values[giAccumWord(giPhysical(slot),component)],old,bitcast<u32>(sum));
      if exchange.exchanged{break;}old=exchange.old_value;
    }
  }
  fn giPublish(slot:u32,delta:vec3f) {
    if !all(abs(delta)<vec3f(3.402823e38)){return;}
    giAtomicAdd(slot,0u,delta.x);giAtomicAdd(slot,1u,delta.y);giAtomicAdd(slot,2u,delta.z);
    atomicAdd(&cacheGI.values[giAccumWord(giPhysical(slot),3)],1u);

  }
`;

/** Diminishing stochastic-approximation step. */
export default /* wgsl */ `
  fn giResidualError(initial:vec3f,residual:vec3f)->f32 {
    if !all(abs(initial)<vec3f(3.402823e38))||!all(abs(residual)<vec3f(3.402823e38)){return 1.;}
    let magnitude=max(abs(initial),abs(residual));
    let scale=max(1e-30,max(magnitude.x,max(magnitude.y,magnitude.z)));
    let a=initial/scale;let change=residual/scale;
    return min(1.,length(change)/max(length(a)+length(a+change),1e-20));
  }
  fn giAlpha(updates:u32,gain:f32,offset:f32,exponent:f32)->f32 {
    return min(1.0,gain/pow(f32(updates)+offset,exponent));
  }
`;
