/** Logical word addresses span two device-sized storage bindings per pool. */
export default (paged = [true, true, true]) => /* wgsl */ `
  struct MVExchange {old_value:u32,exchanged:bool}
  fn mvSampleWord(i:u32)->u32 {let size=mvParameters.c[14].x;${paged[0] ? 'if i<size{return mvSamples.values[i];}return mvSamples1.values[i-size];' : 'return mvSamples.values[i];'}}
  fn mvIndexWord(i:u32)->u32 {let size=mvParameters.c[14].y;${paged[1] ? 'if i<size{return mvIndex.values[i];}return mvIndex1.values[i-size];' : 'return mvIndex.values[i];'}}
  fn mvWord(i:u32)->u32 {let size=mvParameters.c[14].z;${paged[2] ? 'if i<size{return atomicLoad(&mvWork.values[i]);}return atomicLoad(&mvWork1.values[i-size]);' : 'return atomicLoad(&mvWork.values[i]);'}}
  fn mvHeader(i:u32)->u32{return mvWord(i);}
  fn mvPut(i:u32,value:u32) {let size=mvParameters.c[14].z;${paged[2] ? 'if i<size{atomicStore(&mvWork.values[i],value);}else{atomicStore(&mvWork1.values[i-size],value);}' : 'atomicStore(&mvWork.values[i],value);'}}
  fn mvAdd(i:u32,value:u32)->u32 {let size=mvParameters.c[14].z;${paged[2] ? 'if i<size{return atomicAdd(&mvWork.values[i],value);}return atomicAdd(&mvWork1.values[i-size],value);' : 'return atomicAdd(&mvWork.values[i],value);'}}
  fn mvMax(i:u32,value:u32)->u32 {let size=mvParameters.c[14].z;${paged[2] ? 'if i<size{return atomicMax(&mvWork.values[i],value);}return atomicMax(&mvWork1.values[i-size],value);' : 'return atomicMax(&mvWork.values[i],value);'}}
  fn mvExchange(i:u32,compare:u32,value:u32)->MVExchange {let size=mvParameters.c[14].z;${paged[2] ? 'if i<size{let result=atomicCompareExchangeWeak(&mvWork.values[i],compare,value);return MVExchange(result.old_value,result.exchanged);}let result=atomicCompareExchangeWeak(&mvWork1.values[i-size],compare,value);return MVExchange(result.old_value,result.exchanged);' : 'let result=atomicCompareExchangeWeak(&mvWork.values[i],compare,value);return MVExchange(result.old_value,result.exchanged);'}}
`;
