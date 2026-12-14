
const VR_DIRECT=VR_WORDS-VR_CAP;
@compute @workgroup_size(64) fn vrDirect(@builtin(global_invocation_id) id:vec3u){
  vrInit(id);
  let j=rescueInvocation(id);if j>=vrGet(3u){return;}
  let i=vrGet(VR_LIST+j);counter=frame.counter;
  vrPut(VR_OUTPUT+i,min(8u,vrVisible(vrSample(vrGet(VR_DIRECT+j)),CACHE_NONE))|16u);
}
@compute @workgroup_size(64) fn vrMasked(@builtin(global_invocation_id) id:vec3u){
  vrInit(id);
  let i=rescueInvocation(id);if i>=vrCount()||vrGet(VR_OUTPUT+i)<16u{return;}
  counter=frame.counter;
  vrPut(VR_OUTPUT+i,min(8u,vrVisible(vrSample(vrPoint(i)),CACHE_NONE))|16u);
}
var<workgroup> vrMasks:array<atomic<u32>,2>;
var<workgroup> vrBase:u32;
@compute @workgroup_size(64) fn vrGroup(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) k:u32){
  vrInit(id);
  let i=rescueInvocation(id);
  var point=0u;
  if i<vrCount(){
    point=vrPoint(i);
    let sample=vrSample(point);
    let result=vrDecision(point,sample,projectHistorySample(sample),vrParams(5u));
    if result<=8u{vrPut(VR_OUTPUT+i,result);point=0u;}
    else{atomicOr(&vrMasks[k>>5u],1u<<(k&31u));vrPut(VR_OUTPUT+i,31u);}
  }
  workgroupBarrier();
  let a=atomicLoad(&vrMasks[0]);let b=atomicLoad(&vrMasks[1]);
  let n=countOneBits(a)+countOneBits(b);
  if k==0u&&n>0u{vrBase=atomicAdd(&rescueInput.transient[vrOffset(3u)],n);}
  workgroupBarrier();
  if point==0u{return;}
  let j=vrBase+select(0u,countOneBits(a),k>=32u)+countOneBits(select(a,b,k>=32u)&((1u<<(k&31u))-1u));
  vrPut(VR_LIST+j,i);vrPut(VR_DIRECT+j,point);
  if (j&63u)==0u{
    let g=j>>6u;
    if g<256u{atomicMax(&rescueInput.transient[vrOffset(0u)],g+1u);}
    if g%256u==0u{vrInc(1u);}
    if g==0u{vrPut(2u,1u);}
  }
}

var<private> vrNodes:u32;
var<private> vrTriangles:u32;
var<private> vrQueries:u32;
// Counts share the oracle word. Its four low bits remain the exact layer.
@compute @workgroup_size(64) fn vrCost(@builtin(global_invocation_id) id:vec3u){
  vrInit(id);
  let i=rescueInvocation(id);if i>=vrCount(){return;}
  counter=frame.counter;
  let layer=min(8u,vrVisible(vrSample(vrPoint(i)),CACHE_NONE));
  if layer!=vrGet(VR_TRUTH+i){vrPut(57u,2u);}
  if vrNodes>=65536u||vrTriangles>=65536u||vrQueries>=16u{vrPut(57u,3u);}
  vrPut(VR_DIRECT-VR_CAP+i,vrTriangles);
  vrPut(VR_TRUTH+i,layer|(vrNodes<<4u)|(vrQueries<<28u));
}
var<workgroup> vrWave:array<atomic<u32>,4>;
@compute @workgroup_size(64) fn vrStats(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) k:u32){
  let j=rescueInvocation(id);
  let wave=k>>5u;
  if j<vrCount(){
    atomicMax(&vrWave[2u+wave],(vrGet(VR_TRUTH+j)>>4u)&65535u);
    if j<vrGet(3u){
      let v=vrGet(VR_TRUTH+vrGet(VR_LIST+j));
      let nodes=(v>>4u)&65535u;
      atomicAdd(&rescueInput.transient[vrOffset(80u)],v>>28u);
      atomicAdd(&rescueInput.transient[vrOffset(81u)],nodes);
      atomicAdd(&rescueInput.transient[vrOffset(82u)],vrGet(VR_DIRECT-VR_CAP+vrGet(VR_LIST+j)));
      atomicMax(&vrWave[wave],nodes);
    }
  }
  workgroupBarrier();
  if k<4u{atomicAdd(&rescueInput.transient[vrOffset(83u+k/2u)],atomicLoad(&vrWave[k]));}
  if j==0u{vrPut(85u,vrGet(57u));}
}
