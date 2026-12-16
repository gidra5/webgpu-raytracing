// Preserve query order through original indices. One global reservation
// per nonempty workgroup. No CPU counts or synchronization between passes.
export const mipFallbackWGSL = /*wgsl*/ `
struct VMQueue{count:atomic<u32>, ids:array<u32>}
var<workgroup> vmPending:atomic<u32>;
var<workgroup> vmStart:u32;
@compute @workgroup_size(1) fn vmReset(){
 atomicStore(&vmQueue.count,0u);
}
@compute @workgroup_size(64) fn vmCompact(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
 let i=vmIndex(id);
 var enqueue=false;
 var slot=0u;
 if i<vmConfig.count{
   let v=vmResults[i].x;
   enqueue=v!=2u && (VM_BLOCKERS_ONLY || v!=1u);
   if enqueue{slot=atomicAdd(&vmPending,1u);}
 }
 workgroupBarrier();
 if lane==0u{
   let n=atomicLoad(&vmPending);
   if n!=0u{vmStart=atomicAdd(&vmQueue.count,n);}
 }
 workgroupBarrier();
 if enqueue{vmQueue.ids[vmStart+slot]=i;}
}
@compute @workgroup_size(1) fn vmPrepare(){
 let groups=(atomicLoad(&vmQueue.count)+63u)/64u;
 vmArgs=vec3u(min(groups,65535u),max(1u,(groups+65534u)/65535u),1u);
}
@compute @workgroup_size(64) fn vmFallback(@builtin(global_invocation_id) id:vec3u){
 let j=vmIndex(id);if j>=atomicLoad(&vmQueue.count){return;}
 let i=vmQueue.ids[j];let q=vmSegment(vmInputs[i]);
 let clear=q.a.w>0.&&!vdExact(q.a.xyz,q.na.xyz,q.a.w);
 // Keep the original vote in the low two bits, BVH answer in bits 2-3.
 vmResults[i].x|=select(8u,4u,clear);
}
`;
