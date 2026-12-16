// One vertex per receiving patch. A path of any height contributes only its
// tested seam. Its constituent seams have their own records in the cache.
export const RESIDENT_CLUSTER_BYTES = 112;
export const CLUSTER_BYTES = 192;
export const CLUSTER_ROUNDS = 8;
export const clusterStages = [
  'clusterClear',
  'clusterIndex',
  'clusterLink',
  'clusterQuality',
  'clusterRemember',
  'clusterRank',
  'clusterRetain',
  'clusterVote',
  'clusterMerge',
  'clusterResetVotes',
  'clusterSeed',
  'clusterReduce',
  'clusterSolve',
  'clusterApply',
];
export const clusterShader = (residuals = false) => /*wgsl*/ `
// A reference is either a tagged sample or a branch stored in the retired
// representative's slot. Each merge retires exactly one representative.
const SAMPLE_REF=0x80000000u;
struct ClusterBranch{first:u32,last:u32,arity:u32,level:u32}
struct PathCluster {
 point:atomic<u32>,edge:atomic<u32>,root:u32,next:u32,
 size:u32,vote:atomic<u32>,head:atomic<u32>,degree:atomic<u32>,
 source:vec3f,signature:u32,
 coupling:vec3f,previous:u32,
 total:vec3f,stamp:u32,
 response:vec3f,tree:u32,
 leafNext:u32,branchNext:u32,branch:ClusterBranch,branchToken:u32,quality:f32,trend:array<f32,16>,
}
struct ResidentCluster {
 total:vec3f,stamp:u32,
 response:vec3f,quality:f32,
 anchor:u32,identity:u32,size:u32,age:u32,trend:array<f32,16>,
}
const CLUSTER_NONE=0xffffffffu;
// Open addressing. Never infer adjacency from a hash match alone.
fn clusterLookup(point:u32,insert:bool)->u32{
 let capacity=2u*pathStage.params.w;
 let base=pathHash(point)%capacity;
 for(var j=0u;j<min(capacity,32u);j++){
   let slot=(base+j)%capacity;
   let addr=&clusters[slot].point;
   var p=atomicLoad(addr);
   if p==0u{
     if !insert{return CLUSTER_NONE;}
     let r=atomicCompareExchangeWeak(addr,0u,point+1u);
     if r.exchanged{return slot;}
     p=r.old_value;
     if p==0u{return CLUSTER_NONE;}
   }
   if p==point+1u{return slot;}
 }
 return CLUSTER_NONE;
}
fn clusterEdge(pair:vec2u,handle:u32)->u32{
 let capacity=2u*pathStage.params.w;
 let base=pathPair(pair.x,pair.y,1u)%capacity;
 for(var j=0u;j<min(capacity,32u);j++){
   let slot=(base+j)%capacity;
   let addr=&clusters[slot].edge;
   var h=atomicLoad(addr);
   if h==0u{
     if handle==0u{return 0u;}
     let r=atomicCompareExchangeWeak(addr,0u,handle);
     if r.exchanged{return handle;}
     h=r.old_value;
     if h==0u{return 0u;}
   }
   if all(clusterSeam(h-1u)==pair){return h;}
 }
 return 0u;
}
@compute @workgroup_size(64) fn clusterClear(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=2u*pathStage.params.w{return;}
 atomicStore(&clusters[i].point,0u);atomicStore(&clusters[i].edge,0u);
 atomicStore(&clusters[i].vote,0u);atomicStore(&clusters[i].head,0u);atomicStore(&clusters[i].degree,0u);
 clusters[i].root=i;clusters[i].next=i;clusters[i].size=1u;clusters[i].tree=i|SAMPLE_REF;
 clusters[i].branch=ClusterBranch();
 if i==0u{atomicStore(&pathScratch.liveCount,0u);}
 clusters[i].previous=0u;clusters[i].stamp=0u;
 clusters[i].response=vec3f(0);clusters[i].total=vec3f(0);
}
@compute @workgroup_size(64) fn clusterIndex(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=pathStage.params.w||pathNodes[i].count==0u||(pathNodes[i].status&1u)!=0u{return;}
 let pair=clusterSeam(i);
 if clusterLookup(pair.y,true)!=CLUSTER_NONE{_=clusterEdge(pair,i+1u);}
}
// Reuse the disjoint fields of the now-dead proposal for the adjacency list.
// first/last are vertex slots, right is the next incoming edge handle.
@compute @workgroup_size(64) fn clusterLink(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=pathStage.params.w{return;}
 pathScratch.slots[i].proposal.count=0u;
 if pathNodes[i].count==0u||(pathNodes[i].status&1u)!=0u{return;}
 let pair=clusterSeam(i);
 if clusterEdge(pair,0u)!=i+1u{return;}
 let dst=clusterLookup(pair.y,false);
 if dst==CLUSTER_NONE{return;}
 pathScratch.slots[i].proposal.first=clusterLookup(pair.x,false);
 pathScratch.slots[i].proposal.last=dst;
 pathScratch.slots[i].proposal.right=atomicExchange(&clusters[dst].head,i+1u);
 pathScratch.slots[i].proposal.count=1u;
 atomicAdd(&clusters[dst].degree,1u);
}
fn clusterPoint(i:u32)->u32{return atomicLoad(&clusters[i].point)-1u;}
// The two directions of a pair have masses Wa/Na and Wb/Nb, matching
// path retention. In a clique each member occurs in exactly size-1 pairs.
// The average log over both directions is therefore the member mean.
@compute @workgroup_size(64) fn clusterQuality(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=2u*pathStage.params.w{return;}
 let head=atomicLoad(&clusters[i].head);if head==0u{return;}
 let s=pathRead(clusterPoint(i));
 clusters[i].quality=log(max(1e-30,s.patchWeight/max(1e-30,s.patchEvidence)));
 pathScratch.slots[head-1u].proposal.left=pathStamp(s);
}
@compute @workgroup_size(64) fn clusterRemember(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=arrayLength(&residentClusters){return;}
 let old=residentClusters[i];if old.stamp==0u{return;}
 ${
   residuals
     ? `let base=pointPool.capacity+pathStage.params.w;
 graphResidual[base+arrayLength(&residentClusters)+i]=graphResidual[base+i];`
     : ''
 }
 let v=clusterLookup(old.anchor,false);
 // Retained clusters are disjoint, so every anchor has a single writer.
 if v!=CLUSTER_NONE{clusters[v].previous=i+1u;}
}
fn clusterJoint(a:u32,b:u32)->f32{
 let x=f32(clusters[a].size);let y=f32(clusters[b].size);
 return (clusters[a].quality*x+clusters[b].quality*y)/(x+y);
}
fn clusterComplete(a:u32,b:u32)->bool{
 var x=a;
 for(var j=0u;j<clusters[a].size;j++){
   let p=clusterPoint(x);var y=b;
   for(var k=0u;k<clusters[b].size;k++){
     let q=clusterPoint(y);
     if clusterEdge(vec2u(p,q),0u)==0u||clusterEdge(vec2u(q,p),0u)==0u{return false;}
     y=clusters[y].next;
   }
   x=clusters[x].next;
 }
 return true;
}
@compute @workgroup_size(64) fn clusterVote(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=pathStage.params.w||pathScratch.slots[i].proposal.count==0u{return;}
 let a=pathScratch.slots[i].proposal.first;let b=pathScratch.slots[i].proposal.last;
 // Only the edge between representatives checks the cross product.
 if a==CLUSTER_NONE||a>=b||clusters[a].root!=a||clusters[b].root!=b{return;}
 if !clusterComplete(a,b){return;}
 // Prefer strong reciprocal groups before the global capacity ranking.
 // Reserve 17 low bits for the symmetric, unique partner tie-break.
 let metric=u32(clamp((clusterJoint(a,b)+100.)*160.,0.,32767.));
 let priority=(metric<<17u)|((~(a^b))&0x1ffffu);
 atomicMax(&clusters[a].vote,priority);atomicMax(&clusters[b].vote,priority);
}
fn clusterChildList(nodeRef:u32)->ClusterBranch{
 if (nodeRef&SAMPLE_REF)!=0u{return ClusterBranch(nodeRef,nodeRef,1u,0u);}
 return clusters[nodeRef].branch;
}
fn clusterCombine(a:u32,b:u32,limit:u32){
 let x=clusters[a].tree;let y=clusters[b].tree;
 var l=clusterChildList(x);var r=clusterChildList(y);
 let level=max(1u,max(l.level,r.level));
 // Append a shorter subtree as one immediate child. At equal height
 // concatenate the lists if they fit. Otherwise open another level.
 if l.level<level{l=ClusterBranch(x,x,1u,level);}
 if r.level<level{r=ClusterBranch(y,y,1u,level);}
 if l.arity+r.arity>limit{
   l=ClusterBranch(x,x,1u,level+1u);
   r=ClusterBranch(y,y,1u,level+1u);
 }else{
   // A flattened list now belongs to the new parent exclusively.
   if l.arity>1u{clusters[x].branch.arity=0u;}
   if r.arity>1u{clusters[y].branch.arity=0u;}
 }
 if (l.last&SAMPLE_REF)!=0u{clusters[l.last^SAMPLE_REF].leafNext=r.first;}
 else{clusters[l.last].branchNext=r.first;}
 clusters[b].branch=ClusterBranch(l.first,r.last,l.arity+r.arity,l.level);
 clusters[a].tree=b;
}
@compute @workgroup_size(64) fn clusterMerge(@builtin(global_invocation_id) id:vec3u){
 let a=id.x;if a>=2u*pathStage.params.w{return;}
 let v=atomicLoad(&clusters[a].vote);
 if v==0u{return;}
 let b=((~v)&0x1ffffu)^a;
 if a>=b||atomicLoad(&clusters[b].vote)!=v{return;}
 // Mutual choices are disjoint. Splice two circular member lists.
 var y=b;
 for(var j=0u;j<clusters[b].size;j++){
   clusters[y].root=a;y=clusters[y].next;
 }
 let tmp=clusters[a].next;clusters[a].next=clusters[b].next;clusters[b].next=tmp;
 clusters[a].quality=clusterJoint(a,b);
 clusters[a].size+=clusters[b].size;
 clusterCombine(a,b,pathStage.params.x);
}
@compute @workgroup_size(64) fn clusterResetVotes(@builtin(global_invocation_id) id:vec3u){
 if id.x<2u*pathStage.params.w{atomicStore(&clusters[id.x].vote,0u);}
}
`;

// For an all-to-all block let S=sum(L_i), U_i=sum(boundary inputs).
// L_i=D_i+w_i*(S-L_i+U_i) => L_i=A_i+B_i*S. Thus a cluster needs only
// sum(A), sum(B) and a scalar inverse per channel, even for repeated bounces.
export const clusterLighting = (residuals = false) => /*wgsl*/ `
fn clusterTrace(s:HistorySample)->u32{
 return pathHash(pathStamp(s)^pathHash(s.directionObservations));
}
@compute @workgroup_size(64) fn clusterSeed(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=2u*pathStage.params.w{return;}
 let root=clusters[i].root;
 if clusters[root].size<2u{return;}
 let point=clusterPoint(i);
 let s=pathRead(point);
 let w=s.patchGain/f32(atomicLoad(&clusters[i].degree));
 var boundary=vec3f(0);var stamp=pathHash(point^clusterTrace(s));
 var h=atomicLoad(&clusters[i].head);
 while h!=0u{
   let e=h-1u;let originSlot=pathScratch.slots[e].proposal.first;
   if originSlot==CLUSTER_NONE||clusters[originSlot].root!=root{
     let src=clusterSeam(e).x;let donor=pathRead(src);
     var value=donor.directionDirect+donor.directionTransport;
     ${residuals ? 'if !beforeEdit()&&!afterEdit()&&!motionStep(){value=residualPoint(src,value);}' : ''}
     if beforeEdit()||afterEdit(){
       if beforeEdit(){pathScratch.slots[e].proposal.seam=donor.contribution;}
       value=donor.directionDirect+donor.patchGain*pathScratch.slots[e].proposal.seam;
     }
     boundary+=value;pathScratch.slots[e].proposal.inputMean=value;
     stamp^=pathHash(src^clusterTrace(donor)^pathHash(point));
   }
   h=pathScratch.slots[e].proposal.right;
 }
 clusters[i].source=(s.directionDirect+w*boundary)/(vec3f(1)+w);
 clusters[i].coupling=w/(vec3f(1)+w);
 clusters[i].signature=stamp;
}
// Each child contributes its own affine response just once. Non-root
// slots hold the coefficients for the parent. Only the final root closes
// the feedback loop so internal transport is never counted twice.
@compute @workgroup_size(64) fn clusterReduce(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=2u*pathStage.params.w{return;}
 let branch=clusters[i].branch;
 if branch.arity==0u||branch.level!=pathStage.params.x{return;}
 var a=vec3f(0);var b=vec3f(0);var signature=0u;var child=branch.first;
 for(var k=0u;k<branch.arity;k++){
   if (child&SAMPLE_REF)!=0u{
     let v=child^SAMPLE_REF;
     a+=clusters[v].source;b+=clusters[v].coupling;signature^=clusters[v].signature;
     child=clusters[v].leafNext;
   }else{
     a+=clusters[child].total;b+=clusters[child].response;signature^=clusters[child].branchToken;
     child=clusters[child].branchNext;
   }
 }
 clusters[i].total=a;clusters[i].response=b;clusters[i].branchToken=signature;
}
@compute @workgroup_size(64) fn clusterSolve(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=2u*pathStage.params.w||clusters[i].root!=i||clusters[i].size<2u{return;}
 if afterEdit()&&clusters[i].stamp==0u{return;}
 let tree=clusters[i].tree;
 let a=clusters[tree].total;let b=clusters[tree].response;let signature=clusters[tree].branchToken;
 // A lossless closed loop has no finite steady-state response. Leave these
 // members on the ordinary explicit path instead of clamping the inverse.
 if afterEdit(){
   let rank=clusters[i].branchToken;
   // Keep grouping and ranking fixed for this difference. A singular
   // edited loop cannot be compared. Withdraw its solution until re-solved.
   if !all(b>=vec3f(0))||!all(b<vec3f(.9999))||!all(abs(a/(vec3f(1)-b))<vec3f(1e18)){
     clusters[i].stamp=0u;residentClusters[rank]=ResidentCluster();return;
   }
   var quality=0.;var member=i;
   for(var k=0u;k<clusters[i].size;k++){
     quality+=clusters[member].quality;member=clusters[member].next;
   }
   let response=vec3f(1)/(vec3f(1)-b);
   clusters[i].response=response;clusters[i].total=response*a;
   clusters[i].quality=quality/f32(clusters[i].size);
   residentClusters[rank].total=clusters[i].total;
   residentClusters[rank].response=response;
   residentClusters[rank].quality=clusters[i].quality;
   residentClusters[rank].trend=array<f32,16>();
   return;
 }
 if !all(b>=vec3f(0))||!all(b<vec3f(.9999)){return;}
 let response=vec3f(1)/(vec3f(1)-b);let radiance=response*a;
 if !all(abs(radiance)<vec3f(1e18)){return;}
 // Match the member anchors independently of hash placement, branch
 // grouping and changes to the radiance observation counters.
 var v=i;var anchor=i;var identity=0u;
 for(var j=0u;j<clusters[i].size;j++){
   let head=atomicLoad(&clusters[v].head);
   identity^=pathHash(clusterPoint(v)^pathScratch.slots[head-1u].proposal.left);
   if clusterPoint(v)<clusterPoint(anchor){anchor=v;}
   v=clusters[v].next;
 }
 let handle=clusters[anchor].previous;
 var previous=0u;var age=1u;
 clusters[i].trend=array<f32,16>();
 clusters[i].response=response;clusters[i].total=radiance;
 if handle!=0u{
   let old=residentClusters[handle-1u];
   if old.identity==identity&&old.size==clusters[i].size{
     clusters[i].trend=old.trend;
     if motionStep(){
       let prediction=temporalStep(old.response,old.total,response,radiance,old.trend,pathStage.dt);
       clusters[i].trend=prediction.trend;
       clusters[i].response=prediction.gain;
       // Combine the predicted total and the feedback response to the new source.
       clusters[i].total=.5*(prediction.light+a*prediction.gain);
     }
     previous=old.stamp;age=min(0x7fffffffu,old.age+u32(!beforeEdit()));
   }
 }
 clusters[i].previous=previous;
 ${residuals ? 'clusters[i].branch.level=select(0u,handle,previous!=0u);' : ''}
 // The current representative is never a retired branch. Use its free
 // fields to carry the candidate metadata through ranking.
 clusters[i].branch.first=clusterPoint(anchor);clusters[i].branch.last=age;
 clusters[i].branchToken=identity;
 clusters[i].stamp=max(1u,pathHash(signature^clusters[i].size));
 let slot=atomicAdd(&pathScratch.liveCount,1u);
 pathScratch.slots[slot].order[0]=i;
}
fn clusterBefore(a:u32,b:u32)->bool{
 let x=clusters[a].quality;let y=clusters[b].quality;
 if x!=y{return x>y;}
 let keptA=clusters[a].previous!=0u;let keptB=clusters[b].previous!=0u;
 if keptA!=keptB{return keptA;}
 return clusters[a].branch.first<clusters[b].branch.first;
}
// Rank the compact list of valid responses. Reuse dead path-sort columns.
@compute @workgroup_size(64) fn clusterRank(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;let count=atomicLoad(&pathScratch.liveCount);
 if i>=count{return;}
 let span=pathStage.params.x;let bank=pathStage.params.y;
 let start=i/span*span;let other=start^span;
 let a=pathScratch.slots[i].order[bank];
 var lo=other;var hi=min(other+span,count);
 while lo<hi{
   let mid=(lo+hi)/2u;
   if clusterBefore(pathScratch.slots[mid].order[bank],a){lo=mid+1u;}else{hi=mid;}
 }
 let dst=min(start,other)+(i-start)+(lo-other);
 pathScratch.slots[dst].order[1u-bank]=a;
}
@compute @workgroup_size(64) fn clusterRetain(@builtin(global_invocation_id) id:vec3u){
 let rank=id.x;let limit=arrayLength(&residentClusters);
 if rank>=atomicLoad(&pathScratch.liveCount){
   if rank<limit{residentClusters[rank]=ResidentCluster();}
   return;
 }
 let v=pathScratch.slots[rank].order[pathStage.params.y];
 if rank>=limit{clusters[v].stamp=0u;return;}
 residentClusters[rank]=ResidentCluster(clusters[v].total,clusters[v].stamp,
   clusters[v].response,clusters[v].quality,clusters[v].branch.first,
   clusters[v].branchToken,clusters[v].size,clusters[v].branch.last,clusters[v].trend);
 ${
   residuals
     ? `
 if !motionStep()&&!beforeEdit()&&!afterEdit(){
   // Each member contributes its own signed, probability-corrected error
   // relative to the solved exit. No independence assumption between members.
   let index=pointPool.capacity+pathStage.params.w+rank;
   let key=max(1u,pathHash(clusters[v].branchToken^pathHash(clusters[v].size)));
   let total=clusters[v].total;
   var member=v;var delta=vec3f(0);var hits=0u;
   for(var j=0u;j<clusters[v].size;j++){
     let p=clusterPoint(member);let probe=graphResidual[p];
     if probe.probability>0.&&probe.stamp==residualKey(p){
       let predicted=clusters[member].source+clusters[member].coupling*total;
       delta+=(probe.latest-predicted)/probe.probability;hits++;
     }
     member=clusters[member].next;
   }
   var prior:Residual;
   let handle=clusters[v].branch.level;
   if handle>0u{prior=graphResidual[pointPool.capacity+pathStage.params.w+limit+handle-1u];}
   var stats=residualUpdate(prior,key,total,delta,hits);
   stats.latest=delta;
   graphResidual[index]=stats;
   residentClusters[rank].total=max(vec3f(0),residualCalibrate(stats,total));
   clusters[v].stamp=pathHash(clusters[v].stamp^stats.count)|1u;
   residentClusters[rank].stamp=clusters[v].stamp;
 }`
     : ''
 }
 clusters[v].branchToken=rank;
}
fn clusterActive(i:u32)->bool{
 return i!=CLUSTER_NONE&&clusters[clusters[i].root].stamp!=0u;
}
fn clusterExit(i:u32)->vec3f{
 let slot=clusters[clusters[i].root].branchToken;
 ${
   residuals
     ? `if !beforeEdit()&&!afterEdit()&&!motionStep(){
   let root=clusters[i].root;
   let original=clusters[root].total;
   // Preserve each member's share when possible. Split a previously dark
   // channel equally so the exits remain nonnegative and sum to the total.
   let member=clusters[i].source+clusters[i].coupling*original;
   let share=select(vec3f(1./f32(clusters[root].size)),member/max(original,vec3f(1e-20)),original>vec3f(1e-20));
   return share*residentClusters[slot].total;
 }`
     : ''
 }
 return clusters[i].source+clusters[i].coupling*residentClusters[slot].total;
}
@compute @workgroup_size(64) fn clusterApply(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=2u*pathStage.params.w||!clusterActive(i){return;}
 let root=clusters[i].root;
 if !motionStep()&&!beforeEdit()&&!afterEdit()&&clusters[root].previous==clusters[root].stamp{return;}
 let point=clusterPoint(i);
 let old=pathRead(point);var updated=old;
 let head=atomicLoad(&clusters[i].head);
 var h=head;var sum=vec3f(0);
 while h!=0u{
   let e=h-1u;let originSlot=pathScratch.slots[e].proposal.first;
   var input=pathScratch.slots[e].proposal.inputMean;
   if originSlot!=CLUSTER_NONE&&clusters[originSlot].root==root{input=clusterExit(originSlot);}
   sum+=input;
   if !beforeEdit()&&!afterEdit()&&!motionStep(){updated=pathObserved(updated,input,pathNodes[e].seam);}
   h=pathScratch.slots[e].proposal.right;
 }
 if !beforeEdit(){
   let correction=pathSignal(point,sum/f32(atomicLoad(&clusters[i].degree)));
   if motionStep(){updated=shiftIncident(old,correction);}
 }
 if beforeEdit(){pathScratch.slots[head-1u].proposal.gain=sum;return;}
 if afterEdit(){
   let delta=(sum-pathScratch.slots[head-1u].proposal.gain)/f32(atomicLoad(&clusters[i].degree));
   updated=shiftIncident(old,delta);
 }
 pointPoolWrite(point,auxSparseEncode(updated));
}
`;
