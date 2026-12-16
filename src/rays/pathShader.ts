import { temporalWGSL } from './temporal';
import { chainShader } from './pathChains';
import { clusterShader, clusterLighting } from './pathClusters';
export const PATH_HEIGHT = 8;
export const pathIdentity = /* wgsl */ `
fn pathHash(v:u32)->u32{
 var h=v;h=(h^(h>>16u))*0x7feb352du;h=(h^(h>>15u))*0x846ca68bu;return h^(h>>16u);
}
fn pathStamp(s:HistorySample)->u32{
 if s.anchorStamp!=0u{return s.anchorStamp;}
 var k=pathHash(s.birth^pathHash(s.faceIdx)^pathHash(s.objectIdx)^(s.frontFace<<31u)^bitcast<u32>(s.directionPDF));
 for(var j=0u;j<3u;j++){
   k=pathHash(k^bitcast<u32>(s.position[j]));
   k=pathHash(k^bitcast<u32>(s.direction[j]));
   k=pathHash(k^bitcast<u32>(s.directionOutgoing[j]));
 }
 return max(1u,k);
}
`;
export const pathShader = (
  words: number,
  clustering: boolean,
  residuals = false
) =>
  /*wgsl*/ `
${temporalWGSL}
${pathIdentity}
fn motionStep()->bool{return pathStage.dt!=0.;}
// Leaves refer to two patch anchors. Other nodes refer to two smaller paths.
// The seam stores the direction of incident light at the receiving patch.
// F(L) = direct + gain * L. Visibility is binary and checked at admission.
// Normal job counts are 1..65536. The two edit-only phases bracket
// the local material update and reuse dead proposal fields for old values.
fn beforeEdit()->bool{return pathStage.params.z==0u;}
fn afterEdit()->bool{return pathStage.params.z==0xffffffffu;}
fn shiftIncident(s:HistorySample,change:vec3f)->HistorySample{
 var out=s;
 // A connectivity change only revises the observations delivered by paths.
 // Keep independently traced light when the last incoming link goes dark.
 let pathFraction=min(1.,f32(s.directionUpdates-min(s.directionUpdates,s.directionObservations))/max(1e-30,s.patchEvidence));
 let delta=select(change,pathFraction*change,motionStep());
 let value=s.contribution+delta;
 let transport=s.directionTransport+s.patchGain*delta;
 if all(abs(value)<vec3f(1e18))&&all(abs(transport)<vec3f(1e30)){
   out.contribution=value;out.directionTransport=transport;
   if afterEdit(){out.trend=array<f32,16>();}
   if motionStep()&&s.trend[15]>0.&&pathStage.dt>0.{
     // Amend the last velocity observation rather than counting another.
     // For a new residual d the variance correction is
     // 2*a*d*(x-mean) + a*(1-a)*d*d, where a is its weight.
     let a=1./s.trend[15];
     for(var k=0u;k<3u;k++){
       let shift=s.patchGain[k]*delta[k];
       let d=shift/pathStage.dt;
       let scale=max(.001,max(abs(s.directionDirect[k]+s.directionTransport[k]),abs(s.directionDirect[k]+transport[k])));
       if !(abs(d)<1e14&&abs(shift)<=.55*scale){
         out.trend[3u+k]=0.;out.trend[9u+k]=0.;out.trend[12u+k]=0.;continue;
       }
       out.trend[3u+k]+=a*d;
       let vl=max(0.,s.trend[9u+k]+a*d*(2.*s.previousLight[k]+(1.-a)*d));
       let limit=sqrt(s.trend[6u+k])*sqrt(vl);
       out.trend[9u+k]=vl;
       out.trend[12u+k]=clamp(s.trend[12u+k]+a*d*s.previousGain[k],-limit,limit);
     }
   }
 }
 // Translation leaves centered Gaussian moments and observation counts intact.
 return out;
}
struct PathNode {
 left:u32,right:u32,leftStamp:u32,rightStamp:u32,
 first:u32,last:u32,height:u32,count:u32,
 gain:vec3f,logMass:f32,
 direct:vec3f,generation:u32,
 inputMean:vec3f,observations:u32,
 seam:vec3f,lastToken:u32,
 trend:array<f32,16>,
 solvedGain:vec3f,solved:u32,solvedRadiance:vec3f,signalValid:u32,
 lastSignal:vec3f,status:u32,
 // Bit 0 blocks this seam, bit 1 suspends an ancestor. Bit 2 marks a
 // topology change for this solve only. None invalidate the anchor handles.
}
struct PathSlot {
 proposal:PathNode,
 order:array<u32,4>,
 pinned:atomic<u32>,parent:atomic<u32>,writer:atomic<u32>,keys:array<atomic<u32>,2>,
 live:u32,owner:atomic<u32>,receiver:atomic<u32>,
 incident:vec3f,token:u32,
 middle:vec3f,send:u32,
 incomingDir:vec3f,inherited:u32,
}
struct PathScratch {liveCount:atomic<u32>,slots:array<PathSlot>}
fn pathPair(l:u32,r:u32,h:u32)->u32{return max(1u,pathHash(pathHash(l)^pathHash(r+0x1234567u)^h));}
// Never overwrite a registered edge on a bucket collision. Both the current
// graph and proposals fit at once. Skip crowded buckets rather than re-vote.
fn pathReserve(k:u32)->bool{
 for(var probe=0u;probe<16u;probe++){
   let idx=(k+probe)%(pathStage.params.w*2u);
   let addr=&pathScratch.slots[idx>>1u].keys[idx&1u];
   let claim=atomicCompareExchangeWeak(addr,0u,k);
   if claim.exchanged{return true;}
   if claim.old_value==k||claim.old_value==0u{return false;}
 }
 return false;
}
fn pathRead(i:u32)->HistorySample{return auxSparseDecode(pointPoolReadRecord(i,${words}u));}
fn pathAlive(i:u32)->bool{
 return i<min(pointPoolHighWater(),pointPool.capacity)&&pointPoolReferenced(i)&&!pointPoolReconstructed(i);
}
fn pathEvent(i:u32,s:HistorySample)->PathNode{
 var n:PathNode;
 if s.directionUpdates==0u||!(s.patchWeight>=0.)||s.objectIdx==0xffffffffu{return n;}
 n.count=1u;n.first=i;n.last=i;n.gain=s.patchGain;n.direct=s.directionDirect;
 n.generation=pathStamp(s);
 // Use the same scalar importance as patch fitting, normalized for sample count.
 n.logMass=log(max(1e-30,s.patchWeight/max(1e-30,s.patchEvidence)));
 return n;
}
fn pathCompose(l:u32,r:u32,a:PathNode,b:PathNode)->PathNode{
 var n:PathNode;
 n.left=l;n.right=r;n.leftStamp=a.generation;n.rightStamp=b.generation;
 n.first=a.first;n.last=b.last;n.count=a.count+b.count;n.height=max(a.height,b.height)+1u;
 n.gain=b.gain*a.gain;n.direct=b.direct+b.gain*a.direct;n.logMass=a.logMass+b.logMass;
 if !(all(abs(n.gain)<vec3f(1e30))&&all(abs(n.direct)<vec3f(1e30))&&abs(n.logMass)<1e30){n.count=0u;}
 return n;
}
fn pathPin(n:PathNode){
 if n.height>1u{
   if (n.left&CHAIN_POINT)==0u{atomicStore(&pathScratch.slots[n.left].pinned,1u);}
   if (n.right&CHAIN_POINT)==0u{atomicStore(&pathScratch.slots[n.right].pinned,1u);}
 }
}
@compute @workgroup_size(64) fn pathRefresh(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=pathStage.params.w{return;}
 if pathNodes[i].height!=pathStage.params.x{return;}
 let n=pathNodes[i];if n.count==0u{return;}
 let a=chainReadChild(chainChild(n,false));let b=chainReadChild(chainChild(n,true));
 if a.count==0u||b.count==0u||a.generation!=n.leftStamp||b.generation!=n.rightStamp{pathNodes[i].count=0u;return;}
 var status=n.status&1u;
 let candidate=pathStage.moved==1u&&atomicExchange(&pathScratch.slots[i].writer,0u)!=0u;
 if pathStage.moved==2u||candidate{
   let p=pathRead(a.last);let q=pathRead(b.first);
   let delta=q.position-p.position;let d=normalize(delta);
   let na=directionalNormal(p);
   let nb=directionalNormal(q)*select(1.,-1.,abs(q.directionPDF)==2.);
   if dot(delta,delta)<1e-10||dot(na,d)<=0.||dot(nb,-d)<=0.||!pathCompatible(p,q,d){
     pathNodes[i].count=0u;return;
   }
   let origin=offsetRay(p.position,na);let segment=offsetRay(q.position,nb)-origin;
   status=u32(dot(segment,d)<=0.||sceneAnyHit(Ray(origin,normalize(segment)),length(segment)));
   pathNodes[i].seam=-d;
 }
 let children=a.status|b.status;
 if (children&3u)!=0u{status|=2u;}
 if status!=(n.status&3u)||(children&4u)!=0u{
   status|=4u;pathNodes[i].trend=array<f32,16>();pathNodes[i].solved=0u;
 }
 pathNodes[i].status=status;
 // Zero only the input across this seam. The suffix still emits light.
 var incoming=a;
 if (status&1u)!=0u{incoming.direct=vec3f(0);incoming.gain=vec3f(0);}
 let c=pathCompose(n.left,n.right,incoming,b);
 pathNodes[i].count=c.count;if c.count==0u{return;}
 pathNodes[i].gain=c.gain;pathNodes[i].direct=c.direct;pathNodes[i].logMass=c.logMass;
 if beforeEdit()||afterEdit(){return;}
 pathPin(n);
 let k=pathPair(n.left,n.right,n.height);
 _=pathReserve(k);
 if (status&3u)!=0u{return;}
 let index=atomicAdd(&pathScratch.liveCount,1u);
 pathScratch.slots[index].live=i;
}
fn pathCompatible(a:HistorySample,b:HistorySample,d:vec3f)->bool{
 // Delta lobes cannot be redirected. Smooth patches allow a finite bandwidth
 // on the outgoing side and the same incident chart as normal patch admission.
 let wi=directionalPack(-d)-vec2f(b.patchMean[2],b.patchMean[3]);
 let wo=directionalPack(d)-vec2f(a.patchMean[4],a.patchMean[5]);
 return dot(a.directionOutgoing,d)>select(.98,.99999,a.directionPDF<0.)&&
   dot(b.direction,-d)>select(-.25,.99999,b.directionPDF<0.)&&
   dot(wo,wo)<.01&&dot(wi,wi)<select(1.,.01,b.directionPDF<0.);
}
@compute @workgroup_size(64) fn pathPropose(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=pathStage.params.z{return;}
 let live=atomicLoad(&pathScratch.liveCount);
 let random=pathHash(seed^pathHash(frame.counter)^pathHash(i+17u));
 let mixed=pathStage.params.x>=3u&&live>0u&&pathStage.params.w>=2u&&(random&7u)==7u;
 let join=!mixed&&live>=2u&&pathStage.params.w>=3u&&(random&1u)!=0u;
 let limit=select(min(pointPoolHighWater(),pointPool.capacity),live,join);
 if limit<2u{return;}
 // Retry cheap incompatibilities but trace at most one shadow segment per job.
 for(var attempt=0u;attempt<12u;attempt++){
   let v=pathHash(random+attempt*0x9e3779b9u);
   var l=v%limit;var r=(l+1u+pathHash(v)%(limit-1u))%limit;
   ${
     clustering
       ? `// Try closing an existing seam first. Reverse visibility, both
   // directional lobes and the material sides still require validation.
   if !join&&!mixed&&live>0u&&(random&2u)!=0u&&attempt<4u{
     let seam=clusterSeam(pathScratch.slots[v%live].live);
     l=seam.y;r=seam.x;
   }`
       : ''
   }
   var a:PathNode;var b:PathNode;
   var p:HistorySample;var q:HistorySample;
   if mixed{
     // A path and one patch allow odd-length chains with one new ray.
     let sub=pathScratch.slots[v%live].live;
     if pathNodes[sub].height>=${PATH_HEIGHT}u||!pathAlive(r){continue;}
     let single=r|CHAIN_POINT;
     l=select(sub,single,(random&8u)!=0u);r=select(single,sub,(random&8u)!=0u);
     a=chainReadChild(l);b=chainReadChild(r);
     if a.count==0u||b.count==0u||a.last==b.first{continue;}
     p=pathRead(a.last);q=pathRead(b.first);
   }else if join{
     l=pathScratch.slots[l].live;r=pathScratch.slots[r].live;
     a=pathNodes[l];b=pathNodes[r];
     if max(a.height,b.height)>=${PATH_HEIGHT}u||a.last==b.first{continue;}
     p=pathRead(a.last);q=pathRead(b.first);
   }else{
     if !pathAlive(l)||!pathAlive(r){continue;}
     p=pathRead(l);q=pathRead(r);
     a=pathEvent(l,p);b=pathEvent(r,q);
     if a.count==0u||b.count==0u{continue;}
   }
   let delta=q.position-p.position;
   if dot(delta,delta)<1e-10{continue;}
   let d=normalize(delta);
   if !pathCompatible(p,q,d){continue;}
   let na=directionalNormal(p);
   let nb=directionalNormal(q)*select(1.,-1.,abs(q.directionPDF)==2.);
   if dot(na,d)<=0.||dot(nb,-d)<=0.{continue;}
   var c=pathCompose(l,r,a,b);
   if c.count==0u{continue;}
   let k=pathPair(l,r,c.height);
   if !pathReserve(k){continue;}
   let origin=offsetRay(p.position,na);
   let segment=offsetRay(q.position,nb)-origin;
   if dot(segment,d)<=0.||sceneAnyHit(Ray(origin,normalize(segment)),length(segment)){return;}

   c.seam=-d;
   pathPin(c);
   pathScratch.slots[i].proposal=c;return;
 }
}
` +
  chainShader(clustering, residuals) +
  pathRetention +
  pathPropagation(clustering) +
  (clustering ? clusterShader(residuals) + clusterLighting(residuals) : '');

const pathRetention = /*wgsl*/ `
// A total order, including on empty slots, gives each invocation a unique
// destination. Two columns per bank let us merge both rankings concurrently.
fn pathScore(i:u32,col:u32)->f32{
 if col==0u&&atomicLoad(&pathScratch.slots[i].pinned)!=0u{return 1e35;}
 var mass:f32;var count:u32;
 if col==0u{mass=pathNodes[i].logMass;count=pathNodes[i].count;}
 else{mass=pathScratch.slots[i].proposal.logMass;count=pathScratch.slots[i].proposal.count;}
 return select(-1e35,mass/f32(max(1u,count)),count>0u);
}
fn pathIndex(i:u32,col:u32)->u32{
 if pathStage.params.x==1u||pathStage.params.w==1u{return i;}
 return pathScratch.slots[i].order[pathStage.params.y*2u+col];
}
@compute @workgroup_size(64) fn pathSort(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=pathStage.params.w{return;}
 let span=pathStage.params.x;let start=i/span*span;let other=start^span;
 for(var col=0u;col<2u;col++){
   let index=pathIndex(i,col);
   let sign=select(1.,-1.,col==1u);
   let score=sign*pathScore(index,col);
   var lo=other;var hi=min(other+span,pathStage.params.w);
   while lo<hi{
     let mid=(lo+hi)/2u;let j=pathIndex(mid,col);let s=sign*pathScore(j,col);
     if s<score||(s==score&&j<index){lo=mid+1u;}else{hi=mid;}
   }
   let rank=min(start,other)+(i-start)+(lo-other);
   pathScratch.slots[rank].order[(1u-pathStage.params.y)*2u+col]=index;
 }
}
@compute @workgroup_size(64) fn pathAdmit(@builtin(global_invocation_id) id:vec3u){
 if id.x>=pathStage.params.w{return;}
 let i=pathIndex(id.x,0u);let j=pathIndex(id.x,1u);
 if pathScore(j,1u)<=pathScore(i,0u){return;}
 var n=pathScratch.slots[j].proposal;
 n.generation=pathNodes[i].generation+1u;
 pathNodes[i]=n;
}
`;

const pathPropagation = (clustering: boolean) => /*wgsl*/ `
// Descending heights make all parent outputs available before children run.
// At a shared child choose one transfer, without multiplying correlated votes.
// The low three bits select a direct child of the requesting chain.
// Coalesce concurrent observations of the same point. Probe collisions so
// unrelated points do not compete just because their slot numbers alias.
fn pathWriter(point:u32,claim:bool)->u32{
 let base=pathHash(point)%pathStage.params.w;
 for(var j=0u;j<min(16u,pathStage.params.w);j++){
   let slot=(base+j)%pathStage.params.w;
   let addr=&pathScratch.slots[slot].owner;
   if claim{
     let r=atomicCompareExchangeWeak(addr,0u,point+1u);
     if r.exchanged||r.old_value==point+1u{return slot;}
     if r.old_value==0u{break;}
   }else if atomicLoad(addr)==point+1u{return slot;}
 }
 return pathStage.params.w;
}
// A receiver has one delivered signal even if cluster membership changes.
// Keep it in the same representative edge while that edge is dormant.
@compute @workgroup_size(64) fn pathReceivers(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=pathStage.params.w||pathNodes[i].count==0u{return;}
 let slot=pathWriter(clusterSeam(i).y,true);
 if slot<pathStage.params.w{atomicMax(&pathScratch.slots[slot].receiver,i+1u);}
}
fn pathClaim(point:u32,request:u32){
 let slot=pathWriter(point,true);
 if slot<pathStage.params.w{atomicMax(&pathScratch.slots[slot].writer,request);}
}
fn chainOutput(i:u32,j:u32)->vec3f{
 let t=chains[i].terms[j];return t.direct+t.gain*pathScratch.slots[i].incident;
}
fn chainInput(i:u32,j:u32)->vec3f{
 if j==0u{return pathScratch.slots[i].incident;}
 if (pathNodes[chains[i].terms[j].seam&0x7fffffffu].status&1u)!=0u{return vec3f(0);}
 return chainOutput(i,j-1u);
}
fn chainDirection(i:u32,j:u32)->vec3f{
 if j==0u{return pathScratch.slots[i].incomingDir;}
 return pathNodes[chains[i].terms[j].seam&0x7fffffffu].seam;
}
@compute @workgroup_size(64) fn pathDown(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=pathStage.params.w||pathNodes[i].height!=pathStage.params.x{return;}
 let n=pathNodes[i];if n.count==0u{return;}
 let request=atomicLoad(&pathScratch.slots[i].parent);
 if request==0u&&atomicLoad(&chains[i].folded)!=0u{return;}
 var input:vec3f;var wi:vec3f;var token:u32;var inherited=0u;
 if request!=0u{
   let p=((request&0x7fffffffu)>>3u)-1u;let j=request&7u;
   token=pathScratch.slots[p].token;
   input=chainInput(p,j);wi=chainDirection(p,j);
   inherited=select(1u,pathScratch.slots[p].inherited,j==0u);
   pathScratch.slots[i].proposal.generation=select(chains[p].terms[j].seam&0x7fffffffu,pathScratch.slots[p].proposal.generation,j==0u);
   if (chains[p].terms[j].seam&CHAIN_POINT)!=0u{
     input=.5*(input+chainOutput(p,j+1u));
   }
 }else{
   let source=pathRead(n.first);
   // Freeze the external input for the edit sequence. A point
   // may also be another path's output. Feeding its corrected value back
   // into the next edit would apply that change a second time.
   input=source.contribution;
   if afterEdit(){input=pathScratch.slots[i].middle;}
   token=pathHash(pathStamp(source)^pathHash(source.directionObservations))|1u;
 }
 let stamp=pathScratch.slots[i].proposal.rightStamp;
 if stamp!=0u{token=pathHash(stamp^token)|1u;}
 var fresh=(request==0u||(request&0x80000000u)!=0u)&&token!=n.lastToken&&all(abs(input)<vec3f(1e30));
 if motionStep(){fresh=true;pathNodes[i].lastToken=token;}
 else if beforeEdit(){
   pathScratch.slots[i].middle=input;fresh=true;
 }else if afterEdit(){
   if n.observations>0u{
     pathNodes[i].inputMean=n.inputMean+(input-pathScratch.slots[i].middle);
   }
   pathScratch.slots[i].middle=input;fresh=true;
 }else if fresh{
   pathNodes[i].inputMean=mix(n.inputMean,input,1./(1.+f32(n.observations)));
   pathNodes[i].observations=min(0x7fffffffu,n.observations+1u);
   pathNodes[i].lastToken=token;
 }
 pathScratch.slots[i].token=token;pathScratch.slots[i].incident=input;
 pathScratch.slots[i].send=u32(fresh);
 pathScratch.slots[i].incomingDir=wi;pathScratch.slots[i].inherited=inherited;
 for(var j=0u;j<chains[i].length;j++){
   let t=chains[i].terms[j];let key=((i+1u)<<3u)|j;
   if (t.child&CHAIN_POINT)==0u{
     atomicMax(&pathScratch.slots[t.child].parent,key|select(0u,0x80000000u,fresh));
   }else if fresh&&(j>0u||inherited!=0u||(t.seam&CHAIN_POINT)!=0u){
     let edge=select(t.seam&0x7fffffffu,pathScratch.slots[i].proposal.generation,j==0u);
     let activeInput=(t.seam&CHAIN_POINT)!=0u||(pathNodes[edge].status&1u)==0u;
     if activeInput||motionStep()||beforeEdit()||afterEdit(){
       pathClaim(t.child^CHAIN_POINT,key|select(0u,0x80000000u,activeInput));
     }
   }
 }
}
// A moving edge revises its last incident estimate. It does not
// constitute another trace. Only the selected receiver writes this seam.
fn pathSignal(point:u32,input:vec3f)->vec3f{
 let slot=pathWriter(point,false);
 if slot>=pathStage.params.w{return vec3f(0);}
 let handle=atomicLoad(&pathScratch.slots[slot].receiver);
 if handle==0u{return vec3f(0);}
 let e=handle-1u;
 let previous=pathNodes[e].lastSignal;let known=pathNodes[e].signalValid!=0u;
 pathNodes[e].lastSignal=input;pathNodes[e].signalValid=1u;
 return select(vec3f(0),input-previous,known&&motionStep());
}
fn pathObserved(old:HistorySample,input:vec3f,wi:vec3f)->HistorySample{
 var observation=old;
 let uv=patchUV(old.position,old.faceIdx,old.objectIdx);
 let dir=directionalPack(wi);let wo=directionalPack(old.directionOutgoing);
 observation.patchMean=array<f32,7>(uv.x,uv.y,dir.x,dir.y,wo.x,wo.y,frame.sceneTime);
 observation.patchCov=array<f32,55>();
 observation.contribution=input;
 observation.directionTransport=old.patchGain*input;
 observation.directionUpdates=1u;observation.directionObservations=0u;
 observation.patchEvidence=1.;observation.patchWeight=old.patchWeight/max(1e-30,old.patchEvidence);
 observation.patchWeight2=observation.patchWeight*observation.patchWeight;
 if all(abs(observation.directionTransport)<vec3f(1e30)){
   return patchMerge(old,observation);
 }
 return old;
}
@compute @workgroup_size(64) fn pathApply(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=pathStage.params.w||pathScratch.slots[i].send==0u{return;}
 for(var j=0u;j<chains[i].length;j++){
   let t=chains[i].terms[j];
   if (t.child&CHAIN_POINT)==0u{continue;}
   let point=t.child^CHAIN_POINT;
   let slot=pathWriter(point,false);
   if slot>=pathStage.params.w||(atomicLoad(&pathScratch.slots[slot].writer)&0x7fffffffu)!=(((i+1u)<<3u)|j){continue;}
   ${clustering ? 'if clusterActive(clusterLookup(point,false)){continue;}' : ''}
   let forward=j>0u||pathScratch.slots[i].inherited!=0u;
   var incoming=chainInput(i,j);
   if (t.seam&CHAIN_POINT)!=0u{
     let back=chainOutput(i,j+1u);
     incoming=select(back,.5*(incoming+back),forward);
   }
   if !beforeEdit(){
     let correction=pathSignal(point,incoming);
     if motionStep(){
       pointPoolWrite(point,auxSparseEncode(shiftIncident(pathRead(point),correction)));
       continue;
     }
   }
   if beforeEdit()||afterEdit(){
     if beforeEdit(){pathScratch.slots[slot].proposal.direct=incoming;}
     else{
       let delta=incoming-pathScratch.slots[slot].proposal.direct;
       pointPoolWrite(point,auxSparseEncode(shiftIncident(pathRead(point),delta)));
     }
     continue;
   }
   var value=pathRead(point);
   let edge=select(t.seam&0x7fffffffu,pathScratch.slots[i].proposal.generation,j==0u);
   if forward&&(pathNodes[edge].status&1u)==0u{
     value=pathObserved(value,chainInput(i,j),chainDirection(i,j));
   }
   if (t.seam&CHAIN_POINT)!=0u{
     let h=chainReverse(vec2u(chainLast(chains[i].terms[j+1u].child),point));
     if h!=0u{value=pathObserved(value,chainOutput(i,j+1u),pathNodes[h-1u].seam);}
   }
   pointPoolWrite(point,auxSparseEncode(value));
 }
}
`;
