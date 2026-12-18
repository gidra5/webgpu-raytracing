// A cached binary link certifies one seam. Its lighting solve can unpack
// several adjacent children without making additional visibility queries.
export const CHAIN_BYTES = 16 + 8 * 32;
export const chainShader = (
  clustering: boolean,
  residuals = false
) => /*wgsl*/ `
const CHAIN_POINT=0x80000000u;
struct ChainItem {
 gain:vec3f,child:u32,
 direct:vec3f,seam:u32,
}
struct PathChain {
 edges:array<atomic<u32>,2>,folded:atomic<u32>,length:u32,
 terms:array<ChainItem,8>,
}
fn chainChild(n:PathNode,right:bool)->u32{
 return select(n.left,n.right,right)|select(0u,CHAIN_POINT,n.height==1u);
}
fn chainFirst(child:u32)->u32{
 if (child&CHAIN_POINT)!=0u{return child^CHAIN_POINT;}
 return pathNodes[child].first;
}
fn chainLast(child:u32)->u32{
 if (child&CHAIN_POINT)!=0u{return child^CHAIN_POINT;}
 return pathNodes[child].last;
}
fn clusterSeam(i:u32)->vec2u{
 let n=pathNodes[i].height;let tag=select(0u,CHAIN_POINT,n==1u);
 return vec2u(chainLast(pathNodes[i].left|tag),chainFirst(pathNodes[i].right|tag));
}
fn chainReadChild(child:u32)->PathNode{
 if (child&CHAIN_POINT)==0u{return pathNodes[child];}
 let p=child^CHAIN_POINT;
 if pathAlive(p){return pathEvent(p,pathRead(p));}
 return PathNode();
}
// Reverse transport needs an independently verified directed link. When
// clustering is active its existing exact edge index answers this query.
@compute @workgroup_size(64) fn chainIndex(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=pathStage.params.w||pathNodes[i].count==0u||(pathNodes[i].status&1u)!=0u{return;}
 let pair=clusterSeam(i);
 let base=pathPair(pair.x,pair.y,1u)%(2u*pathStage.params.w);
 for(var k=0u;k<min(32u,2u*pathStage.params.w);k++){
   let v=(base+k)%(2u*pathStage.params.w);
   let r=atomicCompareExchangeWeak(&chains[v>>1u].edges[v&1u],0u,i+1u);
   if r.exchanged||r.old_value==0u{return;}
   if all(clusterSeam(r.old_value-1u)==pair){return;}
 }
}
fn chainReverse(pair:vec2u)->u32{
 ${
   clustering
     ? 'return clusterEdge(pair,0u);'
     : `
 let base=pathPair(pair.x,pair.y,1u)%(2u*pathStage.params.w);
 for(var k=0u;k<min(32u,2u*pathStage.params.w);k++){
   let v=(base+k)%(2u*pathStage.params.w);
   let h=atomicLoad(&chains[v>>1u].edges[v&1u]);
   if h==0u{return 0u;}
   if all(clusterSeam(h-1u)==pair){return h;}
 }
 return 0u;`
 }
}
fn chainTerm(child:u32,previous:u32,next:u32)->ChainItem{
 if (child&CHAIN_POINT)==0u{
   let end=chains[child].length-1u;
   var result=chains[child].terms[end];
   if next!=0xffffffffu{
      result.direct+=pathScratch.slots[next].proposal.seamStats.xyz;
   }
   return result;
 }
 let p=child^CHAIN_POINT;
 ${
   clustering
     ? `
 let v=clusterLookup(p,false);
 if clusterActive(v){
   if next!=0xffffffffu{return ChainItem(vec3f(0),child,clusterDirectionalExit(v,-pathNodes[next].seam)+pathScratch.slots[next].proposal.seamStats.xyz,0u);}
   return ChainItem(vec3f(0),child,clusterExit(v),0u);
 }
 `
     : ''
 }
 let s=pathRead(p);
 var wi=s.direction;var wo=s.directionOutgoing;
 if previous!=0xffffffffu{wi=pathNodes[previous].seam;}
 if next!=0xffffffffu{wo=-pathNodes[next].seam;}
 if previous==0xffffffffu&&splitGlass(s){return ChainItem(vec3f(0),child,s.directionDirect+s.directionTransport,0u);}
 let gain=pathMaterialGain(s,wi,wo);
 var direct=s.directionDirect+pathOtherLight(s,wi);
 if next!=0xffffffffu{direct+=pathScratch.slots[next].proposal.seamStats.xyz;}
 ${
   residuals
     ? `
 if !beforeEdit()&&!afterEdit()&&!motionStep(){
   let center=s.directionDirect+s.directionTransport;
   return ChainItem(gain,child,direct+residualPoint(p,center)-center,0u);
 }`
     : ''
 }
 return ChainItem(gain,child,direct,0u);
}
fn chainStamp(child:u32)->u32{
 if (child&CHAIN_POINT)==0u{return pathScratch.slots[child].proposal.rightStamp;}
 ${
   clustering
     ? `
 let v=clusterLookup(child^CHAIN_POINT,false);
 if clusterActive(v){return clusters[clusters[v].root].stamp;}
 `
     : ''
 }
 return 0u;
}
@compute @workgroup_size(64) fn chainBuild(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=pathStage.params.w||pathNodes[i].height!=pathStage.params.x||pathNodes[i].count==0u{return;}
 let n=pathNodes[i];
 var child:array<u32,8>;var seam:array<u32,8>;
 child[0]=chainChild(n,false);child[1]=chainChild(n,true);seam[1]=i;
 var count=2u;
 // Expand the tallest child first. Unexpanded subpaths cost just one slot.
 while count<min(8u,pathStage.params.y){
   var best=0u;var height=0u;
   for(var j=0u;j<count;j++){
     let c=child[j];if (c&CHAIN_POINT)!=0u{continue;}
     if pathNodes[c].height>height{height=pathNodes[c].height;best=j;}
   }
   if height==0u{break;}
   let c=child[best];let sub=pathNodes[c];
   for(var j=count;j>best+1u;j--){child[j]=child[j-1u];seam[j]=seam[j-1u];}
   child[best]=chainChild(sub,false);child[best+1u]=chainChild(sub,true);
   seam[best+1u]=c;count++;
   atomicStore(&chains[c].folded,1u);
 }
 chains[i].length=count;
 var terms:array<ChainItem,8>;var upper:array<vec3f,8>;var returnGain:array<vec3f,8>;
 var reverse=0u;var stamp=0u;
 for(var j=0u;j<count;j++){
   let c=child[j];
   var next=0xffffffffu;if j+1u<count{next=seam[j+1u];}
   let t=chainTerm(c,select(0xffffffffu,seam[j],j>0u),next);
   terms[j]=ChainItem(t.gain,c,t.direct,seam[j]);
   let token=chainStamp(c);if token!=0u{stamp=pathHash(stamp^token^j)|1u;}
   if j>0u{
     if (pathNodes[seam[j]].status&1u)!=0u{continue;}
     let pair=vec2u(chainLast(c),chainFirst(child[j-1u]));
     // A nested path may already have its own feedback loop. Only skip a
     // new back-link when one of its endpoints uses a solved cluster exit.
     ${clustering ? 'if clusterActive(clusterLookup(pair.x,false))||clusterActive(clusterLookup(pair.y,false)){continue;}' : ''}
     let backEdge=chainReverse(pair);
     if backEdge!=0u&&pathNodes[backEdge-1u].seamStats.w==1.&&pathNodes[seam[j]].seamStats.w==1.{
       let k=j-1u;
       reverse|=1u<<k;
       returnGain[k]=terms[k].gain;
       if (child[k]&CHAIN_POINT)!=0u{
         let s=pathRead(child[k]^CHAIN_POINT);
         returnGain[k]=pathMaterialGain(s,pathNodes[backEdge-1u].seam,-pathNodes[seam[j]].seam);
       }
     }
   }
 }
 // Solve Y_j = D_j + G_j * mean(Y_{j-1}, optional Y_{j+1}).
 // Y_{-1} is the incoming light. Eliminate the lower diagonal, retaining
 // an affine dependence on that input for every intermediate result.
 for(var attempt=0u;attempt<2u;attempt++){
   var bias=vec3f(0);var slope=vec3f(1);var back=vec3f(0);var ok=true;
   for(var j=0u;j<count;j++){
     let feedback=(reverse&(1u<<j))!=0u;
     let w=terms[j].gain*select(1.,.5,feedback);
     let forward=w*select(1.,pathNodes[seam[j]].seamStats.w,j>0u);
     let denom=vec3f(1)-forward*back;
     if !all(denom>vec3f(.0001)){ok=false;break;}
     bias=(terms[j].direct+forward*bias)/denom;slope=forward*slope/denom;
     back=select(vec3f(0),.5*returnGain[j]/denom,feedback);upper[j]=back;
     chains[i].terms[j]=ChainItem(slope,child[j],bias,seam[j]|select(0u,CHAIN_POINT,feedback));
   }
   if ok{
     for(var j=count-1u;j>0u;j--){
       let t=chains[i].terms[j];let k=j-1u;
       chains[i].terms[k].direct+=upper[k]*t.direct;
       chains[i].terms[k].gain+=upper[k]*t.gain;
     }
     for(var j=0u;j<count;j++){
       let t=chains[i].terms[j];
       if !all(abs(t.direct)<vec3f(1e30))||!all(abs(t.gain)<vec3f(1e30)){ok=false;}
     }
     if ok{break;}
   }
   // Revert to forward composition for a singular or non-finite loop.
   reverse=0u;
 }
 if reverse!=0u{
   stamp=pathHash(stamp^reverse);
   for(var j=0u;j<count;j++){
     let s=pathRead(chainFirst(child[j]));
     stamp=pathHash(stamp^pathStamp(s)^pathHash(s.directionObservations))|1u;
   }
 }
 // Track the solved operator, including reverse links and nested solves.
 let end=count-1u;let solved=chains[i].terms[end];
 let incident=pathRead(n.first).contribution;
 let radiance=solved.direct+solved.gain*incident;
 if motionStep()&&n.solved!=0u{
   let velocity=chainVelocity(terms,returnGain,count,reverse,incident);
   let estimate=temporalRates(n.solvedGain,n.solvedRadiance,solved.gain,radiance,n.trend,pathStage.dt,velocity.gain,velocity.light,velocity.valid);
   pathNodes[i].trend=estimate.trend;
   chains[i].terms[end].gain=estimate.gain;
   chains[i].terms[end].direct=estimate.light-estimate.gain*incident;
 }else if afterEdit(){pathNodes[i].trend=array<f32,16>();}
 ${
   residuals
     ? `
 if !beforeEdit()&&!afterEdit()&&!motionStep(){
   let index=pointPool.capacity+i;
   let key=max(1u,pathHash(n.generation^pathHash(n.rightStamp)^n.status));
   let probe=graphResidual[n.last];
   var stats=graphResidual[index];
   if stats.stamp!=key{stats=Residual();stats.stamp=key;}
   if probe.probability>0.&&probe.stamp==residualKey(n.last){
     stats=residualUpdate(stats,key,radiance,probe.latest-radiance,1u);
     stats.latest=probe.latest;stats.probability=probe.probability;
   }
   graphResidual[index]=stats;
   let corrected=residualCalibrate(stats,radiance);
   chains[i].terms[end].direct+=corrected-radiance;
   if stats.count>0u{stamp=pathHash(stamp^stats.count)|1u;}
 }`
     : ''
 }
 pathNodes[i].solvedGain=solved.gain;pathNodes[i].solvedRadiance=${residuals ? 'chains[i].terms[end].direct+chains[i].terms[end].gain*incident' : 'radiance'};
 pathNodes[i].solved=1u;
 pathScratch.slots[i].proposal.rightStamp=stamp;
}
`;
