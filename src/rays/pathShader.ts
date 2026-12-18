import { patchLayout } from '../gaussian';
import { pathProjectionWGSL } from './pathProjection';
import { materialConstraintWGSL } from './materialConstraint';
import { pathGaussianWGSL } from './pathGaussian';
import { temporalWGSL } from './temporal';
import { transportRates, chainRates, clusterRates } from './transportRates';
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
  residuals = false,
  trace?: { capacity: number; vertices: number; balanced: boolean }
) =>
  /*wgsl*/ `
${temporalWGSL}
${pathIdentity}
fn motionStep()->bool{return pathStage.dt!=0.;}
// Leaves refer to two patch anchors. Other nodes refer to two smaller paths.
// The seam stores the direction of incident light at the receiving patch.
// F(L) = direct + gain * L. Visibility is sampled at admission and refreshed for moving seams.
// Normal job counts are 1..65536. The two edit-only phases bracket
// the local material update and reuse dead proposal fields for old values.
fn beforeEdit()->bool{return pathStage.params.z==0u;}
fn afterEdit()->bool{return pathStage.params.z==0xffffffffu;}
struct DeliveredLight{incident:vec3f,product:vec3f}
fn shiftIncident(s:HistorySample,change:DeliveredLight)->HistorySample{
 var out=s;
 // A connectivity change only revises the observations delivered by paths.
 // Keep independently traced light when the last incoming link goes dark.
 let pathFraction=min(1.,f32(s.directionUpdates-min(s.directionUpdates,s.directionObservations))/max(1e-30,s.patchEvidence));
 let weight=select(1.,pathFraction,motionStep());
 let delta=weight*change.incident;
 let value=s.contribution+delta;
 let transport=s.directionTransport+weight*change.product;
 if all(abs(value)<vec3f(1e18))&&all(abs(transport)<vec3f(1e30)){
   out.contribution=value;out.directionTransport=transport;
   out.transmitLight+=s.transmitMass*weight*change.product;
   if afterEdit(){out.trend=array<f32,16>();}
   if motionStep()&&s.trend[15]>0.&&pathStage.dt>0.{
     // Amend the last velocity observation rather than counting another.
     // For a new residual d the variance correction is
     // 2*a*d*(x-mean) + a*(1-a)*d*d, where a is its weight.
     let a=1./s.trend[15];
     for(var k=0u;k<3u;k++){
       let shift=weight*change.product[k];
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
${pathGaussianWGSL}
${materialConstraintWGSL}
${pathProjectionWGSL}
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
 distribution:PathGaussian,
 seamStats:vec4f, // receiver angular covariance xx,xy,yy and visibility fraction
 lastProduct:vec3f, optical:u32,
 donorUV:vec2f, exitVariance:f32, inputVariance:f32,
 shiftHistory:vec4f, // xyz last chart adjustment, w validity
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
struct PathScratch {liveCount:atomic<u32>,regroup:atomic<u32>,groupsY:u32,groupsZ:u32,slots:array<PathSlot>}
const BALANCED_PATHS=${!!trace?.balanced};
// Before pathReceivers the writer column is free on non-motion frames.
// Hash each optical seam to a small tournament. Compare existing and
// proposed records jointly, with stable index tie breaking.
fn pathTournament(i:u32,col:u32,kind:u32,mass:f32,count:u32)->vec2u{
 let size=pathStage.params.w/16u;
 let bucket=(kind-1u)*size+pathHash(i+col*65536u)%max(1u,size);
 let score=u32(clamp(24576.+512.*mass/f32(max(1u,count)),1.,32767.));
 let ticket=(score<<17u)|((1u-col)<<16u)|(65535u-i);
 return vec2u(bucket,ticket);
}
fn pathCompete(i:u32,col:u32,kind:u32,mass:f32,count:u32){
 if !BALANCED_PATHS||pathStage.params.w<16u||kind==0u||count==0u{return;}
 let t=pathTournament(i,col,kind,mass,count);
 atomicMax(&pathScratch.slots[t.x].writer,t.y);
}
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
 n.generation=pathStamp(s);n.distribution=pathMaterialDistribution(s);
 // Use the same scalar importance as patch fitting, normalized for sample count.
 n.inputVariance=max(0.,(pathCov(s,7u,7u)+pathCov(s,8u,8u)+pathCov(s,9u,9u))/3.);
 n.exitVariance=n.inputVariance*dot(n.gain,n.gain)/3.;
 n.logMass=log(max(1e-30,s.patchWeight/max(1e-30,s.patchEvidence)));
 return n;
}
// Probe one standard deviation along the dominant spatial coordinate.
 // Clip both offsets to the anchor triangle. Never broaden a delta event.
fn seamOffset(s:HistorySample,limit:f32)->vec3f{
 if s.directionPDF<0.||s.directionUpdates<2u{return vec3f(0);}
 let f=faces[s.faceIdx];let uv=patchUV(s.position,s.faceIdx,s.objectIdx);
 let du=(models[s.objectIdx].world*vec4f(f.e1,0)).xyz;
 let dv=(models[s.objectIdx].world*vec4f(f.e2,0)).xyz;
 let sx=pathCov(s,0u,0u);let sy=pathCov(s,1u,1u);
 let second=sx*dot(du,du)<sy*dot(dv,dv);
 let axis=select(du,dv,second);
 let space=min(select(uv.x,uv.y,second),1.-uv.x-uv.y);
 let sigma=sqrt(max(0.,select(sx,sy,second)));
 return axis*max(0.,min(.95*space,min(sigma,limit/max(1e-20,length(axis)))));
}
fn seamVisibility(p:HistorySample,q:HistorySample,a:vec3f,segment:vec3f)->f32{
 let center=select(1.,0.,sceneAnyHit(Ray(a,normalize(segment)),length(segment)));
 if p.directionPDF<0.||q.directionPDF<0.{return center;}
 let limit=.005*length(segment);let x=seamOffset(p,limit);let y=seamOffset(q,limit);
 if max(dot(x,x),dot(y,y))<1e-12{return center;}
 var visibility=.5*center;
 for(var k=0u;k<2u;k++){
   let sign=select(-1.,1.,k==1u);let edge=segment+sign*(y-x);
   if !sceneAnyHit(Ray(a+sign*x,normalize(edge)),length(edge)){visibility+=.25;}
 }
 return visibility;
}
fn pathCompose(l:u32,r:u32,a:PathNode,b:PathNode,d:vec3f)->PathNode{
 var n:PathNode;
 n.left=l;n.right=r;n.leftStamp=a.generation;n.rightStamp=b.generation;
 n.first=a.first;n.last=b.last;n.count=a.count+b.count;n.height=max(a.height,b.height)+1u;
 n.distribution=pathJoin(a.distribution,b.distribution,d);
 n.seamStats=vec4f(seamCovariance(a.distribution,b.distribution,d),1.);
 n.inputVariance=a.inputVariance;
 n.exitVariance=a.exitVariance*dot(b.gain,b.gain)/3.;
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
 var status=n.status&1u;var visibility=n.seamStats.w;
 let candidate=pathStage.moved==1u&&atomicExchange(&pathScratch.slots[i].writer,0u)!=0u;
 if pathStage.moved==2u||candidate{
   let p=pathRead(a.last);let q=pathRead(b.first);
   let shift=donorShift(p,q);
   let donor=shiftedOrigin(p,shift);
   let delta=q.position-donor;let d=normalize(delta);
   let na=directionalNormal(p);
   let nb=pathReceiverNormal(q,-d);
   if dot(delta,delta)<1e-10||dot(na,d)<=0.||dot(nb,-d)<=0.||!pathCompatible(p,q,d){
     pathNodes[i].count=0u;return;
   }
   let origin=offsetRay(donor,na);pathNodes[i].donorUV=shift;let segment=offsetRay(q.position,nb)-origin;
   visibility=0.;if dot(segment,d)>0.{visibility=seamVisibility(p,q,origin,segment);}
   status=u32(visibility==0.);
   pathNodes[i].seam=-d;
 }
 let children=a.status|b.status;
 if (children&3u)!=0u{status|=2u;}
 if visibility!=n.seamStats.w||status!=(n.status&3u)||(children&4u)!=0u{
   status|=4u;pathNodes[i].trend=array<f32,16>();pathNodes[i].solved=0u;
 }
 pathNodes[i].status=status;
 // Zero only the input across this seam. The suffix still emits light.
 var incoming=a;
 incoming.exitVariance*=visibility*visibility;
 incoming.direct*=visibility;incoming.gain*=visibility;
 let c=pathCompose(n.left,n.right,incoming,b,-pathNodes[i].seam);
 pathNodes[i].distribution=c.distribution;
 pathNodes[i].exitVariance=c.exitVariance;pathNodes[i].inputVariance=c.inputVariance;
 pathNodes[i].seamStats=vec4f(c.seamStats.xyz,visibility);
 pathNodes[i].count=c.count;if c.count==0u{return;}
 pathNodes[i].gain=c.gain;pathNodes[i].direct=c.direct;pathNodes[i].logMass=c.logMass;
 if beforeEdit()||afterEdit(){return;}
 if !motionStep()&&(status&3u)==0u{pathCompete(i,0u,n.optical,c.logMass,c.count);}
 pathPin(n);
 let k=pathPair(n.left,n.right,n.height);
 _=pathReserve(k);
 if (status&3u)!=0u{return;}
 // Until pathReceivers, parent is free. Count live seam incidences in a
 // hashed degree table. Collisions only affect proposal frequency.
 atomicAdd(&pathScratch.slots[pathHash(a.last)%pathStage.params.w].parent,1u);
 atomicAdd(&pathScratch.slots[pathHash(b.first)%pathStage.params.w].parent,1u);
 let index=atomicAdd(&pathScratch.liveCount,1u);
 pathScratch.slots[index].live=i;
}
fn pathReceiverNormal(s:HistorySample,wi:vec3f)->vec3f{
 let n=directionalNormal(s);
 return n*select(1.,-1.,select(abs(s.directionPDF)==2.,dot(n,wi)<0.,splitGlass(s)));
}
fn pathCompatible(a:HistorySample,b:HistorySample,d:vec3f)->bool{
 // Delta lobes cannot be redirected. Smooth patches allow a finite bandwidth
 // on the outgoing side and the same incident chart as normal patch admission.
 let wi=directionalPack(-d)-vec2f(b.patchMean[2],b.patchMean[3]);
 let wo=directionalPack(d)-vec2f(a.patchMean[4],a.patchMean[5]);
 return dot(a.directionOutgoing,d)>select(.98,.99999,a.directionPDF<0.)&&
   (splitGlass(b)||(dot(b.direction,-d)>select(-.25,.99999,b.directionPDF<0.)&&
   dot(wi,wi)<select(1.,.01,b.directionPDF<0.)))&&dot(wo,wo)<.01&&
   pathDeltaFits(a,a.direction,d)&&pathDeltaFits(b,-d,b.directionOutgoing);
}
${
  trace
    ? `
// Read the last batch’s admission handles, cleared before each
// dispatch. A camera path travels from receiver to donor, light travels back.
fn pathTracedPair(v:u32)->vec2u{
 let base=1u+rescueInput.metadata.x+rescueInput.metadata.y;
 let slot=v%${trace.capacity}u;
 let receiver=cacheOwnerPacked(base+slot);
 let donor=cacheOwnerPacked(base+${trace.capacity}u+slot*${trace.vertices - 1}u);
 let points=vec2u(donor,receiver)>>vec2u(2);
 if (donor&3u)!=1u||(receiver&3u)!=1u||any(points==vec2u(0))||points.x==points.y{return vec2u(0);}
 return points;
}`
    : ''
}
@compute @workgroup_size(64) fn pathPropose(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=pathStage.params.z{return;}
 let live=atomicLoad(&pathScratch.liveCount);
 let random=pathHash(seed^pathHash(frame.counter)^pathHash(i+17u));
 let mixed=pathStage.params.x>=3u&&live>0u&&pathStage.params.w>=2u&&(random&7u)==7u;
 let join=!mixed&&live>=2u&&pathStage.params.w>=3u&&(random&1u)!=0u;
 let limit=select(min(pointPoolHighWater(),pointPool.capacity),live,join);
 if limit<2u{return;}
 // Weighted reservoir over cheap, valid joins. Only the selected proposal
 // incurs a scene traversal. This distribution schedules cache construction,
 // never scales the light transported across the selected edge.
 var chosen:PathNode;var origin=vec3f(0);var segment=vec3f(0);
 var total=0.;var reserved=false;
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
   ${
     trace
       ? `// Random pairs almost never align with a delta lobe. Try consecutive
   // retained hits first. A folded or displaced segment is still subject
   // to all the direction, side, visibility and lifetime tests below.
   var traced=false;
   if !mixed&&!join&&attempt<2u{
      let hint=pathTracedPair(pathHash(v^0xc7ef113du));
      if hint.x!=0u{
        let pair=hint-vec2u(1);
        if pathAlive(pair.x)&&pathAlive(pair.y){
          if bitcast<f32>(pointPoolRecordWord(pair.x,${patchLayout(words).direction + 3}u))<0.||
             bitcast<f32>(pointPoolRecordWord(pair.y,${patchLayout(words).direction + 3}u))<0.{
            l=pair.x;r=pair.y;traced=true;
          }
        }
      }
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
   let shift=donorShift(p,q);
   let donor=shiftedOrigin(p,shift);
   let delta=q.position-donor;
   if dot(delta,delta)<1e-10{continue;}
   let d=normalize(delta);
   if !pathCompatible(p,q,d){continue;}
   let na=directionalNormal(p);
   let nb=pathReceiverNormal(q,-d);
   if dot(na,d)<=0.||dot(nb,-d)<=0.{continue;}
   // Prefer a compatible traced delta pair or a pair of discrete events.
   // Reserve early so another lane can try the next unclaimed seam.
   let discrete=${trace ? 'traced||' : ''}(p.directionPDF<0.&&q.directionPDF<0.);
   if discrete{
     let key=pathPair(l,r,1u+max(a.height,b.height));
     if !pathReserve(key){continue;}
   }
   let mismatch=pathMismatch(a.distribution,b.distribution,d);
   if !(mismatch>=0.){continue;}
   let transfer=exp(clamp((a.logMass+b.logMass)/f32(a.count+b.count),-8.,4.));
   let alignment=dot(na,d)*dot(nb,-d);
   let leftDegree=atomicLoad(&pathScratch.slots[pathHash(a.last)%pathStage.params.w].parent);
   let rightDegree=atomicLoad(&pathScratch.slots[pathHash(b.first)%pathStage.params.w].parent);
   let diversity=inverseSqrt((1.+f32(leftDegree))*(1.+f32(rightDegree)));
   let uncertainty=1.+min(1.,sqrt(max(0.,a.exitVariance))/(.01+length(a.direct)));
   let w=.001+alignment*transfer*diversity*uncertainty/(1.+mismatch);
   total+=w;
   let u=f32(pathHash(v^0x85ebca6bu)>>8u)/16777216.;
   if !discrete&&u*total>=w{continue;}
   var c=pathCompose(l,r,a,b,d);
   if c.count==0u{continue;}
   c.donorUV=shift;
   let start=offsetRay(donor,na);
   let link=offsetRay(q.position,nb)-start;
   if dot(link,d)<=0.{continue;}
   if BALANCED_PATHS{
     if p.directionPDF<0.||q.directionPDF<0.{c.optical=select(1u,2u,p.directionPDF== -2.||q.directionPDF== -2.);}
   }
   origin=start;segment=link;c.seam=-d;chosen=c;
   if discrete{reserved=true;break;}
 }
 if chosen.count==0u||(!reserved&&!pathReserve(pathPair(chosen.left,chosen.right,chosen.height))){return;}
 let visibility=seamVisibility(pathRead(chainLast(chainChild(chosen,false))),pathRead(chainFirst(chainChild(chosen,true))),origin,segment);
 if visibility==0.{return;}
 if visibility<1.{
   let b=chainReadChild(chainChild(chosen,true));
   chosen.exitVariance*=visibility*visibility;
   chosen.gain*=visibility;chosen.direct=mix(b.direct,chosen.direct,visibility);
 }
 chosen.seamStats.w=visibility;
 pathCompete(i,1u,chosen.optical,chosen.logMass,chosen.count);
 pathPin(chosen);
 pathScratch.slots[i].proposal=chosen;
}
` +
  transportRates +
  chainRates(clustering) +
  (clustering ? clusterRates : '') +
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
 var score=mass/f32(max(1u,count));
 if BALANCED_PATHS&&pathStage.params.w>=16u&&count>0u{
   var kind=0u;if col==0u{kind=pathNodes[i].optical;}else{kind=pathScratch.slots[i].proposal.optical;}
   if kind!=0u{
     let t=pathTournament(i,col,kind,mass,count);
     if atomicLoad(&pathScratch.slots[t.x].writer)==t.y{score+=1024.;}
   }
 }
 return select(-1e35,score,count>0u);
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
 let i=id.x;if i>=pathStage.params.w{return;}
 ${
   clustering
     ? `// Compare exact directed seams, including availability for reciprocal
 // feedback. The vote fields hold last frame's endpoint handles.
 if i==0u{pathScratch.groupsY=1u;pathScratch.groupsZ=1u;}
 let pair=clusterTopology(i);
 let old=vec2u(atomicLoad(&clusters[i].vote),atomicLoad(&clusters[i+pathStage.params.w].vote));
 if pathStage.params.x!=0u||any(old!=pair){
    if pathStage.params.x==0u{
       clusterTouch(old);clusterTouch(pair);
       atomicAdd(&chains[0].folded,1u);
    }
    atomicStore(&pathScratch.regroup,(2u*pathStage.params.w+63u)/64u);
 }`
     : ''
 }
 // Proposal traversal ended at the previous dispatch boundary.
 atomicStore(&pathScratch.slots[i].parent,0u);
 if BALANCED_PATHS{atomicStore(&pathScratch.slots[i].writer,0u);}
 if pathNodes[i].count==0u{return;}
 let endpoints=clusterSeam(i);
 let s=pathRead(endpoints.x);
 let fit=exitAdjustment(s,pathNodes[i].donorUV,-pathNodes[i].seam,pathNodes[i].seamStats.xyz);
 let shift=fit.shift;
 // The proposal has retired. Its velocity words carry the frozen
 // cross moments across the update barrier, avoiding donor read races.
 pathScratch.slots[i].proposal.trend=fit.moments;
 pathScratch.slots[i].proposal.seamStats=vec4f(shift,0.);
 // The frame secant includes changes to chart pose, fitted slope and
 // specular hit. Never differentiate across a new or obstructed edge.
 let prev=pathNodes[i].shiftHistory;
 var rate=vec3f(0);
 if motionStep()&&prev.w>0.&&(pathNodes[i].status&7u)==0u&&abs(pathStage.dt)>1e-6{
   rate=(shift-prev.xyz)/pathStage.dt;
 }
 pathScratch.slots[i].proposal.shiftHistory=vec4f(rate,0);
 pathNodes[i].shiftHistory=vec4f(shift,select(0.,1.,(pathNodes[i].status&3u)==0u));
 let slot=pathWriter(endpoints.y,true);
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
 return chainOutput(i,j-1u)*pathNodes[chains[i].terms[j].seam&0x7fffffffu].seamStats.w;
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
fn pathSignal(point:u32,input:vec3f,product:vec3f)->DeliveredLight{
 let slot=pathWriter(point,false);
 if slot>=pathStage.params.w{return DeliveredLight();}
 let handle=atomicLoad(&pathScratch.slots[slot].receiver);
 if handle==0u{return DeliveredLight();}
 let e=handle-1u;
 var change:DeliveredLight;
 if pathNodes[e].signalValid!=0u&&motionStep(){
   change.incident=input-pathNodes[e].lastSignal;
   change.product=product-pathNodes[e].lastProduct;
 }
 pathNodes[e].lastSignal=input;pathNodes[e].lastProduct=product;pathNodes[e].signalValid=1u;
 return change;
}
fn pathObserved(old:HistorySample,input:vec3f,wi:vec3f,e:u32)->HistorySample{
 var observation=old;
 let uv=patchUV(old.position,old.faceIdx,old.objectIdx);
 let dir=directionalPack(wi);let wo=directionalPack(old.directionOutgoing);
 observation.patchMean=array<f32,7>(uv.x,uv.y,dir.x,dir.y,wo.x,wo.y,frame.sceneTime);
 observation.patchCov=array<f32,55>();
 let cov=pathNodes[e].seamStats.xyz;
 observation.patchCov[19]=cov.x;observation.patchCov[20]=cov.y;observation.patchCov[27]=cov.z;
 let moments=pathScratch.slots[e].proposal.trend;
 for(var c=0u;c<3u;c++){
    observation.patchCov[24u+c]=moments[c];observation.patchCov[31u+c]=moments[3u+c];
 }
 for(var c=0u;c<6u;c++){observation.patchCov[49u+c]=moments[6u+c];}
 observation.contribution=input;
 observation.patchGain=pathMaterialGain(old,wi,old.directionOutgoing);
 observation.directionTransport=observation.patchGain*input;
 if old.directionPDF<0.{
   // Re-evaluating a chosen branch is not a new Fresnel trial.
   observation.directionTransport+=pathOtherLight(old,wi);
   if dot(directionalNormal(old),wi)<0.{observation.transmitLight=observation.patchGain*input;}
   observation.patchGain=old.patchGain;
 }
 observation.directionUpdates=1u;observation.directionObservations=0u;
 observation.patchEvidence=1.;observation.patchWeight=old.patchWeight/max(1e-30,old.patchEvidence);
 if any(observation.patchGain!=old.patchGain){
   observation.patchWeight=max(max(observation.patchGain.x,observation.patchGain.y),observation.patchGain.z);
 }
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
   var value=pathRead(point);
   var incoming=chainInput(i,j);
   let gain=pathMaterialGain(value,chainDirection(i,j),value.directionOutgoing);
   var product=gain*incoming;
   var delta=DeliveredLight();
   // Local material changes have already rescaled the patch. Transfer
   // only the incident change through the new BSDF, once per direction.
   if beforeEdit(){pathScratch.slots[slot].proposal.lastSignal=incoming;}
   if afterEdit(){
     delta.incident=incoming-pathScratch.slots[slot].proposal.lastSignal;
     delta.product=gain*delta.incident;
   }
   if (t.seam&CHAIN_POINT)!=0u{
     let back=chainOutput(i,j+1u);
     let wi=-pathNodes[chains[i].terms[j+1u].seam&0x7fffffffu].seam;
     let reverseGain=pathMaterialGain(value,wi,value.directionOutgoing);
     if beforeEdit(){pathScratch.slots[slot].proposal.distribution.mean=vec4f(back,0);}
     if afterEdit(){
       let diff=back-pathScratch.slots[slot].proposal.distribution.mean.xyz;
       delta.incident=select(diff,.5*(delta.incident+diff),forward);
       delta.product=select(reverseGain*diff,.5*(delta.product+reverseGain*diff),forward);
     }
     incoming=select(back,.5*(incoming+back),forward);
     product=select(reverseGain*back,.5*(product+reverseGain*back),forward);
   }
   if beforeEdit(){continue;}
   let correction=pathSignal(point,incoming,product);
   if motionStep()||afterEdit(){
     if motionStep(){delta=correction;}
     pointPoolWrite(point,auxSparseEncode(shiftIncident(value,delta)));
     continue;
   }
   let edge=select(t.seam&0x7fffffffu,pathScratch.slots[i].proposal.generation,j==0u);
   if forward&&(pathNodes[edge].status&1u)==0u{
     value=pathObserved(value,chainInput(i,j),chainDirection(i,j),edge);
   }
   if (t.seam&CHAIN_POINT)!=0u{
     let h=chainReverse(vec2u(chainLast(chains[i].terms[j+1u].child),point));
     if h!=0u{value=pathObserved(value,chainOutput(i,j+1u),pathNodes[h-1u].seam,h-1u);}
   }
   pointPoolWrite(point,auxSparseEncode(value));
 }
}
`;
