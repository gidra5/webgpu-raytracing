// Differentiate the same elimination used by chainBuild. A dual number
// carries an affine (slope, intercept) operator and both derivatives. For
// the scalar RGB channels, A dY = dD + dT Y uses the original pivots.
export const chainRates = (clusters: boolean) => /*wgsl*/ `
struct OperatorRate { gain:vec3f, light:vec3f, valid:bool }
fn leafRate(child:u32,weight:vec3f)->OperatorRate{
 if (child&CHAIN_POINT)==0u{
   let v=pathNodes[child];
   let dg=vec3f(v.trend[0],v.trend[1],v.trend[2]);
   let dl=vec3f(v.trend[3],v.trend[4],v.trend[5]);
   return OperatorRate(dg,dl-dg*pathRead(v.first).contribution,v.trend[15]>0.);
 }
 let point=child^CHAIN_POINT;
 ${
   clusters
     ? `
 let vertex=clusterLookup(point,false);
 if clusterActive(vertex){
   let head=atomicLoad(&clusters[vertex].head)-1u;
   return OperatorRate(vec3f(0),pathScratch.slots[head].proposal.lastSignal,
     pathScratch.slots[head].proposal.signalValid==1u);
 }`
     : ''
 }
 let s=pathRead(point);
 let derivative=vec3f(s.trend[0],s.trend[1],s.trend[2])+s.previousGain;
 return OperatorRate(scaledRate(s,weight),patchSourceRate(s,derivative),s.trend[15]>0.);
}
fn chainVelocity(terms:array<ChainItem,8>,returnGain:array<vec3f,8>,count:u32,reverse:u32,incident:vec3f)->OperatorRate{
 var back=vec3f(0);var db=vec3f(0);
 var bias=vec3f(0);var slope=vec3f(1);
 var dBias=vec3f(0);var dSlope=vec3f(0);
 for(var j=0u;j<count;j++){
    let t=terms[j];
    let velocity=leafRate(t.child,t.gain);
    if !velocity.valid{return OperatorRate();}
    let feedback=(reverse&(1u<<j))!=0u;
    let scale=select(1.,.5,feedback)*select(1.,pathNodes[t.seam].seamStats.w,j>0u);
    let f=t.gain*scale;let df=velocity.gain*scale;
    let denom=vec3f(1)-f*back;
    if !all(denom>vec3f(.0001)){return OperatorRate();}
    let d=-(df*back+f*db);
    var source=velocity.light;
    if j+1u<count{source+=pathScratch.slots[terms[j+1u].seam].proposal.shiftHistory.xyz;}
    let nextBias=(t.direct+f*bias)/denom;
    let nextSlope=f*slope/denom;
    dBias=(source+df*bias+f*dBias-nextBias*d)/denom;
    dSlope=(df*slope+f*dSlope-nextSlope*d)/denom;
    back=vec3f(0);db=vec3f(0);
    if feedback{
      back=.5*returnGain[j]/denom;
      let dr=leafRate(t.child,returnGain[j]);
      db=(.5*dr.gain-back*d)/denom;
    }
    slope=nextSlope;bias=nextBias;
 }
 return OperatorRate(dSlope,dBias+dSlope*incident,true);
}
`;
export const transportRates = /*wgsl*/ `
fn scaledRate(s:HistorySample,weight:vec3f)->vec3f{
 let dg=vec3f(s.trend[0],s.trend[1],s.trend[2])+s.previousGain;
 return select(dg,dg*weight/max(s.patchGain,vec3f(1e-8)),s.patchGain>vec3f(1e-8));
}
fn patchSourceRate(s:HistorySample,dg:vec3f)->vec3f{
 return vec3f(s.trend[3],s.trend[4],s.trend[5])+s.previousLight-dg*s.contribution;
}
`;

// Solve the derivative of the closed cluster under the same adjacency.
// Each row owns a previously retired proposal. Keep derivatives independent
// from delivered observations so the response never feeds itself as a sample.
export const clusterRates = /*wgsl*/ `
// Directional clusters keep a separate outgoing response per internal
// edge. Differentiate that same system using spare distribution columns.
// The solved radiance and unit-source sensitivity remain available for
// subsequent directional lookups by higher chains.
fn angularRate(v:u32,wo:vec3f)->OperatorRate{
 let s=pathRead(clusterPoint(v));
 if s.trend[15]==0.{return OperatorRate();}
 let root=clusters[v].root;var h=atomicLoad(&clusters[v].head);
 var dL=vec3f(0);var dY=vec3f(0);
 while h!=0u{
    let e=h-1u;let u=pathScratch.slots[e].proposal.first;
    let gain=pathMaterialGain(s,pathNodes[e].seam,wo);
    let dg=scaledRate(s,gain);
    let shift=pathScratch.slots[e].proposal.shiftHistory.xyz;
    if u!=CLUSTER_NONE&&clusters[u].root==root{
       let t=pathScratch.slots[e].proposal.distribution;
       dL+=dg*pathScratch.slots[e].proposal.solvedRadiance+gain*(t.mean.xyz+shift);
       dY+=dg*pathScratch.slots[e].proposal.solvedGain+gain*vec3f(t.incident[0],t.incident[1].x);
    }else{
       let donor=pathRead(clusterSeam(e).x);
       let dl=vec3f(donor.trend[3],donor.trend[4],donor.trend[5])+donor.previousLight;
       dL+=dg*pathScratch.slots[e].proposal.inputMean+gain*(dl+shift)*pathNodes[e].seamStats.w;
    }
    h=pathScratch.slots[e].proposal.right;
 }
 let inv=1./f32(atomicLoad(&clusters[v].degree));
 return OperatorRate(dY*inv,patchSourceRate(s,scaledRate(s,s.patchGain))+dL*inv,true);
}
fn angularVelocity(root:u32,n:u32)->OperatorRate{
 var v=root;var stable=false;
 for(var sweep=0u;sweep<=24u;sweep++){
   var error=vec3f(0);
   for(var j=0u;j<n;j++){
     var h=atomicLoad(&clusters[v].head);
     while h!=0u{
       let e=h-1u;let u=pathScratch.slots[e].proposal.first;
       if u!=CLUSTER_NONE&&clusters[u].root==root{
         var d=OperatorRate();
         if sweep!=0u{
           d=angularRate(u,-pathNodes[e].seam);
           if !d.valid{return OperatorRate();}
           let old=pathScratch.slots[e].proposal.distribution;
           error=max(error,abs(old.mean.xyz-d.light)/(1.+abs(d.light)));
           error=max(error,abs(vec3f(old.incident[0],old.incident[1].x)-d.gain)/(1.+abs(d.gain)));
         }
         pathScratch.slots[e].proposal.distribution.mean=vec4f(d.light,0);
         pathScratch.slots[e].proposal.distribution.incident=mat2x2f(d.gain.xy,vec2f(d.gain.z,0));
       }
       h=pathScratch.slots[e].proposal.right;
     }
     v=clusters[v].next;
   }
   if sweep!=0u&&all(error<vec3f(1e-5)){stable=true;break;}
 }
 if !stable{return OperatorRate();}
 var light=vec3f(0);var gain=vec3f(0);
 for(var j=0u;j<n;j++){
   let head=atomicLoad(&clusters[v].head)-1u;
   let rate=angularRate(v,pathRead(clusterPoint(v)).directionOutgoing);
   if !rate.valid{return OperatorRate();}
   light+=rate.light;gain+=rate.gain;
   pathScratch.slots[head].proposal.lastSignal=rate.light;
   pathScratch.slots[head].proposal.signalValid=1u;
   v=clusters[v].next;
 }
 return OperatorRate(gain/f32(n),light,true);
}
fn clusterVelocity(i:u32,n:u32,radiance:vec3f,response:vec3f)->OperatorRate{
 if pathScratch.slots[atomicLoad(&clusters[i].head)-1u].proposal.optical!=0u{return angularVelocity(i,n);}
 var v=i;
 for(var j=0u;j<n;j++){
    let head=atomicLoad(&clusters[v].head)-1u;
    let sample=pathRead(clusterPoint(v));
    if sample.trend[15]==0.||pathScratch.slots[head].proposal.optical!=0u{return OperatorRate();}
    let ds=patchSourceRate(sample,scaledRate(sample,sample.patchGain));
    let inv=1./f32(atomicLoad(&clusters[v].degree));
    var right=ds;var speed=vec3f(0);
    var h=head+1u;
    while h!=0u{
      let e=h-1u;let u=pathScratch.slots[e].proposal.first;
      let gain=pathMaterialGain(sample,pathNodes[e].seam,sample.directionOutgoing);
      let dg=scaledRate(sample,gain);
      let slope=pathScratch.slots[e].proposal.shiftHistory.xyz;
      if u!=CLUSTER_NONE&&clusters[u].root==i{
        let value=clusters[u].source+clusters[u].coupling*radiance;
        let d=1.+clusters[u].coupling*f32(n)*response;
        right+=(dg*(value+pathScratch.slots[e].proposal.inputMean)+gain*slope)*inv;
        speed+=dg*d*inv;
      }else{
        let outside=pathRead(clusterSeam(e).x);
        let dl=vec3f(outside.trend[3],outside.trend[4],outside.trend[5])+outside.previousLight;
        right+=(dg*pathScratch.slots[e].proposal.inputMean+gain*(dl+slope)*pathNodes[e].seamStats.w)*inv;
      }
      h=pathScratch.slots[e].proposal.right;
    }
    pathScratch.slots[head].proposal.solvedGain=speed;
    pathScratch.slots[head].proposal.lastSignal=right;
    pathScratch.slots[head].proposal.distribution.mean=vec4f(right,0);
    pathScratch.slots[head].proposal.distribution.incident=mat2x2f(speed.xy,vec2f(speed.z,0.));
    v=clusters[v].next;
 }
 var total=vec3f(0);var change=vec3f(0);var sensitivity=vec3f(0);
 for(var sweep=0u;sweep<24u;sweep++){
   total=vec3f(0);sensitivity=vec3f(0);change=vec3f(0);
   for(var j=0u;j<n;j++){
     let head=atomicLoad(&clusters[v].head)-1u;
     let fixed=pathScratch.slots[head].proposal.distribution;
     var light=fixed.mean.xyz;
     var gain=vec3f(fixed.incident[0],fixed.incident[1].x);
     var h=head+1u;
     while h!=0u{
       let e=h-1u;let u=pathScratch.slots[e].proposal.first;
       if u!=CLUSTER_NONE&&clusters[u].root==i{
         let k=atomicLoad(&clusters[u].head)-1u;
         let t=pathScratch.slots[e].proposal.gain;
         light+=t*pathScratch.slots[k].proposal.lastSignal;
         gain+=t*pathScratch.slots[k].proposal.solvedGain;
       }
       h=pathScratch.slots[e].proposal.right;
     }
     change=max(change,abs(light-pathScratch.slots[head].proposal.lastSignal)/(1.+abs(light)));
     change=max(change,abs(gain-pathScratch.slots[head].proposal.solvedGain)/(1.+abs(gain)));
     total+=light;sensitivity+=gain;
     pathScratch.slots[head].proposal.lastSignal=light;
     pathScratch.slots[head].proposal.solvedGain=gain;
     v=clusters[v].next;
   }
   if all(change<vec3f(1e-5)){break;}
 }
 if !all(change<vec3f(1e-5)){return OperatorRate();}
 for(var j=0u;j<n;j++){
   let head=atomicLoad(&clusters[v].head)-1u;
   pathScratch.slots[head].proposal.signalValid=1u;
   v=clusters[v].next;
 }
 return OperatorRate(sensitivity/f32(n),total,true);
}
`;
