/** Primary-space proposal math. No scene reads or mutable estimator history. */
export default /* wgsl */ `
  alias Primary = array<f32,6>;
  var<private> guideWeights:array<f32,64>;
  fn transportGuideFlat()->bool {
    var lo=guideWeights[0];var hi=lo;for(var j=1u;j<64u;j++){lo=min(lo,guideWeights[j]);hi=max(hi,guideWeights[j]);}return hi-lo<1e-6;
  }
  fn transportUniform()->Primary {
    var u:Primary;for(var d=0u;d<6u;d++){u[d]=min(random_1(),0.99999994);}return u;
  }
  fn transportCell(u:Primary)->u32 {
    var cell=0u;for(var d=0u;d<6u;d++){if u[d]>=0.5{cell|=1u<<d;}}return cell;
  }
  fn transportDensity(u:Primary,spatial:bool)->f32 {
    let mask=select(3u,0u,spatial);let prefix=transportCell(u)&mask;
    var total=0.0;for(var i=0u;i<64u;i++){if (i&mask)==prefix{total+=guideWeights[i];}}
    return guideWeights[transportCell(u)]*select(16.0,64.0,spatial)/max(total,1e-20);
  }
  fn transportMap(base:Primary,spatial:bool)->Primary {
    var u=base;var mask=select(3u,0u,spatial);var prefix=transportCell(base)&mask;
    for(var d=select(2u,0u,spatial);d<6u;d++) {
      var lo=0.0;var hi=0.0;
      for(var i=0u;i<64u;i++){if (i&mask)==prefix{if (i&(1u<<d))==0u{lo+=guideWeights[i];}else{hi+=guideWeights[i];}}}
      let p=lo/max(lo+hi,1e-20);let high=base[d]>=p;
      if high{u[d]=0.5+0.5*(base[d]-p)/max(1.0-p,1e-20);}else{u[d]=0.5*base[d]/max(p,1e-20);}
      u[d]=min(u[d],0.99999994);mask|=1u<<d;if high{prefix|=1u<<d;}
    }return u;
  }
  fn transportSmooth(u:Primary)->f32 {
    var value=0.0;for(var i=0u;i<64u;i++) {
      var w=guideWeights[i];for(var d=0u;d<6u;d++){let t=clamp(2.0*u[d]-0.5,0.0,1.0);w*=select(1.0-t,t,(i&(1u<<d))!=0u);}value+=w;
    }return max(value,1e-8);
  }
  fn transportScore(u:Primary,spatial:bool)->vec4f {
    var score=vec4f(0);let dimensions=array<u32,4>(0u,1u,4u,5u);
    for(var j=select(2u,0u,spatial);j<4u;j++) {
      let d=dimensions[j];var lo=u;var hi=u;lo[d]=max(0.0,u[d]-1.0/128.0);hi[d]=min(1.0,u[d]+1.0/128.0);
      score[j]=(log(transportSmooth(hi))-log(transportSmooth(lo)))/max(hi[d]-lo[d],1e-8);
    }return score;
  }
  fn transportDrift(u:Primary,score:vec4f,step:f32)->Primary {
    var center=u;let dimensions=array<u32,4>(0u,1u,4u,5u);let scale=min(step,0.125/max(length(score),1e-20));
    for(var j=0u;j<4u;j++){center[dimensions[j]]=fract(u[dimensions[j]]+scale*score[j]);}return center;
  }
  fn transportNormal()->f32 {
    return sqrt(-2.0*log(max(random_1(),1e-30)))*cos(TWO_PI*random_1());
  }
  fn transportPropose(u:Primary,score:vec4f,step:f32,spatial:bool)->Primary {
    var y=u;
    if random_1()<0.1 {
      for(var d=select(2u,0u,spatial);d<6u;d++){y[d]=min(random_1(),0.99999994);}
    }else{
      y=transportDrift(u,score,step);
      for(var d=select(2u,0u,spatial);d<6u;d++){y[d]=min(fract(y[d]+sqrt(2.0*step)*transportNormal()),0.99999994);}
    }return y;
  }
  fn transportKernel(y:Primary,center:Primary,step:f32,spatial:bool)->f32 {
    var density=1.0;
    for(var d=select(2u,0u,spatial);d<6u;d++) {
      let delta=fract(y[d]-center[d]+0.5)-0.5;var value=0.0;
      for(var k=-3;k<=3;k++){let x=delta+f32(k);value+=exp(-x*x/(4.0*step));}
      density*=value/sqrt(4.0*PI*step);
    }return density;
  }
  fn transportProposalPDF(y:Primary,x:Primary,step:f32,spatial:bool)->f32 {
    return 0.1+0.9*transportKernel(y,transportDrift(x,transportScore(x,spatial),step),step,spatial);
  }
`;
