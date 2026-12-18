// Three joint (throughput, radiance) velocity models. Population moments
// [dG, dL, varG, varL, covGL] in RGB order, followed by effective count.
// Rates are in scene seconds. The full spatial Gaussian remains independent.
export const temporalWGSL = /* wgsl */ `
struct Forecast { gain:vec3f, light:vec3f, trend:array<f32,16> }
fn temporalStep(oldG:vec3f,oldL:vec3f,newG:vec3f,newL:vec3f,prior:array<f32,16>,dt:f32)->Forecast{
 return temporalRates(oldG,oldL,newG,newL,prior,dt,vec3f(0),vec3f(0),false);
}
// A derivative predicts only a local change. Prefer the observed change
// across discontinuities, visibility switches and poorly conditioned solves.
fn temporalRates(oldG:vec3f,oldL:vec3f,newG:vec3f,newL:vec3f,prior:array<f32,16>,dt:f32,rateG:vec3f,rateL:vec3f,driven:bool)->Forecast{
 var result=Forecast(newG,newL,array<f32,16>());
 if !(dt>=1e-5&&dt<=.25){return result;}
 let n=prior[15];
 let alpha=1./min(n+1.,8.);
 result.trend[15]=min(8.,n+1.);
 for(var c=0u;c<3u;c++){
   let g=prior[c];let l=prior[3u+c];
   let vg=max(0.,prior[6u+c]);let vl=max(0.,prior[9u+c]);let crossGL=prior[12u+c];
   // Predict before incorporating the measured slope. Condition radiance
   // on the observed throughput innovation, with a regularized denominator.
   let predG=oldG[c]+dt*g;let predL=oldL[c]+dt*l;
   let x=(newG[c]-oldG[c])/dt;let y=(newL[c]-oldL[c])/dt;
   let dg=select(x,rateG[c],driven&&abs(rateG[c]-x)*dt<.1*max(.001,abs(newG[c])));
   let dl=select(y,rateL[c],driven&&abs(rateL[c]-y)*dt<.1*max(.001,abs(newL[c])));
   let eg=dg-g;let el=dl-l;
   let denom=vg+.01*g*g+1e-6;
   let regression=crossGL/denom;
   let residual=max(0.,vl-crossGL*regression);
   let predicted=predL+regression*(newG[c]-predG);
   let sg=max(.001,max(abs(oldG[c]),abs(newG[c])));
   let sl=max(.001,max(abs(oldL[c]),abs(newL[c])));
   // A discontinuity is a new initial state, not a large velocity.
   if abs(eg*dt)>.55*sg||abs(el*dt)>.55*sl||!(abs(dg)<1e14&&abs(dl)<1e14){continue;}
   if n>0.{
     let priorWeight=.35*n/(n+1.);
     let wg=priorWeight/(1.+vg*dt*dt/(.01*sg*sg));
     let wl=priorWeight/(1.+residual*dt*dt/(.01*sl*sl));
     if abs(predG-newG[c])<.15*sg&&dg*g>0.{result.gain[c]=mix(newG[c],max(0.,predG),wg);}
     if abs(predicted-newL[c])<.15*sl&&dl*l>0.{result.light[c]=mix(newL[c],predicted,wl);}
   }
   result.trend[c]=g+alpha*eg;result.trend[3u+c]=l+alpha*el;
   result.trend[6u+c]=(1.-alpha)*(vg+alpha*eg*eg);
   result.trend[9u+c]=(1.-alpha)*(vl+alpha*el*el);
   result.trend[12u+c]=(1.-alpha)*(crossGL+alpha*eg*el);
 }
 return result;
}
`;
