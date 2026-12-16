// Diagnostic proposals on the forward camera grid. A and B are pixel
// centers. In angular coordinates the segment is affine in h = -1/z.
// No visibility ray or triangle test is issued while selecting B.
export const mipPairsWGSL = /*wgsl*/ `
@compute @workgroup_size(64) fn vmPairs(@builtin(global_invocation_id) id:vec3u){
 let i=vmIndex(id);if i>=vmConfig.count{return;}
 vmResults[i]=vec4u(0);
 let g=vmGrid(0u,0u);let c=vdPlaneConfig(0u);
 let a=vdLocal(vmInputs[i].a.xyz,0u);
 if a.z<=0.{return;}
 let uv=vmUV(a,0u,c);
 if any(uv<vec2f(0))||any(uv>=vec2f(1)){return;}
 let p=vec2u(uv*vec2f(g.yz));
 if any(p>=g.yz){return;}
 let first=vmRead(0u,g,p);if first.object>=VM_INVALID{return;}
 let x=vmDomain((vec2f(p)+.5)/vec2f(g.yz),0u,c);
 let h=vmHeight(first,x);if h>=0.{return;}
 let pixel=2.*c.bounds.xy/vec2f(g.yz);
 let origin=vec3f(x,1.)/(-h);
 let normal=normalize(first.model);
 var best=vec4u(0);
 for(var axis=0u;axis<4u;axis++){
   let dir=select(vec2i(1,0),vec2i(0,1),axis>=2u)*select(1,-1,(axis&1u)!=0u);
   let delta=vec2f(dir)*pixel;
   var horizon=dot(first.model.xy,delta);
   for(var j=1u;j<=32u;j++){
     let q=vec2u(vec2i(p)+i32(j)*dir);
     if any(q>=g.yz){break;}
     let s=vmRead(0u,g,q);
     if s.object>=VM_INVALID{break;}
     let t=f32(j);let y=x+t*delta;
     let z=vmHeight(s,y);if z>=0.{break;}
     let slope=(z-h)/t;
     let tangent=dot(s.model.xy,delta);
     // At B the chord must leave the surface towards the camera side.
     // Require a useful cosine at both ends, excluding flat tangencies.
     if j>best.w && slope<horizon && slope>tangent {
       let d=normalize(vec3f(y,1.)/(-z)-origin);
       var usable=dot(d,normal)>.05&&dot(-d,normalize(s.model))>.05;
       if VM_PAIR_MODE==4u && usable{
         let diff=p^q;let l=32u-countLeadingZeros(diff.x|diff.y);
         let node=vmLoad(vmAt(vmGrid(0u,l),p>>vec2u(l)));
         let mask=1u|select(32u,64u,axis>=2u);
         usable=(node.bits&mask)==mask;
       }
       if usable{best=vec4u(1u,vmAt(g,p),vmAt(g,q),j);}
     }
     if VM_PAIR_MODE==2u{horizon=min(horizon,slope);}
     if VM_PAIR_MODE==3u{
       // The minimum slope to a linear cell occurs at one of its ends.
       let e=2e-7*max(1.,max(abs(z),abs(h)));
       horizon=min(horizon,min((z-h-.5*tangent-e)/(t-.5),(z-h+.5*tangent-e)/(t+.5)));
     }
   }
 }
 vmResults[i]=best;
}
`;
