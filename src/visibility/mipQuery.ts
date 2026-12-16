// No point handles, per-sample memberships or BVH reads in vmQuery.
// The separate vmReference entry traces precisely the same open segment.
export const visibilityMipQueryWGSL = /*wgsl*/ `
fn vmPoint(p:vec3f,k:u32)->vec3f{
 let q=vec3f(p.xy,-1.)/p.z;
 if k==0u{return q;}
 return vec3f(select(q.y,q.x,k<3u),q.z,footprintDepth(k,p));
}
fn vmUV(p:vec3f,k:u32,c:RescueConfig)->vec2f{
 let angular=p.xy/p.z/c.bounds.xy*.5+.5;
 if k==0u{return angular;}
 return vec2f(select(angular.y,angular.x,k<3u),log((c.map.x+p.z)/(c.map.x+c.bounds.z))/c.map.y);
}
fn vfReadAt(grid:u32,g:vec4u,p:vec2u,xy:vec2f)->VMLeaf{
 return vfPiece(vmRead(grid,g,p),vmAt(g,p),xy);
}
fn vmSide(s:f32,slope:f32,eps:f32)->i32{
 if abs(s)>eps{return i32(sign(s));}
 // Endpoint on a boundary. Look into the open segment.
 return select(0,i32(sign(slope)),abs(slope)>eps);
}

// Check the actual finite triangle, with the same open interval, cutout
// and two-sided handling as the BVH. A failed witness is inconclusive.
fn vmHitWitness(id:vec2u,q:VMSegment)->bool{
 if id.y==MISS_OBJECT{return false;}
 let m=models[id.y].inverseWorld;
 let ray=Ray((m*vec4f(q.a.xyz,1)).xyz,(m*vec4f(q.na.xyz,0)).xyz);
 return rayIntersectGeometry(ray,faces[id.x],Interval(.00001,q.a.w)).hit;
}
fn vmWitness(cell:u32,q:VMSegment)->bool{
 return vmHitWitness(cacheIdentity(cell),q) || (VF_ENABLED && vmHitWitness(vfSecondary(cell),q));
}
fn vmDirection(delta:vec2f)->u32{
 let v=abs(delta);
 let axis=select(2u,1u,v.x>=v.y);
 let diagonal=select(8u,4u,delta.x*delta.y>=0.);
 if min(v.x,v.y)==0.{return axis;}
 if v.x==v.y{return diagonal;}
 return axis|diagonal;
}
// One split at the common parent's internal boundary. Require an
// unbroken directional mask on each half, and clearance against BOTH
// one-sided height limits at the boundary. Opposite children can span
// three intervals and are left to the ordinary fallback.
fn vmSplitClear(index:u32,base:vec4u,level:u32,p:vec2u,q:vec2u,x:vec3f,y:vec3f,eps:f32,last:bool)->bool{
 if level==0u{return false;}
 let shift=vec2u(level-1u);
 let left=p>>shift;let right=q>>shift;
 if (left.x==right.x)==(left.y==right.y){return false;}
 let dim=select(1u,0u,left.x!=right.x);
 let delta=y-x;
 if abs(delta[dim])<1e-12{return false;}
 let plane=base.w;let k=vdKind(plane);let c=vdPlaneConfig(plane);
 let size=vec2f(base.yz);
 let edge=max(left,right)<<shift;
 let cut=vmDomain(vec2f(edge)/size,k,c)[dim];
 let t=(cut-x[dim])/delta[dim];
 if t<=0.||t>=1.{return false;}
 let middle=mix(x,y,t);
 // Side planes address the second component logarithmically in z.
 var uv=middle.xy/c.bounds.xy*.5+.5;
 if k!=0u{
   if middle.y>=0.{return false;}
   uv=vec2f(middle.x/select(c.bounds.y,c.bounds.x,k<3u)*.5+.5,
      log((c.map.x-1./middle.y)/(c.map.x+c.bounds.z))/c.map.y);
 }
 var a=clamp(vec2u(uv*size),min(p,q),max(p,q));
 var b=a;
 a[dim]=edge[dim]-u32(p[dim]<q[dim]);
 b[dim]=edge[dim]-u32(q[dim]<p[dim]);
 let sa=vfReadAt(index,base,p,x.xy);let sb=vfReadAt(index,base,q,y.xy);
 let ma=vfReadAt(index,base,a,middle.xy);let mb=vfReadAt(index,base,b,middle.xy);
 if max(max(sa.object,sb.object),max(ma.object,mb.object))>=VM_INVALID{return false;}
 let side=vmSide(x.z-vmHeight(sa,x.xy),delta.z-dot(sa.model.xy,delta.xy),eps);
 let other=vmSide(y.z-vmHeight(sb,y.xy),dot(sb.model.xy,delta.xy)-delta.z,eps);
 if side==0||side!=other||(last&&side>0){return false;}
 let clearance=f32(side)*(vec2f(middle.z)-vec2f(vmHeight(ma,middle.xy),vmHeight(mb,middle.xy)));
 if min(clearance.x,clearance.y)<=eps{return false;}
 if level==1u && !VF_ENABLED{return true;}
 let g=vmGrid(index,level-1u);
 var flags=0u;
 if level==1u{
   flags=vmBase(index,g,p,vmRead(index,g,p),vec2u(0),false).bits &
         vmBase(index,g,q,vmRead(index,g,q),vec2u(0),false).bits;
 }else{flags=vmLoad(vmAt(g,left)).bits & vmLoad(vmAt(g,right)).bits;}
 let need=1u|(vmDirection(delta.xy)<<select(5u,1u,side>0));
 return (flags&need)==need;
}
fn vmPlaneTest(plane:u32,a:vec3f,b:vec3f,segment:VMSegment,verify:bool)->vec3u{
 let k=vdKind(plane);let c=vdPlaneConfig(plane);
 let x=vmPoint(a,k);let y=vmPoint(b,k);
 if k!=0u&&min(x.z,y.z)<0.{return vec3u(0);}
 let u=vmUV(a,k,c);let v=vmUV(b,k,c);
 if any(min(u,v)<vec2f(0))||any(max(u,v)>=vec2f(1)){return vec3u(0);}
 let delta=y-x;let eps=2e-6*max(1.,max(abs(x.z),abs(y.z)));
 let low=min(x.z,y.z)-eps;let high=max(x.z,y.z)+eps;
 let grids=vmPlanes[plane];var clear=true;var skips=0u;var occupied=false;
 for(var l=0u;l<grids.y;l++){
  let index=grids.x+l;let base=vmGrid(index,0u);let size=vec2f(base.yz);
  let p=min(vec2u(u*size),base.yz-1u);let q=min(vec2u(v*size),base.yz-1u);
  let diff=p^q;
  let level=32u-countLeadingZeros(diff.x|diff.y);
  var node:VMNode;var leaf:VMLeaf;
  if level==0u{leaf=vmRead(index,base,p);node=vmBase(index,base,p,leaf,vec2u(0),false);}
  else{node=vmLoad(vmAt(vmGrid(index,level),p>>vec2u(level)));}
  if node.depths.x>node.depths.y{continue;}
  // Each patch also bounds every other fragment in its footprint.
  // One complete interval on any layer can certify the whole segment.
  if VF_ENABLED{
    let g=vmGrid(index,level);
    let window=vfWindow(select(VM_CELLS,0u,level==0u)+vmAt(g,p>>vec2u(level)));
    if low<=window.x||high>=window.y{continue;}
  }
  occupied=true;
  let before=high<node.depths.x;let after=low>node.depths.y;
  let last=!VF_ENABLED && l+1u==grids.y;
  // A full stack says nothing about an unseen deeper crossing.
  if last&&after{clear=false;}
  if vmConfig.prune!=0u&&(before||after){skips++;continue;}
  if VM_SPLIT && !before && !after && (node.bits&1u)==0u{
    if !vmSplitClear(index,base,level,p,q,x,y,eps,last){clear=false;}
    continue;
  }
  if VM_EARLY && !before && !after && (node.bits&1u)==0u{clear=false;continue;}
  var sa:VMLeaf;var sb:VMLeaf;
  if VF_ENABLED{sa=vfReadAt(index,base,p,x.xy);sb=vfReadAt(index,base,q,y.xy);}
  else if VM_REUSE && level==0u{sa=leaf;sb=leaf;}
  else{sa=vmRead(index,base,p);sb=vmRead(index,base,q);}
  if before||after{continue;}
  if (node.bits&1u)==0u{clear=false;continue;}
  let f=x.z-vmHeight(sa,x.xy);let g=y.z-vmHeight(sb,y.xy);
  let side=vmSide(f,delta.z-dot(sa.model.xy,delta.xy),eps);
  let other=vmSide(g,dot(sb.model.xy,delta.xy)-delta.z,eps);
  if side*other<0{
    if !verify || vmWitness(vmAt(base,p),segment) || (any(p!=q)&&vmWitness(vmAt(base,q),segment)){
      return vec3u(2,skips,l+1u);
    }
    // Do not convert a failed crossing into clearance on another plane.
    return vec3u(4,skips,l+1u);
  }
  if side==0||other==0||(last&&side>0){clear=false;continue;}
  // Above a convex layer or below a concave one. For a general direction
  // require the two bracketing directions in the corresponding octant.
  let bits=vmDirection(delta.xy);
  let mask=node.bits>>select(5u,1u,side>0);
  if (mask&bits)==bits{continue;}
  // Lower envelope of signed clearance from both endpoint slopes.
  let signSide=f32(side);
  let d=signSide*delta.xy;
  let m=signSide*delta.z-dot(max(d*node.low,d*node.high),vec2f(1));
  let M=signSide*delta.z-dot(min(d*node.low,d*node.high),vec2f(1));
  let t=clamp((signSide*(f-g)+M)/max(M-m,1e-20),0.,1.);
  let bound=max(signSide*f+m*t,signSide*g-M*(1.-t));
  if min(min(signSide*f,signSide*g),bound)<=eps{clear=false;}
 }
 // An edge-on surface can vanish entirely in a side raster. An empty
 // projection must not overrule a separating layer in another projection.
 return vec3u(u32(clear&&occupied),skips,grids.y);
}
// Test the open chord against the front equation over each traversed
// pixel interval. Clearance is approximate because coverage is sampled.
fn vmChord(grid:u32,x:vec3f,y:vec3f,uv:vec2f,end:vec2f,link:bool)->bool{
 let g=vmGrid(grid,0u);
 let p=uv*vec2f(g.yz);let q=end*vec2f(g.yz);let d=q-p;
 if any(abs(d)>vec2f(32.)){return false;}
 let step=vec2i(sign(d));
 var cell=vec2i(floor(p));
 let stride=1./max(abs(d),vec2f(1e-12));
 let dist=select(fract(p),1.-fract(p),d>vec2f(0));
 var next=select(vec2f(VM_INF),dist*stride,step!=vec2i(0));
 var t=0.;
 for(var j=0u;j<66u;j++){
   if any(vec2u(cell)>=g.yz){return false;}
   let s=vmRead(grid,g,vec2u(cell));
   if s.object>=VM_INVALID{return false;}
   let stop=min(1.,min(next.x,next.y));
   let a=mix(x,y,t);let b=mix(x,y,stop);
   let eps=2e-7*max(1.,max(abs(a.z),abs(b.z)));
   let distance=min(vmHeight(s,a.xy)-a.z,vmHeight(s,b.xy)-b.z);
   // Alignment endpoints lie on the sampled planes. Their facing test
   // already enforces strict inward slopes at both ends.
   if distance<=eps && !(link && (j==0u||stop>=1.) && distance>=-eps){return false;}
   if VM_CONSERVATIVE{
     let extra=vmExtra(vmAt(g,vec2u(cell)));
     if extra>0. && select(-max(a.z,b.z),distance,VM_RELATIVE)<=extra+eps{return false;}
   }
   if stop>=1.{return true;}
   let advance=next<=vec2f(stop);
   cell+=select(vec2i(0),step,advance);
   next+=select(vec2f(0),stride,advance);
   t=stop;
 }
 return false;
}
fn vmClassify(segment:VMSegment,explain:bool)->vec3u{
 let a=segment.a.xyz;let b=segment.b.xyz;
 let mode=select(0u,vmConfig.first,VM_VERIFY);
 let planes=vmViewRange(a,b);
 if planes.y==0u{return vec3u(0);}
 let x=vdLocal(a,planes.x);let y=vdLocal(b,planes.x);
 let bounds=vdPlaneConfig(planes.x).bounds;
 if min(x.z,y.z)<bounds.z||max(x.z,y.z)>bounds.w||
 any(max(abs(x.xy/x.z),abs(y.xy/y.z))>bounds.xy){return vec3u(0);}
 let c=vdPlaneConfig(planes.x);let front=vmPlanes[planes.x].x;
 let g=vmGrid(front,0u);
 let start=vmUV(x,0u,c);let end=vmUV(y,0u,c);
 if VM_BYPASS && any(abs(end-start)*vec2f(g.yz)>vec2f(32.)){return vec3u(0);}
 if VM_FRONT || VM_CHORD{
   let mid=min(vec2u(.5*(start+end)*vec2f(g.yz)),g.yz-1u);
   if vmWitness(vmAt(g,mid),segment){return vec3u(2,0,1);}
   if VM_CHORD && vmChord(front,vmPoint(x,0u),vmPoint(y,0u),start,end,false){return vec3u(1,0,1);}
   return vec3u(0);
 }
 var votes=vec3u(0);var clearMask=0u;var detail=0u;
 for(var p=planes.x;p<planes.x+planes.y;p++){
  let test=vmPlaneTest(p,x,y,segment,mode>0u);
  if mode>0u && test.x==2u{return vec3u(2,votes.yz+test.yz);}
  if test.x==1u{clearMask|=1u<<vdKind(p);}
  if explain{detail|=test.x<<(2u+2u*vdKind(p));}
  votes=vec3u(votes.x|test.x,votes.yz+test.yz);
 }
 if mode>0u{
   if (votes.x&4u)!=0u|| ((mode==2u||mode==3u)&&(clearMask&1u)==0u) ||
       (mode==3u&&countOneBits(clearMask)<2u){votes.x=0u;}
   // When only a side plane reports clearance, probe a few actual triangles
   // on the owning view front. Only a verified finite hit can veto clearance.
   if mode==4u && votes.x==1u && (clearMask&1u)==0u{
     let grid=vmGrid(vmPlanes[planes.x].x,0u);
     var prev=0xffffffffu;
     for(var i=0u;i<5u;i++){
       let uv=vmUV(mix(x,y,f32(i)*.25),0u,vdPlaneConfig(planes.x));
       let pixel=min(vec2u(uv*vec2f(grid.yz)),grid.yz-1u);
       let cell=vmAt(grid,pixel);
       if cell!=prev && vmWitness(cell,segment){return vec3u(2,votes.yz);}
       prev=cell;
     }
   }
 }
 if (VM_GUARD||VM_CONSERVATIVE) && votes.x==1u{
   if (VM_CONSERVATIVE && front!=0u)||!vmChord(front,vmPoint(x,0u),vmPoint(y,0u),start,end,false){votes.x=0u;}
 }
 return vec3u(votes.x|detail,votes.yz);
}
fn vmSegment(q:VMSegment)->VMSegment{
 var a=q.a.xyz;var b=q.b.xyz;let len=length(b-a);
 if len<=1e-5{return VMSegment();}
 let d=(b-a)/len;
 if dot(q.na.xyz,q.na.xyz)>.5{a=offsetRay(a,select(-q.na.xyz,q.na.xyz,dot(q.na.xyz,d)>=0.));}
 if dot(q.nb.xyz,q.nb.xyz)>.5{b=offsetRay(b,select(q.nb.xyz,-q.nb.xyz,dot(q.nb.xyz,d)>=0.));}
 // The original direction after normal offsets projects the displaced end
 // back onto a parallel ray. Re-aiming tests the actual displaced segment.
 if vmConfig.level!=0u {
   if dot(b-a,d)<=1e-5{return VMSegment();}
   let ray=normalize(b-a);let dist=length(b-a)-1e-5;
   return VMSegment(vec4f(a,dist),vec4f(a+dist*ray,0),vec4f(ray,0),vec4f(0));
 }
 let limit=dot(b-a,d)-1e-5;
 return VMSegment(vec4f(a,limit),vec4f(a+limit*d,0),vec4f(d,0),vec4f(0));
}
@compute @workgroup_size(64) fn vmQuery(@builtin(global_invocation_id) id:vec3u){
 let i=vmIndex(id);if i>=vmConfig.count{return;}
 let q=vmSegment(vmInputs[i]);var vote=vec3u(0);
 if q.a.w>0.{vote=vmClassify(q,false);}
 vmResults[i]=vec4u(vote,0u);
}

// Retain a separate entry point so the measured shader never walks the BVH
// or looks up the exact hit in the raster. A missing primitive at this one
// point does not imply the entire surface is absent.
@compute @workgroup_size(64) fn vmInspect(@builtin(global_invocation_id) id:vec3u){
 let i=vmIndex(id);if i>=vmConfig.count{return;}
 let q=vmSegment(vmInputs[i]);var result=vec4u(0);
 if q.a.w>0.{
  result.x=vmClassify(q,true).x;
  let hit=rayGeometryIntersectBVH(Ray(q.a.xyz,q.na.xyz),Interval(.00001,q.a.w));
  if hit.hit{
   let pos=q.a.xyz+q.na.xyz*hit.barycentric.x;
   let planes=vmViewRange(q.a.xyz,q.b.xyz);
   result.y=bitcast<u32>(hit.barycentric.x/q.a.w);
   result.z=hit.faceIdx;result.w=32u|(hit.objectIdx<<6u);
   for(var p=planes.x;p<planes.x+planes.y;p++){
    let point=vdLocal(pos,p);let k=vdKind(p);
    if point.z<=0.|| (k!=0u&&vmPoint(point,k).z<0.){continue;}
    let uv=vmUV(point,k,vdPlaneConfig(p));
    if any(uv<vec2f(0))||any(uv>=vec2f(1)){continue;}
    let grids=vmPlanes[p];
    for(var l=0u;l<grids.y;l++){
     let g=vmGrid(grids.x+l,0u);
     let xy=min(vec2u(uv*vec2f(g.yz)),g.yz-1u);
     if all(cacheIdentity(vmAt(g,xy))==vec2u(hit.faceIdx,hit.objectIdx)){
       result.w|=1u<<k;break;
     }
    }
   }
  }
 }
 vmResults[i]=result;
}
@compute @workgroup_size(64) fn vmReference(@builtin(global_invocation_id) id:vec3u){
 let i=vmIndex(id);if i>=vmConfig.count{return;}
 let q=vmSegment(vmInputs[i]);var visible=false;
 if q.a.w>0.{visible=!vdExact(q.a.xyz,q.na.xyz,q.a.w);}
 vmResults[i].w=u32(visible);
}
`;
