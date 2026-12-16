// Resolve one connected patch per layer. A full triangle or a pair
// sharing one crossing edge suffices. Unmatched edges, ambiguous fans
// and incomplete lists cannot establish continuity.
export const footprintResolveWGSL = /*wgsl*/ `
// The high bit chooses max instead of min. The other bits identify
// the second triangle so a crossing can be checked on either half.
struct VFAlternate { model:vec3f, key:u32 }
fn vfSecondary(cell:u32)->vec2u{
 let token=vfAlt[cell].key&0x7fffffffu;
 if token==0u{return vec2u(MISS_OBJECT);}
 return vfID(token-1u);
}
fn vfCross(a:vec2f,b:vec2f)->f32{return a.x*b.y-a.y*b.x;}
// Which half-planes of the triangle cut into the open cell? If only
// one does, the triangle covers that entire half of the footprint.
fn vfCut(poly:VFPoly,lo:vec2f,hi:vec2f)->u32{
 if poly.n!=3u{return 4u;}
 var v=poly.v;
 let det=vfCross(v[1].xy-v[0].xy,v[2].xy-v[0].xy);
 if abs(det)<1e-18{return 4u;}
 var cut=3u;
 for(var j=0u;j<3u;j++){
   let a=v[j].xy;let d=v[(j+1u)%3u].xy-a;
   let inward=sign(det)*vec2f(-d.y,d.x);
   // Use the actual cell corners. Reconstructing them as mid +/- r
   // can move an exactly aligned border to the wrong side of a crease.
   let nearest=select(lo,hi,inward<vec2f(0));
   if dot(inward,nearest-a)<0.{
      if cut!=3u{return 4u;}
      cut=j;
   }
 }
 return cut;
}
fn vfJoin(a:VFPoly,b:VFPoly,i:u32,j:u32)->bool{
 var p=a.v;var q=b.v;
 let x=p[i];let y=p[(i+1u)%3u];
 let u=q[j];let v=q[(j+1u)%3u];
 if !((all(x==u)&&all(y==v))||(all(x==v)&&all(y==u))){return false;}
 let d=y.xy-x.xy;
 return sign(vfCross(d,p[(i+2u)%3u].xy-x.xy))*
        sign(vfCross(d,q[(j+2u)%3u].xy-x.xy))<0.;
}
// The scan has a subpixel margin. A triangle across one of the
// owner's edges can be collected even when it only touches a corner.
// If the owner covers the entire rectangle, an opposite-side neighbor
// sharing that 3D edge cannot occlude any part of it.
fn vfAdjacent(a:VFPoly,b:VFPoly)->bool{
 if b.n!=3u{return false;}
 for(var i=0u;i<3u;i++){
   for(var j=0u;j<3u;j++){
     if vfJoin(a,b,i,j){return true;}
   }
 }
 return false;
}
fn vfEquation(poly:VFPoly)->vec3f{
 let a=poly.v[0];let n=cross(poly.v[1]-a,poly.v[2]-a);
 let slope=-n.xy/n.z;
 return vec3f(slope,a.z-dot(slope,a.xy));
}
fn vfInterval(s:vec3f,mid:vec2f,r:vec2f)->vec2f{
 let h=dot(s,vec3f(mid,1));let rad=dot(abs(s.xy),r);
 return h+vec2f(-rad,rad);
}
fn vfRange(poly:VFPoly,mid:vec2f,r:vec2f)->vec2f{
 let a=poly.v[0];let b=poly.v[1];let c=poly.v[2];
 var z=vec2f(min(a.z,min(b.z,c.z)),max(a.z,max(b.z,c.z)));
 if poly.n==4u{z=vec2f(min(z.x,poly.v[3].z),max(z.y,poly.v[3].z));}
 let det=vfCross(b.xy-a.xy,c.xy-a.xy);
 if abs(det)>1e-6*max(1e-15,length(b.xy-a.xy)*length(c.xy-a.xy)){
   let range=vfInterval(vfEquation(poly),mid,r);
   let bound=vec2f(max(z.x,range.x),min(z.y,range.y));
   if bound.x<=bound.y{z=bound;}
 }
 return z;
}
// A closed conservative raster also includes the adjoining triangle on
// the other side of an exact cell border. Such contact is harmless only
// when every point of contact lies on the represented surface.
fn vfContact(t:VFPoly,s:VMLeaf,lo:vec2f,hi:vec2f)->bool{
 if t.n!=3u{return false;}
 var v=t.v;
 for(var axis=0u;axis<2u;axis++){
   let u=vec3f(v[0][axis],v[1][axis],v[2][axis]);
   let low=max(u.x,max(u.y,u.z));let high=min(u.x,min(u.y,u.z));
   if low<lo[axis]||high>hi[axis]{return true;}
   if low!=lo[axis] && high!=hi[axis]{continue;}
   let border=select(hi[axis],lo[axis],low==lo[axis]);
   for(var j=0u;j<3u;j++){
     if u[j]==border && abs(vmHeight(s,v[j].xy)-v[j].z)>1e-7{return false;}
   }
   return true;
 }
 return false;
}
fn vfInDomain(z:vec2f,k:u32,c:RescueConfig)->bool{
 if k==0u{return z.x>=-1./c.bounds.z && z.y<=-1./c.bounds.w;}
 return z.x>=0.&&z.y<=select(c.bounds.x,c.bounds.y,k<3u);
}
@compute @workgroup_size(64) fn vfResolve(@builtin(global_invocation_id) tid:vec3u){
 let local=vmIndex(tid);if local>=vmConfig.count{return;}
 let cell=vmConfig.level+local;
 var head=atomicLoad(&vfList.heads[local]);
 let bad=VMLeaf(vec3f(0),VM_INVALID);
 vmLeaves[cell]=bad;vfAlt[cell]=VFAlternate();vfGap[cell]=vec2f(VM_INF,-VM_INF);
 if head==0u{vmLeaves[cell]=VMLeaf(vec3f(0),VM_MISSING);return;}
 let grid=vmFind(cell,0u);let g=vmGrid(grid,0u);let p=vmXY(g,cell);
 let k=vdKind(g.w);let c=vdPlaneConfig(g.w);
 let lo=vmDomain(vec2f(p)/vec2f(g.yz),k,c);
 let hi=vmDomain(vec2f(p+1u)/vec2f(g.yz),k,c);
 let mid=(hi+lo)*.5;let r=(hi-lo)*.5;
 let owner=cacheIdentity(cell);
 if owner.y==MISS_OBJECT{return;}
 let s=vmFromRaster(grid,g,p);
 if s.object>=VM_INVALID{return;}
 let poly=vfProject(owner,g.w);
 let cut=vfCut(poly,lo,hi);
 if cut==4u{return;}
 var z=vfInterval(s.model,mid,r);
 var alt=VFAlternate();
 var found=false;
 var count=0u;
 // Keep the other layers on either side of this patch. A bounded
 // interval of the segment must fit inside the open gap to use it.
 var earlier=-VM_INF;var later=VM_INF;
 while head!=0u{
   if (head&0x80000000u)!=0u || count>=128u{return;}
   count++;
   let entry=vfFragments[head-1u];head=entry.next;
   let id=vfID(entry.token);
   if all(id==owner){found=true;continue;}
   let other=vfProject(id,g.w);
   if cut<3u && (VF_GEOMETRIC||id.y==owner.y) && materials[faces[id.x].materialIdx].alphaCutoff<0.{
      let edge=vfCut(other,lo,hi);
      if edge<3u && vfJoin(poly,other,cut,edge){
        if alt.key!=0u{return;}
        let eq=vfEquation(other);
        if !all(abs(eq)<vec3f(1e15)){return;}
        var verts=poly.v;
        let vertex=verts[(cut+2u)%3u];
        let sense=select(0u,0x80000000u,dot(s.model-eq,vec3f(vertex.xy,1.))>0.);
        alt=VFAlternate(eq,sense|(entry.token+1u));
        let z2=vfInterval(eq,mid,r);
        z=vec2f(min(z.x,z2.x),max(z.y,z2.y));
        continue;
      }
   }
   if cut==3u && vfContact(other,s,lo,hi){continue;}
   let t=vfRange(other,mid,r);
   if k!=0u && t.y<0.{continue;}
   // Compare to the original plane so list order cannot affect the
   // result. Validate against the complete joined patch below.
   let center=vmHeight(s,mid);
   if t.y<center{earlier=max(earlier,t.y);}
   else if t.x>center{later=min(later,t.x);}
   else if cut!=3u || !vfAdjacent(poly,other){return;}
 }
 if !found || (cut<3u && alt.key==0u) || !vfInDomain(z,k,c){return;}
 if earlier>=z.x || later<=z.y{return;}
 // A skipped closer fragment must never make a front patch eligible
 // for arbitrary endpoint pairing (which has no query-time guard).
 if grid==vmPlanes[g.w].x && earlier>-VM_INF{return;}
 vfGap[cell]=vec2f(earlier,later);
 vfAlt[cell]=alt;
 vmLeaves[cell]=s;
}
fn vfPiece(s:VMLeaf,i:u32,xy:vec2f)->VMLeaf{
 let a=vfAlt[i];
 if a.key!=0u && select(-1.,1.,a.key>=0x80000000u)*dot(a.model-s.model,vec3f(xy,1.))>0.{
   return VMLeaf(a.model,s.object);
 }
 return s;
}
// Use the actual incident plane on each border. A bend in the middle
// of the shared edge is outside this two-piece seam certificate.
fn vfBorder(s:VMLeaf,i:u32,a:vec2f,b:vec2f)->VMLeaf{
 let lo=vfPiece(s,i,a);let hi=vfPiece(s,i,b);
 if all(lo.model==hi.model){return lo;}
 let v=vfPiece(s,i,(a+b)*.5);
 if max(abs(vmHeight(lo,a)-vmHeight(v,a)),abs(vmHeight(hi,b)-vmHeight(v,b)))>1e-7{return VMLeaf(vec3f(0),VM_INVALID);}
 return v;
}
fn vfSeam(g:vec4u,p:vec2u,q:vec2u,a:vec2f,b:vec2f,vertical:bool)->u32{
 let i=vmAt(g,p);let j=vmAt(g,q);
 return vmSeam(vfBorder(vmLeaves[i],i,a,b),vfBorder(vmLeaves[j],j,a,b),a,b,vertical);
}
fn vfBase(g:vec4u,p:vec2u,s:VMLeaf,borders:bool)->VMNode{
 if s.object==VM_MISSING{return vmEmpty();}
 if s.object==VM_INVALID{return VMNode(vec2f(-VM_INF,VM_INF),vec2f(0),vec2f(0),0u,0u);}
 let c=vdPlaneConfig(g.w);let k=vdKind(g.w);
 let lo=vmDomain(vec2f(p)/vec2f(g.yz),k,c);
 let hi=vmDomain(vec2f(p+1u)/vec2f(g.yz),k,c);
 let mid=(lo+hi)*.5;let r=(hi-lo)*.5;
 var z=vfInterval(s.model,mid,r);
 let t=vfAlt[vmAt(g,p)];
 var low=s.model.xy;var high=low;
 var flags=VM_FULL;
 if t.key!=0u{
   let z2=vfInterval(t.model,mid,r);
   z=vec2f(min(z.x,z2.x),max(z.y,z2.y));
   low=min(low,t.model.xy);high=max(high,t.model.xy);
   let d=t.model.xy-s.model.xy;
   let linear=dot(vec4u(1,2,4,8),vec4u(abs(vec4f(d,d.x+d.y,d.x-d.y))<=vec4f(1e-6)));
   // A max of affine functions is convex, a min is concave.
   flags=1u|select((linear<<1u)|480u,30u|(linear<<5u),t.key>=0x80000000u);
 }
 if borders && p.x+1u<g.y{flags|=vfSeam(g,p,p+vec2u(1,0),vec2f(hi.x,lo.y),hi,false)<<9u;}
 if borders && p.y+1u<g.z{flags|=vfSeam(g,p,p+vec2u(0,1),vec2f(lo.x,hi.y),hi,true)<<18u;}
 return VMNode(z,low,high,flags,0u);
}
`;
