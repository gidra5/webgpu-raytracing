// A conservative fragment stack for the diagnostic mip builder. The
// ordinary raster stack is center sampled and can discard deeper hits.
// This stack is transient, shared by all grids of one projection at a time.
export const footprintStackWGSL = /*wgsl*/ `
struct VFPoly { v:array<vec3f,4>, n:u32 }
struct VFFragment { token:u32, next:u32 }
struct VFJob { token:u32, grid:u32, xy:vec2u }
struct VFList {
  jobs:atomic<u32>, cursor:array<atomic<u32>,256>,
  tiles:array<VFJob,65536>, heads:array<atomic<u32>>
}
fn vfID(i:u32)->vec2u{
 var lo=0u;var hi=VM_OBJECTS;
 while hi-lo>1u{
   let mid=(lo+hi)/2u;
   if vmLayout[VM_OFFSETS+mid].x<=i{lo=mid;}else{hi=mid;}
 }
 return vec2u(models[lo].faces.offset+(i-vmLayout[VM_OFFSETS+lo].x),lo);
}
// Clip against the near plane before division. In the projective chart
// even side-plane triangles have straight edges. The log warp addresses
// rows only, so use the actual inverse-depth strip for each row.
fn vfProject(id:vec2u,plane:u32)->VFPoly{
 let k=vdKind(plane);let c=vdPlaneConfig(plane);
 let a=vdLocal(vdTriangle(id.x,id.y,0u),plane);
 let b=vdLocal(vdTriangle(id.x,id.y,1u),plane);
 let d=vdLocal(vdTriangle(id.x,id.y,2u),plane);
 let z=c.bounds.z;
 var poly:VFPoly;
 if max(a.z,max(b.z,d.z))<z||min(a.z,min(b.z,d.z))>c.bounds.w{return poly;}
 let h=vec3f(a.z,b.z,d.z);
 let u=vec3f(a.x,b.x,d.x);let v=vec3f(a.y,b.y,d.y);
 if all(u>h*c.bounds.x)||all(-u>h*c.bounds.x)||all(v>h*c.bounds.y)||all(-v>h*c.bounds.y){return poly;}
 if k!=0u && all(select(u,v,k<3u)*select(-1.,1.,k%2u==1u)<vec3f(0)){return poly;}
 if min(a.z,min(b.z,d.z))>=z{
   poly.v[0]=vmPoint(a,k);poly.v[1]=vmPoint(b,k);poly.v[2]=vmPoint(d,k);poly.n=3u;
   return poly;
 }
 var verts=array<vec3f,3>(a,b,d);
 for(var j=0u;j<3u;j++){
   let e=verts[j];let f=verts[(j+1u)%3u];
   if e.z>=z{poly.v[poly.n]=vmPoint(e,k);poly.n++;}
   if (e.z>=z)!=(f.z>=z){
     poly.v[poly.n]=vmPoint(vec3f(mix(e.xy,f.xy,(z-e.z)/(f.z-e.z)),z),k);
     poly.n++;
   }
 }
 return poly;
}
fn vfUV(p:vec2f,k:u32,c:RescueConfig)->vec2f{
 if k==0u{return p/c.bounds.xy*.5+.5;}
 let z=clamp(-1./p.y,c.bounds.z,c.bounds.w);
 return vec2f(p.x/select(c.bounds.y,c.bounds.x,k<3u)*.5+.5,
        log((c.map.x+z)/(c.map.x+c.bounds.z))/c.map.y);
}
fn vfAppend(cell:u32,token:u32){
 let pixel=cell-vmConfig.level;
 // Spread dense pixels across stripes too. A single distant texel can
 // receive a large fraction of an entire mesh on a reduced grid.
 let stripe=((pixel*0x9e3779b9u)^(token*0x85ebca6bu))>>24u;
 let i=atomicAdd(&vfList.cursor[stripe],1u)*256u+stripe;
 // Sticky high bit makes allocation failure local and fail-closed.
 if i>=arrayLength(&vfFragments){
   atomicOr(&vfList.heads[pixel],0x80000000u);return;
 }
 // Preserve a concurrent overflow marker in the chain. Resolution
 // happens in a separate dispatch and checks every next pointer.
 let old=atomicExchange(&vfList.heads[pixel],i+1u);
 vfFragments[i]=VFFragment(token,old);
}
fn vfSpan(a:vec2f,b:vec2f,y:vec2f)->vec2f{
 if max(a.y,b.y)<y.x||min(a.y,b.y)>y.y{return vec2f(VM_INF,-VM_INF);}
 if abs(b.y-a.y)<1e-15{return vec2f(min(a.x,b.x),max(a.x,b.x));}
 let x=a.x+clamp((y-a.y)/(b.y-a.y),vec2f(0),vec2f(1))*(b.x-a.x);
 return vec2f(min(x.x,x.y),max(x.x,x.y));
}
fn vfScan(token:u32,poly:VFPoly,g:vec4u,low:vec2u,high:vec2u,lane:vec2u,stride:u32){
 let size=vec2f(g.yz);let k=vdKind(g.w);let c=vdPlaneConfig(g.w);
 let sx=.5*size.x/select(c.bounds.x,c.bounds.y,k==3u||k==4u);
 for(var y=low.y+lane.y;y<high.y;y+=stride){
   let lower=vmDomain(vec2f(0.,(f32(y)-.002)/size.y),k,c).y;
   let upper=vmDomain(vec2f(0.,(f32(y)+1.002)/size.y),k,c).y;
   let strip=vec2f(lower,upper);
   let ab=vfSpan(poly.v[0].xy,poly.v[1].xy,strip);
   let bc=vfSpan(poly.v[1].xy,poly.v[2].xy,strip);
   let ca=vfSpan(poly.v[2].xy,poly.v[0].xy,strip);
   var left=min(ab.x,min(bc.x,ca.x));var right=max(ab.y,max(bc.y,ca.y));
   if poly.n==4u{
     let cd=vfSpan(poly.v[2].xy,poly.v[3].xy,strip);
     let da=vfSpan(poly.v[3].xy,poly.v[0].xy,strip);
     left=min(left,min(cd.x,da.x));right=max(right,max(cd.y,da.y));
   }
   let x0=.5*size.x+sx*left-.002;let x1=.5*size.x+sx*right+.002;
   if x1<0.||x0>=size.x{continue;}
   let end=min(high.x,u32(min(size.x,x1+1.)));
   for(var x=max(low.x,u32(max(0.,x0)))+lane.x;x<end;x+=stride){
     vfAppend(vmAt(g,vec2u(x,y)),token);
   }
 }
}
@compute @workgroup_size(64) fn vfCollect(@builtin(global_invocation_id) tid:vec3u){
 let i=vmIndex(tid);if i>=VM_TRIANGLES{return;}
 let plane=vmConfig.first;let k=vdKind(plane);let c=vdPlaneConfig(plane);
 let poly=vfProject(vfID(i),plane);
 if poly.n<3u{return;}
 var low=min(poly.v[0].xy,min(poly.v[1].xy,poly.v[2].xy));
 var high=max(poly.v[0].xy,max(poly.v[1].xy,poly.v[2].xy));
 if poly.n==4u{low=min(low,poly.v[3].xy);high=max(high,poly.v[3].xy);}
 low=vfUV(low,k,c);high=vfUV(high,k,c);
 for(var l=0u;l<vmPlanes[plane].y;l++){
   let grid=vmPlanes[plane].x+l;let g=vmGrid(grid,0u);
   let size=vec2f(g.yz);
   let lo=vec2u(clamp(low*size-.002,vec2f(0),size));
   let hi=vec2u(clamp(high*size+1.002,vec2f(0),size));
   if any(hi<=lo){continue;}
   let extent=hi-lo;
   if extent.x*extent.y<=256u{vfScan(i,poly,g,lo,hi,vec2u(0),1u);continue;}
   for(var y=lo.y;y<hi.y;y+=32u){
     for(var x=lo.x;x<hi.x;x+=32u){
       let job=atomicAdd(&vfList.jobs,1u);
       if job<65536u{vfList.tiles[job]=VFJob(i,grid,vec2u(x,y));}
       else{vfScan(i,poly,g,vec2u(x,y),min(hi,vec2u(x,y)+32u),vec2u(0),1u);}
     }
   }
 }
}
@compute @workgroup_size(64) fn vfTiles(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
 let n=min(atomicLoad(&vfList.jobs),65536u);
 for(var j=group.x;j<n;j+=2048u){
   let item=vfList.tiles[j];let g=vmGrid(item.grid,0u);
   let poly=vfProject(vfID(item.token),g.w);
   vfScan(item.token,poly,g,item.xy,min(g.yz,item.xy+32u),vec2u(lane%8u,lane/8u),8u);
 }
}
`;
