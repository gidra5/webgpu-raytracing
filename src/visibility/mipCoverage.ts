// Conservative supplement to the forward camera's center-sampled front.
// Keep the actual G-buffer identities and normals intact. Every projected
// triangle contributes to every closed pixel square it touches. Alpha masks
// and backfaces are deliberately included as potential obstructions.
export const mipCoverageWGSL = /*wgsl*/ `
var<workgroup> vmLarge:array<u32,64>;
var<workgroup> vmLargeCount:atomic<u32>;
var<workgroup> vmLargeSize:u32;

// Defer large footprints in 32x32 pieces. Saturation only costs work:
// a failed reservation replays the entire triangle on its original group.
// All updates are idempotent, including partially enqueued triangles.
fn vmQueueTiles(i:u32,low:vec2f,high:vec2f,size:vec2u)->bool{
 let start=vec2u(max(low-.01,vec2f(0)));
 let end=vec2u(min(high+1.01,vec2f(size)));
 for(var y=start.y;y<end.y;y+=32u){
   for(var x=start.x;x<end.x;x+=32u){
     let k=atomicAdd(&vmCover[VM_PIXELS],1u);
     if k>=VM_CAPACITY{return false;}
     atomicStore(&vmCover[VM_PIXELS+1u+2u*k],i);
     atomicStore(&vmCover[VM_PIXELS+2u+2u*k],x|(y<<16u));
   }
 }
 return true;
}

// Upper bound on a linear function over a triangle intersected with
// a unit pixel square. The maximum is at a corner of the square or
// on a clipped triangle edge. Coordinates are relative to pixel center.
fn vmEdgeMaximum(a:vec2f,b:vec2f,slope:vec2f,pad:f32)->f32{
 let d=b-a;
 let edge=.5+pad;
 if any(min(a,b)>vec2f(edge))||any(max(a,b)<vec2f(-edge)){return -VM_INF;}
 let parallelAxis=abs(d)<vec2f(1e-12);
 let inv=1./select(d,vec2f(1),parallelAxis);
 let p=(-edge-a)*inv;let q=(edge-a)*inv;
 let lo=select(min(p,q),vec2f(0),parallelAxis);
 let hi=select(max(p,q),vec2f(1),parallelAxis);
 let left=max(0.,max(lo.x,lo.y));let right=min(1.,min(hi.x,hi.y));
 if left>right{return -VM_INF;}
 return dot(slope,a+d*select(left,right,dot(slope,d)>0.));
}
fn vmDet(a:vec2f,b:vec2f)->f32{return a.x*b.y-a.y*b.x;}
fn vmSupport(a:vec2f,b:vec2f,c:vec2f,s:vec2f,pad:f32)->f32{
 let p=select(vec2f(-.5),vec2f(.5),s>=vec2f(0));
 let signs=vec3f(vmDet(b-a,p-a),vmDet(c-b,p-b),vmDet(a-c,p-c));
 if all(signs>=vec3f(-.0001))||all(signs<=vec3f(.0001)){return dot(p,s);}
 return max(vmEdgeMaximum(a,b,s,pad),max(vmEdgeMaximum(b,c,s,pad),vmEdgeMaximum(c,a,s,pad)));
}

// Clip an edge to a horizontal strip. Return its x extent, including
// horizontal edges and vertices exactly on a pixel boundary.
fn vmStrip(a:vec2f,b:vec2f,y:vec2f)->vec2f{
 let d=b-a;
 if max(a.y,b.y)<y.x||min(a.y,b.y)>y.y{return vec2f(VM_INF,-VM_INF);}
 if abs(d.y)<1e-8{return vec2f(min(a.x,b.x),max(a.x,b.x));}
 let x=a.x+clamp((y-a.y)/d.y,vec2f(0),vec2f(1))*d.x;
 return vec2f(min(x.x,x.y),max(x.x,x.y));
}
fn vmProjectCover(v:vec3f,scale:vec2f,center:vec2f)->vec3f{
 return vec3f(center+scale*(v.xy/v.z),1./v.z);
}
fn vmCoverTriangle(a:vec3f,b:vec3f,c:vec3f,g:vec4u,scale:vec2f,center:vec2f,
                   identity:vec2u,lane:u32,stride:u32,tile:vec2u){
 let size=vec2f(g.yz);
 // Expand outward for floating point error, including the endpoints of strips.
 let pad=max(.002,2e-6*max(max(abs(a.x),abs(a.y)),max(max(abs(b.x),abs(b.y)),max(abs(c.x),abs(c.y)))));
 let lo=min(a.xy,min(b.xy,c.xy))-pad;
 let hi=max(a.xy,max(b.xy,c.xy))+pad;
 if any(lo>=size)||any(hi<vec2f(0)){return;}
 let n=cross(b-a,c-a);
 let stable=abs(n.z)>1e-6*max(1.,length(b.xy-a.xy)*length(c.xy-a.xy));
 let slope=-n.xy/select(1.,n.z,stable);
 let closest=max(a.z,max(b.z,c.z));
 let tiled=stride==0u;
 let last=min(u32(min(size.y,hi.y+1.)),select(g.z,tile.y+32u,tiled));
 let start=max(u32(max(0.,lo.y)),tile.y)+select(lane,lane/8u,tiled);
 for(var y=start;y<last;y+=select(stride,8u,tiled)){
   let strip=f32(y)+vec2f(-pad,1.+pad);
   let ab=vmStrip(a.xy,b.xy,strip);
   let bc=vmStrip(b.xy,c.xy,strip);
   let ca=vmStrip(c.xy,a.xy,strip);
   let left=min(ab.x,min(bc.x,ca.x))-pad;
   let right=max(ab.y,max(bc.y,ca.y))+pad;
   if right<0.||left>=size.x{continue;}
   let end=min(u32(min(size.x,right+1.)),select(g.y,tile.x+32u,tiled));
   let first=max(u32(max(0.,left)),tile.x)+select(0u,lane%8u,tiled);
   for(var x=first;x<end;x+=select(1u,8u,tiled)){
     let p=vec2u(x,y);
     let cell=vmAt(g,p);
     if all(cacheIdentity(cell)==identity){continue;}
     // 1/z is affine in screen coordinates. Bound it over the entire
     // pixel, capped by the closest vertex. Edge-on triangles use only
     // the vertex bound.
     let xy=vec2f(p)+.5;
     let depth=a.z+dot(slope,xy-a.xy);
     let margin=2e-6*closest;
     var extra=select(closest,min(closest,depth+(.5+pad)*dot(abs(slope),vec2f(1))+margin),stable);
     if VM_RELATIVE{
       let s=vmRead(0u,g,p);
       if s.object>=VM_INVALID{extra=VM_INF;}
       else{
         let front=-vmHeight(s,(xy-center)/scale);
         let grad=-s.model.xy/scale;
         // Maximize the difference at the same position. Independent
         // min/max depths would reject even an exactly coplanar seam.
         extra=select(closest-front+.5*dot(abs(grad),vec2f(1)),
          depth-front+.5*dot(abs(slope-grad),vec2f(1)),stable);
         if extra<=0.{continue;}
         if VM_TIGHT && stable{
           // Avoid extrapolating the neighbor across a real crease.
           // Ignore sub-epsilon excursions caused by projection roundoff.
           extra=depth-front+vmSupport(a.xy-xy,b.xy-xy,c.xy-xy,slope-grad,.00001);
           if extra<=margin{continue;}
         }
       }
     }
     atomicMax(&vmCover[cell],bitcast<u32>(max(0.,extra)));
   }
 }
}
fn vmRasterInstance(i:u32,lane:u32,stride:u32,tile:vec2u){
 var lo=0u;var hi=VM_OBJECTS;
 while hi-lo>1u{
   let mid=(lo+hi)/2u;
   if vmLayout[VM_OFFSETS+mid].x<=i{lo=mid;}else{hi=mid;}
 }
 let face=models[lo].faces.offset+(i-vmLayout[VM_OFFSETS+lo].x);
 let a=vdLocal(vdTriangle(face,lo,0u),0u);
 let b=vdLocal(vdTriangle(face,lo,1u),0u);
 let c=vdLocal(vdTriangle(face,lo,2u),0u);
 let bounds=vdPlaneConfig(0u).bounds;
 let z=bounds.z;
 if max(a.z,max(b.z,c.z))<z||min(a.z,min(b.z,c.z))>bounds.w{return;}
 let g=vmGrid(0u,0u);
 let center=.5*vec2f(g.yz);let scale=center/bounds.xy;
 let identity=vec2u(face,lo);
 if min(a.z,min(b.z,c.z))>=z{
   let p=vmProjectCover(a,scale,center);let q=vmProjectCover(b,scale,center);let r=vmProjectCover(c,scale,center);
   let extent=min(vec2f(g.yz),max(p.xy,max(q.xy,r.xy)))-max(vec2f(0),min(p.xy,min(q.xy,r.xy)));
   if any(extent<vec2f(-.01)){return;}
   if stride==1u && (extent.x+1.)*(extent.y+1.)>256.{
      if VM_TILED && vmQueueTiles(i,min(p.xy,min(q.xy,r.xy)),max(p.xy,max(q.xy,r.xy)),g.yz){return;}
      vmLarge[atomicAdd(&vmLargeCount,1u)]=i;return;
   }
   vmCoverTriangle(p,q,r,g,scale,center,identity,lane,stride,tile);
   return;
 }
 if stride==1u && !VM_TILED{vmLarge[atomicAdd(&vmLargeCount,1u)]=i;return;}
 // Near-plane clipping produces at most a quad.
 var v=array<vec3f,3>(a,b,c);
 var poly:array<vec3f,4>;var count=0u;
 for(var j=0u;j<3u;j++){
   let u=v[j];let w=v[(j+1u)%3u];
   if u.z>=z{poly[count]=vmProjectCover(u,scale,center);count++;}
   if (u.z>=z)!=(w.z>=z){
     let cut=vec3f(mix(u.xy,w.xy,(z-u.z)/(w.z-u.z)),z);
     poly[count]=vmProjectCover(cut,scale,center);count++;
   }
 }
 if stride==1u{
    var low=poly[0].xy;var high=low;
    for(var j=1u;j<count;j++){low=min(low,poly[j].xy);high=max(high,poly[j].xy);}
    if any(high<vec2f(-.01))||any(low>vec2f(g.yz)+.01){return;}
    if !vmQueueTiles(i,low,high,g.yz){vmLarge[atomicAdd(&vmLargeCount,1u)]=i;}
    return;
 }
 for(var j=2u;j<count;j++){
   vmCoverTriangle(poly[0],poly[j-1u],poly[j],g,scale,center,identity,lane,stride,tile);
 }
}
@compute @workgroup_size(64) fn vmConservative(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
 let i=vmIndex(id);
 if i<VM_TRIANGLES{vmRasterInstance(i,0u,1u,vec2u(0));}
 workgroupBarrier();
 if lane==0u{vmLargeSize=atomicLoad(&vmLargeCount);}
 let count=workgroupUniformLoad(&vmLargeSize);
 for(var j=0u;j<count;j++){vmRasterInstance(vmLarge[j],lane,64u,vec2u(0));}
}
@compute @workgroup_size(64) fn vmCoverTiles(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
 let count=min(atomicLoad(&vmCover[VM_PIXELS]),VM_CAPACITY);
 for(var k=group.x;k<count;k+=2048u){
    let i=atomicLoad(&vmCover[VM_PIXELS+1u+2u*k]);
    let xy=atomicLoad(&vmCover[VM_PIXELS+2u+2u*k]);
    vmRasterInstance(i,lane,0u,vec2u(xy&65535u,xy>>16u));
 }
}
`;
