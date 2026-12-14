// Private replay storage after the production admission area. The renderer
// already emitted the compacted list of in-view point handles and its size.
fn vrOffset(i:u32)->u32{return arrayLength(&rescueInput.transient)-VR_WORDS+i;}
fn vrGet(i:u32)->u32{return atomicLoad(&rescueInput.transient[vrOffset(i)]);}
fn vrPut(i:u32,v:u32){atomicStore(&rescueInput.transient[vrOffset(i)],v);}
fn vrInc(i:u32)->u32{return atomicAdd(&rescueInput.transient[vrOffset(i)],1u);}
fn vrCount()->u32{return atomicLoad(&rescueInput.offerCounts[3]);}
var<workgroup> vrShared:array<u32,56>;
fn vrInit(id:vec3u){
  let k=id.x&63u;
  if k<56u{vrShared[k]=vrGet(k);}
  workgroupBarrier();
}
fn vrParams(i:u32)->u32{return vrShared[i];}
fn vrPoint(i:u32)->u32{return atomicLoad(&rescueInput.transient[rescueOfferIndex(i)]);}
fn vrSample(point:u32)->HistorySample{cacheBoundPoint=point;return cacheBoundSample();}
fn vrVec(i:u32)->vec3f{return bitcast<vec3f>(vec3u(vrParams(i),vrParams(i+1),vrParams(i+2)));}
fn vrRaw(i:u32)->vec3f{return bitcast<vec3f>(vec3u(vrGet(i),vrGet(i+1),vrGet(i+2)));}
fn vrWrite(i:u32,p:vec3f){let v=bitcast<vec3u>(p);vrPut(i,v.x);vrPut(i+1,v.y);vrPut(i+2,v.z);}
const VR_HISTORY=128u;
const VR_TRUTH=VR_HISTORY+VR_CAP;
const VR_OUTPUT=VR_TRUTH+VR_CAP;
const VR_LIST=VR_OUTPUT+VR_CAP;
const VR_TILE=VR_LIST+VR_CAP;
const VR_BIN=4u;
fn vrRay(p:vec3f)->Ray{return Ray(viewMatrix[3].xyz,normalize(p-viewMatrix[3].xyz));}
fn vrBand(s:HistorySample)->f32{return 12.*max(VR_TOL,2e-6*max(1.,length(s.position)));}
fn vrDepth(s:HistorySample)->f32{return distance(viewMatrix[3].xyz,s.position);}

// Query a tube by enlarging each slab by the radius. Never prune against
// a closest hit. A competing leaf triangle's bounds alone can veto a proof.
fn vrBox(ray:BoxRay,box:BoundingVolume,pad:vec3f,span:Interval)->bool{
  return intersectBox(ray,BoundingVolume(box.min-pad,0,box.max+pad,0u),span).hit;
}
// Reject a parallel tube if the triangle and center ray are separated on
// any transverse edge axis. AABB overlap alone fails for both halves of a quad.
fn vrSeparated(a:vec3f,b:vec3f,c:vec3f,axis:vec3f,pad:vec3f)->bool{
  let margin=dot(abs(axis),pad);
  let h=vec3f(dot(axis,a),dot(axis,b),dot(axis,c));
  return all(h>vec3f(margin))||all(h<vec3f(-margin));
}
fn vrMesh(r:Ray,span:Interval,radius:f32,ignore:vec2u,obj:u32)->bool{
  let m=models[obj];if m.faces.count==0u{return true;}
  let x=m.inverseWorld;
  let ray=prepareBoxRay(Ray((x*vec4f(r.pos,1)).xyz,(x*vec4f(r.dir,0)).xyz));
  let pad=(abs(x[0].xyz)+abs(x[1].xyz)+abs(x[2].xyz))*radius+vec3f(.0001);
  var top=1u;meshTraversalStack[0]=0u;
  while top>0u{
    top--;let k=meshTraversalStack[top];let node=bvh[m.bvh.offset+k];
    if !vrBox(ray,node,pad,span){continue;}
    if node.rightIdx>=0{meshTraversalStack[top]=k+1u;meshTraversalStack[top+1u]=u32(node.rightIdx);top+=2u;continue;}
    for(var j=0u;j<node.facesCount;j++){
      let face=m.faces.offset+bvhFaces[u32(~node.rightIdx)+j];
      if all(vec2u(face,obj)==ignore){continue;}
      let f=faces[face];let a=f.p0;let b=a+f.e1;let c=a+f.e2;
      let eps=pad+1e-6*(abs(f.e1)+abs(f.e2));
      if vrBox(ray,BoundingVolume(min(a,min(b,c)),0,max(a,max(b,c)),0u),eps,span){
        let direction=(x*vec4f(r.dir,0)).xyz;
        let u=a-ray.position;let v=b-ray.position;let w=c-ray.position;
        if vrSeparated(u,v,w,cross(direction,f.e1),eps)||vrSeparated(u,v,w,cross(direction,f.e2),eps)||vrSeparated(u,v,w,cross(direction,c-b),eps){continue;}
        return false;
      }
    }
  }
  return true;
}
fn vrFree(r:Ray,span:Interval,radius:f32,ignore:vec2u)->bool{
  let ray=prepareBoxRay(r);var top=1u;sceneTraversalStack[0]=0u;
  while top>0u{
    top--;let k=sceneTraversalStack[top];let node=bvh[VR_ROOT+k];
    if !vrBox(ray,node,vec3f(radius),span){continue;}
    if node.rightIdx>=0{sceneTraversalStack[top]=k+1u;sceneTraversalStack[top+1u]=u32(node.rightIdx);top+=2u;continue;}
    for(var j=0u;j<node.facesCount;j++){
      if !vrMesh(r,span,radius,ignore,bvhFaces[u32(~node.rightIdx)+j]){return false;}
    }
  }
  return true;
}

// Controlled dynamic occluder in the initial camera's coordinate frame.
// x, half width, half height and distance. The oracle intersects the actual
// rectangle, while invalidation sees only its old and new projected bounds.
fn vrPanel(i:u32)->vec4f{return vec4f(vrVec(i),bitcast<f32>(vrParams(i+3)));}
fn vrWorld(p:vec3f)->vec3f{return vrRaw(24u)+vrRaw(27u)*p.x+vrRaw(30u)*p.y+vrRaw(33u)*p.z;}
fn vrInterval(ray:Ray)->Interval{
  var span=primaryCameraInterval(ray);
  span.min=max(span.min,bitcast<f32>(vrParams(53u))/max(1e-20,-(viewInvMatrix*vec4f(ray.dir,0)).z));
  return span;
}
fn vrScene(r:Ray,span:Interval)->BVHIntersectionResult{
  var h=primaryScene(r,span);let panel=vrPanel(8u);
  if panel.w<=0.{return h;}
  let normal=vrVec(33u);let origin=vrVec(24u)+vrVec(27u)*panel.x-normal*panel.w;
  let t=dot(origin-r.pos,normal)/dot(normal,r.dir);
  if t>span.min&&t<h.barycentric.x{
    let diff=r.pos+t*r.dir-origin;
    if abs(dot(diff,vrVec(27u)))<panel.y&&abs(dot(diff,vrVec(30u)))<panel.z{
      h=BVHIntersectionResult(true,vec3f(t,0,0),0xfffffffeu,0xfffffffeu);
    }
  }
  return h;
}
@compute @workgroup_size(1) fn vrSetup(){
  if vrGet(4u)==0u||vrGet(55u)==1u{
    vrWrite(24u,viewMatrix[3].xyz);vrWrite(27u,viewMatrix[0].xyz);vrWrite(30u,viewMatrix[1].xyz);vrWrite(33u,viewMatrix[2].xyz);
  }
  let prefix=VR_NEAR*4.;
  vrPut(39u,0u);
  if vrGet(11u)==0u&&vrGet(15u)==0u&&vrFree(Ray(viewMatrix[3].xyz,vec3f(0,0,1)),Interval(0.,prefix),prefix+.001,vec2u(MISS_OBJECT)){
    vrPut(39u,bitcast<u32>(prefix));
  }
  // Project both endpoint bounds into the current view. If any vertex of a
  // box is clipped, invalidate the entire viewport for that box.
  for(var j=0u;j<2u;j++){
    let panel=vec4f(vrRaw(8u+j*4u),bitcast<f32>(vrGet(11u+j*4u)));var lo=vec3f(1e30);var hi=vec3f(-1e30);
    if panel.w>0.{
      for(var k=0u;k<4u;k++){
        let uv=vec2f(f32(k&1u),f32(k>>1u))*2.-1.;
        var s:HistorySample;s.objectIdx=0u;
        s.position=vrWorld(vec3f(vec2f(panel.x,0)+panel.yz*uv,-panel.w));
        let p=projectHistorySample(s);
        if !(p.z>VR_NEAR){lo=vec3f(-1e10);hi=vec3f(1e10);break;}
        lo=min(lo,p);hi=max(hi,p);
      }
    }
    vrWrite(40u+j*6u,lo-vec3f(1,1,.001));vrWrite(43u+j*6u,hi+vec3f(1,1,.001));
  }
}
fn vrDirty(p:vec3f,depth:bool,old:bool)->bool{
  for(var j=0u;j<select(1u,2u,old);j++){
    let lo=vrVec(40u+j*6u);let hi=vrVec(43u+j*6u);
    if all(p.xy>=lo.xy)&&all(p.xy<=hi.xy)&&(!depth||p.z+.001>=lo.z){return true;}
  }
  return false;
}
fn vrTileWidth()->u32{return (viewport.x+VR_BIN-1u)/VR_BIN;}
fn vrAnchor(k:u32)->vec2u{return min(viewport-1u,vec2u(k%vrTileWidth(),k/vrTileWidth())*VR_BIN+VR_BIN/2u);}
fn vrRadius(d:f32)->f32{return max(.002,d*VR_RADIUS);}
@compute @workgroup_size(64) fn vrBuild(@builtin(global_invocation_id) id:vec3u){
  let k=rescueInvocation(id);
  if k>=vrTileWidth()*((viewport.y+VR_BIN-1u)/VR_BIN){return;}
  vrPut(VR_TILE+k,0u);
  let a=primaryRasterSurface(vrAnchor(k),0u);if a.object==MISS_OBJECT{return;}
  let d=distance(a.position,viewMatrix[3].xyz);
  if vrFree(vrRay(a.position),Interval(0.,d*1.025+.002),vrRadius(d)+.001,vec2u(a.face,a.object)){
    vrPut(VR_TILE+k,1u);
  }
}
fn vrTarget(s:HistorySample,r:Ray,band:f32)->bool{
  let span=vrInterval(r);let d=vrDepth(s);
  if !(d>span.min+band&&d<span.max-band){return false;}
  let m=models[s.objectIdx];let f=faces[s.faceIdx];
  let localRay=Ray((m.inverseWorld*vec4f(r.pos,1)).xyz,(m.inverseWorld*vec4f(r.dir,0)).xyz);
  let hit=rayIntersectGeometry(localRay,f,span);
  if !hit.hit||distance(r.pos+r.dir*hit.barycentric.x,s.position)>band/12.{return false;}
  let n=worldNormalForGeometry(Geometry(s.position,1.,s.faceIdx,s.objectIdx));
  return materials[f.materialIdx].doubleSided==0u||u32(dot(n,r.dir)<0.)==s.frontFace;
}
fn vrBoundary(s:HistorySample,p:vec3f)->bool{
  let xy=vec2u(p.xy)/VR_BIN;let k=xy.y*vrTileWidth()+xy.x;
  if vrGet(VR_TILE+k)==0u{return false;}
  let a=primaryRasterSurface(vrAnchor(k),0u);
  if a.object!=s.objectIdx||a.face!=s.faceIdx{return false;}
  let axis=vrRay(a.position);let d=distance(a.position,axis.pos);let band=vrBand(s);
  let delta=s.position-axis.pos;let t=dot(delta,axis.dir);
  if !(t>band&&t+band<d*1.025&&length(delta-t*axis.dir)+band<vrRadius(d)){return false;}
  return vrTarget(s,vrRay(s.position),band);
}

fn vrDecision(point:u32,s:HistorySample,p:vec3f,mode:u32)->u32{
  if s.objectIdx==MISS_OBJECT{return 9u;}
  let hist=vrGet(VR_HISTORY+point);
  let prior=hist&15u;
  let valid=vrParams(4u)>0u&&(hist>>5u)==vrParams(4u)&&s.birth<frame.counter;
  let changed=vrParams(7u)!=0u;
  let sameEye=all(viewMatrix[3].xyz==vrVec(16u));
  let stationary=frame.motion==0u&&sameEye&&vrParams(53u)==vrParams(54u);
  if mode==10u{
    if all(readPrimaryIdentityMaps(vec2i(p.xy),0u).xy==vec2u(s.faceIdx,s.objectIdx)){return 0u;}
    return 9u;
  }
  if mode==9u{return select(9u,prior,valid);}
  if changed&&mode<5u{return 9u;}
  if changed&&vrDirty(p,mode!=6u,mode!=8u){return 9u;}
  if valid&&stationary{return prior;}
  if valid&&sameEye&&(mode==1u||mode==2u||mode==5u||mode==11u){
    let r=vrRay(s.position);let d=vrDepth(s);let span=vrInterval(r);
    let oldForward=-(previousViewInvMatrix*vec4f(r.dir,0)).z;
    let oldNear=max(VR_NEAR,bitcast<f32>(vrParams(54u)))/max(oldForward,1e-20);let oldFar=VR_FAR/max(oldForward,1e-20);
    let band=vrBand(s);
    if oldForward>0.&&d-band>max(span.min,oldNear)&&d+band<min(span.max,oldFar){
      if prior==0u&&span.min>=oldNear{return 0u;}
      if mode!=1u{
        // Far changes past the target cannot change its rank. Check the
        // symmetric difference at the near plane, including the peel epsilon.
        if mode!=2u&&max(oldNear,span.min)+band<bitcast<f32>(vrParams(39u)){return prior;}
        if (span.min==oldNear||(vrParams(11u)==0u&&vrFree(r,Interval(min(span.min,oldNear)-band,max(span.min,oldNear)+band),.0001,vec2u(MISS_OBJECT)))){return prior;}
      }
    }
  }
  if (mode==3u||mode==5u)&&valid&&prior==0u&&(hist&16u)!=0u&&
      distance(viewMatrix[3].xyz,vrVec(16u))<=bitcast<f32>(vrParams(20u)){
    if vrTarget(s,vrRay(s.position),vrBand(s)){return 0u;}
  }
  if (mode==4u||mode==5u)&&vrBoundary(s,p){return 0u;}
  return 9u;
}
@compute @workgroup_size(64) fn vrOracle(@builtin(global_invocation_id) id:vec3u){
  vrInit(id);
  let i=rescueInvocation(id);if i>=vrCount(){return;}
  let point=vrPoint(i);if point>=VR_CAP||i>=VR_CAP{vrPut(57u,1u);return;}
  counter=frame.counter;
  let s=vrSample(point);
  let zoom=bitcast<f32>(vrParams(52u));
  if zoom>1.&&any(abs(projectHistorySample(s).xy-viewportf*.5)*zoom>=viewportf*.5){vrPut(VR_TRUTH+i,15u);return;}
  vrPut(VR_TRUTH+i,min(8u,vrVisible(s,CACHE_NONE)));
}
@compute @workgroup_size(64) fn vrFilter(@builtin(global_invocation_id) id:vec3u){
  vrInit(id);
  let i=rescueInvocation(id);if i>=vrCount()||i>=VR_CAP{return;}
  let point=vrPoint(i);if point>=VR_CAP{return;}
  let s=vrSample(point);let p=projectHistorySample(s);
  let zoom=bitcast<f32>(vrParams(52u));
  if zoom>1.&&any(abs(p.xy-viewportf*.5)*zoom>=viewportf*.5){vrPut(VR_OUTPUT+i,15u);return;}
  let result=vrDecision(point,s,p,vrParams(5u));
  if result<=8u{vrPut(VR_OUTPUT+i,result);return;}
  let j=vrInc(3u);vrPut(VR_LIST+j,i);
  if (j&63u)==0u{
    let g=j>>6u;
    if g<256u{atomicMax(&rescueInput.transient[vrOffset(0u)],g+1u);}
    if g%256u==0u{vrInc(1u);}
    if g==0u{vrPut(2u,1u);}
  }
}
@compute @workgroup_size(64) fn vrTrace(@builtin(global_invocation_id) id:vec3u){
  vrInit(id);
  let j=rescueInvocation(id);if j>=vrGet(3u){return;}
  let i=vrGet(VR_LIST+j);counter=frame.counter;
  vrPut(VR_OUTPUT+i,min(8u,vrVisible(vrSample(vrPoint(i)),CACHE_NONE))|16u);
}
@compute @workgroup_size(64) fn vrCheck(@builtin(global_invocation_id) id:vec3u){
  vrInit(id);
  let i=rescueInvocation(id);if i>=vrCount()||i>=VR_CAP{return;}
  let actual=vrGet(VR_OUTPUT+i);let truth=(vrGet(VR_TRUTH+i)&15u);
  if truth==15u{vrInc(78u);return;}
  if actual<16u{vrInc(64u+truth);}
  if (actual&15u)!=truth{
    vrInc(73u);
    if truth==0u{vrInc(74u);}
    if (actual&15u)==0u{vrInc(75u);}
    if actual>=16u{vrInc(76u);}
  }
  if vrParams(53u)==0u&&vrGet(8u+3u)==0u&&min(8u,rescueValue(4u+vrPoint(i))/(viewport.x*viewport.y))!=truth{vrInc(77u);}
}
@compute @workgroup_size(64) fn vrSave(@builtin(global_invocation_id) id:vec3u){
  vrInit(id);
  let i=rescueInvocation(id);if i>=vrCount()||i>=VR_CAP{return;}
  let point=vrPoint(i);if point>=VR_CAP{return;}
  if (vrGet(VR_TRUTH+i)&15u)==15u{return;}
  vrPut(VR_HISTORY+point,((vrParams(4u)+1u)<<5u)|(vrGet(VR_TRUTH+i)&15u));
}
@compute @workgroup_size(64) fn vrClearance(@builtin(global_invocation_id) id:vec3u){
  vrInit(id);
  let i=rescueInvocation(id);if i>=vrCount()||i>=VR_CAP||(vrGet(VR_TRUTH+i)&15u)!=0u{return;}
  let point=vrPoint(i);if point>=VR_CAP{return;}
  let s=vrSample(point);if s.objectIdx==MISS_OBJECT{return;}
  let d=vrDepth(s);let band=vrBand(s);let radius=bitcast<f32>(vrParams(6u));
  if vrFree(vrRay(s.position),Interval(0.,d+band),radius+band,vec2u(s.faceIdx,s.objectIdx)){
    vrPut(VR_HISTORY+point,vrGet(VR_HISTORY+point)|16u);
  }
}
@compute @workgroup_size(1) fn vrFinish(){
  vrWrite(16u,viewMatrix[3].xyz);vrPut(20u,vrGet(6u));
}
