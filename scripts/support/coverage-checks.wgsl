// Diagnostic classifiers for Emerald, pinhole camera, eight display layers.
// 8 means no layer, 9 requests a BVH fallback.
fn covTolerance(s:HistorySample)->f32{
 return max(1e-4,2e-6*max(1.,length(s.position)));
}
fn covRay(s:HistorySample)->Ray{
 let origin=(viewMatrix*vec4f(jitter/viewportf,0,1)).xyz;
 return Ray(origin,normalize(s.position-origin));
}
fn covHit(ray:Ray,id:vec2u,interval:Interval)->FaceIntersectonResult{
 let inv=models[id.y].inverseWorld;
 let localRay=Ray((inv*vec4f(ray.pos,1.)).xyz,(inv*vec4f(ray.dir,0.)).xyz);
 return rayIntersectGeometry(localRay,faces[id.x],interval);
}
fn covNormal(s:HistorySample)->vec3f{
 return worldNormalForGeometry(Geometry(s.position,1.,s.faceIdx,s.objectIdx));
}
fn covValid(s:HistorySample,ray:Ray,hit:FaceIntersectonResult)->bool{
 if !hit.hit||distance(ray.pos+ray.dir*hit.barycentric.x,s.position)>covTolerance(s){return false;}
 return materials[faces[s.faceIdx].materialIdx].doubleSided==0u||u32(dot(covNormal(s),ray.dir)<0.)==s.frontFace;
}
fn covOffset(i:u32)->vec2i{
 return vec2i(i32(i%3u)-1,i32(i/3u)-1);
}
fn covAt(pixel:vec2i,i:u32)->vec2i{
 return clamp(pixel+covOffset(i),vec2i(0),vec2i(viewport)-1);
}
fn covSamePlane(s:HistorySample,a:RasterSurface)->bool{
 return abs(dot(a.normal,covNormal(s)))>.9999&&abs(dot(a.position-s.position,covNormal(s)))<covTolerance(s)*2.;
}
// Compare the depth on the same camera ray, even at grazing angles.
fn covBehind(s:HistorySample,ray:Ray,a:RasterSurface)->bool{
 let d=dot(a.normal,ray.dir);
 if abs(d)<.001{return false;}
 let t=dot(a.normal,a.position-ray.pos)/d;
 return t>distance(s.position,ray.pos)+4.*covTolerance(s)/abs(d);
}
fn covCenter(s:HistorySample,p:vec3f,mode:u32)->bool{
 let targetId=vec2u(s.faceIdx,s.objectIdx);
 let pix=vec2i(p.xy);
 let id=readPrimaryIdentityMaps(pix,0u).xy;
 if all(id==targetId){return true;}
 if mode==0u{return false;}
 if id.y!=MISS_OBJECT {
  let a=primaryRasterSurface(vec2u(pix),0u);
  if id.y==targetId.y && covSamePlane(s,a){return true;}
  if mode>=2u && id.y!=targetId.y && abs(dot(a.normal,covNormal(s)))>.999 && abs(dot(a.position-s.position,covNormal(s)))<max(covTolerance(s)*2.,p.z*.0001){return true;}
 }
 if mode>=3u{
  for(var i=0u;i<9u;i++){
   if i==4u{continue;}
   let xy=covAt(pix,i);
   if all(readPrimaryIdentityMaps(xy,0u).xy==targetId){return true;}
  }
 }
 return false;
}
// mode 0 uniform cross, 1 majority, 2 object, 3 plane, 4 any ID or plane majority,
// 5 center, 6 relaxed center and neighbors. verify 1 checks the target,
// 2 also checks minority blockers, 3 prefilters blockers behind the target plane.
fn covLocal(s:HistorySample,p:vec3f,mode:u32,verify:u32)->bool{
 let pix=vec2i(p.xy);
 let targetId=vec2u(s.faceIdx,s.objectIdx);
 var ids:array<vec2u,9>;
 var votes=0u;
 var planes=0u;
 var objects=0u;
 if mode==6u&&!covCenter(s,p,3u){return false;}
 for(var i=0u;i<9u;i++){
  if mode==0u&&verify<2u&&(i&1u)==0u&&i!=4u{continue;}
  let coord=covAt(pix,i);
  let id=readPrimaryIdentityMaps(coord,0u).xy;
  ids[i]=id;
  if all(id==targetId){votes++;}
  else if mode==0u&&((i&1u)==1u||i==4u){return false;}
  if id.y==targetId.y{
   objects++;
   if (mode==3u||mode==4u)&&covSamePlane(s,primaryRasterSurface(vec2u(coord),0u)){planes++;}
  }
 }
 if (mode==1u&&votes<5u)||(mode==2u&&objects<5u)||(mode==3u&&planes<5u)||(mode==4u&&votes==0u&&planes<5u)||(mode==5u&&any(ids[4]!=targetId)){return false;}
 if verify==0u{return true;}
 let ray=covRay(s);
 let interval=primaryCameraInterval(ray);
 let targetHit=covHit(ray,targetId,interval);
 if !covValid(s,ray,targetHit){return false;}
 if verify==1u{return true;}
 for(var i=0u;i<9u;i++){
  let id=ids[i];
  if id.y==MISS_OBJECT||all(id==targetId){continue;}
  var seen=false;
  for(var j=0u;j<i;j++){if all(ids[j]==id){seen=true;break;}}
  if seen{continue;}
  if verify==3u&&covBehind(s,ray,primaryRasterSurface(vec2u(covAt(pix,i)),0u)){continue;}
  if covHit(ray,id,Interval(interval.min,targetHit.barycentric.x+covTolerance(s))).hit{return false;}
 }
 return true;
}
fn covLayerPos(p:vec3f,l:u32,i:u32)->vec2i{
 let size=cacheLayerSize(0u,l);
 let xy=clamp(vec2i(cacheLayerXY(p.xy,0u,l))+covOffset(i),vec2i(0),vec2i(size)-1);
 return vec2i(cacheRasterPixel(vec4u(0u,vec2u(xy),l)));
}
fn covFindLayer(s:HistorySample,p:vec3f)->u32{
 for(var l=0u;l<8u;l++){
  if all(readPrimaryIdentityMaps(covLayerPos(p,l,4u),l).xy==vec2u(s.faceIdx,s.objectIdx)){return l;}
 }
 return 9u;
}
// Count distinct nearer surface depths at the sample's subpixel ray.
// A target absent from all candidate lists is uncertain.
fn covEstimateRank(s:HistorySample,p:vec3f,neighbors:bool,filterPlane:bool)->u32{
 let ray=covRay(s);
 let interval=primaryCameraInterval(ray);
 let targetId=vec2u(s.faceIdx,s.objectIdx);
 let targetHit=covHit(ray,targetId,interval);
 if !covValid(s,ray,targetHit){return 9u;}
 var blockers:array<f32,8>;
 var n=0u;
 var found=false;
 for(var l=0u;l<8u;l++){
  var ids:array<vec2u,9>;
  let taps=select(1u,9u,neighbors);
  for(var i=0u;i<taps;i++){
   let xy=covLayerPos(p,l,select(4u,i,neighbors));
   let id=readPrimaryIdentityMaps(xy,l).xy;
   ids[i]=id;
   if id.y==MISS_OBJECT{continue;}
   if all(id==targetId){found=true;continue;}
   var seen=false;
   for(var j=0u;j<i;j++){if all(ids[j]==id){seen=true;break;}}
   if seen{continue;}
   if filterPlane&&covBehind(s,ray,primaryRasterSurface(vec2u(xy),l)){continue;}
   let hit=covHit(ray,id,Interval(interval.min,targetHit.barycentric.x+covTolerance(s)));
   if !hit.hit{continue;}
   if hit.barycentric.x>=targetHit.barycentric.x-1e-5{return 9u;}
   for(var j=0u;j<n;j++){if abs(blockers[j]-hit.barycentric.x)<=1e-5{seen=true;break;}}
   if seen{continue;}
   blockers[n]=hit.barycentric.x;n++;
   if n==8u{return 9u;}
  }
 }
 return select(9u,n,found);
}
