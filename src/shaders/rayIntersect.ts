export default /* wgsl */ `
  struct FaceIntersectonResult {barycentric:vec3f,hit:bool}
  fn intersectTriangle(ray:Ray,face:Face,interval:Interval,backface:bool)->FaceIntersectonResult {
    let p0=faceVertex(face,0u);let e1=face.e1;let e2=face.e2;
    let h=cross(ray.dir,e2);let det=dot(e1,h);
    if abs(det)<1e-10 || (backface && det>=0.0) {return FaceIntersectonResult(vec3f(interval.max,0,0),false);}
    let inverseDet=1.0/det;let s=ray.pos-p0;let u=dot(s,h)*inverseDet;
    if u<0.0||u>1.0{return FaceIntersectonResult(vec3f(interval.max,0,0),false);}
    let q=cross(s,e1);let v=dot(ray.dir,q)*inverseDet;
    if v<0.0||u+v>1.0{return FaceIntersectonResult(vec3f(interval.max,0,0),false);}
    let t=dot(e2,q)*inverseDet;
    let accepted=intervalSurrounds(interval,t)&&visibleMaterial(face,vec2f(u,v),det>0.0);
    return FaceIntersectonResult(vec3f(t,u,v),accepted);
  }
  fn rayIntersectFace(ray:Ray,face:Face,interval:Interval)->FaceIntersectonResult{return intersectTriangle(ray,face,interval,false);}
  fn rayIntersectBackface(ray:Ray,face:Face,interval:Interval)->FaceIntersectonResult{return intersectTriangle(ray,face,interval,true);}
  struct BVIntersectionResult {hit:bool,t:f32}
  // One reciprocal per ray axis, shared by every box in a traversal. Parallel
  // slabs use finite sentinels so rays on box faces never evaluate 0 * infinity.
  struct BoxRay {position:vec3f,inverse:vec3f,parallel:vec3<bool>}
  fn prepareBoxRay(ray:Ray)->BoxRay {
    let parallel=abs(ray.dir)<vec3f(1e-20);
    return BoxRay(ray.pos,vec3f(1)/select(ray.dir,vec3f(1),parallel),parallel);
  }
  fn intersectBox(ray:BoxRay,bv:BoundingVolume,interval:Interval)->BVIntersectionResult {
    if any(ray.parallel&((ray.position<bv.min)|(ray.position>bv.max))){return BVIntersectionResult(false,interval.max);}
    let a=(bv.min-ray.position)*ray.inverse;let b=(bv.max-ray.position)*ray.inverse;
    let low=select(min(a,b),vec3f(-3.402823e38),ray.parallel);
    let high=select(max(a,b),vec3f(3.402823e38),ray.parallel);
    let near=max(interval.min,max(low.x,max(low.y,low.z)));
    let far=min(interval.max,min(high.x,min(high.y,high.z)));
    return BVIntersectionResult(near<=far,near);
  }
`;
