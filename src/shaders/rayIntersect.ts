export default /* wgsl */ `
  struct FaceIntersectonResult {barycentric:vec3f,hit:bool}
  fn intersectTriangleWithGeometry(ray:Ray,face:Face,interval:Interval,backface:bool,geometryOnly:bool)->FaceIntersectonResult {
    let p0=faceVertex(face,0u);let e1=face.e1;let e2=face.e2;
    let h=cross(ray.dir,e2);let det=dot(e1,h);
    if abs(det)<1e-10 || (backface && det>=0.0) {return FaceIntersectonResult(vec3f(interval.max,0,0),false);}
    let inverseDet=1.0/det;let s=ray.pos-p0;let u=dot(s,h)*inverseDet;
    // A shared edge must not become a crack when the two f32 evaluations round
    // outward. Limit acceptance to four unit-range ulps and clamp only the
    // interpolation coordinates; the ray distance and stored point stay exact.
    let edgeTolerance=4.7683716e-7;
    if u< -edgeTolerance||u>1.0+edgeTolerance{return FaceIntersectonResult(vec3f(interval.max,0,0),false);}
    let q=cross(s,e1);let v=dot(ray.dir,q)*inverseDet;
    if v< -edgeTolerance||u+v>1.0+edgeTolerance{return FaceIntersectonResult(vec3f(interval.max,0,0),false);}
    let t=dot(e2,q)*inverseDet;
    var uv=max(vec2f(u,v),vec2f(0));if uv.x+uv.y>1.0{uv/=uv.x+uv.y;}
    let accepted=intervalSurrounds(interval,t)&&visibleMaterial(face,uv,geometryOnly||det>0.0);
    return FaceIntersectonResult(vec3f(t,uv),accepted);
  }
  fn intersectTriangle(ray:Ray,face:Face,interval:Interval,backface:bool)->FaceIntersectonResult{return intersectTriangleWithGeometry(ray,face,interval,backface,false);}
  fn rayIntersectFace(ray:Ray,face:Face,interval:Interval)->FaceIntersectonResult{return intersectTriangleWithGeometry(ray,face,interval,false,false);}
  fn rayIntersectBackface(ray:Ray,face:Face,interval:Interval)->FaceIntersectonResult{return intersectTriangleWithGeometry(ray,face,interval,true,false);}
  fn rayIntersectGeometry(ray:Ray,face:Face,interval:Interval)->FaceIntersectonResult{return intersectTriangleWithGeometry(ray,face,interval,false,true);}
  struct BVIntersectionResult {hit:bool,t:f32}
  // One reciprocal per ray axis, shared by every box in a traversal. Parallel
  // slabs use finite sentinels so rays on box faces never evaluate 0 * infinity.
  struct BoxRay {position:vec3f,inverse:vec3f,parallel:vec3<bool>}
  fn prepareBoxRay(ray:Ray)->BoxRay {
    let parallel=abs(ray.dir)<vec3f(1e-20);
    return BoxRay(ray.pos,vec3f(1)/select(ray.dir,vec3f(1),parallel),parallel);
  }
  fn intersectBox(ray:BoxRay,bv:BoundingVolume,interval:Interval)->BVIntersectionResult {
    let a=(bv.min-ray.position)*ray.inverse;let b=(bv.max-ray.position)*ray.inverse;
    // Parallel inside slabs impose no bound; outside slabs make the interval
    // empty. Encode both cases without a divergent per-node early return.
    let outside=ray.parallel&((ray.position<bv.min)|(ray.position>bv.max));
    let low=select(select(min(a,b),vec3f(-3.402823e38),ray.parallel),vec3f(3.402823e38),outside);
    let high=select(select(max(a,b),vec3f(3.402823e38),ray.parallel),vec3f(-3.402823e38),outside);
    let near=max(interval.min,max(low.x,max(low.y,low.z)));
    let far=min(interval.max,min(high.x,min(high.y,high.z)));
    return BVIntersectionResult(near<=far,near);
  }
`;
