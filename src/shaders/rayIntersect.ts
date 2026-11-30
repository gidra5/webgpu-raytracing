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
  fn rayIntersectBV(ray:Ray,bv:BoundingVolume,interval:Interval)->BVIntersectionResult {
    var near=interval.min;var far=interval.max;
    for(var axis=0u;axis<3u;axis++) {
      if abs(ray.dir[axis])<1e-20 {if ray.pos[axis]<bv.min[axis]||ray.pos[axis]>bv.max[axis]{return BVIntersectionResult(false,interval.max);}}
      else {let a=(bv.min[axis]-ray.pos[axis])/ray.dir[axis];let b=(bv.max[axis]-ray.pos[axis])/ray.dir[axis];near=max(near,min(a,b));far=min(far,max(a,b));}
    }
    return BVIntersectionResult(near<=far,near);
  }
`;
