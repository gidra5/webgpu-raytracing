import { BVH_MAX_DEPTH } from '../bv';

/** TLAS and mesh BVHs share one storage buffer; instance rays preserve world-space t. */
export default (tlasOffset = 0) => /* wgsl */ `
  struct BVHIntersectionResult { hit:bool, barycentric:vec3f, faceIdx:u32, objectIdx:u32 }
  const BV_MAX_STACK_DEPTH = ${BVH_MAX_DEPTH + 1};
  fn miss(maxDist:f32)->BVHIntersectionResult {return BVHIntersectionResult(false,vec3f(maxDist,0,0),0u,0u);}
  fn validRay(ray:Ray)->bool {
    return all(abs(ray.pos)<vec3f(3.402823e38)) && all(abs(ray.dir)<vec3f(3.402823e38)) && dot(ray.dir,ray.dir)>1e-30;
  }
  fn traceObject(worldRay:Ray,objectIdx:u32,interval:Interval,anyHit:bool,backface:bool)->BVHIntersectionResult {
    if !validRay(worldRay){return miss(interval.max);}
    let model=models[objectIdx];
    let ray=Ray((model.inverseWorld*vec4f(worldRay.pos,1)).xyz,(model.inverseWorld*vec4f(worldRay.dir,0)).xyz);
    var result=miss(interval.max);var stack:array<u32,BV_MAX_STACK_DEPTH>;var top=1u;stack[0]=0u;
    while top>0u {
      top--;let idx=stack[top];let node=bvh[model.bvh.offset+idx];
      if !rayIntersectBV(ray,node,Interval(interval.min,result.barycentric.x)).hit {continue;}
      if node.rightIdx<0 {
        for(var i=0u;i<node.facesCount;i++) {
          let faceIdx=model.faces.offset+bvhFaces[node.facesOffset+i];let face=faces[faceIdx];
          var hit:FaceIntersectonResult;
          if backface {hit=rayIntersectBackface(ray,face,Interval(interval.min,result.barycentric.x));}
          else {hit=rayIntersectFace(ray,face,Interval(interval.min,result.barycentric.x));}
          if hit.hit {result=BVHIntersectionResult(true,hit.barycentric,faceIdx,objectIdx);if anyHit{return result;}}
        }
       } else {
        let left=idx+1u;let right=u32(node.rightIdx);
        let range=Interval(interval.min,result.barycentric.x);
        let a=rayIntersectBV(ray,bvh[model.bvh.offset+left],range);
        let b=rayIntersectBV(ray,bvh[model.bvh.offset+right],range);
        if a.hit&&b.hit {stack[top]=select(left,right,a.t<=b.t);stack[top+1u]=select(right,left,a.t<=b.t);top+=2u;}
        else if a.hit {stack[top]=left;top++;}
        else if b.hit {stack[top]=right;top++;}
      }
    }
    return result;
  }
  fn traceScene(ray:Ray,interval:Interval,anyHit:bool,backface:bool)->BVHIntersectionResult {
    if !validRay(ray){return miss(interval.max);}
    var result=miss(interval.max);var stack:array<u32,BV_MAX_STACK_DEPTH>;var top=1u;stack[0]=0u;
    while top>0u {
      top--;let idx=stack[top];let node=bvh[${tlasOffset}u+idx];
      if !rayIntersectBV(ray,node,Interval(interval.min,result.barycentric.x)).hit{continue;}
      if node.rightIdx<0 {
        for(var i=0u;i<node.facesCount;i++) {
          let hit=traceObject(ray,bvhFaces[node.facesOffset+i],Interval(interval.min,result.barycentric.x),anyHit,backface);
          if hit.hit {result=hit;if anyHit{return result;}}
        }
       } else {
        let left=idx+1u;let right=u32(node.rightIdx);
        let range=Interval(interval.min,result.barycentric.x);
        let a=rayIntersectBV(ray,bvh[${tlasOffset}u+left],range);
        let b=rayIntersectBV(ray,bvh[${tlasOffset}u+right],range);
        if a.hit&&b.hit {stack[top]=select(left,right,a.t<=b.t);stack[top+1u]=select(right,left,a.t<=b.t);top+=2u;}
        else if a.hit {stack[top]=left;top++;}
        else if b.hit {stack[top]=right;top++;}
      }
    }
    return result;
  }
  fn rayIntersectBVH(ray:Ray,interval:Interval)->BVHIntersectionResult{return traceScene(ray,interval,false,false);}
  fn rayBackfaceIntersectBVH(ray:Ray,interval:Interval)->BVHIntersectionResult{return traceScene(ray,interval,false,true);}
  fn rayIntersectBVHAnyHit(ray:Ray,maxDist:f32)->bool{return traceScene(ray,Interval(0.00001,maxDist),true,false).hit;}
  fn rayIntersectObjectBVH(ray:Ray,idx:u32,interval:Interval)->BVHIntersectionResult{return traceObject(ray,idx,interval,false,false);}
`;
