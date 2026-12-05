import { BVH_MAX_DEPTH } from '../bv';

/** TLAS and mesh BVHs share one storage buffer; instance rays preserve world-space t. */
export default (
  tlasOffset = 0,
  meshDepth = BVH_MAX_DEPTH + 1,
  instanceDepth = BVH_MAX_DEPTH + 1
) => /* wgsl */ `
  struct BVHIntersectionResult { hit:bool, barycentric:vec3f, faceIdx:u32, objectIdx:u32 }
  struct TraversalEntry {node:u32,near:f32}
  fn miss(maxDist:f32)->BVHIntersectionResult {return BVHIntersectionResult(false,vec3f(maxDist,0,0),0u,0u);}
  fn validRay(ray:Ray)->bool {
    return all(abs(ray.pos)<vec3f(3.402823e38)) && all(abs(ray.dir)<vec3f(3.402823e38)) && dot(ray.dir,ray.dir)>1e-30;
  }
  fn traceObject(worldRay:Ray,objectIdx:u32,interval:Interval,anyHit:bool,mode:u32)->BVHIntersectionResult {
    if !validRay(worldRay){return miss(interval.max);}
    let model=models[objectIdx];
    let ray=Ray((model.inverseWorld*vec4f(worldRay.pos,1)).xyz,(model.inverseWorld*vec4f(worldRay.dir,0)).xyz);
    let boxRay=prepareBoxRay(ray);
    let root=intersectBox(boxRay,bvh[model.bvh.offset],interval);
    if !root.hit{return miss(interval.max);}
    var result=miss(interval.max);var stack:array<TraversalEntry,${meshDepth}>;var top=1u;stack[0]=TraversalEntry(0u,root.t);
    while top>0u {
      top--;let entry=stack[top];if entry.near>result.barycentric.x{continue;}
      let idx=entry.node;let node=bvh[model.bvh.offset+idx];
      if node.rightIdx<0 {
        for(var i=0u;i<node.facesCount;i++) {
          let faceIdx=model.faces.offset+bvhFaces[u32(~node.rightIdx)+i];let face=faces[faceIdx];
          var hit:FaceIntersectonResult;
          if mode==1u {hit=rayIntersectBackface(ray,face,Interval(interval.min,result.barycentric.x));}
          else if mode==2u{hit=rayIntersectGeometry(ray,face,Interval(interval.min,result.barycentric.x));}
          else {hit=rayIntersectFace(ray,face,Interval(interval.min,result.barycentric.x));}
          if hit.hit {result=BVHIntersectionResult(true,hit.barycentric,faceIdx,objectIdx);if anyHit{return result;}}
        }
       } else {
        let left=idx+1u;let right=u32(node.rightIdx);
        let range=Interval(interval.min,result.barycentric.x);
        let a=intersectBox(boxRay,bvh[model.bvh.offset+left],range);
        let b=intersectBox(boxRay,bvh[model.bvh.offset+right],range);
        if a.hit&&b.hit {stack[top]=TraversalEntry(select(left,right,a.t<=b.t),max(a.t,b.t));stack[top+1u]=TraversalEntry(select(right,left,a.t<=b.t),min(a.t,b.t));top+=2u;}
        else if a.hit {stack[top]=TraversalEntry(left,a.t);top++;}
        else if b.hit {stack[top]=TraversalEntry(right,b.t);top++;}
      }
    }
    return result;
  }
  fn traceScene(ray:Ray,interval:Interval,anyHit:bool,mode:u32)->BVHIntersectionResult {
    if !validRay(ray){return miss(interval.max);}
    let boxRay=prepareBoxRay(ray);
    let root=intersectBox(boxRay,bvh[${tlasOffset}u],interval);
    if !root.hit{return miss(interval.max);}
    var result=miss(interval.max);var stack:array<TraversalEntry,${instanceDepth}>;var top=1u;stack[0]=TraversalEntry(0u,root.t);
    while top>0u {
      top--;let entry=stack[top];if entry.near>result.barycentric.x{continue;}
      let idx=entry.node;let node=bvh[${tlasOffset}u+idx];
      if node.rightIdx<0 {
        for(var i=0u;i<node.facesCount;i++) {
          let hit=traceObject(ray,bvhFaces[u32(~node.rightIdx)+i],Interval(interval.min,result.barycentric.x),anyHit,mode);
          if hit.hit {result=hit;if anyHit{return result;}}
        }
       } else {
        let left=idx+1u;let right=u32(node.rightIdx);
        let range=Interval(interval.min,result.barycentric.x);
        let a=intersectBox(boxRay,bvh[${tlasOffset}u+left],range);
        let b=intersectBox(boxRay,bvh[${tlasOffset}u+right],range);
        if a.hit&&b.hit {stack[top]=TraversalEntry(select(left,right,a.t<=b.t),max(a.t,b.t));stack[top+1u]=TraversalEntry(select(right,left,a.t<=b.t),min(a.t,b.t));top+=2u;}
        else if a.hit {stack[top]=TraversalEntry(left,a.t);top++;}
        else if b.hit {stack[top]=TraversalEntry(right,b.t);top++;}
      }
    }
    return result;
  }
  fn rayIntersectBVH(ray:Ray,interval:Interval)->BVHIntersectionResult{return traceScene(ray,interval,false,0u);}
  fn rayGeometryIntersectBVH(ray:Ray,interval:Interval)->BVHIntersectionResult{return traceScene(ray,interval,false,2u);}
  fn rayBackfaceIntersectBVH(ray:Ray,interval:Interval)->BVHIntersectionResult{return traceScene(ray,interval,false,1u);}
  fn rayIntersectBVHAnyHit(ray:Ray,maxDist:f32)->bool{return traceScene(ray,Interval(0.00001,maxDist),true,2u).hit;}
  fn rayIntersectObjectBVH(ray:Ray,idx:u32,interval:Interval)->BVHIntersectionResult{return traceObject(ray,idx,interval,false,0u);}
`;
