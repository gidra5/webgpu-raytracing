/** The snapshot belongs to the frame parameters submitted with these transforms. */
export type RotationVisibilityFrame = {
  view: ArrayLike<number>;
  counter: number;
  historyRevision: number;
  near: number;
  far: number;
  perspective: boolean;
  lensRadius: number;
  primaryGeometry: boolean;
};

let enabled = true;
/** Host-only A/B selection; the same shader handles both cases. */
export function setRotationVisibilityReuse(value: boolean) {
  if (import.meta.env.DEV) enabled = value;
}

export function canReuseRotationVisibility(
  previous: RotationVisibilityFrame | undefined,
  current: RotationVisibilityFrame
) {
  if (
    !enabled ||
    !previous ||
    !Number.isSafeInteger(current.counter) ||
    current.counter <= 0 ||
    current.counter !== previous.counter + 1 ||
    current.historyRevision !== previous.historyRevision ||
    !current.perspective ||
    !previous.perspective ||
    current.lensRadius !== 0 ||
    previous.lensRadius !== 0 ||
    !current.primaryGeometry ||
    !previous.primaryGeometry ||
    current.near !== previous.near ||
    current.far !== previous.far ||
    !(current.near > 0) ||
    !(current.far > current.near) ||
    !Number.isFinite(current.far) ||
    current.view.length !== 16 ||
    previous.view.length !== 16
  )
    return false;
  for (let i = 0; i < 16; i++)
    if (
      !Number.isFinite(Math.fround(current.view[i])) ||
      !Number.isFinite(Math.fround(previous.view[i]))
    )
      return false;
  // The shader's pinhole origin is this f32 translation. Approximate camera
  // equality would change the point segment, especially near an occluder edge.
  for (let i = 12; i < 15; i++)
    if (!Object.is(Math.fround(current.view[i]), Math.fround(previous.view[i])))
      return false;
  return true;
}

/** Reuse a proven visible point segment, never a raster footprint or hidden peel. */
export function rotationVisibilityWGSL(pointAccuracy: number, near: number) {
  return /*wgsl*/ `
  fn reuseRotationLayerZero(sample:HistorySample)->bool{
    if (frame.padding&1u)==0u||frame.counter==0u||sample.birth>frame.counter{return false;}
    let flags=sample.gi.flags;
    if (flags&8u)==0u||((flags>>4u)&31u)!=1u||(flags>>9u)!=((frame.counter-1u)&0x7fffffu){return false;}
    if sample.objectIdx==MISS_OBJECT{return false;}
    // With a pinhole camera and jitter=0, rotating the camera cannot change
    // this world-space origin or normalized point direction. The host proves
    // bit-identical origins and unchanged geometry/material/clipping revision.
    let delta=sample.position-viewMatrix[3].xyz;let extent=length(delta);
    if !(extent>0.)||!(extent<f32max){return false;}
    let ray=Ray(viewMatrix[3].xyz,normalize(delta));
    let previousForward=-(previousViewInvMatrix*vec4f(ray.dir,0)).z;
    if !(previousForward>0.){return false;}
    let previousMinimum=f32(${near})/max(previousForward,1e-20);
    let current=primaryCameraInterval(ray);
    // Increasing the near bound removes only an already-proven empty prefix.
    // A decrease exposes a new segment and requires the ordinary BVH query.
    if !(current.min>=previousMinimum){return false;}
    let tolerance=max(f32(${pointAccuracy}),2e-6*max(1.,length(sample.position)));
    let nextExtent=bitcast<f32>(min(bitcast<u32>(extent)+1u,0x7f7fffffu));
    let band=8.*tolerance+8.*(nextExtent-extent);
    // Keep the entire previously accepted point/tolerance band strictly inside
    // current clipping. No acceptance tolerance or surface identity is relaxed.
    return current.min<extent-band&&current.max>extent+band;
  }
`;
}

/** The pinhole ray is unchanged by a rotation. The segment clipped at the
 * near plane may have changed. Use a shared bound for that segment. */
export function coverageRotationWGSL(
  accuracy: number,
  near: number,
  far: number
) {
  return /* wgsl */ `
 // One invocation before migration proves that the cube around the eye
 // contains no triangles. Transform its extents by |inverseWorld| in each
 // mesh. AABB overlap is inconclusive and forces normal classification.
 fn coverageEmptyMesh(obj:u32,radius:f32)->bool{
   let model=models[obj];if model.faces.count==0u{return true;}
   let x=model.inverseWorld;
   let center=(x*vec4f(viewMatrix[3].xyz,1)).xyz;
   let axes=abs(x[0].xyz)+abs(x[1].xyz)+abs(x[2].xyz);
   let pad=axes*radius+vec3f(.0001)+2e-6*(axes*length(viewMatrix[3].xyz)+abs(x[3].xyz));
   var top=1u;meshTraversalStack[0]=0u;
   while top>0u{
     top--;let k=meshTraversalStack[top];let node=bvh[model.bvh.offset+k];
     if any(node.min>center+pad)||any(node.max<center-pad){continue;}
     if node.rightIdx>=0{meshTraversalStack[top]=k+1u;meshTraversalStack[top+1u]=u32(node.rightIdx);top+=2u;continue;}
     for(var j=0u;j<node.facesCount;j++){
       let f=faces[model.faces.offset+bvhFaces[u32(~node.rightIdx)+j]];
       let a=f.p0;let b=a+f.e1;let c=a+f.e2;
       let eps=pad+2e-6*(abs(f.e1)+abs(f.e2));
       if any(min(a,min(b,c))>center+eps)||any(max(a,max(b,c))<center-eps){continue;}
       return false;
     }
   }
   return true;
 }
 fn coverageEmptyRadius()->f32{
   let radius=4.*f32(${near});
   let center=viewMatrix[3].xyz;
   let pad=vec3f(radius+.001+2e-6*length(center));
   var top=1u;sceneTraversalStack[0]=0u;
   while top>0u{
     top--;let k=sceneTraversalStack[top];let node=bvh[SCENE_BVH_ROOT+k];
     if any(node.min>center+pad)||any(node.max<center-pad){continue;}
     if node.rightIdx>=0{sceneTraversalStack[top]=k+1u;sceneTraversalStack[top+1u]=u32(node.rightIdx);top+=2u;continue;}
     for(var j=0u;j<node.facesCount;j++){
       if !coverageEmptyMesh(bvhFaces[u32(~node.rightIdx)+j],radius+.001){return 0.;}
     }
   }
   return radius;
 }
 fn coverageRotationSafe(sample:HistorySample,layer:u32)->bool{
   let origin=viewMatrix[3].xyz;
   let delta=sample.position-origin;
   let extent=length(delta);
   if !(extent>0.)||!(extent<f32max){return false;}
   let ray=Ray(origin,normalize(delta));
   let previousForward=-(previousViewInvMatrix*vec4f(ray.dir,0)).z;
   if !(previousForward>0.){return false;}
   let previousNear=f32(${near})/previousForward;
   let current=primaryCameraInterval(ray);
   let band=max(.00001,12.*max(f32(${accuracy}),2e-6*max(1.,length(sample.position))));
   let hi=max(current.min,previousNear);
   if !(extent-band>hi&&extent+band<min(current.max,f32(${far})/previousForward)){return false;}
   if current.min==previousNear||(layer==0u&&current.min>previousNear){return true;}
   return hi+band<bitcast<f32>(atomicLoad(&rescueInput.stats[12]));
 }
 `;
}

/** Diffuse points use their existing live word. Bits 0 and 1 belong to the
 * allocator, bit 2 validates the result, bits 3..7 hold a layer (16 means
 * hidden), and the upper 24 bits hold the last frame that classified it. */
export function coverageHistoryWGSL(
  words: number,
  layers: number,
  singleDisplay = false
) {
  return /* wgsl */ `
 fn coverageMark(point:u32)->u32{return pointPool.capacity*${words}u+point-1u;}
 fn coverageRemember(point:u32,layer:u32){
   let at=coverageMark(point);
   pointPoolStore(at,(pointPoolLoad(at)&3u)|4u|(layer<<3u)|(frame.counter<<8u));
 }
 fn coverageRememberTrace(point:u32){
   let cell=rescueValue(4u+point);
   ${
     singleDisplay
       ? `// Negative proofs apply only to the peel we tested. The next pixel
   // can request a different peel after rotation or a change in field of view.
   if cacheDisplayLayer==CACHE_NONE{pointPoolInvalidateClassification(point-1u);return;}
   coverageRemember(point,cacheDisplayLayer|select(0u,16u,cell==CACHE_NONE));`
       : 'coverageRemember(point,select(cell/(viewport.x*viewport.y),16u,cell==CACHE_NONE));'
   }
 }
 fn coverageReuse(point:u32,sample:HistorySample,p:vec3f)->bool{
   let mark=pointPoolLoad(coverageMark(point));
   if (mark&4u)==0u||sample.objectIdx==MISS_OBJECT{return false;}
   let layer=(mark>>3u)&31u;
   ${singleDisplay ? 'if (layer&15u)!=displayPeel(vec2u(p.xy)){return false;}' : ''}
   let age=(frame.counter-(mark>>8u))&0xffffffu;
   // Same-frame batches share the current pose, even on translation frames.
   if age!=0u{
     if age!=1u||(frame.padding&1u)==0u||frame.counter==0u{return false;}
     if frame.motion!=0u&&!coverageRotationSafe(sample,layer){return false;}
     coverageRemember(point,layer);
   }
   if layer<${layers}u{
     let pixel=vec2u(floor(p.xy));
     let cell=pixel.x+viewport.x*(pixel.y${singleDisplay ? '' : '+viewport.y*layer'});
     rescueSetValue(4u+point,cell);
     atomicAdd(&rescueInput.inverse[cell],1u);
   }
   return true;
 }
 `;
}

/** Discard moving endpoints. A changed occluder can affect a stationary
 * endpoint on either side of its motion, including behind the old bounds.
 * A segment AABB is deliberately conservative for oblique rays. */
export const coverageChangesWGSL = /* wgsl */ `
 fn coverageBoxWord(i:u32)->vec3f{
   return bitcast<vec3f>(vec3u(atomicLoad(&rescueInput.stats[i]),atomicLoad(&rescueInput.stats[i+1u]),atomicLoad(&rescueInput.stats[i+2u])));
 }
 fn coveragePrepareRelight(point:u32)->bool{
   let record=point-1u;
   // Unlit positions expire after one scheduling opportunity. A successful
   // discovery job or matching admission clears the reconstruction bit.
   if pointPoolReconstructed(record){return false;}
   if (frame.padding&2u)==0u{return true;}
   if (frame.padding&4u)!=0u{
     let p=bitcast<vec3f>(vec3u(pointPoolRecordWord(record,0u),pointPoolRecordWord(record,1u),pointPoolRecordWord(record,2u)));
     let eye=viewMatrix[3].xyz;
     let eps=vec3f(max(.0001,2e-5*(length(eye)+length(p))));
     for(var j=0u;j<2u;j++){
       let lo=coverageBoxWord(j*6u)-eps;
       let hi=coverageBoxWord(select(3u,13u,j==1u))+eps;
       if all(p>=lo)&&all(p<=hi){return false;}
       if all(max(p,eye)>=lo)&&all(min(p,eye)<=hi){pointPoolInvalidateClassification(record);}
     }
   }
   for(var i=4u;i<7u;i++){pointPoolRecordStore(record,i,0u);}
   pointPoolSetReconstructed(record,true);
   return true;
 }
`;
