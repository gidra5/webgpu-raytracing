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
