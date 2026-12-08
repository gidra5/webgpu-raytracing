import { VisibilityMode } from '../store';

/** All fields are host-shareable: no bools or private BVH result in storage. */
export const deferredLightStateWGSL = /* wgsl */ `
struct DeferredLightState {
  ray:Ray,
  minimum:f32,maximum:f32,kind:u32,ready:u32,
  barycentric:vec3f,hit:u32,
  object:u32,face:u32,blocked:u32,predictionWarm:u32,
  ratio:vec3f,predictionKey:u32,
  predictionSlot:u32,
}
var<private> deferredLight:DeferredLightState;
fn deferredShadowQuery(ray:Ray,maximum:f32)->bool {
  if deferredLight.ready!=0u{return deferredLight.hit!=0u;}
  deferredLight.ray=ray;deferredLight.minimum=.00001;deferredLight.maximum=maximum;
  deferredLight.kind=3u;deferredLight.blocked=1u;return false;
}
fn deferredClosestQuery(ray:Ray,interval:Interval)->BVHIntersectionResult {
  if deferredLight.ready!=0u{
    return BVHIntersectionResult(deferredLight.hit!=0u,deferredLight.barycentric,deferredLight.face,deferredLight.object);
  }
  deferredLight.ray=ray;deferredLight.minimum=interval.min;deferredLight.maximum=interval.max;
  deferredLight.kind=2u;deferredLight.blocked=1u;
  var empty:BVHIntersectionResult;return empty;
}
`;

/**
 * Reuse the actual NEE/MIS/analytic estimators. Only the single visibility query
 * is deferred; after traversal, replay this light component with the same
 * random address and frozen ratio prediction. No path replay, extra traversal,
 * or changed light PDF is involved.
 */
export function deferredLightingWGSL(lighting: string, mode: VisibilityMode) {
  const names = Array.from(
    lighting.matchAll(/\bfn\s+(\w+)\s*\(/g),
    (m) => m[1]
  );
  const functions = new Set(names);
  if (!functions.has('meshRadiance') || !functions.has('punctualLightRadiance'))
    throw new Error('Deferred lighting requires component-level estimators');
  const source = lighting
    .replace(/\bsceneAnyHit\s*\(/g, 'deferredShadowQuery(')
    .replace(/\brayGeometryIntersectBVH\s*\(/g, 'deferredClosestQuery(')
    .replace(/\bvisibilityPrediction\s*\(/g, 'deferredRatioPrediction(')
    .replace(/\bvisibilityObserve\s*\(/g, 'deferredRatioObserve(')
    .replace(/\b(\w+)\s*(?=\()/g, (name) =>
      functions.has(name) ? `deferred_${name}` : name
    );
  return /* wgsl */ `
    ${deferredLightStateWGSL}
    ${
      mode >= VisibilityMode.RatioRR
        ? `
    fn deferredRatioPrediction(point:vec3f,normal:vec3f)->VisibilityPrediction {
      return VisibilityPrediction(deferredLight.predictionSlot,deferredLight.predictionKey,deferredLight.ratio,deferredLight.predictionWarm!=0u);
    }
    fn deferredRatioObserve(prediction:VisibilityPrediction,energy:vec3f,visible:bool,p:f32){
      // The first evaluation only constructs a ray. It must not train the
      // predictor using the placeholder visibility returned by that request.
      if deferredLight.blocked==0u{visibilityObserve(prediction,energy,visible,p);}
    }`
        : ''
    }
    ${source}
    fn deferredPunctual(surface:Surface,point:vec3f,view:vec3f,index:u32,state:ptr<function,DeferredLightState>)->vec3f {
      deferredLight=*state;deferredLight.blocked=0u;
      let result=deferred_punctualLightRadiance(surface,point,view,index,true);
      *state=deferredLight;return result;
    }
    fn deferredMesh(surface:Surface,point:vec3f,view:vec3f,random:vec3f,state:ptr<function,DeferredLightState>)->vec3f {
      deferredLight=*state;deferredLight.blocked=0u;
      let result=deferred_meshRadiance(surface,point,view,random);
      *state=deferredLight;return result;
    }
  `;
}
