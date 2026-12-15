import {
  stableCacheGIAddress,
  stableCacheGISeeds,
  stableCacheGIUpdate,
} from './cacheGIStable';
import { cacheGIPublishLookup } from './cacheGIPublishLookup';
import type { RendererSettings } from '../store';
import { usesSixViewRescue } from '../store';
import math, { giAtomicWGSL } from './giMath';
import { cacheCellSignaturesEnabled } from './cacheCellSignature';
import { rotationVisibilityWGSL } from '../visibilityReuse';
import { sparseRecordFields } from '../sparseHistory';
import { cacheReconstructionMathWGSL } from './cacheReconstruction';

// Diagnostic A/B selection is read while generating a renderer's pipelines.
// Both visit orders select the same nearest point, including exact ties.
let ownerFirstLookup = false;
export function setCacheGILookupOwnerFirst(enabled: boolean) {
  if (import.meta.env.DEV) ownerFirstLookup = enabled;
}
export const cacheGILookupOwnerFirstEnabled = () =>
  import.meta.env.DEV && ownerFirstLookup;

export type CacheGILayout = {
  primarySlots: number;
  recordWords: number;
  primaryFresh: number;
};
/** Progressive diffuse BRDF gathering over retained points in every cache view. */
export function cacheGIShader(
  s: RendererSettings,
  r: CacheGILayout,
  freshCreators = false
) {
  const native = usesSixViewRescue(s);
  const ownerFirst = native && cacheGILookupOwnerFirstEnabled();
  const cellSignatures = cacheCellSignaturesEnabled();
  const gradients = sparseRecordFields(r.recordWords).derivatives;
  const bounded = gradients;
  return /*wgsl*/ `
  ${math}
  ${bounded ? cacheReconstructionMathWGSL : ''}
  struct GIParameters {gain:f32,offset:f32,exponent:f32,paused:u32,warmStart:u32,errorRate:f32,pad1:u32,pad2:u32}
  ${stableCacheGIAddress(r.recordWords)}
  ${stableCacheGISeeds(r.recordWords, freshCreators)}
  ${stableCacheGIUpdate(r.recordWords)}
  fn giSamePoint(a:HistorySample,b:HistorySample)->bool{return cacheExact(a,b);}
  fn giSampleValid(sample:HistorySample)->bool{return sample.birth!=0u&&sample.objectIdx!=MISS_OBJECT&&all(abs(sample.contribution)<vec3f(3.402823e38))&&sample.gi.lastUpdate!=0u;}
  ${giAtomicWGSL}
  // Bits 0..2 belong to GI/sun visibility. The remaining bits cache exact
  // display visibility: known, five-bit (peel + 1), and a 23-bit frame stamp.
  // The classifier control refreshes retained points. Pixel gathering instead
  // checks stamp recency in cacheVisibleNow, since a frame can skip a point.
  // Movement requires this frame, unless the same immutable point segment and
  // clipping bounds preserve a previous layer-zero visibility proof.
  ${rotationVisibilityWGSL(s.reprojection.pointAccuracy, s.camera.near)}
  fn giDisplayLayer(sample:HistorySample)->u32{
    if (sample.gi.flags&8u)!=0u&&(frame.motion==0u||(sample.gi.flags>>9u)==(frame.counter&0x7fffffu)){
      return ((sample.gi.flags>>4u)&31u)-1u;
    }
    if reuseRotationLayerZero(sample){return 0u;}
    return visibleSampleLayer(sample,CACHE_NONE);
  }
  fn giDisplayFlags(flags:u32,visible:u32)->u32{
    return (flags&7u)|8u|(((visible+1u)&31u)<<4u)|((frame.counter&0x7fffffu)<<9u);
  }
  ${cacheGIPublishLookup(r.recordWords, native, cellSignatures, bounded)}
  // Probing already fetched the winning RGB and location. Keep that payload
  // for the integrator instead of decoding the whole record a second time.
  struct GILookup{slot:u32,reason:u32,frontFace:u32,radiance:vec3f,position:vec3f}
  fn giLookupResult(hit:BVHIntersectionResult,ray:Ray)->GILookup{
    if !hit.hit{return GILookup(CACHE_NONE,2u,0u,vec3f(0),vec3f(0));}
    var point:HistorySample;point.position=ray.pos+ray.dir*hit.barycentric.x;point.objectIdx=hit.objectIdx;point.faceIdx=hit.faceIdx;
    if !cacheInDomain(point){return GILookup(CACHE_NONE,1u,0u,vec3f(0),vec3f(0));}
    point.frontFace=u32(dot(worldNormalForGeometry(Geometry(point.position,1,hit.faceIdx,hit.objectIdx)),ray.dir)<0.);
    ${cellSignatures ? 'let triangleBit=cacheTriangleBit(point.faceIdx,point.objectIdx);' : ''}
    var best=CACHE_NONE;var separation=3.402823e38;var reason=2u;var radiance=vec3f(0);var position=vec3f(0);
    ${bounded ? 'var support=CacheReconstructionSupport(vec3f(3.402823e38),vec3f(0),vec3f(1),vec3f(0),0u);' : ''}
    ${native ? `let camera=rescueLocal(point.position);${ownerFirst ? 'let ownerView=cacheViewOwner(camera,rescueConfig.bounds.xy);var bestOrder=0xffffffffu;' : ''}` : ''}
    // Keep this loop uniform-driven. Specializing/unrolling all thirty planes
    // inside each traced bounce causes excessive native shader compilation.
    ${ownerFirst ? 'for(var visit=0u;visit<rescueConfig.pad.w;visit++){let plane=cacheLookupPlane(visit,ownerView);' : 'for(var plane=0u;plane<rescueConfig.pad.w;plane++){'}
      ${
        native
          ? `let config=cachePlaneConfig(plane,false);let local=cacheViewPoint(camera,cachePlaneKinds[plane].x);let tolerance=cachePlaneDistanceTolerance(local,config);
      if cachePlaneDistanceLowerBound(local,plane,config)>separation+tolerance{continue;}
      let q=cacheCoordinatesLocal(local,plane,config);`
          : 'let q=cacheCoordinates(point,plane,false);'
      }if !(q.z>0.)||!all(abs(q)<vec3f(3.402823e38)){continue;}
      for(var depth=0u;depth<cacheGIPlaneLayers(plane);depth++){
        let size=cacheLayerSize(plane,depth);let mid=vec2i(floor(cacheLayerXY(q.xy,plane,depth)));
        for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
          let xy=mid+vec2i(x,y);if any(xy<vec2i(0))||any(xy>=vec2i(size)){continue;}
          let cell=cacheCell(plane,vec2u(xy),depth);${cellSignatures ? 'let packed=cachePackedCounts(cell);let count=cacheCountFromPacked(packed);if count==0u||!cacheSignatureAllows(packed,triangleBit){continue;}' : 'let count=cacheCount(cell);if count==0u{continue;}'}
          ${native ? 'if cacheCellDepthDistanceLowerBound(local,cacheKind(plane),cacheDepthInterval(cell))>separation+tolerance{continue;}' : ''}
          let range=cacheCurrentCellPoints(cell);
          for(var k=0u;k<count;k++){
            ${
              ownerFirst
                ? `// Existing limits: 16 layers and three quotas of at most 64 samples.
            // The key preserves the old plane/y/x/layer/slot tie order.
            let order=(plane<<16u)|(u32((y+1)*3+x+1)<<12u)|(depth<<8u)|k;`
                : ''
            }
            ${`let candidate=giProbeHandle(cacheCurrentCellPoint(range,k),point,separation,false,0xffffffffu,0u,0xffffffffu);
            ${bounded ? 'if candidate.slot!=CACHE_NONE{cacheReconstructionSupportAdd(&support,candidate.radiance);}' : ''}
            if candidate.reason==3u{reason=3u;}if candidate.slot!=CACHE_NONE&&(candidate.metric<separation${ownerFirst ? '||(best!=CACHE_NONE&&candidate.metric==separation&&order<bestOrder)' : ''}){separation=candidate.metric;best=candidate.slot;radiance=candidate.radiance;position=candidate.position;${ownerFirst ? 'bestOrder=order;' : ''}}`}
          }
        }
      }}
    }${gradients ? `if best!=CACHE_NONE{${bounded ? 'let baseline=radiance;' : ''}radiance=radianceGradientPointAt(best,radiance,position,point.position,point.faceIdx,point.objectIdx);${bounded ? 'if all(baseline>=vec3f(0)){radiance=cacheReconstructionBound(support,baseline,radiance).xyz;}' : ''}}` : ''}return GILookup(best,select(reason,0u,best!=CACHE_NONE),point.frontFace,radiance,position);
  }
  `;
}
