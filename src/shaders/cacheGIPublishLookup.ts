import { sparseRecordFields } from '../sparseHistory';

/** Publication needs either an exact owner or an initial compatible estimate.
 * Traverse their shared neighborhood once without narrowing either query. */
export function cacheGIPublishLookup(
  words: number,
  native: boolean,
  cellSignatures = false,
  bounded = false
) {
  const fields = sparseRecordFields(words);
  const bound = fields.derivatives && bounded;
  return /* wgsl */ `
  struct GIPublishLookup{slot:u32,prior:vec3f,priorFound:bool}
  fn giFindPublish(point:HistorySample)->GIPublishLookup{
    var result=GIPublishLookup(CACHE_NONE,vec3f(0),false);
    if giParameters.warmStart==0u||frame.counter==0u{result.slot=giFind(point);return result;}
    ${cellSignatures ? 'let triangleBit=cacheTriangleBit(point.faceIdx,point.objectIdx);' : ''}
    let radius=max(1e-5,4.*max(rescueConfig.bounds.x/f32(viewport.x),rescueConfig.bounds.y/f32(viewport.y))*distance(point.position,viewMatrix[3].xyz));
    var best=radius*radius;var priorStopped=false;
    ${fields.derivatives ? 'var priorSlot=CACHE_NONE;var priorPosition=vec3f(0);' : ''}
    ${bound ? 'var support=CacheReconstructionSupport(vec3f(3.402823e38),vec3f(0),vec3f(1),vec3f(0),0u);' : ''}
    ${native ? 'let camera=rescueLocal(point.position);let ownerView=cacheViewOwner(camera,rescueConfig.bounds.xy);' : ''}
    let packedIdentity=point.objectIdx|(point.frontFace<<31u);
    for(var plane=0u;plane<rescueConfig.pad.w;plane++){
      ${
        native
          ? `let config=cachePlaneConfig(plane,false);let local=cacheViewPoint(camera,cachePlaneKinds[plane].x);let tolerance=cachePlaneDistanceTolerance(local,config);
      let exactPlane=cachePlaneAcceptsView(plane,ownerView)&&cachePlaneAcceptsLocal(plane,local,config);
      let priorPlane=!priorStopped&&!(cachePlaneDistanceLowerBound(local,plane,config)>sqrt(best)+tolerance);
      if !exactPlane&&!priorPlane{continue;}let q=cacheCoordinatesLocal(local,plane,config);`
          : 'let exactPlane=true;let priorPlane=!priorStopped;let q=cacheCoordinates(point,plane,false);'
      }
      if !(q.z>0.)||!all(abs(q)<vec3f(3.402823e38)){continue;}
      for(var depth=0u;depth<cacheGIPlaneLayers(plane);depth++){
        let size=cacheLayerSize(plane,depth);let mid=vec2i(floor(cacheLayerXY(q.xy,plane,depth)));
        for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
          let xy=mid+vec2i(x,y);if any(xy<vec2i(0))||any(xy>=vec2i(size)){continue;}
          let cell=cacheCell(plane,vec2u(xy),depth);${cellSignatures ? 'let packed=cachePackedCounts(cell);let count=cacheCountFromPacked(packed);if count==0u||!cacheSignatureAllows(packed,triangleBit){continue;}' : 'let count=cacheCount(cell);if count==0u{continue;}'}
          let priorCell=priorPlane${native ? '&&!(cacheCellDepthDistanceLowerBound(local,cacheKind(plane),cacheDepthInterval(cell))>sqrt(best)+tolerance)' : ''};
          if !exactPlane&&!priorCell{continue;}let range=cacheCurrentCellPoints(cell);
          for(var k=0u;k<count;k++){
            let handle=cacheCurrentCellPoint(range,k);if handle==0u{continue;}let physical=handle-1u;let base=physical*${words}u;
            let identity=pointPoolLoad(base+7u);if identity!=packedIdentity||pointPoolLoad(base+3u)!=point.faceIdx{continue;}
            let position=bitcast<vec3f>(vec3u(pointPoolLoad(base),pointPoolLoad(base+1u),pointPoolLoad(base+2u)));
            // Exact matching intentionally has no maturity/reference-mark test.
            if exactPlane&&all(position==point.position)&&giMatchesDirection(point,physical){result.slot=physical|0x80000000u;return result;}
            if !priorCell||identity==MISS_OBJECT||!pointPoolReferenced(physical)||(pointPoolLoad(pointPool.capacity*${words}u+physical)&2u)!=0u{continue;}
            let delta=position-point.position;let metric=dot(delta,delta);if !(metric<=best){continue;}
            if !giCompatibleDirection(point,physical){continue;}
            let birth=pointPoolLoad(base+8u);let updated=pointPoolLoad(base+${fields.state + 1}u);
            if birth==0u||birth>frame.counter||updated==0u||pointPoolLoad(base+${fields.state}u)<4u{continue;}
            let radiance=bitcast<vec3f>(vec3u(pointPoolLoad(base+4u),pointPoolLoad(base+5u),pointPoolLoad(base+6u)));
            if !all(abs(radiance)<vec3f(3.402823e38)){continue;}
            ${bound ? 'cacheReconstructionSupportAdd(&support,radiance);' : ''}
            best=metric;result.prior=radiance;result.priorFound=true;${fields.derivatives ? 'priorSlot=physical|0x80000000u;priorPosition=position;' : ''}
          }
        }
      }}
      // Finish the first successful prior plane, then keep looking only for
      // an exact owner. A closer prior in another plane must not replace it.
      if result.priorFound{priorStopped=true;}
    }
    ${fields.derivatives ? `if result.priorFound{${bound ? 'let baseline=result.prior;' : ''}result.prior=radianceGradientPointAt(priorSlot,result.prior,priorPosition,point.position,point.faceIdx,point.objectIdx);${bound ? 'if all(baseline>=vec3f(0)){result.prior=cacheReconstructionBound(support,baseline,result.prior).xyz;}' : ''}}` : ''}
    return result;
  }
`;
}
