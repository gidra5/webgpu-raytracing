/** Independent, unfused reference for the production GI publication lookup. */
export function giPriorShader(
  stable = false,
  native = false,
  cellSignatures = false,
  gradients = false,
  bounded = false
) {
  const bound = stable && gradients && bounded;
  return /*wgsl*/ `
  struct GIPrior{radiance:vec3f,found:bool}
  // Read only established points. During the prior pass, migration is complete
  // and no field estimates have been updated yet. New points cannot seed one
  // another, and initialization never imports an ancestor's update counter.
  fn giRetainedPrior(point:HistorySample,frozenPrevious:bool)->GIPrior{
    var result=GIPrior(vec3f(0),false);
    if giParameters.warmStart==0u||frame.counter==0u{return result;}
    ${cellSignatures ? 'let triangleBit=cacheTriangleBit(point.faceIdx,point.objectIdx);' : ''}
    let radius=max(1e-5,4.*max(rescueConfig.bounds.x/f32(viewport.x),rescueConfig.bounds.y/f32(viewport.y))*distance(point.position,viewMatrix[3].xyz));
    var best=radius*radius;
    ${gradients ? 'var winner=CACHE_NONE;var origin=vec3f(0);' : ''}
    ${bound ? 'var support=CacheReconstructionSupport(vec3f(3.402823e38),vec3f(0),vec3f(1),vec3f(0),0u);' : ''}
    ${native ? 'let camera=rescueLocal(point.position);' : ''}
    for(var plane=0u;plane<rescueConfig.pad.w;plane++){
      ${
        native
          ? `let config=cachePlaneConfig(plane,false);let local=cacheViewPoint(camera,cachePlaneKinds[plane].x);let tolerance=cachePlaneDistanceTolerance(local,config);
      if cachePlaneDistanceLowerBound(local,plane,config)>sqrt(best)+tolerance{continue;}
      let q=cacheCoordinatesLocal(local,plane,config);`
          : 'let q=cacheCoordinates(point,plane,false);'
      }if !(q.z>0.)||!all(abs(q)<vec3f(3.402823e38)){continue;}
      for(var depth=0u;depth<cacheGIPlaneLayers(plane);depth++){
        let size=cacheLayerSize(plane,depth);let mid=vec2i(floor(cacheLayerXY(q.xy,plane,depth)));
        for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
          let xy=mid+vec2i(x,y);if any(xy<vec2i(0))||any(xy>=vec2i(size)){continue;}
          let cell=cacheCell(plane,vec2u(xy),depth);${cellSignatures ? 'let packed=cachePackedCounts(cell);let count=cacheCountFromPacked(packed);if count==0u||!cacheSignatureAllows(packed,triangleBit){continue;}' : 'let count=cacheCount(cell);if count==0u{continue;}'}
          ${native ? 'if cacheCellDepthDistanceLowerBound(local,cacheKind(plane),cacheDepthInterval(cell))>sqrt(best)+tolerance{continue;}' : ''}
          ${stable ? 'let range=cacheCurrentCellPoints(cell);' : 'let base=cacheBase(cell);'}
          for(var k=0u;k<count;k++){
            ${
              stable
                ? `let handle=cacheCurrentCellPoint(range,k);if handle==0u||!giCompatibleDirection(point,handle-1u){continue;}
            let candidate=giProbeHandle(handle,point,best,true,frame.counter,4u,select(0xffffffffu,frame.counter,frozenPrevious));
            if candidate.slot!=CACHE_NONE{${bound ? 'cacheReconstructionSupportAdd(&support,candidate.radiance);' : ''}best=candidate.metric;result=GIPrior(candidate.radiance,true);${gradients ? 'winner=candidate.slot;origin=candidate.position;' : ''}}`
                : `let candidate=giLoad(base+k);
            if candidate.birth==0u||candidate.birth>frame.counter||candidate.objectIdx!=point.objectIdx||candidate.faceIdx!=point.faceIdx||candidate.frontFace!=point.frontFace{continue;}
            if candidate.gi.updates<4u||candidate.gi.lastUpdate==0u||(frozenPrevious&&candidate.gi.lastUpdate>frame.counter)||!all(abs(candidate.contribution)<vec3f(3.402823e38)){continue;}
            let delta=candidate.position-point.position;let d=dot(delta,delta);
            if d<=best{best=d;result=GIPrior(candidate.contribution,true);${gradients ? 'winner=base+k;origin=candidate.position;' : ''}}`
            }
          }
        }
      }}
      // Primary lookup normally succeeds. Auxiliary grids are rescue searches.
      if result.found{${gradients ? `${bound ? 'let baseline=result.radiance;' : ''}result.radiance=${stable ? 'radianceGradientPointAt(winner,result.radiance,origin,point.position,point.faceIdx,point.objectIdx)' : 'radianceGradientSampleAt(giLoad(winner),point.position)'};${bound ? 'if all(baseline>=vec3f(0)){result.radiance=cacheReconstructionBound(support,baseline,result.radiance).xyz;}' : ''}` : ''}return result;}
    }return result;
  }
`;
}

// The independent prior regression uses ordinary retained-sample accessors.
export const giPriorWGSL = giPriorShader();
