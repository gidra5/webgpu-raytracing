/** Bounded initialization from an established diffuse field; never a display splat. */
export const giPriorWGSL = /*wgsl*/ `
  struct GIPrior{radiance:vec3f,found:bool}
  // Read only established points. During the prior pass, migration is complete
  // and no field estimates have been updated yet. New points cannot seed one
  // another, and initialization never imports an ancestor's update counter.
  fn giRetainedPrior(point:HistorySample,frozenPrevious:bool)->GIPrior{
    var result=GIPrior(vec3f(0),false);
    if giParameters.warmStart==0u||frame.counter==0u{return result;}
    let radius=max(1e-5,4.*max(rescueConfig.bounds.x/f32(viewport.x),rescueConfig.bounds.y/f32(viewport.y))*distance(point.position,viewMatrix[3].xyz));
    var best=radius*radius;
    for(var plane=0u;plane<rescueConfig.pad.w;plane++){
      let q=cacheCoordinates(point,plane,false);if !(q.z>0.)||!all(abs(q)<vec3f(3.402823e38)){continue;}
      let size=cacheGIPlaneSize(plane);let mid=vec2i(floor(q.xy));
      for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
        let xy=mid+vec2i(x,y);if any(xy<vec2i(0))||any(xy>=vec2i(size)){continue;}
        for(var depth=0u;depth<cacheGIPlaneLayers(plane);depth++){
          let cell=cacheCell(plane,vec2u(xy),depth);let base=cacheBase(cell);
          for(var k=0u;k<cacheCount(cell);k++){
            let candidate=giLoad(base+k);
            if candidate.birth==0u||candidate.birth>frame.counter||candidate.objectIdx!=point.objectIdx||candidate.faceIdx!=point.faceIdx||candidate.frontFace!=point.frontFace{continue;}
            if candidate.gi.updates<4u||candidate.gi.lastUpdate==0u||(frozenPrevious&&candidate.gi.lastUpdate>frame.counter)||!all(abs(candidate.contribution)<vec3f(3.402823e38)){continue;}
            let delta=candidate.position-point.position;let d=dot(delta,delta);
            if d<=best{best=d;result=GIPrior(candidate.contribution,true);}
          }
        }
      }}
      // Primary lookup normally succeeds. Auxiliary grids are rescue searches.
      if result.found{return result;}
    }return result;
  }
`;
