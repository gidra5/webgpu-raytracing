import { diffuseConnectionWGSL } from '../shaders/diffuseConnection';

/** A sparse off-diagonal GI correction, not another lighting observation.
 * Geometry columns choose the pair; the ordinary BRDF job supplies its residual.
 * Exact stored endpoints are validated once, then the immutable scene segment
 * can be reused across camera movement. Generation stamps reject recycled IDs.
 */
export const layerPairPropagationWGSL = /* wgsl */ `
  ${diffuseConnectionWGSL}
  fn rayLayerPairArea(sample:HistorySample,normal:vec3f,plane:u32,layer:u32)->f32{
    var c=cachePlaneConfig(plane,false);c.dims=vec4u(cacheLayerDims(plane,layer,c.dims.xyz),c.dims.w);let p=cacheLocal(sample.position,plane,false);
    let n=cacheLocalNormal(normal,plane);let kind=cacheKind(plane);
    if kind==0u{return p.z*p.z*4.*c.bounds.x*c.bounds.y/(f32(c.dims.x)*f32(c.dims.y)*max(abs(dot(n,vec3f(p.xy/p.z,1))),1e-8));}
    let axis=select(abs(n.x),abs(n.y),kind<3u);
    let horizontal=select(2.*c.bounds.y/f32(c.dims.y),2.*c.bounds.x/f32(c.dims.x),kind<3u);
    return p.z*(c.map.x+p.z)*c.map.y*horizontal/(f32(c.dims.z)*max(axis,1e-8));
  }
  fn rayPropagateLayerPair(receiver:u32,source:HistorySample,correction:vec3f,serial:u32){
    if all(correction==vec3f(0))||!all(abs(correction)<vec3f(f32max)){return;}
    // Exclusive ownership of this source's link row for the current batch.
    // A popular source cannot emit multiple unaveraged copies of its residual.
    let physical=giPhysical(receiver);
    let old=atomicOr(&cacheGI.values[giAccumWord(physical,3u)],0x40000000u);
    if (old&0x40000000u)!=0u{return;}
    let link=physical*6u;let saved=giLayerPairLinks[link];
    if saved==0xffffffffu&&giLayerPairLinks[link+2u]==source.birth&&frame.counter-giLayerPairLinks[link+1u]<8u{return;}
    if saved!=0u&&saved!=0xffffffffu&&giLayerPairLinks[link+2u]==source.birth&&pointPoolReferenced(saved-1u){
      let targetPoint=saved-1u;
      if pointPool.values[targetPoint*POINT_RECORD_WORDS+8u]==giLayerPairLinks[link+1u]{
        let factor=bitcast<vec3f>(vec3u(giLayerPairLinks[link+3u],giLayerPairLinks[link+4u],giLayerPairLinks[link+5u]));
        rayPublishLayerTransfer(targetPoint|0x80000000u,factor*correction);return;
      }
    }
    // An unavailable pair is not an empty lighting sample. Retry its geometric
    // search occasionally while ordinary BRDF refinement continues unchanged.
    giLayerPairLinks[link]=0xffffffffu;giLayerPairLinks[link+1u]=frame.counter;giLayerPairLinks[link+2u]=source.birth;
    let camera=rescueLocal(source.position);let view=cacheViewOwner(camera,rescueConfig.bounds.xy);
    let range=cacheViewPlaneRanges[view];if range.y==0u{return;}
    let plane=range.x+rayTargetHash(serial^0x4289a735u)%range.y;
    let kind=cacheKind(plane);let c=cachePlaneConfig(plane,false);
    let projected=cacheCoordinates(source,plane,false);let size=cacheGIPlaneSize(plane);
    if projected.z<=0.||any(projected.xy<vec2f(0))||any(projected.xy>=vec2f(size)){return;}
    let pixel=vec2u(floor(projected.xy));let identity=vec2u(source.faceIdx,source.objectIdx);
    var cell=CACHE_NONE;var depth=0u;
    for(var layer=0u;layer<cacheGIPlaneLayers(plane);layer++){
      let candidate=cacheCellFromBase(plane,projected.xy,layer);
      if any(cacheIdentity(candidate)!=identity){continue;}
      let bounds=cacheDepthInterval(candidate);let z=footprintDepth(kind,cacheLocal(source.position,plane,false));
      if bounds.z!=0.&&z>=bounds.x&&z<bounds.y{cell=candidate;depth=layer;break;}
    }
    if cell==CACHE_NONE{return;}
    var normal=worldNormalForGeometry(Geometry(source.position,1.,source.faceIdx,source.objectIdx));
    if materials[faces[source.faceIdx].materialIdx].doubleSided!=0u&&source.frontFace==0u{normal=-normal;}
    let localNormal=cacheLocalNormal(normal,plane);
    var outward=dot(localNormal,normalize(cacheLocal(source.position,plane,false)));
    if kind!=0u{outward=select(localNormal.x,localNormal.y,kind<3u)*select(-1.,1.,kind%2u==1u);}
    var neighborCell=CACHE_NONE;
    if outward>0.{if depth+1u<cacheGIPlaneLayers(plane){neighborCell=cacheCellFromBase(plane,projected.xy,depth+1u);}}
    else if depth>0u{neighborCell=cacheCellFromBase(plane,projected.xy,depth-1u);}
    else if kind!=0u{
      let opposite=select(kind-1u,kind+1u,kind%2u==1u);
      for(var other=range.x;other<range.x+range.y;other++){
        if cacheKind(other)==opposite&&all(cacheGIPlaneSize(other)==size){neighborCell=cacheCell(other,pixel,0u);break;}
      }
    }
    if neighborCell==CACHE_NONE{return;}
    let anchor=cacheAnchorFor(neighborCell);if anchor.point.w!=1u{return;}
    let targetIdentity=cacheIdentity(neighborCell);let toAnchor=bitcast<vec3f>(anchor.point.xyz)-source.position;
    if dot(normal,toAnchor)<=0.||dot(anchor.normal.xyz,-toAnchor)<=0.{return;}
    let packed=cachePackedCounts(neighborCell);let count=cacheCountFromPacked(packed);let points=cacheCurrentCellPoints(neighborCell);
    var best=CACHE_NONE;var separation=f32max;
    for(var k=0u;k<count;k++){
      let handle=cacheCurrentCellPoint(points,k);if handle==0u||handle-1u==giPhysical(receiver)||!pointPoolReferenced(handle-1u){continue;}
      let sample=giRaw((handle-1u)|0x80000000u);
      if sample.birth==0u||sample.gi.lastUpdate==0u||sample.birth==frame.counter+1u||any(vec2u(sample.faceIdx,sample.objectIdx)!=targetIdentity){continue;}
      let distance=dot(sample.position-bitcast<vec3f>(anchor.point.xyz),sample.position-bitcast<vec3f>(anchor.point.xyz));
      if distance<separation{best=(handle-1u)|0x80000000u;separation=distance;}
    }
    if best==CACHE_NONE{return;}
    let sample=giRaw(best);let info=giSurface(sample);
    // Same-column membership alone is insufficient for offset retained points.
    // Validate the exact segment once; static geometry makes that proof survive
    // camera movement. Scene/lighting resets clear the link table on the host.
    let start=offsetRay(source.position,normal);let end=offsetRay(sample.position,info.geometric);
    let segment=end-start;let extent=length(segment);
    if !(extent>min_dist){return;}
    // Cutout visibility must not inherit a camera-dependent shading mip if the
    // proof is retained across camera motion. Use the canonical base-level mask.
    let shadingLod=surfaceLod;surfaceLod=0.;let blocked=sceneAnyHit(Ray(start,segment/extent),extent);surfaceLod=shadingLod;
    if blocked{return;}
    let population=max(1u,cacheCountFromPacked(cachePackedCounts(cell)));
    let area=rayLayerPairArea(source,normal,plane,depth)/f32(population);
    let factor=diffuseConnectionFactor(info.surface.base,info.surface.normal,normal,source.position-sample.position,area,1./f32(range.y));
    // Bound the off-diagonal correction. Zero residual remains zero even if a
    // finite cache column misses geometry or its footprint is only approximate.
    let bounded=min(vec3f(.5),factor);
    if !all(abs(bounded)<vec3f(f32max))||all(bounded==vec3f(0)){return;}
    giLayerPairLinks[link]=giPhysical(best)+1u;giLayerPairLinks[link+1u]=sample.birth;giLayerPairLinks[link+2u]=source.birth;
    for(var channel=0u;channel<3u;channel++){giLayerPairLinks[link+3u+channel]=bitcast<u32>(bounded[channel]);}
    rayPublishLayerTransfer(best,bounded*correction);
  }
  fn rayPublishLayerTransfer(best:u32,delta:vec3f){
    // A zero-count receiver first needs an absolute lighting observation;
    // off-diagonal residuals cannot initialize it or mix with that observation.
    if giLoad(best).gi.updates==0u{return;}
    if !all(abs(delta)<vec3f(f32max))||all(delta==vec3f(0)){return;}
    giAtomicAdd(best,0u,delta.x);giAtomicAdd(best,1u,delta.y);giAtomicAdd(best,2u,delta.z);
    // A transfer is not a fresh observation: do not dilute the receiver's own
    // residual count, or advance its stochastic-approximation clock.
    atomicOr(&cacheGI.values[giAccumWord(giPhysical(best),3u)],0x80000000u);
  }
`;

export function layerPairPropagationShader(native: boolean) {
  return (
    layerPairPropagationWGSL
      .replaceAll('cacheKind(', 'rayLayerKind(')
      .replaceAll('cachePlaneConfig(', 'rayLayerConfig(')
      .replaceAll('cacheLocalNormal(', 'rayLayerNormal(')
      .replaceAll('cacheLocal(', 'rayLayerLocal(')
      .replace(
        'cacheViewOwner(camera,rescueConfig.bounds.xy)',
        'rayLayerView(camera)'
      )
      .replace('cacheViewPlaneRanges[view]', 'rayLayerRange(view)') +
    /* wgsl */ `
    fn rayLayerKind(plane:u32)->u32{return ${native ? 'cacheKind(plane)' : 'plane'};}
    fn rayLayerConfig(plane:u32,previous:bool)->RescueConfig{return ${native ? 'cachePlaneConfig(plane,previous)' : 'rescueConfig'};}
    fn rayLayerView(p:vec3f)->u32{return ${native ? 'cacheViewOwner(p,rescueConfig.bounds.xy)' : '0u'};}
    fn rayLayerRange(view:u32)->vec2u{return ${native ? 'cacheViewPlaneRanges[view]' : 'vec2u(0,5)'};}
    fn rayLayerLocal(p:vec3f,plane:u32,previous:bool)->vec3f{${native ? 'return cacheLocal(p,plane,previous);' : 'let q=(viewInvMatrix*vec4f(p,1)).xyz;return vec3f(q.xy,-q.z);'}}
    fn rayLayerNormal(n:vec3f,plane:u32)->vec3f{${native ? 'return cacheLocalNormal(n,plane);' : 'let q=(viewInvMatrix*vec4f(n,0)).xyz;return vec3f(q.xy,-q.z);'}}
  `
  );
}
