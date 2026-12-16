import {
  sparseRecordFields,
  directionalGradientField,
  directionalHessianField,
} from '../sparseHistory';
import { replaceShaderFunction } from './directionalDerivatives';

/** Clip a reconstruction correction to the RGB and hue range supported by real points.
 * The donor is always feasible, so an unsupported correction returns its RGB. */
export const cacheReconstructionMathWGSL = /*wgsl*/ `
  struct CacheReconstructionSupport{minimum:vec3f,maximum:vec3f,pairMinimum:vec3f,pairMaximum:vec3f,pairs:u32}
  fn cacheReconstructionSupportAdd(support:ptr<function,CacheReconstructionSupport>,value:vec3f){
    if !all(abs(value)<vec3f(3.402823e38))||any(value<vec3f(0)){return;}
    (*support).minimum=min((*support).minimum,value);(*support).maximum=max((*support).maximum,value);
    let a=value.xxy;let b=value.yzz;let scale=max(a,b);let divisor=select(vec3f(1),scale,scale>vec3f(0));
    let x=a/divisor;let y=b/divisor;let ratio=x/max(x+y,vec3f(1e-30));
    for(var k=0u;k<3u;k++){if scale[k]>0.{(*support).pairMinimum[k]=min((*support).pairMinimum[k],ratio[k]);(*support).pairMaximum[k]=max((*support).pairMaximum[k],ratio[k]);(*support).pairs|=1u<<k;}}
  }
  fn cacheReconstructionBound(support:CacheReconstructionSupport,base:vec3f,candidate:vec3f)->vec4f{
    if !all(abs(candidate)<vec3f(3.402823e38)){return vec4f(base,0);}
    // In particular, a singleton cannot justify changing either its intensity
    // or its hue. This also prevents darkening a constant nonblack field.
    if all(support.minimum==support.maximum){return vec4f(base,0);}
    let delta=candidate-base;if !all(abs(delta)<vec3f(3.402823e38)){return vec4f(base,0);}
    var theta=1.;
    for(var c=0u;c<3u;c++){
      if delta[c]>0.{theta=min(theta,max(0.,support.maximum[c]-base[c])/delta[c]);}
      else if delta[c]<0.{theta=min(theta,min(0.,support.minimum[c]-base[c])/delta[c]);}
    }
    // Pairwise normalized channel bounds are linear halfspaces in RGB. They
    // preserve supported hue relations that a componentwise box cannot, such
    // as blue <= green for a scene illuminated by white/red/yellow sources.
    let magnitude=max(max(max(abs(base.x),abs(base.y)),abs(base.z)),max(max(abs(delta.x),abs(delta.y)),max(abs(delta.z),1e-30)));
    let normalized=base/magnitude;let change=delta/magnitude;
    let a=normalized.xxy;let b=normalized.yzz;let da=change.xxy;let db=change.yzz;
    for(var k=0u;k<3u;k++){
      if (support.pairs&(1u<<k))==0u{continue;}
      let low=max(0.,support.pairMinimum[k]-1e-6);let high=min(1.,support.pairMaximum[k]+1e-6);
      let sum=a[k]+b[k];let difference=da[k]+db[k];
      let lower=low*difference-da[k];if lower>0.{theta=min(theta,max(0.,a[k]-low*sum)/lower);}
      let upper=da[k]-high*difference;if upper>0.{theta=min(theta,max(0.,high*sum-a[k])/upper);}
    }
    theta=clamp(theta,0.,1.);
    return vec4f(clamp(base+theta*delta,support.minimum,support.maximum),theta);
  }
`;

/** Reconstruct from an immutable cache index, then publish the new points in a
 * second pass. The temporary per-cell handles reuse the admission-count buffer. */
export function cacheReconstructionShader(
  words: number,
  native = false,
  includeMath = true
) {
  const f = sparseRecordFields(words);
  const source = /*wgsl*/ `
  ${includeMath ? cacheReconstructionMathWGSL : ''}
  // A raster identity is only a hint at a silhouette. Intersect the actual
  // cache-cell center with that triangle and check triangle/cutout coverage.
  fn cacheReconstructionCenter(cell:u32)->HistorySample{
    var sample:HistorySample;sample.objectIdx=MISS_OBJECT;
    let anchor=cacheAnchorFor(cell);if anchor.point.w!=1u{return sample;}
    let info=cacheInfo(cell);let identity=cacheIdentity(cell);if identity.y==MISS_OBJECT{return sample;}
    ${native ? 'let config=cachePlaneConfig(info.x,false);let kind=cacheKind(info.x);' : 'let config=rescueConfig;let kind=info.x;'}
    let p=footprintPoint(kind,vec2f(info.yz)+.5,cacheEquation(cell),config.bounds,config.map.xy,cacheLayerDims(info.x,info.w,config.dims.xyz));
    if p.w==0.||!all(abs(p.xyz)<vec3f(3.402823e38)){return sample;}
    ${native ? 'let world=cacheWorld(p.xyz,info.x);' : 'let world=(viewMatrix*vec4f(p.xy,-p.z,1)).xyz;'}
    let face=faces[identity.x];let local=(models[identity.y].inverseWorld*vec4f(world,1)).xyz-face.p0;
    let xx=dot(face.e1,face.e1);let xy=dot(face.e1,face.e2);let yy=dot(face.e2,face.e2);let denominator=xx*yy-xy*xy;
    if !(denominator>1e-30){return sample;}
    let bary=vec2f((yy*dot(local,face.e1)-xy*dot(local,face.e2))/denominator,(xx*dot(local,face.e2)-xy*dot(local,face.e1))/denominator);
    if any(bary<vec2f(0))||bary.x+bary.y>1.||!visibleMaterial(face,bary,true){return sample;}
    sample.position=world;sample.faceIdx=identity.x;sample.objectIdx=identity.y;sample.frontFace=1u;
    if materials[face.materialIdx].doubleSided!=0u{
      var direction=normalize(p.xyz);
      if kind>0u{direction=select(vec3f(1,0,0),vec3f(0,1,0),kind<3u)*select(-1.,1.,kind%2u==1u);}
      ${native ? 'direction=normalize(cacheWorld(p.xyz+direction,info.x)-world);' : 'direction=normalize((viewMatrix*vec4f(direction.xy,-direction.z,0)).xyz);'}
      sample.frontFace=u32(dot(worldNormalForGeometry(Geometry(world,1.,identity.x,identity.y)),direction)<0.);
    }
    if !cacheContains(sample,cell)||!cacheCore(sample,cell){sample.objectIdx=MISS_OBJECT;}
    return sample;
  }
  // Return the canonical donor handle, not an interpolated color. This permits
  // translating its derivative expansion without copying its MC statistics.
  struct CacheReconstructionDonor{point:u32,cell:u32}
  fn cacheReconstructionDonor(point:HistorySample)->CacheReconstructionDonor{
    if point.objectIdx==MISS_OBJECT||!cacheInDomain(point){return CacheReconstructionDonor(0u,CACHE_NONE);}
    let radius=max(1e-5,8.*max(rescueConfig.bounds.x/f32(viewport.x),rescueConfig.bounds.y/f32(viewport.y))*distance(point.position,viewMatrix[3].xyz));
    let radiusSquared=radius*radius;let identity=point.objectIdx|(point.frontFace<<31u);
    ${native ? 'let camera=rescueLocal(point.position);' : ''}
    let neighbors=array<vec2i,9>(vec2i(0),vec2i(-1,0),vec2i(1,0),vec2i(0,-1),vec2i(0,1),vec2i(-1,-1),vec2i(1,-1),vec2i(-1,1),vec2i(1,1));
    for(var plane=0u;plane<rescueConfig.pad.w;plane++){
      ${
        native
          ? `let config=cachePlaneConfig(plane,false);let local=cacheViewPoint(camera,cachePlaneKinds[plane].x);let tolerance=cachePlaneDistanceTolerance(local,config);
      if cachePlaneDistanceLowerBound(local,plane,config)>radius+tolerance{continue;}
      let q=cacheCoordinatesLocal(local,plane,config);`
          : 'let q=cacheCoordinates(point,plane,false);'
      }
      if !(q.z>0.)||!all(abs(q)<vec3f(3.402823e38)){continue;}
      let scales=select(1u,3u,plane==0u);
      for(var scale=0u;scale<scales;scale++){
        let stride=i32(1u<<scale);
        for(var layer=0u;layer<cacheGIPlaneLayers(plane);layer++){
          let size=cacheLayerSize(plane,layer);let mid=vec2i(floor(cacheLayerXY(q.xy,plane,layer)));
          for(var neighbor=u32(scale>0u);neighbor<9u;neighbor++){
            let xy=mid+neighbors[neighbor]*stride;if any(xy<vec2i(0))||any(xy>=vec2i(size)){continue;}
            let cell=cacheCell(plane,vec2u(xy),layer);let n=cacheCount(cell);if n==0u{continue;}
            ${native ? 'if cacheCellDepthDistanceLowerBound(local,cacheKind(plane),cacheDepthInterval(cell))>radius+tolerance{continue;}' : ''}
            let candidates=cacheCurrentCellPoints(cell);
            for(var k=0u;k<n;k++){
              let handle=cacheCurrentCellPoint(candidates,k);if handle==0u||!pointPoolReferenced(handle-1u)||pointPoolReconstructed(handle-1u){continue;}
              let at=(handle-1u)*${words}u;
              if pointPoolLoad(at+7u)!=identity||pointPoolLoad(at+3u)!=point.faceIdx||pointPoolLoad(at+8u)==0u{continue;}
              ${f.physical ? `if pointPoolLoad(at+${f.direction + 7}u)==0u{continue;}var directed=point;directed.direction=bitcast<vec3f>(vec3u(pointPoolLoad(at+${f.direction}u),pointPoolLoad(at+${f.direction + 1}u),pointPoolLoad(at+${f.direction + 2}u)));if !directionalCompatible(point,directed){continue;}` : ''}
              ${f.gi ? `if pointPoolLoad(at+${f.state + 1}u)==0u||pointPoolLoad(at+${f.state}u)<4u{continue;}` : ''}
              let position=bitcast<vec3f>(vec3u(pointPoolLoad(at),pointPoolLoad(at+1u),pointPoolLoad(at+2u)));let delta=position-point.position;
              if !(dot(delta,delta)<radiusSquared){continue;}
              let value=bitcast<vec3f>(vec3u(pointPoolLoad(at+4u),pointPoolLoad(at+5u),pointPoolLoad(at+6u)));
              if all(abs(value)<vec3f(3.402823e38))&&all(value>=vec3f(0)){return CacheReconstructionDonor(handle,cell);}
            }
          }
        }
      }
    }
    return CacheReconstructionDonor(0u,CACHE_NONE);
  }
  fn cacheReconstructionLimit(point:HistorySample,donor:HistorySample,cell:u32,candidate:vec3f)->vec4f{
    // Zero-order reuse needs no support scan. It also needs no derivative
    // transfer, because the new point cannot itself be a synthetic donor.
    if all(candidate==donor.contribution){return vec4f(donor.contribution,0);}
    ${
      'gaussian' in f && f.gaussian
        ? `// A measured patch supplies local support even when the neighboring
    // cells contain only this one patch. Never infer support from a gap fill.
    if donor.patchWeight2>0. && donor.patchWeight*donor.patchWeight>=4.*donor.patchWeight2{
      let spread=sqrt(max(vec3f(0),vec3f(donor.patchCov[49],donor.patchCov[52],donor.patchCov[54])));
      let delta=clamp(candidate-donor.contribution,-2.*spread,2.*spread);
      return vec4f(max(vec3f(0),donor.contribution+delta),0.);
    }`
        : ''
    }
    var support=CacheReconstructionSupport(donor.contribution,donor.contribution,vec3f(1),vec3f(0),0u);
    cacheReconstructionSupportAdd(&support,donor.contribution);
    let info=cacheInfo(cell);let size=cacheLayerSize(info.x,info.w);let identity=point.objectIdx|(point.frontFace<<31u);
    let radius=max(1e-5,8.*max(rescueConfig.bounds.x/f32(viewport.x),rescueConfig.bounds.y/f32(viewport.y))*distance(point.position,viewMatrix[3].xyz));
    for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
      let xy=vec2i(info.yz)+vec2i(x,y);if any(xy<vec2i(0))||any(xy>=vec2i(size)){continue;}
      let neighbor=cacheCell(info.x,vec2u(xy),info.w);let count=cacheCount(neighbor);let candidates=cacheCurrentCellPoints(neighbor);
      for(var k=0u;k<count;k++){
        let handle=cacheCurrentCellPoint(candidates,k);if handle==0u||!pointPoolReferenced(handle-1u)||pointPoolReconstructed(handle-1u){continue;}
        let at=(handle-1u)*${words}u;if pointPoolLoad(at+7u)!=identity||pointPoolLoad(at+3u)!=point.faceIdx||pointPoolLoad(at+8u)==0u{continue;}
        ${f.gi ? `if pointPoolLoad(at+${f.state + 1}u)==0u||pointPoolLoad(at+${f.state}u)<4u{continue;}` : ''}
        let position=bitcast<vec3f>(vec3u(pointPoolLoad(at),pointPoolLoad(at+1u),pointPoolLoad(at+2u)));let delta=position-point.position;
        if !(dot(delta,delta)<radius*radius){continue;}
        let value=bitcast<vec3f>(vec3u(pointPoolLoad(at+4u),pointPoolLoad(at+5u),pointPoolLoad(at+6u)));
        cacheReconstructionSupportAdd(&support,value);
      }
    }}
    return cacheReconstructionBound(support,donor.contribution,candidate);
  }
  fn cacheReconstructionOwnsCenter(sample:HistorySample,cell:u32)->bool{
    // Coincident centers in two projections must not produce duplicate exact
    // points. The fractional test avoids reconstructing other geometry unless
    // its projected cell center can actually coincide with this target.
    for(var plane=0u;plane<rescueConfig.pad.w;plane++){
      let q=cacheCoordinates(sample,plane,false);if !(q.z>0.)||!all(abs(q)<vec3f(3.402823e38)){continue;}
      for(var layer=0u;layer<cacheGIPlaneLayers(plane);layer++){
        let size=cacheLayerSize(plane,layer);let p=cacheLayerXY(q.xy,plane,layer);let xy=vec2i(floor(p));
        if any(xy<vec2i(0))||any(xy>=vec2i(size))||any(abs(p-(vec2f(xy)+.5))>vec2f(1e-4)){continue;}
        let other=cacheCell(plane,vec2u(xy),layer);if other>=cell||cacheCoreCount(other)!=0u{continue;}
        let identity=cacheIdentity(other);if identity.x!=sample.faceIdx||identity.y!=sample.objectIdx{continue;}
        if cacheExact(cacheReconstructionCenter(other),sample){return false;}
      }
    }
    return true;
  }
  fn cacheReconstructionEstimate(cell:u32)->HistorySample{
    var sample:HistorySample;sample.objectIdx=MISS_OBJECT;
    if cacheCoreCount(cell)!=0u{return sample;}
    sample=cacheReconstructionCenter(cell);if sample.objectIdx==MISS_OBJECT{return sample;}
    if !cacheReconstructionOwnsCenter(sample,cell){sample.objectIdx=MISS_OBJECT;return sample;}
    // An existing exact point remains canonical, even when another cell owns it.
    if cacheFindExact(sample)!=CACHE_NONE{sample.objectIdx=MISS_OBJECT;return sample;}
    let chosen=cacheReconstructionDonor(sample);if chosen.point==0u{sample.objectIdx=MISS_OBJECT;return sample;}
    let base=(chosen.point-1u)*${words}u;var raw:array<u32,${words}>;
    for(var k=0u;k<${words}u;k++){raw[k]=pointPoolLoad(base+k);}
    let donor=auxSparseDecode(raw);var candidate=donor.contribution;
    ${
      f.derivatives
        ? `let chart=radianceGradientChart(sample.faceIdx,sample.objectIdx);let delta=radianceGradientUV(chart,sample.position-donor.position);
    // Evaluate the raw polynomial here. The support limiter must see a rejected
    // extrapolation, rather than mistake the generic Taylor fallback for an
    // unchanged, trusted expansion and copy its derivatives into the new point.
    if chart.valid{${f.gradients ? 'candidate+=donor.radianceGradientU*delta.x+donor.radianceGradientV*delta.y;' : ''}${f.hessians ? 'candidate+=.5*donor.radianceHessianUU*delta.x*delta.x+.5*(donor.radianceHessianUV+donor.radianceHessianVU)*delta.x*delta.y+.5*donor.radianceHessianVV*delta.y*delta.y;' : ''}}`
        : ''
    }
    let bounded=cacheReconstructionLimit(sample,donor,chosen.cell,candidate);sample.contribution=bounded.xyz;
    if !all(abs(sample.contribution)<vec3f(3.402823e38)){sample.objectIdx=MISS_OBJECT;return sample;}
    sample.birth=frame.counter+1u;sample.weight=1.;sample.priority=0u;
    ${f.gi ? 'sample.gi=GIState(0u,frame.counter+1u,0u,0u);sample.giError=1.;' : ''}
    ${
      f.derivatives
        ? `if chart.valid&&bounded.w>=1.{
      ${f.gradients ? 'sample.radianceGradientU=donor.radianceGradientU;sample.radianceGradientV=donor.radianceGradientV;' : ''}
      ${f.hessians ? 'sample.radianceHessianUU=donor.radianceHessianUU;sample.radianceHessianUV=donor.radianceHessianUV;sample.radianceHessianVU=donor.radianceHessianVU;sample.radianceHessianVV=donor.radianceHessianVV;' : ''}
      ${f.gradients && f.hessians ? 'let cross=.5*(donor.radianceHessianUV+donor.radianceHessianVU);sample.radianceGradientU+=donor.radianceHessianUU*delta.x+cross*delta.y;sample.radianceGradientV+=cross*delta.x+donor.radianceHessianVV*delta.y;' : ''}
    }`
        : ''
    }
    return sample;
  }
  var<workgroup> cacheReconstructionCount:atomic<u32>;
  var<workgroup> cacheReconstructionReservation:vec4u;
  @compute @workgroup_size(64) fn cacheReconstructStage(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_id) local:vec3u){
    if local.x==0u{atomicStore(&cacheReconstructionCount,0u);}
    workgroupBarrier();
    let cell=rescueInvocation(id);var sample:HistorySample;sample.objectIdx=MISS_OBJECT;
    if cell<CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS{
      atomicStore(&rescueInput.offerCounts[cell],0u);sample=cacheReconstructionEstimate(cell);
    }
    var rank=0u;if sample.objectIdx!=MISS_OBJECT{rank=atomicAdd(&cacheReconstructionCount,1u);}
    workgroupBarrier();
    if local.x==0u{cacheReconstructionReservation=pointPoolTryReserve(atomicLoad(&cacheReconstructionCount));}
    workgroupBarrier();
    if sample.objectIdx!=MISS_OBJECT&&rank<cacheReconstructionReservation.w{
      let point=pointPoolReserved(cacheReconstructionReservation.xyz,rank);
      if point!=CACHE_NONE{
        pointPoolWrite(point,auxSparseEncode(sample));pointPoolSetReconstructed(point,true);
        atomicStore(&rescueInput.offerCounts[cell],point+1u);
      }
    }
  }
  @compute @workgroup_size(64) fn cacheReconstructCommit(@builtin(global_invocation_id) id:vec3u){
    let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS{return;}
    let point=atomicExchange(&rescueInput.offerCounts[cell],0u);if point==0u{return;}
    var n=cacheCounts(cell);let count=n.x+n.y+n.z;
    if n.x!=0u||count>=cacheStorageLimit(cell){pointPoolUnmark(point-1u);return;}
    var record=CACHE_NONE;
    if cell<CACHE_PRIMARY_CELLS{record=primarySparseTryEnsureCell(cell);}else{record=auxSparseTryEnsureCell(cell-CACHE_PRIMARY_CELLS);}
    if record==CACHE_NONE{pointPoolUnmark(point-1u);return;}
    // Preserve both groups while opening the first own slot. One writer owns
    // this cell and all donor reads completed before this publication pass.
    let base=cacheBase(cell);var k=count;
    while k>0u{cacheReference(cell,k,cachePointHandle(base+k-1u,true));k--;}
    cacheReference(cell,0u,point);n.x=1u;cacheSetCounts(cell,n);
  }
`;
  if (!f.directional) return source;
  return replaceShaderFunction(
    source,
    'cacheReconstructionEstimate',
    `fn cacheReconstructionEstimate(cell:u32)->HistorySample{
    var sample:HistorySample;sample.objectIdx=MISS_OBJECT;if cacheCoreCount(cell)!=0u{return sample;}
    sample=cacheReconstructionCenter(cell);if sample.objectIdx==MISS_OBJECT{return sample;}
    if !cacheReconstructionOwnsCenter(sample,cell){sample.objectIdx=MISS_OBJECT;return sample;}
    ${f.physical ? 'let info=cacheInfo(cell);beginSampling(info.yz,info.w^(info.x<<8u),0u,cell);sample=directionalInitialize(sample);if sample.directionPDF==0.{sample.objectIdx=MISS_OBJECT;return sample;}' : ''}
    let chosen=cacheReconstructionDonor(sample);if chosen.point==0u{sample.objectIdx=MISS_OBJECT;return sample;}
    var raw:array<u32,${words}>;let base=(chosen.point-1u)*${words}u;for(var k=0u;k<${words}u;k++){raw[k]=pointPoolLoad(base+k);}let donor=auxSparseDecode(raw);
    ${f.physical ? 'if materials[faces[sample.faceIdx].materialIdx].metallic<0.{sample.directionDirect=donor.directionDirect;}' : 'sample.direction=donor.direction;sample.directionPDF=donor.directionPDF;sample.directionDirect=donor.directionDirect;'}
    if cacheFindExact(sample)!=CACHE_NONE{sample.objectIdx=MISS_OBJECT;return sample;}
    let candidate=directionalTaylor(donor,sample);let bounded=cacheReconstructionLimit(sample,donor,chosen.cell,candidate);
    ${f.gi ? 'sample.gi=GIState(0u,frame.counter+1u,0u,0u);sample.giError=1.;' : ''}
    sample.contribution=bounded.xyz;${'gaussian' in f && f.gaussian ? 'sample.directionTransport=sample.patchGain*bounded.xyz;' : ''}sample.directionUpdates=0u;sample.birth=frame.counter+1u;sample.weight=1.;sample.priority=0u;
    if bounded.w>=1.{
      let chart=radianceGradientChart(sample.faceIdx,sample.objectIdx);let delta=vec4f(radianceGradientUV(chart,sample.position-donor.position),directionalCoordinates(sample)-directionalCoordinates(donor));
      ${f.gradients ? Array.from({ length: 4 }, (_, i) => `sample.${directionalGradientField(i)}=donor.${directionalGradientField(i)};` + (f.hessians ? Array.from({ length: 4 }, (_, j) => `sample.${directionalGradientField(i)}+=.5*(donor.${directionalHessianField(i, j)}+donor.${directionalHessianField(j, i)})*delta[${j}];`).join('') : '')).join('') : ''}
      ${f.hessians ? Array.from({ length: 4 }, (_, i) => Array.from({ length: 4 }, (_, j) => `sample.${directionalHessianField(i, j)}=donor.${directionalHessianField(i, j)};`).join('')).join('') : ''}
    }
    return sample;
  }`
  );
}
