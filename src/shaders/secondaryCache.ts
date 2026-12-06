import {
  SampleRetention,
  viewportSampleCapacity,
  type RendererSettings,
} from '../store';
import diagnostics from './rescueDiagnostics';
import { cacheFootprintWGSL } from './cacheFootprint';

export type SecondaryCacheLayout = {
  slots: number;
  sourceSlots: number;
  freshSlots: number;
  cells: number;
  primarySlots: number;
  capacity: number;
  retentionDiagnostics: boolean;
  diagnosticCapacity: number;
  independentOwners: boolean;
  backwardOnly: boolean;
  neighborCapacity: number;
  inlineVisibility: boolean;
  migration: {
    pages: { pageWords: number };
    layout: { starts: number; items: number };
  };
  projection: {
    pages: { pageWords: number };
    layout: { starts: number; items: number };
  };
};

/** Immutable previous sources and one destination per retained observation.
 * Keep first uses bounded, count-based cell offers; other policies use backward
 * queries. Presentation is shared, with a separate optional unassigned index. */
export default (
  s: RendererSettings,
  r: SecondaryCacheLayout,
  groups: number
) => {
  const C = viewportSampleCapacity(s),
    L = s.gBuffer.layers,
    P = r.primarySlots,
    primaryCells = P / C,
    total = P + r.slots;
  const directOffers =
    s.gBuffer.policy === SampleRetention.KeepFirst &&
    !r.independentOwners &&
    !r.backwardOnly;
  const radius = Math.ceil(
    Math.max(
      s.reprojection.searchRadius,
      (s.reprojection.cellFootprint - 1) / 2
    )
  );
  return /*wgsl*/ `
  const CACHE_PRIMARY_CELLS=${primaryCells}u;
  ${cacheFootprintWGSL}
  const CACHE_SOURCE_COUNT=${total}u;
  const CACHE_INPUT_COUNT=${r.sourceSlots}u;
  const CACHE_FOOTPRINT=f32(${s.reprojection.cellFootprint});
  const CACHE_NONE=0xffffffffu;
  ${
    import.meta.env.DEV
      ? `// Benchmark-only specialization; ordinary pipelines use all configured layers.
  override cachePresentationLayers:u32=${L}u;
  override cachePresentationOutputs:u32=${L}u;
  override cachePresentationRecovery:bool=true;`
      : ''
  }
  fn rescueInvocation(id:vec3u)->u32{return id.x+id.y*${groups}u*64u;}
  fn rescueProjectionWord(i:u32)->u32{if i<${r.projection.pages.pageWords}u{return atomicLoad(&rescueProjection.values[i]);}return atomicLoad(&rescueProjection1.values[i-${r.projection.pages.pageWords}u]);}
  fn rescueProjectionStore(i:u32,v:u32){if i<${r.projection.pages.pageWords}u{atomicStore(&rescueProjection.values[i],v);}else{atomicStore(&rescueProjection1.values[i-${r.projection.pages.pageWords}u],v);}}
  fn rescueMigrationWord(i:u32)->u32{if i<${r.migration.pages.pageWords}u{return atomicLoad(&rescueMigration.values[i]);}return atomicLoad(&rescueMigration1.values[i-${r.migration.pages.pageWords}u]);}
  fn rescueMigrationStore(i:u32,v:u32){if i<${r.migration.pages.pageWords}u{atomicStore(&rescueMigration.values[i],v);}else{atomicStore(&rescueMigration1.values[i-${r.migration.pages.pageWords}u],v);}}
  fn rescueLoad(slot:u32,current:bool)->HistorySample{
    let at=slot*10u;var w:array<u32,11>;
    for(var k=0u;k<10u;k++){if current{w[k]=rescueCurrent.values[at+k];}else{w[k]=rescuePrevious.values[at+k];}}
    var sample:HistorySample;sample.position=bitcast<vec3f>(vec3u(w[0],w[1],w[2]));sample.faceIdx=w[3];
    sample.contribution=bitcast<vec3f>(vec3u(w[4],w[5],w[6]));sample.objectIdx=select(w[7]&0x7fffffffu,w[7],w[7]==MISS_OBJECT);
    sample.frontFace=select(w[7]>>31u,0u,w[7]==MISS_OBJECT);sample.birth=w[8];sample.priority=w[9];sample.weight=1.;return sample;
  }
  fn rescueStore(slot:u32,sample:HistorySample){
    let at=slot*10u;let p=bitcast<vec3u>(sample.position);let color=bitcast<vec3u>(sample.contribution);
    rescueCurrent.values[at]=p.x;rescueCurrent.values[at+1u]=p.y;rescueCurrent.values[at+2u]=p.z;rescueCurrent.values[at+3u]=sample.faceIdx;
    rescueCurrent.values[at+4u]=color.x;rescueCurrent.values[at+5u]=color.y;rescueCurrent.values[at+6u]=color.z;rescueCurrent.values[at+7u]=sample.objectIdx|(sample.frontFace<<31u);
    rescueCurrent.values[at+8u]=sample.birth;rescueCurrent.values[at+9u]=sample.priority;
  }
  fn rescueFresh(slot:u32)->HistorySample{
    let at=slot*10u;var sample:HistorySample;
    sample.position=bitcast<vec3f>(vec3u(rescueInput.fresh[at],rescueInput.fresh[at+1u],rescueInput.fresh[at+2u]));sample.faceIdx=rescueInput.fresh[at+3u];
    sample.contribution=bitcast<vec3f>(vec3u(rescueInput.fresh[at+4u],rescueInput.fresh[at+5u],rescueInput.fresh[at+6u]));
    let object=rescueInput.fresh[at+7u];sample.objectIdx=select(object&0x7fffffffu,MISS_OBJECT,object==MISS_OBJECT);sample.frontFace=select(object>>31u,0u,object==MISS_OBJECT);
    sample.birth=rescueInput.fresh[at+8u];sample.priority=rescueInput.fresh[at+9u];sample.weight=1.;return sample;
  }
  fn rescueObserveFresh(cell:u32,observation:u32,sample:HistorySample){
    let at=(cell*${s.gi.samplesPerBounce}u+observation)*10u;
    let p=bitcast<vec3u>(sample.position);let c=bitcast<vec3u>(sample.contribution);
    rescueInput.fresh[at]=p.x;rescueInput.fresh[at+1u]=p.y;rescueInput.fresh[at+2u]=p.z;rescueInput.fresh[at+3u]=sample.faceIdx;
    rescueInput.fresh[at+4u]=c.x;rescueInput.fresh[at+5u]=c.y;rescueInput.fresh[at+6u]=c.z;
    rescueInput.fresh[at+7u]=select(sample.objectIdx|(sample.frontFace<<31u),MISS_OBJECT,sample.objectIdx==MISS_OBJECT);
    rescueInput.fresh[at+8u]=sample.birth;rescueInput.fresh[at+9u]=sample.priority;
  }
  fn rescueCoreSelected(cell:u32,selected:ptr<function,array<HistorySample,${C}>>,count:u32)->u32{
    var core=0u;for(var k=0u;k<count;k++){core+=u32(cacheCore((*selected)[k],cell)&&cacheContains((*selected)[k],cell));}return core;
  }
  fn rescueRetainFresh(cell:u32,selected:ptr<function,array<HistorySample,${C}>>,count:ptr<function,u32>,sample:HistorySample){
    if !cacheContains(sample,cell)||!cacheCore(sample,cell){return;}
    let core=rescueCoreSelected(cell,selected,*count);
    let limit=min(${C}u,*count+u32(core<${s.gBuffer.samples}u));retainSampleWithLimit(selected,count,sample,limit);
  }
  fn rescueSame(a:HistorySample,b:HistorySample)->bool{return a.birth==b.birth&&a.priority==b.priority&&a.objectIdx==b.objectIdx&&a.faceIdx==b.faceIdx&&a.frontFace==b.frontFace&&all(a.position==b.position);}
  fn rescueObservationValid(sample:HistorySample)->bool{return sample.birth!=0u&&all(abs(sample.position)<vec3f(3.402823e38))&&all(abs(sample.contribution)<vec3f(3.402823e38));}
  fn rescueValid(sample:HistorySample)->bool{return sample.objectIdx!=MISS_OBJECT&&rescueObservationValid(sample);}
  fn rescueSource(i:u32)->HistorySample{if i>=CACHE_SOURCE_COUNT{return rescueFresh(i-CACHE_SOURCE_COUNT);}if i<${P}u{return loadPreviousSample(i);}return rescueLoad(i-${P}u,false);}
  fn cacheCurrent(i:u32)->HistorySample{if i>=CACHE_SOURCE_COUNT{return rescueFresh(i-CACHE_SOURCE_COUNT);}if i<${P}u{return loadCurrentSample(i);}return rescueLoad(i-${P}u,true);}
  fn cacheBirth(i:u32,current:bool)->u32{if i>=CACHE_SOURCE_COUNT{return rescueInput.fresh[(i-CACHE_SOURCE_COUNT)*10u+8u];}if i<${P}u{if current{return currentSampleBirth(i);}return previousSampleBirth(i);}if current{return rescueCurrent.values[(i-${P}u)*10u+8u];}return rescuePrevious.values[(i-${P}u)*10u+8u];}
  fn cacheUnassigned(i:u32,current:bool)->bool{if i>=CACHE_SOURCE_COUNT{return false;}if i<${P}u{return false;}let slot=i-${P}u;let at=${r.slots * 10}u+slot/32u;var flags=0u;if current{flags=atomicLoad(&rescueCurrent.flags[slot/32u]);}else{flags=rescuePrevious.values[at];}return (flags&(1u<<(slot%32u)))!=0u;}
  fn cacheBase(cell:u32)->u32{if cell<CACHE_PRIMARY_CELLS{return cell*SAMPLE_CAPACITY;}return ${P}u+(cell-CACHE_PRIMARY_CELLS)*${C}u;}
  fn cacheStore(cell:u32,k:u32,sample:HistorySample){let i=cacheBase(cell)+k;if i<${P}u{storeCurrentSample(i,sample);}else{rescueStore(i-${P}u,sample);}}
  // Compact assigned prefix: low 16 bits total, high 16 bits own-footprint count.
  // Neighbors can use grace, but cannot consume nominal own-footprint capacity.
  fn cacheCount(cell:u32)->u32{return rescueInput.cellCounts[(1u-rescueConfig.pad.y)*${primaryCells + r.cells}u+cell]&65535u;}
  fn cacheStorageLimit(cell:u32)->u32{return ${C}u;}
  fn cacheCoreCount(cell:u32)->u32{return rescueInput.cellCounts[(1u-rescueConfig.pad.y)*${primaryCells + r.cells}u+cell]>>16u;}
  fn cacheRoom(s:HistorySample,cell:u32)->bool{return cacheCount(cell)<${C}u&&(cacheCore(s,cell)||cacheCount(cell)-cacheCoreCount(cell)<${r.neighborCapacity}u);}
  fn cachePreviousCount(cell:u32)->u32{return rescueInput.cellCounts[rescueConfig.pad.y*${primaryCells + r.cells}u+cell]&65535u;}
  fn cacheSetCount(cell:u32,n:u32){let at=(1u-rescueConfig.pad.y)*${primaryCells + r.cells}u+cell;var core=0u;for(var k=0u;k<n;k++){core+=u32(cacheCore(cacheCurrent(cacheBase(cell)+k),cell));}rescueInput.cellCounts[at]=(core<<16u)|n;}
  @compute @workgroup_size(64) fn rescueRebuildCounts(@builtin(global_invocation_id) id:vec3u){let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+${r.cells}u{return;}let base=cacheBase(cell);var n=0u;for(var k=0u;k<${C}u;k++){n+=select(0u,1u,cacheBirth(base+k,false)!=0u&&!cacheUnassigned(base+k,false));}rescueInput.cellCounts[rescueConfig.pad.y*${primaryCells + r.cells}u+cell]=n;}
  fn cacheOwnedByAuxiliary(i:u32)->bool{return atomicLoad(&rescueInput.owners[i])==1u&&rescueInput.values[4u+i]>=CACHE_PRIMARY_CELLS;}
  fn rescueLocal(p:vec3f)->vec3f{let q=(viewInvMatrix*vec4f(p,1)).xyz;return vec3f(q.xy,-q.z);}
  fn rescueNormal(sample:HistorySample)->vec3f{let n=(viewInvMatrix*vec4f(worldNormalForGeometry(Geometry(sample.position,1,sample.faceIdx,sample.objectIdx)),0)).xyz;return vec3f(n.xy,-n.z);}

  // Plane 0 is XY. Planes 1..4 are XZ+, XZ-, YZ+, YZ-. Coordinates
  // are shared by ownership, previous-cache lookup and current presentation.
  fn cacheCoordinates(sample:HistorySample,plane:u32,previous:bool)->vec3f{
    var config=rescueConfig;var inverse=viewInvMatrix;if previous{config=rescuePreviousConfig;inverse=previousViewInvMatrix;}
    let background=sample.objectIdx==MISS_OBJECT;let q=(inverse*vec4f(sample.position,select(1.,0.,background))).xyz;let z=-q.z;
    if !(z>0.){return vec3f(-1);}
    if !background&&(z<config.bounds.z||z>config.bounds.w){return vec3f(-1);}
    if plane==0u{return vec3f((q.xy/(z*config.bounds.xy)*.5+.5)*vec2f(viewport),z);}
    if background{return vec3f(-1);}
    let w=log((config.map.x+z)/(config.map.x+config.bounds.z))/config.map.y;
    let horizontal=select(q.y/(z*config.bounds.y),q.x/(z*config.bounds.x),plane<3u);
    let width=select(viewport.y,viewport.x,plane<3u);
    return vec3f((horizontal*.5+.5)*f32(width),w*f32(rescueConfig.dims.z),z);
  }
  fn cacheInfo(cell:u32)->vec4u{
    if cell<CACHE_PRIMARY_CELLS{let pixel=cell%(viewport.x*viewport.y);return vec4u(0u,pixel%viewport.x,pixel/viewport.x,cell/(viewport.x*viewport.y));}
    let local=cell-CACHE_PRIMARY_CELLS;var plane=3u;loop{if plane==0u||local>=rescueConfig.planes[plane].y{break;}plane--;}
    let q=local-rescueConfig.planes[plane].y;let width=rescueConfig.planes[plane].x;
    return vec4u(plane+1u,q%width,(q/width)%rescueConfig.dims.z,q/(width*rescueConfig.dims.z));
  }
  fn cacheCell(plane:u32,xy:vec2u,depth:u32)->u32{if plane==0u{return xy.x+xy.y*viewport.x+depth*viewport.x*viewport.y;}let row=rescueConfig.planes[plane-1u];return CACHE_PRIMARY_CELLS+row.y+xy.x+xy.y*row.x+depth*row.x*rescueConfig.dims.z;}
  fn cacheInDomain(sample:HistorySample)->bool{
    let p=cacheCoordinates(sample,0u,false);return p.z>0.&&all(abs(p)<vec3f(3.402823e38))&&all(p.xy>=vec2f(0))&&all(p.xy<viewportf);
  }
  fn cacheCore(sample:HistorySample,cell:u32)->bool{
    let info=cacheInfo(cell);let p=cacheCoordinates(sample,info.x,false);
    if sample.objectIdx==MISS_OBJECT&&dot(cacheGeometry(cell).xyz,cacheGeometry(cell).xyz)>0.{return false;}
    return all(p.xy>=vec2f(info.yz))&&all(p.xy<vec2f(info.yz)+1.);
  }
  fn cacheGeometry(cell:u32)->vec4f{
    let info=cacheInfo(cell);
    if info.x==0u{return textureLoad(primaryGeometryMaps,vec2i(info.yz),i32(info.w),0);}
    return textureLoad(layerGeometryMaps,vec2i(info.yz),i32((info.x-1u)*${L}u+info.w),0);
  }
  fn cacheEquation(cell:u32)->vec4f{
    let info=cacheInfo(cell);let g=cacheGeometry(cell);
    if dot(g.xyz,g.xyz)==0.{return vec4f(0);}
    var identity:vec2u;
    if info.x==0u{identity=textureLoad(primaryIdentityMaps,vec2i(info.yz),i32(info.w),0).xy;}
    else{identity=textureLoad(layerIdentityMaps,vec2i(info.yz),i32((info.x-1u)*${L}u+info.w),0).xy;}
    let q=(viewInvMatrix*vec4f(g.xyz,0)).xyz;let n=vec3f(q.xy,-q.z);
    let point=rescueLocal((models[identity.y].world*vec4f(faces[identity.x].p0,1)).xyz);
    return vec4f(n,dot(n,point));
  }
  fn cacheComputeDepthInterval(cell:u32)->vec3f{
    let info=cacheInfo(cell);let equation=cacheEquation(cell);
    if dot(equation.xyz,equation.xyz)==0.{return vec3f(0);}
    var range=footprintInterval(info.x,info.yz,CACHE_FOOTPRINT,equation,rescueConfig.bounds,rescueConfig.map.xy,rescueConfig.dims.xyz);
    if range.z==0.{return range;}
    // The tangent-plane range must remain conservative at silhouettes. Clipping
    // it at neighboring center-depth midpoints would remove valid parts of a
    // sloped surface (especially immediately behind a foreground edge).
    let center=footprintPoint(info.x,vec2f(info.yz)+.5,equation,rescueConfig.bounds,rescueConfig.map.xy,rescueConfig.dims.xyz);
    let depth=footprintDepth(info.x,center.xyz);
    let tolerance=max(rescueConfig.map.z*select(1./center.z,1.,info.x==0u),2e-6*max(1.,abs(depth)));
    range.x-=tolerance;range.y+=tolerance;
    return vec3f(range.xy,select(0.,1.,range.x<=range.y));
  }
  fn cacheDepthInterval(cell:u32)->vec3f{let range=rescueInput.intervals[cell];return vec3f(range,select(0.,1.,range.x<=range.y));}
  fn cacheContains(sample:HistorySample,cell:u32)->bool{
    let info=cacheInfo(cell);let p=cacheCoordinates(sample,info.x,false);if p.z<=0.||!all(abs(p)<vec3f(3.402823e38)){return false;}
    let primary=cacheCoordinates(sample,0u,false);if any(primary.xy<vec2f(0))||any(primary.xy>=viewportf){return false;}
    if info.x>0u{let local=rescueLocal(sample.position);let positive=select(local.x>=0.,local.y>=0.,info.x<3u);if positive!=(info.x%2u==1u){return false;}}
    let delta=p.xy-(vec2f(info.yz)+.5);if !all(delta>=vec2f(-CACHE_FOOTPRINT*.5))||!all(delta<vec2f(CACHE_FOOTPRINT*.5)){return false;}
    // Background is a directional population, not a finite depth interval.
    // In finite cells it can occupy grace only, never nominal surface capacity.
    if sample.objectIdx==MISS_OBJECT{return info.x==0u;}
    let range=cacheDepthInterval(cell);if range.z==0.{return false;}
    let local=rescueLocal(sample.position);let depth=footprintDepth(info.x,local);
    return depth>=range.x&&depth<range.y;
  }
  fn cacheAnchorSample(anchor:CacheAnchor)->HistorySample{var sample:HistorySample;sample.position=bitcast<vec3f>(anchor.point.xyz);sample.objectIdx=select(MISS_OBJECT,0u,anchor.point.w==1u);return sample;}
  fn cacheAnchorFor(cell:u32)->CacheAnchor{
    let info=cacheInfo(cell);if info.x==0u{
      let surface=primaryRasterSurface(info.yz,info.w);var normal=surface.normal;
      if surface.object!=MISS_OBJECT&&materials[faces[surface.face].materialIdx].doubleSided!=0u&&dot(normal,surface.position-viewMatrix[3].xyz)>0.{normal=-normal;}
      return CacheAnchor(vec4u(bitcast<vec3u>(surface.position),select(1u,2u,surface.object==MISS_OBJECT)),vec4f(normal,0));
    }
    let plane=info.x-1u;let geometry=textureLoad(layerGeometryMaps,vec2i(info.yz),i32(plane*${L}u+info.w),0);
    if dot(geometry.xyz,geometry.xyz)<=0.{return CacheAnchor(vec4u(0),vec4f(0));}
    let point=footprintPoint(info.x,vec2f(info.yz)+.5,cacheEquation(cell),rescueConfig.bounds,rescueConfig.map.xy,rescueConfig.dims.xyz);
    if point.w==0.{return CacheAnchor(vec4u(0),vec4f(0));}let local=vec3f(point.xy,-point.z);
    let world=(viewMatrix*vec4f(local,1)).xyz;return CacheAnchor(vec4u(bitcast<vec3u>(world),1u),vec4f(geometry.xyz,0));
  }

  @compute @workgroup_size(64) fn rescueInitialize(@builtin(global_invocation_id) id:vec3u){let i=rescueInvocation(id);if i>=CACHE_INPUT_COUNT{return;}atomicStore(&rescueInput.owners[i],0u);if i>=CACHE_SOURCE_COUNT{rescueInput.fresh[(i-CACHE_SOURCE_COUNT)*10u+8u]=0u;return;}if i<CACHE_PRIMARY_CELLS+${r.cells}u{if frame.counter==0u||frame.motion!=0u||rescueConfig.pad.x!=0u||rescueConfig.pad.z!=0u{let range=cacheComputeDepthInterval(i);rescueInput.intervals[i]=select(vec2f(1,0),range.xy,range.z>0.); }rescueInput.cellCounts[(1u-rescueConfig.pad.y)*${primaryCells + r.cells}u+i]=0u;}if i<${P}u{currentHistory.births[i]=0u;atomicStore(&rescueInput.inverse[i],CACHE_NONE);}else{rescueCurrent.values[(i-${P}u)*10u+8u]=0u;}}
  // Keep first reserves previous occupants before movers compete for vacancies.
  // One invocation owns a destination cell; payload writes need no atomics.
  @compute @workgroup_size(64) fn rescueCopyStatic(@builtin(global_invocation_id) id:vec3u){
    let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+${r.cells}u||frame.counter==0u{return;}
    let unchanged=frame.motion==0u&&rescueConfig.pad.x==0u;
    ${s.gBuffer.policy === SampleRetention.KeepFirst ? '' : 'if !unchanged{return;}'}
    let base=cacheBase(cell);var count=0u;var neighbors=0u;
    for(var k=0u;k<cachePreviousCount(cell);k++){
      if count>=cacheStorageLimit(cell){break;}
      let source=base+k;let sample=rescueSource(source);if !rescueObservationValid(sample)||!cacheContains(sample,cell){continue;}
      if !cacheCore(sample,cell){if neighbors>=${r.neighborCapacity}u{continue;}neighbors++;}
      cacheStore(cell,count,sample);rescueInput.values[4u+source]=cell;atomicStore(&rescueInput.owners[source],1u);
      if cell<CACHE_PRIMARY_CELLS{atomicStore(&rescueInput.inverse[base+count],source);}count++;
    }
    cacheSetCount(cell,count);
  }

  // Each source computes one canonical winner from a frozen cache state. There
  // is no racing min/claim operation. Gathering only writes that winner's cell;
  // the next round sees committed capacities and can choose another free cell.
  fn cacheAnchorFindsSource(source:u32,cell:u32,anchor:CacheAnchor)->bool {
    if anchor.point.w==0u{return false;}
    let sample=cacheAnchorSample(anchor);cacheDestination=cell;
    if cacheUnassigned(source,false){
      ${
        s.reprojection.preserveUnassigned
          ? `
      let p=projectHistorySample(rescueSource(source));var q=projectHistorySample(sample);
      let info=cacheInfo(cell);if info.x==0u{q=vec3f(vec2f(info.yz)+.5,1);}
      if p.z<=0.||q.z<=0.||any(p.xy<vec2f(0))||any(p.xy>=viewportf){return false;}
      let bounds=cacheFootprintBounds(sample,anchor.normal.xyz,0u,true);let pixel=vec2i(floor(p.xy));
      return all(pixel>=bounds.xy)&&all(pixel<=bounds.zw);`
          : 'return false;'
      }
    }
    let oldCell=select(CACHE_PRIMARY_CELLS+(source-${P}u)/${C}u,source/SAMPLE_CAPACITY,source<${P}u);
    let old=cacheInfo(oldCell);let bounds=cacheFootprintBounds(sample,anchor.normal.xyz,old.x,false);
    return all(vec2i(old.yz)>=bounds.xy)&&all(vec2i(old.yz)<=bounds.zw);
  }
  fn cacheCellFindsSource(source:u32,cell:u32,anchor:CacheAnchor)->bool {
    if source>=CACHE_SOURCE_COUNT{return true;}
    if cacheAnchorFindsSource(source,cell,anchor){return true;}
    // Mirror the retained-fragment hint used by the destination gather. A
    // preferred owner is useless if neither of its queries can visit the source.
    let base=cacheBase(cell);
    for(var k=0u;k<cachePreviousCount(cell);k++){
      if cacheBirth(base+k,false)==0u||cacheUnassigned(base+k,false){continue;}
      let s=rescueSource(base+k);
      let a=CacheAnchor(vec4u(bitcast<vec3u>(s.position),select(1u,2u,s.objectIdx==MISS_OBJECT)),vec4f(0));
      return cacheAnchorFindsSource(source,cell,a);
    }
    return false;
  }
  fn cacheChooseOwner(source:u32)->u32 {
    let sample=rescueSource(source);if !rescueObservationValid(sample)||!cacheInDomain(sample){return CACHE_NONE;}
    let background=sample.objectIdx==MISS_OBJECT;var normal=vec3f(0);if !background{normal=worldNormalForGeometry(Geometry(sample.position,1,sample.faceIdx,sample.objectIdx));}
    var best=CACHE_NONE;var bestScore=3.402823e38;
    for(var plane=0u;plane<5u;plane++){
      let p=cacheCoordinates(sample,plane,false);if p.z<=0.||!all(abs(p)<vec3f(3.402823e38)){continue;}
      let size=select(vec2u(select(viewport.y,viewport.x,plane<3u),rescueConfig.dims.z),viewport,plane==0u);
      let lo=max(vec2i(0),vec2i(floor(p.xy-.5-CACHE_FOOTPRINT*.5))+vec2i(1));let hi=min(vec2i(size)-vec2i(1),vec2i(floor(p.xy-.5+CACHE_FOOTPRINT*.5)));
      for(var depth=0u;depth<${L}u;depth++){for(var y=lo.y;y<=hi.y;y++){for(var x=lo.x;x<=hi.x;x++){
        let cell=cacheCell(plane,vec2u(vec2i(x,y)),depth);if !cacheContains(sample,cell)||!cacheRoom(sample,cell)||${r.independentOwners ? 'rescueInput.roundCounts[cell]' : 'cacheCount(cell)'}>=cacheStorageLimit(cell){continue;}
        // Nominal N limits new work in the originating camera cell. At an AA
        // edge its observation may instead belong to a deeper geometric layer;
        // that transfer can use inherited/grace room just like reprojection.
        if source>=CACHE_SOURCE_COUNT&&(source-CACHE_SOURCE_COUNT)/${s.gi.samplesPerBounce}u==cell&&cacheCore(sample,cell)&&cacheCoreCount(cell)>=${s.gBuffer.samples}u{continue;}
        let a=cacheAnchorFor(cell);let grid=dot(p.xy-(vec2f(f32(x),f32(y))+.5),p.xy-(vec2f(f32(x),f32(y))+.5));var score=4.+grid*.01;
        if background{score=grid*.01+abs(f32(depth)-f32(sample.faceIdx))*.01+select(4.,0.,a.point.w==2u);}
        else if a.point.w==1u{
          let delta=sample.position-bitcast<vec3f>(a.point.xyz);let z=rescueLocal(sample.position).z;
          let dx=2.*z*rescueConfig.bounds.x/f32(viewport.x);let dy=2.*z*rescueConfig.bounds.y/f32(viewport.y);let dz=(rescueConfig.map.x+z)*rescueConfig.map.y/f32(rescueConfig.dims.z);
          let scale=select(select(max(dy,dz),max(dx,dz),plane<3u),max(dx,dy),plane==0u);
          score=dot(delta,delta)/max(scale*scale,1e-12)+(1.-abs(dot(normal,a.normal.xyz)))+grid*.01;
        }
        if !cacheCore(sample,cell){score+=8.;}
        if (score<bestScore||(score==bestScore&&cell<best))&&${directOffers ? 'true' : 'cacheCellFindsSource(source,cell,a)'}{best=cell;bestScore=score;}
      }}}
      // Rescue cells are used only after the viewport cells have no vacancy.
      // Otherwise front-facing movers needlessly crowd grazing-surface storage.
      ${directOffers ? 'if plane==0u&&best!=CACHE_NONE{return best;}' : ''}
    }
    return best;
  }

  fn rescueSelectOne(source:u32){if source>=CACHE_INPUT_COUNT||atomicLoad(&rescueInput.owners[source])!=0u{return;}rescueInput.values[4u+source]=CACHE_NONE;if (frame.counter>0u||source>=CACHE_SOURCE_COUNT)&&cacheBirth(source,false)!=0u{let cell=cacheChooseOwner(source);rescueInput.values[4u+source]=cell;${directOffers ? 'if cell!=CACHE_NONE{cacheOfferSource(source,cell);}' : ''}}}
  @compute @workgroup_size(64) fn rescueSelectOwners(@builtin(global_invocation_id) id:vec3u){rescueSelectOne(rescueInvocation(id));}
  @compute @workgroup_size(64) fn rescueSelectFresh(@builtin(global_invocation_id) id:vec3u){rescueSelectOne(CACHE_SOURCE_COUNT+rescueInvocation(id));}
  ${r.independentOwners ? `@compute @workgroup_size(64) fn rescueSnapshotCounts(@builtin(global_invocation_id) id:vec3u){let cell=rescueInvocation(id);if cell<CACHE_PRIMARY_CELLS+${r.cells}u{rescueInput.roundCounts[cell]=cacheCount(cell);}}` : ''}

  // Bounded per-cell offers index assigned sources, not orphan payloads. Shared
  // candidate IDs are atomic; only the destination cell writes its payload.
  // Overflowing offers try remaining vacancies in the next placement round.
  fn cacheOfferSource(source:u32,cell:u32){
    let available=cacheStorageLimit(cell)-cacheCount(cell);atomicAdd(&rescueInput.offerCounts[cell],1u);
    // Sorting source indices atomically makes contested admission independent
    // of workgroup scheduling. Zero denotes an empty slot; IDs are one-based.
    let sample=rescueSource(source);var candidate=(source+1u)|select(0u,0x80000000u,cacheCore(sample,cell))|select(0u,0x40000000u,source<CACHE_SOURCE_COUNT);let base=cacheBase(cell);
    for(var k=0u;k<available;k++){
      let old=atomicMax(&rescueInput.offers[base+k],candidate);if old==0u{return;}candidate=min(candidate,old);
    }
  }
  @compute @workgroup_size(64) fn rescueGatherOffers(@builtin(global_invocation_id) id:vec3u){
    let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+${r.cells}u{return;}
    var count=cacheCount(cell);let n=min(cacheStorageLimit(cell)-count,atomicLoad(&rescueInput.offerCounts[cell]));
    for(var k=0u;k<n;k++){
      let source=(atomicLoad(&rescueInput.offers[cacheBase(cell)+k])&0x3fffffffu)-1u;atomicStore(&rescueInput.offers[cacheBase(cell)+k],0u);let sample=rescueSource(source);
      if !cacheCore(sample,cell){var neighbors=0u;for(var j=0u;j<count;j++){neighbors+=u32(!cacheCore(cacheCurrent(cacheBase(cell)+j),cell));}if neighbors>=${r.neighborCapacity}u{continue;}}
      cacheStore(cell,count,sample);atomicStore(&rescueInput.owners[source],1u);
      if cell<CACHE_PRIMARY_CELLS{atomicStore(&rescueInput.inverse[cell*SAMPLE_CAPACITY+count],source);}count++;
    }cacheSetCount(cell,count);atomicStore(&rescueInput.offerCounts[cell],0u);
  }
  var<private> cacheDestination:u32;
  var<private> cacheIds:array<u32,${C}>;
  var<private> cacheSelected:u32;
  var<private> cacheDisplay:bool;
  var<private> cacheDisplayPixel:vec2u;
  var<private> cacheDisplayLayer:u32;
  var<private> cacheExpected:u32;
  var<private> cacheRepresentative:u32;
  var<private> cacheSum:vec3f;
  var<private> cacheWeight:f32;
  var<private> cacheSupport:HistorySample;
  var<private> cacheHasSupport:bool;
  var<private> cacheRecovering:bool;
  var<private> cacheRecoveryThrough:u32;
  var<private> cacheCameraHint:HistorySample;
  var<private> cacheCameraQueried:bool;
  var<private> cacheSupportQueried:bool;
  var<private> cacheHintNormal:vec3f;
  var<private> cacheCameraNormal:vec3f;
  var<private> cacheBoundsMinimum:vec2f;
  var<private> cacheBoundsMaximum:vec2f;
  fn cacheBoundsProject(world:vec3f,plane:u32,current:bool){
    var config=rescuePreviousConfig;var inverse=previousViewInvMatrix;if current{config=rescueConfig;inverse=viewInvMatrix;}
    let p=(inverse*vec4f(world,1)).xyz;let z=-p.z;
    if z<config.bounds.z*(1.-1e-5){return;}let safeZ=max(z,config.bounds.z);
    var xy=(p.xy/(safeZ*config.bounds.xy)*.5+.5)*vec2f(viewport);
    if plane>0u{let u=select(p.y/config.bounds.y,p.x/config.bounds.x,plane<3u)/safeZ;
      xy=vec2f((u*.5+.5)*f32(select(viewport.y,viewport.x,plane<3u)),log((config.map.x+safeZ)/(config.map.x+config.bounds.z))/config.map.y*f32(config.dims.z));}
    if all(abs(xy)<vec2f(3.402823e38)){cacheBoundsMinimum=min(cacheBoundsMinimum,xy);cacheBoundsMaximum=max(cacheBoundsMaximum,xy);}
  }
  fn cacheVolumeBounds(cell:u32,plane:u32,current:bool)->vec4i{
    let info=cacheInfo(cell);let range=cacheDepthInterval(cell);if range.z==0.{return vec4i(1,1,0,0);}
    let size=vec2f(footprintSize(info.x,rescueConfig.dims.xyz));
    let lo=max(vec2f(0),vec2f(info.yz)+.5-CACHE_FOOTPRINT*.5);let hi=min(size,vec2f(info.yz)+.5+CACHE_FOOTPRINT*.5);
    var vertices:array<vec3f,8>;var depths:array<f32,8>;
    var inverse=previousViewInvMatrix;var config=rescuePreviousConfig;if current{inverse=viewInvMatrix;config=rescueConfig;}
    cacheBoundsMinimum=vec2f(3.402823e38);cacheBoundsMaximum=vec2f(-3.402823e38);
    for(var corner=0u;corner<8u;corner++){
      let uv=vec2f(select(lo.x,hi.x,(corner&1u)!=0u),select(lo.y,hi.y,(corner&2u)!=0u));let depth=select(range.x,range.y,(corner&4u)!=0u);
      var point:vec3f;
      if info.x==0u{point=vec3f((uv/size*2.-1.)*rescueConfig.bounds.xy,1.)*depth;}
      else{let z=(rescueConfig.map.x+rescueConfig.bounds.z)*exp(uv.y/size.y*rescueConfig.map.y)-rescueConfig.map.x;
        let u=(uv.x/size.x*2.-1.)*select(rescueConfig.bounds.y,rescueConfig.bounds.x,info.x<3u);let outward=select(-depth,depth,info.x%2u==1u);
        point=select(vec3f(outward*z,u*z,z),vec3f(u*z,outward*z,z),info.x<3u);}
      let world=(viewMatrix*vec4f(point.xy,-point.z,1)).xyz;vertices[corner]=world;depths[corner]=-(inverse*vec4f(world,1)).z;cacheBoundsProject(world,plane,current);
    }
    // Clip the twelve volume edges to the source near plane before projection.
    // This covers disocclusions without a fixed-radius or full-grid fallback.
    for(var corner=0u;corner<8u;corner++){for(var axis=1u;axis<=4u;axis*=2u){if (corner&axis)!=0u{continue;}
      let other=corner|axis;let a=depths[corner]-config.bounds.z;let b=depths[other]-config.bounds.z;
      if a*b<0.{cacheBoundsProject(mix(vertices[corner],vertices[other],a/(a-b)),plane,current);}
    }}
    if any(cacheBoundsMinimum>cacheBoundsMaximum){return vec4i(1,1,0,0);}
    let footprint=select(rescuePreviousConfig.map.w,rescueConfig.map.w,current);
    return vec4i(vec2i(floor(cacheBoundsMinimum-.5-footprint*.5))+vec2i(1),vec2i(floor(cacheBoundsMaximum-.5+footprint*.5)));
  }
  fn cacheFootprintBounds(anchor:HistorySample,normal:vec3f,plane:u32,current:bool)->vec4i{
    if !cacheDisplay&&anchor.objectIdx!=MISS_OBJECT{return cacheVolumeBounds(cacheDestination,plane,current);}
    let center=cacheCoordinates(anchor,plane,!current);var lo=center.xy;var hi=center.xy;var wide=false;
    var info=cacheInfo(cacheDestination);var footprint=CACHE_FOOTPRINT;
    if cacheDisplay{info=vec4u(0u,cacheDisplayPixel,cacheDisplayLayer);footprint=1.;}
    let size=select(vec2u(select(viewport.y,viewport.x,info.x<3u),rescueConfig.dims.z),viewport,info.x==0u);
    let minimum=max(vec2f(0),vec2f(info.yz)+.5-footprint*.5);let maximum=min(vec2f(size),vec2f(info.yz)+.5+footprint*.5);
    let local=rescueLocal(anchor.position);let n0=(viewInvMatrix*vec4f(normal,0)).xyz;let n=vec3f(n0.xy,-n0.z);let d=dot(n,local);
    for(var corner=0u;corner<4u;corner++){
      let uv=vec2f(select(minimum.x,maximum.x,(corner&1u)!=0u),select(minimum.y,maximum.y,(corner&2u)!=0u));var point=vec3f(0);var valid=true;var sample=anchor;
      if anchor.objectIdx==MISS_OBJECT{
        if info.x!=0u{continue;}sample.position=cameraRay(uv,viewMatrix).dir;
      }else{
        if dot(n,n)<1e-12{continue;}
        if info.x==0u{
          let angular=(uv/viewportf*2.-1.)*rescueConfig.bounds.xy;let denominator=dot(n,vec3f(angular,1));
          if abs(denominator)<1e-10{valid=false;}else{let z=d/denominator;if z<=rescueConfig.bounds.z||z>=rescueConfig.bounds.w{valid=false;}point=vec3f(angular*z,z);}
        }else{
          let z=(rescueConfig.map.x+rescueConfig.bounds.z)*exp(uv.y/f32(rescueConfig.dims.z)*rescueConfig.map.y)-rescueConfig.map.x;
          if info.x<3u{let u=(uv.x/f32(viewport.x)*2.-1.)*rescueConfig.bounds.x;if abs(n.y)<1e-10{valid=false;}else{point=vec3f(u*z,(d-n.x*u*z-n.z*z)/n.y,z);}}
          else{let v=(uv.x/f32(viewport.y)*2.-1.)*rescueConfig.bounds.y;if abs(n.x)<1e-10{valid=false;}else{point=vec3f((d-n.y*v*z-n.z*z)/n.x,v*z,z);}}
        }
        if !valid{wide=true;continue;}sample.position=(viewMatrix*vec4f(point.xy,-point.z,1)).xyz;sample.objectIdx=0u;
      }
      let q=cacheCoordinates(sample,plane,!current);if q.z<=0.||!all(abs(q)<vec3f(3.402823e38)){wide=true;continue;}lo=min(lo,q.xy);hi=max(hi,q.xy);
    }
    if wide&&cacheDisplay&&current&&plane>0u{lo=vec2f(select(f32(cacheDisplayPixel.y),f32(cacheDisplayPixel.x),plane<3u),0);hi=lo+vec2f(1,f32(rescueConfig.dims.z));}
    return vec4i(vec2i(floor(lo-.5-CACHE_FOOTPRINT*.5))+vec2i(1-${radius}),vec2i(floor(hi-.5+CACHE_FOOTPRINT*.5))+vec2i(${radius}));
  }
  fn cacheNeighborHint(i:u32)->CacheAnchor{
    let offsets=array<vec2i,8>(vec2i(-1,-1),vec2i(0,-1),vec2i(1,-1),vec2i(-1,0),vec2i(1,0),vec2i(-1,1),vec2i(0,1),vec2i(1,1));
    let pixel=vec2i(cacheDisplayPixel)+offsets[i];if any(pixel<vec2i(0))||any(pixel>=vec2i(viewport)){return CacheAnchor(vec4u(0),vec4f(0));}
    return cacheAnchorFor(u32(pixel.x)+u32(pixel.y)*viewport.x+cacheDisplayLayer*viewport.x*viewport.y);
  }
  fn cacheSourceBefore(a:u32,b:u32)->bool{
    let x=rescueSource(a);let y=rescueSource(b);
    let xc=cacheCore(x,cacheDestination);let yc=cacheCore(y,cacheDestination);if xc!=yc{return xc;}
    ${s.gBuffer.policy === SampleRetention.UniformReservoir ? 'let px=samplePriority(x);let py=samplePriority(y);if px!=py{return px<py;}' : ''}
    if x.birth!=y.birth{return sampleBefore(x,y);}if x.objectIdx!=y.objectIdx{return x.objectIdx<y.objectIdx;}if x.faceIdx!=y.faceIdx{return x.faceIdx<y.faceIdx;}
    if x.position.x!=y.position.x{return x.position.x<y.position.x;}if x.position.y!=y.position.y{return x.position.y<y.position.y;}if x.position.z!=y.position.z{return x.position.z<y.position.z;}return a<b;
  }
  fn cacheVisit(source:u32,current:bool,allowUnassigned:bool){
    if source>=CACHE_INPUT_COUNT{return;}
    if cacheDisplay&&source>=CACHE_SOURCE_COUNT&&atomicLoad(&rescueInput.owners[source])==1u{return;}
    ${r.inlineVisibility ? '' : `if cacheDisplay&&rescueInput.values[4u+source]!=cacheDisplayPixel.x+cacheDisplayPixel.y*viewport.x+cacheDisplayLayer*viewport.x*viewport.y{return;}`}
    if cacheBirth(source,current)==0u{return;}
    if !allowUnassigned&&cacheUnassigned(source,current){return;}
    if !cacheDisplay{
      if atomicLoad(&rescueInput.owners[source])!=0u{return;}
      ${r.independentOwners ? `let geometry=rescueSource(source);if !cacheContains(geometry,cacheDestination)||cacheChooseOwner(source)!=cacheDestination{return;}` : `if rescueInput.values[4u+source]!=cacheDestination{return;}`}
      if !cacheRoom(rescueSource(source),cacheDestination){return;}
      for(var k=0u;k<cacheSelected;k++){if cacheIds[k]==source{return;}}
      var at=0u;for(var k=0u;k<cacheSelected;k++){if cacheSourceBefore(cacheIds[k],source){at++;}}
      let available=cacheStorageLimit(cacheDestination)-cacheCount(cacheDestination);if at>=available{return;}
      var shift=min(cacheSelected,available-1u);while shift>at{cacheIds[shift]=cacheIds[shift-1u];shift--;}
      cacheIds[at]=source;cacheSelected=min(cacheSelected+1u,available);return;
    }
    var sample:HistorySample;if current{sample=cacheCurrent(source);}else{sample=rescueSource(source);}
    ${
      r.inlineVisibility
        ? `if !rescueObservationValid(sample){return;}let p=projectHistorySample(sample);
    if p.z<=0.||!all(abs(p)<vec3f(3.402823e38))||any(p.xy<vec2f(0))||any(p.xy>=viewportf)||any(vec2u(floor(p.xy))!=cacheDisplayPixel){return;}
    ${r.diagnosticCapacity ? 'atomicAdd(&rescueInput.counters[16],1u);' : ''}
    if visibleSampleLayer(sample,CACHE_NONE)!=cacheDisplayLayer{return;}`
        : ''
    }
    if cacheRepresentative==CACHE_NONE{cacheRepresentative=source;}
    cacheSum+=sample.contribution;cacheWeight+=1.;if !cacheHasSupport&&sample.objectIdx!=MISS_OBJECT{cacheSupport=sample;cacheHasSupport=true;cacheRepresentative=source;}
  }
  fn cacheQueryFresh(){
    if atomicLoad(&rescueInput.stats[11])==0u{return;}
    let mid=vec2i(cacheDisplayPixel);let radius=${Math.max(1, Math.ceil(Math.max(0, s.camera.jitterStrength - 1) / 2))};
    for(var y=-radius;y<=radius;y++){for(var x=-radius;x<=radius;x++){
      let pixel=mid+vec2i(x,y);if any(pixel<vec2i(0))||any(pixel>=vec2i(viewport)){continue;}
      for(var depth=0u;depth<${L}u;depth++){let cell=u32(pixel.x)+u32(pixel.y)*viewport.x+depth*viewport.x*viewport.y;
        for(var k=0u;k<${s.gi.samplesPerBounce}u;k++){cacheVisit(CACHE_SOURCE_COUNT+cell*${s.gi.samplesPerBounce}u+k,true,false);}}
    }}
  }
  fn cacheQueryFallback(center:vec2f,current:bool){
    ${r.inlineVisibility ? '' : 'if cacheDisplay&&cacheWeight>=f32(cacheExpected){return;}'}
    ${s.reprojection.preserveUnassigned ? '' : 'return;'}
    var bounds=vec4i(vec2i(cacheDisplayPixel),vec2i(cacheDisplayPixel));
    if !cacheDisplay{bounds=cacheFootprintBounds(cachePlaneAnchor,cacheHintNormal,0u,true);}
    bounds=vec4i(max(vec2i(0),bounds.xy),min(vec2i(viewport)-vec2i(1),bounds.zw));
    for(var y=bounds.y;y<=bounds.w;y++){for(var x=bounds.x;x<=bounds.z;x++){
      let pixel=vec2i(x,y);
      let key=u32(pixel.x)+u32(pixel.y)*viewport.x;let begin=rescueProjectionWord(${r.projection.layout.starts}u+key);let end=rescueProjectionWord(${r.projection.layout.starts}u+key+1u);
      for(var k=begin;k<end;k++){let slot=rescueProjectionWord(${r.projection.layout.items}u+k);cacheVisit(${P}u+slot,current,true);}
    }}
  }
  fn cacheQueryPlane(center:vec2f,plane:u32,current:bool,exclude:HistorySample,hasExclude:bool){
    ${r.inlineVisibility ? '' : 'if cacheDisplay&&cacheWeight>=f32(cacheExpected){return;}'}
    let size=select(vec2u(select(viewport.y,viewport.x,plane<3u),rescueConfig.dims.z),viewport,plane==0u);let mid=vec2i(floor(center));
    var bounds=vec4i(mid-vec2i(${radius}),mid+vec2i(${radius}));
    // Presentation covers a display pixel's depth span. Cache migration stays a
    // bounded backward search around its anchor; unmatched points use fallback.
    if !cacheDisplay||(cacheDisplay&&plane>0u){bounds=cacheFootprintBounds(cachePlaneAnchor,cacheHintNormal,plane,current);}
    bounds=vec4i(max(bounds.xy,vec2i(0)),min(bounds.zw,vec2i(size)-vec2i(1)));
    // Resolve overlap rectangles once per query, not once per visited source cell.
    var excluded:array<vec4i,10>;var exclusions=0u;
    if hasExclude{excluded[exclusions]=cacheFootprintBounds(exclude,cacheCameraNormal,plane,true);exclusions++;}
    if cacheDisplay&&cacheRecovering{
      if cacheCameraQueried{excluded[exclusions]=cacheFootprintBounds(cacheCameraHint,cacheCameraNormal,plane,true);exclusions++;}
      if cacheSupportQueried{excluded[exclusions]=cacheFootprintBounds(cacheSupport,worldNormalForGeometry(Geometry(cacheSupport.position,1,cacheSupport.faceIdx,cacheSupport.objectIdx)),plane,true);exclusions++;}
      for(var hint=0u;hint<cacheRecoveryThrough;hint++){let old=cacheNeighborHint(hint);if old.point.w==1u{excluded[exclusions]=cacheFootprintBounds(cacheAnchorSample(old),old.normal.xyz,plane,true);exclusions++;}}
    }
    for(var y=bounds.y;y<=bounds.w;y++){for(var x=bounds.x;x<=bounds.z;x++){
      let xy=vec2i(x,y);
      var seen=false;for(var k=0u;k<exclusions;k++){seen=seen||(all(xy>=excluded[k].xy)&&all(xy<=excluded[k].zw));}if seen{continue;}
      for(var depth=0u;depth<${import.meta.env.DEV ? `select(${L}u,min(${L}u,cachePresentationLayers),cacheDisplay)` : `${L}u`};depth++){let cell=cacheCell(plane,vec2u(xy),depth);let base=cacheBase(cell);var count=cachePreviousCount(cell);if current{count=cacheCount(cell);}for(var k=0u;k<count;k++){cacheVisit(base+k,current,false);${r.inlineVisibility ? '' : 'if cacheDisplay&&cacheWeight>=f32(cacheExpected){return;}'}}}
    }}
  }
  var<private> cachePlaneAnchor:HistorySample;
  fn cacheQuerySpatial(anchor:HistorySample,current:bool,firstPlane:u32,exclude:HistorySample,hasExclude:bool){
    cachePlaneAnchor=anchor;
    for(var plane=firstPlane;plane<5u;plane++){let p=cacheCoordinates(anchor,plane,!current);if p.z<=0.||!all(abs(p)<vec3f(3.402823e38)){continue;}cacheQueryPlane(p.xy,plane,current,exclude,hasExclude);}
  }
  fn cacheQueryPendingFresh(){
    let anchor=cacheAnchorFor(cacheDestination);let bounds=cacheFootprintBounds(cacheAnchorSample(anchor),anchor.normal.xyz,0u,true);
    let jitter=${Math.ceil(Math.max(0, s.camera.jitterStrength - 1) / 2)};
    let lo=max(vec2i(0),bounds.xy-vec2i(jitter));let hi=min(vec2i(viewport)-vec2i(1),bounds.zw+vec2i(jitter));
    for(var y=lo.y;y<=hi.y;y++){for(var x=lo.x;x<=hi.x;x++){
      for(var depth=0u;depth<${L}u;depth++){let cell=u32(x)+u32(y)*viewport.x+depth*viewport.x*viewport.y;
        for(var k=0u;k<${s.gi.samplesPerBounce}u;k++){cacheVisit(CACHE_SOURCE_COUNT+cell*${s.gi.samplesPerBounce}u+k,false,false);}}
    }}
  }
  @compute @workgroup_size(64) fn rescueGatherCells(@builtin(global_invocation_id) id:vec3u){
    let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+${r.cells}u||frame.counter==0u||cacheCount(cell)>=cacheStorageLimit(cell){return;}
    counter=frame.counter;cacheDestination=cell;cacheSelected=0u;cacheDisplay=false;let info=cacheInfo(cell);let anchor=cacheAnchorFor(cell);var empty:HistorySample;cachePlaneAnchor=cacheAnchorSample(anchor);cacheHintNormal=anchor.normal.xyz;
    cacheQueryPendingFresh();
    // Neighboring previous cells remain discoverable when a geometry center
    // ray misses a thin patch or chooses a different surface in this bucket.
    cacheQueryPlane(vec2f(info.yz)+.5,info.x,false,empty,false);
    if anchor.point.w!=0u{let sample=cacheAnchorSample(anchor);cacheHintNormal=anchor.normal.xyz;cacheQuerySpatial(sample,false,0u,empty,false);
      let p=projectHistorySample(sample);if p.z>0.{cacheQueryFallback(select(p.xy,vec2f(info.yz)+.5,info.x==0u),false);}
    }
    // A previous retained fragment also supplies an anchor when raster coverage
    // misses the current cell or a stochastic camera anchor chose another patch.
    if cacheSelected<cacheStorageLimit(cell)-cacheCount(cell){let base=cacheBase(cell);for(var k=0u;k<cachePreviousCount(cell);k++){
      if cacheBirth(base+k,false)==0u||cacheUnassigned(base+k,false){continue;}let sample=rescueSource(base+k);if sample.objectIdx!=MISS_OBJECT{cacheHintNormal=worldNormalForGeometry(Geometry(sample.position,1,sample.faceIdx,sample.objectIdx));}else{cacheHintNormal=vec3f(0);}cacheQuerySpatial(sample,false,0u,empty,false);break;
    }}
    var count=cacheCount(cell);for(var k=0u;k<cacheSelected;k++){let source=cacheIds[k];let candidate=rescueSource(source);if !cacheCore(candidate,cell){var neighbors=0u;for(var j=0u;j<count;j++){neighbors+=u32(!cacheCore(cacheCurrent(cacheBase(cell)+j),cell));}if neighbors>=${r.neighborCapacity}u{continue;}}cacheStore(cell,count,candidate);${r.independentOwners ? 'rescueInput.values[4u+source]=cell;' : ''}atomicStore(&rescueInput.owners[source],1u);if cell<CACHE_PRIMARY_CELLS{atomicStore(&rescueInput.inverse[cell*SAMPLE_CAPACITY+count],source);}count++;}cacheSetCount(cell,count);
  }
  fn rescueLoadPrimary(idx:u32,selected:ptr<function,array<HistorySample,${C}>>,count:ptr<function,u32>){for(var k=0u;k<cacheCount(idx);k++){let slot=idx*SAMPLE_CAPACITY+k;if currentSampleBirth(slot)!=0u{(*selected)[*count]=loadCurrentSample(slot);(*count)++;}}}
  fn rescueReleasePrimary(idx:u32,selected:ptr<function,array<HistorySample,${C}>>,count:u32){for(var k=0u;k<${C}u;k++){
    let slot=idx*SAMPLE_CAPACITY+k;if currentSampleBirth(slot)==0u{continue;}let source=atomicLoad(&rescueInput.inverse[slot]);if source==CACHE_NONE{continue;}let sample=loadCurrentGeometry(slot);var found=false;
    for(var n=0u;n<count;n++){found=found||rescueSame(sample,(*selected)[n]);}if !found{atomicStore(&rescueInput.owners[source],2u);}
  }var core=0u;for(var k=0u;k<count;k++){core+=u32(cacheCore((*selected)[k],idx));}
    rescueInput.cellCounts[(1u-rescueConfig.pad.y)*${primaryCells + r.cells}u+idx]=(core<<16u)|count;
    for(var i=0u;i<${s.gi.samplesPerBounce}u;i++){let source=CACHE_SOURCE_COUNT+idx*${s.gi.samplesPerBounce}u+i;let sample=rescueSource(source);var found=false;for(var k=0u;k<count;k++){found=found||(rescueSame(sample,(*selected)[k])&&all(sample.contribution==(*selected)[k].contribution));}let rejected=cacheCore(sample,idx)&&cacheContains(sample,idx);atomicStore(&rescueInput.owners[source],select(select(0u,3u,rejected),1u,found));}
  }
  fn rescueInPrimary(sample:HistorySample)->bool{
    let p=projectHistorySample(sample);if p.z<=0.||any(p.xy<vec2f(0))||any(p.xy>=viewportf){return false;}let center=vec2i(floor(p.xy));
    for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){let pixel=center+vec2i(x,y);if any(pixel<vec2i(0))||any(pixel>=vec2i(viewport)){continue;}let key=u32(pixel.x)+u32(pixel.y)*viewport.x;
      for(var depth=0u;depth<${L}u;depth++){for(var k=0u;k<${C}u;k++){let slot=(key+depth*viewport.x*viewport.y)*SAMPLE_CAPACITY+k;if currentSampleBirth(slot)!=0u&&rescueSame(sample,loadCurrentGeometry(slot)){return true;}}}
    }}return false;
  }
  // Kept for the explicit strict-surface diagnostic comparison only.
  fn rescueMatch(sample:HistorySample,identity:vec2u)->bool{if identity.y==MISS_OBJECT{return true;}if identity.y!=sample.objectIdx{return false;}if identity.x==sample.faceIdx{return true;}let f=faces[identity.x];let m=models[identity.y];let p=(m.world*vec4f(f.p0,1)).xyz;let n=normalize(transpose(mat3x3f(m.inverseWorld[0].xyz,m.inverseWorld[1].xyz,m.inverseWorld[2].xyz))*f.plane.xyz);let normal=worldNormalForGeometry(Geometry(sample.position,1,sample.faceIdx,sample.objectIdx));return abs(dot(n,normal))>.95&&abs(dot(n,sample.position-p))<=max(rescueConfig.map.z,2e-6*max(1.,length(p)));}

  // Conservative fallback: compact unmatched sources into genuinely vacant
  // auxiliary slots. Its pixel index processes only that compact population.
  @compute @workgroup_size(64) fn rescueRebuildFallbackList(@builtin(global_invocation_id) id:vec3u){let slot=rescueInvocation(id);if slot>=${r.slots}u||!cacheUnassigned(${P}u+slot,false)||cacheBirth(${P}u+slot,false)==0u{return;}let at=atomicAdd(&rescueProjection.values[5],1u);rescueProjectionStore(${r.projection.layout.items}u+at,slot);}
  @compute @workgroup_size(1) fn rescuePrepareFallback(){let n=select(rescueProjectionWord(5u),0u,frame.counter==0u);rescueInput.values[0]=n;let groups=(n+63u)/64u;rescueProjectionStore(2u,min(groups,${groups}u));rescueProjectionStore(3u,max(1u,(groups+${groups - 1}u)/${groups}u));rescueProjectionStore(4u,1u);}
  fn rescueProjectFallback(i:u32,current:bool){if i>=rescueInput.values[0]{return;}var slot=0u;if current{slot=atomicLoad(&rescueInput.owners[${P}u+i]);}else{slot=rescueProjectionWord(${r.projection.layout.items}u+i);}atomicStore(&rescueInput.owners[${P}u+i],slot);rescueInput.values[4u+i]=CACHE_NONE;var sample:HistorySample;if current{sample=rescueLoad(slot,true);}else{sample=rescueLoad(slot,false);}if !rescueObservationValid(sample){return;}let p=projectHistorySample(sample);if p.z<=0.||any(p.xy<vec2f(0))||any(p.xy>=viewportf){return;}let pixel=vec2u(floor(p.xy));rescueInput.values[4u+i]=pixel.x+pixel.y*viewport.x;}
  @compute @workgroup_size(64) fn rescueProjectPreviousFallback(@builtin(global_invocation_id) id:vec3u){rescueProjectFallback(rescueInvocation(id),false);}
  @compute @workgroup_size(64) fn rescueProjectCurrentFallback(@builtin(global_invocation_id) id:vec3u){rescueProjectFallback(rescueInvocation(id),true);}
  @compute @workgroup_size(64) fn rescueFreezeFallback(@builtin(global_invocation_id) id:vec3u){let i=rescueInvocation(id);if i>=rescueProjectionWord(1u){return;}let candidate=rescueProjectionWord(${r.projection.layout.items}u+i);rescueProjectionStore(${r.projection.layout.items}u+i,atomicLoad(&rescueInput.owners[${P}u+candidate]));}
  // Opt-in placement diagnosis does no BVH work and adds no resident payload.
  fn cachePlacementFailure(source:u32,sample:HistorySample)->u32{
    var free=false;var hasRange=false;
    for(var plane=0u;plane<5u;plane++){
      let p=cacheCoordinates(sample,plane,false);if p.z<=0.||!all(abs(p)<vec3f(3.402823e38)){continue;}
      let size=select(vec2u(select(viewport.y,viewport.x,plane<3u),rescueConfig.dims.z),viewport,plane==0u);
      let lo=max(vec2i(0),vec2i(floor(p.xy-.5-CACHE_FOOTPRINT*.5))+vec2i(1));let hi=min(vec2i(size)-vec2i(1),vec2i(floor(p.xy-.5+CACHE_FOOTPRINT*.5)));
      for(var layer=0u;layer<${L}u;layer++){for(var y=lo.y;y<=hi.y;y++){for(var x=lo.x;x<=hi.x;x++){
        let cell=cacheCell(plane,vec2u(vec2i(x,y)),layer);if !cacheContains(sample,cell){continue;}hasRange=true;if !cacheRoom(sample,cell){continue;}
        free=true;if ${directOffers ? 'true' : 'cacheCellFindsSource(source,cell,cacheAnchorFor(cell))'}{return 2u;}
      }}}
    }if !hasRange{return 3u;}return select(0u,1u,free);
  }
  // These count unmatched observations, not visibility failures: hidden
  // surfaces remain eligible storage. Policy retirement is intentional.
  fn cacheRetentionCounts(source:u32)->array<u32,11>{
    var counts:array<u32,11>;if source>=CACHE_SOURCE_COUNT{return counts;}
    if source>=${P}u&&cacheBirth(source,true)!=0u{counts[0]=1u;}
    if cacheBirth(source,false)==0u{return counts;}
    let state=atomicLoad(&rescueInput.owners[source]);
    if state==1u{return counts;}
    if state==2u{counts[4]=1u;return counts;}
    let sample=rescueSource(source);if !rescueObservationValid(sample){return counts;}
    counts[1]=1u;let inside=cacheInDomain(sample);
    counts[select(3u,2u,inside)]=1u;if inside{counts[select(5u,6u,sample.objectIdx==MISS_OBJECT)]=1u;${r.retentionDiagnostics ? 'counts[7u+cachePlacementFailure(source,sample)]=1u;' : ''}}return counts;
  }
  var<workgroup> cacheRetentionTotals:array<atomic<u32>,11>;
  fn cachePublishCounts(counts:array<u32,11>,local:u32){
    if local<11u{atomicStore(&cacheRetentionTotals[local],0u);}workgroupBarrier();
    for(var i=0u;i<11u;i++){if counts[i]!=0u{atomicAdd(&cacheRetentionTotals[i],counts[i]);}}
    workgroupBarrier();if local<11u{let n=atomicLoad(&cacheRetentionTotals[local]);if n!=0u{atomicAdd(&rescueInput.stats[local],n);}}
  }
  @compute @workgroup_size(64) fn rescueOverflowCandidates(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_id) local:vec3u){let i=rescueInvocation(id);cachePublishCounts(cacheRetentionCounts(i),local.x);if i>=CACHE_INPUT_COUNT{return;}var keep=false;if (frame.counter>0u||i>=CACHE_SOURCE_COUNT)&&atomicLoad(&rescueInput.owners[i])==0u&&cacheBirth(i,false)!=0u{keep=rescueObservationValid(rescueSource(i));}rescueInput.values[4u+i]=select(CACHE_NONE,0u,keep);}
  @compute @workgroup_size(64) fn rescueOverflowSlots(@builtin(global_invocation_id) id:vec3u){let i=rescueInvocation(id);if i>=${r.slots}u{return;}atomicStore(&rescueInput.owners[i],select(CACHE_NONE,1u,rescueCurrent.values[i*10u+8u]==0u));}
  @compute @workgroup_size(64) fn rescuePreserveUnassigned(@builtin(global_invocation_id) id:vec3u){
    let i=rescueInvocation(id);let pending=rescueMigrationWord(${r.migration.layout.starts + 1}u)-rescueMigrationWord(${r.migration.layout.starts}u);let free=rescueMigrationWord(${r.migration.layout.starts + 2}u)-rescueMigrationWord(${r.migration.layout.starts + 1}u);let kept=min(pending,free);
    if i==0u{rescueInput.values[0]=kept;rescueInput.values[1]=pending;rescueInput.values[2]=free;rescueInput.values[3]=pending-kept;let groups=(kept+63u)/64u;rescueMigrationStore(2u,min(groups,${groups}u));rescueMigrationStore(3u,max(1u,(groups+${groups - 1}u)/${groups}u));rescueMigrationStore(4u,1u);}
    if i>=kept{return;}let source=rescueMigrationWord(${r.migration.layout.items}u+rescueMigrationWord(${r.migration.layout.starts}u)+i);let slot=rescueMigrationWord(${r.migration.layout.items}u+rescueMigrationWord(${r.migration.layout.starts + 1}u)+i)-CACHE_INPUT_COUNT;
    // Physical-source flags are now reused as fallback slot mappings. Only the
    // disjoint fresh-source tail still needs an accepted flag to avoid showing
    // the staged observation again after copying it into retained storage.
    rescueStore(slot,rescueSource(source));if source>=CACHE_SOURCE_COUNT{atomicStore(&rescueInput.owners[source],1u);}atomicOr(&rescueCurrent.flags[slot/32u],1u<<(slot%32u));atomicStore(&rescueInput.owners[${P}u+i],slot);
  }
  @compute @workgroup_size(64) fn rescueRestoreFallbackList(@builtin(global_invocation_id) id:vec3u){let i=rescueInvocation(id);let n=rescueInput.values[0];if i==0u{let groups=(n+63u)/64u;rescueProjectionStore(5u,n);rescueProjectionStore(2u,min(groups,${groups}u));rescueProjectionStore(3u,max(1u,(groups+${groups - 1}u)/${groups}u));rescueProjectionStore(4u,1u);}if i<n{rescueProjectionStore(${r.projection.layout.items}u+i,atomicLoad(&rescueInput.owners[${P}u+i]));}}

  // The owner-key column is dead after retention/indexing. Reuse it for one
  // display-cell ID per current record, without another per-sample allocation.
  // Every output pixel/layer can reject unrelated records before fetching RGB
  // or performing a matrix projection. Visibility is tested at most once here.
  fn rescueClassifyOne(source:u32)->array<u32,11> {
    var counts:array<u32,11>;
    if source>=CACHE_INPUT_COUNT{return counts;}
    if source>=CACHE_SOURCE_COUNT&&cacheBirth(source,true)!=0u&&atomicLoad(&rescueInput.owners[source])!=1u{atomicAdd(&rescueInput.stats[11],1u);}
    ${
      s.reprojection.preserveUnassigned
        ? ''
        : `
    counts=cacheRetentionCounts(source);`
    }
    ${
      r.inlineVisibility
        ? 'return counts;'
        : `
    rescueInput.values[4u+source]=CACHE_NONE;
    if source>=CACHE_SOURCE_COUNT&&atomicLoad(&rescueInput.owners[source])==1u{return counts;}
    if cacheBirth(source,true)==0u{return counts;}
    let sample=cacheCurrent(source);
    if !rescueObservationValid(sample){return counts;}
    let p=projectHistorySample(sample);
    if p.z<=0.||!all(abs(p)<vec3f(3.402823e38))||any(p.xy<vec2f(0))||any(p.xy>=viewportf){return counts;}
    counter=frame.counter;
    ${r.diagnosticCapacity ? 'atomicAdd(&rescueInput.counters[16],1u);' : ''}
    let visible=visibleSampleLayer(sample,CACHE_NONE);
    if visible<${L}u{${r.diagnosticCapacity ? 'atomicAdd(&rescueInput.counters[17],1u);' : ''}let pixel=vec2u(floor(p.xy));let cell=pixel.x+pixel.y*viewport.x+visible*viewport.x*viewport.y;rescueInput.values[4u+source]=cell;atomicAdd(&rescueInput.inverse[cell],1u);}
    return counts;`
    }
  }
  @compute @workgroup_size(64) fn rescueClassifyPresentation(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_id) local:vec3u){
    ${s.reprojection.preserveUnassigned ? 'rescueClassifyOne(rescueInvocation(id));' : 'let counts=rescueClassifyOne(rescueInvocation(id));cachePublishCounts(counts,local.x);'}
  }

  fn cachePresent(cell:u32){
    ${r.diagnosticCapacity ? 'atomicAdd(&rescueInput.counters[18],u32(cacheWeight));if cacheExpected>u32(cacheWeight){atomicAdd(&rescueInput.counters[19],cacheExpected-u32(cacheWeight));}' : ''}
    textureStore(imageTexture,cacheDisplayPixel,cacheDisplayLayer,vec4f(cacheSum,cacheWeight));
    // Counts are consumed; expose the actual displayed surface to reconstruction.
    // A storage bucket is no longer a camera pixel or a camera visibility layer.
    atomicStore(&rescueInput.inverse[cell],cacheRepresentative);
  }
  @compute @workgroup_size(64) fn rescueCompose(@builtin(global_invocation_id) id:vec3u){
    let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS${import.meta.env.DEV ? '||cell>=viewport.x*viewport.y*cachePresentationOutputs' : ''}{return;}counter=frame.counter;cacheDisplay=true;cacheDisplayLayer=cell/(viewport.x*viewport.y);cacheDisplayPixel=vec2u(cell%viewport.x,(cell/viewport.x)%viewport.y);cacheSum=vec3f(0);cacheWeight=0.;cacheHasSupport=false;cacheRecovering=false;cacheSupportQueried=false;
    cacheRepresentative=CACHE_NONE;
    ${r.inlineVisibility ? `cacheExpected=${s.gBuffer.samples}u;` : `cacheExpected=atomicLoad(&rescueInput.inverse[cell]);if cacheExpected==0u{cachePresent(cell);return;}`}
    var empty:HistorySample;cacheQueryFresh();cacheQueryPlane(vec2f(cacheDisplayPixel)+.5,0u,true,empty,false);cacheQueryFallback(vec2f(cacheDisplayPixel)+.5,true);
    ${r.inlineVisibility ? '' : 'if cacheWeight>=f32(cacheExpected){cachePresent(cell);return;}'}
    let a=cacheAnchorFor(cell);let camera=cacheAnchorSample(a);cacheCameraHint=camera;cacheCameraNormal=a.normal.xyz;cacheCameraQueried=a.point.w==1u;if cacheCameraQueried{cacheHintNormal=cacheCameraNormal;cacheQuerySpatial(camera,true,1u,empty,false);}
    ${r.inlineVisibility ? '' : 'if cacheWeight>=f32(cacheExpected){cachePresent(cell);return;}'}
    if cacheHasSupport${import.meta.env.DEV ? '&&cachePresentationRecovery' : ''}{cacheHintNormal=worldNormalForGeometry(Geometry(cacheSupport.position,1,cacheSupport.faceIdx,cacheSupport.objectIdx));cacheQuerySpatial(cacheSupport,true,1u,camera,cacheCameraQueried);cacheSupportQueried=true;}
    if cacheWeight<f32(min(cacheExpected,${s.gBuffer.samples}u))${import.meta.env.DEV ? '&&cachePresentationRecovery' : ''}{
      cacheRecovering=true;for(var hint=0u;hint<8u;hint++){cacheRecoveryThrough=hint;let point=cacheNeighborHint(hint);if point.point.w==1u{cacheHintNormal=point.normal.xyz;cacheQuerySpatial(cacheAnchorSample(point),true,1u,empty,false);}if cacheWeight>=f32(min(cacheExpected,${s.gBuffer.samples}u)){break;}}
    }
    cachePresent(cell);
  }
  ${diagnostics(s, r)}
`;
};
