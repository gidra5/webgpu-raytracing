import { pixelGatherShader } from './pixelGather';
import {
  coverageChangesWGSL,
  coverageRotationWGSL,
  coverageHistoryWGSL,
} from '../visibilityReuse';
import { gaussianPatchShader } from './gaussianPatch';
import {
  historyPolicy,
  SampleRetention,
  usesSharedGI,
  viewportSampleCapacity,
  type RendererSettings,
} from '../store';
import diagnostics from './rescueDiagnostics';
import { cacheExactShader } from './directionalSamples';
import type { RescueViewLayout } from '../cacheViews';
import { cacheViewProjection, cacheViewBounds } from './cacheViewProjection';
import { cacheFootprintWGSL } from './cacheFootprint';
import { partitionPointWGSL } from './search';
import {
  cacheCellSignaturesEnabled,
  cacheCellSignatureWGSL,
} from './cacheCellSignature';
import { raySchedulerActive } from '../rays/settings';
import {
  sparseSampleCodec,
  sparseRecordFields,
  type SparseHistoryLayout,
} from '../sparseHistory';
import {
  cachePresentationShader,
  type CachePresentationLevel,
} from './cachePresentation';

export type SecondaryCacheLayout = {
  sparseLayout: SparseHistoryLayout;
  nativeLayout?: RescueViewLayout;
  slots: number;
  sourceSlots: number;
  primaryLayout: SparseHistoryLayout;
  offerPrimary: number;
  offerSlots: number;
  metadataPrimary: number;
  metadataAuxiliary: number;
  metadataSlots: number;
  freshSlots: number;
  primaryFresh: number;
  recordWords: number;
  cells: number;
  primarySlots: number;
  inverseSlots: number;
  singleDisplay?: boolean;
  filmSize?: number;
  capacity: number;
  retentionDiagnostics: boolean;
  diagnosticCapacity: number;
  independentOwners: boolean;
  backwardOnly: boolean;
  neighborCapacity: number;
  graceCapacity: number;
  inlineVisibility: boolean;
  fusedPresentation?: boolean;
  presentation?: { levels: CachePresentationLevel[]; words: number };
};

function supportsPointClassification(
  s: RendererSettings,
  r: SecondaryCacheLayout
) {
  return (
    !usesSharedGI(s) &&
    r.primaryLayout.shared &&
    !!r.presentation &&
    !r.independentOwners &&
    !r.backwardOnly &&
    !r.inlineVisibility &&
    !r.diagnosticCapacity &&
    !r.retentionDiagnostics &&
    !s.reprojection.debug
  );
}

/** Current live marks describe canonical ownership after retention completes. */
export function usesLinearPointClassification(
  s: RendererSettings,
  r: SecondaryCacheLayout
) {
  return (
    supportsPointClassification(s, r) &&
    sparseRecordFields(r.recordWords).physical
  );
}

// Diffuse coverage traces in-view points without a valid layer. The compact list
// needs four idle offer counters for the indirect arguments and list length.
export function usesCompactedCoverage(
  s: RendererSettings,
  r: SecondaryCacheLayout
) {
  return (
    supportsPointClassification(s, r) &&
    !sparseRecordFields(r.recordWords).physical &&
    r.primaryLayout.cells + r.cells >= 4
  );
}

/** Immutable previous sources and one destination per retained observation.
 * Keep first uses bounded, count-based cell offers; other policies use backward
 * queries. Presentation reads only assigned cell records and fresh observations. */
export default (
  s: RendererSettings,
  r: SecondaryCacheLayout,
  groups: number,
  presentationOnly = false,
  presentationStopProbability?: string,
  residuals = false
) => {
  const C = viewportSampleCapacity(s),
    L = s.gBuffer.layers,
    P = r.primarySlots,
    primaryCells = P / C,
    total = P + r.slots;
  const recordFields = sparseRecordFields(r.recordWords);
  const patches = recordFields.physical && r.primaryLayout.shared;
  const keepFirstVacanciesOnly =
    historyPolicy(s) === SampleRetention.KeepFirst && !recordFields.physical;
  // All ordinary retention policies share indexed offers. Policy-specific
  // ordering and admission decide which observations survive a contested cell.
  const directOffers = !r.independentOwners && !r.backwardOnly;
  const compactSources =
    r.primaryLayout.shared && !r.independentOwners && !r.backwardOnly;
  const stagger = compactSources && patches;
  const transferHandles = stagger && raySchedulerActive(s);
  const directUpdateOwners =
    recordFields.physical &&
    compactSources &&
    primaryCells + r.cells < 0x40000000;
  const scaledLayers =
    r.primaryLayout.planes.some((p) => (p.layerScale ?? 1) !== 1) ||
    r.sparseLayout.planes.some((p) => (p.layerScale ?? 1) !== 1);
  const classifiedPresentation = !!r.presentation && compactSources;
  const compactClassification = recordFields.physical && r.primaryLayout.shared;
  const compactCoverage = usesCompactedCoverage(s, r);
  const linearClassification = usesLinearPointClassification(s, r);
  const outsideViewport =
    'p.z<=0.||!all(abs(p)<vec3f(3.402823e38))||any(p.xy<vec2f(0))||any(p.xy>=viewportf)';
  const cellSignatures =
    r.primaryLayout.shared &&
    usesSharedGI(s) &&
    raySchedulerActive(s) &&
    cacheCellSignaturesEnabled();
  const initializeRetainedOnly =
    classifiedPresentation &&
    !r.diagnosticCapacity &&
    !r.retentionDiagnostics &&
    !s.reprojection.debug;
  const radius = Math.ceil(
    Math.max(
      s.reprojection.searchRadius,
      (s.reprojection.cellFootprint - 1) / 2
    )
  );
  const orderingFields = (read: (word: number) => string) => `
    key.birth=${read(8)};${recordFields.priority ? `key.priority=${read(9)};` : ''}
    ${recordFields.physical ? `key.directionObservations=${read(recordFields.direction + 14)};` : ''}
    if geometry{key.position=bitcast<vec3f>(vec3u(${read(0)},${read(1)},${read(2)}));let identity=${read(7)};key.objectIdx=select(identity&0x7fffffffu,0xffffffffu,identity==0xffffffffu);}
  `;
  return /*wgsl*/ `
  ${recordFields.directional ? gaussianPatchShader(recordFields.gi, s.camera.circleOfConfusion) : ''}
  const CACHE_PLANE_COUNT=${r.nativeLayout ? r.nativeLayout.planes.length + 1 : 5}u;
  const CACHE_AUX_CELLS=${r.cells}u;
  const CACHE_PRIMARY_CELLS=${primaryCells}u;
  ${cacheFootprintWGSL}
  const CACHE_SOURCE_COUNT=${total}u;
  const CACHE_INPUT_COUNT=${r.sourceSlots}u;
  const CACHE_FOOTPRINT=f32(${s.reprojection.cellFootprint});
  const CACHE_NONE=0xffffffffu;
  const CACHE_FRESH_EXACT_MISS=4u;
  ${cellSignatures ? cacheCellSignatureWGSL : ''}
  ${
    import.meta.env.DEV
      ? `// Benchmark-only specialization; ordinary pipelines use all configured layers.
  override cachePresentationLayers:u32=${L}u;
  override cachePresentationOutputs:u32=${L}u;
  override cachePresentationRecovery:bool=true;
  override cachePrimaryHome:bool=true;
  override cacheAnchorScores:bool=false;`
      : ''
  }
  fn rescueInvocation(id:vec3u)->u32{return id.x+id.y*${groups}u*64u;}
  fn cacheOwnerState(metadata:u32)->u32{return cacheOwnerPacked(metadata)${r.primaryLayout.shared ? '&3u' : ''};}
  fn cacheSetOwnerState(metadata:u32,state:u32){${r.primaryLayout.shared ? 'let previous=cacheOwnerPacked(metadata);cacheSetOwnerPacked(metadata,(previous&0xfffffffcu)|state);' : 'cacheSetOwnerPacked(metadata,state);'}}
  fn rescueLoad(slot:u32,current:bool)->HistorySample{
    var at=auxSparsePreviousAddress(slot);if current{at=auxSparseCurrentAddress(slot);}
    var w:array<u32,${r.recordWords}>;
    for(var k=0u;k<${r.recordWords}u;k++){if current{w[k]=auxSparseCurrentAt(at,k);}else{w[k]=auxSparsePreviousAt(at,k);}}
    return auxSparseDecode(w);
  }
  ${sparseSampleCodec('auxSparse', r.recordWords)}
  fn rescueStore(slot:u32,sample:HistorySample){
    auxSparseStore(slot,auxSparseEncode(sample));
  }
  fn rescueFresh(slot:u32)->HistorySample{let at=slot*${r.recordWords}u;var words:array<u32,${r.recordWords}>;for(var k=0u;k<${r.recordWords}u;k++){words[k]=rescueInput.fresh[at+k];}return auxSparseDecode(words);}
  fn rescueWriteFresh(slot:u32,sample:HistorySample){let words=auxSparseEncode(sample);for(var k=0u;k<${r.recordWords}u;k++){rescueInput.fresh[slot*${r.recordWords}u+k]=words[k];}}
  fn rescueObserveFresh(cell:u32,observation:u32,sample:HistorySample){rescueWriteFresh(cell*${1}u+observation,sample);}
  fn cacheGIPlaneSize(plane:u32)->vec2u{${r.nativeLayout ? 'let pc=cachePlaneConfig(plane,false);return footprintSize(cacheKind(plane),pc.dims.xyz);' : 'return select(vec2u(select(viewport.y,viewport.x,plane<3u),rescueConfig.dims.z),viewport,plane==0u);'}}
  fn cacheGIPlaneLayers(plane:u32)->u32{return ${r.nativeLayout ? 'cachePlaneLayers(plane)' : `${L}u`};}
  // Cache grids shrink independently of full-resolution visibility maps.
  fn cacheLayerSize(plane:u32,layer:u32)->vec2u{if plane==0u{return primarySparseLayerSize(0u,layer);}return auxSparseLayerSize(plane-1u,layer);}
  fn cacheLayerXY(xy:vec2f,plane:u32,layer:u32)->vec2f{return xy*vec2f(cacheLayerSize(plane,layer))/vec2f(cacheGIPlaneSize(plane));}
  fn cacheRasterPixel(info:vec4u)->vec2u{let size=cacheGIPlaneSize(info.x);return min(size-vec2u(1),vec2u((vec2f(info.yz)+.5)*vec2f(size)/vec2f(cacheLayerSize(info.x,info.w))));}
  fn cacheLayerDims(plane:u32,layer:u32,dims:vec3u)->vec3u{let size=cacheLayerSize(plane,layer);var result=dims;let kind=${r.nativeLayout ? 'cacheKind(plane)' : 'plane'};if kind==0u{result.x=size.x;result.y=size.y;}else{result.z=size.y;if kind<3u{result.x=size.x;}else{result.y=size.x;}}return result;}
  fn cacheInfo(cell:u32)->vec4u{if cell<CACHE_PRIMARY_CELLS{return primarySparseCellInfo(cell);}let info=auxSparseCellInfo(cell-CACHE_PRIMARY_CELLS);return vec4u(info.x+1u,info.yzw);}
  fn cacheCell(plane:u32,xy:vec2u,depth:u32)->u32{if plane==0u{return primarySparseLayerCell(0u,xy,depth);}return CACHE_PRIMARY_CELLS+auxSparseLayerCell(plane-1u,xy,depth);}
  fn cacheCellFromBase(plane:u32,xy:vec2f,depth:u32)->u32{return cacheCell(plane,vec2u(floor(cacheLayerXY(xy,plane,depth))),depth);}
  fn cacheLayerBounds(bounds:vec4i,plane:u32,layer:u32)->vec4i{if any(bounds.xy>bounds.zw){return bounds;}let ratio=vec2f(cacheLayerSize(plane,layer))/vec2f(cacheGIPlaneSize(plane));if all(ratio==vec2f(1)){return bounds;}return vec4i(vec2i(floor(vec2f(bounds.xy)*ratio))-vec2i(1),vec2i(ceil(vec2f(bounds.zw+vec2i(1))*ratio)));}
  fn rescueCoreSelected(cell:u32,selected:ptr<function,array<HistorySample,${C}>>,count:u32)->u32{return cacheCoreCount(cell);}
  fn rescueRetainFresh(cell:u32,selected:ptr<function,array<HistorySample,${C}>>,count:ptr<function,u32>,sample:HistorySample){
    if !cacheContains(sample,cell)||!cacheCore(sample,cell){return;}
    ${usesSharedGI(s) ? 'for(var i=0u;i<*count;i++){if giSamePoint((*selected)[i],sample){return;}}' : ''}
    var n=cacheCounts(cell);var own:array<HistorySample,${C}>;
    for(var k=0u;k<n.x;k++){own[k]=(*selected)[k];}
    var ownCount=n.x;retainSampleWithLimit(&own,&ownCount,sample,${s.gBuffer.samples}u);
    if ownCount>n.x{var k=*count;while k>n.x{(*selected)[k]=(*selected)[k-1u];k--;}*count+=1u;}
    for(var k=0u;k<ownCount;k++){(*selected)[k]=own[k];}
    n.x=ownCount;cacheSetCounts(cell,n);
  }
  fn rescueSame(a:HistorySample,b:HistorySample)->bool{return a.birth==b.birth&&a.priority==b.priority&&a.objectIdx==b.objectIdx&&a.faceIdx==b.faceIdx&&a.frontFace==b.frontFace&&all(a.position==b.position)${recordFields.directional ? '&&all(a.direction==b.direction)' : ''}${recordFields.physical ? '&&all(a.directionOutgoing==b.directionOutgoing)' : ''};}
  fn rescueObservationValid(sample:HistorySample)->bool{return sample.birth!=0u&&all(abs(sample.position)<vec3f(3.402823e38))&&all(abs(sample.contribution)<vec3f(3.402823e38));}
  fn rescueValid(sample:HistorySample)->bool{return sample.objectIdx!=MISS_OBJECT&&rescueObservationValid(sample);}
  ${
    r.primaryLayout.shared
      ? `// One occupied-cell visit resolves a stable point once for its nested queries.
  var<private> cacheBoundSource:u32;
  var<private> cacheBoundPoint:u32;
  var<private> cacheBoundCurrent:bool;
  fn cacheBoundSample()->HistorySample{return auxSparseDecode(pointPoolReadRecord(cacheBoundPoint-1u,${r.recordWords}u));}
  fn cacheBindPoint(source:u32,current:bool){cacheBoundPoint=0u;cacheBoundSource=source;cacheBoundCurrent=current;cacheBoundPoint=cacheMetadata(source,current);}
  `
      : ''
  }
  fn rescueSource(i:u32)->HistorySample{${r.primaryLayout.shared ? 'if !cacheBoundCurrent&&cacheBoundPoint!=0u&&i==cacheBoundSource{return cacheBoundSample();}' : ''}if i>=CACHE_SOURCE_COUNT{return rescueFresh(i-CACHE_SOURCE_COUNT);}if i<${P}u{return loadPreviousSample(i);}return rescueLoad(i-${P}u,false);}
  fn cacheCurrent(i:u32)->HistorySample{${r.primaryLayout.shared ? 'if cacheBoundCurrent&&cacheBoundPoint!=0u&&i==cacheBoundSource{return cacheBoundSample();}' : ''}if i>=CACHE_SOURCE_COUNT{return rescueFresh(i-CACHE_SOURCE_COUNT);}if i<${P}u{return loadCurrentSample(i);}return rescueLoad(i-${P}u,true);}
  fn cacheBirth(i:u32,current:bool)->u32{${r.primaryLayout.shared ? `if cacheBoundPoint!=0u&&i==cacheBoundSource&&current==cacheBoundCurrent{return pointPoolRecordWord(cacheBoundPoint-1u,8u);}` : ''}if i>=CACHE_SOURCE_COUNT{return rescueInput.fresh[(i-CACHE_SOURCE_COUNT)*${r.recordWords}u+8u];}if i<${P}u{if current{return currentSampleBirth(i);}return previousSampleBirth(i);}if current{return auxSparseCurrentWord(i-${P}u,8u);}return auxSparsePreviousWord(i-${P}u,8u);}

  // Address transient state through the compact point handle. A binary search
  // over plane descriptors avoids cloning the full projection code at every
  // ownership read; no position/normal/payload fetch is needed.
  // WGSL requires a nonempty type even when all slots are primary.
  const cacheMetadataPlanes=array<vec4u,${Math.max(1, r.sparseLayout.planes.length)}>(${r.sparseLayout.planes.map((p) => `vec4u(${p.first}u,${p.dense}u,${p.width * p.height}u,0u)`).join(',')});
  fn cacheMetadata(i:u32,current:bool)->u32{
    ${r.primaryLayout.shared ? 'if cacheBoundPoint!=0u&&i==cacheBoundSource&&current==cacheBoundCurrent{return cacheBoundPoint;}' : ''}
    if i>=CACHE_SOURCE_COUNT{return 1u+(rescueInput.metadata.x+rescueInput.metadata.y)+i-CACHE_SOURCE_COUNT;}
    if i<${P}u{
      let cell=i/${C}u;var record=cell;
      if cell>=${r.primaryLayout.dense}u{
        var handle=previousHistory.values[cell-${r.primaryLayout.dense}u];if current{handle=currentHistory.values[cell-${r.primaryLayout.dense}u];}
        if handle==0u||handle==CACHE_NONE{return 0u;}record=${r.primaryLayout.dense}u+handle-1u;
      }
      let at=${r.primaryLayout.payload - r.primaryLayout.lookup}u+record*${C}u+i%${C}u;
      if current{return currentHistory.values[at];}return previousHistory.values[at];
    }
    let slot=i-${P}u;let cell=slot/${C}u;
    ${partitionPointWGSL(Math.max(0, r.sparseLayout.planes.length - 1), (index) => `cacheMetadataPlanes[${index}+1u].x<=cell`, 'lo')}
    let info=cacheMetadataPlanes[lo];let local=cell-info.x;var record=info.y+local;
    if local>=info.z{
      let deep=cell-info.y-info.z;var handle=rescuePrevious.values[${r.sparseLayout.lookup}u+deep];if current{handle=rescueCurrent.values[deep];}
      if handle==0u||handle==CACHE_NONE{return 0u;}record=${r.sparseLayout.dense}u+handle-1u;
    }
    let at=${r.sparseLayout.payload}u+record*${C}u+slot%${C}u;var point=rescuePrevious.values[at];if current{point=rescueCurrent.values[at-${r.sparseLayout.lookup}u];}
    if point==0u{return 0u;}${r.primaryLayout.shared ? 'return point;' : 'return rescueInput.metadata.x+point;'}
  }
  ${
    r.primaryLayout.shared
      ? `
  fn cacheCurrentPointHandle(slot:u32)->u32{
    var at=CACHE_NONE;if slot<${P}u{at=primarySparseCurrentAddress(slot);}else{at=auxSparseCurrentAddress(slot-${P}u);}
    if at==CACHE_NONE{return 0u;}return at/${r.recordWords}u+1u;
  }
  // An occupied cell's point IDs form one contiguous range. Spatial queries
  // resolve its sparse directory once, then read IDs without redoing plane
  // dispatch, cell decoding and deep-directory lookups for every sample.
  fn cacheCurrentCellPoints(cell:u32)->vec2u{
    if cell<CACHE_PRIMARY_CELLS{
      var record=cell;
      if cell>=${r.primaryLayout.dense}u{
        let handle=currentHistory.values[cell-${r.primaryLayout.dense}u];
        if handle==0u||handle==CACHE_NONE{return vec2u(CACHE_NONE,0u);}
        record=${r.primaryLayout.dense}u+handle-1u;
      }
      return vec2u(${r.primaryLayout.payload - r.primaryLayout.lookup}u+record*${C}u,0u);
    }
    let auxiliary=cell-CACHE_PRIMARY_CELLS;
    ${partitionPointWGSL(Math.max(0, r.sparseLayout.planes.length - 1), (index) => `cacheMetadataPlanes[${index}+1u].x<=auxiliary`, 'lo')}
    let info=cacheMetadataPlanes[lo];let local=auxiliary-info.x;var record=info.y+local;
    if local>=info.z{
      let handle=rescueCurrent.values[auxiliary-info.y-info.z];
      if handle==0u||handle==CACHE_NONE{return vec2u(CACHE_NONE,1u);}
      record=${r.sparseLayout.dense}u+handle-1u;
    }
    return vec2u(${r.sparseLayout.payload - r.sparseLayout.lookup}u+record*${C}u,1u);
  }
  fn cacheCurrentCellPoint(range:vec2u,k:u32)->u32{
    if range.x==CACHE_NONE{return 0u;}
    if range.y==0u{return currentHistory.values[range.x+k];}
    return rescueCurrent.values[range.x+k];
  }
  fn cachePointHandle(slot:u32,current:bool)->u32{
    if cacheBoundPoint!=0u&&slot==cacheBoundSource&&current==cacheBoundCurrent{return cacheBoundPoint;}
    var at=0xffffffffu;
    if slot<${P}u{if current{at=primarySparseCurrentAddress(slot);}else{at=primarySparsePreviousAddress(slot);}}
    else{if current{at=auxSparseCurrentAddress(slot-${P}u);}else{at=auxSparsePreviousAddress(slot-${P}u);}}
    if at==0xffffffffu{return 0u;}return at/${r.recordWords}u+1u;
  }
  fn cacheReference(cell:u32,k:u32,point:u32){
    ${
      recordFields.gi
        ? `// GI uses bits 4..8 of the reference mark. Recompute on every ownership change.
    if point!=0u{let info=cacheInfo(cell);let mark=pointPool.capacity*${r.recordWords}u+point-1u;
      pointPoolStore(mark,(pointPoolLoad(mark)&3u)|(info.w<<4u)|select(0u,256u,info.x!=0u));}`
        : ''
    }
    cacheLinkReference(cell,k,point);
  }
  // Unchanged cells keep their existing layer and projection bits.
  fn cacheLinkReference(cell:u32,k:u32,point:u32){
    let slot=cacheBase(cell)+k;if slot<${P}u{primarySparseSetReference(slot,point);}else{auxSparseSetReference(slot-${P}u,point);}${
      directUpdateOwners
        ? 'if point!=0u{cacheSetOwnerPacked(point,(cell<<2u)|(cacheOwnerPacked(point)&3u));}'
        : ''
    }${
      cellSignatures
        ? `// Replacement can change identity without changing any quota count.
    let counts=(1u-rescueConfig.pad.y)*${primaryCells + r.cells}u+cell;rescueInput.cellCounts[counts]&=0xffffffu;`
        : ''
    }}
  ${recordFields.directional ? '' : cacheExactShader(false)}
  ${
    recordFields.physical && r.primaryLayout.shared
      ? `// Exact query identity is a small header, independent of its payload.
  fn cacheQuerySample(source:u32)->HistorySample{
    var key:HistorySample;let point=cachePointHandle(source,true);if point==0u{return key;}
    let record=point-1u;
    key.position=bitcast<vec3f>(vec3u(pointPoolRecordWord(record,0u),pointPoolRecordWord(record,1u),pointPoolRecordWord(record,2u)));key.faceIdx=pointPoolRecordWord(record,3u);
    let identity=pointPoolRecordWord(record,7u);key.objectIdx=select(identity&0x7fffffffu,0xffffffffu,identity==0xffffffffu);key.frontFace=select(identity>>31u,0u,identity==0xffffffffu);key.birth=pointPoolRecordWord(record,8u);
    key.directionPDF=bitcast<f32>(pointPoolRecordWord(record,${recordFields.direction + 3}u));
    key.directionOutgoing=bitcast<vec3f>(vec3u(pointPoolRecordWord(record,${recordFields.direction + 8}u),pointPoolRecordWord(record,${recordFields.direction + 9}u),pointPoolRecordWord(record,${recordFields.direction + 10}u)));return key;
  }
  fn cacheClassificationSample(source:u32)->HistorySample{
    if cacheBoundCurrent&&cacheBoundPoint!=0u&&source==cacheBoundSource{
      return auxSparseDecode(pointPoolReadRecord(cacheBoundPoint-1u,${recordFields.direction + 17}u));
    }
    if source>=CACHE_SOURCE_COUNT{return cacheCurrent(source);}
    let point=cachePointHandle(source,true);
    if point==0u{return HistorySample();}
    return auxSparseDecode(pointPoolReadRecord(point-1u,${recordFields.direction + 17}u));
  }
  fn cachePresentationSample(source:u32)->HistorySample{return cacheCurrent(source);}
  `
      : ''
  }
  // Existing cache indices are the spatial lookup; no second point hash table.
  ${
    directUpdateOwners
      ? `// Assigned canonical owners encode their cell. Unassigned migration
  // entries retain old-source keys, but cannot pass the current live-mark test.
  fn cacheFindUpdateOwner(point:HistorySample)->u32{
    let handle=point.directionObservations&0x7fffffffu;
    if handle==0u||!pointPoolReferenced(handle-1u){return CACHE_NONE;}
    let cell=cacheOwnerPacked(handle)>>2u;if cell>=CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS{return CACHE_NONE;}
    let base=cacheBase(cell);let points=cacheCurrentCellPoints(cell);
    for(var k=0u;k<cacheCount(cell);k++){
      if cacheCurrentCellPoint(points,k)!=handle{continue;}
      let source=base+k;if specularUpdateMatches(point,cacheQuerySample(source),handle){return source;}return CACHE_NONE;
    }return CACHE_NONE;
  }`
      : ''
  }
  fn cacheFindExact(point:HistorySample)->u32{
    ${directUpdateOwners ? 'if (point.directionObservations&SPECULAR_UPDATE)!=0u{return cacheFindUpdateOwner(point);}' : ''}

    ${cellSignatures ? 'let triangleBit=cacheTriangleBit(point.faceIdx,point.objectIdx);' : ''}
    ${r.nativeLayout ? 'let camera=rescueLocal(point.position);let view=cacheViewOwner(camera,rescueConfig.bounds.xy);let local=cacheViewPoint(camera,view);' : ''}
    for(var plane=0u;plane<rescueConfig.pad.w;plane++){
      ${r.nativeLayout ? 'if !cachePlaneAcceptsView(plane,view){continue;}let config=cachePlaneConfig(plane,false);if !cachePlaneAcceptsLocal(plane,local,config){continue;}let q=cacheCoordinatesLocal(local,plane,config);' : 'let q=cacheCoordinates(point,plane,false);'}if !(q.z>0.)||!all(abs(q)<vec3f(3.402823e38)){continue;}
      for(var depth=0u;depth<cacheGIPlaneLayers(plane);depth++){
        let size=cacheLayerSize(plane,depth);let mid=vec2i(floor(cacheLayerXY(q.xy,plane,depth)));
        for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
          let xy=mid+vec2i(x,y);if any(xy<vec2i(0))||any(xy>=vec2i(size)){continue;}
          let cell=cacheCell(plane,vec2u(xy),depth);let base=cacheBase(cell);
          ${cellSignatures ? 'let packed=cachePackedCounts(cell);let count=cacheCountFromPacked(packed);if count==0u||!cacheSignatureAllows(packed,triangleBit){continue;}' : 'let count=cacheCount(cell);if count==0u{continue;}'}let points=cacheCurrentCellPoints(cell);
          for(var k=0u;k<count;k++){let handle=cacheCurrentCellPoint(points,k);if handle==0u{continue;}let record=handle-1u;
            let packed=pointPoolRecordWord(record,7u);if packed!=(point.objectIdx|(point.frontFace<<31u))||pointPoolRecordWord(record,3u)!=point.faceIdx{continue;}
            ${
              recordFields.physical
                ? `
            if !all(point.position==bitcast<vec3f>(vec3u(pointPoolRecordWord(record,0u),pointPoolRecordWord(record,1u),pointPoolRecordWord(record,2u)))){continue;}
            if !all(point.directionOutgoing==bitcast<vec3f>(vec3u(pointPoolRecordWord(record,${recordFields.direction + 8}u),pointPoolRecordWord(record,${recordFields.direction + 9}u),pointPoolRecordWord(record,${recordFields.direction + 10}u)))){continue;}
            if (point.directionObservations&SPECULAR_UPDATE)!=0u{if (point.directionObservations&0x7fffffffu)==handle&&point.birth==pointPoolRecordWord(record,8u){return base+k;}continue;}
            let raw=pointPoolReadRecord(record,${recordFields.gradient}u);if cacheExact(point,auxSparseDecode(raw)){return base+k;}
            `
                : `if all(point.position==bitcast<vec3f>(vec3u(pointPoolRecordWord(record,0u),pointPoolRecordWord(record,1u),pointPoolRecordWord(record,2u))))${recordFields.directional ? `&&all(point.direction==bitcast<vec3f>(vec3u(pointPoolRecordWord(record,${recordFields.direction}u),pointPoolRecordWord(record,${recordFields.direction + 1}u),pointPoolRecordWord(record,${recordFields.direction + 2}u))))` : ''}{return base+k;}`
            }}
        }
      }}
    }return CACHE_NONE;
  }
  `
      : ''
  }
  fn cacheBase(cell:u32)->u32{if cell<CACHE_PRIMARY_CELLS{return cell*SAMPLE_CAPACITY;}return ${P}u+(cell-CACHE_PRIMARY_CELLS)*${C}u;}
  fn cacheStore(cell:u32,k:u32,sample:HistorySample){let i=cacheBase(cell)+k;if i<${P}u{storeCurrentSample(i,sample);}else{rescueStore(i-${P}u,sample);}}

  // Three contiguous groups in each compact bucket: own, neighbors, then grace.
  // Each count occupies one byte; no permanent per-sample category is needed.
  fn cachePackedCounts(cell:u32)->u32{return rescueInput.cellCounts[(1u-rescueConfig.pad.y)*${primaryCells + r.cells}u+cell];}
  fn cacheCounts(cell:u32)->vec3u{let p=cachePackedCounts(cell);return vec3u(p&255u,(p>>8u)&255u,(p>>16u)&255u);}
  fn cacheSetCounts(cell:u32,n:vec3u){rescueInput.cellCounts[(1u-rescueConfig.pad.y)*${primaryCells + r.cells}u+cell]=n.x|(n.y<<8u)|(n.z<<16u);}
  fn cacheCount(cell:u32)->u32{let n=cacheCounts(cell);return n.x+n.y+n.z;}
  fn cacheStorageLimit(cell:u32)->u32{return ${C}u;}
  fn cacheCoreCount(cell:u32)->u32{return cacheCounts(cell).x;}
  fn cachePreviousCount(cell:u32)->u32{let p=rescueInput.cellCounts[rescueConfig.pad.y*${primaryCells + r.cells}u+cell];return (p&255u)+((p>>8u)&255u)+((p>>16u)&255u);}
  // Stable-pool fresh observations choose a home independently of reservoir
  // priority. Equal exact keys therefore meet the same single cell writer;
  // priority is evaluated only when that writer admits or replaces a record.
  // Frozen for a source's owner search; never poll a global atomic per candidate.
  var<private> cacheAllocationPressure:bool;
  fn cacheRefreshPointPressure(){cacheAllocationPressure=${r.primaryLayout.shared ? '(atomicLoad(&pointPool.overflow)&0x80000000u)!=0u' : 'false'};}
  fn cachePointPressure()->bool{return cacheAllocationPressure;}
  fn cacheRetainedGroup(n:vec3u,core:bool)->u32{
    if core&&n.x<${s.gBuffer.samples}u{return 0u;}
    if !core&&n.y<${r.neighborCapacity}u{return 1u;}
    if n.z<${r.graceCapacity}u{return 2u;}
    return CACHE_NONE;
  }
  fn cacheGroupForCountsCore(source:u32,sample:HistorySample,cell:u32,n:vec3u,core:bool)->u32{
    ${
      patches
        ? `
    if source>=CACHE_SOURCE_COUNT{
      let group=select(1u,0u,core);
      let limit=select(${r.neighborCapacity}u,${s.gBuffer.samples}u,core);
      if n[group]<limit&&!cachePointPressure(){return group;}
      if cachePatchSlot(sample,cell,n)!=CACHE_NONE||cacheReplacement(sample,cell,group,n)!=CACHE_NONE{return group;}
      return CACHE_NONE;
    }
    return cacheRetainedGroup(n,core);
    `
        : `
    ${usesSharedGI(s) && raySchedulerActive(s) ? `if source>=CACHE_SOURCE_COUNT&&sample.gi.lastUpdate==0u{let base=cacheBase(cell);for(var k=0u;k<n.x+n.y+n.z;k++){let previous=cacheCurrent(base+k);if previous.gi.lastUpdate==0u&&giSamePoint(sample,previous){return select(select(2u,1u,k<n.x+n.y),0u,k<n.x);}}}` : ''}
    ${
      r.primaryLayout.shared
        ? `if source>=CACHE_SOURCE_COUNT&&cachePointPressure(){
      ${historyPolicy(s) === SampleRetention.KeepFirst ? 'return CACHE_NONE;' : `let group=select(1u,0u,core);let replacement=cacheReplacement(sample,cell,group,n);if replacement==CACHE_NONE{return CACHE_NONE;}${usesSharedGI(s) ? `let victim=cachePointHandle(cacheBase(cell)+replacement,true);if victim==0u||pointPoolRecordWord(victim-1u,8u)>=frame.counter+1u{return CACHE_NONE;}` : ''}return group;`}
    }`
        : ''
    }
    if core{if n.x<${s.gBuffer.samples}u{return 0u;}}
    else{if n.y<${r.neighborCapacity}u{return 1u;}}
    if source<CACHE_SOURCE_COUNT&&n.z<${r.graceCapacity}u{return 2u;}
    ${historyPolicy(s) !== SampleRetention.KeepFirst ? `if source>=CACHE_SOURCE_COUNT{let group=select(1u,0u,core);if ${r.primaryLayout.shared && !recordFields.physical ? 'n[group]>0u' : 'cacheReplacement(sample,cell,group,n)!=CACHE_NONE'}{return group;}}` : ''}
    return CACHE_NONE;
    `
    }
  }
  fn cacheGroupForCounts(source:u32,sample:HistorySample,cell:u32,n:vec3u)->u32{return cacheGroupForCountsCore(source,sample,cell,n,cacheCore(sample,cell));}
  fn cacheAdmissionGroup(source:u32,sample:HistorySample,cell:u32)->u32{return cacheGroupForCounts(source,sample,cell,cacheCounts(cell));}
  fn cacheRoom(source:u32,sample:HistorySample,cell:u32)->bool{return cacheAdmissionGroup(source,sample,cell)!=CACHE_NONE;}
  // Retention ordering must not inspect radiance, branch or completion status.
  fn cacheReplacementBefore(a:HistorySample,b:HistorySample,cell:u32,group:u32)->bool{
    return sampleBefore(a,b);
  }
  // Retention compares age/priority, plus geometry for own-footprint ordering.
  // Resolve the record once and leave its radiance/optical payload untouched.
  fn cacheOrderingSample(source:u32,current:bool,geometry:bool)->HistorySample{
    var key:HistorySample;
    ${
      stagger
        ? `// A staggered offer carries a stable handle instead of a retired cell slot.
    if (source&0x80000000u)!=0u{let record=source&0x7fffffffu;${orderingFields((word) => `pointPoolRecordWord(record,${word}u)`)}return key;}`
        : ''
    }
    if source>=CACHE_SOURCE_COUNT{let at=(source-CACHE_SOURCE_COUNT)*${r.recordWords}u;${orderingFields((word) => `rescueInput.fresh[at+${word}u]`)}return key;}
    ${
      r.primaryLayout.shared
        ? `let point=cachePointHandle(source,current);if point==0u{return key;}let record=point-1u;${orderingFields((word) => `pointPoolRecordWord(record,${word}u)`)}`
        : `if source<${P}u{
      if current{let at=primarySparseCurrentAddress(source);${orderingFields((word) => `primarySparseCurrentAt(at,${word}u)`)}}
      else{let at=primarySparsePreviousAddress(source);${orderingFields((word) => `primarySparsePreviousAt(at,${word}u)`)}}
    }else{
      if current{let at=auxSparseCurrentAddress(source-${P}u);${orderingFields((word) => `auxSparseCurrentAt(at,${word}u)`)}}
      else{let at=auxSparsePreviousAddress(source-${P}u);${orderingFields((word) => `auxSparsePreviousAt(at,${word}u)`)}}
    }`
    }
    return key;
  }
  ${
    patches
      ? `
  // Only a witness for the admission decision. The update visits every member.
  fn cachePatchSlot(sample:HistorySample,cell:u32,n:vec3u)->u32{
    let base=cacheBase(cell);
    for(var k=0u;k<n.x+n.y+n.z;k++){
      if patchNeighbor(cacheQuerySample(base+k),sample){return k;}
    }
    return CACHE_NONE;
  }
  // Only a newly visible camera surface can displace an incompatible
  // front anchor. Compatible observations never compete by age or priority.
  fn cacheReplacement(sample:HistorySample,cell:u32,group:u32,n:vec3u)->u32{
    if group!=0u||cell>=viewport.x*viewport.y||!directionalSameView(sample){return CACHE_NONE;}
    for(var k=0u;k<n.x;k++){
      let old=cacheQuerySample(cacheBase(cell)+k);
      if !directionalEligible(old){return k;}
    }
    return CACHE_NONE;
  }
  // Single writer per destination cell. Score the immutable mixture before
  // changing any of its members. A reserved new slot participates as an
  // additional singleton. The returned fraction is written into that slot.
  fn cacheUpdatePatches(cell:u32,count:u32,input:HistorySample,existing:u32,skip:u32)->HistorySample{
    let base=cacheBase(cell);var obs=input;
    let tagged=(input.directionObservations&SPECULAR_UPDATE)!=0u;
    if tagged{obs.directionObservations=1u;}
    let adding=existing==CACHE_NONE;
    if count==0u{return obs;}
    var scores:array<f32,${C}>;
    var nearest=1e30;
    let singleton=log(max(1e-20,select(1.,obs.patchWeight,obs.patchWeight>0.)));
    var peak=select(-1e30,singleton,adding);var contributors=0u;
    for(var k=0u;k<count;k++){
      scores[k]=-1e30;
      if k==skip{continue;}
      let a=cacheQuerySample(base+k);
      if !(tagged&&k==existing)&&!patchNeighbor(a,obs){continue;}
      var score=singleton;
      if count>1u||adding{
        let previous=cacheCurrent(base+k);
        if previous.directionUpdates>0u{
          let likelihood=patchLikelihood(previous,patchChart(previous,obs));
          nearest=min(nearest,likelihood.y);
          score=likelihood.x;
          if !(abs(score)<1e29){continue;}
        }
      }
      scores[k]=score;peak=max(peak,score);contributors++;
    }
    if contributors==0u{return obs;}
    ${
      s.gBuffer.samples >= 2
        ? `
    // Retain both physical anchors. Combine the old sufficient statistics
    // before using one component for an observation outside the mixture.
    // The two core points have the same ownership class and unique writer.
    var reseed=CACHE_NONE;
    let owned=min(count,cacheCounts(cell).x);
    if !adding&&!tagged&&contributors>=2u&&nearest>25.&&peak-singleton<60.&&
       owned>=2u&&cacheCore(obs,cell){
      // Rotate over all pairs without a quadratic sweep on every admission.
      let ticket=frame.counter+cell;
      let left=select(ticket%owned,0u,owned==2u);
      let right=(left+1u+(ticket/owned)%(owned-1u))%owned;
      if scores[left]>-1e29&&scores[right]>-1e29{
      let a=cacheCurrent(base+left);let b=cacheCurrent(base+right);
      if patchCanCoalesce(a,b,obs){
        let combined=patchMerge(a,b);
        let combinedScore=patchLikelihood(combined,obs).x;
        if combined.patchEvidence>a.patchEvidence&&abs(combinedScore)<1e29&&combinedScore-singleton<60.{
          pointPoolWrite(cachePointHandle(base+left,true)-1u,auxSparseEncode(combined));
          scores[left]=combinedScore;
          scores[right]=singleton;reseed=right;
          peak=singleton;
          for(var j=0u;j<count;j++){peak=max(peak,scores[j]);}
        }
      }
      }
    }`
        : ''
    }
    var birthMass=0.;if adding{birthMass=exp(singleton-peak);}
    var sum=birthMass;
    for(var k=0u;k<count;k++){
      scores[k]=exp(scores[k]-peak);sum+=scores[k];
    }
    for(var k=0u;k<count;k++){
      let rho=scores[k]/sum;if !(rho>0.){continue;}
      let handle=cachePointHandle(base+k,true);
      let prev=cacheCurrent(base+k);
      let update=patchFraction(patchChart(prev,obs),rho);
      ${
        s.gBuffer.samples >= 2
          ? `var merged=update;
      if k==reseed{
        merged.position=prev.position;merged.birth=frame.counter+1u;merged.priority=prev.priority;
        // The anchor remains inside its cell, but this is a new component.
        // Invalidate previous residuals, path links and temporal rates.
        merged.anchorStamp=0u;merged.trend=array<f32,16>();
        ${recordFields.gi ? 'merged.gi=prev.gi;merged.gi.updates=1u;merged.gi.lastUpdate=frame.counter+1u;' : ''}
      }else{merged=patchMerge(prev,update);}`
          : 'let merged=patchMerge(prev,update);'
      }
      pointPoolSetReconstructed(handle-1u,false);
      pointPoolWrite(handle-1u,auxSparseEncode(merged));
    }
    return patchFraction(obs,birthMass/sum);
  }
  `
      : `
  fn cacheReplacement(sample:HistorySample,cell:u32,group:u32,n:vec3u)->u32{
    let first=select(n.x,0u,group==0u);let count=n[group];if count==0u{return CACHE_NONE;}let base=cacheBase(cell);var worst=first;
    for(var k=first+1u;k<first+count;k++){if cacheReplacementBefore(cacheOrderingSample(base+worst,true,false),cacheOrderingSample(base+k,true,false),cell,group){worst=k;}}
    return select(CACHE_NONE,worst,cacheReplacementBefore(sample,cacheOrderingSample(base+worst,true,false),cell,group));
  }
  `
  }
  struct CacheAdmission{group:u32,replacement:u32,existingSlot:u32}
  // Each cell has one gather writer. Planning can therefore precede a
  // workgroup allocation barrier without reserving or changing cell quotas.
  fn cachePrepareAdmission(source:u32,cell:u32,sample:HistorySample)->CacheAdmission{
    var n=cacheCounts(cell);let count=n.x+n.y+n.z;
    ${
      recordFields.physical && r.primaryLayout.shared
        ? `
    if (sample.directionObservations&SPECULAR_UPDATE)!=0u{
      for(var k=0u;k<count;k++){
        let slot=cacheBase(cell)+k;let handle=cachePointHandle(slot,true);
        if (sample.directionObservations&0x7fffffffu)!=handle{continue;}
        if specularUpdateMatches(sample,cacheQuerySample(slot),handle){return CacheAdmission(CACHE_NONE,CACHE_NONE,k);}
      }
      return CacheAdmission(CACHE_NONE,CACHE_NONE,CACHE_NONE);
    }
    if source>=CACHE_SOURCE_COUNT{
      let core=cacheCore(sample,cell);
      if cachePointPressure()||select(n.y>=${r.neighborCapacity}u,n.x>=${s.gBuffer.samples}u,core){
        let member=cachePatchSlot(sample,cell,n);
        if member!=CACHE_NONE{return CacheAdmission(CACHE_NONE,CACHE_NONE,member);}
      }
    }
    `
        : ''
    }
    ${
      (usesSharedGI(s) || r.primaryLayout.shared) &&
      !(recordFields.physical && r.primaryLayout.shared)
        ? `for(var k=0u;k<count;k++){let previous=cacheCurrent(cacheBase(cell)+k);if ${r.primaryLayout.shared ? 'cacheExact' : 'giSamePoint'}(sample,previous){
      return CacheAdmission(CACHE_NONE,CACHE_NONE,k);}}`
        : ''
    }
    let group=cacheAdmissionGroup(source,sample,cell);
    if group==CACHE_NONE{return CacheAdmission(CACHE_NONE,CACHE_NONE,CACHE_NONE);}
    let limit=select(select(${r.graceCapacity}u,${r.neighborCapacity}u,group==1u),${s.gBuffer.samples}u,group==0u);
    var replacement=CACHE_NONE;if n[group]>=limit||(source>=CACHE_SOURCE_COUNT&&cachePointPressure()){replacement=cacheReplacement(sample,cell,group,n);if replacement==CACHE_NONE{return CacheAdmission(CACHE_NONE,CACHE_NONE,CACHE_NONE);}}
    return CacheAdmission(group,replacement,CACHE_NONE);
  }
  ${
    transferHandles
      ? `
  // Shared Gaussian migration only transfers existing handles. Fresh offers
  // run in rescueGatherFreshOffers and can additionally merge or replace.
  fn cacheInsertHandle(cell:u32,point:u32,group:u32,counts:vec3u){
    var n=counts;var k=n.x+n.y+n.z;let base=cacheBase(cell);
    var at=k;if group==0u{at=n.x;}else if group==1u{at=n.x+n.y;}
    while k>at{cacheReference(cell,k,cachePointHandle(base+k-1u,true));k--;}
    cacheReference(cell,at,point);n[group]++;cacheSetCounts(cell,n);
  }
  fn cachePlaceHandle(point:u32,cell:u32,sample:HistorySample)->bool{
    let n=cacheCounts(cell);
    let group=cacheRetainedGroup(n,cacheCore(sample,cell));
    if group==CACHE_NONE{return false;}
    cacheInsertHandle(cell,point,group,n);
    return true;
  }
  fn cacheTransferHandle(source:u32,cell:u32)->bool{
    let point=cachePointHandle(source,false);
    if point==0u{return false;}
    return cachePlaceHandle(point,cell,cacheOrderingSample(source,false,true));
  }`
      : ''
  }
  fn cacheAdmitPrepared(source:u32,cell:u32,sample:HistorySample,admission:CacheAdmission,providedPoint:u32)->bool{
    var n=cacheCounts(cell);let count=n.x+n.y+n.z;
    ${
      patches
        ? `
    var reservedPoint=providedPoint;
    var seedPatch=sample;
    if source>=CACHE_SOURCE_COUNT{
      if admission.existingSlot==CACHE_NONE{
        if admission.group==CACHE_NONE{return false;}
        if reservedPoint==CACHE_NONE{reservedPoint=pointPoolAllocate()+1u;}
        if reservedPoint==0u{return false;}
      }else if (sample.directionObservations&SPECULAR_UPDATE)!=0u{
        let slot=cacheBase(cell)+admission.existingSlot;
        if !specularUpdateMatches(sample,cacheQuerySample(slot),cachePointHandle(slot,true)){return false;}
      }
      seedPatch=cacheUpdatePatches(cell,count,sample,admission.existingSlot,admission.replacement);
    }
    `
        : ''
    }
    if admission.existingSlot!=CACHE_NONE{
          ${
            recordFields.directional &&
            !recordFields.gi &&
            !(recordFields.physical && r.primaryLayout.shared)
              ? `if source>=CACHE_SOURCE_COUNT{
        let handle=cachePointHandle(cacheBase(cell)+admission.existingSlot,true);if handle==0u{return false;}
        var previous=cacheCurrent(cacheBase(cell)+admission.existingSlot);let count=previous.directionUpdates;
        if count==0u{previous.contribution=sample.contribution;previous.directionDirect=sample.directionDirect;}
        else${recordFields.physical ? ' if sample.directionUpdates>0u' : ''}{let alpha=1./f32(count+1u);previous.contribution=mix(previous.contribution,sample.contribution,alpha);previous.directionDirect=mix(previous.directionDirect,sample.directionDirect,alpha);}
        ${recordFields.physical ? 'previous.directionObservations+=sample.directionObservations;previous.directionDirect=sample.directionDirect;previous.directionOutgoing=sample.directionOutgoing;previous.directionTransport=sample.directionTransport;previous.directionPDF=sample.directionPDF;if connectionNewer(sample.connection,previous.connection){previous.connection=sample.connection;}' : ''}
        previous.directionUpdates=count+${recordFields.physical ? 'sample.directionUpdates' : '1u'};pointPoolWrite(handle-1u,auxSparseEncode(previous));
        ${recordFields.derivatives ? `if count==0u{for(var k=${recordFields.gradient}u;k<${r.recordWords}u;k++){pointPoolRecordStore(handle-1u,k,0u);}}` : ''}
        pointPoolSetReconstructed(handle-1u,false);return true;
      }`
              : ''
          }
      ${
        r.primaryLayout.shared && !recordFields.physical
          ? `if source>=CACHE_SOURCE_COUNT{let point=cachePointHandle(cacheBase(cell)+admission.existingSlot,true);if point!=0u&&pointPoolReconstructed(point-1u){
      ${usesSharedGI(s) ? `let previous=cacheCurrent(cacheBase(cell)+admission.existingSlot);giPublishObservation((point-1u)|0x80000000u,previous,sample.contribution,sample.directionDirect);` : `for(var c=0u;c<3u;c++){pointPoolRecordStore(point-1u,4u+c,bitcast<u32>(sample.contribution[c]));}${recordFields.derivatives ? `for(var k=${recordFields.gradient}u;k<${r.recordWords}u;k++){pointPoolRecordStore(point-1u,k,0u);}` : ''}pointPoolSetReconstructed(point-1u,false);`}
      return true;}}`
          : ''
      }
      ${!recordFields.physical && usesSharedGI(s) && raySchedulerActive(s) ? `var previous=cacheCurrent(cacheBase(cell)+admission.existingSlot);if previous.gi.lastUpdate==0u&&sample.gi.lastUpdate==0u&&previous.birth==frame.counter+1u&&sample.birth==frame.counter+1u{let total=previous.gi.updates+sample.gi.updates;previous.contribution=previous.contribution*(f32(previous.gi.updates)/f32(total))+sample.contribution*(f32(sample.gi.updates)/f32(total));previous.directionDirect=mix(previous.directionDirect,sample.directionDirect,f32(sample.gi.updates)/f32(total));previous.gi.updates=total;${r.primaryLayout.shared ? `pointPoolWrite(cachePointHandle(cacheBase(cell)+admission.existingSlot,true)-1u,auxSparseEncode(previous));` : 'cacheStore(cell,admission.existingSlot,previous);'}}` : ''}
      return true;
    }
    let group=admission.group;if group==CACHE_NONE{return false;}
    ${r.primaryLayout.shared ? `var point=0u;if source<CACHE_SOURCE_COUNT{point=cachePointHandle(source,false);}else{${patches ? 'point=reservedPoint;pointPoolWrite(point-1u,auxSparseEncode(seedPatch));' : 'point=providedPoint;if point==CACHE_NONE{point=pointPoolAllocate()+1u;}if point==0u{return false;}pointPoolWrite(point-1u,auxSparseEncode(sample));'}pointPoolSetReconstructed(point-1u,false);${compactSources && raySchedulerActive(s) ? 'cacheSetOwnerPacked(cacheMetadata(source,false),(point<<2u)|1u);' : ''}}` : ''}
    if admission.replacement!=CACHE_NONE{${r.primaryLayout.shared ? `let evicted=cachePointHandle(cacheBase(cell)+admission.replacement,true);if evicted!=0u&&evicted!=point{pointPoolUnmark(evicted-1u);}cacheReference(cell,admission.replacement,point);` : 'cacheStore(cell,admission.replacement,sample);'}return true;}
    ${
      transferHandles
        ? 'cacheInsertHandle(cell,point,group,n);return true;'
        : `
    var at=count;if group==0u{at=n.x;}else if group==1u{at=n.x+n.y;}
    let base=cacheBase(cell);var k=count;
    while k>at{${r.primaryLayout.shared ? 'cacheReference(cell,k,cachePointHandle(base+k-1u,true));' : 'cacheStore(cell,k,cacheCurrent(base+k-1u));'}${raySchedulerActive(s) ? '' : 'if cell<CACHE_PRIMARY_CELLS{atomicStore(&rescueInput.inverse[base+k],atomicLoad(&rescueInput.inverse[base+k-1u]));}'}k--;}
    ${r.primaryLayout.shared ? 'cacheReference(cell,at,point);' : 'cacheStore(cell,at,sample);'}${raySchedulerActive(s) ? '' : 'if cell<CACHE_PRIMARY_CELLS{atomicStore(&rescueInput.inverse[base+at],source);}'}
    n[group]++;cacheSetCounts(cell,n);return true;`
    }
  }
  fn cacheAdmit(source:u32,cell:u32,sample:HistorySample)->bool{return cacheAdmitPrepared(source,cell,sample,cachePrepareAdmission(source,cell,sample),CACHE_NONE);}
  @compute @workgroup_size(64) fn rescueRebuildCounts(@builtin(global_invocation_id) id:vec3u){
    let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+${r.cells}u{return;}
    let base=cacheBase(cell);var n=0u;for(var k=0u;k<${C}u;k++){n+=u32(cacheBirth(base+k,false)!=0u);}
    // Only the previous total is consumed; destination groups are reassigned.
    rescueInput.cellCounts[rescueConfig.pad.y*${primaryCells + r.cells}u+cell]=n;
  }
  fn cacheOwnedByAuxiliary(i:u32)->bool{return cacheOwnerState(cacheMetadata(i,false))==1u&&rescueValue(4u+cacheMetadata(i,false))>=CACHE_PRIMARY_CELLS;}
  fn rescueLocal(p:vec3f)->vec3f{let q=(viewInvMatrix*vec4f(p,1)).xyz;return vec3f(q.xy,-q.z);}
  fn rescueNormal(sample:HistorySample)->vec3f{let n=(viewInvMatrix*vec4f(worldNormalForGeometry(Geometry(sample.position,1,sample.faceIdx,sample.objectIdx)),0)).xyz;return vec3f(n.xy,-n.z);}

  ${
    r.nativeLayout
      ? cacheViewProjection(
          r.nativeLayout,
          r.nativeLayout.width,
          r.nativeLayout.height,
          L
        )
      : `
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
  fn cacheLayerChain(plane:u32,xy:vec2u)->u32{
    if plane==0u{return xy.x+xy.y*viewport.x;}
    let row=rescueConfig.planes[plane-1u];return viewport.x*viewport.y+row.y/${L}u+xy.x+xy.y*row.x;
  }
  fn cacheInDomain(sample:HistorySample)->bool{
    let p=cacheCoordinates(sample,0u,false);return p.z>0.&&all(abs(p)<vec3f(3.402823e38))&&all(p.xy>=vec2f(0))&&all(p.xy<viewportf);
  }
  fn cacheCore(sample:HistorySample,cell:u32)->bool{
    let info=cacheInfo(cell);var p=cacheCoordinates(sample,info.x,false);
    // Use the display projection's exact arithmetic for XY group boundaries.
    // Otherwise equivalent projection formulas can disagree by an ULP at an edge.
    if info.x==0u{p=projectHistorySample(sample);}
    p=vec3f(cacheLayerXY(p.xy,info.x,info.w),p.z);
    return all(p.xy>=vec2f(info.yz))&&all(p.xy<vec2f(info.yz)+1.);
  }
  fn cacheGeometry(cell:u32)->vec4f{
    let info=cacheInfo(cell);let pixel=cacheRasterPixel(info);
    if info.x==0u{return readPrimaryGeometryMaps(vec2i(pixel),info.w);}
    return forwardAuxGeometry(info.x-1u,vec2i(pixel),info.w);
  }
  fn cacheIdentity(cell:u32)->vec2u {
    let info=cacheInfo(cell);let pixel=cacheRasterPixel(info);if info.x==0u{return readPrimaryIdentityMaps(vec2i(pixel),info.w).xy;}
    return forwardAuxIdentity(info.x-1u,vec2i(pixel),info.w);
  }
  fn cacheEquation(cell:u32)->vec4f{
    let info=cacheInfo(cell);let g=cacheGeometry(cell);
    if dot(g.xyz,g.xyz)==0.{return vec4f(0);}
    let identity=cacheIdentity(cell);
    let q=(viewInvMatrix*vec4f(g.xyz,0)).xyz;let n=vec3f(q.xy,-q.z);
    let point=rescueLocal((models[identity.y].world*vec4f(faces[identity.x].p0,1)).xyz);
    return vec4f(n,dot(n,point));
  }
  fn cacheComputeDepthInterval(cell:u32)->vec3f{
    let info=cacheInfo(cell);let equation=cacheEquation(cell);
    if dot(equation.xyz,equation.xyz)==0.{return vec3f(0);}
    var range=footprintInterval(info.x,info.yz,CACHE_FOOTPRINT,equation,rescueConfig.bounds,rescueConfig.map.xy,cacheLayerDims(info.x,info.w,rescueConfig.dims.xyz));
    if range.z==0.{return range;}
    // The tangent-plane range must remain conservative at silhouettes. Clipping
    // it at neighboring center-depth midpoints would remove valid parts of a
    // sloped surface (especially immediately behind a foreground edge).
    let center=footprintPoint(info.x,vec2f(info.yz)+.5,equation,rescueConfig.bounds,rescueConfig.map.xy,cacheLayerDims(info.x,info.w,rescueConfig.dims.xyz));
    let depth=footprintDepth(info.x,center.xyz);
    let tolerance=max(rescueConfig.map.z*select(1./center.z,1.,info.x==0u),2e-6*max(1.,abs(depth)));
    range.x-=tolerance;range.y+=tolerance;
    return vec3f(range.xy,select(0.,1.,range.x<=range.y));
  }
  fn cacheDepthInterval(cell:u32)->vec3f{let range=rescueInput.intervals[cell];return vec3f(range,select(0.,1.,range.x<=range.y));}
  fn cacheContains(sample:HistorySample,cell:u32)->bool{
    if sample.objectIdx==MISS_OBJECT{return false;}
    let info=cacheInfo(cell);let projected=cacheCoordinates(sample,info.x,false);let p=vec3f(cacheLayerXY(projected.xy,info.x,info.w),projected.z);if p.z<=0.||!all(abs(p)<vec3f(3.402823e38)){return false;}
    let primary=cacheCoordinates(sample,0u,false);if any(primary.xy<vec2f(0))||any(primary.xy>=viewportf){return false;}
    if info.x>0u{let local=rescueLocal(sample.position);let positive=select(local.x>=0.,local.y>=0.,info.x<3u);if positive!=(info.x%2u==1u){return false;}}
    let delta=p.xy-(vec2f(info.yz)+.5);if !all(delta>=vec2f(-CACHE_FOOTPRINT*.5))||!all(delta<vec2f(CACHE_FOOTPRINT*.5)){return false;}
    let range=cacheDepthInterval(cell);if range.z==0.{return false;}
    let local=rescueLocal(sample.position);let depth=footprintDepth(info.x,local);
    return depth>=range.x&&depth<range.y;
  }
  fn cacheAnchorSample(anchor:CacheAnchor)->HistorySample{var sample:HistorySample;sample.position=bitcast<vec3f>(anchor.point.xyz);sample.objectIdx=select(MISS_OBJECT,0u,anchor.point.w==1u);return sample;}
  fn cacheAnchorFor(cell:u32)->CacheAnchor{
    let info=cacheInfo(cell);if info.x==0u{
      let surface=primaryRasterSurface(cacheRasterPixel(info),info.w);var normal=surface.normal;
      if surface.object!=MISS_OBJECT&&materials[faces[surface.face].materialIdx].doubleSided!=0u&&dot(normal,surface.position-viewMatrix[3].xyz)>0.{normal=-normal;}
      return CacheAnchor(vec4u(bitcast<vec3u>(surface.position),select(1u,2u,surface.object==MISS_OBJECT)),vec4f(normal,0));
    }
    let geometry=cacheGeometry(cell);
    if dot(geometry.xyz,geometry.xyz)<=0.{return CacheAnchor(vec4u(0),vec4f(0));}
    let point=footprintPoint(info.x,vec2f(info.yz)+.5,cacheEquation(cell),rescueConfig.bounds,rescueConfig.map.xy,cacheLayerDims(info.x,info.w,rescueConfig.dims.xyz));
    if point.w==0.{return CacheAnchor(vec4u(0),vec4f(0));}let local=vec3f(point.xy,-point.z);
    let world=(viewMatrix*vec4f(local,1)).xyz;return CacheAnchor(vec4u(bitcast<vec3u>(world),1u),vec4f(geometry.xyz,0));
  }

`
  }
  ${
    compactSources
      ? `fn migrationPeriod()->u32{return max(1u,(rescueConfig.pad.z>>8u)&255u);}
  fn migrationPhase()->u32{return rescueConfig.pad.z>>16u;}
  fn migrationPoint(id:vec3u)->u32{return rescueInvocation(id)*migrationPeriod()+migrationPhase();}
  @compute @workgroup_size(1) fn rescuePrepareMigration(){
    ${compactCoverage ? 'if (frame.padding&1u)!=0u&&frame.motion!=0u{atomicStore(&rescueInput.stats[12],bitcast<u32>(coverageEmptyRadius()));}' : ''}
    let count=min(pointPool.capacity,atomicLoad(&pointPool.highWater));
    let selected=(count+migrationPeriod()-1u-migrationPhase())/migrationPeriod();
    let groups=(selected+63u)/64u;
    rescueInput.transientControl[0]=min(groups,${groups}u);rescueInput.transientControl[1]=(groups+${groups - 1}u)/${groups}u;rescueInput.transientControl[2]=1u;rescueInput.transientControl[3]=count;
  }`
      : ''
  }
  @compute @workgroup_size(64) fn rescueInitialize(@builtin(global_invocation_id) id:vec3u){
    let i=rescueInvocation(id);
    ${compactCoverage ? 'if i==0u{atomicStore(&rescueInput.stats[12],0u);}' : ''}
    ${
      stagger
        ? `// Marks survive pool growth. Current cell references are rebuilt below.
    // State 3 is pending and has no cell quota. State 4 binds virtual source 0
    // directly to this point, even if its original cell was recycled long ago.
    var owner=0u;
    if i>0u&&i<=pointPool.capacity{
      let p=i-1u;
      if (rescueConfig.pad.z>>8u)!=0u&&pointPoolReferenced(p){
        owner=select(3u,4u,p%migrationPeriod()==migrationPhase());
      }
      if owner!=3u{pointPoolUnmark(p);}
      ${linearClassification || compactCoverage ? '' : 'pointPoolInvalidateClassification(p);'}
    }`
        : r.primaryLayout.shared
          ? `pointPoolClearReference(i);${linearClassification || compactCoverage ? '' : 'pointPoolInvalidateClassification(i);'}`
          : ''
    }
    // Scheduled fresh payloads/owners are cleared immediately before each batch.
    if i<${initializeRetainedOnly ? '1u+rescueInput.metadata.x+rescueInput.metadata.y' : 'rescueInput.metadata.z'}{cacheSetOwnerPacked(i,${stagger ? 'owner' : '0u'});${linearClassification ? '' : 'rescueSetValue(4u+i,CACHE_NONE);'}}
    ${initializeRetainedOnly ? '' : `if i<${r.freshSlots}u{rescueInput.fresh[i*${r.recordWords}u+8u]=0u;}`}
    if i<CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS{
      if frame.counter==0u||frame.motion!=0u||rescueConfig.pad.x!=0u||(rescueConfig.pad.z&1u)!=0u{let range=cacheComputeDepthInterval(i);rescueInput.intervals[i]=select(vec2f(1,0),range.xy,range.z>0.);}
      rescueInput.cellCounts[(1u-rescueConfig.pad.y)*${primaryCells + r.cells}u+i]=0u;
    }
    ${initializeRetainedOnly ? '' : `if i<${r.inverseSlots}u{atomicStore(&rescueInput.inverse[i],CACHE_NONE);}`}
  }
  var<workgroup> cacheAllocationPrefix:array<vec2u,64>;
  var<workgroup> cacheAllocationBase:vec2u;
  // Predict occupied cells from immutable previous counts. Reserve entire
  // workgroup batches so static frames do not serialize one global atomic per
  // deep cell. Unexpected destinations still allocate lazily during migration.
  @compute @workgroup_size(64) fn rescueAllocateCells(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_id) local:vec3u){
    let cell=rescueInvocation(id);var selected=vec2u(0);
    if cell<CACHE_PRIMARY_CELLS+${r.cells}u&&frame.counter>0u{
      if cachePreviousCount(cell)>0u&&cacheInfo(cell).w>0u{selected=select(vec2u(0,1),vec2u(1,0),cell<CACHE_PRIMARY_CELLS);}
    }
    cacheAllocationPrefix[local.x]=selected;workgroupBarrier();
    for(var offset=1u;offset<64u;offset*=2u){
      var before=vec2u(0);if local.x>=offset{before=cacheAllocationPrefix[local.x-offset];}
      workgroupBarrier();cacheAllocationPrefix[local.x]+=before;workgroupBarrier();
    }
    if local.x==0u{let total=cacheAllocationPrefix[63];cacheAllocationBase=vec2u(primarySparseReserve(total.x),auxSparseReserve(total.y));}
    workgroupBarrier();let handle=cacheAllocationBase+cacheAllocationPrefix[local.x];
    if selected.x!=0u{primarySparsePublish(cell,handle.x);}
    if selected.y!=0u{auxSparsePublish(cell-CACHE_PRIMARY_CELLS,handle.y);}
  }
  // Keep first reserves previous occupants before movers compete for vacancies.
  // One invocation owns a destination cell and moves its point references.
  @compute @workgroup_size(64) fn rescueCopyStatic(@builtin(global_invocation_id) id:vec3u){
    let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+${r.cells}u||frame.counter==0u{return;}
    let unchanged=frame.motion==0u&&rescueConfig.pad.x==0u;
    ${historyPolicy(s) === SampleRetention.KeepFirst || compactSources ? '' : 'if !unchanged{return;}'}

    let base=cacheBase(cell);
    ${
      r.primaryLayout.shared
        ? `// A rebuilt scratch epoch recovered only the previous total count.
    // Re-admit those references once to recover own/neighbor/grace groups;
    // copying that total as a packed count would turn every record into own.
    if unchanged&&(rescueConfig.pad.z&1u)==0u{
      let packed=rescueInput.cellCounts[rescueConfig.pad.y*${primaryCells + r.cells}u+cell];
      rescueInput.cellCounts[(1u-rescueConfig.pad.y)*${primaryCells + r.cells}u+cell]=packed;
      for(var k=0u;k<cachePreviousCount(cell);k++){let source=base+k;let point=cachePointHandle(source,false);if point==0u{continue;}cacheLinkReference(cell,k,point);${linearClassification ? '' : 'rescueSetValue(4u+point,cell);'}cacheSetOwnerState(point,1u);}
      return;
    }`
        : ''
    }
    for(var k=0u;k<cachePreviousCount(cell);k++){
      let source=base+k;${r.primaryLayout.shared ? 'cacheBindPoint(source,false);if cacheBoundPoint==0u{continue;}' : ''}
      ${compactCoverage ? 'if (frame.padding&10u)!=0u&&!coveragePrepareRelight(cacheBoundPoint){continue;}' : ''}
      ${stagger ? 'if (rescueConfig.pad.z>>8u)==0u{cacheSetOwnerPacked(cacheBoundPoint,(source+1u)<<2u);}' : compactSources ? 'cacheSetOwnerPacked(cacheBoundPoint,(source+1u)<<2u);' : ''}
      ${historyPolicy(s) !== SampleRetention.KeepFirst && compactSources ? 'if !unchanged{continue;}' : ''}
      ${
        transferHandles && s.camera.circleOfConfusion === 0
          ? `// Retained points have already merged any pending updates. Keep the
      // finite-RGB test, but avoid loading the covariance and running fresh admission.
      var sample=cacheOrderingSample(source,false,true);
      let p=cacheBoundPoint-1u;
      sample.contribution=bitcast<vec3f>(vec3u(pointPoolRecordWord(p,4u),pointPoolRecordWord(p,5u),pointPoolRecordWord(p,6u)));
      if !rescueValid(sample)||!cacheContains(sample,cell){continue;}
      if cachePlaceHandle(cacheBoundPoint,cell,sample){
        rescueSetValue(4u+cacheBoundPoint,cell);cacheSetOwnerState(cacheBoundPoint,1u);
      }`
          : `let sample=rescueSource(source);
      if !rescueValid(sample)||!cacheContains(sample,cell){continue;}
      if cacheAdmit(source,cell,sample){rescueSetValue(4u+cacheMetadata(source,false),cell);cacheSetOwnerState(cacheMetadata(source,false),1u);}`
      }
    }
  }

  // Each source computes one canonical winner from a frozen cache state. There
  // is no racing min/claim operation. Gathering only writes that winner's cell;
  // the next round sees committed capacities and can choose another free cell.
  fn cacheAnchorFindsSource(source:u32,cell:u32,anchor:CacheAnchor)->bool {
    if anchor.point.w==0u{return false;}
    let sample=cacheAnchorSample(anchor);cacheDestination=cell;
    let oldCell=select(CACHE_PRIMARY_CELLS+(source-${P}u)/${C}u,source/SAMPLE_CAPACITY,source<${P}u);
    let old=cacheInfo(oldCell);let bounds=cacheLayerBounds(cacheFootprintBounds(sample,anchor.normal.xyz,old.x,false),old.x,old.w);
    return all(vec2i(old.yz)>=bounds.xy)&&all(vec2i(old.yz)<=bounds.zw);
  }
  fn cacheCellFindsSource(source:u32,cell:u32,anchor:CacheAnchor)->bool {
    if source>=CACHE_SOURCE_COUNT{return true;}
    if cacheAnchorFindsSource(source,cell,anchor){return true;}
    // Mirror the retained-fragment hint used by the destination gather. A
    // preferred owner is useless if neither of its queries can visit the source.
    let base=cacheBase(cell);
    for(var k=0u;k<cachePreviousCount(cell);k++){
      if cacheBirth(base+k,false)==0u{continue;}
      let s=rescueSource(base+k);
      let a=CacheAnchor(vec4u(bitcast<vec3u>(s.position),select(1u,2u,s.objectIdx==MISS_OBJECT)),vec4f(0));
      return cacheAnchorFindsSource(source,cell,a);
    }
    return false;
  }
  ${
    !r.independentOwners
      ? `// Nominal slots belong to observations in this layer's exact cell footprint.
  // An unambiguous eligible home needs no tangent-anchor score or normal read.
  // Overlapping depth intervals retain the original general owner search.
  fn cacheUniquePrimaryHome(sample:HistorySample)->u32{
    let projected=projectHistorySample(sample);
    if projected.z<=0.||!all(abs(projected)<vec3f(3.402823e38))||any(projected.xy<vec2f(0))||any(projected.xy>=viewportf){return CACHE_NONE;}
    var home=CACHE_NONE;
    ${
      r.nativeLayout
        ? `let local=rescueLocal(sample.position);if cacheViewOwner(local,rescueConfig.bounds.xy)!=0u{return CACHE_NONE;}
    let config=cachePlaneConfig(0u,false);let p=cacheCoordinatesLocal(local,0u,config);
    if p.z<=0.||!all(abs(p)<vec3f(3.402823e38))||!cachePlaneAcceptsLocal(0u,local,config){return CACHE_NONE;}
    let projectedDepth=footprintDepth(0u,local);`
        : ''
    }
    for(var depth=0u;depth<${L}u;depth++){
      let layerXY=cacheLayerXY(projected.xy,0u,depth);let cell=cacheCell(0u,vec2u(floor(layerXY)),depth);let n=cacheCounts(cell);if n.x>=${s.gBuffer.samples}u{continue;}
      if !${r.nativeLayout ? 'cacheContainsCellProjection(cell,vec2u(floor(layerXY)),cacheLayerXY(p.xy,0u,depth),projectedDepth)' : 'cacheContains(sample,cell)'}{continue;}
      if home!=CACHE_NONE{return CACHE_NONE;}home=cell;
    }
    return home;
  }
  `
      : ''
  }
  fn cacheAnchorOwnerScore(sample:HistorySample,normal:vec3f,anchor:CacheAnchor,grid:f32,scale:f32)->f32{
    if anchor.point.w!=1u{return 4.+grid*.01;}
    let delta=sample.position-bitcast<vec3f>(anchor.point.xyz);
    return dot(delta,delta)/max(scale*scale,1e-12)+(1.-abs(dot(normal,anchor.normal.xyz)))+grid*.01;
  }
  fn cacheChooseOwner(source:u32)->u32 {
    let sample=rescueSource(source);if !rescueValid(sample)||!cacheInDomain(sample){return CACHE_NONE;}
    let pressure=source>=CACHE_SOURCE_COUNT&&cachePointPressure();
    ${!r.independentOwners ? `if !pressure&&${import.meta.env.DEV ? 'cachePrimaryHome' : 'true'}{let home=cacheUniquePrimaryHome(sample);if home!=CACHE_NONE{return home;}}` : ''}
    let normal=worldNormalForGeometry(Geometry(sample.position,1,sample.faceIdx,sample.objectIdx));
    var best=CACHE_NONE;var bestScore=3.402823e38;var bestVacancy=false;
    ${r.nativeLayout ? 'let camera=rescueLocal(sample.position);let view=cacheViewOwner(camera,rescueConfig.bounds.xy);let local=cacheViewPoint(camera,view);' : ''}
    ${directOffers ? `let cameraNormal0=(viewInvMatrix*vec4f(normal,0)).xyz;let cameraNormal=vec3f(cameraNormal0.xy,-cameraNormal0.z);let localNormal=${r.nativeLayout ? 'cacheViewPoint(cameraNormal,view)' : 'cameraNormal'};` : ''}
    for(var plane=0u;plane<${r.nativeLayout ? r.nativeLayout.planes.length + 1 : 5}u;plane++){
      ${r.nativeLayout ? 'if !cachePlaneAcceptsView(plane,view){continue;}let pc=cachePlaneConfig(plane,false);if !cachePlaneAcceptsLocal(plane,local,pc){continue;}let projected=cacheCoordinatesLocal(local,plane,pc);let projectedDepth=footprintDepth(cacheKind(plane),local);' : 'let projected=cacheCoordinates(sample,plane,false);'}
      if projected.z<=0.||!all(abs(projected)<vec3f(3.402823e38)){continue;}
      ${
        r.nativeLayout
          ? 'let kind=cacheKind(plane);let z=local.z;let dx=2.*z*pc.bounds.x/f32(pc.dims.x);let dy=2.*z*pc.bounds.y/f32(pc.dims.y);let dz=(pc.map.x+z)*pc.map.y/f32(pc.dims.z);let scale=select(select(max(dy,dz),max(dx,dz),kind<3u),max(dx,dy),kind==0u);let baseCoreProjection=select(projected.xy,projectHistorySample(sample).xy,plane==0u);'
          : `let z=rescueLocal(sample.position).z;let dx=2.*z*rescueConfig.bounds.x/f32(viewport.x);let dy=2.*z*rescueConfig.bounds.y/f32(viewport.y);let dz=(rescueConfig.map.x+z)*rescueConfig.map.y/f32(rescueConfig.dims.z);let scale=select(select(max(dy,dz),max(dx,dz),plane<3u),max(dx,dy),plane==0u);${directOffers ? 'let kind=plane;let projectedDepth=footprintDepth(plane,rescueLocal(sample.position));' : ''}`
      }
      for(var depth=0u;depth<${r.nativeLayout ? 'cachePlaneLayers(plane)' : `${L}u`};depth++){
        let size=cacheLayerSize(plane,depth);let p=vec3f(cacheLayerXY(projected.xy,plane,depth),projected.z);
        ${r.nativeLayout ? 'let coreProjection=cacheLayerXY(baseCoreProjection,plane,depth);' : ''}
        let lo=max(vec2i(0),vec2i(floor(p.xy-.5-CACHE_FOOTPRINT*.5))+vec2i(1));let hi=min(vec2i(size)-vec2i(1),vec2i(floor(p.xy-.5+CACHE_FOOTPRINT*.5)));
        for(var y=lo.y;y<=hi.y;y++){for(var x=lo.x;x<=hi.x;x++){
        let cell=cacheCell(plane,vec2u(vec2i(x,y)),depth);if !${r.nativeLayout ? 'cacheContainsCellProjection(cell,vec2u(vec2i(x,y)),p.xy,projectedDepth)' : 'cacheContains(sample,cell)'}{continue;}
        ${r.nativeLayout ? 'let core=all(coreProjection>=vec2f(f32(x),f32(y)))&&all(coreProjection<vec2f(f32(x),f32(y))+1.);' : ''}
        ${r.independentOwners ? 'let packed=rescueInput.roundCounts[cell];let selectionCounts=vec3u(packed&255u,(packed>>8u)&255u,(packed>>16u)&255u);' : 'let selectionCounts=cacheCounts(cell);'}
        let admission=${r.nativeLayout ? 'cacheGroupForCountsCore(source,sample,cell,selectionCounts,core)' : 'cacheGroupForCounts(source,sample,cell,selectionCounts)'};if admission==CACHE_NONE{continue;}
        // Prefer adding a record to any available group over replacing a
        // record in a geometrically attractive but already populated plane.
        let groupLimit=select(select(${r.graceCapacity}u,${r.neighborCapacity}u,admission==1u),${s.gBuffer.samples}u,admission==0u);
        let vacancy=selectionCounts[admission]<groupLimit&&!pressure;
        ${patches ? 'if source>=CACHE_SOURCE_COUNT&&plane==0u&&admission==0u&&!vacancy&&cachePatchSlot(sample,cell,selectionCounts)!=CACHE_NONE{return cell;}' : ''}
        let grid=dot(p.xy-(vec2f(f32(x),f32(y))+.5),p.xy-(vec2f(f32(x),f32(y))+.5));
        ${
          directOffers
            ? `var score=0.;if ${import.meta.env.DEV ? 'cacheAnchorScores' : 'false'}{score=cacheAnchorOwnerScore(sample,normal,cacheAnchorFor(cell),grid,scale);}else{
          // Admission already established the exact footprint and depth range.
          // Rank its support without reconstructing another tangent anchor.
          let range=cacheDepthInterval(cell).xy;let center=range.x*.5+range.y*.5;
          let relative=(projectedDepth-center)/max(range.y-range.x,1e-12);
          score=grid+relative*relative;
          if kind>0u{score+=1.-abs(select(localNormal.x,localNormal.y,kind<3u));}
        }`
            : 'let a=cacheAnchorFor(cell);var score=cacheAnchorOwnerScore(sample,normal,a,grid,scale);'
        }
        if !${r.nativeLayout ? 'core' : 'cacheCore(sample,cell)'}{score+=8.;}
        if admission==2u{score+=16.;}
        if (best==CACHE_NONE||(vacancy&&!bestVacancy)||(vacancy==bestVacancy&&(score<bestScore||(score==bestScore&&cell<best))))&&${directOffers ? 'true' : 'cacheCellFindsSource(source,cell,a)'}{best=cell;bestScore=score;bestVacancy=vacancy;}
      }}}
      // Rescue cells are used only after the viewport cells have no vacancy.
      // Otherwise front-facing movers needlessly crowd grazing-surface storage.
      ${directOffers ? 'if plane==0u&&best!=CACHE_NONE&&bestVacancy{return best;}' : ''}
    }
    return best;
  }

  fn rescueSelectOne(source:u32){if source>=CACHE_INPUT_COUNT||cacheOwnerState(cacheMetadata(source,false))!=0u{return;}rescueSetValue(4u+cacheMetadata(source,false),CACHE_NONE);if (frame.counter>0u||source>=CACHE_SOURCE_COUNT)&&cacheBirth(source,false)!=0u{let cell=cacheChooseOwner(source);rescueSetValue(4u+cacheMetadata(source,false),cell);${directOffers ? 'if cell!=CACHE_NONE{atomicAdd(&rescueInput.offerCounts[cell],1u);}else{cacheSetOwnerState(cacheMetadata(source,false),2u);}' : ''}}}
  @compute @workgroup_size(64) fn rescueSelectOwners(@builtin(global_invocation_id) id:vec3u){
    ${
      compactSources
        ? `let point=migrationPoint(id);if point>=rescueInput.transientControl[3]{return;}
    let packed=cacheOwnerPacked(point+1u);if packed==0u||(packed&3u)!=0u{return;}
    cacheBoundSource=(packed>>2u)-1u;cacheBoundPoint=point+1u;cacheBoundCurrent=false;rescueSelectOne(cacheBoundSource);`
        : `let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS{return;}
    let count=cachePreviousCount(cell);let base=cacheBase(cell);
    for(var k=0u;k<count;k++){let source=base+k;${r.primaryLayout.shared ? 'cacheBindPoint(source,false);if cacheBoundPoint==0u{continue;}' : ''}rescueSelectOne(source);}`
    }
  }
  @compute @workgroup_size(64) fn rescueSelectFresh(@builtin(global_invocation_id) id:vec3u){let source=CACHE_SOURCE_COUNT+rescueInvocation(id);if source>=CACHE_INPUT_COUNT||cacheOwnerState(cacheMetadata(source,false))!=0u||cacheBirth(source,false)==0u{return;}cacheRefreshPointPressure();${
    r.primaryLayout.shared
      ? `let sample=rescueSource(source);var found=CACHE_NONE;
      ${
        usesSharedGI(s) && raySchedulerActive(s)
          ? `// Tracing and the first admission search see the same immutable index.
      // Consume the hint: a previous round may admit an exact duplicate.
      if !cacheConsumeFreshExactMiss(cacheMetadata(source,false)){found=cacheFindExact(sample);}`
          : 'found=cacheFindExact(sample);'
      }if found!=CACHE_NONE{
      ${recordFields.physical ? `let cell=select(CACHE_PRIMARY_CELLS+(found-${P}u)/${C}u,found/${C}u,found<${P}u);rescueSetValue(4u+cacheMetadata(source,false),cell);atomicAdd(&rescueInput.offerCounts[cell],1u);return;` : usesSharedGI(s) ? `let old=cacheCurrent(found);if old.gi.lastUpdate!=0u{let point=cachePointHandle(found,true)-1u;giPublishObservation(point|0x80000000u,old,sample.contribution,sample.directionDirect);}else{let point=cachePointHandle(found,true)-1u;giPublishObservation(point|0x80000000u,old,sample.contribution,sample.directionDirect); }` : `let point=cachePointHandle(found,true)-1u;if pointPoolReconstructed(point){for(var c=0u;c<3u;c++){pointPoolRecordStore(point,4u+c,bitcast<u32>(sample.contribution[c]));}${recordFields.derivatives ? `for(var k=${recordFields.gradient}u;k<${r.recordWords}u;k++){pointPoolRecordStore(point,k,0u);}` : ''}pointPoolSetReconstructed(point,false);}`}
      cacheSetOwnerState(cacheMetadata(source,false),1u);return;}
    `
      : ''
  }${recordFields.physical ? 'if (rescueSource(source).directionObservations&SPECULAR_UPDATE)!=0u{cacheSetOwnerState(cacheMetadata(source,false),2u);return;}' : ''}let cell=cacheChooseOwner(source);rescueSetValue(4u+cacheMetadata(source,false),cell);if cell!=CACHE_NONE{atomicAdd(&rescueInput.offerCounts[cell],1u);}${historyPolicy(s) === SampleRetention.KeepFirst ? 'else{cacheSetOwnerState(cacheMetadata(source,false),2u);}' : ''}}
  ${r.independentOwners ? `@compute @workgroup_size(64) fn rescueSnapshotCounts(@builtin(global_invocation_id) id:vec3u){let cell=rescueInvocation(id);if cell<CACHE_PRIMARY_CELLS+${r.cells}u{rescueInput.roundCounts[cell]=rescueInput.cellCounts[(1u-rescueConfig.pad.y)*${primaryCells + r.cells}u+cell];}}` : ''}

  // Bounded per-cell offers index assigned sources, not orphan payloads. Shared
  // candidate IDs are atomic; only the destination cell writes its payload.
  // Overflowing offers try remaining vacancies in the next placement round.
  fn cacheOfferBefore(a:u32,b:u32,cell:u32)->bool{
    let x=cacheOrderingSample(a,false,true);let y=cacheOrderingSample(b,false,true);let xc=cacheCore(x,cell);let yc=cacheCore(y,cell);if xc!=yc{return xc;}
    ${recordFields.physical ? 'let xu=(x.directionObservations&SPECULAR_UPDATE)!=0u;let yu=(y.directionObservations&SPECULAR_UPDATE)!=0u;if xu!=yu{return xu;}' : ''}
    let ab=sampleBefore(x,y);let ba=sampleBefore(y,x);if ab!=ba{return ab;}return a<b;
  }

  fn cacheOfferBase(cell:u32,ensure:bool)->u32{
    if cell<CACHE_PRIMARY_CELLS{
      let info=primarySparseCell(cell);if info.w!=0u{return info.x*${C}u;}
      var record=CACHE_NONE;
      if ensure{record=primarySparseEnsureCell(cell);}else{let handle=atomicLoad(&currentHistory.allocation[${r.primaryLayout.directory}u+info.x]);if handle!=0u&&handle!=CACHE_NONE{record=${r.primaryLayout.dense}u+handle-1u;}}
      if record==CACHE_NONE{return CACHE_NONE;}return record*${C}u;
    }
    let local=cell-CACHE_PRIMARY_CELLS;let info=auxSparseCell(local);if info.w!=0u{return rescueInput.metadata.w+info.x*${C}u;}
    var record=CACHE_NONE;
    if ensure{record=auxSparseEnsureCell(local);}else{let handle=atomicLoad(&rescueCurrent.allocation[${r.sparseLayout.directory}u+info.x]);if handle!=0u&&handle!=CACHE_NONE{record=${r.sparseLayout.dense}u+handle-1u;}}
    if record==CACHE_NONE{return CACHE_NONE;}return rescueInput.metadata.w+record*${C}u;
  }
  fn cacheOfferSource(source:u32,cell:u32){
    let base=cacheOfferBase(cell,false);if base==CACHE_NONE{return;}
    let available=${keepFirstVacanciesOnly ? 'cacheStorageLimit(cell)-cacheCount(cell)' : 'cacheStorageLimit(cell)'};
    // Sorting source indices atomically makes contested admission independent
    // of workgroup scheduling. Zero denotes an empty slot; IDs are one-based.
    ${
      keepFirstVacanciesOnly
        ? `
    let sample=rescueSource(source);var candidate=(source+1u)|select(0u,0x80000000u,cacheCore(sample,cell))|select(0u,0x40000000u,source<CACHE_SOURCE_COUNT);
    for(var k=0u;k<available;k++){
      let old=atomicMax(&rescueInput.transient[rescueOfferIndex(base+k)],candidate);if old==0u{return;}candidate=min(candidate,old);
    }`
        : `
    var candidate=source+1u;
    ${stagger ? 'if (rescueConfig.pad.z>>8u)!=0u&&source<CACHE_SOURCE_COUNT{candidate=0x80000000u|cacheBoundPoint;}' : ''}
    for(var k=0u;k<available;k++){
      var old=atomicLoad(&rescueInput.transient[rescueOfferIndex(base+k)]);
      loop{if old!=0u&&!cacheOfferBefore(candidate-1u,old-1u,cell){break;}
        let result=atomicCompareExchangeWeak(&rescueInput.transient[rescueOfferIndex(base+k)],old,candidate);
        if result.exchanged{candidate=old;break;}old=result.old_value;
      }if candidate==0u{return;}
    }`
    }
  }

  // One writer reserves each occupied offer bucket. Source scatter never races
  // to allocate a deep-cell handle, keeping reservation pressure population bounded.
  @compute @workgroup_size(64) fn rescueAllocateOffers(@builtin(global_invocation_id) id:vec3u){let cell=rescueInvocation(id);if cell<CACHE_PRIMARY_CELLS+${r.cells}u&&atomicLoad(&rescueInput.offerCounts[cell])>0u{_=cacheOfferBase(cell,true);}}
  fn rescueScatterOne(source:u32){if source>=CACHE_INPUT_COUNT||cacheOwnerState(cacheMetadata(source,false))!=0u||cacheBirth(source,false)==0u{return;}let cell=rescueValue(4u+cacheMetadata(source,false));if cell!=CACHE_NONE{cacheOfferSource(source,cell);}}
  @compute @workgroup_size(64) fn rescueScatterOffers(@builtin(global_invocation_id) id:vec3u){
    ${
      compactSources
        ? `let point=migrationPoint(id);if point>=rescueInput.transientControl[3]{return;}
    let packed=cacheOwnerPacked(point+1u);if packed==0u||(packed&3u)!=0u{return;}
    cacheBoundSource=(packed>>2u)-1u;cacheBoundPoint=point+1u;cacheBoundCurrent=false;rescueScatterOne(cacheBoundSource);`
        : `let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS{return;}
    let count=cachePreviousCount(cell);let base=cacheBase(cell);
    for(var k=0u;k<count;k++){let source=base+k;${r.primaryLayout.shared ? 'cacheBindPoint(source,false);if cacheBoundPoint==0u{continue;}' : ''}rescueScatterOne(source);}`
    }
  }
  @compute @workgroup_size(64) fn rescueScatterFreshOffers(@builtin(global_invocation_id) id:vec3u){rescueScatterOne(CACHE_SOURCE_COUNT+rescueInvocation(id));}
  @compute @workgroup_size(64) fn rescueGatherOffers(@builtin(global_invocation_id) id:vec3u){
    let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+${r.cells}u{return;}

    let offered=atomicLoad(&rescueInput.offerCounts[cell]);if offered==0u{return;}
    let n=min(${keepFirstVacanciesOnly ? 'cacheStorageLimit(cell)-cacheCount(cell)' : 'cacheStorageLimit(cell)'},offered);
    if n==0u{atomicStore(&rescueInput.offerCounts[cell],0u);return;}
    let base=cacheOfferBase(cell,false);if base==CACHE_NONE{return;}
    for(var k=0u;k<n;k++){
      let token=atomicLoad(&rescueInput.transient[rescueOfferIndex(base+k)]);
      if token==0u{continue;}
      var source=(token&0x3fffffffu)-1u;
      ${stagger ? 'if (token&0x80000000u)!=0u{cacheBoundSource=0u;cacheBoundPoint=source+1u;cacheBoundCurrent=false;source=0u;}' : ''}
      atomicStore(&rescueInput.transient[rescueOfferIndex(base+k)],0u);
      if ${transferHandles ? 'cacheTransferHandle(source,cell)' : 'cacheAdmit(source,cell,rescueSource(source))'}{cacheSetOwnerState(cacheMetadata(source,false),1u);}
    }
    atomicStore(&rescueInput.offerCounts[cell],0u);
  }
  ${
    r.primaryLayout.shared
      ? `
  var<workgroup> cacheFreshRanks:array<u32,64>;
  var<workgroup> cacheFreshReservation:vec4u;
  var<workgroup> cacheFreshIterations:u32;
  @compute @workgroup_size(64) fn rescueGatherFreshOffers(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_id) local:vec3u){
    let cell=rescueInvocation(id);let eligible=cell<CACHE_PRIMARY_CELLS+${r.cells}u;
    var n=0u;var base=CACHE_NONE;
    if eligible{
      let offered=atomicLoad(&rescueInput.offerCounts[cell]);
      n=min(${keepFirstVacanciesOnly ? 'cacheStorageLimit(cell)-cacheCount(cell)' : 'cacheStorageLimit(cell)'},offered);
      if n>0u{base=cacheOfferBase(cell,false);if base==CACHE_NONE{n=0u;}}
      if offered>0u&&n==0u{atomicStore(&rescueInput.offerCounts[cell],0u);}
    }
    cacheFreshRanks[local.x]=n;workgroupBarrier();
    if local.x==0u{
      var maximum=0u;for(var lane=0u;lane<64u;lane++){maximum=max(maximum,cacheFreshRanks[lane]);}
      cacheFreshIterations=maximum;
    }
    let iterations=workgroupUniformLoad(&cacheFreshIterations);if iterations==0u{return;}
    // All lanes participate, including empty and out-of-range cells. Each
    // iteration applies one offer per cell, preserving its existing order.
    for(var k=0u;k<iterations;k++){
      var source=CACHE_NONE;var sample:HistorySample;var admission=CacheAdmission(CACHE_NONE,CACHE_NONE,CACHE_NONE);
      if k<n{
        cacheRefreshPointPressure();
        source=(atomicLoad(&rescueInput.transient[rescueOfferIndex(base+k)])&0x3fffffffu)-1u;
        atomicStore(&rescueInput.transient[rescueOfferIndex(base+k)],0u);
        sample=rescueSource(source);admission=cachePrepareAdmission(source,cell,sample);
      }
      var point=0u;
      if source>=CACHE_SOURCE_COUNT&&admission.group!=CACHE_NONE&&admission.replacement!=CACHE_NONE{
        let victim=cachePointHandle(cacheBase(cell)+admission.replacement,true);
        if victim!=0u${usesSharedGI(s) ? `&&pointPoolRecordWord(victim-1u,8u)<frame.counter+1u` : ''}{point=victim;}
      }
      // The cell owns its victim exclusively after tracing. Reuse that handle
      // rather than allocating a second point just to retire the first one.
      // GI points born this frame keep their IDs until seed commits finish.
      let needsPoint=source>=CACHE_SOURCE_COUNT&&admission.group!=CACHE_NONE&&admission.existingSlot==CACHE_NONE&&point==0u;
      cacheFreshRanks[local.x]=u32(needsPoint);workgroupBarrier();
      if local.x==0u{
        var total=0u;for(var lane=0u;lane<64u;lane++){let need=cacheFreshRanks[lane];cacheFreshRanks[lane]=total;total+=need;}
        cacheFreshReservation=vec4u(0);if total>0u{cacheFreshReservation=pointPoolTryReserve(total);}
      }
      workgroupBarrier();
      if needsPoint&&cacheFreshRanks[local.x]<cacheFreshReservation.w{point=pointPoolReserved(cacheFreshReservation.xyz,cacheFreshRanks[local.x])+1u;}

      if k<n&&cacheAdmitPrepared(source,cell,sample,admission,point){cacheSetOwnerState(cacheMetadata(source,false),1u);}
      workgroupBarrier();
    }
    if n>0u{atomicStore(&rescueInput.offerCounts[cell],0u);}
  }
`
      : ''
  }
  var<private> cacheDestination:u32;
  var<private> cacheIds:array<u32,${C}>;
  var<private> cacheSelected:u32;
  ${presentationOnly ? 'const cacheDisplay=true;' : 'var<private> cacheDisplay:bool;'}
  var<private> cacheDisplayPixel:vec2u;
  var<private> cacheDisplayLayer:u32;
  var<private> cacheExpected:u32;
  var<private> cacheRepresentative:u32;
  var<private> cacheSum:vec3f;
  ${
    recordFields.physical
      ? `var<private> cacheDirectSum:vec3f;var<private> cacheDirectWeight:f32;var<private> cacheObservationWeight:f32;
`
      : ''
  }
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
  ${
    r.nativeLayout
      ? cacheViewBounds
      : `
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
    let size=vec2f(cacheLayerSize(info.x,info.w));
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
`
  }
  fn cacheNeighborHint(i:u32)->CacheAnchor{
    let offsets=array<vec2i,8>(vec2i(-1,-1),vec2i(0,-1),vec2i(1,-1),vec2i(-1,0),vec2i(1,0),vec2i(-1,1),vec2i(0,1),vec2i(1,1));
    let pixel=vec2i(cacheDisplayPixel)+offsets[i];if any(pixel<vec2i(0))||any(pixel>=vec2i(viewport)){return CacheAnchor(vec4u(0),vec4f(0));}
    let surface=primaryRasterSurface(vec2u(pixel),cacheDisplayLayer);return CacheAnchor(vec4u(bitcast<vec3u>(surface.position),select(1u,2u,surface.object==MISS_OBJECT)),vec4f(surface.normal,0));
  }
  fn cacheSourceBefore(a:u32,b:u32)->bool{
    let x=rescueSource(a);let y=rescueSource(b);
    let xc=cacheCore(x,cacheDestination);let yc=cacheCore(y,cacheDestination);if xc!=yc{return xc;}
    ${historyPolicy(s) === SampleRetention.UniformReservoir ? 'let px=samplePriority(x);let py=samplePriority(y);if px!=py{return px<py;}' : ''}
    if x.birth!=y.birth{return sampleBefore(x,y);}if x.objectIdx!=y.objectIdx{return x.objectIdx<y.objectIdx;}if x.faceIdx!=y.faceIdx{return x.faceIdx<y.faceIdx;}
    if x.position.x!=y.position.x{return x.position.x<y.position.x;}if x.position.y!=y.position.y{return x.position.y<y.position.y;}if x.position.z!=y.position.z{return x.position.z<y.position.z;}return a<b;
  }
  fn cacheVisit(source:u32,current:bool){
    if source>=CACHE_INPUT_COUNT{return;}
    if cacheDisplay&&source>=CACHE_SOURCE_COUNT&&cacheOwnerState(cacheMetadata(source,false))==1u{return;}
    ${r.inlineVisibility ? '' : `if cacheDisplay&&rescueValue(4u+cacheMetadata(source,true))!=cacheDisplayPixel.x+cacheDisplayPixel.y*viewport.x+cacheDisplayLayer*viewport.x*viewport.y{return;}`}
    if cacheBirth(source,current)==0u{return;}
    if !cacheDisplay{
      if cacheOwnerState(cacheMetadata(source,false))!=0u{return;}
      ${r.independentOwners ? `let geometry=rescueSource(source);let destination=cacheDestination;let owner=cacheChooseOwner(source);cacheDestination=destination;if !cacheContains(geometry,destination)||owner!=destination{return;}` : `if rescueValue(4u+cacheMetadata(source,false))!=cacheDestination{return;}`}
      if !cacheRoom(source,rescueSource(source),cacheDestination){return;}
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
    ${usesSharedGI(s) ? 'if (sample.gi.flags&GI_SECONDARY)!=0u&&sample.gi.lastUpdate==0u{return;}' : ''}
    ${recordFields.physical ? 'cacheDirectionalAdd(sample);' : `cacheSum+=${recordFields.directional ? 'directionalPresented(sample)' : 'sample.contribution'};cacheWeight+=1.;`}if !cacheHasSupport&&sample.objectIdx!=MISS_OBJECT{cacheSupport=sample;cacheHasSupport=true;cacheRepresentative=source;}
  }
  fn cacheQueryFresh(kind:u32){
    ${raySchedulerActive(s) ? 'return;' : ''}
    if atomicLoad(&rescueInput.stats[11])==0u{return;}
    let mid=vec2i(cacheDisplayPixel);let radius=${Math.max(1, Math.ceil(Math.max(0, s.camera.jitterStrength - 1) / 2))};
    for(var y=-radius;y<=radius;y++){for(var x=-radius;x<=radius;x++){
      let pixel=mid+vec2i(x,y);if any(pixel<vec2i(0))||any(pixel>=vec2i(viewport)){continue;}
      for(var depth=0u;depth<${L}u;depth++){let cell=u32(pixel.x)+u32(pixel.y)*viewport.x+depth*viewport.x*viewport.y;
        for(var k=0u;k<${1}u;k++){let i=cell*${1}u+k;let background=rescueFresh(i).objectIdx==MISS_OBJECT;
          if (kind==1u&&!background)||(kind==2u&&background){continue;}cacheVisit(CACHE_SOURCE_COUNT+i,true);}}
    }}
  }
  fn cacheQueryPlane(center:vec2f,plane:u32,current:bool,exclude:HistorySample,hasExclude:bool){
    ${r.inlineVisibility ? '' : 'if cacheDisplay&&cacheWeight>=f32(cacheExpected){return;}'}
    let mid=vec2i(floor(center));var baseBounds=vec4i(mid-vec2i(${radius}),mid+vec2i(${radius}));
    if !cacheDisplay||(cacheDisplay&&plane>0u){baseBounds=cacheFootprintBounds(cachePlaneAnchor,cacheHintNormal,plane,current);}
    var excluded:array<vec4i,10>;var exclusions=0u;
    if hasExclude{excluded[exclusions]=cacheFootprintBounds(exclude,cacheCameraNormal,plane,true);exclusions++;}
    if cacheDisplay&&cacheRecovering{
      if cacheCameraQueried{excluded[exclusions]=cacheFootprintBounds(cacheCameraHint,cacheCameraNormal,plane,true);exclusions++;}
      if cacheSupportQueried{excluded[exclusions]=cacheFootprintBounds(cacheSupport,worldNormalForGeometry(Geometry(cacheSupport.position,1,cacheSupport.faceIdx,cacheSupport.objectIdx)),plane,true);exclusions++;}
      for(var hint=0u;hint<cacheRecoveryThrough;hint++){let old=cacheNeighborHint(hint);if old.point.w==1u{excluded[exclusions]=cacheFootprintBounds(cacheAnchorSample(old),old.normal.xyz,plane,true);exclusions++;}}
    }
    for(var depth=0u;depth<${import.meta.env.DEV ? `select(${r.nativeLayout ? 'cachePlaneLayers(plane)' : `${L}u`},min(${r.nativeLayout ? 'cachePlaneLayers(plane)' : `${L}u`},cachePresentationLayers),cacheDisplay)` : r.nativeLayout ? 'cachePlaneLayers(plane)' : `${L}u`};depth++){
      let size=cacheLayerSize(plane,depth);
      let projected=cacheLayerBounds(baseBounds,plane,depth);
      let bounds=vec4i(max(projected.xy,vec2i(0)),min(projected.zw,vec2i(size)-vec2i(1)));
      for(var y=bounds.y;y<=bounds.w;y++){for(var x=bounds.x;x<=bounds.z;x++){
        let xy=vec2i(x,y);var seen=false;
        for(var k=0u;k<exclusions;k++){let range=cacheLayerBounds(excluded[k],plane,depth);seen=seen||(all(xy>=range.xy)&&all(xy<=range.zw));}if seen{continue;}
        ${!scaledLayers && !r.inlineVisibility ? 'if current{let occupied=atomicLoad(&rescueInput.offerCounts[cacheLayerChain(plane,vec2u(xy))]);if (occupied&(1u<<depth))==0u{continue;}}' : ''}
        let cell=cacheCell(plane,vec2u(xy),depth);
        let base=cacheBase(cell);var count=cachePreviousCount(cell);if current{count=cacheCount(cell);}if count==0u{continue;}
        var first=0u;var skipStart=CACHE_NONE;var skipEnd=0u;
        if cacheDisplay&&current&&plane==0u&&all(size==viewport){let n=cacheCounts(cell);if all(vec2u(xy)==cacheDisplayPixel){skipStart=n.x;skipEnd=n.x+n.y;}else{first=n.x;}}
        var k=first;loop{if k==skipStart{k=skipEnd;}if k>=count{break;}cacheVisit(base+k,current);${r.inlineVisibility ? '' : 'if cacheDisplay&&cacheWeight>=f32(cacheExpected){return;}'}k++;}
      }}
    }
  }
  var<private> cachePlaneAnchor:HistorySample;
  fn cacheQuerySpatial(anchor:HistorySample,current:bool,firstPlane:u32,exclude:HistorySample,hasExclude:bool){
    cachePlaneAnchor=anchor;
    for(var plane=firstPlane;plane<${r.nativeLayout ? r.nativeLayout.planes.length + 1 : 5}u;plane++){${r.nativeLayout ? 'if cacheDisplay&&current&&cachePlaneKinds[plane].x!=0u{continue;}' : ''}let p=cacheCoordinates(anchor,plane,!current);${r.nativeLayout ? '' : 'if p.z<=0.||!all(abs(p)<vec3f(3.402823e38)){continue;}'}cacheQueryPlane(p.xy,plane,current,exclude,hasExclude);}
  }
  fn cacheQueryPendingFresh(){
    let anchor=cacheAnchorFor(cacheDestination);let bounds=cacheFootprintBounds(cacheAnchorSample(anchor),anchor.normal.xyz,0u,true);
    let jitter=${Math.ceil(Math.max(0, s.camera.jitterStrength - 1) / 2)};
    let lo=max(vec2i(0),bounds.xy-vec2i(jitter));let hi=min(vec2i(viewport)-vec2i(1),bounds.zw+vec2i(jitter));
    for(var y=lo.y;y<=hi.y;y++){for(var x=lo.x;x<=hi.x;x++){
      for(var depth=0u;depth<${L}u;depth++){let cell=u32(x)+u32(y)*viewport.x+depth*viewport.x*viewport.y;
        for(var k=0u;k<${1}u;k++){cacheVisit(CACHE_SOURCE_COUNT+cell*${1}u+k,false);}}
    }}
  }
  @compute @workgroup_size(64) fn rescueGatherCells(@builtin(global_invocation_id) id:vec3u){
    let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+${r.cells}u||frame.counter==0u||cacheCount(cell)>=cacheStorageLimit(cell){return;}
    counter=frame.counter;cacheDestination=cell;cacheSelected=0u;${presentationOnly ? '' : 'cacheDisplay=false;'}let info=cacheInfo(cell);let anchor=cacheAnchorFor(cell);var empty:HistorySample;cachePlaneAnchor=cacheAnchorSample(anchor);cacheHintNormal=anchor.normal.xyz;
    cacheQueryPendingFresh();
    // Neighboring previous cells remain discoverable when a geometry center
    // ray misses a thin patch or chooses a different surface in this bucket.
    cacheQueryPlane((vec2f(info.yz)+.5)*vec2f(cacheGIPlaneSize(info.x))/vec2f(cacheLayerSize(info.x,info.w)),info.x,false,empty,false);
    if anchor.point.w!=0u{let sample=cacheAnchorSample(anchor);cacheHintNormal=anchor.normal.xyz;cacheQuerySpatial(sample,false,0u,empty,false);
    }
    // A previous retained fragment also supplies an anchor when raster coverage
    // misses the current cell or a stochastic camera anchor chose another patch.
    if cacheSelected<cacheStorageLimit(cell)-cacheCount(cell){let base=cacheBase(cell);for(var k=0u;k<cachePreviousCount(cell);k++){
      if cacheBirth(base+k,false)==0u{continue;}let sample=rescueSource(base+k);if sample.objectIdx!=MISS_OBJECT{cacheHintNormal=worldNormalForGeometry(Geometry(sample.position,1,sample.faceIdx,sample.objectIdx));}else{cacheHintNormal=vec3f(0);}cacheQuerySpatial(sample,false,0u,empty,false);break;
    }}
    for(var k=0u;k<cacheSelected;k++){let source=cacheIds[k];if cacheAdmit(source,cell,rescueSource(source)){cacheSetOwnerState(cacheMetadata(source,false),1u);}}
  }
  fn rescueLoadPrimary(idx:u32,selected:ptr<function,array<HistorySample,${C}>>,count:ptr<function,u32>){
    for(var k=0u;k<cacheCount(idx);k++){let slot=idx*SAMPLE_CAPACITY+k;if currentSampleBirth(slot)!=0u{(*selected)[*count]=loadCurrentSample(slot);(*count)++;}}
  }
  fn rescueReleasePrimary(idx:u32,selected:ptr<function,array<HistorySample,${C}>>,count:u32){for(var k=0u;k<${C}u;k++){
    let slot=idx*SAMPLE_CAPACITY+k;if currentSampleBirth(slot)==0u{continue;}let source=atomicLoad(&rescueInput.inverse[slot]);if source==CACHE_NONE{continue;}let sample=loadCurrentGeometry(slot);var found=false;
    for(var n=0u;n<count;n++){found=found||rescueSame(sample,(*selected)[n]);}if !found{cacheSetOwnerState(cacheMetadata(source,false),2u);}
  }
    for(var i=0u;i<${1}u;i++){let source=CACHE_SOURCE_COUNT+idx*${1}u+i;let sample=rescueSource(source);var found=false;for(var k=0u;k<count;k++){found=found||(rescueSame(sample,(*selected)[k])&&all(sample.contribution==(*selected)[k].contribution));}let rejected=sample.objectIdx==MISS_OBJECT||(cacheCore(sample,idx)&&cacheContains(sample,idx));cacheSetOwnerState(cacheMetadata(source,false),select(select(0u,3u,rejected),1u,found));}
  }
  fn rescueInPrimary(sample:HistorySample)->bool{
    let p=projectHistorySample(sample);if p.z<=0.||any(p.xy<vec2f(0))||any(p.xy>=viewportf){return false;}let center=vec2i(floor(p.xy));
    for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){let pixel=center+vec2i(x,y);if any(pixel<vec2i(0))||any(pixel>=vec2i(viewport)){continue;}
      for(var depth=0u;depth<${L}u;depth++){for(var k=0u;k<${C}u;k++){let slot=cacheCellFromBase(0u,vec2f(pixel)+.5,depth)*SAMPLE_CAPACITY+k;if currentSampleBirth(slot)!=0u&&rescueSame(sample,loadCurrentGeometry(slot)){return true;}}}
    }}return false;
  }
  // Kept for the explicit strict-surface diagnostic comparison only.
  fn rescueMatch(sample:HistorySample,identity:vec2u)->bool{if identity.y==MISS_OBJECT{return true;}if identity.y!=sample.objectIdx{return false;}if identity.x==sample.faceIdx{return true;}let f=faces[identity.x];let m=models[identity.y];let p=(m.world*vec4f(f.p0,1)).xyz;let n=normalize(transpose(mat3x3f(m.inverseWorld[0].xyz,m.inverseWorld[1].xyz,m.inverseWorld[2].xyz))*f.plane.xyz);let normal=worldNormalForGeometry(Geometry(sample.position,1,sample.faceIdx,sample.objectIdx));return abs(dot(n,normal))>.95&&abs(dot(n,sample.position-p))<=max(rescueConfig.map.z,2e-6*max(1.,length(p)));}

  // Opt-in placement diagnosis does no BVH work and adds no resident payload.
  fn cachePlacementFailure(source:u32,sample:HistorySample)->u32{
    var free=false;var hasRange=false;
    for(var plane=0u;plane<${r.nativeLayout ? r.nativeLayout.planes.length + 1 : 5}u;plane++){
      let projected=cacheCoordinates(sample,plane,false);if projected.z<=0.||!all(abs(projected)<vec3f(3.402823e38)){continue;}
      for(var layer=0u;layer<${r.nativeLayout ? 'cachePlaneLayers(plane)' : `${L}u`};layer++){
        let size=cacheLayerSize(plane,layer);let p=vec3f(cacheLayerXY(projected.xy,plane,layer),projected.z);
        let lo=max(vec2i(0),vec2i(floor(p.xy-.5-CACHE_FOOTPRINT*.5))+vec2i(1));let hi=min(vec2i(size)-vec2i(1),vec2i(floor(p.xy-.5+CACHE_FOOTPRINT*.5)));
        for(var y=lo.y;y<=hi.y;y++){for(var x=lo.x;x<=hi.x;x++){
        let cell=cacheCell(plane,vec2u(vec2i(x,y)),layer);if !cacheContains(sample,cell){continue;}hasRange=true;if !cacheRoom(source,sample,cell){continue;}
        free=true;if ${directOffers ? 'true' : 'cacheCellFindsSource(source,cell,cacheAnchorFor(cell))'}{return 2u;}
      }}}
    }if !hasRange{return 3u;}return select(0u,1u,free);
  }
  // The owner-key column is dead after retention/indexing. Reuse it for one
  // display-cell ID per current record, without another per-sample allocation.
  // Every output pixel/layer can reject unrelated records before fetching RGB
  // or performing a matrix projection. Visibility is tested at most once here.
  fn rescueClassifySample(sample:HistorySample,slot:u32,metadata:u32,stored:bool){
    if !rescueObservationValid(sample){return;}
    ${usesSharedGI(s) ? 'if (sample.gi.flags&GI_SECONDARY)!=0u&&sample.gi.lastUpdate==0u{return;}' : ''}
    ${recordFields.physical ? 'if directionalEligibility(sample)==0u{return;}' : ''}
    let p=projectHistorySample(sample);
    if ${outsideViewport}{${usesSharedGI(s) ? 'if stored{giSetFlags(slot,giDisplayFlags(sample.gi.flags,CACHE_NONE));}' : ''}return;}
    counter=frame.counter;
    ${r.diagnosticCapacity ? 'atomicAdd(&rescueInput.counters[16],1u);' : ''}
    ${r.singleDisplay ? 'cacheDisplayLayer=displayPeel(vec2u(p.xy));if cacheDisplayLayer==CACHE_NONE{return;}' : ''}
    let visible=${usesSharedGI(s) ? 'giDisplayLayer(sample);if stored{giSetFlags(slot,giDisplayFlags(sample.gi.flags,visible));}' : `${recordFields.physical ? 'visibleSampleLayerGeometry' : 'visibleSampleLayer'}(sample,CACHE_NONE);`}
    if ${r.singleDisplay ? 'visible==cacheDisplayLayer' : `visible<${L}u`}{${recordFields.physical ? 'if !directionalEligible(sample){return;}' : ''}${r.diagnosticCapacity ? 'atomicAdd(&rescueInput.counters[17],1u);' : ''}let pixel=vec2u(floor(p.xy));let cell=pixel.x+pixel.y*viewport.x${r.singleDisplay ? '' : '+visible*viewport.x*viewport.y'};rescueSetValue(4u+metadata,cell);${
      usesSharedGI(s) && !classifiedPresentation
        ? `
      if stored{atomicMax(&rescueInput.transient[rescueOfferIndex(cell)],slot+1u);atomicOr(&rescueInput.inverse[cell],0x80000000u);atomicAdd(&rescueInput.inverse[cell],1u);}
      else if sample.objectIdx==MISS_OBJECT{atomicAdd(&rescueInput.inverse[cell],1u);}
    `
        : `atomicAdd(&rescueInput.inverse[cell],1u);${recordFields.physical ? 'if sample.directionPDF>0.&&!directionalHasCurrentDirect(sample){atomicOr(&rescueInput.inverse[cell],0x80000000u);}' : ''}`
    }}
  }
  fn rescueClassifyOne(source:u32) {
    if source>=CACHE_INPUT_COUNT{return;}
    if source>=CACHE_SOURCE_COUNT&&cacheBirth(source,true)!=0u&&cacheOwnerState(cacheMetadata(source,false))!=1u{atomicStore(&rescueInput.stats[11],1u);}

    ${
      r.inlineVisibility
        ? 'return;'
        : `
    ${compactClassification ? 'if source<CACHE_SOURCE_COUNT&&(!cacheBoundCurrent||cacheBoundPoint==0u||cacheBoundSource!=source){cacheBindPoint(source,true);}' : ''}
    let metadata=cacheMetadata(source,true);
    rescueSetValue(4u+metadata,CACHE_NONE);
    ${
      classifiedPresentation || scaledLayers
        ? ''
        : `// Reuse the finished offer-count column as one layer mask per grid cell.
    // Packed assigned prefixes let exactly one source publish each occupied cell.
    if source<CACHE_SOURCE_COUNT&&source%${C}u==0u{
      let cell=source/${C}u;if cacheCount(cell)>0u{let info=cacheInfo(cell);atomicOr(&rescueInput.offerCounts[cacheLayerChain(info.x,info.yz)],1u<<info.w);}
    }`
    }
    if source>=CACHE_SOURCE_COUNT&&cacheOwnerState(cacheMetadata(source,false))==1u{return;}
    if cacheBirth(source,true)==0u{return;}
    rescueClassifySample(${compactClassification ? 'cacheClassificationSample(source)' : 'cacheCurrent(source)'},source,metadata,source<CACHE_SOURCE_COUNT);
    return;`
    }
  }
  @compute @workgroup_size(64) fn rescueClassifyPresentation(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_id) local:vec3u){
    rescueClassifyOne(rescueInvocation(id));
  }
  @compute @workgroup_size(64) fn rescueClassifyCoverage(@builtin(global_invocation_id) id:vec3u){
    let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS{return;}
    let count=cacheCount(cell);let base=cacheBase(cell);
    ${cellSignatures ? 'var signature=0u;' : ''}
    for(var k=0u;k<count;k++){let source=base+k;${r.primaryLayout.shared ? 'cacheBindPoint(source,true);if cacheBoundPoint==0u{continue;}' : ''}
      ${
        cellSignatures
          ? `// Exact lookup also accepts immature or unmarked references. Include
      // every nonzero handle, independently of presentation eligibility.
      let record=cacheBoundPoint-1u;
      signature|=cacheTriangleBit(pointPoolRecordWord(record,3u),pointPoolRecordWord(record,7u)&0x7fffffffu);`
          : ''
      }
      rescueClassifyOne(source);
    }
    ${cellSignatures ? `let counts=(1u-rescueConfig.pad.y)*${primaryCells + r.cells}u+cell;rescueInput.cellCounts[counts]=cacheSignaturePack(rescueInput.cellCounts[counts],signature);` : ''}
  }
  ${
    compactCoverage
      ? `${coverageRotationWGSL(s.reprojection.pointAccuracy, s.camera.near, s.camera.far)}
  ${coverageHistoryWGSL(r.recordWords, L, r.singleDisplay)}
  ${coverageChangesWGSL}
  // Admission has finished. Each occupied slot contributes at most one
  // handle, so the offer storage for all physical slots is sufficient.
  @compute @workgroup_size(64) fn rescueCompactCoverage(@builtin(global_invocation_id) id:vec3u){
    let cell=rescueInvocation(id);
    if cell>=CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS{return;}
    let count=cacheCount(cell);let base=cacheBase(cell);
    for(var k=0u;k<count;k++){
      cacheBindPoint(base+k,true);
      let point=cacheBoundPoint;if point==0u{continue;}
      rescueSetValue(4u+point,CACHE_NONE);
      if (frame.padding&2u)!=0u&&pointPoolReconstructed(point-1u){continue;}
      let sample=cacheBoundSample();
      if !rescueObservationValid(sample){pointPoolInvalidateClassification(point-1u);continue;}
      let p=projectHistorySample(sample);
      if ${outsideViewport}{pointPoolInvalidateClassification(point-1u);continue;}
      if coverageReuse(point,sample,p){continue;}
      let index=atomicAdd(&rescueInput.offerCounts[3],1u);
      atomicStore(&rescueInput.transient[rescueOfferIndex(index)],point);
      // One writer per workgroup. A partial first row may be narrower;
      // once there's a second row, X must match rescueInvocation's stride.
      if (index&63u)==0u{
        let group=index>>6u;
        if group<${groups}u{atomicMax(&rescueInput.offerCounts[0],group+1u);}
        if group%${groups}u==0u{atomicAdd(&rescueInput.offerCounts[1],1u);}
        if group==0u{atomicStore(&rescueInput.offerCounts[2],1u);}
      }
    }
  }
  @compute @workgroup_size(64) fn rescueTraceCoverage(@builtin(global_invocation_id) id:vec3u){
    let index=rescueInvocation(id);
    if index>=atomicLoad(&rescueInput.offerCounts[3]){return;}
    let point=atomicLoad(&rescueInput.transient[rescueOfferIndex(index)]);
    cacheBoundPoint=point;
    rescueClassifySample(cacheBoundSample(),0u,point,true);
    coverageRememberTrace(point);
  }`
      : ''
  }
  ${
    linearClassification
      ? `// Every marked canonical point has exactly one current storage owner.
  // Stream the pool directly; sparse cell directories add no visibility data.
  @compute @workgroup_size(64) fn rescueClassifyPoints(@builtin(global_invocation_id) id:vec3u){
    let point=rescueInvocation(id);if !pointPoolReferenced(point){return;}
    let source=point|0x80000000u;let metadata=point+1u;
    cacheBoundPoint=metadata;cacheBoundSource=source;cacheBoundCurrent=true;
    let mark=pointPool.capacity*${r.recordWords}u+point;let previous=pointPoolLoad(mark);
    let stamp=frame.counter&0x0fffffffu;
    let unchanged=frame.motion==0u&&rescueConfig.pad.x==0u&&rescueConfig.pad.z==0u;
    if (previous&4u)!=0u&&(unchanged||(previous>>4u)==stamp){
      let destination=rescueValue(4u+metadata);
      if destination<${r.inverseSlots}u{atomicAdd(&rescueInput.inverse[destination],1u);if (previous&8u)!=0u{atomicOr(&rescueInput.inverse[destination],0x80000000u);}}
      // Refresh on every visit, so a live point never retains an ancient stamp
      // across the 28-bit wrap. Admission writes invalidate the valid bit.
      pointPoolStore(mark,(previous&15u)|(stamp<<4u));
      return;
    }
    rescueSetValue(4u+metadata,CACHE_NONE);
    let sample=cacheClassificationSample(source);rescueClassifySample(sample,source,metadata,true);
    let destination=rescueValue(4u+metadata);let missing=destination!=CACHE_NONE&&sample.directionPDF>0.&&!directionalHasCurrentDirect(sample);
    pointPoolStore(mark,(previous&3u)|4u|select(0u,8u,missing)|(stamp<<4u));
  }`
      : ''
  }


  var<private> cacheBackgroundReady:bool;
  var<private> cacheBackground:vec3f;
  fn cachePresent(cell:u32){
    // Average view-specific direct observations separately: reusing continuous
    // incoming-radiance samples must not dilute the current view's NEE estimate.
    ${recordFields.physical ? 'if cacheObservationWeight>0.{cacheSum*=cacheWeight/cacheObservationWeight;}cacheObservationWeight=0.;if cacheDirectWeight>0.{cacheSum+=cacheDirectSum*(cacheWeight/cacheDirectWeight);}cacheDirectSum=vec3f(0);cacheDirectWeight=0.;' : ''}
    if cacheWeight==0.{
      let peel=${r.singleDisplay ? 'displayPeel(cacheDisplayPixel)' : 'cacheDisplayLayer'};
      if peel!=CACHE_NONE&&primaryRasterSurface(cacheDisplayPixel,peel).object==MISS_OBJECT{
      if !cacheBackgroundReady{cacheBackground=primaryBackgroundRadiance(cameraBackgroundDirection(vec2f(cacheDisplayPixel)+.5,viewMatrix));cacheBackgroundReady=true;}
      // RGB is a direct display lookup. Zero alpha keeps it out of history counts.
      cacheSum=cacheBackground;
    }}
    ${r.diagnosticCapacity ? 'atomicAdd(&rescueInput.counters[18],u32(cacheWeight));if cacheExpected>u32(cacheWeight){atomicAdd(&rescueInput.counters[19],cacheExpected-u32(cacheWeight));}' : ''}
    ${
      r.filmSize
        ? `// A surface estimate supplies one decaying prior. The pixel mean includes
    // every subpixel outcome, even those that could not enter a surface cell.
    let at=4u*cell;let count=rescueInput.film[at+3u];
    if count>0.{
      let mean=vec3f(rescueInput.film[at],rescueInput.film[at+1u],rescueInput.film[at+2u]);
      if cacheWeight>0.{cacheSum=(cacheSum+mean*(cacheWeight*count))/(1.+count);}
      else{cacheSum=mean;cacheWeight=1.;}
    }`
        : ''
    }
    textureStore(imageTexture,cacheDisplayPixel,cacheDisplayLayer,vec4f(cacheSum,cacheWeight));
    // Counts are consumed; expose the actual displayed surface to reconstruction.
    // A storage bucket is no longer a camera pixel or a camera visibility layer.
    atomicStore(&rescueInput.inverse[cell],cacheRepresentative);
  }
  fn cacheComposeCell(cell:u32){
    counter=frame.counter;${presentationOnly ? '' : 'cacheDisplay=true;'}cacheDisplayLayer=cell/(viewport.x*viewport.y);cacheDisplayPixel=vec2u(cell%viewport.x,(cell/viewport.x)%viewport.y);cacheSum=vec3f(0);cacheWeight=0.;cacheHasSupport=false;cacheRecovering=false;cacheSupportQueried=false;cacheCameraQueried=false;
    cacheRepresentative=CACHE_NONE;
    ${r.inlineVisibility ? `cacheExpected=${s.gBuffer.samples}u;` : `cacheExpected=atomicLoad(&rescueInput.inverse[cell])${usesSharedGI(s) ? '&0x7fffffffu' : ''};if cacheExpected==0u{cachePresent(cell);return;}`}
    var empty:HistorySample;cacheQueryFresh(${usesSharedGI(s) ? '1u' : '0u'});cacheQueryPlane(vec2f(cacheDisplayPixel)+.5,0u,true,empty,false);
    ${r.inlineVisibility ? '' : 'if cacheWeight>=f32(cacheExpected){cachePresent(cell);return;}'}
    let surface=primaryRasterSurface(cacheDisplayPixel,cacheDisplayLayer);let a=CacheAnchor(vec4u(bitcast<vec3u>(surface.position),select(1u,2u,surface.object==MISS_OBJECT)),vec4f(surface.normal,0));let camera=cacheAnchorSample(a);cacheCameraHint=camera;cacheCameraNormal=a.normal.xyz;cacheCameraQueried=a.point.w==1u;if cacheCameraQueried{cacheHintNormal=cacheCameraNormal;cacheQuerySpatial(camera,true,1u,empty,false);}
    ${r.inlineVisibility ? '' : 'if cacheWeight>=f32(cacheExpected){cachePresent(cell);return;}'}
    if cacheHasSupport${import.meta.env.DEV ? '&&cachePresentationRecovery' : ''}{cacheHintNormal=worldNormalForGeometry(Geometry(cacheSupport.position,1,cacheSupport.faceIdx,cacheSupport.objectIdx));cacheQuerySpatial(cacheSupport,true,1u,camera,cacheCameraQueried);cacheSupportQueried=true;}
    if cacheWeight<f32(min(cacheExpected,${s.gBuffer.samples}u))${import.meta.env.DEV ? '&&cachePresentationRecovery' : ''}{
      cacheRecovering=true;for(var hint=0u;hint<8u;hint++){cacheRecoveryThrough=hint;let point=cacheNeighborHint(hint);if point.point.w==1u{cacheHintNormal=point.normal.xyz;cacheQuerySpatial(cacheAnchorSample(point),true,1u,empty,false);}if cacheWeight>=f32(min(cacheExpected,${s.gBuffer.samples}u)){break;}}
    }
    ${
      usesSharedGI(s)
        ? `// Counts cannot prove that geometric lookup actually found a retained point.
    // The retired offer column holds one exact classified source per display
    // pixel/peel. Recover it without another search or visibility query when
    // geometric neighborhood discovery misses every eligible retained point.
    if !cacheHasSupport{let entry=atomicLoad(&rescueInput.transient[rescueOfferIndex(cell)]);if entry!=0u{cacheVisit(entry-1u,true);}}
    // Use already traced observations when no retained finite point exists.
    if !cacheHasSupport{cacheQueryFresh(2u);}`
        : ''
    }
    cachePresent(cell);
  }
  @compute @workgroup_size(64) fn rescueCompose(@builtin(global_invocation_id) id:vec3u){
    let pixel=rescueInvocation(id);if pixel>=viewport.x*viewport.y{return;}
    cacheBackgroundReady=false;
    // All empty peels of this pixel share one cheap environment lookup.
    for(var output=0u;output<${import.meta.env.DEV ? `min(${L}u,cachePresentationOutputs)` : `${L}u`};output++){
      cacheComposeCell(pixel+output*viewport.x*viewport.y);
    }
  }
  ${r.fusedPresentation ? pixelGatherShader(r.recordWords, cellSignatures, presentationStopProbability ?? '0.', residuals, s.camera.circleOfConfusion > 0) : r.presentation ? cachePresentationShader(r.presentation.levels, groups, r.singleDisplay ? '1u' : import.meta.env.DEV ? `min(${L}u,cachePresentationOutputs)` : `${L}u`, presentationOnly, presentationStopProbability, 'sampling.sequence.x^(sampling.sequence.y*0x27780373u)', recordFields.directional ? 'directionalPresented(sample)' : 'sample.contribution', recordFields.physical ? 'cacheDirectionalAdd(sample);' : undefined, recordFields.physical, recordFields.physical ? { recordWords: r.recordWords, word: recordFields.direction + 7 } : undefined, recordFields.physical && r.primaryLayout.shared ? 'cachePresentationSample(source)' : undefined) : ''}
  ${diagnostics(s, r)}
`;
};
