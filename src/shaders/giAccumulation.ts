import {
  SampleRetention,
  ProjectionType,
  type RendererSettings,
} from '../store';
import giMath, { giAtomicWGSL } from './giMath';
import giNodes from './giNodes';
import { SamplingPass } from '../sampling/types';
import { multiviewActive } from '../multiview/resources';
export const GI_WORKGROUP_SIZE = 8;
export const GI_MAX_WALK = 16;
export const usesGINeighbors = (settings: RendererSettings) =>
  settings.gi.walkDepth > 1 && settings.gi.cacheSize > 0;
export const GI_STAGES = [
  {
    entryPoint: 'giIndexNodes',
    title: 'GI node indexing',
    workgroup: 16,
    perSample: true,
    fence: false,
  },
  {
    entryPoint: 'giResolveNodes',
    title: 'GI node ownership',
    workgroup: 16,
    perSample: true,
    fence: false,
  },
  {
    entryPoint: 'giInitializeNodes',
    title: 'GI node initialization',
    workgroup: 16,
    perSample: true,
    fence: false,
  },
  {
    entryPoint: 'giRelocateNeighbors',
    title: 'GI neighbor relocation',
    workgroup: 16,
    perSample: false,
    fence: false,
  },
  {
    entryPoint: 'giWalk',
    title: 'GI backward sweeps',
    workgroup: GI_WORKGROUP_SIZE,
    perSample: false,
    fence: true,
  },
  {
    entryPoint: 'giUpdateNodes',
    title: 'GI node updates',
    workgroup: 16,
    perSample: true,
    fence: false,
  },
  {
    entryPoint: 'giCommit',
    title: 'GI shared commit',
    workgroup: 16,
    perSample: false,
    fence: false,
  },
] as const;
/** Original-path GI, with progressive cached gathering or independent path references. */
export default (
  settings: RendererSettings,
  multiview = multiviewActive(settings)
) => {
  const cache = settings.gi.cacheSize,
    stride = Math.max(1, cache),
    neighbors = usesGINeighbors(settings),
    walkCapacity = Math.min(settings.gi.walkDepth, GI_MAX_WALK);
  return /* wgsl */ `
  ${giMath}
  struct GIParameters {gain:f32,offset:f32,exponent:f32,layerProbability:f32,coupling:f32,references:f32,walkDepth:u32,paused:u32}
  struct GIRecordSurface {hit:BVHIntersectionResult,ray:Ray,surface:Surface,geometric:vec3f,flags:u32,position:vec3f}
  fn giSurface(s:HistorySample)->GIRecordSurface {
    let face=faces[s.faceIdx];let model=models[s.objectIdx];
    let p=(model.inverseWorld*vec4f(s.position,1)).xyz-faceVertex(face,0u);
    let xx=dot(face.e1,face.e1);let xy=dot(face.e1,face.e2);let yy=dot(face.e2,face.e2);
    let denominator=max(xx*yy-xy*xy,1e-30);
    let uv=vec2f((yy*dot(p,face.e1)-xy*dot(p,face.e2))/denominator,(xx*dot(p,face.e2)-xy*dot(p,face.e1))/denominator);
    var normal=normalize(transpose(mat3x3f(model.inverseWorld[0].xyz,model.inverseWorld[1].xyz,model.inverseWorld[2].xyz))*face.plane.xyz);
    if s.frontFace==0u{normal=-normal;}
    let ray=Ray(s.position+normal,-normal);
    let hit=BVHIntersectionResult(true,vec3f(1,uv),s.faceIdx,s.objectIdx);
    var lodHit=hit;lodHit.barycentric.x=distance(s.position,viewMatrix[3].xyz);
    let cameraRay=Ray(viewMatrix[3].xyz,${settings.camera.projectionType === ProjectionType.Orthographic ? 'normalize(-viewMatrix[2].xyz)' : 'normalize(s.position-viewMatrix[3].xyz)'});
    surfaceLod=textureLOD(lodHit,cameraRay);
    var surface=surfaceAt(hit,ray);surface.metallic=-1.0;
    return GIRecordSurface(hit,ray,surface,normal,s.gi.flags,s.position);
  }
  fn giValid(slot:u32)->bool {
    ${multiview ? 'if mvArchived(slot){let s=mvCurrentSample(slot);return s.birth!=0u&&s.objectIdx!=MISS_OBJECT&&all(abs(s.contribution)<vec3f(3.402823e38))&&((s.gi.flags&GI_SECONDARY)==0u||s.gi.lastUpdate!=0u);}' : ''}
    if slot>=HISTORY_PIXELS*SAMPLE_CAPACITY{return false;}
    if currentSampleBirth(slot)==0u||currentHistory.surfaces[slot].y==0xffffffffu{return false;}
    let state=currentHistory.states[currentNodeSlot(slot)];
    return all(abs(loadCurrentRadiance(slot))<vec3f(3.402823e38))&&((state.flags&GI_SECONDARY)==0u||state.lastUpdate!=0u);
  }
  fn giEmission(s:HistorySample)->vec3f {
    let material=materials[faces[s.faceIdx].materialIdx];
    if all(material.emission==vec3f(0)){return vec3f(0);}
    if material.textureLayers.w<0{return material.emission;}
    // Textured emission still uses the same UVs and footprint as the full surface.
    return giSurface(s).surface.emission;
  }
  fn giHasPrimary(selected:ptr<function,array<HistorySample,${settings.gBuffer.samples}>>,count:u32)->bool {
    for(var i=0u;i<count;i++){if giPrimary((*selected)[i]){return true;}}return false;
  }
  fn giMergeReference(selected:ptr<function,array<HistorySample,${settings.gBuffer.samples}>>,count:u32,s:HistorySample)->bool {
    for(var i=0u;i<count;i++) {
      var previous=(*selected)[i];
      if !giSamePoint(previous,s)${settings.camera.circleOfConfusion > 0 ? '||any(previous.lens!=s.lens)' : ''}{continue;}
      if giFindPrevious(s)==0xffffffffu {
        let weight=previous.weight+s.weight;
        previous.contribution=(previous.contribution*previous.weight+s.contribution*s.weight)/weight;previous.weight=weight;
      }
      if giPrimary(s){previous.gi.flags=previous.gi.flags&~GI_SECONDARY;}
      (*selected)[i]=previous;return true;
    }return false;
  }
  fn giRetainReference(selected:ptr<function,array<HistorySample,${settings.gBuffer.samples}>>,count:ptr<function,u32>,s:HistorySample) {
    if giMergeReference(selected,*count,s){return;}
    retainSample(selected,count,s);
  }
  fn giRetainPrimary(selected:ptr<function,array<HistorySample,${settings.gBuffer.samples}>>,count:ptr<function,u32>,s:HistorySample) {
    if giMergeReference(selected,*count,s){return;}
    if *count>=SAMPLE_CAPACITY&&!giHasPrimary(selected,*count){(*selected)[*count-1u]=s;}
    else{retainSample(selected,count,s);}
  }
  fn giTryPending(selected:ptr<function,array<HistorySample,${settings.gBuffer.samples}>>,count:ptr<function,u32>,bucket:u32,pixel:vec2u,oldLayer:u32) {
    if !pixelRenders(pixel)||frame.retainedOnly!=0u||(giParameters.paused!=0u&&counter>0u&&frame.motion==0u){return;}
    if atomicLoad(&previousHistory.giCandidates[bucket].claimed)==0u{return;}
    ${settings.gBuffer.policy === SampleRetention.KeepFirst ? 'if *count>=SAMPLE_CAPACITY{atomicAdd(&currentHistory.giMetrics[9],1u);return;}' : ''}
    let s=unpackCandidate(previousHistory.giCandidates[bucket].sample);
    let projected=projectHistorySample(s);
    if !(projected.z>0.0)||!all(projected.xy>=vec2f(0))||!all(projected.xy<viewportf)||any(vec2u(floor(projected.xy))!=pixel){return;}
    if visibleSampleLayer(s,oldLayer)!=layer{return;}
    if *count>=SAMPLE_CAPACITY&&sampleBefore((*selected)[*count-1u],s){atomicAdd(&currentHistory.giMetrics[9],1u);return;}
    giRetainReference(selected,count,s);atomicAdd(&currentHistory.giMetrics[8],1u);
  }
  // Preparation owns this record. Initialize new secondary nodes here, before
  // publishing the frozen field, instead of launching an N-slots-wide ray pass.
  fn giInitializeSample(s0:HistorySample,slot:u32)->HistorySample {
    var s=s0;
    if s.birth==0u||s.objectIdx==MISS_OBJECT||giPrimary(s)||s.gi.lastUpdate!=0u{return s;}
    if frame.retainedOnly!=0u||(giParameters.paused!=0u&&counter>0u&&frame.motion==0u){return s;}
    rng_state=seed^(slot*747796405u)^0x2d783b19u;
    beginSampling(giPixel(slot),layer,${SamplingPass.GIInitialization}u,slot%SAMPLE_CAPACITY);
    let info=giSurface(s);var firstHit:BVHIntersectionResult;
    let observation=tracePathFromSurface(&firstHit,info);
    atomicAdd(&currentHistory.giMetrics[2],1u);
    if !all(abs(observation)<vec3f(3.402823e38)){atomicAdd(&currentHistory.giMetrics[13],1u);return s;}
    s.contribution=observation;s.gi.lastUpdate=counter+1u;return s;
  }
  @compute @workgroup_size(16,16)
  fn giRelocateNeighbors(@builtin(global_invocation_id) id:vec3u) {
    giNodesReady=true;
    let pixel=id.xy+frame.offset;if any(pixel>=viewport){return;}
    let bucket=pixel.x+pixel.y*viewport.x+id.z*viewport.x*viewport.y;
    for(var sample=0u;sample<SAMPLE_CAPACITY;sample++) {
      let slot=bucket*SAMPLE_CAPACITY+sample;if currentSampleBirth(slot)==0u||currentNodeSlot(slot)!=slot{continue;}
      for(var k=0u;k<${stride}u;k++) {
        let offset=slot*${stride}u+k;var entry=currentHistory.giNeighbors[offset];
        if entry.valid==0u{continue;}
        let old=entry.slot;
        ${multiview ? 'if mvArchived(old){if (old&MV_MASK)<mvParameters.c[0].x{entry.slot=mvCurrentOwner(old);}else{entry.valid=0u;}currentHistory.giNeighbors[offset]=entry;continue;}' : ''}
        if old>=HISTORY_PIXELS*SAMPLE_CAPACITY{entry.valid=0u;currentHistory.giNeighbors[offset]=entry;continue;}
        let mapped=previousHistory.giRemap[old];
        if mapped==0u{entry.valid=0u;}
        else{entry.slot=mapped-1u;}
        currentHistory.giNeighbors[offset]=entry;
      }
    }
  }
  ${giAtomicWGSL}
  ${giNodes(settings, neighbors, multiview)}
  fn giAdmissionFull(bucket:u32)->bool {
    ${
      settings.gBuffer.policy === SampleRetention.KeepFirst
        ? `
    // Preparation writes currentHistory concurrently. Only inspect the frozen
    // previous population, and only while reprojection cannot move its records.
    return frame.counter>0u&&frame.motion==0u&&previousSampleBirth((bucket+1u)*SAMPLE_CAPACITY-1u)!=0u;`
        : 'return false;'
    }
  }
  fn giQueue(s0:HistorySample,radiance:vec3f) {
    if s0.objectIdx==MISS_OBJECT || !all(abs(radiance)<vec3f(3.402823e38)){return;}
    ${
      multiview
        ? `
    let archived=mvFind(s0,false);
    if giNodesReady {
      var node=giFindCurrent(s0);if node==MV_NONE&&archived!=MV_NONE{node=archived|MV_FLAG;}
      if node!=MV_NONE{if giParameters.paused==0u{let old=loadCurrentSample(node);giPublishSelected(node,giAlpha(old.gi.updates,giParameters.gain,giParameters.offset,giParameters.exponent)*(radiance-old.contribution));}return;}
    }else if archived!=MV_NONE{return;}
    var s=s0;s.birth=counter+1u;s.contribution=radiance;s.weight=1.0;
    s.priority=${settings.gBuffer.policy === SampleRetention.UniformReservoir ? 'random_1u()' : '0u'};
    s.gi=GIState(0u,counter+1u,0u,s0.gi.flags|GI_SECONDARY);mvObserve(s);return;
    `
        : `
    let projected=projectHistorySample(s0);
    if projected.z<=0.0||any(projected.xy<vec2f(0))||any(projected.xy>=viewportf){return;}
    let pixel=vec2u(projected.xy);let pixelIndex=pixel.x+pixel.y*viewport.x;
    if !pixelRenders(pixel){return;}
    if giNodesReady {
      let node=giFindCurrent(s0);
      if node!=0xffffffffu {
        if giParameters.paused==0u {let old=loadCurrentSample(node);giPublish(node,giAlpha(old.gi.updates,giParameters.gain,giParameters.offset,giParameters.exponent)*(radiance-old.contribution));}
        return;
      }
    }
    var available=false;
    for(var depth=0u;depth<${settings.gBuffer.layers}u;depth++) {
      let bucket=pixelIndex+depth*viewport.x*viewport.y;
      if !giAdmissionFull(bucket)&&atomicLoad(&currentHistory.giCandidates[bucket].claimed)==0u{available=true;}
    }
    if !available{return;}
    var s=s0;s.birth=counter+1u;
    let depth=visibleSampleLayer(s,0u);if depth>=${settings.gBuffer.layers}u{return;}
    let bucket=pixelIndex+depth*viewport.x*viewport.y;
    if giAdmissionFull(bucket){return;}
    if atomicCompareExchangeWeak(&currentHistory.giCandidates[bucket].claimed,0u,1u).exchanged {
      s.priority=${settings.gBuffer.policy === SampleRetention.UniformReservoir ? 'random_1u()' : '0u'};atomicAdd(&currentHistory.giMetrics[15],1u);
      s.contribution=radiance;s.weight=1.0;s.gi=GIState(0u,0u,0u,s0.gi.flags|GI_SECONDARY);
      currentHistory.giCandidates[bucket].sample=packCandidate(s);
    }
    `
    }
  }
  fn giVisible(first:u32,second:u32)->bool {
    if currentNodeSlot(first)==currentNodeSlot(second)||!giValid(second){return false;}
    let a=loadCurrentSample(first);let b=loadCurrentSample(second);
    let sa=giSurface(a);let sb=giSurface(b);let delta=b.position-a.position;let distance=length(delta);
    if distance<1e-5{return false;}let direction=delta/distance;
    if dot(sa.surface.normal,direction)<=0.0||dot(sb.surface.normal,-direction)<=0.0{return false;}
    let origin=offsetRay(a.position,sa.geometric);let edge=b.position-origin;let extent=length(edge);
    atomicAdd(&currentHistory.giMetrics[6],1u);
    return !sceneAnyHit(Ray(origin,edge/extent),max(min_dist,extent-0.0001));
  }
  fn giRemember(source:u32,observed:u32) {
    ${multiview ? 'if mvArchived(source){mvPut(mvParameters.c[6].w+mvOwner(source&MV_MASK),currentNodeSlot(observed)+1u);return;}' : ''}
    atomicStore(&currentHistory.giAccum[currentNodeSlot(source)].values[4],currentNodeSlot(observed)+1u);
  }
  ${multiview ? 'fn giNeighbor(source:u32,n:u32)->GINeighbor{if mvArchived(source){return mvNeighbor(source,n);}return currentHistory.giNeighbors[source*' + stride + 'u+n];}' : ''}
  fn giConnection(sourceRecord:u32,pixel:vec2u,remember:bool)->u32 {
    let source=currentNodeSlot(sourceRecord);
    ${
      neighbors
        ? `
    if random_1()>=0.1 {
      var count=0u;for(var k=0u;k<${cache}u;k++){if ${multiview ? 'giNeighbor(source,k)' : `currentHistory.giNeighbors[source*${stride}u+k]`}.valid!=0u{count++;}}
      if count>0u {
        var selected=min(u32(random_1()*f32(count)),count-1u);
        for(var k=0u;k<${cache}u;k++) {let entry=${multiview ? 'giNeighbor(source,k)' : `currentHistory.giNeighbors[source*${stride}u+k]`};
          if entry.valid==0u{continue;}if selected==0u{atomicAdd(&currentHistory.giMetrics[5],1u);return entry.slot;}selected--;
        }
      }
    }`
        : ''
    }
    let low=vec2u(max(vec2i(pixel)-vec2i(2),vec2i(0)));let high=min(pixel+vec2u(3),viewport);let span=high-low;
    for(var attempt=0u;attempt<4u;attempt++) {
      var slot=min(u32(random_1()*f32(HISTORY_PIXELS*SAMPLE_CAPACITY)),HISTORY_PIXELS*SAMPLE_CAPACITY-1u);
      if random_1()<0.75 {
        let p=low+min(vec2u(random_2()*vec2f(span)),span-1u);
        let depth=min(u32(random_1()*${settings.gBuffer.layers}.0),${settings.gBuffer.layers - 1}u);
        slot=(p.x+p.y*viewport.x+depth*viewport.x*viewport.y)*SAMPLE_CAPACITY+min(u32(random_1()*f32(SAMPLE_CAPACITY)),SAMPLE_CAPACITY-1u);
      }
      ${multiview ? 'if mvParameters.c[0].x>0u&&random_1()<0.25{slot=min(u32(random_1()*f32(mvParameters.c[0].x)),mvParameters.c[0].x-1u)|MV_FLAG;}' : ''}
      if giVisible(source,slot){if remember{giRemember(source,slot);}atomicAdd(&currentHistory.giMetrics[7],1u);return slot;}
    }return 0xffffffffu;
  }
  // Reasons: 0 matched, 1 outside the retained view, 2 missing surface, 3 wrong side.
  struct GILookup {slot:u32,reason:u32}
  fn giLookupResult(hit:BVHIntersectionResult,ray:Ray)->GILookup {
    if !hit.hit{return GILookup(0xffffffffu,2u);}
    ${multiview ? 'let archived=mvLookup(hit,ray);if archived!=MV_NONE&&giValid(archived){return GILookup(currentNodeSlot(archived),0u);}' : ''}
    var point:HistorySample;point.position=ray.pos+ray.dir*hit.barycentric.x;point.objectIdx=hit.objectIdx;
    let projected=projectHistorySample(point);
    if projected.z<=0.0||any(projected.xy<vec2f(0))||any(projected.xy>=viewportf){return GILookup(0xffffffffu,1u);}
    let pixel=vec2u(projected.xy);var best=0xffffffffu;var separation=3.402823e38;var reason=2u;
    for(var depth=0u;depth<${settings.gBuffer.layers}u;depth++) {
      let bucket=pixel.x+pixel.y*viewport.x+depth*viewport.x*viewport.y;
      for(var k=0u;k<SAMPLE_CAPACITY;k++) {
        let slot=bucket*SAMPLE_CAPACITY+k;let s=loadCurrentSample(slot);
        if !giValid(slot)||s.objectIdx!=hit.objectIdx||s.faceIdx!=hit.faceIdx{continue;}
        let ng=worldNormalForGeometry(Geometry(s.position,1,s.faceIdx,s.objectIdx));
        if u32(dot(ng,ray.dir)<0.0)!=s.frontFace{reason=3u;continue;}
        let distance=length(s.position-point.position);if distance<separation{separation=distance;best=slot;}
      }
    }return GILookup(best,select(reason,0u,best!=0xffffffffu));
  }
  fn giLookup(hit:BVHIntersectionResult,ray:Ray)->u32 {
    return giLookupResult(hit,ray).slot;
  }
  fn giSlotRenders(slot:u32)->bool {
    ${multiview ? 'if mvArchived(slot){return true;}' : ''}
    return pixelRenders(giPixel(slot));
  }
  fn giPixel(slot:u32)->vec2u {
    ${multiview ? 'if mvArchived(slot){let h=mvHash(mvLoad(slot&MV_MASK),false);return vec2u(h%viewport.x,(h/viewport.x)%viewport.y);}' : ''}
    let xy=(slot/SAMPLE_CAPACITY)%(viewport.x*viewport.y);
    return vec2u(xy%viewport.x,xy/viewport.x);
  }
  fn giPublishSelected(slot:u32,delta:vec3f) {
    ${multiview ? 'if mvArchived(slot){let owner=currentNodeSlot(slot);if mvArchived(owner){mvPublish(owner,delta);}else{giPublish(owner,delta);}return;}' : ''}
    if slot>=HISTORY_PIXELS*SAMPLE_CAPACITY||!all(abs(delta)<vec3f(3.402823e38)){atomicAdd(&currentHistory.giMetrics[13],1u);return;}
    ${multiview ? '' : 'if !giSlotRenders(slot){return;}'}
    giPublish(currentNodeSlot(slot),delta);
  }
  fn giRoot(pixel:vec2u)->u32 {
    if any(pixel>=viewport){return 0xffffffffu;}
    if frame.retainedOnly!=0u || giParameters.paused!=0u{return 0xffffffffu;}
    if !pixelRenders(pixel){return 0xffffffffu;}
    let bucket=pixel.x+pixel.y*viewport.x+layer*viewport.x*viewport.y;
    rng_state=seed^(bucket*277803737u)^0x735a2d97u;
    var count=0u;for(var k=0u;k<SAMPLE_CAPACITY;k++){if giValid(bucket*SAMPLE_CAPACITY+k){count++;}}
    if count==0u{return 0xffffffffu;}
    var ordinal=counter%count;var root=0xffffffffu;
    for(var k=0u;k<SAMPLE_CAPACITY;k++){if giValid(bucket*SAMPLE_CAPACITY+k){if ordinal==0u{root=bucket*SAMPLE_CAPACITY+k;break;}ordinal--;}}
    return root;
  }
  // The one-point case uses the same gather and damped correction without
  // allocating the multi-node walk's private arrays for every invocation.
  @compute @workgroup_size(${GI_WORKGROUP_SIZE},${GI_WORKGROUP_SIZE})
  fn giUpdateRoot(@builtin(global_invocation_id) id:vec3u) {
    giNodesReady=true;layer=id.z;counter=frame.counter;
    let root=giRoot(id.xy+frame.offset);if root==0xffffffffu{return;}
    if random_1()>=min(1.0,giParameters.references){return;}
    let s=loadCurrentSample(root);let info=giSurface(s);
    let initial=s.contribution-info.surface.emission;
    var firstHit:BVHIntersectionResult;
    let observation=traceGIFromSurface(&firstHit,info,id.xy+frame.offset,root%SAMPLE_CAPACITY)-info.surface.emission;
    atomicAdd(&currentHistory.giMetrics[2],1u);
    atomicAdd(&currentHistory.giMetrics[0],transportQueries.x);atomicAdd(&currentHistory.giMetrics[1],transportQueries.y);
    if !all(abs(observation)<vec3f(3.402823e38)){atomicAdd(&currentHistory.giMetrics[13],1u);return;}
    let updated=initial+giAlpha(s.gi.updates,giParameters.gain,giParameters.offset,giParameters.exponent)*(observation-initial);
    giPublishSelected(root,updated-initial);
  }
  @compute @workgroup_size(${GI_WORKGROUP_SIZE},${GI_WORKGROUP_SIZE})
  fn giWalk(@builtin(global_invocation_id) id:vec3u) {
    giNodesReady=true;layer=id.z;counter=frame.counter;
    let pixel=id.xy+frame.offset;let root=giRoot(pixel);if root==0xffffffffu{return;}
    var slots:array<u32,${walkCapacity}>;var path:array<u32,${walkCapacity}>;
    var initial:array<vec3f,${walkCapacity}>;var local:array<vec3f,${walkCapacity}>;var observed:array<vec3f,${walkCapacity}>;
    var surfaces:array<Surface,${walkCapacity}>;var steps:array<f32,${walkCapacity}>;
    var sampled:array<bool,${walkCapacity}>;
    var unique=1u;var length=1u;slots[0]=root;path[0]=0u;
    beginSampling(pixel,layer,${SamplingPass.GIWalk}u,root%SAMPLE_CAPACITY);
    for(var edge=1u;edge<min(giParameters.walkDepth,${walkCapacity}u);edge++) {
      sampleContext.vertex=edge;
      let sourceSlot=slots[path[edge-1u]];var next=0xffffffffu;
      if random_1()<giParameters.layerProbability{next=giConnection(sourceSlot,pixel,edge==1u);}
      if next==0xffffffffu {
        let s=loadCurrentSample(sourceSlot);let info=giSurface(s);let direction=sampleBSDF(info.surface,-info.ray.dir);
        let ray=Ray(offsetRay(s.position,info.geometric),direction.direction);let hit=scene(ray,Interval(min_dist,f32max));
        let matchedSlot=giLookup(hit,ray);
        if matchedSlot!=0xffffffffu&&giVisible(sourceSlot,matchedSlot){next=matchedSlot;if edge==1u{giRemember(sourceSlot,matchedSlot);}}
      }
      if next==0xffffffffu{break;}
      var found=unique;for(var k=0u;k<unique;k++){if currentNodeSlot(slots[k])==currentNodeSlot(next){found=k;break;}}
      if found==unique{slots[unique]=next;unique++;}path[edge]=found;length++;
    }
    // Geometry/proposals are fixed before drawing radiance observations.
    let probability=min(1.0,giParameters.references/f32(unique));
    for(var k=0u;k<unique;k++) {
      let s=loadCurrentSample(slots[k]);let info=giSurface(s);surfaces[k]=info.surface;
      initial[k]=s.contribution-info.surface.emission;local[k]=initial[k];observed[k]=initial[k];
      steps[k]=giAlpha(s.gi.updates,giParameters.gain,giParameters.offset,giParameters.exponent);
      if random_1()<probability&&giSlotRenders(slots[k]) {
        var firstHit:BVHIntersectionResult;
        let observation=traceGIFromSurface(&firstHit,info,giPixel(slots[k]),k)-info.surface.emission;
        atomicAdd(&currentHistory.giMetrics[2],1u);
        if !all(abs(observation)<vec3f(3.402823e38)){atomicAdd(&currentHistory.giMetrics[13],1u);continue;}
        sampled[k]=true;
        ${settings.gi.progressive ? 'observed[k]=observation;' : 'observed[k]+=(observation-initial[k])/probability;'}
      }
    }
    ${
      settings.gi.progressive
        ? `
    // Asynchronous stochastic approximation: q controls when a record learns,
    // not the magnitude of its correction. One convex update per observed node.
    // Dividing this residual by q can make alpha/q > 1 and create negative light.
    for(var k=0u;k<unique;k++) {
      if !sampled[k]{continue;}
      local[k]+=steps[k]*(observed[k]-local[k]);
      giPublishSelected(slots[k],local[k]-initial[k]);
    }
    `
        : `
    if length==1u{local[0]+=steps[0]*(observed[0]-local[0]);}
    else {for(var edge=length-1u;edge>0u;edge--) {
      let i=path[edge-1u];let j=path[edge];if i==j{continue;}
      let first=loadCurrentSample(slots[i]);let second=loadCurrentSample(slots[j]);
      let direction=normalize(second.position-first.position);
      // Independent full-path targets retain their existing pair preconditioner.
      let geometry=max(0.0,dot(surfaces[i].normal,direction))*max(0.0,dot(surfaces[j].normal,-direction))*giParameters.coupling;
      let a=clamp(surfaces[i].base,vec3f(0),vec3f(0.99))*geometry;let c=clamp(surfaces[j].base,vec3f(0),vec3f(0.99))*geometry;
      let correction=giPairCorrection(a,c,observed[i]-local[i],observed[j]-local[j]);
      let ac=a*c;var safety=1.0;
      if correction.accelerated!=0u{safety=1.0-sqrt(max(ac.x,max(ac.y,ac.z)));}else{atomicAdd(&currentHistory.giMetrics[10],1u);}
      local[i]+=steps[i]*safety*correction.first;local[j]+=steps[j]*safety*correction.second;
      atomicAdd(&currentHistory.giMetrics[3],1u);
    }}
    for(var k=0u;k<unique;k++){giPublishSelected(slots[k],local[k]-initial[k]);}
    `
    }
    atomicAdd(&currentHistory.giMetrics[0],transportQueries.x);atomicAdd(&currentHistory.giMetrics[1],transportQueries.y);
  }
  @compute @workgroup_size(16,16)
  fn giCommit(@builtin(global_invocation_id) id:vec3u) {
    giNodesReady=true;
    let pixel=id.xy+frame.offset;if any(pixel>=viewport){return;}
    let bucket=pixel.x+pixel.y*viewport.x+id.z*viewport.x*viewport.y;
    var sum=vec3f(0);var weight=0.0;
    for(var k=0u;k<SAMPLE_CAPACITY;k++) {
      let slot=bucket*SAMPLE_CAPACITY+k;if currentSampleBirth(slot)==0u{continue;}
      if (currentHistory.states[slot].flags&GI_SECONDARY)==0u{sum+=loadCurrentRadiance(slot);weight+=1.0;}
    }
    textureStore(imageTexture,pixel,id.z,vec4f(sum,weight));
  }
  `;
};
