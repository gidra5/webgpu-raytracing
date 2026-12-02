import {
  SampleRetention,
  ProjectionType,
  type RendererSettings,
} from '../store';
import giMath, { giAtomicWGSL } from './giMath';
export const GI_WORKGROUP_SIZE = 8;
export const GI_MAX_WALK = 16;
export const usesGINeighbors = (settings: RendererSettings) =>
  settings.gi.walkDepth > 1 && settings.gi.cacheSize > 0;
export const GI_STAGES = [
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
    entryPoint: 'giCommit',
    title: 'GI shared commit',
    workgroup: 16,
    perSample: false,
    fence: false,
  },
] as const;
/** Original-path GI, with progressive cached gathering or independent path references. */
export default (settings: RendererSettings) => {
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
    if slot>=HISTORY_PIXELS*SAMPLE_CAPACITY{return false;}
    let s=currentHistory.samples[slot];return s.birth!=0u&&s.objectIdx!=MISS_OBJECT&&all(abs(s.contribution)<vec3f(3.402823e38))&&(giPrimary(s)||s.gi.lastUpdate!=0u);
  }
  fn giEmission(s:HistorySample)->vec3f {
    let material=materials[faces[s.faceIdx].materialIdx];
    if all(material.emission==vec3f(0)){return vec3f(0);}
    if material.textureLayers.w<0{return material.emission;}
    // Textured emission still uses the same UVs and footprint as the full surface.
    return giSurface(s).surface.emission;
  }
  fn giInherit(slot:u32) {
    ${
      neighbors
        ? `
    let s=currentHistory.samples[slot];let origin=s.gi.origin;
    for(var k=0u;k<${stride}u;k++){currentHistory.giNeighbors[slot*${stride}u+k]=GINeighbor(0u,0u,0u,0u);}
    if frame.inheritNeighbors!=0u&&frame.counter>0u&&origin>0u&&s.birth!=0u {
      let old=origin-1u;previousHistory.giRemap[old]=slot+1u;
      for(var k=0u;k<${stride}u;k++){currentHistory.giNeighbors[slot*${stride}u+k]=previousHistory.giNeighbors[old*${stride}u+k];}
    }
    `
        : ''
    }
    currentHistory.samples[slot].gi.origin=0u;
  }
  fn giHasPrimary(selected:ptr<function,array<HistorySample,${settings.gBuffer.samples}>>,count:u32)->bool {
    for(var i=0u;i<count;i++){if giPrimary((*selected)[i]){return true;}}return false;
  }
  fn giRetainPrimary(selected:ptr<function,array<HistorySample,${settings.gBuffer.samples}>>,count:ptr<function,u32>,s:HistorySample) {
    if *count>=SAMPLE_CAPACITY&&!giHasPrimary(selected,*count){(*selected)[*count-1u]=s;}
    else{retainSample(selected,count,s);}
  }
  // Preparation owns this record. Initialize new secondary nodes here, before
  // publishing the frozen field, instead of launching an N-slots-wide ray pass.
  fn giInitializeSample(s0:HistorySample,slot:u32)->HistorySample {
    var s=s0;
    if s.birth==0u||s.objectIdx==MISS_OBJECT||giPrimary(s)||s.gi.lastUpdate!=0u{return s;}
    if frame.retainedOnly!=0u||(giParameters.paused!=0u&&counter>0u&&frame.motion==0u){return s;}
    rng_state=seed^(slot*747796405u)^0x2d783b19u;
    let info=giSurface(s);var firstHit:BVHIntersectionResult;
    let observation=tracePathFromSurface(&firstHit,info);
    atomicAdd(&currentHistory.giMetrics[2],1u);
    if !all(abs(observation)<vec3f(3.402823e38)){atomicAdd(&currentHistory.giMetrics[13],1u);return s;}
    s.contribution=observation;s.gi.lastUpdate=counter+1u;return s;
  }
  @compute @workgroup_size(16,16)
  fn giRelocateNeighbors(@builtin(global_invocation_id) id:vec3u) {
    let pixel=id.xy+frame.offset;if any(pixel>=viewport){return;}
    let bucket=pixel.x+pixel.y*viewport.x+id.z*viewport.x*viewport.y;
    for(var sample=0u;sample<SAMPLE_CAPACITY;sample++) {
      let slot=bucket*SAMPLE_CAPACITY+sample;
      for(var k=0u;k<${stride}u;k++) {
        let offset=slot*${stride}u+k;var entry=currentHistory.giNeighbors[offset];
        if entry.valid==0u{continue;}
        let old=entry.slot;
        if old>=HISTORY_PIXELS*SAMPLE_CAPACITY{entry.valid=0u;currentHistory.giNeighbors[offset]=entry;continue;}
        let oldSample=previousHistory.samples[old];let mapped=previousHistory.giRemap[old];
        if mapped==0u||oldSample.birth!=entry.birth||oldSample.identity!=entry.identity{entry.valid=0u;}
        else{entry.slot=mapped-1u;}
        currentHistory.giNeighbors[offset]=entry;
      }
    }
  }
  ${giAtomicWGSL}
  fn giAdmissionFull(bucket:u32)->bool {
    ${
      settings.gBuffer.policy === SampleRetention.KeepFirst
        ? `
    // Preparation writes currentHistory concurrently. Only inspect the frozen
    // previous population, and only while reprojection cannot move its records.
    return frame.counter>0u&&frame.motion==0u&&previousHistory.samples[(bucket+1u)*SAMPLE_CAPACITY-1u].birth!=0u;`
        : 'return false;'
    }
  }
  fn giQueue(s0:HistorySample,radiance:vec3f) {
    if s0.objectIdx==MISS_OBJECT || !all(abs(radiance)<vec3f(3.402823e38)){return;}
    let projected=projectHistorySample(s0);
    if projected.z<=0.0||any(projected.xy<vec2f(0))||any(projected.xy>=viewportf){return;}
    let pixel=vec2u(projected.xy);let pixelIndex=pixel.x+pixel.y*viewport.x;
    if !pixelRenders(pixel){return;}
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
      s.identity=0x80000000u|atomicAdd(&currentHistory.giMetrics[15],1u);
      s.contribution=radiance;s.weight=1.0;s.gi=GIState(0u,0u,0u,s0.gi.flags|GI_SECONDARY);
      currentHistory.giCandidates[bucket].sample=s;
    }
  }
  fn giVisible(first:u32,second:u32)->bool {
    if first==second||!giValid(second){return false;}
    let a=currentHistory.samples[first];let b=currentHistory.samples[second];
    let sa=giSurface(a);let sb=giSurface(b);let delta=b.position-a.position;let distance=length(delta);
    if distance<1e-5{return false;}let direction=delta/distance;
    if dot(sa.surface.normal,direction)<=0.0||dot(sb.surface.normal,-direction)<=0.0{return false;}
    let origin=offsetRay(a.position,sa.geometric);let edge=b.position-origin;let extent=length(edge);
    atomicAdd(&currentHistory.giMetrics[6],1u);
    return !sceneAnyHit(Ray(origin,edge/extent),max(min_dist,extent-0.0001));
  }
  fn giRemember(source:u32,observed:u32) {
    let s=currentHistory.samples[observed];
    atomicStore(&currentHistory.giAccum[source].values[4],observed+1u);
    atomicStore(&currentHistory.giAccum[source].values[5],s.birth);
    atomicStore(&currentHistory.giAccum[source].values[6],s.identity);
  }
  fn giConnection(source:u32,pixel:vec2u,remember:bool)->u32 {
    ${
      neighbors
        ? `
    if random_1()>=0.1 {
      var count=0u;for(var k=0u;k<${cache}u;k++){if currentHistory.giNeighbors[source*${stride}u+k].valid!=0u{count++;}}
      if count>0u {
        var selected=min(u32(random_1()*f32(count)),count-1u);
        for(var k=0u;k<${cache}u;k++) {let entry=currentHistory.giNeighbors[source*${stride}u+k];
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
      if giVisible(source,slot){if remember{giRemember(source,slot);}atomicAdd(&currentHistory.giMetrics[7],1u);return slot;}
    }return 0xffffffffu;
  }
  // Reasons: 0 matched, 1 outside the retained view, 2 missing surface, 3 wrong side.
  struct GILookup {slot:u32,reason:u32}
  fn giLookupResult(hit:BVHIntersectionResult,ray:Ray)->GILookup {
    if !hit.hit{return GILookup(0xffffffffu,2u);}
    var point:HistorySample;point.position=ray.pos+ray.dir*hit.barycentric.x;point.objectIdx=hit.objectIdx;
    let projected=projectHistorySample(point);
    if projected.z<=0.0||any(projected.xy<vec2f(0))||any(projected.xy>=viewportf){return GILookup(0xffffffffu,1u);}
    let pixel=vec2u(projected.xy);var best=0xffffffffu;var separation=3.402823e38;var reason=2u;
    for(var depth=0u;depth<${settings.gBuffer.layers}u;depth++) {
      let bucket=pixel.x+pixel.y*viewport.x+depth*viewport.x*viewport.y;
      for(var k=0u;k<SAMPLE_CAPACITY;k++) {
        let slot=bucket*SAMPLE_CAPACITY+k;let s=currentHistory.samples[slot];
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
    return pixelRenders(giPixel(slot));
  }
  fn giPixel(slot:u32)->vec2u {
    let xy=(slot/SAMPLE_CAPACITY)%(viewport.x*viewport.y);
    return vec2u(xy%viewport.x,xy/viewport.x);
  }
  fn giPublishSelected(slot:u32,delta:vec3f) {
    if slot>=HISTORY_PIXELS*SAMPLE_CAPACITY||!all(abs(delta)<vec3f(3.402823e38)){atomicAdd(&currentHistory.giMetrics[13],1u);return;}
    if !giSlotRenders(slot){return;}
    if giParameters.walkDepth==1u {
      // One invocation per bucket, updating only its own root: exactly one writer.
      // The later commit still publishes radiance after all frozen-field reads.
      atomicStore(&currentHistory.giAccum[slot].values[0],bitcast<u32>(delta.x));
      atomicStore(&currentHistory.giAccum[slot].values[1],bitcast<u32>(delta.y));
      atomicStore(&currentHistory.giAccum[slot].values[2],bitcast<u32>(delta.z));
      atomicStore(&currentHistory.giAccum[slot].values[3],1u);
      atomicAdd(&currentHistory.giMetrics[4],1u);
    }else{giPublish(slot,delta);}
  }
  fn giRoot(pixel:vec2u)->u32 {
    if any(pixel>=viewport){return 0xffffffffu;}
    if frame.retainedOnly!=0u || (giParameters.paused!=0u&&counter>0u&&frame.motion==0u){return 0xffffffffu;}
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
    layer=id.z;counter=frame.counter;
    let root=giRoot(id.xy+frame.offset);if root==0xffffffffu{return;}
    if random_1()>=min(1.0,giParameters.references){return;}
    let s=currentHistory.samples[root];let info=giSurface(s);
    let initial=s.contribution-info.surface.emission;
    var firstHit:BVHIntersectionResult;
    let observation=traceGIFromSurface(&firstHit,info,id.xy+frame.offset)-info.surface.emission;
    atomicAdd(&currentHistory.giMetrics[2],1u);
    atomicAdd(&currentHistory.giMetrics[0],transportQueries.x);atomicAdd(&currentHistory.giMetrics[1],transportQueries.y);
    if !all(abs(observation)<vec3f(3.402823e38)){atomicAdd(&currentHistory.giMetrics[13],1u);return;}
    let updated=initial+giAlpha(s.gi.updates,giParameters.gain,giParameters.offset,giParameters.exponent)*(observation-initial);
    giPublishSelected(root,updated-initial);
  }
  @compute @workgroup_size(${GI_WORKGROUP_SIZE},${GI_WORKGROUP_SIZE})
  fn giWalk(@builtin(global_invocation_id) id:vec3u) {
    layer=id.z;counter=frame.counter;
    let pixel=id.xy+frame.offset;let root=giRoot(pixel);if root==0xffffffffu{return;}
    var slots:array<u32,${walkCapacity}>;var path:array<u32,${walkCapacity}>;
    var initial:array<vec3f,${walkCapacity}>;var local:array<vec3f,${walkCapacity}>;var observed:array<vec3f,${walkCapacity}>;
    var surfaces:array<Surface,${walkCapacity}>;var steps:array<f32,${walkCapacity}>;
    var sampled:array<bool,${walkCapacity}>;
    var unique=1u;var length=1u;slots[0]=root;path[0]=0u;
    for(var edge=1u;edge<min(giParameters.walkDepth,${walkCapacity}u);edge++) {
      let sourceSlot=slots[path[edge-1u]];var next=0xffffffffu;
      if random_1()<giParameters.layerProbability{next=giConnection(sourceSlot,pixel,edge==1u);}
      if next==0xffffffffu {
        let s=currentHistory.samples[sourceSlot];let info=giSurface(s);let direction=sampleBSDF(info.surface,-info.ray.dir);
        let ray=Ray(offsetRay(s.position,info.geometric),direction.direction);let hit=scene(ray,Interval(min_dist,f32max));
        let matchedSlot=giLookup(hit,ray);
        if matchedSlot!=0xffffffffu&&giVisible(sourceSlot,matchedSlot){next=matchedSlot;if edge==1u{giRemember(sourceSlot,matchedSlot);}}
      }
      if next==0xffffffffu{break;}
      var found=unique;for(var k=0u;k<unique;k++){if slots[k]==next{found=k;break;}}
      if found==unique{slots[unique]=next;unique++;}path[edge]=found;length++;
    }
    // Geometry/proposals are fixed before drawing radiance observations.
    let probability=min(1.0,giParameters.references/f32(unique));
    for(var k=0u;k<unique;k++) {
      let s=currentHistory.samples[slots[k]];let info=giSurface(s);surfaces[k]=info.surface;
      initial[k]=s.contribution-info.surface.emission;local[k]=initial[k];observed[k]=initial[k];
      steps[k]=giAlpha(s.gi.updates,giParameters.gain,giParameters.offset,giParameters.exponent);
      if random_1()<probability&&giSlotRenders(slots[k]) {
        var firstHit:BVHIntersectionResult;
        let observation=traceGIFromSurface(&firstHit,info,giPixel(slots[k]))-info.surface.emission;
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
      let first=currentHistory.samples[slots[i]];let second=currentHistory.samples[slots[j]];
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
    let pixel=id.xy+frame.offset;if any(pixel>=viewport){return;}
    let bucket=pixel.x+pixel.y*viewport.x+id.z*viewport.x*viewport.y;
    var count=0u;var primaryCount=0u;var populationChanged=false;
    var sum=vec3f(0);var weight=0.0;var geometry:Geometry;geometry.depth=1e8;
    for(var k=0u;k<SAMPLE_CAPACITY;k++) {
      let slot=bucket*SAMPLE_CAPACITY+k;let contributors=atomicLoad(&currentHistory.giAccum[slot].values[3]);
      if currentHistory.samples[slot].birth==0u{continue;}count++;
      if giPrimary(currentHistory.samples[slot]){primaryCount++;}
      if contributors>0u&&atomicLoad(&currentHistory.giAccum[slot].values[7])==0u {
        let delta=vec3f(bitcast<f32>(atomicLoad(&currentHistory.giAccum[slot].values[0])),bitcast<f32>(atomicLoad(&currentHistory.giAccum[slot].values[1])),bitcast<f32>(atomicLoad(&currentHistory.giAccum[slot].values[2])))/f32(contributors);
        let next=currentHistory.samples[slot].contribution+delta;
        if all(abs(next)<vec3f(3.402823e38)) {
          currentHistory.samples[slot].contribution=next;currentHistory.samples[slot].gi.updates++;currentHistory.samples[slot].gi.lastUpdate=frame.counter+1u;
        }else{atomicAdd(&currentHistory.giMetrics[13],1u);}
      }
      if any(currentHistory.samples[slot].contribution<vec3f(-1e-6)){atomicAdd(&currentHistory.giMetrics[14],1u);}
      ${
        neighbors
          ? `
      let neighbor=atomicLoad(&currentHistory.giAccum[slot].values[4]);
      if neighbor>0u {
        var destination=frame.counter%${cache}u;
        for(var n=0u;n<${cache}u;n++) {let e=currentHistory.giNeighbors[slot*${stride}u+n];if e.valid==0u||e.slot==neighbor-1u{destination=n;break;}}
        currentHistory.giNeighbors[slot*${stride}u+destination]=GINeighbor(neighbor-1u,atomicLoad(&currentHistory.giAccum[slot].values[5]),atomicLoad(&currentHistory.giAccum[slot].values[6]),1u);
      }`
          : ''
      }
      let s=currentHistory.samples[slot];
      if giPrimary(s){sum+=s.contribution*s.weight;weight+=s.weight;}
      if geometry.depth>=1e8&&s.objectIdx!=MISS_OBJECT{geometry=Geometry(s.position,distance(s.position,viewMatrix[3].xyz),s.faceIdx,s.objectIdx);}
    }
    if atomicLoad(&currentHistory.giCandidates[bucket].claimed)!=0u {
      let candidate=currentHistory.giCandidates[bucket].sample;var destination=count;
      if count>=SAMPLE_CAPACITY {
        destination=SAMPLE_CAPACITY;
        for(var k=0u;k<SAMPLE_CAPACITY;k++){
          let s=currentHistory.samples[bucket*SAMPLE_CAPACITY+k];if primaryCount<=1u&&giPrimary(s){continue;}
          if destination==SAMPLE_CAPACITY{destination=k;}
          else{if sampleBefore(currentHistory.samples[bucket*SAMPLE_CAPACITY+destination],s){destination=k;}}
        }
        ${settings.gBuffer.policy === SampleRetention.KeepFirst ? 'destination=SAMPLE_CAPACITY;' : 'if destination<SAMPLE_CAPACITY{if !sampleBefore(candidate,currentHistory.samples[bucket*SAMPLE_CAPACITY+destination]){destination=SAMPLE_CAPACITY;}}'}
      }
      if destination<SAMPLE_CAPACITY {
        populationChanged=true;
        let slot=bucket*SAMPLE_CAPACITY+destination;currentHistory.samples[slot]=candidate;
        ${neighbors ? `for(var n=0u;n<${stride}u;n++){currentHistory.giNeighbors[slot*${stride}u+n]=GINeighbor(0u,0u,0u,0u);}` : ''}
        atomicAdd(&currentHistory.giMetrics[8],1u);
      }else{atomicAdd(&currentHistory.giMetrics[9],1u);}
    }
    // Saturated Keep-first populations need only the commit scan. Admission can
    // replace a reconstruction record, so rebuild the sum only when that happens.
    if populationChanged {
    sum=vec3f(0);weight=0.0;geometry=Geometry(vec3f(0),1e8,0u,0u);
    for(var k=0u;k<SAMPLE_CAPACITY;k++) {
      let s=currentHistory.samples[bucket*SAMPLE_CAPACITY+k];if s.birth==0u{continue;}
      if giPrimary(s){sum+=s.contribution*s.weight;weight+=s.weight;}
      if geometry.depth>=1e8&&s.objectIdx!=MISS_OBJECT{geometry=Geometry(s.position,distance(s.position,viewMatrix[3].xyz),s.faceIdx,s.objectIdx);}
    }
    }
    currentHistory.geometry[bucket]=geometry;textureStore(imageTexture,pixel,id.z,vec4f(sum,weight));
  }
  `;
};
