import { rayOpticsWGSL } from './optics';
import { rayPressureWGSL } from './pressure';
import {
  SampleRetention,
  usesLegacyGI,
  usesDirectionalSamples,
  usesDirectionalPBR,
  cacheRecordWords,
  type RendererSettings,
} from '../store';
import { SampleDimension, SamplingPass } from '../sampling/types';
import { GISampleFlags } from '../shaders/sampleHistory';
import { rayTargetOrderedCDFEnabled } from './targets';
import { layerPairPropagationShader } from './layerPairs';
import { sparseRecordFields } from '../sparseHistory';

export function rayCacheWGSL(
  s: RendererSettings,
  capacity: number,
  vertices: number,
  native: boolean,
  emitterCount = 0,
  classifiedPresentation = false
) {
  const gi = usesLegacyGI(s);
  const directed = usesDirectionalSamples(s);
  const physical = usesDirectionalPBR(s);
  const layerPairs = gi && s.gi.layerPairPropagation;
  const words = cacheRecordWords(s);
  const fields = sparseRecordFields(words);
  return /*wgsl*/ `
  ${
    physical
      ? `struct RayConnectionSource{position:vec3f,face:u32,object:u32,side:u32,priority:u32,birth:u32,value:vec3f,direct:vec3f,direction:vec3f,pdf:f32,outgoing:vec3f,transport:vec3f,connection:SpecularConnection}
  var<private> rayConnectionActive:bool;var<private> rayConnectionSource:RayConnectionSource;var<private> rayCachedConnection:SpecularConnection;var<private> rayCacheScale:f32;var<private> rayCacheOffset:vec3f;`
      : ''
  }
  ${fields.optical ? rayOpticsWGSL(words, capacity, vertices) : ''}
  ${physical && s.gBuffer.policy !== SampleRetention.KeepFirst ? rayPressureWGSL(words, capacity, s.gBuffer.samples) : ''}
  ${layerPairs ? layerPairPropagationShader(native).replaceAll('POINT_RECORD_WORDS', `${cacheRecordWords(s)}u`) : ''}
  ${
    !gi
      ? `fn rayUninitializedPoint(cell:u32)->u32{
    let n=cacheCount(cell);
    let range=cacheCurrentCellPoints(cell);
    for(var k=0u;k<n;k++){let handle=cacheCurrentCellPoint(range,k);if handle!=0u&&pointPoolReferenced(handle-1u)&&pointPoolReconstructed(handle-1u){return handle-1u;}}
    return CACHE_NONE;
  }`
      : ''
  }
  fn rayCoverageWeight(index:u32)->f32{
    // Analytic background display needs no retained directional history.
    // Camera exploration still covers subpixel geometry absent from this map.
    if primaryRasterSurface(vec2u(index%viewport.x,index/viewport.x),0u).object==MISS_OBJECT{return 0.;}
    let classified=atomicLoad(&rescueInput.inverse[index]);
    var count=${physical ? 'select(classified&0x7fffffffu,0u,(classified&0x80000000u)!=0u)' : 'classified&0x7fffffffu'};
    ${
      physical
        ? `if count<${s.gBuffer.samples}u{
      let pixel=vec2u(index%viewport.x,index/viewport.x);let surface=primaryRasterSurface(pixel,0u);let cell=cacheCell(0u,pixel,0u);let points=cacheCurrentCellPoints(cell);
      for(var k=0u;k<cacheCount(cell);k++){let handle=cacheCurrentCellPoint(points,k);if handle==0u{continue;}let record=handle-1u;
        if pointPoolRecordWord(record,3u)!=surface.face||(pointPoolRecordWord(record,7u)&0x7fffffffu)!=surface.object{continue;}
        let state=pointPoolRecordWord(record,${fields.connection + 14}u);if state==0u||(state&0xc0000000u)!=0u{continue;}
        let pending=auxSparseDecode(pointPoolReadRecord(record,${fields.optical || fields.gradient}u));let p=projectHistorySample(pending);
        if directionalSameView(pending)&&p.z>0.&&all(vec2u(floor(max(p.xy,vec2f(0))))==pixel){count++;}
      }
    }`
        : ''
    }
    return f32(${s.gBuffer.samples}u-min(${s.gBuffer.samples}u,count));
  }
  fn rayRefinementSlot(index:u32)->u32{
    ${gi || physical ? 'return select(CACHE_NONE,index|0x80000000u,pointPoolReferenced(index));' : 'return CACHE_NONE;'}
  }
  fn rayRefinementWeight(index:u32)->f32{
    ${
      gi
        ? `giNodesReady=true;if giParameters.paused!=0u{return 0.;}
    let slot=rayRefinementSlot(index);if slot==CACHE_NONE{return 0.;}
    let sample=giRefinementSample(slot);if !giSampleValid(sample){return 0.;}let visible=(((sample.gi.flags>>4u)&31u)-1u)==0u;
    return rayRefinementPriority(sample.gi.updates,sample.giError,frame.counter-min(frame.counter,sample.gi.lastUpdate),visible);`
        : physical
          ? `let slot=rayRefinementSlot(index);if slot==CACHE_NONE{return 0.;}let record=index;let state=pointPoolRecordWord(record,${fields.connection + 14}u);if state==0u||(state&CONNECTION_CLOSED)!=0u{return 0.;}if (state&CONNECTION_RESOLVED)==0u&&pointPoolRecordWord(record,${fields.connection + 15}u)>=frame.counter+1u{return 0.;}let updates=pointPoolRecordWord(record,${fields.direction + 7}u);return select(1.,.25/sqrt(1.+f32(updates)),(state&CONNECTION_RESOLVED)!=0u);`
          : 'return 0.;'
    }
  }
  fn rayDiscoveryWeight(cell:u32)->f32 {
    ${!gi ? 'if rayUninitializedPoint(cell)!=CACHE_NONE{return 1.;}' : ''}
    if cacheCoreCount(cell)>0u{return 0.;}
    return select(0.,1.,cacheAnchorFor(cell).point.w==1u);
  }
  fn rayPointOnFragment(cell:u32,uv:vec2f)->HistorySample{
    var sample:HistorySample;sample.objectIdx=MISS_OBJECT;
    let anchor=cacheAnchorFor(cell);if anchor.point.w!=1u{return sample;}
    let info=cacheInfo(cell);let identity=cacheIdentity(cell);if identity.y==MISS_OBJECT{return sample;}
    ${native ? 'let config=cachePlaneConfig(info.x,false);let kind=cacheKind(info.x);' : 'let config=rescueConfig;let kind=info.x;'}
    let p=footprintPoint(kind,vec2f(info.yz)+uv,cacheEquation(cell),config.bounds,config.map.xy,cacheLayerDims(info.x,info.w,config.dims.xyz));
    if p.w==0.{return sample;}
    ${native ? 'let world=cacheWorld(p.xyz,info.x);' : 'let world=(viewMatrix*vec4f(p.xy,-p.z,1)).xyz;'}
    let face=faces[identity.x];let local=(models[identity.y].inverseWorld*vec4f(world,1)).xyz-face.p0;
    let xx=dot(face.e1,face.e1);let xy=dot(face.e1,face.e2);let yy=dot(face.e2,face.e2);let denominator=xx*yy-xy*xy;
    if abs(denominator)<1e-30{return sample;}
    let bary=vec2f((yy*dot(local,face.e1)-xy*dot(local,face.e2))/denominator,(xx*dot(local,face.e2)-xy*dot(local,face.e1))/denominator);
    if any(bary<vec2f(0))||bary.x+bary.y>1.||!visibleMaterial(face,bary,true){return sample;}
    sample.position=world;sample.faceIdx=identity.x;sample.objectIdx=identity.y;sample.frontFace=1u;
    if materials[face.materialIdx].doubleSided!=0u{
      var direction=normalize(p.xyz);
      if kind>0u{direction=select(vec3f(1,0,0),vec3f(0,1,0),kind<3u)*select(-1.,1.,kind%2u==1u);}
      ${native ? 'direction=normalize(cacheWorld(p.xyz+direction,info.x)-world);' : 'direction=normalize((viewMatrix*vec4f(direction.xy,-direction.z,0)).xyz);'}
      sample.frontFace=u32(dot(worldNormalForGeometry(Geometry(world,1.,identity.x,identity.y)),direction)<0.);
    }
    if !cacheContains(sample,cell){sample.objectIdx=MISS_OBJECT;}return sample;
  }
  fn rayUseSurface(slot:u32,sample:HistorySample){
    var normal=worldNormalForGeometry(Geometry(sample.position,1.,sample.faceIdx,sample.objectIdx));
    if materials[faces[sample.faceIdx].materialIdx].doubleSided!=0u&&sample.frontFace==0u{normal=-normal;}
    let face=faces[sample.faceIdx];let local=(models[sample.objectIdx].inverseWorld*vec4f(sample.position,1)).xyz-face.p0;
    let xx=dot(face.e1,face.e1);let xy=dot(face.e1,face.e2);let yy=dot(face.e2,face.e2);let denominator=max(xx*yy-xy*xy,1e-30);
    let bary=vec2f((yy*dot(local,face.e1)-xy*dot(local,face.e2))/denominator,(xx*dot(local,face.e2)-xy*dot(local,face.e1))/denominator);
    var ray=${physical ? 'Ray(sample.position+sample.directionOutgoing,-sample.directionOutgoing)' : 'Ray(sample.position+normal,-normal)'};${physical ? 'if dot(sample.directionOutgoing,sample.directionOutgoing)<.5{ray=Ray(viewMatrix[3].xyz,normalize(sample.position-viewMatrix[3].xyz));}' : ''}let hit=BVHIntersectionResult(true,vec3f(1,bary),sample.faceIdx,sample.objectIdx);
    var lod=hit;lod.barycentric.x=distance(sample.position,viewMatrix[3].xyz);
    surfaceLod=textureLOD(lod,Ray(viewMatrix[3].xyz,normalize(sample.position-viewMatrix[3].xyz)));
    ${physical ? 'let rawNormal=worldNormalForGeometry(Geometry(sample.position,1.,sample.faceIdx,sample.objectIdx));let front=u32(dot(rawNormal,ray.dir)<0.);normal=rawNormal;if materials[face.materialIdx].doubleSided!=0u&&front==0u{normal=-normal;}' : ''}
    var surface=surfaceAt(hit,ray);${physical ? '' : 'surface.metallic=-1.;'}
    rayJob.data.ray=ray;rayJob.data.surface=surface;
    rayJob.data.point=vec4f(offsetRay(sample.position,normal),0);
    rayJob.data.geometric=vec4f(normal,surfaceLod);
    rayJob.data.vertices[0].point=vec4f(sample.position,surfaceLod);
    rayJob.data.vertices[0].identity=vec4u(sample.faceIdx,sample.objectIdx,${physical ? 'front' : 'sample.frontFace'},0u);
    ${directed ? 'rayJob.data.vertices[0].edge.w=sample.directionPDF;let packed=directionalPack(sample.direction);rayJob.data.vertices[0].local.w=packed.x;rayJob.data.vertices[0].emission.w=packed.y;' : ''}
    ${physical ? 'rayJob.data.vertices[0].outgoing=vec4f(sample.directionOutgoing,0);rayJob.data.vertices[0].transport=vec4f(sample.directionTransport,0);' : ''}
    rayJob.data.hitIds.w=${gi ? 'sample.gi.flags&6u' : '0u'};
    rayJob.data.stage.x=1u;
  }
  fn raySeedDirect(slot:u32,serial:u32)->RayDirectSeed {
    var result:RayDirectSeed;result.kind=CACHE_NONE;result.receiver=CACHE_NONE;
    counter=frame.counter;layer=0u;${gi ? 'giNodesReady=true;if giParameters.paused!=0u{return result;}' : ''}
    if frame.retainedOnly!=0u{return result;}
    ${rayTargetOrderedCDFEnabled() ? 'rayConfigureTargetCDF(slot,rayDispatch.batchCount,seed^rayTargetHash(frame.counter));' : ''}
    let selection=rayChooseTarget(serial^seed,serial+1u);if selection.kind==CACHE_NONE{return result;}
    var pixel=vec2u(selection.index%viewport.x,(selection.index/viewport.x)%viewport.y);
    var sample:HistorySample;var receiver=CACHE_NONE;
    if selection.kind==1u{
      receiver=rayRefinementSlot(selection.index);${gi ? 'if receiver==CACHE_NONE{return result;}sample=giLoad(receiver);' : physical ? `if receiver==CACHE_NONE{return result;}let index=receiver&0x7fffffffu;sample=auxSparseDecode(pointPoolReadRecord(index,${fields.optical || fields.gradient}u));if sample.connection.state==0u||(sample.connection.state&CONNECTION_CLOSED)!=0u||(connectionPending(sample.connection)&&sample.connection.frame>=frame.counter+1u){return result;}if connectionPending(sample.connection){let cell=rayTargetHash(index)%(CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS);loop{let claim=atomicCompareExchangeWeak(&rescueInput.offerCounts[cell],0u,serial+1u);if claim.exchanged{break;}if claim.old_value!=0u{return result;}}}` : 'return result;'}
    }
    if selection.kind<=1u||selection.kind==3u{beginSampling(pixel,0u,${SamplingPass.Camera}u,serial);}
    else{let info=cacheInfo(selection.index);pixel=info.yz%viewport;beginSampling(pixel,info.w^(info.x<<8u),${SamplingPass.GIObservation}u,serial);}
    rng_state=seed^serial;
    if selection.kind==2u{
      ${
        !gi
          ? `let physical=rayUninitializedPoint(selection.index);
      if physical!=CACHE_NONE{
        receiver=physical|0x80000000u;sample=auxSparseDecode(pointPoolReadRecord(physical,${fields.optical || fields.gradient}u));
      }else{sample=rayPointOnFragment(selection.index,sample2D(${SampleDimension.Film}u));}`
          : `sample=rayPointOnFragment(selection.index,sample2D(${SampleDimension.Film}u));`
      }
      if sample.objectIdx==MISS_OBJECT{return result;}
    }
    if selection.kind==1u||selection.kind==2u{
      result.point=vec4f(sample.position,1);result.identity=vec4u(sample.faceIdx,sample.objectIdx,sample.frontFace,${gi ? 'sample.gi.flags&6u' : '0u'});
    }
    else{
      let film=cameraSampleFilm(pixel,sample2D(${SampleDimension.Film}u),${s.camera.jitterStrength});
      result.ray=cameraRay(film,viewMatrix);
    }
    ${directed ? 'result.direction=sample.direction;result.pdf=sample.directionPDF;' : ''}
    ${physical ? 'result.outgoing=sample.directionOutgoing;result.transport=sample.directionTransport;' : ''}
    result.kind=selection.kind;result.receiver=receiver;return result;
  }
  fn raySeedTarget(slot:u32,serial:u32)->bool {
    let initial=raySeedDirect(slot,serial);if initial.kind==CACHE_NONE{return false;}
    rayJob.selected=initial.receiver;rayJob.data.metadata=vec4u(initial.kind,0u,seed,viewport.y);
    ${physical ? `if initial.receiver!=CACHE_NONE{let record=initial.receiver&0x7fffffffu;rayConnectionSource=RayConnectionSource(bitcast<vec3f>(vec3u(pointPoolRecordWord(record,0u),pointPoolRecordWord(record,0u+1u),pointPoolRecordWord(record,0u+2u))),pointPoolRecordWord(record,3u),pointPoolRecordWord(record,7u)&0x7fffffffu,pointPoolRecordWord(record,7u)>>31u,${fields.priority ? 'pointPoolRecordWord(record,9u)' : '0u'},pointPoolRecordWord(record,8u),bitcast<vec3f>(vec3u(pointPoolRecordWord(record,4u),pointPoolRecordWord(record,4u+1u),pointPoolRecordWord(record,4u+2u))),bitcast<vec3f>(vec3u(pointPoolRecordWord(record,${fields.direction}+4u),pointPoolRecordWord(record,${fields.direction}+4u+1u),pointPoolRecordWord(record,${fields.direction}+4u+2u))),bitcast<vec3f>(vec3u(pointPoolRecordWord(record,${fields.direction}u),pointPoolRecordWord(record,${fields.direction}u+1u),pointPoolRecordWord(record,${fields.direction}u+2u))),bitcast<f32>(pointPoolRecordWord(record,${fields.direction}u+3u)),bitcast<vec3f>(vec3u(pointPoolRecordWord(record,${fields.direction}+8u),pointPoolRecordWord(record,${fields.direction}+8u+1u),pointPoolRecordWord(record,${fields.direction}+8u+2u))),bitcast<vec3f>(vec3u(pointPoolRecordWord(record,${fields.direction}+11u),pointPoolRecordWord(record,${fields.direction}+11u+1u),pointPoolRecordWord(record,${fields.direction}+11u+2u))),SpecularConnection(bitcast<vec3f>(vec3u(pointPoolRecordWord(record,${fields.connection}u),pointPoolRecordWord(record,${fields.connection}u+1u),pointPoolRecordWord(record,${fields.connection}u+2u))),bitcast<vec3f>(vec3u(pointPoolRecordWord(record,${fields.connection}+3u),pointPoolRecordWord(record,${fields.connection}+3u+1u),pointPoolRecordWord(record,${fields.connection}+3u+2u))),bitcast<vec3f>(vec3u(pointPoolRecordWord(record,${fields.connection}+6u),pointPoolRecordWord(record,${fields.connection}+6u+1u),pointPoolRecordWord(record,${fields.connection}+6u+2u))),bitcast<vec3f>(vec3u(pointPoolRecordWord(record,${fields.connection}+9u),pointPoolRecordWord(record,${fields.connection}+9u+1u),pointPoolRecordWord(record,${fields.connection}+9u+2u))),pointPoolRecordWord(record,${fields.connection}u+12u),pointPoolRecordWord(record,${fields.connection}u+13u),pointPoolRecordWord(record,${fields.connection}u+14u),pointPoolRecordWord(record,${fields.connection}u+15u)));if initial.kind==1u{rayConnectionActive=true;rayJob.data.ray=connectionRay(rayConnectionSource.connection);return true;}}` : ''}
    if initial.point.w==1.{
      var sample:HistorySample;sample.position=initial.point.xyz;sample.faceIdx=initial.identity.x;sample.objectIdx=initial.identity.y;sample.frontFace=initial.identity.z;
      ${directed ? 'sample.direction=initial.direction;sample.directionPDF=initial.pdf;' : ''}
      ${physical ? 'sample.directionOutgoing=initial.outgoing;sample.directionTransport=initial.transport;' : ''}
      ${gi ? 'sample.gi.flags=initial.identity.w;' : ''}
      rayUseSurface(slot,sample);
    }else{rayJob.data.ray=initial.ray;}
    return true;
  }
  fn rayDirectKnownSurface(initial:RayDirectSeed)->RayDirectSurface{
    let position=initial.point.xyz;let face=faces[initial.identity.x];let model=models[initial.identity.y];
    var normal=worldNormalForGeometry(Geometry(position,1.,initial.identity.x,initial.identity.y));
    if materials[face.materialIdx].doubleSided!=0u&&initial.identity.z==0u{normal=-normal;}
    let local=(model.inverseWorld*vec4f(position,1)).xyz-face.p0;
    let xx=dot(face.e1,face.e1);let xy=dot(face.e1,face.e2);let yy=dot(face.e2,face.e2);let denominator=max(xx*yy-xy*xy,1e-30);
    let bary=vec2f((yy*dot(local,face.e1)-xy*dot(local,face.e2))/denominator,(xx*dot(local,face.e2)-xy*dot(local,face.e1))/denominator);
    let ray=Ray(position+normal,-normal);let hit=BVHIntersectionResult(true,vec3f(1,bary),initial.identity.x,initial.identity.y);
    var lod=hit;lod.barycentric.x=distance(position,viewMatrix[3].xyz);
    surfaceLod=textureLOD(lod,Ray(viewMatrix[3].xyz,normalize(position-viewMatrix[3].xyz)));
    var surface=surfaceAt(hit,ray);surface.metallic=-1.;
    return RayDirectSurface(surface,ray,vec4f(offsetRay(position,normal),0),vec4f(normal,surfaceLod));
  }
  fn rayCachedRadiance(hit:BVHIntersectionResult,ray:Ray)->RayCachedRadiance{
    ${
      physical
        ? `
    // Correct arbitrary finite-cache baselines with independent fresh tracing.
    if connectionReflective(hit.faceIdx){
      var query:HistorySample;query.position=ray.pos+ray.dir*hit.barycentric.x;query.faceIdx=hit.faceIdx;query.objectIdx=hit.objectIdx;
      let normal=worldNormalForGeometry(Geometry(query.position,1.,hit.faceIdx,hit.objectIdx));query.frontFace=u32(dot(normal,ray.dir)<0.);query.directionOutgoing=-ray.dir;
      let identity=query.objectIdx|(query.frontFace<<31u);var selected=0u;var mass=0.;
      for(var plane=0u;plane<rescueConfig.pad.w;plane++){
        ${native ? 'if cacheKind(plane)!=0u{continue;}' : 'if plane!=0u{continue;}'}
        let q=cacheCoordinates(query,plane,false);if !(q.z>0.)||!all(abs(q)<vec3f(f32max)){continue;}
        for(var layer=0u;layer<cacheGIPlaneLayers(plane);layer++){
          let size=cacheLayerSize(plane,layer);let mid=vec2i(floor(cacheLayerXY(q.xy,plane,layer)));
          for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
            let xy=mid+vec2i(x,y);if any(xy<vec2i(0))||any(xy>=vec2i(size)){continue;}
            let cell=cacheCell(plane,vec2u(xy),layer);let count=cacheCount(cell);let range=cacheCurrentCellPoints(cell);
            for(var k=0u;k<count;k++){
              let handle=cacheCurrentCellPoint(range,k);if handle==0u||!pointPoolReferenced(handle-1u)||pointPoolReconstructed(handle-1u){continue;}
              let record=handle-1u;if pointPoolRecordWord(record,3u)!=hit.faceIdx||pointPoolRecordWord(record,7u)!=identity||pointPoolRecordWord(record,${fields.direction + 7}u)==0u{continue;}
              let state=pointPoolRecordWord(record,${fields.connection + 14}u);if (state&(CONNECTION_RESOLVED|CONNECTION_CLOSED))==0u{continue;}
              let p=bitcast<vec3f>(vec3u(pointPoolRecordWord(record,0u),pointPoolRecordWord(record,1u),pointPoolRecordWord(record,2u)));${fields.optical ? 'if !all(p==query.position)&&pointPoolRecordWord(record,' + fields.optical + 'u)==0u{continue;}' : 'if !all(p==query.position){continue;}'}
              let incoming=bitcast<vec3f>(vec3u(pointPoolRecordWord(record,${fields.direction + 8}u),pointPoolRecordWord(record,${fields.direction + 9}u),pointPoolRecordWord(record,${fields.direction + 10}u)));${fields.optical ? `if !all(p==query.position)||!all(incoming==query.directionOutgoing){var candidate=query;candidate.position=p;candidate.directionOutgoing=incoming;candidate.directionUpdates=1u;candidate.connection.state=state;candidate.optical.signature=pointPoolRecordWord(record,${fields.optical}u);candidate.optical.radius=bitcast<f32>(pointPoolRecordWord(record,${fields.optical + 1}u));let planar=(candidate.optical.signature&0x80000000u)!=0u&&pointPoolRecordWord(record,${fields.optical + 86}u)==OPTICAL_PLANAR_MAGIC;if !planar&&!opticalCanReproject(candidate,query.position,query.directionOutgoing){continue;}}` : 'if !all(incoming==query.directionOutgoing){continue;}'}
              let weight=f32(pointPoolRecordWord(record,${fields.connection + 16}u));if !(weight>0.){continue;}mass+=weight;
              if rayTargetUnit(seed^rayJob.serial^handle^(frame.counter*0x68bc21ebu)^(sampleContext.vertex*0x9e3779b9u)^0x967a889bu)<weight/mass{selected=handle;}
            }
          }}
        }
      }
      if selected!=0u{
        let record=selected-1u;var raw=pointPoolReadRecord(selected-1u,${fields.optical || fields.gradient}u);var sample=auxSparseDecode(raw);
        rayCachedConnection=sample.connection;rayCachedConnection.direct=sample.directionDirect+sample.directionTransport*sample.connection.direct;rayCachedConnection.weight*=sample.directionTransport;
        var value=sample.directionDirect+sample.directionTransport*sample.contribution;
        ${fields.optical ? `if !specularSameQuery(sample,query){for(var j=${fields.optical}u;j<${fields.gradient}u;j++){raw[j]=pointPoolRecordWord(record,j);}sample=auxSparseDecode(raw);let projected=opticalEvaluate(sample,query.position,query.directionOutgoing);if !projected.valid{return RayCachedRadiance(false,vec3f(0));}value=projected.radiance;rayCachedConnection=projected.connection;}` : ''}
        ${emitterCount > 0 ? 'if rayJob.data.throughput.w>=0.{let emission=directionalSurface(sample).emission;value-=emission;rayCachedConnection.direct-=emission;}' : ''}
        if all(abs(value)<vec3f(f32max)){
          // B + I/p * (fresh-B), p=1/2. Reuse adds no observation to this
          // group; fresh tracing keeps its BSDF proposal independent of B.
          let plan=specularReusePlan(value,independent1D(${SampleDimension.CacheReuse}u));
          if plan.w==0.{return RayCachedRadiance(true,plan.xyz);}
          rayCacheScale=plan.w;rayCacheOffset=plan.xyz;
        }
      }
    }

    `
        : ''
    }
    ${
      gi
        ? `giNodesReady=true;let lookup=giLookupResult(hit,ray);if lookup.slot!=CACHE_NONE{
      ${emitterCount > 0 ? 'var query:HistorySample;query.position=ray.pos+ray.dir*hit.barycentric.x;query.faceIdx=hit.faceIdx;query.objectIdx=hit.objectIdx;query.frontFace=lookup.frontFace;' : ''}
      let indirect=lookup.radiance${emitterCount > 0 ? '-giEmission(query)' : ''};
      // Taylor operates on total outgoing radiance. Subtracting the exact
      // query emission must not turn a valid nonnegative source into negative
      // incoming lighting. Preserve genuinely signed source estimates (RR).
      if any(indirect<vec3f(0)){
        let source=giLoad(lookup.slot);let baseline=source.contribution${emitterCount > 0 ? '-giEmission(source)' : ''};
        if all(baseline>=vec3f(0))&&all(abs(baseline)<vec3f(f32max)){return RayCachedRadiance(true,baseline);}
      }
      return RayCachedRadiance(true,indirect);}`
        : ''
    }
    return RayCachedRadiance(false,vec3f(0));
  }
  fn rayReleaseObservation(kind:u32,serial:u32){let pixel=sampleContext.pixel;rayReleaseTarget(RayTarget(kind,pixel.x+pixel.y*viewport.x,serial+1u));}
  fn rayPublishVertex(slot:u32,vertex:u32,kind:u32,receiver:u32,serial:u32,point:vec4f,identity:vec4u,value:vec3f${directed ? ',direction:vec3f,pdf:f32,direct:vec3f' : ''}${physical ? ',outgoing:vec3f,transport:vec3f,connection:SpecularConnection' + (fields.optical ? ',optical:OpticalPath' : '') : ''}){
    counter=frame.counter;${gi ? 'giNodesReady=true;' : ''}
    if !all(abs(value)<vec3f(f32max)){return;}
    var sample:HistorySample;sample.position=point.xyz;sample.faceIdx=identity.x;sample.objectIdx=identity.y;
    sample.frontFace=identity.z;${directed ? `sample.direction=direction;sample.directionPDF=pdf;sample.directionDirect=direct;sample.directionUpdates=${physical ? 'select(0u,1u,!connectionPending(connection))' : '1u'};` : ''}${physical ? 'sample.directionOutgoing=outgoing;sample.directionTransport=transport;sample.connection=connection;sample.directionObservations=1u;' + (fields.optical ? 'sample.optical=optical;' : '') : ''}sample.contribution=value;sample.weight=1.;sample.birth=frame.counter+1u;
    ${physical ? 'if vertex==0u&&receiver!=CACHE_NONE{sample.direction=rayConnectionSource.direction;sample.directionOutgoing=rayConnectionSource.outgoing;sample.directionPDF=rayConnectionSource.pdf;}' : ''}
    sample.priority=${s.gBuffer.policy === SampleRetention.UniformReservoir ? 'rayTargetHash(serial^vertex)' : '0u'};
      ${
        gi
          ? `
      sample.giError=1.;sample.gi=GIState(1u,0u,0u,identity.w|select(0u,${GISampleFlags.Secondary}u,vertex>0u||kind==2u));
      var found=CACHE_NONE;var prior:GIPrior;var priorReady=false;
      if vertex==0u&&kind==1u{found=receiver;}
      else if giParameters.warmStart!=0u{let lookup=giFindPublish(sample);found=lookup.slot;prior=GIPrior(lookup.prior,lookup.priorFound);priorReady=true;}
      else{found=giFind(sample);}
      if found!=CACHE_NONE{let previous=giLoad(found);let correction=giObservationDelta(previous,value);giPublish(found,correction);
      ${layerPairs ? 'if vertex==0u&&kind==1u&&previous.gi.updates>0u{rayPropagateLayerPair(found,previous,correction,serial);}' : ''}return;}
      if giParameters.warmStart!=0u{if !priorReady{prior=giRetainedPrior(sample,false);}if prior.found{let initial=max(prior.radiance,giEmission(sample));sample.contribution=initial+giAlpha(1u,giParameters.gain,giParameters.offset,giParameters.exponent)*(value-initial);}}
      `
          : physical
            ? ''
            : `if vertex==0u&&receiver!=CACHE_NONE{
        let physical=receiver&0x7fffffffu;
        if pointPoolReferenced(physical){
          for(var c=0u;c<3u;c++){pointPoolRecordStore(physical,4u+c,bitcast<u32>(value[c]));}
          ${fields.derivatives ? `for(var k=${fields.gradient}u;k<${words}u;k++){pointPoolRecordStore(physical,k,0u);}` : ''}
          ${directed ? `pointPoolRecordStore(physical,${fields.direction + 7}u,${physical ? 'sample.directionUpdates' : '1u'});for(var c=0u;c<3u;c++){pointPoolRecordStore(physical,${fields.direction + 4}u+c,bitcast<u32>(direct[c]));}` : ''}${physical ? `let encoded=auxSparseEncode(sample);for(var k=${fields.connection}u;k<${fields.connection + 16}u;k++){pointPoolRecordStore(physical,k,encoded[k]);}` : ''}pointPoolSetReconstructed(physical,false);
        }
        return;
      }`
      }
      let destination=select(${capacity}u+slot*${Math.max(1, vertices - 1)}u+vertex-1u,slot,vertex==0u);
      rescueWriteFresh(destination,sample);
      ${
        gi
          ? `// No admission mutates the index until this tracing pass finishes.
      // Reuse this exact miss only for the first fresh admission search.
      // Fresh metadata is contiguous after the point pool. Resolve it directly;
      // the general old/current cell resolver would bind both history banks.
      cacheSetFreshExactMiss(1u+rescueInput.metadata.x+rescueInput.metadata.y+destination);`
          : ''
      }
  }
  fn rayPublishObservation(slot:u32){
    let job=rayJob.data;rayReleaseObservation(job.metadata.x,rayJob.serial);
    for(var vertex=0u;vertex<job.stage.w;vertex++){
      let v=job.vertices[vertex];${directed ? 'if !(abs(v.edge.w)>0.){continue;}' : ''}rayPublishVertex(slot,vertex,job.metadata.x,rayJob.selected,rayJob.serial,v.point,v.identity,v.local.xyz${directed ? ',directionalUnpack(vec2f(v.local.w,v.emission.w)),v.edge.w,v.emission.xyz' : ''}${physical ? ',v.outgoing.xyz,v.transport.xyz,SpecularConnection()' + (fields.optical ? ',OpticalPath()' : '') : ''});
    }
  }
  fn rayAtomicOutput(pixel:u32,channel:u32,value:f32){
    let at=pixel*10u+channel;var old=atomicLoad(&rayPriorities.output[at]);
    loop{let sum=bitcast<f32>(old)+value;if !(abs(sum)<f32max){return;}let result=atomicCompareExchangeWeak(&rayPriorities.output[at],old,bitcast<u32>(sum));if result.exchanged{return;}old=result.old_value;}
  }
  @compute @workgroup_size(64) fn rayAccumulateFresh(@builtin(global_invocation_id) id:vec3u){
    let fresh=rescueInvocation(id);if fresh>=${capacity * vertices}u{return;}
    if rescueInput.fresh[fresh*${cacheRecordWords(s)}u+8u]==0u{return;}
    let sample=rescueFresh(fresh);if !rescueValid(sample){return;}
    ${physical ? 'if (sample.directionObservations&SPECULAR_UPDATE)!=0u||!directionalEligible(sample){return;}' : ''}
    counter=frame.counter;let projected=projectHistorySample(sample);
    if projected.z<=0.||any(projected.xy<vec2f(0))||any(projected.xy>=viewportf)||!all(abs(projected)<vec3f(f32max)){return;}
    let xy=vec2u(floor(projected.xy));let pixel=xy.x+xy.y*viewport.x;
    ${classifiedPresentation && s.gBuffer.policy === SampleRetention.KeepFirst && !physical ? '// Keep-first coverage cannot shrink later in this frame. These pixels\n    // will present retained points, so their fresh-only fallback is unused.\n    if atomicLoad(&rescueInput.inverse[pixel])>0u{return;}' : ''}
    if visibleSampleLayer(sample,CACHE_NONE)!=0u{return;}
    let value=${directed ? 'directionalPresented(sample)' : 'sample.contribution'};
    for(var channel=0u;channel<3u;channel++){rayAtomicOutput(pixel,channel,value[channel]);}
    atomicAdd(&rayPriorities.output[pixel*10u+3u],1u);
    var owns=false;
    loop{let claim=atomicCompareExchangeWeak(&rayPriorities.output[pixel*10u+9u],0u,1u);if claim.exchanged{owns=true;break;}if claim.old_value!=0u{break;}}
    if owns{
      for(var k=0u;k<3u;k++){atomicStore(&rayPriorities.output[pixel*10u+4u+k],bitcast<u32>(sample.position[k]));}
      atomicStore(&rayPriorities.output[pixel*10u+7u],sample.faceIdx);
      atomicStore(&rayPriorities.output[pixel*10u+8u],sample.objectIdx|(sample.frontFace<<31u));
    }
  }
  @compute @workgroup_size(64) fn rayComposeFresh(@builtin(global_invocation_id) id:vec3u){
    let pixel=rescueInvocation(id);if pixel>=viewport.x*viewport.y{return;}
    let xy=vec2u(pixel%viewport.x,pixel/viewport.x);
    let count=atomicLoad(&rayPriorities.output[pixel*10u+3u]);
    if atomicLoad(&rescueInput.inverse[pixel])!=CACHE_NONE||count==0u{return;}
    let color=vec3f(bitcast<f32>(atomicLoad(&rayPriorities.output[pixel*10u])),bitcast<f32>(atomicLoad(&rayPriorities.output[pixel*10u+1u])),bitcast<f32>(atomicLoad(&rayPriorities.output[pixel*10u+2u])));
    textureStore(imageTexture,xy,0,vec4f(color,f32(count)));
    // A real fresh observation can be displayed without a retained source.
    // Distinguish it from a hole while preserving the geometry fallback.
    atomicStore(&rescueInput.inverse[pixel],0xfffffffeu);
  }
  `;
}
