import { deltaRouletteStart } from '../shaders/deltaContinuation';
import { patchLayout } from '../gaussian';
import { rayPressureWGSL } from './pressure';
import {
  ProjectionType,
  usesSharedGI,
  cacheRecordWords,
  type RendererSettings,
} from '../store';
import { SampleDimension, SamplingPass } from '../sampling/types';
import { GISampleFlags } from '../shaders/sampleHistory';
import { rayTargetOrderedCDFEnabled } from './targets';
import { sparseRecordFields } from '../sparseHistory';

export function cameraCellWeightWGSL(samples: number, checkView = false) {
  return /*wgsl*/ `
  fn rayFreeSlots(cell:u32)->f32{
    return f32(${samples}u-min(${samples}u,cacheCoreCount(cell)));
  }
  fn rayCoverageWeight(index:u32)->f32{
    let pixel=vec2u(index%viewport.x,index/viewport.x);
    if primaryRasterSurface(pixel,0u).object==MISS_OBJECT{return 0.;}
    // Only the own quota is writable by a camera sample. Neighbor and grace
    // slots cannot fill it, even when they project to this display pixel.
    ${
      checkView
        ? `let cell=cacheCell(0u,pixel,0u);
    let count=cacheCoreCount(cell);
    var available=${samples}u;
    for(var k=0u;k<count;k++){
      if directionalEligible(cacheQuerySample(cacheBase(cell)+k)){available--;}
    }
    return f32(available);`
        : 'return rayFreeSlots(cacheCell(0u,pixel,0u));'
    }
  }
`;
}

// Both light propagation and presentation query the same stable records.
// At the final bounce and during presentation there is no fresh suffix.
function patchStencil(native: boolean, visit: string, extended = false) {
  return /*wgsl*/ `
    let position=ray.pos+ray.dir*hit.barycentric.x;
    let normal=worldNormalForGeometry(Geometry(position,1.,hit.faceIdx,hit.objectIdx));
    let packedObject=hit.objectIdx|(u32(dot(normal,ray.dir)<0.)<<31u);
    let query=vec4f(hit.barycentric.yz,directionalPack(-ray.dir));
    var sum=vec3f(0);var mass=0.;
    ${native ? 'let camera=rescueLocal(position);let owner=cacheViewOwner(camera,rescueConfig.bounds.xy);' : 'var point:HistorySample;point.position=position;point.objectIdx=hit.objectIdx;'}
    // Early exits use the owning view. A terminal lookup can search
    // adjacent views and coarser neighborhoods on the same triangle.
    ${extended ? 'for(var step=1;step<=4;step*=2){' : ''}
    for(var plane=0u;plane<rescueConfig.pad.w;plane++){
      ${
        native
          ? `${extended ? 'if step==1&&!cachePlaneAcceptsView(plane,owner){continue;}' : 'if !cachePlaneAcceptsView(plane,owner){continue;}'}
      let config=cachePlaneConfig(plane,false);
      let local=cacheViewPoint(camera,${extended ? 'cachePlaneKinds[plane].x' : 'owner'});
      ${
        extended
          ? `if local.z<=0.{continue;}
      // Auxiliary coordinates omit one axis. Bound it explicitly so a
      // projected point cannot alias the opposite side of the scene.
      let kind=cacheKind(plane);
      if kind>0u&&!cachePlaneAcceptsLocal(plane,local,config){continue;}`
          : ''
      }
      let q=cacheCoordinatesLocal(local,plane,config);`
          : 'let q=cacheCoordinates(point,plane,false);'
      }
      if !(q.z>0.)||!all(abs(q)<vec3f(f32max)){continue;}
      for(var depth=0u;depth<cacheGIPlaneLayers(plane);depth++){
        let size=vec2i(cacheLayerSize(plane,depth));
        let mid=vec2i(floor(cacheLayerXY(q.xy,plane,depth)));
        for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
          let xy=mid+vec2i(x,y)${extended ? '*step' : ''};
          if any(xy<vec2i(0))||any(xy>=size){continue;}
          let cell=cacheCell(plane,vec2u(xy),depth);let count=cacheCount(cell);
          if count==0u{continue;}
          let range=cacheCurrentCellPoints(cell);
          for(var k=0u;k<count;k++){
            let handle=cacheCurrentCellPoint(range,k);
            if handle==0u{continue;}
            let id=handle-1u;
            if !pointPoolReferenced(id)||pointPoolReconstructed(id){continue;}
            if pointPoolRecordWord(id,7u)!=packedObject||pointPoolRecordWord(id,3u)!=hit.faceIdx{continue;}
            ${visit}
          }
        }}
      }
    }
    ${extended ? 'if mass>0.{break;}}' : ''}
  `;
}

// A terminal vertex cannot trade a cache miss for an extra bounce. Use
// the same bounded receiver support as presentation, but shade direct
// light at the real intersection and never feed it back through the fit.
function receiverEstimate(native: boolean, words: number, residuals: boolean) {
  return /*wgsl*/ `
  fn rayReceiver(hit:BVHIntersectionResult,ray:Ray,m:Surface,pixelWidth:f32,display:bool)->vec4f{
    // An auxiliary cell can stretch arbitrarily far along the omitted
    // axis. Bound support in the reflected image, independently of its grid.
    let pixel2=max(1e-16,pixelWidth*pixelWidth);
    let diffuse=m.metallic<0.;
    let broad=diffuse||(m.metallic==0.&&m.roughness>=.5&&m.transmission==0.);
    ${patchStencil(
      native,
      `let anchor=bitcast<vec3f>(vec3u(pointPoolRecordWord(id,0u),pointPoolRecordWord(id,1u),pointPoolRecordWord(id,2u)));
            let delta=anchor-position;
            let transverse=cross(delta,ray.dir);
            let r2=max(dot(transverse,transverse),dot(delta,delta)/16.)/pixel2;
            if !(r2<=4.){continue;}
            var s=auxSparseDecode(pointPoolReadRecord(id,${words}u));
            if s.birth==0u||s.directionUpdates==0u||s.directionPDF<=0.||!(s.patchEvidence>0.){continue;}
            if !broad&&!patchSupports(s,-ray.dir){continue;}
            // Marginalize the exit chart for Lambertian surfaces. On
            // rough dielectrics a different exit is a weaker proxy.
            var q=query;var angular=1.;
            if broad{
              if !diffuse{angular=exp(8.*(min(1.,dot(-ray.dir,s.directionOutgoing))-1.));}
              for(var j=0u;j<10u;j++){
                s.patchCov[patchIndex(4u,j)]=0.;
                s.patchCov[patchIndex(5u,j)]=0.;
              }
              q=vec4f(query.xy,s.patchMean[4],s.patchMean[5]);
            }
            let fit=patchConvolution(s,q,true,mat2x4f());
            let w=s.patchEvidence*fit.w*angular*exp(-2.*r2);
            if !(w>0.){continue;}
            var value=max(vec3f(0),s.directionDirect+s.directionTransport+s.patchGain*(fit.rgb-s.contribution));
            ${residuals ? 'value=residualPatch(id,s,value);' : ''}
            if !display{value=max(vec3f(0),value-s.directionDirect);}
            if !all(abs(value)<vec3f(1e18)){continue;}
            sum+=w*value;mass+=w;`,
      true
    )}
    if mass>0.&&all(abs(sum)<vec3f(f32max)){return vec4f(sum/mass,1.);}
    if display&&any(m.emission>vec3f(0)){return vec4f(m.emission,1.);}
    return vec4f(0);
  }
  `;
}

// Reconnect a changed eye ray to the receiving surface without publishing
// the display estimate as an observation.
const mirrorPresentation = /*wgsl*/ `
  fn mirrorEstimate(root:RasterSurface,xy:vec2u)->vec4f{
    // Re-intersect the selected triangle. Raster depth interpolation at
    // grazing angles can put the origin behind the reflecting plane.
    let center=vec2f(xy)+.5;
    var ray=Ray(viewMatrix[3].xyz,cameraBackgroundDirection(center,viewMatrix));
    // Planar reflections preserve the ray cone. Approximate it by the
    // larger pixel differential through curved or refractive interfaces.
    let spread=max(length(cameraBackgroundDirection(center+vec2f(1,0),viewMatrix)-ray.dir),
                   length(cameraBackgroundDirection(center+vec2f(0,1),viewMatrix)-ray.dir));
    var travelled=0.;
    let inv=models[root.object].inverseWorld;
    let primary=rayIntersectGeometry(Ray((inv*vec4f(ray.pos,1)).xyz,(inv*vec4f(ray.dir,0)).xyz),faces[root.face],primaryCameraInterval(ray));
    if !primary.hit{return vec4f(0);}
    var hit=BVHIntersectionResult(true,primary.barycentric,root.face,root.object);
    var gain=vec3f(1);var local=vec3f(0);
    for(var i=0u;i<=${deltaRouletteStart}u;i++){
      travelled+=hit.barycentric.x;
      let p=(models[hit.objectIdx].world*vec4f(facePoint(faces[hit.faceIdx],hit.barycentric.yz),1)).xyz;
      let n=worldNormalForGeometry(Geometry(p,1.,hit.faceIdx,hit.objectIdx));
      if dot(n,ray.dir)>0.&&materials[faces[hit.faceIdx].materialIdx].doubleSided==0u{
        return vec4f(local,1.);
      }
      surfaceLod=textureLOD(hit,ray);
      // A textured metal factor of one also describes ordinary rough
      // surfaces. Reuse the exact MR texel and skip the other maps on misses.
      let face=faces[hit.faceIdx];
      let material=materials[face.materialIdx];
      let mr=materialTexture(material,2u,faceTexture(face,hit.barycentric.yz));
      if i==0u&&material.transmission==0.&&
        (material.metallic*mr.b<1.||material.roughness*mr.g>.001){return vec4f(0);}
      let m=surfaceWithMR(hit,ray,mr);
      let glass=m.transmission>=1.;
      if !glass&&!(m.metallic>=1.&&m.roughness<=.001&&m.transmission==0.){
        if i==0u||m.transmission>0.{return vec4f(0);}
        let estimate=rayReceiver(hit,ray,m,spread*travelled,true);
        if estimate.w==0.{return vec4f(0);}
        return vec4f(local+gain*estimate.rgb,1.);
      }
      if i==${deltaRouletteStart}u{break;}
      local+=gain*m.emission;
      var wi=reflect(ray.dir,m.normal);
      if glass{
        // Keep the Fresnel draw stable for this pixel and interface.
        let f=dielectricFresnel(clamp(-dot(ray.dir,m.normal),0.,1.),m.eta);
        let u=samplingUnit(samplingHash(xy.x+xy.y*viewport.x+i*0x9e3779b9u));
        if u>=f{
          let t=refract(ray.dir,m.normal,m.eta);
          if dot(t,t)>.5{wi=normalize(t);gain*=m.base*(m.eta*m.eta);}
        }
      }else{gain*=m.base;}
      ray=Ray(offsetRay(p,select(-n,n,dot(wi,n)>=0.)),wi);
      hit=scene(ray,Interval(min_dist,f32max));
      if !hit.hit{return vec4f(local+gain*sampleSkybox(wi),1.);}
    }
    return vec4f(0);
  }
  `;

export function reconnectDisplay(s: RendererSettings, singleDisplay: boolean) {
  return (
    singleDisplay &&
    s.camera.circleOfConfusion === 0 &&
    s.camera.projectionType === ProjectionType.Perspective
  );
}

export const patchTiles =
  import.meta.env.DEV && import.meta.env.VITE_PATCH_TILES === '1';

// The camera priority leaves have one word per pixel. After the final job
// batch they are dead until the next priority rebuild. Reuse a prefix for
// one exactly representable 16-bit mask per 4x4 tile, including partial tiles.
export const patchTileIndex = /* wgsl */ `
  fn rayPatchMask(tile:vec2u)->u32{
    let origin=4u*tile;
    var mask=0u;
    for(var bit=0u;bit<16u;bit++){
      let p=origin+vec2u(bit%4u,bit/4u);
      if all(p<viewport)&&atomicLoad(&rescueInput.inverse[p.x+p.y*viewport.x])<pointPool.capacity{
        mask|=1u<<bit;
      }
    }
    return mask;
  }
  @compute @workgroup_size(64) fn rayIndexPatches(@builtin(global_invocation_id) id:vec3u){
    let index=rescueInvocation(id);
    let grid=(viewport+3u)/4u;
    if index>=grid.x*grid.y{return;}
    let mask=rayPatchMask(vec2u(index%grid.x,index/grid.x));
    rayPriorities.weights[rayTreeWord(0u,2u)+index]=f32(mask);
  }`;

// Read only the UV, outgoing direction and time marginal, together with its
// RGB cross-covariance. The 2D UV block has already been loaded for weighting.
function outgoingMoments(p: ReturnType<typeof patchLayout>) {
  const axes = [0, 1, 4, 5, 6];
  const loads: string[] = [];
  for (const a of axes) {
    if (a > 1)
      loads.push(
        `s.patchMean[${a}]=bitcast<f32>(pointPoolRecordWord(point,${p.mean + a}u));`
      );
    for (const b of [...axes, 7, 8, 9]) {
      if (b < a || b < 2) continue;
      const k = (a * (19 - a)) / 2 + b;
      loads.push(
        `s.patchCov[${k}]=bitcast<f32>(pointPoolRecordWord(point,${p.covariance + k}u));`
      );
    }
  }
  return `
    s.patchWeight=bitcast<f32>(pointPoolRecordWord(point,${p.mass}u));
    s.patchGain=rayPointVec3(point,${p.gain}u);
    s.contribution=rayPointVec3(point,4u);
    ${loads.join('\n')}`;
}

export function rayCacheWGSL(
  s: RendererSettings,
  capacity: number,
  vertices: number,
  native: boolean,
  _emitterCount = 0,
  _classifiedPresentation = false,
  singleDisplay = false,
  residuals = false,
  tiled = patchTiles,
  compose = 'rayComposeFresh',
  mirror = 'rayComposeMirror'
) {
  const narrow = compose.startsWith('rayComposeFreshNarrow');
  const defer = narrow || compose === 'rayComposeFreshDeferred';
  const gi = usesSharedGI(s);
  const film = singleDisplay && s.rayBudget.integrateFilm;
  const reconnect = reconnectDisplay(s, singleDisplay);
  const enqueue = reconnect && compose.endsWith('Queue');
  const queued = mirror === 'rayComposeMirrorQueue';
  const tile =
    mirror === 'rayComposeMirror8x8'
      ? '8,8'
      : mirror === 'rayComposeMirror16x4'
        ? '16,4'
        : '';
  const eligible = `material.transmission>=1.||(material.metallic>=1.&&material.transmission==0.&&
      (material.roughness<=.001||material.textureLayers.z>=0))`;
  const words = cacheRecordWords(s);
  const fields = sparseRecordFields(words);
  const patch = patchLayout(words);
  return /*wgsl*/ `
  ${rayPressureWGSL(words, capacity, s.gBuffer.samples, singleDisplay)}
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
  ${cameraCellWeightWGSL(s.gBuffer.samples, true)}
  fn rayRefinementSlot(index:u32)->u32{
    return select(CACHE_NONE,index|0x80000000u,pointPoolReferenced(index));
  }
  fn rayRefinementWeight(index:u32)->f32{
    ${gi ? 'if giParameters.paused!=0u{return 0.;}' : ''}
    if !pointPoolReferenced(index){return 0.;}
    let n=pointPoolRecordWord(index,${fields.direction + 7}u);
    let weight=bitcast<f32>(pointPoolRecordWord(index,${fields.direction + 15}u));
    let w2=bitcast<f32>(pointPoolRecordWord(index,${fields.direction + 16}u));
    let evidence=bitcast<f32>(pointPoolRecordWord(index,${patchLayout(words).evidence}u));
    let effective=min(evidence,weight*weight/max(1e-20,w2));
    var demand=1.;
    ${
      residuals
        ? `
    let moments=graphResidual[index];
    if moments.count>1u&&moments.stamp==residualKey(index){
      let spread=length(sqrt(max(vec3f(0),moments.m2/f32(moments.count-1u))));
      let scale=.01+length(moments.baseline+moments.mean);
      demand+=min(3.,(length(moments.mean)+spread/sqrt(f32(moments.count)))/scale);
    }`
        : ''
    }
    // Without shared GI this word holds presentation visibility and a frame
    // stamp. Neither is the ownership layer.
    ${
      gi
        ? `let mark=pointPoolLoad(pointPool.capacity*${words}u+index);
    let peel=(mark>>4u)&15u;`
        : ''
    }
    ${
      gi
        ? `let sample=giRefinementSample(index|0x80000000u);
    if n==0u&&pointPoolReconstructed(index){return 1.;}
    if !giSampleValid(sample){return 0.;}
    let range=select(0.,distance(sample.position,viewMatrix[3].xyz)/max(rescueConfig.map.x,1e-5),(mark&256u)!=0u);
    let age=frame.counter-min(frame.counter,sample.gi.lastUpdate);
    let priority=rayRefinementPriority(u32(effective),sample.giError,age,peel,range);
    // An observed specular receiver is valuable even deep in an
    // auxiliary view. Give it a short-lived share of the same job budget.
    let key=rayReceiverKey(sample.position,viewMatrix[3].xyz,sample.faceIdx,sample.objectIdx);
    let hint=rayReceiverDemand(key,frame.counter);
    let extra=select(.25,1.75,(mark&0x1f0u)!=0u);
    return demand*(priority+hint*extra*rayRefinementPriority(u32(effective),min(sample.giError,1.),age,0u,0.));`
        : `return demand*inverseSqrt(1.+effective);`
    }
  }
  fn rayDiscoveryWeight(cell:u32)->f32 {
    ${!gi ? 'if rayUninitializedPoint(cell)!=CACHE_NONE{return 1.;}' : ''}
    let free=rayFreeSlots(cell);if free==0.{return 0.;}
    let anchor=cacheAnchorFor(cell);if anchor.point.w!=1u{return 0.;}
    ${
      gi
        ? `let identity=cacheIdentity(cell);
    let key=rayReceiverKey(bitcast<vec3f>(anchor.point.xyz),viewMatrix[3].xyz,identity.x,identity.y);
    return free*(1.+7.*rayReceiverDemand(key,frame.counter));`
        : 'return free;'
    }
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
    let normal=directionalNormal(sample);
    let face=faces[sample.faceIdx];let local=(models[sample.objectIdx].inverseWorld*vec4f(sample.position,1)).xyz-face.p0;
    let xx=dot(face.e1,face.e1);let xy=dot(face.e1,face.e2);let yy=dot(face.e2,face.e2);let denominator=max(xx*yy-xy*xy,1e-30);
    let bary=vec2f((yy*dot(local,face.e1)-xy*dot(local,face.e2))/denominator,(xx*dot(local,face.e2)-xy*dot(local,face.e1))/denominator);
    var outgoing=sample.directionOutgoing;
    if dot(outgoing,outgoing)<.5{outgoing=patchSeedOutgoing(sample.position,normal);}
    let ray=Ray(sample.position+outgoing,-outgoing);
    let hit=BVHIntersectionResult(true,vec3f(1,bary),sample.faceIdx,sample.objectIdx);
    var lod=hit;lod.barycentric.x=distance(sample.position,viewMatrix[3].xyz);
    surfaceLod=textureLOD(lod,Ray(viewMatrix[3].xyz,normalize(sample.position-viewMatrix[3].xyz)));
    var surface=surfaceAt(hit,ray);
    rayJob.data.ray=ray;rayJob.data.surface=surface;
    rayJob.data.point=vec4f(offsetRay(sample.position,normal),0);
    rayJob.data.geometric=vec4f(normal,surfaceLod);
    rayJob.data.vertices[0].point=vec4f(sample.position,surfaceLod);
    rayJob.data.vertices[0].identity=vec4u(sample.faceIdx,sample.objectIdx,sample.frontFace,0u);
    rayJob.data.hitIds.w=${gi ? 'sample.gi.flags&6u' : '0u'};
    rayJob.data.stage.x=1u;
  }
  // Select before shading so importance tree walks and retries don't carry
  // the complete path's private state. Borrow two words of the cleared root
  // record. Birth stays zero until the matching job publishes an observation.
  fn waveSelect(slot:u32,serial:u32){
    ${gi ? 'if giParameters.paused!=0u{return;}' : ''}
    if frame.retainedOnly!=0u{return;}
    ${rayTargetOrderedCDFEnabled() ? 'rayConfigureTargetCDF(slot,rayDispatch.batchCount,seed^rayTargetHash(frame.counter));' : ''}
    ${
      film
        ? `// One lane per pair of serials, at most one writer per pixel per dispatch.
    // The permutation also covers background pixels. Batches execute in order.
    var selection:RayTarget;
    let pixels=viewport.x*viewport.y;
    if rayPriorities.control.initialDone!=0u&&(serial&1u)==0u&&slot<2u*pixels{
      // Form the sweep index from the batch start to avoid a duplicate
      // writer when the 32-bit serial wraps in the middle of this batch.
      let sweep=((serial-slot)>>1u)+((slot+1u)>>1u);
      selection=RayTarget(4u,rayInitialPixel(sweep%pixels),0u);
    }else{selection=rayChooseBatchTarget(serial^seed,serial+1u,rayDispatch.batchCount);}`
        : 'let selection=rayChooseBatchTarget(serial^seed,serial+1u,rayDispatch.batchCount);'
    }
    let at=slot*${words}u;
    rescueInput.fresh[at]=selection.kind;
    rescueInput.fresh[at+1u]=selection.index;
  }
  fn raySeedDirect(slot:u32,serial:u32)->RayDirectSeed {
    var result:RayDirectSeed;result.kind=CACHE_NONE;result.receiver=CACHE_NONE;
    counter=frame.counter;layer=0u;${gi ? 'if giParameters.paused!=0u{return result;}' : ''}
    if frame.retainedOnly!=0u{return result;}
    let at=slot*${words}u;
    let selection=RayTarget(rescueInput.fresh[at],rescueInput.fresh[at+1u],serial+1u);
    if selection.kind==CACHE_NONE{return result;}
    var pixel=vec2u(selection.index%viewport.x,(selection.index/viewport.x)%viewport.y);
    var sample:HistorySample;var receiver=CACHE_NONE;
    if selection.kind==1u{
      receiver=rayRefinementSlot(selection.index);if receiver==CACHE_NONE{return result;}
      sample=auxSparseDecode(pointPoolReadRecord(selection.index,${words}u));
    }
    if selection.kind!=2u{beginSampling(pixel,0u,${SamplingPass.Camera}u,serial);}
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
      var uv=sample2D(${SampleDimension.Film}u);
      ${
        film
          ? `if selection.kind==4u{
        let i=selection.index;
        let index=u32(rescueInput.film[4u*i+3u]);
        let key=rayTargetHash(sampling.sequence.x^rayTargetHash(i)^0x914c25cbu);
        let shift=rayTargetHash(key^rayTargetHash(index>>8u));
        var cell=vec2u(0);
        for(var j=0u;j<4u;j++){
          cell=2u*cell+((vec2u(index^shift)>>vec2u(2u*j,2u*j+1u))&vec2u(1));
        }
        let offset=key^(index*0x9e3779b9u);
        uv=(vec2f(cell)+vec2f(rayTargetUnit(offset),rayTargetUnit(offset^0x68bc21ebu)))/16.;
      }`
          : ''
      }
      let film=cameraSampleFilm(pixel,uv,${s.camera.jitterStrength});
      result.ray=cameraRay(film,viewMatrix);
    }
    result.direction=sample.direction;result.pdf=sample.directionPDF;
    result.outgoing=sample.directionOutgoing;result.transport=sample.directionTransport;
    result.kind=selection.kind;result.receiver=receiver;return result;
  }
  fn raySeedTarget(slot:u32,serial:u32)->bool {
    let initial=raySeedDirect(slot,serial);if initial.kind==CACHE_NONE{return false;}
    rayJob.selected=initial.receiver;rayJob.data.metadata=vec4u(initial.kind,0u,seed,viewport.y);
    if initial.point.w==1.{
      var sample:HistorySample;sample.position=initial.point.xyz;sample.faceIdx=initial.identity.x;sample.objectIdx=initial.identity.y;sample.frontFace=initial.identity.z;
      sample.direction=initial.direction;sample.directionPDF=initial.pdf;
      sample.directionOutgoing=initial.outgoing;sample.directionTransport=initial.transport;
      ${gi ? 'sample.gi.flags=initial.identity.w;' : ''}
      rayUseSurface(slot,sample);
    }else{rayJob.data.ray=initial.ray;}
    ${
      gi
        ? `// Only camera jobs and refinements of front-view receivers
    // originate feedback. Discovery elsewhere must not self-promote.
    if initial.kind==1u{
      let mark=pointPoolLoad(pointPool.capacity*${words}u+(initial.receiver&0x7fffffffu));
      rayJob.data.interval.w=select(0.,1.,(mark&0x1f0u)==0u);
    }`
        : ''
    }
    return true;
  }
  ${gi || reconnect ? receiverEstimate(native, words, residuals) : ''}
  fn rayCachedRadiance(hit:BVHIntersectionResult,ray:Ray)->RayCachedRadiance{
    var result:RayCachedRadiance;
    ${
      gi
        ? `if !hit.hit||frame.counter==0u{return result;}
    ${patchStencil(
      native,
      `if pointPoolRecordWord(id,${fields.direction + 7}u)<2u{continue;}
            // A joint five-sigma ellipsoid lies inside each marginal's
            // five-sigma interval. Cull before decoding full covariance.
            let mean=${patchLayout(words).mean}u;
            let cov=${patchLayout(words).covariance}u;
            let uv=bitcast<vec2f>(vec2u(pointPoolRecordWord(id,mean),pointPoolRecordWord(id,mean+1u)));
            let variance=bitcast<vec2f>(vec2u(pointPoolRecordWord(id,cov),pointPoolRecordWord(id,cov+10u)));
            let duv=query.xy-uv;
            if any(duv*duv>25.*(variance+vec2f(1e-6))){continue;}
            let s=auxSparseDecode(pointPoolReadRecord(id,${words}u));
            if s.birth==0u||s.gi.lastUpdate==0u||!patchSupports(s,-ray.dir){continue;}
            let fit=patchFit(s,query,true,mat2x4f(),true);
            let w=s.patchEvidence*fit.w;
            if !(w>0.){continue;}
            var indirect=max(vec3f(0),s.directionTransport+s.patchGain*(fit.rgb-s.contribution));
            ${residuals ? 'indirect=max(vec3f(0),residualPatch(id,s,s.directionDirect+indirect)-s.directionDirect);' : ''}
            if !all(abs(indirect)<vec3f(1e18)){continue;}
            sum+=w*indirect;mass+=w;`
    )}
    // A lone marginal fit can have negligible likelihood even when
    // its normalized mixture weight is one. Give a fresh observation
    // one unit of evidence so weak fits keep receiving traced suffixes.
    if mass>0.&&all(abs(sum)<vec3f(f32max))&&independent1D(${SampleDimension.CacheReuse}u)<mass/(mass+1.){
      result.found=true;result.radiance=sum/mass;
    }`
        : ''
    }
    return result;
  }
  fn rayReleaseObservation(kind:u32,serial:u32){let pixel=sampleContext.pixel;rayReleaseTarget(RayTarget(kind,pixel.x+pixel.y*viewport.x,serial+1u));}
  fn rayPublishVertex(slot:u32,vertex:u32,kind:u32,receiver:u32,serial:u32,point:vec4f,identity:vec4u,value:vec3f,direction:vec3f,pdf:f32,direct:vec3f,outgoing:vec3f,transport:vec3f){
    counter=frame.counter;
    if !all(abs(value)<vec3f(1e18))||!all(abs(direct)<vec3f(1e18))||!all(abs(transport)<vec3f(1e16)){return;}
    var sample:HistorySample;sample.position=point.xyz;sample.faceIdx=identity.x;sample.objectIdx=identity.y;
    sample.frontFace=identity.z;sample.direction=direction;sample.directionPDF=pdf;
    sample.directionDirect=direct;sample.directionOutgoing=outgoing;
    sample.contribution=value;sample.weight=1.;sample.birth=frame.counter+1u;
    sample.priority=0u;
    sample=patchObserve(sample,transport);
    ${gi ? `sample.giError=1.;sample.gi=GIState(1u,frame.counter+1u,0u,identity.w|select(0u,${GISampleFlags.Secondary}u,vertex>0u||kind==2u));` : ''}
    if vertex==0u&&receiver!=CACHE_NONE{
      let index=receiver&0x7fffffffu;
      let old=auxSparseDecode(pointPoolReadRecord(index,${words}u));
      // A refinement samples the same receiver. The random incident
      // direction, Fresnel branch and even zero-throughput outcomes are
      // observations of that receiver, never admission criteria.
      if patchSurface(old,sample)&&all(old.position==sample.position){
        sample.directionObservations=SPECULAR_UPDATE|(index+1u);sample.birth=old.birth;
      }
    }
    let destination=select(${capacity}u+slot*${Math.max(1, vertices - 1)}u+vertex-1u,slot,vertex==0u);
    rescueWriteFresh(destination,sample);
  }
  fn rayPublishObservation(slot:u32){
    let job=rayJob.data;
    ${
      film
        ? `// Complete camera radiance before any admission, including misses.
    if job.metadata.x==4u&&all(abs(job.terminal.xyz)<vec3f(1e18)){
      let at=4u*(sampleContext.pixel.x+sampleContext.pixel.y*viewport.x);
      let count=rescueInput.film[at+3u]+1.;
      for(var ch=0u;ch<3u;ch++){
        let mean=rescueInput.film[at+ch];
        rescueInput.film[at+ch]=mean+(job.terminal[ch]-mean)/count;
      }
      rescueInput.film[at+3u]=count;
    }`
        : ''
    }
    rayReleaseObservation(job.metadata.x,rayJob.serial);
    for(var vertex=0u;vertex<job.stage.w;vertex++){
      let v=job.vertices[vertex];if !(abs(v.edge.w)>0.){continue;}rayPublishVertex(slot,vertex,job.metadata.x,rayJob.selected,rayJob.serial,v.point,v.identity,v.local.xyz,directionalUnpack(vec2f(v.local.w,v.emission.w)),v.edge.w,v.emission.xyz,v.outgoing.xyz,v.transport.xyz);
    }
  }
  fn rayAtomicOutput(pixel:u32,channel:u32,value:f32){
    let at=pixel*3u+channel;var old=atomicLoad(&rayPriorities.freshColors[at]);
    loop{let sum=bitcast<f32>(old)+value;if !(abs(sum)<f32max){return;}let result=atomicCompareExchangeWeak(&rayPriorities.freshColors[at],old,bitcast<u32>(sum));if result.exchanged{return;}old=result.old_value;}
  }
  fn rayStoreFresh(pixel:u32,value:vec3f,sample:HistorySample){
    for(var channel=0u;channel<3u;channel++){rayAtomicOutput(pixel,channel,value[channel]);}
    // All readers run in later passes. Exactly one invocation sees zero
    // across the frame, even when several batches hit the same pixel.
    if atomicAdd(&rayPriorities.freshCounts[pixel],1u)==0u{
      let at=pixel*5u;
      for(var k=0u;k<3u;k++){rayPriorities.freshGeometry[at+k]=bitcast<u32>(sample.position[k]);}
      rayPriorities.freshGeometry[at+3u]=sample.faceIdx;
      rayPriorities.freshGeometry[at+4u]=sample.objectIdx|(sample.frontFace<<31u);
    }
  }
  @compute @workgroup_size(64) fn rayAccumulateFresh(@builtin(global_invocation_id) id:vec3u){
    let fresh=rescueInvocation(id);if fresh>=${capacity * vertices}u{return;}
    if rescueInput.fresh[fresh*${cacheRecordWords(s)}u+8u]==0u{return;}
    let sample=rescueFresh(fresh);if !rescueValid(sample){return;}
    if (sample.directionObservations&SPECULAR_UPDATE)!=0u||!directionalEligible(sample){return;}
    counter=frame.counter;let projected=projectHistorySample(sample);
    if projected.z<=0.||any(projected.xy<vec2f(0))||any(projected.xy>=viewportf)||!all(abs(projected)<vec3f(f32max)){return;}
    let xy=vec2u(floor(projected.xy));let pixel=xy.x+xy.y*viewport.x;

    // Earlier batches may still have pressure counts in the inverse column.
    ${singleDisplay ? 'if atomicLoad(&rescueInput.stats[10])!=0u&&atomicLoad(&rescueInput.inverse[pixel])!=CACHE_NONE{return;}' : ''}
    ${singleDisplay ? 'cacheDisplayLayer=displayPeel(xy);if cacheDisplayLayer==CACHE_NONE||visibleSampleLayer(sample,CACHE_NONE)!=cacheDisplayLayer{return;}' : 'if visibleSampleLayer(sample,CACHE_NONE)!=0u{return;}'}
    let value=directionalPresented(sample);
    rayStoreFresh(pixel,value,sample);
  }
  ${
    singleDisplay
      ? `
  ${
    reconnect
      ? mirrorPresentation +
        `
  // Keep traversal out of the common neighbour kernel. A successful
  // reconnection supersedes the estimate. Fresh samples carry a sentinel
  // and projected observations carry an ID, so both keep priority.
  @compute @workgroup_size(${tile || '64'}) fn ${mirror}(@builtin(global_invocation_id) id:vec3u){
    ${
      queued
        ? `let i=rescueInvocation(id);
    if i>=atomicLoad(&rayPriorities.mirror[3]){return;}
    let pixel=bitcast<u32>(rayPriorities.weights[rayTreeWord(0u,2u)+i])-0x3f800000u;`
        : `${tile ? 'if any(id.xy>=viewport){return;}let pixel=id.x+id.y*viewport.x;' : 'let pixel=rescueInvocation(id);'}
    if frame.counter==0u||pixel>=viewport.x*viewport.y{return;}
    if atomicLoad(&rescueInput.inverse[pixel])!=CACHE_NONE{return;}
    ${film ? 'if rescueInput.film[4u*pixel+3u]>0.{return;}' : ''}`
    }
    let xy=vec2u(pixel%viewport.x,pixel/viewport.x);
    let peel=displayPeel(xy);if peel==CACHE_NONE{return;}
    let surface=primaryRasterSurface(xy,peel);if surface.object==MISS_OBJECT{return;}
    ${
      queued
        ? ''
        : `let material=materials[faces[surface.face].materialIdx];
    if !(${eligible}){return;}`
    }
      let mirror=mirrorEstimate(surface,xy);
      if mirror.w>0.{textureStore(imageTexture,xy,0,mirror);}
  }`
      : ''
  }
  ${tiled ? patchTileIndex : ''}
  fn rayPointVec3(point:u32,offset:u32)->vec3f{
    return bitcast<vec3f>(vec3u(pointPoolRecordWord(point,offset),pointPoolRecordWord(point,offset+1u),pointPoolRecordWord(point,offset+2u)));
  }
    ${
      enqueue
        ? `
  fn rayEnqueueMirror(xy:vec2u,surface:RasterSurface){
    // Only uncovered pixels reach this function. Camera priority leaves are
    // dead after tracing. Reuse them as a list with one entry per pixel.
    let material=materials[faces[surface.face].materialIdx];
    if frame.counter!=0u&&(${eligible}){
      let i=atomicAdd(&rayPriorities.mirror[3],1u);
      // Bias the bits to store a normal float even for small pixel indices.
      rayPriorities.weights[rayTreeWord(0u,2u)+i]=bitcast<f32>(0x3f800000u+xy.x+viewport.x*xy.y);
      if i%64u==0u{
        let group=i/64u;
        if group<256u{atomicMax(&rayPriorities.mirror[0],group+1u);}
        if group%256u==0u{atomicMax(&rayPriorities.mirror[1],group/256u+1u);}
        if group==0u{atomicStore(&rayPriorities.mirror[2],1u);}
      }
    }
  }`
        : ''
    }
  fn rayPatchEstimate(xy:vec2u)->vec4f{
    let peel=displayPeel(xy);if peel==CACHE_NONE{return vec4f(0);}
    let surface=primaryRasterSurface(xy,peel);if surface.object==MISS_OBJECT{return vec4f(0);}
    ${enqueue ? 'rayEnqueueMirror(xy,surface);' : ''}
    let wo=normalize(viewMatrix[3].xyz-surface.position);
    let front=u32(dot(surface.normal,wo)>0.);
    ${
      tiled
        ? `
    // Gather the four tiles nearest to this pixel. Try the immediate
    // neighbours first, keeping their kernel independent of tile alignment.
    let grid=(viewport+3u)/4u;
    let first=vec2i((xy+2u)/4u)-vec2i(1);
    var near=vec2u(0);var far=vec2u(0);
    for(var tile=0u;tile<4u;tile++){
      let coord=vec2u(first+vec2i(i32(tile%2u),i32(tile/2u)));
      if any(coord>=grid){continue;}
      var bits=u32(rayPriorities.weights[rayTreeWord(0u,2u)+coord.x+coord.y*grid.x]);
      while bits!=0u{
        let b=firstTrailingBit(bits);bits&=bits-1u;
        let d=abs(vec2i(4u*coord+vec2u(b%4u,b/4u))-vec2i(xy));
        let bit=1u<<((tile%2u)*16u+b);
        if max(d.x,d.y)<=1{near[tile/2u]|=bit;}
        else{far[tile/2u]|=bit;}
      }
    }
    for(var step=1u;step<=4u;step*=4u){
      var total=0.;var color=vec3f(0.);
      var candidates=select(near,far,step==4u);
      while any(candidates!=vec2u(0)){
        let word=u32(candidates.x==0u);
        let b=firstTrailingBit(candidates[word]);
        candidates[word]&=candidates[word]-1u;
        let p=vec2u(first*4+vec2i(i32(b/16u*4u+b%4u),i32(word*4u+b%16u/4u)));
        let offset=vec2i(p)-vec2i(xy);`
        : `
    let limit=min(32u,max(viewport.x,viewport.y));
    for(var step=1u;step<=limit;step*=2u){
      var total=0.;var color=vec3f(0.);
      // Only the gather pass publishes point IDs. Concurrent fresh writes
      // change NONE to another sentinel, so IDs are stable across both reads.
      // Form the candidate set before running any regressions. Process the
      // lowest bit first to keep the original accumulation order.
      var candidates=0u;
      for(var j=0;j<9;j++){
        if j==4{continue;}
        let p=vec2u(vec2i(xy)+vec2i(j%3-1,j/3-1)*i32(step));
        if all(p<viewport)&&atomicLoad(&rescueInput.inverse[p.x+p.y*viewport.x])<pointPool.capacity{
          candidates|=1u<<u32(j);
        }
      }
      while candidates!=0u{
        let i=i32(firstTrailingBit(candidates));
        candidates&=candidates-1u;
        let offset=vec2i(i%3-1,i/3-1)*i32(step);
        let p=vec2u(vec2i(xy)+offset);`
    }
        let point=atomicLoad(&rescueInput.inverse[p.x+p.y*viewport.x]);
        // Check the packed object and side
        // before loading the patch. Singletons have no regression term at
        // either the query or the anchor used for residual calibration.
        if pointPoolRecordWord(point,7u)!=(surface.object|(front<<31u)){continue;}
        var s:HistorySample;
        s.directionUpdates=pointPoolRecordWord(point,${patch.direction + 7}u);
        if s.directionUpdates==0u{continue;}
        s.directionPDF=bitcast<f32>(pointPoolRecordWord(point,${patch.direction + 3}u));
        s.directionOutgoing=rayPointVec3(point,${patch.direction + 8}u);
        if !patchSupports(s,wo){continue;}
        ${defer ? '' : 'if s.directionUpdates==1u{'}
          s.position=rayPointVec3(point,0u);s.objectIdx=surface.object;
          s.faceIdx=pointPoolRecordWord(point,3u);
          s.directionDirect=rayPointVec3(point,${patch.direction + 4}u);
          s.directionTransport=rayPointVec3(point,${patch.direction + 11}u);
          s.patchEvidence=bitcast<f32>(pointPoolRecordWord(point,${patch.evidence}u));
          let mean=${patch.mean}u;let cov=${patch.covariance}u;
          s.patchMean[0]=bitcast<f32>(pointPoolRecordWord(point,mean));
          s.patchMean[1]=bitcast<f32>(pointPoolRecordWord(point,mean+1u));
          s.patchCov[0]=bitcast<f32>(pointPoolRecordWord(point,cov));
          s.patchCov[1]=bitcast<f32>(pointPoolRecordWord(point,cov+1u));
          s.patchCov[10]=bitcast<f32>(pointPoolRecordWord(point,cov+10u));
        ${defer ? '' : `}else{s=auxSparseDecode(pointPoolReadRecord(point,${words}u));}`}
        if s.faceIdx!=surface.face{
          // Allow a triangulation seam on the same planar material.
          if faces[s.faceIdx].materialIdx!=faces[surface.face].materialIdx{continue;}
          let normal=worldNormalForGeometry(Geometry(s.position,1.,s.faceIdx,s.objectIdx));
          if dot(normal,surface.normal)<.99999||abs(dot(s.position-surface.position,surface.normal))>1e-5*max(1.,length(surface.position)){continue;}
        }
        let uv=patchUV(surface.position,s.faceIdx,s.objectIdx);
        let d=uv-vec2f(s.patchMean[0],s.patchMean[1]);
        // Whiten the displacement using the regularized 2D marginal.
        // A singleton has a one-pixel footprint, widened only in sparse areas.
        let radius2=dot(vec2f(offset),vec2f(offset));
        let delta=uv-patchUV(s.position,s.faceIdx,s.objectIdx);
        let pixelVar=max(1e-16,dot(delta,delta)/radius2);
        let h=pixelVar*f32(step*step);
        let xx=h+s.patchCov[0];let regression=s.patchCov[1]/xx;
        let yy=h+max(0.,s.patchCov[10]-regression*s.patchCov[1]);
        let dy=d.y-regression*d.x;
        let distance2=d.x*d.x/xx+dy*dy/yy;
        let weight=exp(-.5*distance2)*s.patchEvidence*h/sqrt(xx*yy);
        if !(weight>0.){continue;}
        ${
          defer
            ? `if s.directionUpdates>1u{
          ${narrow ? outgoingMoments(patch) : `s=auxSparseDecode(pointPoolReadRecord(point,${words}u));`}
        }`
            : ''
        }
        var value=patchRadiance(s,surface.position,wo);
        ${residuals ? 'value=residualPatch(point,s,value);' : ''}
        if !all(abs(value)<vec3f(1e30)){continue;}
        color+=weight*value;total+=weight;
      }
      if total>0.{return vec4f(color/total,1.);}
    }
    return vec4f(0);
  }`
      : ''
  }
  @compute @workgroup_size(64) fn ${compose}(@builtin(global_invocation_id) id:vec3u){
    let pixel=rescueInvocation(id);if pixel>=viewport.x*viewport.y{return;}
    let xy=vec2u(pixel%viewport.x,pixel/viewport.x);
    if atomicLoad(&rescueInput.inverse[pixel])!=CACHE_NONE{return;}
    ${film ? `if rescueInput.film[4u*pixel+3u]>0.{return;}` : ''}
    let count=atomicLoad(&rayPriorities.freshCounts[pixel]);
    if count==0u{
      ${
        singleDisplay
          ? `let estimate=rayPatchEstimate(xy);
      if estimate.w>0.{textureStore(imageTexture,xy,0,estimate);}`
          : ''
      }
      return;
    }
    let color=vec3f(bitcast<f32>(atomicLoad(&rayPriorities.freshColors[pixel*3u])),bitcast<f32>(atomicLoad(&rayPriorities.freshColors[pixel*3u+1u])),bitcast<f32>(atomicLoad(&rayPriorities.freshColors[pixel*3u+2u])));
    textureStore(imageTexture,xy,0,vec4f(color,f32(count)));
    // A real fresh observation can be displayed without a retained source.
    // Distinguish it from a hole while preserving the geometry fallback.
    atomicStore(&rescueInput.inverse[pixel],0xfffffffeu);
  }
  `;
}
