import {
  ProjectionType,
  SampleRetention,
  usesLegacyGI,
  usesDirectionalPBR,
  viewportSampleCapacity,
  type RendererSettings,
} from '../store';
import { sampleRetentionWGSL } from './sampleHistory';
import { GI_WORKGROUP_SIZE } from './giAccumulation';
import { SamplingPass, SampleDimension } from '../sampling/types';
/** Backward gather of immutable records, followed by sampling/reconstruction. */
export default (
  settings: RendererSettings,
  secondary = false,
  raster = false
) =>
  /* wgsl */ `
  ${sampleRetentionWGSL(viewportSampleCapacity(settings), settings.gBuffer.policy, settings.gBuffer.samples)}

  fn visibleSampleLayer(s: HistorySample, oldLayer: u32) -> u32 {
    ${usesDirectionalPBR(settings) ? 'if s.objectIdx!=MISS_OBJECT&&!directionalEligible(s){return 0xffffffffu;}' : ''}
    return visibleSampleLayerGeometry(s,oldLayer);
  }
  fn visibleSampleLayerGeometry(s: HistorySample, oldLayer: u32) -> u32 {
    ${
      secondary
        ? `// Only current-frame primary misses participate in AA; none are retained.
    if s.objectIdx==MISS_OBJECT{return select(0xffffffffu,0u,s.birth==counter+1u&&s.faceIdx==0u);}`
        : ''
    }
    // Static geometry and an unchanged camera cannot change visibility.
    if frame.motion == 0u && s.birth <= counter && oldLayer < ${settings.gBuffer.layers}u { return oldLayer; }
    let background = s.objectIdx == MISS_OBJECT;
    let lens=${settings.camera.circleOfConfusion > 0 ? `s.lens*${settings.camera.circleOfConfusion}` : 'vec2f(0)'};
    var origin = (viewMatrix * vec4f(lens+jitter / viewportf, 0, 1)).xyz;
    var direction = normalize(s.position - origin);
    if background { direction = s.position; }
    ${
      settings.camera.projectionType === ProjectionType.Orthographic
        ? `
    let cameraDirection=normalize(vec3f(-lens,-${settings.camera.focusDistance}));
    direction = normalize((viewMatrix * vec4f(cameraDirection, 0)).xyz);
    let cameraZ = (viewInvMatrix * vec4f(s.position, 1)).z;
    origin = s.position - direction * (cameraZ/cameraDirection.z);`
        : ''
    }
    let ray = Ray(origin, direction);
    if !background {
      let normal = worldNormalForGeometry(Geometry(s.position, 1.0, s.faceIdx, s.objectIdx));
      if materials[faces[s.faceIdx].materialIdx].doubleSided!=0u&&u32(dot(normal, ray.dir) < 0.0) != s.frontFace { return 0xffffffffu; }
    }

    var interval = primaryCameraInterval(ray);
    // FINITE_VISIBILITY_BOUND_BEGIN
    // The point already supplies a finite search endpoint. Leave room for
    // normalized-ray, instance-transform and slab rounding; this margin only
    // prunes traversal and never relaxes the identity/position test below.
    let cameraMaximum = interval.max;
    var candidateDistance = 0.;
    var candidateTolerance = 0.;
    var candidateBand = 0.;
    var finiteCapped = false;
    if !background {
      candidateDistance = distance(s.position, origin);
      candidateTolerance = max(${settings.reprojection.pointAccuracy}, 2e-6 * max(1.0, length(s.position)));
      let nextDistance = bitcast<f32>(min(bitcast<u32>(candidateDistance) + 1u, 0x7f7fffffu));
      candidateBand = 8. * candidateTolerance + 8. * (nextDistance - candidateDistance);
      if candidateDistance < f32max && candidateBand < f32max {
        interval.max = min(cameraMaximum, candidateDistance + candidateBand);
        finiteCapped = interval.max < cameraMaximum;
      }
    }
    // FINITE_VISIBILITY_BOUND_END
    for (var l = 0u; l < ${settings.gBuffer.layers}u; l++) {

      var hit = primaryScene(ray, interval);
      // FINITE_VISIBILITY_RETRY_BEGIN
      // A finite bound can expose BVH slab roundoff even when the exact
      // triangle would intersect. Retry a missing query, or an unexplained
      // endpoint-band hit, at the original range and keep it for later peels.
      if finiteCapped {
        var retry = !hit.hit;
        if hit.hit && hit.barycentric.x >= candidateDistance - candidateBand {
          retry = hit.objectIdx != s.objectIdx || hit.faceIdx != s.faceIdx;
          if !retry {
            let p = ray.pos + ray.dir * hit.barycentric.x;
            retry = distance(p, s.position) > candidateTolerance;
          }
        }
        if retry {
          interval.max = cameraMaximum;
          finiteCapped = false;
          hit = primaryScene(ray, interval);
        }
      }
      // FINITE_VISIBILITY_RETRY_END
      if !hit.hit {
        if background && l <= s.faceIdx { return s.faceIdx; }
        return 0xffffffffu;
      }
      if !background && hit.objectIdx == s.objectIdx && hit.faceIdx == s.faceIdx {
        let p = ray.pos + ray.dir * hit.barycentric.x;
        let tolerance = max(${settings.reprojection.pointAccuracy}, 2e-6 * max(1.0, length(s.position)));
        if distance(p, s.position) <= tolerance { return l; }
      }
      interval.min = hit.barycentric.x + 0.00001;
    }
    return 0xffffffffu;
  }

  // One current-frame surface lookup per pixel/layer supplies the depth needed
  // for backward projection. Cached candidates need no rays unless requested.
  struct ReprojectionAnchor {sample:HistorySample,normal:vec3f}
  fn historyAnchor(pixel:vec2u)->ReprojectionAnchor {
    ${
      raster
        ? `let surface=primaryRasterSurface(pixel,layer);var anchor:HistorySample;
    anchor.position=surface.position;anchor.faceIdx=surface.face;anchor.objectIdx=surface.object;
    var normal=surface.normal;
    if surface.object!=MISS_OBJECT{let ray=cameraRay(vec2f(pixel)+.5,viewMatrix);anchor.frontFace=u32(dot(normal,ray.dir)<0.0);if materials[faces[surface.face].materialIdx].doubleSided!=0u{normal*=select(-1.,1.,anchor.frontFace!=0u);}}
    return ReprojectionAnchor(anchor,normal);`
        : `
    beginSampling(pixel,layer,${SamplingPass.Reprojection}u,0u);
    let film=cameraSampleFilm(pixel,sample2D(${SampleDimension.Film}u),${settings.camera.jitterStrength});
    let ray=cameraRay(film,viewMatrix);
    var hit=scene(ray,Interval(${settings.camera.near},${settings.camera.far}));
    for(var peel=0u;peel<layer;peel++) {
      if !hit.hit {break;}
      hit=scene(ray,Interval(hit.barycentric.x+0.00001,${settings.camera.far}));
    }
    var anchor:HistorySample;
    anchor.position=select(ray.dir,ray.pos+ray.dir*hit.barycentric.x,hit.hit);
    anchor.objectIdx=select(MISS_OBJECT,hit.objectIdx,hit.hit);
    anchor.faceIdx=select(layer,hit.faceIdx,hit.hit);
    var normal=vec3f(0);
    if hit.hit {
      normal=worldNormalForGeometry(Geometry(anchor.position,1.0,hit.faceIdx,hit.objectIdx));
      anchor.frontFace=u32(dot(normal,ray.dir)<0.0);
      normal*=select(-1.0,1.0,anchor.frontFace!=0u);
    }
    ${settings.camera.circleOfConfusion > 0 ? 'anchor.lens=cameraLens;' : ''}
    return ReprojectionAnchor(anchor,normal);
`
    }

  }

  // Pixel ownership alone cannot assign a depth layer. Reject a different
  // surface inside the same instance using the already traced layer anchor.
  // Neighboring triangles may form one smooth surface, so allow a normal wedge
  // rather than requiring an identical triangle ID. No visibility ray is added.
  fn matchesLayerSurface(s:HistorySample,layerAnchor:ReprojectionAnchor)->bool {
    let anchor=layerAnchor.sample;
    if s.objectIdx!=anchor.objectIdx{return false;}
    // A direction has no finite depth. Keep its originating camera peel as
    // the owner instead of cloning one observation into every empty layer.
    if anchor.objectIdx==MISS_OBJECT{return s.faceIdx==anchor.faceIdx;}
    let twoSided=materials[faces[s.faceIdx].materialIdx].doubleSided!=0u;
    if s.faceIdx==anchor.faceIdx{return !twoSided||s.frontFace==anchor.frontFace;}
    let normal=worldNormalForGeometry(Geometry(s.position,1.0,s.faceIdx,s.objectIdx))*select(1.0,-1.0,twoSided&&s.frontFace==0u);
    let agreement=dot(normal,layerAnchor.normal);
    if agreement<0.5{return false;}
    let delta=s.position-anchor.position;
    let tolerance=max(f32(${settings.reprojection.pointAccuracy}),2e-6*max(1.0,length(anchor.position)));
    // Measure the footprint on the anchor's tangent plane, not the candidate's
    // full displacement. Depth behind a grazing surface must not enlarge its
    // own acceptance tolerance and admit another peeled layer of the same mesh.
    let lens=${settings.camera.circleOfConfusion > 0 ? `s.lens*${settings.camera.circleOfConfusion}` : 'vec2f(0)'};
    let origin=(viewMatrix*vec4f(lens+jitter/viewportf,0,1)).xyz;
    let direction=${settings.camera.projectionType === ProjectionType.Orthographic ? `normalize((viewMatrix*vec4f(-lens,-${settings.camera.focusDistance},0)).xyz)` : 'normalize(s.position-origin)'};
    let denominator=dot(direction,layerAnchor.normal);
    if abs(denominator)<1e-6{return false;}
    let onPlane=delta-direction*(dot(delta,layerAnchor.normal)/denominator);
    let curvature=length(onPlane)*sqrt(max(0.0,1.0-agreement*agreement));
    return abs(dot(delta,layerAnchor.normal))<=tolerance+curvature;
  }

  @compute @workgroup_size(${usesLegacyGI(settings) ? GI_WORKGROUP_SIZE : 16}, ${usesLegacyGI(settings) ? GI_WORKGROUP_SIZE : 16})
  fn main(@builtin(global_invocation_id) globalId: vec3u) {
    let pixel = globalId.xy + frame.offset;
    if any(pixel >= viewport) { return; }
    layer = globalId.z;
    counter = frame.counter;
    let idx = pixel.x + pixel.y * viewport.x + layer * viewport.x * viewport.y;
    var selected: array<HistorySample, ${viewportSampleCapacity(settings)}>;
    var count = 0u;

    rng_state = seed + idx;
    ${usesLegacyGI(settings) ? 'var visibleHistory=0u;' : ''}

    ${
      secondary
        ? 'rescueLoadPrimary(idx,&selected,&count);'
        : `    // Static buckets retain their own records without projection or visibility work.
    if counter > 0u {
      if frame.motion==0u {
        for(var i=0u;i<SAMPLE_CAPACITY;i++) {
          let slot=idx*SAMPLE_CAPACITY+i;
          if previousSampleBirth(slot)==0u {continue;}
          var s=loadPreviousSample(slot);
          ${usesLegacyGI(settings) ? 'if s.birth!=0u&&!all(abs(s.contribution)<vec3f(3.402823e38)){continue;}' : ''}
          ${usesLegacyGI(settings) ? 'giRetainReference' : 'retainSample'}(&selected,&count,s);
        }
        ${usesLegacyGI(settings) ? 'giTryPending(&selected,&count,idx,pixel,layer);' : ''}
      }else{
        let layerAnchor=historyAnchor(pixel);
        let anchor=layerAnchor.sample;
        let previous=projectHistorySampleInView(anchor,previousViewInvMatrix);
        let radius=f32(${settings.reprojection.searchRadius});
        if previous.z>0.0&&all(previous.xy>=-vec2f(radius))&&all(previous.xy<viewportf+vec2f(radius)) {
          let center=vec2i(floor(previous.xy));
          let searchMin=vec2i(floor(previous.xy-vec2f(radius)));
          let searchMax=vec2i(floor(previous.xy+vec2f(radius)));
          ${
            !settings.reprojection.visibilityCheck
              ? `
          // A pixel can contain several visible surfaces. The stochastic anchor
          // is only a cheap guide, not proof that another subpixel hit is hidden.
          // If its approximate match leaves a hole, retry exact layer assignment
          // for the same projected candidates; populated buckets need no retry.
          for(var gatherAttempt=0u;gatherAttempt<2u;gatherAttempt++) {
            if gatherAttempt==1u&&count>0u{break;}`
              : ''
          }
          // Prefer the corresponding old pixel. Neighbors fill vacancies rather
          // than replacing a full bucket with an older, more distant population.
          for(var ring=0i;ring<=${Math.ceil(settings.reprojection.searchRadius)}i;ring++) {
            if count>=SAMPLE_CAPACITY {break;}
            for(var y=-ring;y<=ring;y++) {
              for(var x=-ring;x<=ring;x++) {
                if max(abs(x),abs(y))!=ring {continue;}
                let oldPixel=center+vec2i(x,y);
                if any(oldPixel<vec2i(0))||any(oldPixel>=vec2i(viewport)){continue;}
                if any(oldPixel<searchMin)||any(oldPixel>searchMax){continue;}
                for(var oldLayer=0u;oldLayer<${settings.gBuffer.layers}u;oldLayer++) {
                  let bucket=u32(oldPixel.x)+u32(oldPixel.y)*viewport.x+oldLayer*viewport.x*viewport.y;
                  for(var i=0u;i<SAMPLE_CAPACITY;i++) {
                    let slot=bucket*SAMPLE_CAPACITY+i;
                    if previousSampleBirth(slot)==0u {continue;}
                    var s=loadPreviousGeometry(slot);
                    let projected=projectHistorySample(s);
                    if !all(abs(projected)<vec3f(3.402823e38))||!(projected.z>0.0)||!all(projected.xy>=vec2f(0))||!all(projected.xy<viewportf){

                      continue;
                    }
                    // Search neighboring source buckets, but never duplicate a
                    // sample into adjacent destination pixels. Pixel footprints
                    // are half-open, so each retained point has one owner.
                    if any(vec2u(floor(projected.xy))!=pixel){continue;}
                    // Most neighboring records belong to another output pixel.
                    // Reject them before fetching triangle normals or testing a
                    // tangent-plane match; keep the same surface/visibility rules.
                    ${settings.reprojection.visibilityCheck ? '' : 'if gatherAttempt==0u&&!matchesLayerSurface(s,layerAnchor){continue;}'}

                    ${
                      settings.reprojection.visibilityCheck
                        ? `if visibleSampleLayer(s,oldLayer)!=layer {

                      continue;
                    }`
                        : `if gatherAttempt==1u&&visibleSampleLayer(s,oldLayer)!=layer {

                      continue;
                    }`
                    }
                    s.contribution=loadPreviousRadiance(slot);
                    ${usesLegacyGI(settings) ? 'if !all(abs(s.contribution)<vec3f(3.402823e38)){continue;}s.gi=previousHistory.states[previousNodeSlot(slot)];s.gi.flags=previousHistory.states[slot].flags;visibleHistory++;' : ''}
                    ${usesLegacyGI(settings) ? 'giRetainReference' : 'retainSample'}(&selected,&count,s);
                  }
                  ${usesLegacyGI(settings) ? `${!settings.reprojection.visibilityCheck ? 'if gatherAttempt==0u{' : ''}giTryPending(&selected,&count,bucket,pixel,oldLayer);${!settings.reprojection.visibilityCheck ? '}' : ''}` : ''}
                }
              }
            }
          }
          ${!settings.reprojection.visibilityCheck ? '}' : ''}
        }
      }
    }
`
    }

    rng_state = seed + idx;
    if pixelRenders(pixel)&&!${settings.reprojection.debug} ${usesLegacyGI(settings) ? '&& (giParameters.paused==0u||counter==0u||frame.motion!=0u)' : ''} {
      for (var i = 0u; i < ${settings.gi.samplesPerBounce}u; i++) {
        ${usesLegacyGI(settings) && settings.camera.jitterStrength === 0 && settings.camera.circleOfConfusion === 0 ? 'if counter>0u&&frame.motion==0u&&giHasPrimary(&selected,count){break;}' : ''}
        ${settings.gBuffer.policy === SampleRetention.KeepFirst ? `${secondary ? `if rescueCoreSelected(idx,&selected,count)>=${settings.gBuffer.samples}u` : `if count >= ${settings.gBuffer.samples}u`} ${usesLegacyGI(settings) ? '&& giHasPrimary(&selected,count)' : ''} { break; }` : ''}
        beginSampling(pixel,layer,${SamplingPass.Camera}u,i);
        let film = cameraSampleFilm(pixel,sample2D(${SampleDimension.Film}u),${settings.camera.jitterStrength});
        let ray = cameraRay(film, viewMatrix);
        var hit: BVHIntersectionResult;
        let contribution = tracePath(&hit, ray);
        ${usesLegacyGI(settings) ? 'if !all(abs(contribution)<vec3f(3.402823e38)){continue;}' : ''}
        // For a miss, position stores the environment ray's world direction.
        let position = select(ray.dir, ray.pos + ray.dir * hit.barycentric.x, hit.hit);
        let object = select(MISS_OBJECT, hit.objectIdx, hit.hit);
        let face = select(layer, hit.faceIdx, hit.hit);
        var frontFace = 0u;
        if hit.hit {
          let normal = worldNormalForGeometry(Geometry(position, hit.barycentric.x, face, object));
          frontFace = u32(dot(normal, ray.dir) < 0.0);
        }
        let s = HistorySample(position, face, contribution, object,
          counter + 1u, ${settings.gBuffer.policy === SampleRetention.UniformReservoir ? 'random_1u()' : '0u'}, 1.0, frontFace${usesLegacyGI(settings) ? ',GIState(0u,0u,0u,' + (secondary ? 'giDisplayFlags(giTraceSunFlags,layer)' : 'giTraceSunFlags') + ')' + (secondary ? ',1.0' : '') : ''}${settings.camera.circleOfConfusion > 0 ? ',cameraLens' : ''});
        ${
          secondary
            ? `if !hit.hit{
          // A primary miss may contribute to this frame's silhouette AA.
          // Empty deeper peels produce neither observations nor cache records.
          if layer==0u{rescueObserveFresh(idx,i,s);}continue;
        }`
            : ''
        }

        ${secondary ? 'rescueObserveFresh(idx,i,s);rescueRetainFresh(idx,&selected,&count,s);' : usesLegacyGI(settings) ? 'giRetainPrimary(&selected,&count,s);' : 'retainFreshSample(&selected, &count, s);'}
      }
    }

    ${secondary ? 'rescueReleasePrimary(idx,&selected,count);' : ''}
    ${usesLegacyGI(settings) ? '// GI commit owns reconstruction after its frozen-field update.' : 'var sum=vec3f(0);var weight=0.0;'}
    ${usesLegacyGI(settings) ? 'var retainedHistory=0u;var freshPrimary=0u;' : ''}
    for (var i = 0u; i < SAMPLE_CAPACITY; i++) {
      ${usesLegacyGI(settings) ? 'if pixelRenders(pixel){selected[i]=giInitializeSample(selected[i],idx*SAMPLE_CAPACITY+i);}' : ''}
      storeCurrentSample(idx * SAMPLE_CAPACITY + i, selected[i]);
      ${usesLegacyGI(settings) ? 'if selected[i].birth!=0u{if selected[i].birth<=counter{retainedHistory++;}else if giPrimary(selected[i]){freshPrimary++;}}' : ''}
      ${
        !usesLegacyGI(settings)
          ? `if i < count {
        sum += selected[i].contribution * selected[i].weight;
        weight += selected[i].weight;
      }`
          : ''
      }
    }
    ${
      usesLegacyGI(settings)
        ? `
    if frame.motion!=0u&&counter>0u {



    }`
        : ''
    }
    ${
      !usesLegacyGI(settings)
        ? `
    textureStore(imageTexture, pixel, layer, vec4f(sum, weight));
    `
        : ''
    }

  }
`.replaceAll(
    'giHasPrimary(&selected,count)',
    secondary
      ? 'giHasPrimaryForCell(idx,&selected,count)'
      : 'giHasPrimary(&selected,count)'
  );
