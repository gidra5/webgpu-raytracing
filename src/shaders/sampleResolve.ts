import {
  ProjectionType,
  SampleRetention,
  usesLegacyGI,
  type RendererSettings,
} from '../store';
import { sampleRetentionWGSL } from './sampleHistory';
import { GI_WORKGROUP_SIZE } from './giAccumulation';
/** Backward gather of immutable records, followed by sampling/reconstruction. */
export default (settings: RendererSettings) => /* wgsl */ `
  ${sampleRetentionWGSL(settings.gBuffer.samples, settings.gBuffer.policy)}

  fn visibleSampleLayer(s: HistorySample, oldLayer: u32) -> u32 {
    // Static geometry and an unchanged camera cannot change visibility.
    if frame.motion == 0u && s.birth <= counter { return oldLayer; }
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
      if u32(dot(normal, ray.dir) < 0.0) != s.frontFace { return 0xffffffffu; }
    }

    var interval = Interval(${settings.camera.near}, ${settings.camera.far});
    for (var l = 0u; l < ${settings.gBuffer.layers}u; l++) {
      let hit = scene(ray, interval);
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
  fn historyAnchor(pixel:vec2u)->HistorySample {
    let film=vec2f(pixel)+vec2f(0.5)+(random_2()-0.5)*${settings.camera.jitterStrength};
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
    ${settings.camera.circleOfConfusion > 0 ? 'anchor.lens=cameraLens;' : ''}
    return anchor;
  }

  @compute @workgroup_size(${usesLegacyGI(settings) ? GI_WORKGROUP_SIZE : 16}, ${usesLegacyGI(settings) ? GI_WORKGROUP_SIZE : 16})
  fn main(@builtin(global_invocation_id) globalId: vec3u) {
    let pixel = globalId.xy + frame.offset;
    if any(pixel >= viewport) { return; }
    layer = globalId.z;
    counter = frame.counter;
    let idx = pixel.x + pixel.y * viewport.x + layer * viewport.x * viewport.y;
    var selected: array<HistorySample, ${settings.gBuffer.samples}>;
    var count = 0u;
    rng_state = seed + idx;
    ${usesLegacyGI(settings) ? 'var visibleHistory=0u;' : ''}

    // Static buckets retain their own records without projection or visibility work.
    if counter > 0u {
      if frame.motion==0u {
        for(var i=0u;i<SAMPLE_CAPACITY;i++) {
          let slot=idx*SAMPLE_CAPACITY+i;
          var s=previousHistory.samples[slot];
          ${usesLegacyGI(settings) ? 'if s.birth!=0u&&!all(abs(s.contribution)<vec3f(3.402823e38)){atomicAdd(&currentHistory.giMetrics[13],1u);continue;}' : ''}
          ${usesLegacyGI(settings) ? 's.gi.origin=slot+1u;' : ''}
          retainSample(&selected,&count,s);
        }
      }else{
        let anchor=historyAnchor(pixel);
        let previous=projectHistorySampleInView(anchor,previousViewInvMatrix);
        if previous.z>0.0&&all(previous.xy>=vec2f(-${settings.reprojection.searchRadius}.0))&&all(previous.xy<viewportf+vec2f(${settings.reprojection.searchRadius}.0)) {
          let center=vec2i(floor(previous.xy));
          // Prefer the corresponding old pixel. Neighbors fill vacancies rather
          // than replacing a full bucket with an older, more distant population.
          for(var ring=0i;ring<=${settings.reprojection.searchRadius}i;ring++) {
            if count>=SAMPLE_CAPACITY {break;}
            for(var y=-ring;y<=ring;y++) {
              for(var x=-ring;x<=ring;x++) {
                if max(abs(x),abs(y))!=ring {continue;}
                let oldPixel=center+vec2i(x,y);
                if any(oldPixel<vec2i(0))||any(oldPixel>=vec2i(viewport)){continue;}
                for(var oldLayer=0u;oldLayer<${settings.gBuffer.layers}u;oldLayer++) {
                  let bucket=u32(oldPixel.x)+u32(oldPixel.y)*viewport.x+oldLayer*viewport.x*viewport.y;
                  for(var i=0u;i<SAMPLE_CAPACITY;i++) {
                    let slot=bucket*SAMPLE_CAPACITY+i;
                    var s=previousHistory.samples[slot];
                    if s.birth==0u {continue;}
                    ${usesLegacyGI(settings) ? 'if !all(abs(s.contribution)<vec3f(3.402823e38)){atomicAdd(&currentHistory.giMetrics[13],1u);continue;}' : ''}
                    // Surface identity is cheap and prevents unrelated objects
                    // from winning retention solely because they are older.
                    if s.objectIdx!=anchor.objectIdx {continue;}
                    let projected=projectHistorySample(s);
                    if !(projected.z>0.0)||!all(projected.xy>=vec2f(0))||!all(projected.xy<viewportf){
                      ${usesLegacyGI(settings) ? 'atomicAdd(&currentHistory.giMetrics[20],1u);' : ''}
                      continue;
                    }
                    if any(abs(projected.xy-(vec2f(pixel)+vec2f(0.5)))>vec2f(1.5)){continue;}
                    ${usesLegacyGI(settings) ? 'atomicAdd(&currentHistory.giMetrics[19],1u);' : ''}
                    ${
                      settings.reprojection.visibilityCheck
                        ? `if visibleSampleLayer(s,oldLayer)!=layer {
                      ${usesLegacyGI(settings) ? 'atomicAdd(&currentHistory.giMetrics[21],1u);' : ''}
                      continue;
                    }`
                        : ''
                    }
                    ${usesLegacyGI(settings) ? 'visibleHistory++;s.gi.origin=slot+1u;' : ''}
                    retainSample(&selected,&count,s);
                  }
                }
              }
            }
          }
        }
      }
    }

    rng_state = seed + idx;
    if pixelRenders(pixel)&&!${settings.reprojection.debug} ${usesLegacyGI(settings) ? '&& (giParameters.paused==0u||counter==0u||frame.motion!=0u)' : ''} {
      for (var i = 0u; i < ${settings.gi.samplesPerBounce}u; i++) {
        ${settings.gBuffer.policy === SampleRetention.KeepFirst ? `if count >= SAMPLE_CAPACITY ${usesLegacyGI(settings) ? '&& giHasPrimary(&selected,count)' : ''} { break; }` : ''}
        let film = vec2f(pixel) + vec2f(0.5) + (random_2() - 0.5) * ${settings.camera.jitterStrength};
        let ray = cameraRay(film, viewMatrix);
        var hit: BVHIntersectionResult;
        let contribution = tracePath(&hit, ray);
        ${usesLegacyGI(settings) ? 'if !all(abs(contribution)<vec3f(3.402823e38)){atomicAdd(&currentHistory.giMetrics[13],1u);continue;}' : ''}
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
          counter + 1u, idx * ${settings.gi.samplesPerBounce}u + i, 1.0, frontFace${usesLegacyGI(settings) ? ',GIState(0u,0u,0u,giTraceSunFlags)' : ''}${settings.camera.circleOfConfusion > 0 ? ',cameraLens' : ''});
        ${usesLegacyGI(settings) ? 'giRetainPrimary(&selected,&count,s);' : 'retainSample(&selected, &count, s);'}
      }
    }

    ${usesLegacyGI(settings) ? '// GI commit owns reconstruction after its frozen-field update.' : 'var sum=vec3f(0);var weight=0.0;'}
    ${usesLegacyGI(settings) ? 'var retainedHistory=0u;var freshPrimary=0u;' : ''}
    for (var i = 0u; i < SAMPLE_CAPACITY; i++) {
      ${usesLegacyGI(settings) ? 'if pixelRenders(pixel){selected[i]=giInitializeSample(selected[i],idx*SAMPLE_CAPACITY+i);}' : ''}
      currentHistory.samples[idx * SAMPLE_CAPACITY + i] = selected[i];
      ${usesLegacyGI(settings) ? 'if selected[i].birth!=0u{if selected[i].gi.origin!=0u{retainedHistory++;}else if giPrimary(selected[i]){freshPrimary++;}}' : ''}
      ${usesLegacyGI(settings) ? 'giInherit(idx*SAMPLE_CAPACITY+i);' : ''}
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
      atomicAdd(&currentHistory.giMetrics[22],visibleHistory-retainedHistory);
      atomicAdd(&currentHistory.giMetrics[23],retainedHistory);
      atomicAdd(&currentHistory.giMetrics[24],freshPrimary);
    }`
        : ''
    }
    ${
      !usesLegacyGI(settings)
        ? `
    // Diagnostics use one actual sample, never an averaged surface position.
    var geometry: Geometry;
    geometry.depth = 1e8;
    if count > 0u && selected[0].objectIdx != MISS_OBJECT {
      let s = selected[0];
      geometry = Geometry(s.position, distance(s.position, viewMatrix[3].xyz), s.faceIdx, s.objectIdx);
    }
    currentHistory.geometry[idx] = geometry;
    textureStore(imageTexture, pixel, layer, vec4f(sum, weight));
    `
        : ''
    }
    ${usesLegacyGI(settings) ? 'atomicAdd(&currentHistory.giMetrics[0],transportQueries.x);atomicAdd(&currentHistory.giMetrics[1],transportQueries.y);' : ''}
  }
`;
