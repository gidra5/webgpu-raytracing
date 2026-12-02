import {
  ProjectionType,
  SampleRetention,
  usesLegacyGI,
  type RendererSettings,
} from '../store';
import { sampleRetentionWGSL } from './sampleHistory';
import { GI_WORKGROUP_SIZE } from './giAccumulation';
/** Gather immutable records, validate visibility, then reconstruct once. */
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

  @compute @workgroup_size(${usesLegacyGI(settings) ? GI_WORKGROUP_SIZE : 16}, ${usesLegacyGI(settings) ? GI_WORKGROUP_SIZE : 16})
  fn main(@builtin(global_invocation_id) globalId: vec3u) {
    let pixel = globalId.xy + frame.offset;
    if any(pixel >= viewport) { return; }
    layer = globalId.z;
    counter = frame.counter;
    let idx = pixel.x + pixel.y * viewport.x + layer * viewport.x * viewport.y;
    var selected: array<HistorySample, ${settings.gBuffer.samples}>;
    var count = 0u;
    ${usesLegacyGI(settings) ? 'var visibleHistory=0u;' : ''}

    // Forward bins contain original records, not interpolated color/geometry.
    if counter > 0u {
      for (var oldLayer = 0u; oldLayer < ${settings.gBuffer.layers}u; oldLayer++) {
        if frame.motion == 0u && oldLayer != layer { continue; }
        let bin = pixel.x + pixel.y * viewport.x + oldLayer * viewport.x * viewport.y;
        var link = atomicLoad(&currentHistory.heads[bin]);
        while link > 0u {
          let slot = link - 1u;
          var s = previousHistory.samples[slot];
          ${usesLegacyGI(settings) ? 's.gi.origin=slot+1u;' : ''}
          ${
            usesLegacyGI(settings)
              ? `
          let validContribution=all(abs(s.contribution)<vec3f(3.402823e38));
          if !validContribution&&layer==oldLayer{atomicAdd(&currentHistory.giMetrics[13],1u);}
          var destinationLayer=0xffffffffu;if validContribution{destinationLayer=visibleSampleLayer(s,oldLayer);}
          if frame.motion!=0u&&layer==oldLayer&&destinationLayer>=${settings.gBuffer.layers}u{atomicAdd(&currentHistory.giMetrics[21],1u);}`
              : 'let destinationLayer=visibleSampleLayer(s,oldLayer);'
          }
          if destinationLayer == layer {
            ${usesLegacyGI(settings) ? 'visibleHistory++;' : ''}
            retainSample(&selected, &count, s);
          }
          link = previousHistory.links[slot];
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
