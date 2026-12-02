import {
  ProjectionType,
  SampleRetention,
  type RendererSettings,
} from '../store';
import { sampleRetentionWGSL } from './sampleHistory';

/** Gather immutable records, validate visibility, then reconstruct once. */
export default (settings: RendererSettings) => /* wgsl */ `
  ${sampleRetentionWGSL(settings.gBuffer.samples, settings.gBuffer.policy)}

  fn visibleSampleLayer(s: HistorySample, oldLayer: u32) -> u32 {
    // Static geometry and an unchanged camera cannot change visibility.
    if frame.motion == 0u { return oldLayer; }
    let background = s.objectIdx == MISS_OBJECT;
    var origin = (viewMatrix * vec4f(jitter / viewportf, 0, 1)).xyz;
    var direction = normalize(s.position - origin);
    if background { direction = s.position; }
    ${
      settings.camera.projectionType === ProjectionType.Orthographic
        ? `
    direction = normalize((viewMatrix * vec4f(0, 0, -1, 0)).xyz);
    let cameraZ = (viewInvMatrix * vec4f(s.position, 1)).z;
    origin = s.position + direction * cameraZ;`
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

  @compute @workgroup_size(16, 16)
  fn main(@builtin(global_invocation_id) globalId: vec3u) {
    let pixel = globalId.xy + frame.offset;
    if any(pixel >= viewport) { return; }
    layer = globalId.z;
    counter = frame.counter;
    let idx = pixel.x + pixel.y * viewport.x + layer * viewport.x * viewport.y;
    var selected: array<HistorySample, ${settings.gBuffer.samples}>;
    var count = 0u;

    // Forward bins contain original records, not interpolated color/geometry.
    if counter > 0u {
      for (var oldLayer = 0u; oldLayer < ${settings.gBuffer.layers}u; oldLayer++) {
        if frame.motion == 0u && oldLayer != layer { continue; }
        let bin = pixel.x + pixel.y * viewport.x + oldLayer * viewport.x * viewport.y;
        var link = atomicLoad(&currentHistory.heads[bin]);
        while link > 0u {
          let slot = link - 1u;
          let s = previousHistory.samples[slot];
          if visibleSampleLayer(s, oldLayer) == layer {
            retainSample(&selected, &count, s);
          }
          link = previousHistory.links[slot];
        }
      }
    }

    rng_state = seed + idx;
    if !${settings.reprojection.debug} {
      for (var i = 0u; i < ${settings.samplesPerBounce}u; i++) {
        ${settings.gBuffer.policy === SampleRetention.KeepFirst ? 'if count >= SAMPLE_CAPACITY { break; }' : ''}
        let film = vec2f(pixel) + vec2f(0.5) + (random_2() - 0.5) * ${settings.camera.jitterStrength};
        let ray = cameraRay(film, viewMatrix);
        var hit: BVHIntersectionResult;
        let contribution = tracePath(&hit, ray);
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
          counter + 1u, idx * ${settings.samplesPerBounce}u + i, 1.0, frontFace);
        retainSample(&selected, &count, s);
      }
    }

    var sum = vec3f(0);
    var weight = 0.0;
    for (var i = 0u; i < SAMPLE_CAPACITY; i++) {
      currentHistory.samples[idx * SAMPLE_CAPACITY + i] = selected[i];
      if i < count {
        sum += selected[i].contribution * selected[i].weight;
        weight += selected[i].weight;
      }
    }
    // Diagnostics use one actual sample, never an averaged surface position.
    var geometry: Geometry;
    geometry.depth = 1e8;
    if count > 0u && selected[0].objectIdx != MISS_OBJECT {
      let s = selected[0];
      geometry = Geometry(s.position, distance(s.position, viewMatrix[3].xyz), s.faceIdx, s.objectIdx);
    }
    currentHistory.geometry[idx] = geometry;
    textureStore(imageTexture, pixel, layer, vec4f(sum, weight));
  }
`;
