import type { RendererSettings } from '../store';

export const historyFilterWGSL = (
  layers: number,
  accuracy: number,
  worldNormals = false,
  mode = 1
) => /* wgsl */ `
  fn bilateralFilter(uv: vec2f, g: Geometry, p: vec3f, c: vec3f) -> vec4f {
    // A footprint can overlap the viewport even when its center is outside it.
    // These ordered comparisons also reject NaN before integer conversion.
    if !all(uv >= vec2f(-2)) || !all(uv < vec2f(viewport) + 2.0) {
      return vec4f(0);
    }
    // Validate texels before filtering: interpolating geometry across a silhouette
    // invents a surface and discards otherwise usable history.
    let savedLayer = layer;
    let normal = ${worldNormals ? 'worldNormalForGeometry(g)' : 'normalize(faces[g.faceIdx].plane.xyz)'};
    let tolerance = max(${accuracy}, 2e-6 * max(1.0, length(p)));
    let base = vec2i(floor(uv));
    var color = vec4f(0);
    var bestDistance = 1e30;
    var weight=0.0;
    for (var l = 0u; l < ${layers}u; l++) {
      layer = l;
      for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
          let pixel = base + vec2i(x, y);
          // Keep signed coordinates until bounds have been checked.
          if any(pixel < vec2i(0)) || any(pixel >= vec2i(viewport)) {
            continue;
          }
          let previous = prevGeometryBuffer[geometryIdx(vec2u(pixel))];
          if previous.depth <= 0.0 || previous.depth >= 1e8 ||
             previous.objectIdx != g.objectIdx || previous.faceIdx != g.faceIdx {
            continue;
          }
          let previousNormal = ${worldNormals ? 'worldNormalForGeometry(previous)' : 'normalize(faces[previous.faceIdx].plane.xyz)'};
          if dot(normal, previousNormal) < 0.99 ||
             faces[previous.faceIdx].materialIdx != faces[g.faceIdx].materialIdx {
            continue;
          }
          // Tangential separation grows at grazing angles; only separation
          // normal to the surface indicates a different surface.
          if abs(dot(normal, previous.position - p)) > tolerance ||
             abs(dot(previousNormal, previous.position - p)) > tolerance {
            continue;
          }
          let history = textureLoad(prevImageTexture, pixel, l);
          if !(history.w > 0.0) {
            continue;
          }
          // Match the same surface point, rather than repeatedly diffusing lighting
          // over a spatial kernel (which blurs cast shadows even on one face).
          let delta = previous.position - p;
          let distance = dot(delta, delta);
          if ${mode === 0} {
            let delta=vec2f(pixel)-uv;let tap=max(0.0,1.0-abs(delta.x))*max(0.0,1.0-abs(delta.y));
            color+=history*tap;weight+=tap;
          } else if distance < bestDistance { color = history; bestDistance = distance; }

        }
      }
    }
    layer = savedLayer;
    if ${mode === 0} && weight>0.0 {return color/weight;}
    if bestDistance < 1e30 { return color; }
    return vec4f(0);
  }
`;

export default (store: RendererSettings) =>
  historyFilterWGSL(
    store.gBuffer.layers,
    store.reprojection.pointAccuracy,
    true,
    store.reprojection.filtering
  );
