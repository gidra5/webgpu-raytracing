const bilinearInterpolation = /* wgsl */ `
  fn bilinearInterpolation(uv: vec2f, p: vec4f) -> f32 {
    let col_x = mix(p[0], p[2], uv.x);
    let col_y = mix(p[1], p[3], uv.x);
    let col = mix(col_x, col_y, uv.y);
    return col;
  }

  fn bilinearInterpolation2(uv: vec2f, p: mat4x2f) -> vec2f {
    let col_x = mix(p[0], p[2], uv.x);
    let col_y = mix(p[1], p[3], uv.x);
    let col = mix(col_x, col_y, uv.y);
    return col;
  }

  fn bilinearInterpolation3(uv: vec2f, p: mat4x3f) -> vec3f {
    let col_x = mix(p[0], p[2], uv.x);
    let col_y = mix(p[1], p[3], uv.x);
    let col = mix(col_x, col_y, uv.y);
    return col;
  }

  fn bilinearInterpolation4(uv: vec2f, p: mat4x4f) -> vec4f {
    let col_x = mix(p[0], p[2], uv.x);
    let col_y = mix(p[1], p[3], uv.x);
    let col = mix(col_x, col_y, uv.y);
    return col;
  }
`;

const imageSampler = /* wgsl */ `
  fn imageIdx(uv: vec2u) -> u32 {
    let x = clamp(uv.x, 0u, viewport.x - 1u);
    let y = clamp(uv.y, 0u, viewport.y - 1u);
    return x + y * viewport.x + layer * viewport.x * viewport.y;
  }

`;

const geometrySampler = () => /* wgsl */ `
  fn geometryIdx(uv: vec2u) -> u32 {
    let x = clamp(uv.x, 0u, viewport.x - 1u);
    let y = clamp(uv.y, 0u, viewport.y - 1u);
    return x + y * viewport.x + layer * viewport.x * viewport.y;
  }

  fn sampleGeometryAll(uv: vec2f, buffer: ptr<storage, array<Geometry>, read_write>) -> Geometry {
    let uv_u = vec2u(floor(uv));
    let uv_f = fract(uv);
    let closest_uv = round(uv);
    
    let closest = (*buffer)[geometryIdx(vec2u(closest_uv))];
    var result: Geometry;
    let depths = vec4f(
      1 / (*buffer)[geometryIdx(uv_u)].depth,
      1 / (*buffer)[geometryIdx(uv_u + vec2u(1, 0))].depth,
      1 / (*buffer)[geometryIdx(uv_u + vec2u(0, 1))].depth,
      1 / (*buffer)[geometryIdx(uv_u + vec2u(1, 1))].depth,
    );
    let positions = mat4x3f(
      (*buffer)[geometryIdx(uv_u)].position * depths[0],
      (*buffer)[geometryIdx(uv_u + vec2u(1, 0))].position * depths[1],
      (*buffer)[geometryIdx(uv_u + vec2u(0, 1))].position * depths[2],
      (*buffer)[geometryIdx(uv_u + vec2u(1, 1))].position * depths[3],
    );
    result.depth = 1 / bilinearInterpolation(uv_f, depths);
    result.position = bilinearInterpolation3(uv_f, positions) * result.depth;
    result.faceIdx = closest.faceIdx;
    result.objectIdx = closest.objectIdx;
    return result;
  }

`;

export default `${bilinearInterpolation}${imageSampler}${geometrySampler()}`;
