import { ReprojectionFiltering, type RendererSettings } from '../store';
export default (store: RendererSettings) => /* wgsl */ `
  struct ReprojectionResult {
    color: vec4f, // color + accumulated samples count
  }

  fn roundUpTo2(x: vec2f, n: f32) -> vec2f {
    return round(x / n) * n;
  }

  fn roundUpTo(x: f32, n: f32) -> f32 {
    return round(x / n) * n;
  }

  fn reprojectPoint(p: vec3f) -> vec2f {
    if ${store.reprojection.doubleAccuracy} {
      return merge_2(reprojectPointPrecise(p)); 
    } else {
      return reprojectPure(p, prevViewInvMatrix, prevJitter);
    }
  }

  fn unprojectPoint(p: vec3f) -> vec2f {
    if ${store.reprojection.doubleAccuracy} {
      return merge_2(unprojectPointPrecise(p));
    } else {
      return reprojectPure(p, viewInvMatrix, jitter);
    }
  }

  fn reprojectPure(p: vec3f, viewInv: mat4x4f, jitter: vec2f) -> vec2f {
    let worldSpaceJitter = jitter / viewportf;
    let pp = viewInv * vec4(p, 1.);
    let duv = reprojectionFrustrum * (pp.xyz - vec3f(worldSpaceJitter, 0));
    return duv.xy / duv.zw;
  }

  fn reprojectPointPrecise(p: vec3f) -> F64_2 {
    return reprojectPurePrecise(p, F64_4x4(prevViewInvMatrix, prevViewInvMatrixLo), prevJitter);
  }

  fn unprojectPointPrecise(p: vec3f) -> F64_2 {
    return reprojectPurePrecise(p, F64_4x4(viewInvMatrix, viewInvMatrixLo), jitter);
  }

  fn reprojectPurePrecise(p: vec3f, viewInv: F64_4x4, jitter: vec2f) -> F64_2 {
    let worldSpaceJitter = jitter / viewportf;
    let pp = matmul_4x4(viewInv, split_4(vec4(p, 1.)));
    let dp = sub_3(F64_3(pp.hi.xyz, pp.lo.xyz), split_3(vec3f(worldSpaceJitter, 0)));
    let duv = matmul_3x4(F64_3x4(reprojectionFrustrum, reprojectionFrustrumLo), dp);
    return div_2(F64_2(duv.hi.xy, duv.lo.xy), F64_2(duv.hi.zw, duv.lo.zw));
  }

  const threshold = ${store.reprojection.pointAccuracy * store.reprojection.pointAccuracy};

  struct Reprojection {
    uv: vec2f,
    g: Geometry,
    p: vec3f,
    dp: vec3f,
    d: f32,
    layer: u32,
  }

  fn reprojection(uv: vec2f, p: vec3f) -> Reprojection {
    let uv_g = sampleGeometryAll(uv, &prevGeometryBuffer);
    let uv_p = uv_g.position;
    let dp = uv_p - p;
    let d = dot(dp, dp);
    return Reprojection(uv, uv_g, uv_p, dp, d, layer);
  }

  fn gradientReprojection(uv: vec2f, p: vec3f, dp: vec3f) -> Reprojection {
    let dx = sampleGeometryAll(uv + vec2f(1, 0), &prevGeometryBuffer).position - p;
    let dy = sampleGeometryAll(uv + vec2f(0, 1), &prevGeometryBuffer).position - p;

    let A = mat2x3f(dx, dy);
    let At = transpose(A);
    let AtA = At * A;
    let det = 1/(AtA[1][1] * AtA[0][0] - AtA[0][1] * AtA[1][0]);
    let AtAinv = mat2x2f(
      AtA[1][1], -AtA[1][0],
      -AtA[0][1], AtA[0][0]
    ) * det;
    let Atdp = At * dp;
    let duv = AtAinv * Atdp;

    return reprojection(uv + duv, p);
  }

  fn reprojectPrecise(uv_error: vec2f, p: vec3f) -> Reprojection {
    let uv = reprojectPoint(p) - uv_error;

    var reproj = reprojection(uv, p);

    {
      let uv = reproj.uv;
      let uv_p = reproj.p;
      let dp = reproj.dp;

      if ${store.reprojection.gradientErrorCorrection} {
        let _reproj = gradientReprojection(uv, p, dp);

        if _reproj.d < reproj.d {
          reproj = _reproj;
        }
      }
      
      if ${store.reprojection.doubleReprojectErrorCorrection} {
        let _reproj = reprojection(reprojectPoint(uv_p) - uv_error, p);

        if _reproj.d < reproj.d {
          reproj = _reproj;
        }
      }
    }

    return reproj;
  }

  fn reprojectFast(cuv: vec2f, p: vec3f) -> Reprojection {
    return reprojection(reprojectPoint(p), p);
  }

  // current uv, projected point, latest color for that point
  fn reprojectDirect(cuv: vec2f, p: vec3f, c: vec3f) -> Reprojection {
    layer = 0u;
    let uv_error = ${store.reprojection.identityErrorCorrection ? 'unprojectPoint(p) - cuv' : 'vec2f(0)'};
    return reprojectPrecise(uv_error,p);
  }

  fn reproject(p: vec3f, c: vec3f) -> Reprojection {
    layer = 0u;
    return reprojection(reprojectPoint(p), p);
  }

  fn reprojectionSample(g: Geometry, reproj: Reprojection, p: vec3f, c: vec3f) -> ReprojectionResult {
    // All temporal modes share the same validated footprint. Geometry blended
    // across a primitive edge must not steer or reject that footprint.
    let color = bilateralFilter(reproj.uv, g, p, c);
    if ${store.reprojection.filtering === ReprojectionFiltering.ExponentialAverage} {
      return ReprojectionResult(color * ${store.reprojection.filteringRate});
    }
    if ${store.reprojection.filtering === ReprojectionFiltering.ErrorWeighted} {
      let planeError = abs(dot(worldNormalForGeometry(g), reproj.dp));
      let quality = 1.0 / (1.0 + pow(planeError * planeError, 0.15));
      return ReprojectionResult(color * max(quality, ${store.reprojection.filteringRate}));
    }
    return ReprojectionResult(color);
  }

  fn reprojectFullDirect(cuv: vec2f, p: vec3f, c: vec4f) -> ReprojectionResult {
    let _layer = layer;

    let currentGeometry = geometryBuffer[geometryIdx(vec2u(cuv))];
    let reproj = reprojectDirect(cuv, p, c.rgb/c.w);
    let result = reprojectionSample(currentGeometry, reproj, p, c.rgb/c.w);

    layer = _layer;
    return result;
  }

  fn reprojectFull(g: Geometry, p: vec3f, c: vec3f) -> ReprojectionResult {
    let _layer = layer;

    let reproj = reproject(p, c);
    let result = reprojectionSample(g, reproj, p, c);

    layer = _layer;
    return result;
  }
`;
