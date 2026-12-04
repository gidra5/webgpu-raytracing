import type { CacheAxes, CacheLayer, MultiviewSettings } from './types';
import { CacheResolution, PlaneSelection } from './types';
import type { SurfaceTriangle } from './surfaces';
export type V3 = readonly [number, number, number];
export type ProjectionCamera = {
  fov: number;
  fovOrientation: number;
  projectionType: number;
  near: number;
  far: number;
};
export type CacheView = {
  id: number;
  halfU: number;
  halfV: number;
  scale: number;
  near: number;
  far: number;
  b: number;
  logRange: number;
  axes: CacheAxes;
};
export type CacheLayout = {
  views: CacheView[];
  layers: CacheLayer[];
  a: number;
  b: number;
  near: number;
  far: number;
  settings: MultiviewSettings;
};
export const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const length = (v: V3) => Math.hypot(...v);
export const unit = (v: V3): V3 => {
  const n = length(v);
  return [v[0] / n, v[1] / n, v[2] / n];
};
/** Positive forward z, relative to the display camera's right/up/forward basis. */
export function toView(p: V3, id: number): V3 {
  const [x, y, z] = p;
  switch (id) {
    case 0:
      return [x, y, z];
    case 1:
      return [-x, y, -z];
    case 2:
      return [-z, y, x];
    case 3:
      return [z, y, -x];
    case 4:
      return [x, -z, y];
    default:
      return [x, z, -y];
  }
}
export function fromView(p: V3, id: number): V3 {
  const [x, y, z] = p;
  switch (id) {
    case 0:
      return [x, y, z];
    case 1:
      return [-x, y, -z];
    case 2:
      return [z, y, -x];
    case 3:
      return [-z, y, x];
    case 4:
      return [x, z, -y];
    default:
      return [x, -z, y];
  }
}
export function ownerView(p: V3, a: number, b: number) {
  const x = Math.abs(p[0]) / a,
    y = Math.abs(p[1]) / b,
    z = Math.abs(p[2]);
  if (z >= x && z >= y) return p[2] >= 0 ? 0 : 1;
  if (x >= y) return p[0] >= 0 ? 2 : 3;
  return p[1] >= 0 ? 4 : 5;
}
export function resolveCache(
  s: MultiviewSettings,
  c: ProjectionCamera,
  width: number,
  height: number,
  capacity: number
): CacheLayout {
  const sensor =
    c.fovOrientation === 1
      ? height
      : c.fovOrientation === 2
        ? Math.hypot(width, height)
        : width;
  const tangent = c.projectionType === 2 ? Math.tan(c.fov / 2) : 1;
  const a = (tangent * width) / sensor,
    b = (tangent * height) / sensor;
  const near = c.near / Math.hypot(a, b, 1),
    far = c.far * Math.max(1 / a, 1 / b, 1);
  const depth = s.limitDepthResolution
    ? Math.min(s.depthResolution, width, height)
    : s.depthResolution;
  const layers: CacheLayer[] = [];
  const views = s.views.map((settings, id) => {
    const scale = id < 2 ? 1 : id < 4 ? a : b;
    const halfU = id < 2 ? a : id < 4 ? 1 / a : a / b,
      halfV = id < 2 ? b : id < 4 ? b / a : 1 / b;
    const base =
      id < 2
        ? { u: width, v: height, w: depth }
        : { u: Math.min(width, height), v: Math.min(width, height), w: depth };
    const axes = Object.fromEntries(
      Object.entries(base).map(([k, v]) => [
        k,
        Math.max(
          1,
          Math.round(
            (settings.resolutionMode === CacheResolution.Relative ? v : 1) *
              settings.resolution[k]
          )
        ),
      ])
    ) as CacheAxes;
    if (settings.enabled)
      for (let plane = 0; plane < 5; plane++)
        if (settings.planes[plane].enabled)
          for (let layer = 0; layer < settings.planes[plane].layers; layer++) {
            const lod =
              Math.round(-Math.log2(settings.resolutionScale)) * layer;
            const w = plane < 3 ? axes.u : axes.v,
              h = plane === 0 ? axes.v : axes.w;
            layers.push({
              index: layers.length,
              view: id,
              plane,
              layer,
              width: Math.max(1, Math.ceil(w / 2 ** lod)),
              height: Math.max(1, Math.ceil(h / 2 ** lod)),
              capacity: Math.max(
                1,
                Math.floor(
                  (settings.capacity || capacity) *
                    settings.capacityScale ** layer
                )
              ),
              occupancy: settings.occupancyScale ** layer,
              lod,
            });
          }
    const zmin = near * scale,
      zmax = far * scale,
      linear = s.linearRange * scale;
    return {
      id,
      halfU,
      halfV,
      scale,
      near: zmin,
      far: zmax,
      b: linear,
      logRange: Math.log1p((zmax - zmin) / (linear + zmin)),
      axes,
    };
  });
  return { views, layers, a, b, near, far, settings: s };
}
export function depthMap(z: number, v: CacheView) {
  return Math.log1p((z - v.near) / (v.b + v.near)) / v.logRange;
}
export function depthInverse(w: number, v: CacheView) {
  return v.near + (v.b + v.near) * Math.expm1(w * v.logRange);
}
export function phi(p: V3, v: CacheView): V3 {
  return [p[0] / p[2], p[1] / p[2], depthMap(p[2], v)];
}
export function inversePhi(q: V3, v: CacheView): V3 {
  const z = depthInverse(q[2], v);
  return [q[0] * z, q[1] * z, z];
}
export function planePoint(q: V3, plane: number): V3 {
  return plane === 0
    ? [q[0], q[1], q[2]]
    : plane < 3
      ? [q[0], q[2], q[1] * (plane === 1 ? 1 : -1)]
      : [q[1], q[2], q[0] * (plane === 3 ? 1 : -1)];
}
export function cellFor(q: V3, d: CacheLayer, v: CacheView) {
  const a = d.plane === 0 || d.plane < 3 ? v.halfU : v.halfV;
  const u = (q[0] / a) * 0.5 + 0.5,
    w = d.plane === 0 ? (q[1] / v.halfV) * 0.5 + 0.5 : q[1];
  if (
    ![u, w].every(Number.isFinite) ||
    Math.min(u, w) < -1e-6 ||
    Math.max(u, w) > 1 + 1e-6
  )
    return undefined;
  // The owning view has already won the seam tie. Its closed upper boundary
  // belongs to the final storage cell, without creating another view reference.
  return [
    Math.max(0, Math.min(d.width - 1, Math.floor(u * d.width))),
    Math.max(0, Math.min(d.height - 1, Math.floor(w * d.height))),
  ] as const;
}
export function planeOrder(p: V3, n: V3, v: CacheView, s: MultiviewSettings) {
  const u = p[0] / p[2],
    vv = p[1] / p[2],
    nz = dot(n, [u, vv, 1]);
  let scores = [
    Math.abs(nz) / Math.hypot(u, vv, 1),
    Math.abs(n[1]),
    Math.abs(n[0]),
  ];
  let threshold = s.worldThreshold / Math.sqrt(3);
  if (s.selection === PlaneSelection.TransformedCell) {
    scores = [
      Math.abs(nz * (v.b + p[2]) * v.logRange) / v.axes.w,
      (Math.abs(p[2] * n[1]) * 2 * v.halfV) / v.axes.v,
      (Math.abs(p[2] * n[0]) * 2 * v.halfU) / v.axes.u,
    ];
    threshold = s.cellThreshold * Math.max(...scores);
  }
  const ids = [0, p[1] >= 0 ? 1 : 2, p[0] >= 0 ? 3 : 4];
  const enabled = s.views[v.id].planes;
  const ranked = [0, 1, 2]
    .filter((i) => enabled[ids[i]].enabled && scores[i] > 1e-12)
    .sort((a, b) => scores[b] - scores[a] || a - b);
  const accepted = ranked.filter((i) => scores[i] >= threshold);
  if (accepted.includes(0)) {
    accepted.splice(accepted.indexOf(0), 1);
    accepted.unshift(0);
  }
  // With no accepted axis, the best finite projection includes XY in the rank.
  return [...accepted, ...ranked.filter((i) => !accepted.includes(i))].map(
    (i) => ids[i]
  );
}
/** Rounding/scaling need not produce nested grids. Two discoveries may share a
 * fine cell yet belong to different deeper cells. Only equal complete paths
 * are interchangeable as geometry-discovery anchors. */
export function cellPath(
  q: V3,
  layers: readonly CacheLayer[],
  view: CacheView
) {
  return layers.map((d) => cellFor(q, d, view)?.join(',') ?? '-').join('/');
}
/** Exact plane extrema over a rectangular transformed cell. No square-pixel assumption. */
export function fragmentInterval(
  p: V3,
  n: V3,
  v: CacheView,
  d: CacheLayer,
  x: number,
  y: number
): readonly [number, number] | undefined {
  const k = dot(p, n),
    half = d.plane < 3 ? v.halfU : v.halfV;
  const a = [
    ((2 * x) / d.width - 1) * half,
    ((2 * (x + 1)) / d.width - 1) * half,
  ];
  const b =
    d.plane === 0
      ? [
          ((2 * y) / d.height - 1) * v.halfV,
          ((2 * (y + 1)) / d.height - 1) * v.halfV,
        ]
      : [y / d.height, (y + 1) / d.height];
  const values: number[] = [];
  for (const u of a)
    for (const vv of b) {
      if (d.plane === 0) {
        const denominator = n[0] * u + n[1] * vv + n[2];
        if (Math.abs(denominator) < 1e-12 || k / denominator <= 0)
          return undefined;
        values.push(
          depthMap(Math.max(v.near, Math.min(v.far, k / denominator)), v)
        );
      } else {
        const z = depthInverse(vv, v),
          axis = d.plane < 3 ? 1 : 0,
          other = axis === 1 ? 0 : 1;
        if (Math.abs(n[axis]) < 1e-12) return undefined;
        values.push(
          ((k / z - n[other] * u - n[2]) / n[axis]) *
            (d.plane === 1 || d.plane === 3 ? 1 : -1)
        );
      }
    }
  if (!values.every(Number.isFinite)) return undefined;
  const upper = d.plane === 0 ? 1 : d.plane < 3 ? v.halfV : v.halfU;
  return [
    Math.max(0, Math.min(...values)),
    Math.min(upper, Math.max(...values)),
  ];
}
/** Clip the actual triangle, rather than extrapolating its plane across empty
 * parts of a cell. All clipping boundaries are linear in view coordinates;
 * logarithmic w boundaries are inverted to z before clipping. */
export function triangleFragmentInterval(
  t: SurfaceTriangle,
  v: CacheView,
  d: CacheLayer,
  x: number,
  y: number
): readonly [number, number] | undefined {
  const u0 = ((2 * x) / d.width - 1) * (d.plane < 3 ? v.halfU : v.halfV);
  const u1 = ((2 * (x + 1)) / d.width - 1) * (d.plane < 3 ? v.halfU : v.halfV);
  const planes: (readonly [number, number, number, number])[] = [
    [0, 0, 1, -v.near],
    [0, 0, -1, v.far],
    [1, 0, v.halfU, 0],
    [-1, 0, v.halfU, 0],
    [0, 1, v.halfV, 0],
    [0, -1, v.halfV, 0],
  ];
  if (d.plane < 3) planes.push([1, 0, -u0, 0], [-1, 0, u1, 0]);
  else planes.push([0, 1, -u0, 0], [0, -1, u1, 0]);
  if (d.plane === 0) {
    const v0 = ((2 * y) / d.height - 1) * v.halfV,
      v1 = ((2 * (y + 1)) / d.height - 1) * v.halfV;
    planes.push([0, 1, -v0, 0], [0, -1, v1, 0]);
  } else {
    planes.push(
      [0, 0, 1, -depthInverse(y / d.height, v)],
      [0, 0, -1, depthInverse((y + 1) / d.height, v)]
    );
    const sign = d.plane === 1 || d.plane === 3 ? 1 : -1;
    planes.push(d.plane < 3 ? [0, sign, 0, 0] : [sign, 0, 0, 0]);
  }
  let polygon: V3[] = [...t];
  for (const plane of planes) {
    const output: V3[] = [];
    for (let i = 0; i < polygon.length; i++) {
      const a = polygon[i],
        b = polygon[(i + 1) % polygon.length];
      const da = dot(a, plane as unknown as V3) + plane[3],
        db = dot(b, plane as unknown as V3) + plane[3];
      if (da >= 0) output.push(a);
      if ((da < 0 && db > 0) || (da > 0 && db < 0)) {
        const f = da / (da - db);
        output.push(a.map((n, j) => n + (b[j] - n) * f) as unknown as V3);
      }
    }
    polygon = output;
    if (!polygon.length) return undefined;
  }
  const depths = polygon.map((p) => planePoint(phi(p, v), d.plane)[2]);
  if (!depths.every(Number.isFinite)) return undefined;
  const min = Math.min(...depths),
    max = Math.max(...depths);
  const upper = d.plane === 0 ? 1 : d.plane < 3 ? v.halfV : v.halfU;
  const padding = 2e-7 * Math.max(1e-4, Math.abs(min), Math.abs(max));
  return [Math.max(0, min - padding), Math.min(upper, max + padding)];
}
export function cacheRay(v: CacheView, d: CacheLayer, x: number, y: number) {
  const u = ((2 * (x + 0.5)) / d.width - 1) * (d.plane < 3 ? v.halfU : v.halfV);
  if (d.plane === 0) {
    const vv = ((2 * (y + 0.5)) / d.height - 1) * v.halfV,
      dir = unit([u, vv, 1]);
    return {
      origin: [0, 0, 0] as V3,
      direction: dir,
      min: v.near / dir[2],
      max: v.far / dir[2],
    };
  }
  const z = depthInverse((y + 0.5) / d.height, v),
    positive = d.plane === 1 || d.plane === 3;
  return d.plane < 3
    ? {
        origin: [u * z, 0, z] as V3,
        direction: [0, positive ? 1 : -1, 0] as V3,
        min: 0,
        max: v.halfV * z,
      }
    : {
        origin: [0, u * z, z] as V3,
        direction: [positive ? 1 : -1, 0, 0] as V3,
        min: 0,
        max: v.halfU * z,
      };
}
