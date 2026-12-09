import type { CacheAxes, CacheLayer, MultiviewSettings } from './types';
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
export function resolveCache(
  s: MultiviewSettings,
  c: ProjectionCamera,
  width: number,
  height: number,
  depthResolution = 128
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
  const depth = depthResolution;
  const layers: CacheLayer[] = [];
  const views = Array.from({ length: 6 }, (_, id) => {
    const scale = id < 2 ? 1 : id < 4 ? a : b;
    const halfU = id < 2 ? a : id < 4 ? 1 / a : a / b,
      halfV = id < 2 ? b : id < 4 ? b / a : 1 / b;
    const base =
      id < 2
        ? { u: width, v: height, w: depth }
        : { u: Math.min(width, height), v: Math.min(width, height), w: depth };
    const factor = id === 0 ? 1 : id === 1 ? 0.5 : 0.25;
    const axes = Object.fromEntries(
      Object.entries(base).map(([k, v]) => [
        k,
        Math.max(1, Math.round(v * factor)),
      ])
    ) as CacheAxes;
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
