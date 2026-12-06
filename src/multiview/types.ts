export const viewNames = [
  'Forward',
  'Back',
  'Right',
  'Left',
  'Up',
  'Down',
] as const;
export const planeNames = ['XY', 'XZ+', 'XZ−', 'YZ+', 'YZ−'] as const;
export enum CacheResolution {
  Relative,
  Absolute,
}
export type CacheAxes = { u: number; v: number; w: number };
export type CacheViewSettings = {
  enabled: boolean;
  resolutionMode: CacheResolution;
  resolution: CacheAxes;
  layers: number;
};
export type MultiviewSettings = {
  linearRange: number;
  depthResolution: number;
  limitDepthResolution: boolean;
  reprojectionCapacityScale: number;
  views: CacheViewSettings[];
};
export function defaultMultiviewSettings(): MultiviewSettings {
  return {
    linearRange: 4,
    depthResolution: 128,
    limitDepthResolution: true,
    reprojectionCapacityScale: 2,
    views: viewNames.map((_, i) => ({
      enabled: true,
      resolutionMode: CacheResolution.Relative,
      resolution:
        i < 2
          ? { u: i === 0 ? 1 : 0.5, v: i === 0 ? 1 : 0.5, w: i === 0 ? 1 : 0.5 }
          : { u: 0.25, v: 0.25, w: 0.25 },
      layers: i === 0 ? 3 : 2,
    })),
  };
}
export function validateMultiview(s: MultiviewSettings) {
  const finite = (
    v: number,
    name: string,
    min: number,
    max: number,
    integer = false
  ) => {
    if (
      !Number.isFinite(v) ||
      v < min ||
      v > max ||
      (integer && !Number.isInteger(v))
    )
      throw Error('Invalid multiview ' + name);
  };
  if (typeof s.limitDepthResolution !== 'boolean')
    throw Error('Invalid multiview switch');
  finite(s.linearRange, 'linear range', 0, 1e12);
  finite(s.depthResolution, 'depth resolution', 1, 16384, true);
  finite(
    s.reprojectionCapacityScale,
    'reprojection capacity multiplier',
    1,
    64,
    true
  );
  if (!Array.isArray(s.views) || s.views.length !== 6)
    throw Error('Multiview requires six view settings');
  for (const [i, v] of s.views.entries()) {
    if (typeof v.enabled !== 'boolean')
      throw Error('Invalid cache view switch');
    finite(v.resolutionMode, 'resolution mode', 0, 1, true);
    for (const axis of ['u', 'v', 'w'] as const)
      finite(
        v.resolution[axis],
        viewNames[i] + ' ' + axis,
        v.resolutionMode === CacheResolution.Absolute ? 1 : 1 / 16384,
        16384,
        v.resolutionMode === CacheResolution.Absolute
      );
    if (i >= 2 && v.resolution.u !== v.resolution.v)
      throw Error('Side-view XY buffers require matching U and V resolutions');
    finite(v.layers, 'layer count', 1, 16, true);
  }
}
export type CacheLayer = {
  index: number;
  view: number;
  plane: number;
  layer: number;
  width: number;
  height: number;
  capacity: number;
  occupancy: number;
  lod: number;
};
export type MultiviewMetrics = {
  active: boolean;
  reason: string;
  retained: number;
  bytes: number;
  allocatedSamples: number;
  layers: {
    view: number;
    plane: number;
    layer: number;
    width: number;
    height: number;
    capacity: number;
    geometry: number;
    samples: number;
    allocated: number;
    bytes: number;
  }[];
};
export const emptyMultiviewMetrics = (): MultiviewMetrics => ({
  active: false,
  reason: '',
  retained: 0,
  bytes: 0,
  allocatedSamples: 0,
  layers: [],
});
