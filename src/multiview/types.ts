export const viewNames = [
  'Forward',
  'Back',
  'Right',
  'Left',
  'Up',
  'Down',
] as const;
export const planeNames = ['XY', 'XZ+', 'XZ−', 'YZ+', 'YZ−'] as const;
export enum PlaneSelection {
  TransformedCell,
  WorldRay,
}
export enum CacheResolution {
  Relative,
  Absolute,
}
export type CacheAxes = { u: number; v: number; w: number };
export type CacheViewSettings = {
  enabled: boolean;
  resolutionMode: CacheResolution;
  resolution: CacheAxes;
  capacity: number;
  resolutionScale: number;
  occupancyScale: number;
  capacityScale: number;
  planes: { enabled: boolean; layers: number }[];
};
export type MultiviewSettings = {
  enabled: boolean;
  selection: PlaneSelection;
  worldThreshold: number;
  cellThreshold: number;
  linearRange: number;
  depthResolution: number;
  limitDepthResolution: boolean;
  reprojectionCapacityScale: number;
  views: CacheViewSettings[];
};
export function defaultMultiviewSettings(): MultiviewSettings {
  return {
    enabled: false,
    selection: PlaneSelection.TransformedCell,
    worldThreshold: 1,
    cellThreshold: 1,
    linearRange: 4,
    depthResolution: 128,
    limitDepthResolution: true,
    reprojectionCapacityScale: 2,
    views: viewNames.map((_, view) => ({
      enabled: true,
      resolutionMode: CacheResolution.Relative,
      resolution:
        view < 2
          ? {
              u: view === 0 ? 1 : 0.5,
              v: view === 0 ? 1 : 0.5,
              w: view === 0 ? 1 : 0.5,
            }
          : { u: 0.25, v: 0.25, w: 0.25 },
      capacity: 0,
      resolutionScale: 0.5,
      occupancyScale: 0.5,
      capacityScale: 0.5,
      planes: planeNames.map((_, plane) => ({
        enabled: true,
        layers: view === 0 ? (plane === 0 ? 2 : 4) : plane === 0 ? 1 : 2,
      })),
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
  if (
    typeof s.enabled !== 'boolean' ||
    typeof s.limitDepthResolution !== 'boolean'
  )
    throw Error('Invalid multiview switch');
  finite(s.selection, 'plane selection', 0, 1, true);
  finite(s.linearRange, 'linear range', 0, 1e12);
  finite(s.depthResolution, 'depth resolution', 1, 16384, true);
  finite(
    s.reprojectionCapacityScale,
    'reprojection capacity multiplier',
    1,
    64,
    true
  );
  finite(s.worldThreshold, 'world threshold', 0, 1);
  finite(s.cellThreshold, 'cell threshold', 0, 1);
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
    finite(v.capacity, 'capacity', 0, 64, true);
    if (i >= 2 && v.resolution.u !== v.resolution.v)
      throw Error('Side-view XY buffers require matching U and V resolutions');
    if (![1, 0.5, 0.25, 0.125, 0.0625].includes(v.resolutionScale))
      throw Error(
        'Deep resolution scale must be a power of two from 1/16 to 1'
      );
    finite(v.occupancyScale, 'occupancy scale', 0, 1);
    finite(v.capacityScale, 'capacity scale', 0, 1);
    if (!Array.isArray(v.planes) || v.planes.length !== 5)
      throw Error('Each cache view requires five planes');
    for (const p of v.planes) {
      if (typeof p.enabled !== 'boolean')
        throw Error('Invalid cache plane switch');
      finite(p.layers, 'layer count', 1, 16, true);
    }
    if (v.enabled && !v.planes.some((p) => p.enabled))
      throw Error('An enabled cache view needs an enabled plane');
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
  geometryRays: number;
  retained: number;
  capacityDropped: number;
  separationDropped: number;
  outside: number;
  invalid: number;
  geometryMs: number;
  migrationMs: number;
  bytes: number;
  allocatedSamples: number;
  geometryCapacity: number;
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
  geometryRays: 0,
  retained: 0,
  capacityDropped: 0,
  separationDropped: 0,
  outside: 0,
  invalid: 0,
  geometryMs: 0,
  migrationMs: 0,
  bytes: 0,
  allocatedSamples: 0,
  geometryCapacity: 0,
  layers: [],
});
