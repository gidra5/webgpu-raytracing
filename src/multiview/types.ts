export const viewNames = [
  'Forward',
  'Back',
  'Right',
  'Left',
  'Up',
  'Down',
] as const;
export const planeNames = ['XY', 'XZ+', 'XZ−', 'YZ+', 'YZ−'] as const;
export type CacheAxes = { u: number; v: number; w: number };
export type MultiviewSettings = {
  linearRange: number;
  reprojectionCapacityScale: number;
};
export function defaultMultiviewSettings(): MultiviewSettings {
  return {
    linearRange: 4,
    reprojectionCapacityScale: 2,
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
  finite(s.linearRange, 'linear range', 0, 1e12);
  finite(
    s.reprojectionCapacityScale,
    'reprojection capacity multiplier',
    1,
    64,
    true
  );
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
