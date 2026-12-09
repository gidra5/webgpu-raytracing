import type { CacheLayout, V3 } from './projection';
export type CacheRecord = {
  position: V3;
  normal: V3;
  radiance: V3;
  radianceGradient?: { u: V3; v: V3 };
  face: number;
  object: number;
  side: number;
  birth: number;
  priority: number;
};
export type Fragment = {
  dataset: number;
  x: number;
  y: number;
  position: V3;
  normal: V3;
  face: number;
  object: number;
  min: number;
  max: number;
  samples: number[];
};
export type CacheSnapshot = {
  layout: CacheLayout;
  fragments: Fragment[];
  records: CacheRecord[];
};

export type CacheCellInspection = {
  capacity: number;
  reprojectionCapacity: number;
  interval?: number[];
  samples: CacheRecord[];
};
