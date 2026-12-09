import type { CacheLayout, V3 } from './projection';
export type RadianceDerivatives = {
  radianceGradient?: { u: number[]; v: number[] };
  radianceHessian?: {
    uu: number[];
    uv: number[];
    vu: number[];
    vv: number[];
  };
};

/** Decode only derivatives actually present in the physical sample record. */
export function readRadianceDerivatives(
  values: Float32Array,
  offset: number,
  fields: {
    gradients: boolean;
    gradient: number;
    hessians: boolean;
    hessian: number;
  }
): RadianceDerivatives {
  const rgb = (at: number) =>
    Array.from(values.subarray(offset + at, offset + at + 3));
  return {
    ...(fields.gradients
      ? {
          radianceGradient: {
            u: rgb(fields.gradient),
            v: rgb(fields.gradient + 3),
          },
        }
      : {}),
    ...(fields.hessians
      ? {
          radianceHessian: {
            uu: rgb(fields.hessian),
            uv: rgb(fields.hessian + 3),
            vu: rgb(fields.hessian + 6),
            vv: rgb(fields.hessian + 9),
          },
        }
      : {}),
  };
}

export type CacheRecord = RadianceDerivatives & {
  position: V3;
  normal: V3;
  radiance: V3;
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
