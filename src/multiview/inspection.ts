import type { CacheLayout, V3 } from './projection';
import { directionalHessianOffset } from '../sparseHistory';
export type RadianceDerivatives = {
  direction?: number[];
  directionPDF?: number;
  directionDirect?: number[];
  directionOutgoing?: number[];
  directionTransport?: number[];
  directionUpdates?: number;
  radianceJacobian4D?: number[][];
  radianceHessian4D?: number[][][];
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
    directional?: boolean;
    physical?: boolean;
    direction?: number;
  }
): RadianceDerivatives {
  const rgb = (at: number) =>
    Array.from(values.subarray(offset + at, offset + at + 3));
  return {
    ...(fields.directional
      ? {
          ...(fields.physical
            ? {
                directionOutgoing: rgb(fields.direction! + 8),
                directionTransport: rgb(fields.direction! + 11),
              }
            : {}),
          direction: rgb(fields.direction!),
          directionPDF: values[offset + fields.direction! + 3],
          directionDirect: rgb(fields.direction! + 4),
          directionUpdates: new Uint32Array(
            values.buffer,
            values.byteOffset,
            values.length
          )[offset + fields.direction! + 7],
          ...(fields.gradients
            ? {
                radianceJacobian4D: Array.from({ length: 4 }, (_, i) =>
                  rgb(fields.gradient + i * 3)
                ),
              }
            : {}),
          ...(fields.hessians
            ? {
                radianceHessian4D: Array.from({ length: 4 }, (_, i) =>
                  Array.from({ length: 4 }, (_, j) =>
                    rgb(fields.hessian + directionalHessianOffset(i, j))
                  )
                ),
              }
            : {}),
        }
      : {}),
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
            vu: rgb(fields.hessian + (fields.directional ? 3 : 6)),
            vv: rgb(fields.hessian + (fields.directional ? 12 : 9)),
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
