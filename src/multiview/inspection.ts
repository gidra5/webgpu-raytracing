import type { CacheLayout, V3 } from './projection';
import { directionalHessianOffset } from '../sparseHistory';
export type RadianceDerivatives = {
  direction?: number[];
  directionPDF?: number;
  directionDirect?: number[];
  directionOutgoing?: number[];
  directionTransport?: number[];
  directionUpdates?: number;
  directionObservations?: number;
  connection?: {
    origin: number[];
    direction: number[];
    weight: number[];
    direct: number[];
    face: number;
    object: number;
    depth: number;
    resolved: boolean;
    closed: boolean;
    frame: number;
  };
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
    connection?: number;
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
                directionObservations: new Uint32Array(
                  values.buffer,
                  values.byteOffset,
                  values.length
                )[offset + fields.connection! + 16],
                connection: (() => {
                  const at = fields.connection!;
                  const u = new Uint32Array(
                    values.buffer,
                    values.byteOffset,
                    values.length
                  );
                  const state = u[offset + at + 14];
                  return {
                    origin: rgb(at),
                    direction: rgb(at + 3),
                    weight: rgb(at + 6),
                    direct: rgb(at + 9),
                    face: u[offset + at + 12],
                    object: u[offset + at + 13],
                    depth: state & 0x00ffffff,
                    resolved: (state & 0x80000000) !== 0,
                    closed: (state & 0x40000000) !== 0,
                    frame: u[offset + at + 15],
                  };
                })(),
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
