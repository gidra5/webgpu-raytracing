import type { CacheLayout, V3 } from './projection';
import { directionalHessianOffset } from '../sparseHistory';
export type RadianceDerivatives = {
  gaussian?: {
    mean: number[];
    covariance: number[][];
    observations: number;
    evidence: number;
    weightSum: number;
    weightSquaredSum: number;
    weightVariance: number;
    effectiveSamples: number;
    incomingVariance: number[];
    gradient?: {
      throughput: number[];
      radiance: number[];
      throughputVariance: number[];
      radianceVariance: number[];
      covariance: number[];
      observations: number;
    };
    gain: number[];
    transmission: boolean;
    delta: boolean;
  };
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
    gaussian?: boolean;
    evidence?: number;
    temporal?: number;
    direction?: number;
    connection?: number;
  }
): RadianceDerivatives {
  const rgb = (at: number) =>
    Array.from(values.subarray(offset + at, offset + at + 3));
  if (fields.gaussian) {
    const t = fields.temporal;
    const d = fields.direction!,
      base = offset + d;
    const observations = new Uint32Array(
      values.buffer,
      values.byteOffset,
      values.length
    )[base + 7];
    const weightSum = values[base + 15],
      weightSquaredSum = values[base + 16];
    const covariance = Array.from({ length: 10 }, (_, i) =>
      Array.from({ length: 10 }, (_, j) => {
        const a = Math.min(i, j);
        return values[base + 27 + (a * (19 - a)) / 2 + Math.max(i, j)];
      })
    );
    const direct = rgb(d + 4),
      transport = rgb(d + 11);
    return {
      direction: rgb(d),
      directionDirect: direct,
      directionOutgoing: rgb(d + 8),
      directionTransport: transport,
      directionUpdates: observations,
      directionObservations: new Uint32Array(
        values.buffer,
        values.byteOffset,
        values.length
      )[base + 14],
      gaussian: {
        mean: [...values.subarray(base + 20, base + 27), ...rgb(4)],
        covariance,
        observations,
        evidence: fields.evidence
          ? values[offset + fields.evidence]
          : observations,
        weightSum,
        weightSquaredSum,
        weightVariance:
          observations > 1
            ? Math.max(
                0,
                (weightSquaredSum - weightSum ** 2 / observations) /
                  (observations - 1)
              )
            : 0,
        effectiveSamples:
          weightSquaredSum > 0 ? weightSum ** 2 / weightSquaredSum : 0,
        incomingVariance: [7, 8, 9].map((i) => covariance[i][i]),
        gradient: t
          ? {
              throughput: rgb(t),
              radiance: rgb(t + 3),
              throughputVariance: rgb(t + 6),
              radianceVariance: rgb(t + 9),
              covariance: rgb(t + 12),
              observations: values[offset + t + 15],
            }
          : undefined,
        gain: rgb(d + 17),
        transmission: Math.abs(values[base + 3]) === 2,
        delta: values[base + 3] < 0,
      },
    };
  }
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
