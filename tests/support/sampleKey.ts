import type { RetainedSample } from '../../src/render';

/** Camera-reference geometry, without a synthetic observation ID. */
export const sampleKey = (s: RetainedSample) =>
  JSON.stringify([
    s.position,
    s.objectIdx,
    s.faceIdx,
    s.frontFace,
    s.lens ?? null,
    s.birth,
    s.priority ?? null,
  ]);

/** A node's array address may change after reprojection; its estimate must survive. */
export function stableSample(s: RetainedSample) {
  if (!s.gi) return s;
  const { nodeSlot, ...gi } = s.gi;
  return { ...s, gi };
}
