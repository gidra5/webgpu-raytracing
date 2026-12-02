import type { BoundingVolumeHierarchy } from '../bv';
import type { MESH_BVH_BUILDER } from '../bv';

// Mesh-local cache format, independent of the GPU binding layout: 36 bytes per node,
// followed by uint32 triangle indices. Offsets in the descriptor are bytes.
const stride = 36;
export type AccelerationCache = {
  encoding: 'bvh-v1';
  builder?: typeof MESH_BVH_BUILDER;
  offset: number;
  nodes: number;
  bytes: number;
};

export function encodeAcceleration(nodes: BoundingVolumeHierarchy) {
  const indices = nodes.reduce((sum, node) => sum + node.faces.length, 0);
  const bytes = new Uint8Array(nodes.length * stride + indices * 4);
  const view = new DataView(bytes.buffer);
  let index = 0;
  nodes.forEach((node, i) => {
    const offset = i * stride;
    for (let axis = 0; axis < 3; axis++) {
      view.setFloat32(offset + axis * 4, node.min[axis], true);
      view.setFloat32(offset + 16 + axis * 4, node.max[axis], true);
    }
    view.setInt32(offset + 12, node.rightIdx, true);
    view.setUint32(offset + 28, index, true);
    view.setUint32(offset + 32, node.faces.length, true);
    for (const face of node.faces)
      view.setUint32(nodes.length * stride + index++ * 4, face, true);
  });
  return bytes;
}

export function decodeAcceleration(
  data: Uint8Array,
  cache: AccelerationCache,
  faceCount: number
): BoundingVolumeHierarchy {
  if (
    cache.encoding !== 'bvh-v1' ||
    cache.offset < 0 ||
    cache.bytes < cache.nodes * stride ||
    cache.offset + cache.bytes > data.byteLength
  )
    throw new Error('Invalid acceleration cache. Prepare this scene again.');
  const view = new DataView(
    data.buffer,
    data.byteOffset + cache.offset,
    cache.bytes
  );
  return Array.from({ length: cache.nodes }, (_, i) => {
    const offset = i * stride;
    const rightIdx = view.getInt32(offset + 12, true);
    const start = view.getUint32(offset + 28, true);
    const count = view.getUint32(offset + 32, true);
    if (
      (rightIdx >= 0 && (rightIdx <= i + 1 || rightIdx >= cache.nodes)) ||
      cache.nodes * stride + (start + count) * 4 > cache.bytes
    )
      throw new Error('Invalid acceleration node. Prepare this scene again.');
    const min = [0, 1, 2].map((axis) =>
      view.getFloat32(offset + axis * 4, true)
    ) as [number, number, number];
    const max = [0, 1, 2].map((axis) =>
      view.getFloat32(offset + 16 + axis * 4, true)
    ) as [number, number, number];
    if (
      !min.every(
        (value, axis) =>
          Number.isFinite(value) &&
          Number.isFinite(max[axis]) &&
          value <= max[axis]
      )
    )
      throw new Error('Invalid acceleration bounds. Prepare this scene again.');
    const faces = Array.from({ length: count }, (_, index) => {
      const face = view.getUint32(
        cache.nodes * stride + (start + index) * 4,
        true
      );
      if (face >= faceCount)
        throw new Error(
          'Invalid cached triangle index. Prepare this scene again.'
        );
      return face;
    });
    return { min, max, rightIdx, faces };
  });
}
