import { vec3 } from 'gl-matrix';
import { Face } from './scene/geometry';
export const BVH_MAX_DEPTH = 32;
export const MESH_BVH_BUILDER = 'sah16-v1';
export type BVHOptions = { maxDepth: number; leafSoftMaxSize: number };
const defaults: BVHOptions = { maxDepth: 32, leafSoftMaxSize: 4 };

export enum Axis {
  X,
  Y,
  Z,
}

const BV_MIN_DELTA = 0.01;
export type BoundingVolume = {
  // AABB for triangles
  min: vec3;
  max: vec3;

  // left child BV index is implicitly the next value
  // will be -1 for leaf nodes
  rightIdx: number; // right child BV index
  faces: number[]; // face indices
};
export type BoundingVolumeHierarchy = BoundingVolume[];

/** Refitting preserves topology; each scene can size traversal stacks once. */
export function hierarchyDepth(nodes: BoundingVolumeHierarchy) {
  if (!nodes.length) return 1;
  const pending = [{ index: 0, depth: 1 }];
  let maximum = 1;
  while (pending.length) {
    const { index, depth } = pending.pop()!;
    if (depth > BVH_MAX_DEPTH + 1 || index >= nodes.length)
      throw new Error(
        'BVH exceeds the supported traversal depth or has invalid children.'
      );
    maximum = Math.max(maximum, depth);
    const node = nodes[index];
    if (node.rightIdx >= 0) {
      if (node.rightIdx <= index)
        throw new Error('BVH children must follow their parent.');
      pending.push(
        { index: index + 1, depth: depth + 1 },
        { index: node.rightIdx, depth: depth + 1 }
      );
    }
  }
  return maximum;
}

const bv = (min: vec3, max: vec3): BoundingVolume => {
  return { min, max, rightIdx: -1, faces: [] };
};

export const facesBV = (faces: Face[], vertices: vec3[]): BoundingVolume => {
  // find root BV dimensions
  const min = vec3.fromValues(
    Number.MAX_SAFE_INTEGER,
    Number.MAX_SAFE_INTEGER,
    Number.MAX_SAFE_INTEGER
  );
  const max = vec3.fromValues(
    Number.MIN_SAFE_INTEGER,
    Number.MIN_SAFE_INTEGER,
    Number.MIN_SAFE_INTEGER
  );

  for (const face of faces) {
    for (const point of face.points) {
      const position = vertices[point.position];
      vec3.min(min, min, position);
      vec3.max(max, max, position);
    }
  }

  const d = vec3.create();
  vec3.sub(d, max, min);

  for (let i = 0; i < 3; i++) {
    if (d[i] < BV_MIN_DELTA) {
      max[i] += BV_MIN_DELTA;
    }
  }

  return bv(min, max);
};

export const facesBVH = (
  faces: Face[],
  vertices: vec3[],
  bvh: BoundingVolumeHierarchy = [],
  depth = 0,
  options: BVHOptions = defaults
): BoundingVolumeHierarchy => {
  if (faces.length === 0) return bvh;

  const bv = facesBV(faces, vertices);
  bvh.push(bv);

  subdivide(faces, vertices, bvh, depth, options);
  return bvh;
};

const axisMidpoint = (axis: Axis, f: Face, vertices: vec3[]): number => {
  return (
    (vertices[f.points[0].position][axis] +
      vertices[f.points[1].position][axis] +
      vertices[f.points[2].position][axis]) /
    3
  );
};

/** Choose a split by expected box traversal area, rather than triangle count. */
function sahPartition(faces: Face[], vertices: vec3[]) {
  const data = new Float64Array(faces.length * 9),
    binCount = 16;
  faces.forEach((face, index) => {
    for (let axis = 0; axis < 3; axis++) {
      const values = face.points.map((point) => vertices[point.position][axis]);
      data[index * 9 + axis] = Math.min(...values);
      data[index * 9 + axis + 3] = Math.max(...values);
      data[index * 9 + axis + 6] = (values[0] + values[1] + values[2]) / 3;
    }
  });
  const area = (min: vec3, max: vec3) => {
    const x = max[0] - min[0],
      y = max[1] - min[1],
      z = max[2] - min[2];
    return 2 * (x * y + y * z + z * x);
  };
  let bestCost = Infinity;
  let split:
    | { axis: number; low: number; scale: number; bin: number }
    | undefined;
  for (let axis = 0; axis < 3; axis++) {
    let low = Infinity,
      high = -Infinity;
    for (let i = 0; i < faces.length; i++) {
      const c = data[i * 9 + axis + 6];
      low = Math.min(low, c);
      high = Math.max(high, c);
    }
    if (!(high > low)) continue;
    const scale = binCount / (high - low);
    const bins = Array.from({ length: binCount }, () => ({
      count: 0,
      min: vec3.fromValues(Infinity, Infinity, Infinity),
      max: vec3.fromValues(-Infinity, -Infinity, -Infinity),
    }));
    for (let i = 0; i < faces.length; i++) {
      const bin =
        bins[
          Math.min(
            binCount - 1,
            Math.floor((data[i * 9 + axis + 6] - low) * scale)
          )
        ];
      bin.count++;
      for (let a = 0; a < 3; a++) {
        bin.min[a] = Math.min(bin.min[a], data[i * 9 + a]);
        bin.max[a] = Math.max(bin.max[a], data[i * 9 + a + 3]);
      }
    }
    const rightCost = new Float64Array(binCount),
      rightCount = new Uint32Array(binCount);
    const min = vec3.fromValues(Infinity, Infinity, Infinity),
      max = vec3.fromValues(-Infinity, -Infinity, -Infinity);
    let count = 0;
    for (let b = binCount - 1; b >= 0; b--) {
      if (bins[b].count) {
        vec3.min(min, min, bins[b].min);
        vec3.max(max, max, bins[b].max);
      }
      count += bins[b].count;
      rightCount[b] = count;
      rightCost[b] = count ? count * area(min, max) : 0;
    }
    vec3.set(min, Infinity, Infinity, Infinity);
    vec3.set(max, -Infinity, -Infinity, -Infinity);
    count = 0;
    for (let b = 0; b < binCount - 1; b++) {
      if (bins[b].count) {
        vec3.min(min, min, bins[b].min);
        vec3.max(max, max, bins[b].max);
      }
      count += bins[b].count;
      if (!count || !rightCount[b + 1]) continue;
      const cost = count * area(min, max) + rightCost[b + 1];
      if (cost < bestCost) {
        bestCost = cost;
        split = { axis, low, scale, bin: b };
      }
    }
  }
  if (!split) return undefined;
  const left: Face[] = [],
    right: Face[] = [];
  faces.forEach((face, i) => {
    (Math.min(
      binCount - 1,
      Math.floor((data[i * 9 + split.axis + 6] - split.low) * split.scale)
    ) <= split.bin
      ? left
      : right
    ).push(face);
  });
  return [left, right];
}

const splitAcross = (
  axis: Axis,
  faces: Face[],
  vertices: vec3[],
  bvh: BoundingVolumeHierarchy,
  depth: number,
  options: BVHOptions = defaults
): BoundingVolume[] => {
  const parent = bvh[bvh.length - 1];
  const sorted = faces.toSorted((a, b) => {
    return axisMidpoint(axis, a, vertices) - axisMidpoint(axis, b, vertices);
  });
  const mid = Math.floor(sorted.length / 2);
  const left = sorted.slice(0, mid);
  const right = sorted.slice(mid);

  if (left.length > 0) {
    facesBVH(left, vertices, bvh, depth, options);
  }
  if (right.length > 0) {
    parent.rightIdx = bvh.length;
    facesBVH(right, vertices, bvh, depth, options);
  }

  return bvh;
};

export const subdivide = (
  faces: Face[],
  vertices: vec3[],
  bvh: BoundingVolumeHierarchy,
  depth: number,
  options: BVHOptions = defaults
) => {
  const parent = bvh[bvh.length - 1];
  depth++;

  if (
    faces.length <= options.leafSoftMaxSize ||
    depth >= Math.min(BVH_MAX_DEPTH, options.maxDepth)
  ) {
    for (let i = 0; i < faces.length; i++) {
      parent.faces.push(faces[i].idx);
    }
    return [];
  }

  const partition = sahPartition(faces, vertices);
  if (partition) {
    facesBVH(partition[0], vertices, bvh, depth, options);
    parent.rightIdx = bvh.length;
    facesBVH(partition[1], vertices, bvh, depth, options);
    return bvh;
  }

  const d = vec3.create();
  vec3.sub(d, parent.max, parent.min);
  const largestDelta = Math.max(...d);
  if (largestDelta === d[0]) {
    return splitAcross(Axis.X, faces, vertices, bvh, depth, options);
  } else if (largestDelta === d[1]) {
    return splitAcross(Axis.Y, faces, vertices, bvh, depth, options);
  } else {
    return splitAcross(Axis.Z, faces, vertices, bvh, depth, options);
  }
};
