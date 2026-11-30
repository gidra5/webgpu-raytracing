import { vec3 } from 'gl-matrix';
import { Face } from './scene/geometry';
export const BVH_MAX_DEPTH = 32;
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
