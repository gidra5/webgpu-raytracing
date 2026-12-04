import { vec3 } from 'gl-matrix';
import { createFace, type Model } from '../../src/scene/geometry';
import { facesBVH } from '../../src/bv';

export function cube(): Model {
  const vertices = [
    [-1, -1, -1],
    [1, -1, -1],
    [1, 1, -1],
    [-1, 1, -1],
    [-1, -1, 1],
    [1, -1, 1],
    [1, 1, 1],
    [-1, 1, 1],
  ].map((p) => vec3.fromValues(p[0], p[1], p[2]));
  const triangles = [
    [4, 5, 6],
    [4, 6, 7],
    [1, 0, 3],
    [1, 3, 2],
    [5, 1, 2],
    [5, 2, 6],
    [0, 4, 7],
    [0, 7, 3],
    [7, 6, 2],
    [7, 2, 3],
    [0, 1, 5],
    [0, 5, 4],
  ];
  const faces = triangles.map((t, idx) =>
    createFace({
      idx,
      materialIdx: 0,
      p0: vertices[t[0]],
      p1: vertices[t[1]],
      p2: vertices[t[2]],
      points: t.map((position) => ({ position, normal: 0, texture: 0 })) as any,
    })
  );
  return {
    name: 'Orbit cube',
    vertices,
    faces,
    normals: [vec3.fromValues(0, 0, 1)],
    uvs: [vec3.create()],
    bvh: facesBVH(faces, vertices),
  };
}

export function wall(points: number[][]): Model {
  const vertices = points.map((p) => vec3.fromValues(p[0], p[1], p[2]));
  const faces = [
    [0, 1, 2],
    [0, 2, 3],
  ].map((t, idx) =>
    createFace({
      idx,
      materialIdx: 1,
      p0: vertices[t[0]],
      p1: vertices[t[1]],
      p2: vertices[t[2]],
      points: t.map((position) => ({ position, normal: 0, texture: 0 })) as any,
    })
  );
  return {
    name: 'Corner wall',
    vertices,
    faces,
    normals: [vec3.fromValues(0, 1, 0)],
    uvs: [vec3.create()],
    bvh: facesBVH(faces, vertices),
  };
}
