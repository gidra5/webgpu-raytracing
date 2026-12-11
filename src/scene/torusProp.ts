import { mat3, mat4, quat, vec3 } from 'gl-matrix';
import { facesBVH } from '../bv';
import { createFace, type Material, type Model } from './geometry';

export const torusPropObjects = ['TORUS glass cube', 'TORUS diffuse torus'];

// Rest on the original floor, behind the teapot and to Suzanne's right.
const center = vec3.fromValues(2.6, -2.282328 + 1, -5.6);
const eye = vec3.fromValues(3.8, 0.7, -2.5);
const orientation = quat.fromMat3(
  quat.create(),
  mat3.fromMat4(
    mat3.create(),
    mat4.targetTo(mat4.create(), eye, center, vec3.fromValues(0, 1, 0))
  )
);
export const torusPropCamera = {
  name: 'TORUS in glass',
  position: Array.from(eye),
  orientation: Array.from(quat.normalize(orientation, orientation)),
};

type Point = Model['faces'][number]['points'][number];

export function createTorusProp(materialOffset: number) {
  const materials: Material[] = [
    {
      name: torusPropObjects[0],
      color: vec3.fromValues(1, 1, 1),
      emission: vec3.create(),
      metallic: 0,
      roughness: 0,
      transmission: 1,
      ior: 1.5,
      doubleSided: true,
    },
    {
      name: torusPropObjects[1],
      color: vec3.fromValues(0.8, 0.22, 0.035),
      emission: vec3.create(),
      // The renderer's Lambertian material, without a dielectric glossy lobe.
      metallic: -1,
      roughness: 1,
      transmission: 0,
    },
  ];
  function mesh(
    name: string,
    material: number,
    vertices: vec3[],
    normals: vec3[],
    uvs: vec3[],
    triangles: [Point, Point, Point][]
  ): Model {
    const faces = triangles.map((points, idx) =>
      createFace({
        idx,
        materialIdx: materialOffset + material,
        points,
        p0: vertices[points[0].position],
        p1: vertices[points[1].position],
        p2: vertices[points[2].position],
      })
    );
    return {
      name,
      vertices,
      normals,
      uvs,
      faces,
      bvh: facesBVH(faces, vertices),
    };
  }

  const cubeVertices: vec3[] = [],
    cubeNormals: vec3[] = [],
    cubeUVs: vec3[] = [],
    cubeTriangles: [Point, Point, Point][] = [];
  // One outward-facing boundary: no inner shell or air cavity.
  for (const [axis, sign, u, v] of [
    [0, 1, 1, 2],
    [0, -1, 2, 1],
    [1, 1, 2, 0],
    [1, -1, 0, 2],
    [2, 1, 0, 1],
    [2, -1, 1, 0],
  ]) {
    const start = cubeVertices.length;
    for (const [a, b] of [
      [-1, -1],
      [1, -1],
      [1, 1],
      [-1, 1],
    ]) {
      const p = vec3.clone(center),
        n = vec3.create();
      p[axis] += sign;
      p[u] += a;
      p[v] += b;
      n[axis] = sign;
      cubeVertices.push(p);
      cubeNormals.push(n);
      cubeUVs.push(vec3.fromValues((a + 1) / 2, (b + 1) / 2, 0));
    }
    for (const triangle of [
      [0, 1, 2],
      [0, 2, 3],
    ])
      cubeTriangles.push(
        triangle.map((i) => ({
          position: start + i,
          normal: start + i,
          texture: start + i,
        })) as [Point, Point, Point]
      );
  }

  const major = 64,
    minor = 24,
    radius = 0.55,
    tube = 0.18;
  const vertices: vec3[] = [],
    normals: vec3[] = [],
    uvs: vec3[] = [],
    triangles: [Point, Point, Point][] = [];
  for (let i = 0; i < major; i++) {
    const u = (i * 2 * Math.PI) / major;
    for (let j = 0; j < minor; j++) {
      const v = (j * 2 * Math.PI) / minor;
      const n = vec3.fromValues(
        Math.cos(u) * Math.cos(v),
        Math.sin(u) * Math.cos(v),
        Math.sin(v)
      );
      vertices.push(
        vec3.fromValues(
          center[0] + (radius + tube * Math.cos(v)) * Math.cos(u),
          center[1] + (radius + tube * Math.cos(v)) * Math.sin(u),
          center[2] + tube * Math.sin(v)
        )
      );
      normals.push(n);
    }
  }
  // Shared periodic positions close the torus; separate seam UVs keep each
  // triangle's texture/derivative chart continuous.
  for (let i = 0; i <= major; i++)
    for (let j = 0; j <= minor; j++)
      uvs.push(vec3.fromValues(i / major, j / minor, 0));
  const point = (i: number, j: number): Point => ({
    position: (i % major) * minor + (j % minor),
    normal: (i % major) * minor + (j % minor),
    texture: i * (minor + 1) + j,
  });
  for (let i = 0; i < major; i++)
    for (let j = 0; j < minor; j++) {
      triangles.push([point(i, j), point(i + 1, j), point(i + 1, j + 1)]);
      triangles.push([point(i, j), point(i + 1, j + 1), point(i, j + 1)]);
    }
  return {
    materials,
    models: [
      mesh(
        torusPropObjects[0],
        0,
        cubeVertices,
        cubeNormals,
        cubeUVs,
        cubeTriangles
      ),
      mesh(torusPropObjects[1], 1, vertices, normals, uvs, triangles),
    ],
  };
}
