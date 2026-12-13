import { mat4, vec3 } from 'gl-matrix';
import { facesBVH } from '../../src/bv';
import { createFace, type Model } from '../../src/scene/geometry';

/** Controlled complexity fixtures: tessellation changes without changing the
 * cube surfaces, then instance count changes with fixed mesh detail/bounds. */
export function visibilityScene(instances: number, subdivisions: number) {
  const vertices: Model['vertices'] = [],
    faces: Model['faces'] = [],
    normals: Model['normals'] = [];
  for (let axis = 0; axis < 3; axis++)
    for (const sign of [-1, 1]) {
      const normal = vec3.create();
      normal[axis] = sign;
      const normalIndex = normals.push(normal) - 1;
      for (let y = 0; y < subdivisions; y++)
        for (let x = 0; x < subdivisions; x++) {
          const first = vertices.length;
          for (const [u, v] of [
            [x, y],
            [x + 1, y],
            [x + 1, y + 1],
            [x, y + 1],
          ]) {
            const p = vec3.create();
            p[axis] = sign * 0.18;
            p[(axis + 1) % 3] = (u / subdivisions - 0.5) * 0.36;
            p[(axis + 2) % 3] = (v / subdivisions - 0.5) * 0.36;
            vertices.push(p);
          }
          for (const corners of [
            [0, 1, 2],
            [0, 2, 3],
          ]) {
            if (sign < 0) corners.reverse();
            const positions = corners.map((i) => first + i);
            faces.push(
              createFace({
                idx: faces.length,
                materialIdx: 0,
                p0: vertices[positions[0]],
                p1: vertices[positions[1]],
                p2: vertices[positions[2]],
                points: positions.map((position) => ({
                  position,
                  normal: normalIndex,
                  texture: 0,
                })) as Model['faces'][number]['points'],
              })
            );
          }
        }
    }
  const source: Model = {
    name: 'Tessellated cube',
    vertices,
    faces,
    normals,
    uvs: [vec3.create()],
    bvh: facesBVH(faces, vertices),
  };
  const side = Math.round(Math.cbrt(instances));
  const models = Array.from({ length: instances }, (_, i) => {
    const xyz = [
      i % side,
      Math.floor(i / side) % side,
      Math.floor(i / (side * side)),
    ];
    const matrix = mat4.fromTranslation(mat4.create(), [
      -4 + (xyz[0] * 14) / (side - 1),
      -1.8 + (xyz[1] * 3.6) / (side - 1),
      -4 + (xyz[2] * 3) / (side - 1),
    ]);
    return { ...source, source, name: 'Cube ' + i, matrix };
  });
  return {
    name: `Cubes ${instances} / subdivisions ${subdivisions}`,
    models,
    materials: [
      {
        name: 'Diffuse',
        color: vec3.fromValues(0.8, 0.8, 0.8),
        emission: vec3.create(),
        doubleSided: true,
      },
    ],
  };
}
