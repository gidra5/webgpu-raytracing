import { vec3 } from 'gl-matrix';
import { facesBVH } from '../bv';
import { createFace, type Material, type Model } from './geometry';

export const reflectiveRoomObjects = [
  'Reflective room walls',
  'Reflective room floor',
  'Reflective room half ceiling',
  'Blue cube',
];

export function createReflectiveRoom(materialOffset: number) {
  // Match the source room's right boundary, floor, ceiling and depth.
  const left = 4.164321,
    right = left + 8.488436,
    bottom = -2.286782,
    top = 3.20567,
    back = -7.768121,
    front = -0.324027,
    middle = (left + right) / 2;
  const materials: Material[] = [
    {
      name: 'Reflective room mirror',
      color: vec3.fromValues(0.96, 0.96, 0.96),
      emission: vec3.create(),
      metallic: 1,
      roughness: 0,
    },
    {
      name: 'Reflective room floor',
      color: vec3.fromValues(0.65, 0.65, 0.65),
      emission: vec3.create(),
      metallic: 0,
      roughness: 0.8,
    },
    {
      name: 'Blue cube',
      color: vec3.fromValues(0.025, 0.12, 0.8),
      emission: vec3.create(),
      metallic: 0,
      roughness: 0.6,
    },
  ];
  function mesh(name: string, material: number, quads: number[][][]): Model {
    const vertices: vec3[] = [],
      normals: vec3[] = [],
      uvs: vec3[] = [],
      faces: Model['faces'] = [];
    for (const quad of quads) {
      const offset = vertices.length;
      vertices.push(...quad.map((p) => vec3.fromValues(p[0], p[1], p[2])));
      uvs.push(
        ...[
          [0, 0],
          [1, 0],
          [1, 1],
          [0, 1],
        ].map(([u, v]) => vec3.fromValues(u, v, 0))
      );
      const normal = normals.length;
      for (const indices of [
        [0, 1, 2],
        [0, 2, 3],
      ]) {
        const points = indices.map((i) => ({
          position: offset + i,
          normal,
          texture: offset + i,
        })) as Model['faces'][number]['points'];
        const face = createFace({
          idx: faces.length,
          materialIdx: materialOffset + material,
          p0: vertices[points[0].position],
          p1: vertices[points[1].position],
          p2: vertices[points[2].position],
          points,
        });
        if (indices[1] === 1)
          normals.push(
            vec3.fromValues(face.plane[0], face.plane[1], face.plane[2])
          );
        faces.push(face);
      }
    }
    return {
      name,
      vertices,
      normals,
      uvs,
      faces,
      bvh: facesBVH(faces, vertices),
    };
  }
  const centerZ = (back + front) / 2,
    x0 = middle - 0.9,
    x1 = middle + 0.9,
    y0 = bottom,
    y1 = bottom + 1.8,
    z0 = centerZ - 0.9,
    z1 = centerZ + 0.9;
  const models = [
    // Inward-facing outer walls; the left side connects to the original room.
    mesh(reflectiveRoomObjects[0], 0, [
      [
        [right, bottom, back],
        [right, bottom, front],
        [right, top, front],
        [right, top, back],
      ],
      [
        [left, bottom, back],
        [right, bottom, back],
        [right, top, back],
        [left, top, back],
      ],
      [
        [right, bottom, front],
        [left, bottom, front],
        [left, top, front],
        [right, top, front],
      ],
    ]),
    mesh(reflectiveRoomObjects[1], 1, [
      [
        [left, bottom, back],
        [left, bottom, front],
        [right, bottom, front],
        [right, bottom, back],
      ],
    ]),
    // The left half is open to the environment; the right half is mirrored.
    mesh(reflectiveRoomObjects[2], 0, [
      [
        [middle, top, back],
        [right, top, back],
        [right, top, front],
        [middle, top, front],
      ],
    ]),
    mesh(reflectiveRoomObjects[3], 2, [
      [
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
      ],
      [
        [x1, y0, z0],
        [x0, y0, z0],
        [x0, y1, z0],
        [x1, y1, z0],
      ],
      [
        [x1, y0, z1],
        [x1, y0, z0],
        [x1, y1, z0],
        [x1, y1, z1],
      ],
      [
        [x0, y0, z0],
        [x0, y0, z1],
        [x0, y1, z1],
        [x0, y1, z0],
      ],
      [
        [x0, y1, z1],
        [x1, y1, z1],
        [x1, y1, z0],
        [x0, y1, z0],
      ],
      [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y0, z1],
        [x0, y0, z1],
      ],
    ]),
  ];
  return { models, materials };
}
