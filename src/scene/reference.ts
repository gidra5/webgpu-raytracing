import { vec3 } from 'gl-matrix';
import wavefrontObjParser from 'obj-file-parser';
import { createFace, type Model, type Material, type Face } from './geometry';
import { facesBVH } from '../bv';

type ObjVertex = { x: number; y: number; z: number };
type ObjTexture = { u: number; v: number; w: number };

const objVertToVec3 = (v: ObjVertex) => vec3.fromValues(v.x, v.y, v.z);
const objTexToVec3 = (v: ObjTexture) => vec3.fromValues(v.u, v.v, v.w);

export const loadModels = async () => {
  const objFile = await import('@assets/raytraced-scene.obj?raw');
  const objParser = new wavefrontObjParser(objFile.default);
  const objParsed = objParser.parse();

  const mtlFile = await import('@assets/raytraced-scene.mtl?raw');
  const materials: Material[] = [];
  for (const line of mtlFile.default.split(/\r?\n/)) {
    const [command, ...parts] = line.trim().split(/\s+/);
    if (command === 'newmtl')
      materials.push({
        name: parts.join(' '),
        color: vec3.fromValues(0.8, 0.8, 0.8),
        emission: vec3.create(),
      });
    else if ((command === 'Kd' || command === 'Ke') && materials.length) {
      const value = vec3.fromValues(
        Number(parts[0]),
        Number(parts[1]),
        Number(parts[2])
      );
      materials[materials.length - 1][command === 'Kd' ? 'color' : 'emission'] =
        value;
    }
  }

  let verticesOffset = 0;
  let normalsOffset = 0;
  let uvsOffset = 0;
  const models: Model[] = [];

  objParsed.models.forEach((data, i) => {
    const { faces, name } = data;

    const vertices = data.vertices.map(objVertToVec3);
    const normals = data.vertexNormals.map(objVertToVec3);
    const uvs = data.textureCoords.map(objTexToVec3);

    const _faces = faces
      .map((f): Face => {
        const i0 = f.vertices[0].vertexIndex - 1 - verticesOffset;
        const i1 = f.vertices[1].vertexIndex - 1 - verticesOffset;
        const i2 = f.vertices[2].vertexIndex - 1 - verticesOffset;
        const j0 = f.vertices[0].vertexNormalIndex - 1 - normalsOffset;
        const j1 = f.vertices[1].vertexNormalIndex - 1 - normalsOffset;
        const j2 = f.vertices[2].vertexNormalIndex - 1 - normalsOffset;
        const k0 = f.vertices[0].textureCoordsIndex - 1 - uvsOffset;
        const k1 = f.vertices[1].textureCoordsIndex - 1 - uvsOffset;
        const k2 = f.vertices[2].textureCoordsIndex - 1 - uvsOffset;

        const p0 = vertices[i0];
        const p1 = vertices[i1];
        const p2 = vertices[i2];

        const materialIdx = materials.findIndex(
          ({ name }) => name === f.material
        );

        return createFace({
          idx: i,
          materialIdx,
          p0,
          p1,
          p2,
          points: [
            { position: i0, normal: j0, texture: k0 },
            { position: i1, normal: j1, texture: k1 },
            { position: i2, normal: j2, texture: k2 },
          ],
        });
      })
      .map((face, i) => ({ ...face, idx: i }));

    const bvh = facesBVH(_faces, vertices);

    models.push({ name, faces: _faces, bvh, normals, vertices, uvs });
    verticesOffset += vertices.length;
    normalsOffset += normals.length;
    uvsOffset += uvs.length;
  });

  return { models, materials };
};
