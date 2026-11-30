import { expect, it } from 'vitest';
import { mat4, vec3 } from 'gl-matrix';
import { createGPU } from '../src/gpu';
import { createSceneUploader } from '../src/scene/upload';
import { createFace, type Model } from '../src/scene/geometry';
import { refitMesh } from '../src/scene/acceleration';
import { facesBVH } from '../src/bv';
import structs from '../src/shaders/structs';
import intervals from '../src/shaders/intervals';
import constants from '../src/shaders/constants';
import intersections from '../src/shaders/rayIntersect';
import bvh from '../src/shaders/bvh';

// Independent world-space Möller–Trumbore reference, with no bounding volumes.
function brute(models: Model[], x: number, y: number) {
  let nearest = 1000,
    object = -1;
  models.forEach((instance, index) => {
    const mesh = instance.source ?? instance;
    for (const face of mesh.faces) {
      const [a, b, c] = face.points.map((p) =>
        vec3.transformMat4(
          vec3.create(),
          mesh.vertices[p.position],
          instance.matrix!
        )
      );
      const e1 = vec3.sub(vec3.create(), b, a),
        e2 = vec3.sub(vec3.create(), c, a);
      const h = vec3.cross(vec3.create(), [0, 0, -1], e2),
        det = vec3.dot(e1, h);
      if (Math.abs(det) < 1e-10) continue;
      const s = vec3.sub(vec3.create(), [x, y, 5], a),
        u = vec3.dot(s, h) / det;
      const q = vec3.cross(vec3.create(), s, e1),
        v = -q[2] / det,
        t = vec3.dot(e2, q) / det;
      if (u >= 0 && v >= 0 && u + v <= 1 && t > 0.0001 && t < nearest) {
        nearest = t;
        object = index;
      }
    }
  });
  return { nearest, object };
}

it('matches brute force for shared, transformed, and deformed meshes after refitting', async () => {
  const canvas = document.createElement('canvas'),
    gpu = await createGPU(canvas.getContext('webgpu')!);
  const vertices = [
    vec3.fromValues(-0.8, -0.7, 0),
    vec3.fromValues(0.8, -0.7, 0),
    vec3.fromValues(0, 0.8, 0),
  ];
  const face = () =>
    createFace({
      idx: 0,
      materialIdx: 0,
      p0: vertices[0],
      p1: vertices[1],
      p2: vertices[2],
      points: [0, 1, 2].map((position) => ({
        position,
        normal: 0,
        texture: 0,
      })) as any,
    });
  const mesh: Model = {
    name: 'Mesh',
    vertices,
    normals: [vec3.fromValues(0, 0, 1)],
    uvs: [vec3.create()],
    faces: [face()],
    bvh: [],
  };
  mesh.bvh = facesBVH(mesh.faces, vertices);
  const models = Array.from({ length: 12 }, (_, i) => {
    const matrix = mat4.fromTranslation(mat4.create(), [
      ((i % 4) - 1.5) * 1.7,
      (Math.floor(i / 4) - 1) * 1.7,
      -i * 0.09,
    ]);
    mat4.rotateY(matrix, matrix, i * 0.17);
    mat4.scale(matrix, matrix, [0.7 + i * 0.03, 1.1, 0.6]);
    return { ...mesh, name: 'Instance ' + i, source: mesh, matrix };
  });
  gpu.device.pushErrorScope('validation');
  try {
    const scene = await createSceneUploader(gpu).loadModelsToBuffers(models);
    const output = gpu.createStorageBuffer(
      16 * 21 * 17,
      'Intersection results',
      GPUBufferUsage.COPY_SRC
    );
    const readback = gpu.device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const { pipeline, bindGroups } = gpu.computePipeline({
      shader: (x) => `${structs}${constants}${intervals}
      ${x.bindVarBuffer('read-only-storage', 'models:array<Model>', scene.modelsBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'faces:array<Face>', scene.facesBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'vertices:array<vec3f>', scene.verticesBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'bvh:array<BoundingVolume>', scene.bvhBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'bvhFaces:array<u32>', scene.bvhFacesBuffer)}
      ${x.bindVarBuffer('storage', 'results:array<vec4f>', output)}
      fn faceVertex(f:Face,i:u32)->vec3f{return vertices[f.points[i].position];}
      fn visibleMaterial(f:Face,uv:vec2f,front:bool)->bool{return true;}
      ${intersections}${bvh(scene.tlasOffset)}
      @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3u){
        let ray=Ray(vec3f((f32(id.x)-10.0)*.4,(f32(id.y)-8.0)*.3,5),vec3f(0,0,-1));
        let hit=rayIntersectBVH(ray,Interval(.0001,1000));
        results[id.y*21u+id.x]=vec4f(hit.barycentric.x,f32(hit.objectIdx),f32(hit.hit),0);
      }`,
    });
    for (let pose = 0; pose < 2; pose++) {
      if (pose) {
        vertices[2][2] = 1.3;
        mesh.faces[0] = face();
        refitMesh(mesh);
        mat4.translate(models[4].matrix!, models[4].matrix!, [0.4, 0.2, 1]);
        scene.updateGeometry();
      }
      const encoder = gpu.device.createCommandEncoder(),
        pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(21, 17);
      pass.end();
      encoder.copyBufferToBuffer(output, readback);
      gpu.device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const actual = new Float32Array(readback.getMappedRange().slice(0));
      readback.unmap();
      for (let y = 0; y < 17; y++)
        for (let x = 0; x < 21; x++) {
          const expected = brute(models, (x - 10) * 0.4, (y - 8) * 0.3),
            i = (y * 21 + x) * 4;
          expect(actual[i + 2], `pose ${pose}, ray ${x},${y}`).toBe(
            expected.object < 0 ? 0 : 1
          );
          if (expected.object >= 0) {
            expect(actual[i]).toBeCloseTo(expected.nearest, 4);
            expect(actual[i + 1]).toBe(expected.object);
          }
        }
    }
  } finally {
    expect(await gpu.device.popErrorScope()).toBe(null);
    gpu.dispose();
  }
});
