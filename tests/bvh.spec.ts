import { expect, it } from 'vitest';
import { mat4, vec3 } from 'gl-matrix';
import { createGPU } from '../src/gpu';
import { createSceneUploader } from '../src/scene/upload';
import { createFace, type Model } from '../src/scene/geometry';
import { refitMesh } from '../src/scene/acceleration';
import { facesBVH } from '../src/bv';
import structs from '../src/shaders/structs';
import { defs } from '../src/shaders/structs';
import intervals from '../src/shaders/intervals';
import constants from '../src/shaders/constants';
import intersections from '../src/shaders/rayIntersect';
import bvh from '../src/shaders/bvh';

// Independent world-space Möller–Trumbore reference, with no bounding volumes.
function brute(
  models: Model[],
  origin: vec3,
  direction: vec3,
  maxDistance = 1000,
  minDistance = 0.0001
) {
  let nearest = maxDistance,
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
      const h = vec3.cross(vec3.create(), direction, e2),
        det = vec3.dot(e1, h);
      if (Math.abs(det) < 1e-10) continue;
      const s = vec3.sub(vec3.create(), origin, a),
        u = vec3.dot(s, h) / det;
      const q = vec3.cross(vec3.create(), s, e1),
        v = vec3.dot(direction, q) / det,
        t = vec3.dot(e2, q) / det;
      if (u >= 0 && v >= 0 && u + v <= 1 && t > minDistance && t < nearest) {
        nearest = t;
        object = index;
      }
    }
  });
  return { nearest, object };
}

it('matches brute force while reusing private traversal stacks across different rays and refitted instances', async () => {
  expect(defs.structs.BoundingVolume.size).toBe(32);
  expect(defs.structs.Face.size).toBe(96);
  const canvas = document.createElement('canvas'),
    gpu = await createGPU(canvas.getContext('webgpu')!);
  const vertices = [
    vec3.fromValues(-0.8, -0.7, 0),
    vec3.fromValues(0.8, -0.7, 0),
    vec3.fromValues(0, 0.8, 0),
    vec3.fromValues(-1.2, -0.7, -0.3),
    vec3.fromValues(-0.6, 0.9, -0.2),
    vec3.fromValues(-1.6, 0.4, -0.1),
    vec3.fromValues(1, -0.4, 0.2),
    vec3.fromValues(1.8, 0, 0.4),
    vec3.fromValues(1, 0.8, 0.1),
  ];
  const face = (idx = 0) =>
    createFace({
      idx,
      materialIdx: 0,
      p0: vertices[idx * 3],
      p1: vertices[idx * 3 + 1],
      p2: vertices[idx * 3 + 2],
      points: [0, 1, 2].map((corner) => ({
        position: idx * 3 + corner,
        normal: 0,
        texture: 0,
      })) as any,
    });
  const mesh: Model = {
    name: 'Mesh',
    vertices,
    normals: [vec3.fromValues(0, 0, 1)],
    uvs: [vec3.create()],
    faces: [face(0), face(1), face(2)],
    bvh: [],
  };
  mesh.bvh = facesBVH(mesh.faces, vertices, [], 0, {
    maxDepth: 32,
    leafSoftMaxSize: 1,
  });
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
    const rays: { origin: vec3; direction: vec3 }[] = [];
    for (let y = 0; y < 17; y++)
      for (let x = 0; x < 21; x++)
        rays.push({
          origin: [(x - 10) * 0.4, (y - 8) * 0.3, 5],
          direction: [0, 0, -1],
        });
    for (let i = 0; i < 96; i++) {
      const origin: vec3 = [0.3, -0.2, 5];
      rays.push({
        origin,
        direction: vec3.normalize(vec3.create(), [
          ((i % 12) - 5.5) * 0.6 - origin[0],
          (Math.floor(i / 12) - 3.5) * 0.5 - origin[1],
          -5.5,
        ]),
      });
    }
    rays.push({ origin: [0, 0, 5], direction: [1e-25, 0, -1] });
    const rayData = new Float32Array(rays.length * 8);
    rays.forEach((ray, i) => {
      rayData.set(ray.origin, i * 8);
      rayData.set(ray.direction, i * 8 + 4);
    });
    const rayBuffer = gpu.createStorageBuffer(
      rayData.byteLength,
      'Brute-force comparison rays',
      GPUBufferUsage.COPY_DST
    );
    gpu.writeBuffer(rayBuffer, 0, rayData);
    const output = gpu.createStorageBuffer(
      64 * rays.length,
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
      ${x.bindVarBuffer('read-only-storage', 'bvh:array<BoundingVolume>', scene.bvhBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'bvhFaces:array<u32>', scene.bvhFacesBuffer)}
      ${x.bindVarBuffer('storage', 'results:array<vec4f>', output)}
      ${x.bindVarBuffer('read-only-storage', 'rays:array<Ray>', rayBuffer)}
      fn faceVertex(f:Face,i:u32)->vec3f{return f.p0;}
      fn visibleMaterial(f:Face,uv:vec2f,front:bool)->bool{return true;}
      ${intersections}${bvh(scene.tlasOffset, scene.meshStackDepth, scene.instanceStackDepth)}
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
        if id.x>=arrayLength(&rays){return;}
        let ray=rays[id.x];
        let hit=rayIntersectBVH(ray,Interval(.0001,1000));
        let shadow=rayIntersectBVHAnyHit(ray,5.5);
        let farRay=Ray(vec3f(1000,1000,1000),vec3f(1,0,0));
        let farMiss=rayIntersectBVH(farRay,Interval(.0001,1000));
        let reverseRay=Ray(ray.pos+ray.dir*6.,-ray.dir);
        let reverseHit=rayIntersectBVH(reverseRay,Interval(.0001,1000));
        let repeatedHit=rayIntersectBVH(ray,Interval(.0001,1000));
        let at=id.x*4u;
        results[at]=vec4f(hit.barycentric.x,f32(hit.objectIdx),f32(hit.hit),f32(hit.faceIdx));
        results[at+1u]=vec4f(f32(shadow),f32(farMiss.hit),farMiss.barycentric.x,f32(farMiss.objectIdx));
        results[at+2u]=vec4f(reverseHit.barycentric.x,f32(reverseHit.objectIdx),f32(reverseHit.hit),f32(reverseHit.faceIdx));
        results[at+3u]=vec4f(repeatedHit.barycentric.x,f32(repeatedHit.objectIdx),f32(repeatedHit.hit),f32(repeatedHit.faceIdx));
      }`,
    });
    for (let pose = 0; pose < 2; pose++) {
      if (pose) {
        vertices[0][0] += 0.2;
        vertices[0][2] = -0.6;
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
      pass.dispatchWorkgroups(Math.ceil(rays.length / 64));
      pass.end();
      encoder.copyBufferToBuffer(output, readback);
      gpu.device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const actual = new Float32Array(readback.getMappedRange().slice(0));
      readback.unmap();
      rays.forEach((ray, index) => {
        const expected = brute(models, ray.origin, ray.direction),
          i = index * 16;
        expect(actual[i + 2], `pose ${pose}, ray ${index}`).toBe(
          expected.object < 0 ? 0 : 1
        );
        if (expected.object >= 0) {
          expect(actual[i]).toBeCloseTo(expected.nearest, 4);
          expect(actual[i + 1]).toBe(expected.object);
        }
        expect(actual[i + 4], `shadow, pose ${pose}, ray ${index}`).toBe(
          Number(
            brute(models, ray.origin, ray.direction, 5.5, 0.00001).object >= 0
          )
        );
        expect(actual[i + 5], `far miss, pose ${pose}, ray ${index}`).toBe(0);
        expect(actual[i + 6], `far distance, pose ${pose}, ray ${index}`).toBe(
          1000
        );
        const reverseOrigin = vec3.scaleAndAdd(
            vec3.create(),
            ray.origin,
            ray.direction,
            6
          ),
          reverseDirection = vec3.negate(vec3.create(), ray.direction),
          reverseExpected = brute(models, reverseOrigin, reverseDirection);
        expect(actual[i + 10], `reverse, pose ${pose}, ray ${index}`).toBe(
          Number(reverseExpected.object >= 0)
        );
        if (reverseExpected.object >= 0) {
          expect(actual[i + 8]).toBeCloseTo(reverseExpected.nearest, 4);
          expect(actual[i + 9]).toBe(reverseExpected.object);
        }
        expect(
          Array.from(actual.subarray(i + 12, i + 16)),
          `repeat after different queries, pose ${pose}, ray ${index}`
        ).toEqual(Array.from(actual.subarray(i, i + 4)));
      });
    }
  } finally {
    const validation = await gpu.device.popErrorScope();
    expect(validation?.message).toBeUndefined();
    gpu.dispose();
  }
});
