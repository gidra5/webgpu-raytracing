import { expect, it } from 'vitest';
import { mat4, vec3 } from 'gl-matrix';
import { makeStructuredView } from 'webgpu-utils';
import { createGPU } from '../src/gpu';
import { createSceneUploader } from '../src/scene/upload';
import { createFace, type Model } from '../src/scene/geometry';
import { facesBVH } from '../src/bv';
import structs, { defs } from '../src/shaders/structs';
import constants from '../src/shaders/constants';
import intervals from '../src/shaders/intervals';
import intersections from '../src/shaders/rayIntersect';
import bvh from '../src/shaders/bvh';
import faceModule from '../src/shaders/face';
import {
  materialModule,
  textureSamplingModule,
} from '../src/shaders/materials';
import sampleResolve from '../src/shaders/sampleResolve';
import { testSettings } from './support/appState';

function extractFunction(source: string, name: string) {
  const start = source.indexOf(`fn ${name}(`);
  if (start < 0) throw Error('Missing production shader function ' + name);
  const open = source.indexOf('{', start);
  let depth = 1,
    end = open + 1;
  while (depth) {
    if (source[end] === '{') depth++;
    if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(start, end);
}

function grid(materialIdx: number): Model {
  const vertices: vec3[] = [],
    uvs: vec3[] = [];
  for (let y = 0; y <= 4; y++)
    for (let x = 0; x <= 4; x++) {
      vertices.push(vec3.fromValues(x / 2 - 1, y / 2 - 1, 0));
      uvs.push(vec3.fromValues(x / 4, y / 4, 0));
    }
  const faces: Model['faces'] = [];
  for (let y = 0; y < 4; y++)
    for (let x = 0; x < 4; x++) {
      const a = x + y * 5;
      for (const triangle of [
        [a, a + 1, a + 6],
        [a, a + 6, a + 5],
      ])
        faces.push(
          createFace({
            idx: faces.length,
            materialIdx,
            p0: vertices[triangle[0]],
            p1: vertices[triangle[1]],
            p2: vertices[triangle[2]],
            points: triangle.map((position) => ({
              position,
              normal: 0,
              texture: position,
            })) as any,
          })
        );
    }
  return {
    name: 'Subdivided visibility sheet',
    vertices,
    uvs,
    normals: [vec3.fromValues(0, 0, 1)],
    faces,
    bvh: facesBVH(faces, vertices, [], 0, {
      maxDepth: 32,
      leafSoftMaxSize: 1,
    }),
  };
}

it('matches uncapped finite visibility through peels, transformed grazing edges and cutouts, including capped-query recovery', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  gpu.device.pushErrorScope('validation');
  const opaque = grid(0),
    twoSided = grid(1),
    cutout = grid(2);
  const models: Model[] = [];
  const faceOffsets = new Map<Model, number>();
  let faceCount = 0;
  const addObject = (mesh: Model, matrix: mat4) => {
    if (!faceOffsets.has(mesh)) {
      faceOffsets.set(mesh, faceCount);
      faceCount += mesh.faces.length;
    }
    models.push({ ...mesh, source: mesh, matrix });
    return models.length - 1;
  };
  const transform = (
    position: [number, number, number],
    angle = 0,
    scale: [number, number, number] = [1, 1, 1]
  ) => {
    const matrix = mat4.fromTranslation(mat4.create(), position);
    mat4.rotateY(matrix, matrix, angle);
    mat4.scale(matrix, matrix, scale);
    return matrix;
  };
  type Case = {
    name: string;
    group: string;
    position: number[];
    origin: number[];
    object: number;
    face: number;
    side: number;
    near: number;
    far: number;
    expected?: number;
  };
  const cases: Case[] = [];
  const point = (object: number, face = 10, u = 0.2, v = 0.3) => {
    const instance = models[object],
      mesh = instance.source!,
      triangle = mesh.faces[face];
    const p = vec3.clone(mesh.vertices[triangle.points[0].position]);
    vec3.scaleAndAdd(p, p, triangle.e1, u);
    vec3.scaleAndAdd(p, p, triangle.e2, v);
    return Array.from(vec3.transformMat4(p, p, instance.matrix!));
  };
  const add = (
    name: string,
    group: string,
    object: number,
    face = 10,
    u = 0.2,
    v = 0.3,
    options: Partial<Case> = {}
  ) => {
    const position = point(object, face, u, v);
    cases.push({
      name,
      group,
      position,
      origin: [position[0], position[1], position[2] + 10],
      object,
      face: faceOffsets.get(models[object].source!)! + face,
      side: 1,
      near: 0.01,
      far: 1000,
      ...options,
    });
  };
  [-1, -1.00004, -1.00008, -2, -3, -4, -5, -6].forEach((z, depth) => {
    const object = addObject(opaque, transform([0, 0, z]));
    add('separated peel ' + depth, 'peels', object, 10, 0.2, 0.3, {
      origin: [0, 0, 2],
      expected: depth,
    });
    if (depth === 0) {
      add('shared edge, first triangle', 'edges', object, 10, 0, 0.5, {
        origin: [0, 0, 2],
      });
      add('shared edge, second triangle', 'edges', object, 11, 0.5, 0, {
        origin: [0, 0, 2],
      });
    }
  });
  [1.2, 1.55, 1.569].forEach((angle, index) => {
    const object = addObject(
      opaque,
      transform([20 + index * 6, -4, -50], angle, [0.125, 7, 23])
    );
    for (const face of [0, 10, 30]) {
      add('grazing interior ' + index + '/' + face, 'grazing', object, face);
      add(
        'grazing edge ' + index + '/' + face,
        'grazing',
        object,
        face,
        0,
        0.5
      );
    }
  });
  const translated = addObject(
    opaque,
    transform([4096, -2048, -8192], 0.9, [3, 0.3, 11])
  );
  for (const face of [0, 10, 30])
    add('large translation ' + face, 'translated', translated, face);
  const clipped = addObject(opaque, transform([50, 0, 0]));
  const clippedPosition = point(clipped);
  for (const [name, near, far, expected] of [
    ['on near plane', 1, 2, 0xffffffff],
    ['inside near plane', 0.9999, 2, 0],
    ['on far plane', 0.01, 1, 0xffffffff],
    ['inside far plane', 0.01, 1.0001, 0],
  ] as const)
    add(name, 'clipping', clipped, 10, 0.2, 0.3, {
      origin: [clippedPosition[0], clippedPosition[1], 1],
      near,
      far,
      expected,
    });
  const mask = addObject(cutout, transform([60, 0, -2]));
  const behindMask = addObject(opaque, transform([60, 0, -3]));
  add('opaque cutout half', 'cutout', mask, 20, 0.2, 0.3, {
    origin: [60, 0, 2],
    expected: 0,
  });
  add('transparent cutout half', 'cutout', mask, 18, 0.2, 0.3, {
    origin: [60, 0, 2],
    expected: 0xffffffff,
  });
  add('behind opaque cutout half', 'cutout', behindMask, 20, 0.2, 0.3, {
    origin: [60, 0, 2],
    expected: 1,
  });
  add('behind transparent cutout half', 'cutout', behindMask, 18, 0.2, 0.3, {
    origin: [60, 0, 2],
    expected: 0,
  });
  const back = addObject(twoSided, transform([80, 0, 0], Math.PI));
  add('oriented two-sided back', 'sides', back, 10, 0.2, 0.3, {
    side: 0,
    expected: 0,
  });
  add('wrong two-sided back', 'sides', back, 10, 0.2, 0.3, {
    side: 1,
    expected: 0xffffffff,
  });
  try {
    const scene = await createSceneUploader(gpu).loadModelsToBuffers(models);
    const materialData = new ArrayBuffer(defs.structs.Material.size * 3);
    for (let index = 0; index < 3; index++)
      makeStructuredView(
        defs.structs.Material,
        materialData,
        defs.structs.Material.size * index
      ).set({
        color: [1, 1, 1],
        emission: [0, 0, 0],
        opacity: 1,
        alphaCutoff: index === 2 ? 0.5 : -1,
        doubleSided: Number(index === 1),
        textureLayers: [index === 2 ? 0 : -1, -1, -1, -1],
        textureTransforms: Array.from({ length: 4 }, () => [0, 0, 1, 1]),
        textureWrapping: Array.from({ length: 4 }, () => [10497, 10497]),
      });
    const materials = gpu.createStorageBuffer(
      materialData.byteLength,
      'Visibility materials',
      GPUBufferUsage.COPY_DST
    );
    gpu.writeBuffer(materials, 0, materialData);
    const texture = gpu.device.createTexture({
      size: [8, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const texels = new Uint8Array(32).fill(255);
    for (let x = 0; x < 4; x++) texels[x * 4 + 3] = 0;
    gpu.device.queue.writeTexture(
      { texture },
      texels,
      { bytesPerRow: 32 },
      [8, 1, 1]
    );
    const sampler = gpu.device.createSampler({
      minFilter: 'nearest',
      magFilter: 'nearest',
    });
    const input = new ArrayBuffer(cases.length * 64),
      f = new Float32Array(input),
      u = new Uint32Array(input);
    cases.forEach((sample, index) => {
      const at = index * 16;
      f.set(sample.position, at);
      f.set(sample.origin, at + 4);
      u.set([sample.face, sample.object, sample.side, 0], at + 8);
      f.set([sample.near, sample.far, 0, 0], at + 12);
    });
    const inputs = gpu.createStorageBuffer(
      input.byteLength,
      'Finite visibility inputs',
      GPUBufferUsage.COPY_DST
    );
    gpu.writeBuffer(inputs, 0, input);
    const output = gpu.createStorageBuffer(
      cases.length * 48,
      'Finite visibility comparisons',
      GPUBufferUsage.COPY_SRC
    );
    const read = gpu.device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    for (const layers of [1, 3, 8]) {
      const settings = {
        ...structuredClone(testSettings),
        gBuffer: { ...testSettings.gBuffer, layers },
      };
      const bounded = extractFunction(
        sampleResolve(settings, true, true),
        'visibleSampleLayerGeometry'
      ).replace('fn visibleSampleLayerGeometry(', 'fn visibleSampleLayer(');
      const reference = bounded
        .replace(
          /\/\/ FINITE_VISIBILITY_BOUND_BEGIN[\s\S]*?\/\/ FINITE_VISIBILITY_BOUND_END/g,
          ''
        )
        .replace(
          /\/\/ FINITE_VISIBILITY_RETRY_BEGIN[\s\S]*?\/\/ FINITE_VISIBILITY_RETRY_END/g,
          ''
        )
        .replace('fn visibleSampleLayer(', 'fn uncappedVisibleSampleLayer(');
      expect(reference).not.toContain('finiteCapped');
      const face = faceModule(settings),
        material = materialModule(1);
      const program = await gpu.computePipelineAsync({
        shader: (x) => `${structs}${constants}${intervals}
        ${x.bindVarBuffer('read-only-storage', 'models:array<Model>', scene.modelsBuffer)}
        ${x.bindVarBuffer('read-only-storage', 'faces:array<Face>', scene.facesBuffer)}
        ${x.bindVarBuffer('read-only-storage', 'bvh:array<BoundingVolume>', scene.bvhBuffer)}
        ${x.bindVarBuffer('read-only-storage', 'bvhFaces:array<u32>', scene.bvhFacesBuffer)}
        ${x.bindVarBuffer('read-only-storage', 'uvs:array<vec2f>', scene.uvsBuffer)}
        ${x.bindVarBuffer('read-only-storage', 'materials:array<Material>', materials)}
        struct Input{position:vec4f,origin:vec4f,identity:vec4u,clipping:vec4f}
        ${x.bindVarBuffer('read-only-storage', 'inputs:array<Input>', inputs)}
        ${x.bindVarBuffer('storage', 'results:array<vec4u>', output)}
        ${x.bindTexture('materialTextures', 'float', texture, true)}
        ${x.bindSampler('materialSampler', 'filtering', sampler)}
        ${textureSamplingModule()}
        ${['faceVertex', 'faceVertexTexture', 'faceTexture', 'toBarycentric'].map((name) => extractFunction(face, name)).join('\n')}
        ${extractFunction(material, 'visibleMaterial')}${extractFunction(material, 'worldNormalForGeometry')}
        ${intersections}${bvh(scene.tlasOffset, scene.meshStackDepth, scene.instanceStackDepth)}
        struct HistorySample{position:vec3f,faceIdx:u32,contribution:vec3f,objectIdx:u32,birth:u32,priority:u32,weight:f32,frontFace:u32}
        struct Frame{counter:u32,motion:u32}const frame=Frame(7u,1u);
        const MISS_OBJECT=0xffffffffu;const viewportf=vec2f(1);const jitter=vec2f(0);
        var<private> viewMatrix:mat4x4f;var<private> counter:u32;
        var<private> current:Input;var<private> forceMode:u32;var<private> forced:bool;
        var<private> queryCount:u32;var<private> cappedQueries:u32;
        fn primaryCameraInterval(ray:Ray)->Interval{return Interval(current.clipping.x/max(-ray.dir.z,1e-20),current.clipping.y/max(-ray.dir.z,1e-20));}
        fn primaryScene(ray:Ray,range:Interval)->BVHIntersectionResult{
          queryCount++;let capped=range.max<primaryCameraInterval(ray).max;if capped{cappedQueries++;}
          if forceMode==1u&&capped&&!forced{forced=true;return miss(range.max);}
          let hit=rayGeometryIntersectBVH(ray,range);
          if forceMode==2u&&capped&&!forced&&hit.hit&&hit.faceIdx==current.identity.x&&hit.objectIdx==current.identity.y{
            forced=true;let model=models[hit.objectIdx];let other=model.faces.offset+(hit.faceIdx-model.faces.offset+1u)%model.faces.count;
            return BVHIntersectionResult(true,hit.barycentric,other,hit.objectIdx);
          }return hit;
        }
        ${bounded}${reference}
        @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
          if id.x>=arrayLength(&inputs){return;}current=inputs[id.x];counter=frame.counter;
          viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(current.origin.xyz,1));
          let sample=HistorySample(current.position.xyz,current.identity.x,vec3f(1),current.identity.y,1u,0u,1.,current.identity.z);
          forceMode=0u;queryCount=0u;cappedQueries=0u;forced=false;let normal=visibleSampleLayer(sample,MISS_OBJECT);let normalCalls=queryCount;
          queryCount=0u;cappedQueries=0u;forced=false;let reference=uncappedVisibleSampleLayer(sample,MISS_OBJECT);let referenceCalls=queryCount;
          forceMode=1u;queryCount=0u;cappedQueries=0u;forced=false;let recovered=visibleSampleLayer(sample,MISS_OBJECT);let recoveryCalls=queryCount;let missFired=u32(forced);let missCaps=cappedQueries;
          forceMode=2u;queryCount=0u;cappedQueries=0u;forced=false;let endpoint=visibleSampleLayer(sample,MISS_OBJECT);
          results[id.x*3u]=vec4u(normal,reference,recovered,endpoint);
          results[id.x*3u+1u]=vec4u(referenceCalls,recoveryCalls,queryCount,normalCalls);
          results[id.x*3u+2u]=vec4u(missFired,missCaps,u32(forced),cappedQueries);
        }`,
      });
      const encoder = gpu.device.createCommandEncoder();
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(program.pipeline);
        program.bindGroups.forEach((group, index) =>
          pass.setBindGroup(index, group)
        );
        pass.dispatchWorkgroups(Math.ceil(cases.length / 64));
      });
      encoder.copyBufferToBuffer(output, read);
      gpu.device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const actual = new Uint32Array(read.getMappedRange().slice(0));
      read.unmap();
      let forcedMisses = 0,
        forcedEndpoints = 0,
        grazingVisible = 0,
        translatedVisible = 0;
      cases.forEach((sample, index) => {
        const at = index * 12,
          label = sample.name + ' with ' + layers + ' peels';
        expect(actual[at], label).toBe(actual[at + 1]);
        expect(actual[at + 2], label + ' after a capped miss').toBe(
          actual[at + 1]
        );
        expect(actual[at + 3], label + ' after an ambiguous endpoint').toBe(
          actual[at + 1]
        );
        if (sample.expected !== undefined)
          expect(actual[at + 1], label + ' fixture visibility').toBe(
            sample.expected < layers ? sample.expected : 0xffffffff
          );
        if (actual[at + 8]) {
          forcedMisses++;
          expect(
            actual[at + 9],
            label + ' must keep the full range after retry'
          ).toBe(1);
          expect(
            actual[at + 5],
            label + ' must execute the retry'
          ).toBeGreaterThan(actual[at + 4]);
        }
        forcedEndpoints += actual[at + 10];
        if (actual[at + 1] !== 0xffffffff) {
          grazingVisible += Number(sample.group === 'grazing');
          translatedVisible += Number(sample.group === 'translated');
        }
      });
      expect(forcedMisses).toBeGreaterThan(0);
      expect(forcedEndpoints).toBeGreaterThan(0);
      expect(grazingVisible).toBeGreaterThan(0);
      expect(translatedVisible).toBeGreaterThan(0);
      expect(errors).toEqual([]);
    }
    read.destroy();
  } finally {
    const validation = await gpu.device.popErrorScope();
    expect(validation?.message).toBeUndefined();
    gpu.dispose();
  }
}, 120000);
