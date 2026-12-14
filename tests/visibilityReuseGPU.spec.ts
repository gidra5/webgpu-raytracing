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
import { cacheGIShader } from '../src/shaders/cacheGI';
import { rotationVisibilityWGSL } from '../src/visibilityReuse';
import { testSettings } from './support/appState';

function extract(source: string, name: string) {
  const start = source.indexOf(`fn ${name}(`);
  if (start < 0) throw Error('Missing production shader ' + name);
  const open = source.indexOf('{', start);
  let end = open + 1,
    depth = 1;
  while (depth) {
    if (source[end] === '{') depth++;
    if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(start, end);
}

function quad(materialIdx: number): Model {
  const vertices = [
    vec3.fromValues(-1, -1, 0),
    vec3.fromValues(1, -1, 0),
    vec3.fromValues(1, 1, 0),
    vec3.fromValues(-1, 1, 0),
  ];
  const faces = [
    [0, 1, 2],
    [0, 2, 3],
  ].map((triangle, idx) =>
    createFace({
      idx,
      materialIdx,
      p0: vertices[triangle[0]],
      p1: vertices[triangle[1]],
      p2: vertices[triangle[2]],
      points: triangle.map((position) => ({
        position,
        texture: position,
        normal: 0,
      })) as any,
    })
  );
  return {
    name: 'Rotation visibility quad',
    vertices,
    faces,
    uvs: [
      vec3.fromValues(0, 0, 0),
      vec3.fromValues(1, 0, 0),
      vec3.fromValues(1, 1, 0),
      vec3.fromValues(0, 1, 0),
    ],
    normals: [vec3.fromValues(0, 0, 1)],
    bvh: facesBVH(faces, vertices, [], 0, { maxDepth: 32, leafSoftMaxSize: 1 }),
  };
}

it('reuses only proven layer-zero rotation segments and falls back at clipping, hidden layers and stale stamps', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  gpu.device.pushErrorScope('validation');
  const opaque = quad(0),
    twoSided = quad(1),
    cutout = quad(2),
    models: Model[] = [];
  const faceOffsets = new Map<Model, number>();
  let faceCount = 0;
  const object = (
    mesh: Model,
    x: number,
    z = 0,
    angle = 0,
    scale: [number, number, number] = [1, 1, 1]
  ) => {
    if (!faceOffsets.has(mesh)) {
      faceOffsets.set(mesh, faceCount);
      faceCount += mesh.faces.length;
    }
    const matrix = mat4.fromTranslation(mat4.create(), [x, 0, z]);
    mat4.rotateY(matrix, matrix, angle);
    mat4.scale(matrix, matrix, scale);
    models.push({ ...mesh, source: mesh, matrix });
    return models.length - 1;
  };
  type Case = {
    name: string;
    object: number;
    local?: [number, number, number];
    origin?: number[];
    previousAngle?: number;
    angle?: number;
    far?: number;
    side?: number;
    stampAge?: number;
    previousLayer?: number;
    gate?: number;
    futureBirth?: boolean;
    counter?: number;
    tie?: boolean;
    sideRejection?: boolean;
    reuse: boolean;
    previous?: number;
    current?: number;
  };
  const front = object(opaque, 0),
    rear = object(opaque, 0, -1);
  object(cutout, 20, 1);
  const masked = object(opaque, 20);
  const grazing = object(twoSided, 40, 0, 1.35, [2, 0.5, 1]);
  const flipped = object(twoSided, 60, 0, Math.PI);
  const clipped = object(opaque, 80);
  object(opaque, 80, 2.9896);
  const nearBand = object(opaque, 100),
    farBand = object(opaque, 120);
  const tie = object(opaque, 140);
  object(twoSided, 140);
  const cases: Case[] = [
    {
      name: 'front pure rotation',
      object: front,
      reuse: true,
      previous: 0,
      current: 0,
    },
    {
      name: 'near decreases',
      object: front,
      previousAngle: 0.3,
      angle: 0,
      reuse: false,
      previous: 0,
      current: 0,
    },
    {
      name: 'hidden second surface',
      object: rear,
      reuse: false,
      previous: 1,
      current: 1,
    },
    {
      name: 'transparent cutout',
      object: masked,
      local: [-0.5, -0.7, 0],
      reuse: true,
      previous: 0,
      current: 0,
    },
    {
      name: 'opaque cutout',
      object: masked,
      local: [0.5, -0.7, 0],
      reuse: false,
      previous: 1,
      current: 1,
    },
    {
      name: 'grazing nonuniform transform',
      object: grazing,
      reuse: true,
      previous: 0,
      current: 0,
    },
    {
      name: 'two-sided back',
      object: flipped,
      side: 0,
      reuse: true,
      previous: 0,
      current: 0,
    },
    {
      name: 'wrong oriented side',
      object: flipped,
      side: 1,
      sideRejection: true,
      reuse: false,
      previous: 0xffffffff,
      current: 0xffffffff,
    },
    {
      name: 'newly exposed near occluder',
      object: clipped,
      previousAngle: 0.4,
      angle: 0,
      origin: [80.2, -0.3, 3],
      reuse: false,
      previous: 0,
      current: 1,
    },
    {
      name: 'near tolerance band',
      object: nearBand,
      origin: [100.2, -0.3, 0.0105],
      angle: 0.01,
      reuse: false,
      previous: 0,
      current: 0,
    },
    {
      name: 'far tolerance band',
      object: farBand,
      far: 3.0002,
      angle: 0.001,
      reuse: false,
      previous: 0,
      current: 0,
    },
    {
      name: 'host invalidation gate',
      object: front,
      gate: 0,
      reuse: false,
      previous: 0,
      current: 0,
    },
    {
      name: 'stale point stamp',
      object: front,
      stampAge: 2,
      reuse: false,
      previous: 0,
      current: 0,
    },
    {
      name: 'hidden cached result',
      object: front,
      previousLayer: 0xffffffff,
      reuse: false,
      previous: 0,
      current: 0,
    },
    {
      name: 'deeper cached result',
      object: front,
      previousLayer: 1,
      reuse: false,
      previous: 0,
      current: 0,
    },
    {
      name: 'fresh point',
      object: front,
      futureBirth: true,
      reuse: false,
      previous: 0,
      current: 0,
    },
    {
      name: 'packed frame stamp wraps',
      object: front,
      counter: 0x800000,
      reuse: true,
      previous: 0,
      current: 0,
    },
    {
      name: 'coincident triangles retain physical visibility',
      object: tie,
      tie: true,
      reuse: true,
      previous: 0,
    },
    {
      name: 'shared triangle edge retains physical visibility',
      object: front,
      local: [0, 0, 0],
      tie: true,
      reuse: true,
      previous: 0,
    },
  ];
  try {
    const scene = await createSceneUploader(gpu).loadModelsToBuffers(models);
    const materialData = new ArrayBuffer(defs.structs.Material.size * 3);
    for (let index = 0; index < 3; index++)
      makeStructuredView(
        defs.structs.Material,
        materialData,
        index * defs.structs.Material.size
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
      'Rotation fixture materials',
      GPUBufferUsage.COPY_DST
    );
    gpu.writeBuffer(materials, 0, materialData);
    const texture = gpu.device.createTexture({
      size: [8, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const texels = new Uint8Array(32).fill(255);
    for (let i = 0; i < 4; i++) texels[i * 4 + 3] = 0;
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
    const input = new ArrayBuffer(cases.length * 224),
      floats = new Float32Array(input),
      words = new Uint32Array(input);
    cases.forEach((test, index) => {
      const at = index * 56,
        point = vec3.transformMat4(
          vec3.create(),
          test.local ?? [0.2, -0.3, 0],
          models[test.object].matrix!
        );
      const origin = test.origin ?? [point[0], point[1], point[2] + 3];
      const oldView = mat4.fromTranslation(
        mat4.create(),
        origin as [number, number, number]
      );
      mat4.rotateY(oldView, oldView, test.previousAngle ?? 0);
      const currentView = mat4.fromTranslation(
        mat4.create(),
        origin as [number, number, number]
      );
      mat4.rotateY(currentView, currentView, test.angle ?? 0.3);
      floats.set(point, at);
      floats.set(origin, at + 4);
      floats.set([0.01, test.far ?? 1000, 0, 0], at + 12);
      words.set(
        [
          faceOffsets.get(models[test.object].source!)!,
          test.object,
          test.side ?? 1,
          Number(test.tie),
        ],
        at + 16
      );
      words.set(
        [
          test.counter ?? 100,
          test.gate ?? 1,
          test.stampAge ?? 1,
          Number(test.futureBirth),
        ],
        at + 20
      );
      floats.set(mat4.invert(mat4.create(), oldView), at + 24);
      floats.set(mat4.invert(mat4.create(), currentView), at + 40);
      words[at + 7] =
        test.previousLayer === undefined ? 0xfffffffe : test.previousLayer;
    });
    const inputs = gpu.createStorageBuffer(
      input.byteLength,
      'Rotation fixture cases',
      GPUBufferUsage.COPY_DST
    );
    gpu.writeBuffer(inputs, 0, input);
    const output = gpu.createStorageBuffer(
      cases.length * 48,
      'Rotation visibility results',
      GPUBufferUsage.COPY_SRC
    );
    const read = gpu.device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    for (const layers of [1, 3, 8]) {
      const settings = {
        ...structuredClone(testSettings),
        camera: { ...testSettings.camera, near: 0.01 },
        gBuffer: { ...testSettings.gBuffer, layers },
      };
      const visible = ['visibleSampleLayer', 'visibleSampleLayerGeometry']
        .map((name) => extract(sampleResolve(settings, true, true), name))
        .join('\n');
      const displaySource = cacheGIShader(settings, {
        primarySlots: 1,
        recordWords: 13,
        primaryFresh: 1,
      });
      const face = faceModule(settings),
        material = materialModule(1);
      const pipeline = await gpu.computePipelineAsync({
        shader: (x) => `${structs}${constants}${intervals}
      ${x.bindVarBuffer('read-only-storage', 'models:array<Model>', scene.modelsBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'faces:array<Face>', scene.facesBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'bvh:array<BoundingVolume>', scene.bvhBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'bvhFaces:array<u32>', scene.bvhFacesBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'uvs:array<vec2f>', scene.uvsBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'materials:array<Material>', materials)}
      struct Input{point:vec4f,origin:vec4f,unused:vec4f,clipping:vec4f,identity:vec4u,parameters:vec4u,previous:mat4x4f,current:mat4x4f}
      ${x.bindVarBuffer('read-only-storage', 'inputs:array<Input>', inputs)}
      ${x.bindVarBuffer('storage', 'results:array<vec4u>', output)}
      ${x.bindTexture('materialTextures', 'float', texture, true)}${x.bindSampler('materialSampler', 'filtering', sampler)}
      ${textureSamplingModule()}
      ${['faceVertex', 'faceVertexTexture', 'faceTexture', 'toBarycentric'].map((name) => extract(face, name)).join('\n')}
      ${extract(material, 'visibleMaterial')}${extract(material, 'worldNormalForGeometry')}
      ${intersections}${bvh(scene.tlasOffset, scene.meshStackDepth, scene.instanceStackDepth)}
      struct GIState{updates:u32,lastUpdate:u32,owner:u32,flags:u32}
      struct HistorySample{position:vec3f,faceIdx:u32,contribution:vec3f,objectIdx:u32,birth:u32,priority:u32,weight:f32,frontFace:u32,gi:GIState}
      struct Frame{counter:u32,motion:u32,padding:u32}
      var<private> frame:Frame;var<private> counter:u32;var<private> viewMatrix:mat4x4f;var<private> viewInvMatrix:mat4x4f;var<private> previousViewInvMatrix:mat4x4f;
      var<private> current:Input;var<private> calls:u32;
      const MISS_OBJECT=0xffffffffu;const CACHE_NONE=0xffffffffu;const viewportf=vec2f(1);const jitter=vec2f(0);
      fn primaryCameraInterval(ray:Ray)->Interval{let forward=-(viewInvMatrix*vec4f(ray.dir,0)).z;return Interval(current.clipping.x/max(forward,1e-20),current.clipping.y/max(forward,1e-20));}
      fn primaryScene(ray:Ray,range:Interval)->BVHIntersectionResult{calls++;return rayGeometryIntersectBVH(ray,range);}
      ${visible}${rotationVisibilityWGSL(settings.reprojection.pointAccuracy, settings.camera.near)}
      ${extract(displaySource, 'giDisplayLayer')}${extract(displaySource, 'giDisplayFlags')}
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
        if id.x>=arrayLength(&inputs){return;}current=inputs[id.x];let now=current.parameters.x;
        previousViewInvMatrix=current.previous;viewInvMatrix=current.previous;
        // Use uploaded origins exactly, independent of inverse-matrix roundoff.
        viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(current.origin.xyz,1));
        frame=Frame(now-current.parameters.z,1u,0u);counter=frame.counter;
        var sample=HistorySample(current.point.xyz,current.identity.x,vec3f(1),current.identity.y,1u,0u,1.,current.identity.z,GIState(1u,1u,0u,0u));
        if current.identity.w!=0u{let ray=Ray(current.origin.xyz,normalize(sample.position-current.origin.xyz));let old=primaryScene(ray,primaryCameraInterval(ray));sample.faceIdx=old.faceIdx;sample.objectIdx=old.objectIdx;sample.frontFace=u32(dot(worldNormalForGeometry(Geometry(sample.position,1.,old.faceIdx,old.objectIdx)),ray.dir)<0.);}
        let previous=visibleSampleLayer(sample,CACHE_NONE);var cachedPrevious=previous;
        let cachedOverride=bitcast<u32>(current.origin.w);if cachedOverride!=0xfffffffeu{cachedPrevious=cachedOverride;}
        sample.gi.flags=giDisplayFlags(sample.gi.flags,cachedPrevious);
        frame=Frame(now,1u,current.parameters.y);counter=now;viewInvMatrix=current.current;
        if current.parameters.w!=0u{sample.birth=now+1u;}
        calls=0u;let reference=visibleSampleLayer(sample,CACHE_NONE);let referenceCalls=calls;
        calls=0u;let reuse=u32(reuseRotationLayerZero(sample));let cached=giDisplayLayer(sample);let cachedCalls=calls;
        let ray=Ray(current.origin.xyz,normalize(sample.position-current.origin.xyz));let actual=rayGeometryIntersectBVH(ray,primaryCameraInterval(ray));
        var difference=f32max;var side=0u;if actual.hit{difference=distance(ray.pos+ray.dir*actual.barycentric.x,sample.position);side=u32(dot(worldNormalForGeometry(Geometry(sample.position,1.,actual.faceIdx,actual.objectIdx)),ray.dir)<0.);}
        results[id.x*3u]=vec4u(previous,reference,cached,reuse);results[id.x*3u+1u]=vec4u(referenceCalls,cachedCalls,u32(actual.hit),side);
        results[id.x*3u+2u]=vec4u(bitcast<u32>(difference),actual.faceIdx,actual.objectIdx,sample.frontFace);
      }`,
      });
      const evaluateVisibility = async () => {
        const encoder = gpu.device.createCommandEncoder();
        gpu.computePass(encoder, {}, (pass) => {
          pass.setPipeline(pipeline.pipeline);
          pipeline.bindGroups.forEach((group, index) =>
            pass.setBindGroup(index, group)
          );
          pass.dispatchWorkgroups(1);
        });
        encoder.copyBufferToBuffer(output, read);
        gpu.device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const data = read.getMappedRange().slice(0);
        read.unmap();
        return new Uint32Array(data);
      };
      const actual = await evaluateVisibility(),
        actualFloats = new Float32Array(actual.buffer);
      cases.forEach((test, index) => {
        const at = index * 12,
          label = test.name + ' / layers ' + layers;
        if (test.previous !== undefined)
          expect(actual[at], label + ' previous').toBe(
            test.previous < layers ? test.previous : 0xffffffff
          );
        if (test.current !== undefined)
          expect(actual[at + 1], label + ' current reference').toBe(
            test.current < layers ? test.current : 0xffffffff
          );
        const expectedReuse = test.reuse && actual[at] === 0;
        expect(actual[at + 3], label + ' proof eligibility').toBe(
          Number(expectedReuse)
        );
        if (test.tie && expectedReuse) {
          expect(actual[at + 2], label).toBe(0);
          expect(actual[at + 6], label + ' closest hit').toBe(1);
          expect(
            actualFloats[at + 8],
            label + ' physical depth'
          ).toBeLessThanOrEqual(settings.reprojection.pointAccuracy);
          expect(actual[at + 7], label + ' physical side').toBe(
            actual[at + 11]
          );
        } else
          expect(actual[at + 2], label + ' unchanged visibility').toBe(
            actual[at + 1]
          );
        if (test.sideRejection)
          expect(
            actual[at + 4],
            label + ' rejects the wrong side before tracing'
          ).toBe(0);
        else
          expect(
            actual[at + 4],
            label + ' reference really traces'
          ).toBeGreaterThan(0);
        if (expectedReuse)
          expect(actual[at + 5], label + ' skips visibility queries').toBe(0);
        else
          expect(
            actual[at + 5],
            label + ' fallback preserves reference queries'
          ).toBe(actual[at + 4]);
      });
      if (layers === 8) {
        // Query the real refitted scene independently from the cached decision.
        // A changed surface invalidates its own endpoint even if its ID survives.
        const frontIndex = cases.findIndex((t) => t.object === front);
        const rearIndex = cases.findIndex((t) => t.object === rear);
        const maskedIndex = cases.findIndex((t) => t.object === masked);
        const rank = (a: Uint32Array, i: number) => a[i * 12 + 1];
        const resetView = makeStructuredView(
          defs.structs.Material,
          materialData,
          0
        );
        resetView.set({ color: [0.3, 0.5, 1], emission: [4, 1, 0] });
        gpu.writeBuffer(materials, 0, materialData);
        const relit = await evaluateVisibility();
        for (let i = 0; i < cases.length; i++)
          expect(rank(relit, i), cases[i].name).toBe(rank(actual, i));

        // Turn the previous cutout into a blocker without moving its triangle.
        texels.fill(255);
        gpu.device.queue.writeTexture(
          { texture },
          texels,
          { bytesPerRow: 32 },
          [8, 1, 1]
        );
        expect(rank(actual, maskedIndex)).toBe(0);
        expect(rank(await evaluateVisibility(), maskedIndex)).toBe(1);

        // Move one instance without modifying the other instances of its mesh.
        const pose = models[front].matrix!;
        pose[12] = 4;
        scene.updateGeometry(false);
        const moved = await evaluateVisibility();
        expect(rank(moved, frontIndex)).toBe(0xffffffff);
        expect(rank(moved, rearIndex)).toBe(0);
        const moveEndpoint = async (dx: number, dz: number) => {
          floats[56 * frontIndex] += dx;
          floats[56 * frontIndex + 2] += dz;
          gpu.writeBuffer(inputs, 0, input);
          return evaluateVisibility();
        };
        expect(rank(await moveEndpoint(4, 0), frontIndex)).toBe(0);
        pose[12] = 0;
        scene.updateGeometry(false);
        const restored = await moveEndpoint(-4, 0);
        expect(rank(restored, rearIndex)).toBe(1);

        // Tilt this face around its left edge. Recompute the point from
        // unchanged barycentric coordinates on the deformed triangle.
        for (const v of opaque.vertices) v[2] = 0.25 * (v[0] + 1);
        opaque.faces = opaque.faces.map(({ points, idx, materialIdx }) =>
          createFace({
            idx,
            materialIdx,
            points,
            p0: opaque.vertices[points[0].position],
            p1: opaque.vertices[points[1].position],
            p2: opaque.vertices[points[2].position],
          })
        );
        opaque.bvh = facesBVH(opaque.faces, opaque.vertices, [], 0, {
          maxDepth: 32,
          leafSoftMaxSize: 1,
        });
        scene.updateGeometry(true);
        expect(rank(await evaluateVisibility(), frontIndex)).toBe(0xffffffff);
        expect(rank(await moveEndpoint(0, 0.3), frontIndex)).toBe(0);
      }
      expect(errors).toEqual([]);
    }
    read.destroy();
  } finally {
    const validation = await gpu.device.popErrorScope();
    expect(validation?.message).toBeUndefined();
    gpu.dispose();
  }
}, 120000);
