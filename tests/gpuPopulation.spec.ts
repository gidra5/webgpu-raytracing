import { expect, it } from 'vitest';
import { mat4, vec3 } from 'gl-matrix';
import { createGPU } from '../src/gpu';
import { createSceneUploader } from '../src/scene/upload';
import { createFace, type Model } from '../src/scene/geometry';
import { facesBVH } from '../src/bv';
import { defaultMultiviewSettings } from '../src/multiview/types';
import { resolveCache, type V3 } from '../src/multiview/projection';
import { buildSnapshot, type CacheRecord } from '../src/multiview/cache';
import { createGpuGeometrySources } from '../src/multiview/gpuGeometrySources';
import { createGpuFragmentBuilder } from '../src/multiview/gpuFragments';
import { createGpuPopulation } from '../src/multiview/gpuPopulation';
import {
  createBufferPages,
  pageRanges,
  writePages,
} from '../src/multiview/pages';
import {
  CACHE_PARAMETER_BYTES,
  writeCacheDescriptors,
} from '../src/multiview/descriptors';

it('migrates and admits GPU observations with CPU-equivalent retention and immutable old banks', async () => {
  const gpu = await createGPU(
      document.createElement('canvas').getContext('webgpu')!
    ),
    device = gpu.device;
  const settings = defaultMultiviewSettings();
  settings.views.forEach((v, i) => {
    v.enabled = i === 0;
    v.planes.forEach((p, j) => {
      p.enabled = j === 0;
      p.layers = 2;
    });
  });
  const layout = resolveCache(
    settings,
    {
      fov: Math.PI / 2,
      fovOrientation: 0,
      projectionType: 2,
      near: 0.01,
      far: 1000,
    },
    9,
    9,
    1
  );
  const vertices = [-2, -4]
    .flatMap((z) => [
      [-4, -4, z],
      [4, -4, z],
      [0, 4, z],
    ])
    .map((p) => vec3.fromValues(...(p as [number, number, number])));
  const faces = [0, 1].map((i) =>
    createFace({
      idx: i,
      materialIdx: 0,
      p0: vertices[i * 3],
      p1: vertices[i * 3 + 1],
      p2: vertices[i * 3 + 2],
      points: [0, 1, 2].map((k) => ({
        position: i * 3 + k,
        normal: 0,
        texture: 0,
      })) as any,
    })
  );
  const model: Model = {
    name: 'Population retention',
    vertices,
    faces,
    normals: [vec3.fromValues(0, 0, 1)],
    uvs: [vec3.create()],
    bvh: facesBVH(faces, vertices),
  };
  const makeRecord = (
    position: V3,
    face: number,
    birth: number
  ): CacheRecord => ({
    position,
    face,
    object: 0,
    side: 1,
    birth,
    priority: birth * 7919,
    radiance: [birth / 32, 0.5, 0.25],
    normal: [0, 0, 1],
    lens: [0, 0],
    updates: 0,
    lastUpdate: 0,
    flags: 0,
  });
  const old = [
    makeRecord([0.6, 0.2, -4], 1, 1),
    makeRecord([1, 0.2, -4], 1, 2),
    makeRecord([0.4, 0.1, -2], 0, 3),
    makeRecord([0.41, 0.11, -2], 0, 4),
  ];
  const fresh = [
    makeRecord([0.42, 0.12, -2], 0, 20),
    makeRecord([0.43, 0.13, -2], 0, 21),
    makeRecord([0.6, 0.2, -4], 1, 22),
    makeRecord([-1, 0.2, -4], 1, 23),
    { ...old[0], radiance: [1, 0.75, 0.5] as V3 },
  ];
  const capacity = 16,
    exportCapacity = 16,
    columns = [
      8,
      8 + capacity * 3,
      8 + capacity * 5,
      8 + capacity * 6,
      8 + capacity * 9,
      8 + capacity * 10,
    ],
    bankWords = 8 + capacity * 11;
  let registry: ReturnType<typeof createGpuGeometrySources> | undefined,
    geometry: ReturnType<typeof createGpuFragmentBuilder> | undefined,
    population: ReturnType<typeof createGpuPopulation> | undefined;
  try {
    const scene = await createSceneUploader(gpu).loadModelsToBuffers([model]);
    const make = (words: number, label: string, usage: number) =>
      device.createBuffer({ size: Math.max(16, words * 4), label, usage });
    const samples = createBufferPages(
      bankWords * 2,
      device.limits.maxStorageBufferBindingSize,
      'Banked samples',
      GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
      make
    );
    const work = createBufferPages(
      768,
      device.limits.maxStorageBufferBindingSize,
      'Migration inputs',
      GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
      make
    );
    const matrix = make(
      16,
      'Camera',
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    );
    device.queue.writeBuffer(matrix, 0, new Float32Array(mat4.create()));
    const params = new Uint32Array(CACHE_PARAMETER_BYTES / 4),
      pf = new Float32Array(params.buffer);
    writeCacheDescriptors(params, layout);
    params[16] = layout.layers.length;
    params.set(columns.slice(0, 4), 4);
    params[8] = columns[4];
    params[11] = columns[5];
    params.set([2, 192, exportCapacity, 21], 28);
    params.set([4, 16, 16, 0], 32);
    params.set([0, 1, bankWords, 0], 48);
    pf[52] = 1;
    pf[53] = 1;
    pf[54] = 1e-5;
    const parameters = make(
      params.length,
      'Migration descriptors',
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    );
    device.queue.writeBuffer(parameters, 0, params);
    for (const policy of [0, 1, 2]) {
      device.pushErrorScope('validation');
      const data = new Uint32Array(bankWords * 2),
        df = new Float32Array(data.buffer);
      data[0] = old.length;
      old.forEach((r, i) => {
        df.set(r.position, columns[0] + i * 3);
        data.set([r.face, r.object | (r.side << 31)], columns[1] + i * 2);
        data[columns[2] + i] = r.birth;
        df.set(r.radiance, columns[3] + i * 3);
        data[columns[4] + i] = policy === 1 ? r.priority : 0;
        data[columns[5] + i] = 0xffffffff;
      });
      writePages(device.queue, samples, data);
      const workData = new Uint32Array(768),
        wf = new Float32Array(workData.buffer);
      workData[2] = fresh.length;
      fresh.forEach((r, i) => {
        const at = 193 + i * 21;
        wf.set(r.position, at);
        workData[at + 3] = r.face;
        wf.set(r.radiance, at + 4);
        workData[at + 7] = r.object | (r.side << 31);
        workData[at + 8] = r.birth;
        workData[at + 9] = policy === 1 ? r.priority : 0;
      });
      writePages(device.queue, work, workData);
      registry = createGpuGeometrySources(device, layout, 32, {
        samples,
        work,
        sampleCapacity: capacity,
        exportCapacity,
        geometryCapacity: 16,
        parameters,
        world: matrix,
        inverse: matrix,
        faces: scene.facesBuffer,
        models: scene.modelsBuffer,
        sampleBankWords: bankWords,
      });
      geometry = createGpuFragmentBuilder(
        device,
        layout,
        registry.buffer,
        32,
        scene.facesBuffer,
        scene.modelsBuffer,
        matrix,
        matrix,
        { tolerance: 1e-5 }
      );
      population = createGpuPopulation(
        device,
        layout,
        {
          samples,
          sampleCapacity: capacity,
          sampleBankWords: bankWords,
          frameWork: work,
          exportCapacity,
          rawGeometryCapacity: 16,
          geometryCapacity: 32,
          geometry,
          discoveries: registry.buffer,
          parameters,
          world: matrix,
          inverse: matrix,
          faces: scene.facesBuffer,
          models: scene.modelsBuffer,
        },
        { policy, lens: false }
      );
      expect((await device.popErrorScope())?.message ?? null).toBeNull();
      device.pushErrorScope('validation');
      const encoder = device.createCommandEncoder();
      registry.encode(encoder, { reset: true });
      geometry.encode(encoder);
      population.encode(encoder);
      const read = make(
        (samples.size + population.scratch.size + 32) / 4,
        'Population readback',
        GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
      );
      for (const r of pageRanges(samples, 0, samples.size))
        encoder.copyBufferToBuffer(r.buffer, r.offset, read, r.source, r.bytes);
      for (const r of pageRanges(
        population.scratch,
        0,
        population.scratch.size
      ))
        encoder.copyBufferToBuffer(
          r.buffer,
          r.offset,
          read,
          samples.size + r.source,
          r.bytes
        );
      encoder.copyBufferToBuffer(
        work.buffers[0],
        0,
        read,
        samples.size + population.scratch.size,
        32
      );
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const result = new Uint32Array(read.getMappedRange()),
        rf = new Float32Array(result.buffer);
      expect(Array.from(result.subarray(0, bankWords))).toEqual(
        Array.from(data.subarray(0, bankWords))
      );
      expect(result[(samples.size + population.scratch.size) / 4 + 7]).toBe(0);
      const records = [...old, ...fresh.slice(0, -1)].map((r, i) => ({
        ...r,
        priority: policy === 1 ? r.priority : 0,
        radiance:
          i === 0
            ? (r.radiance.map(
                (v, c) => (v + fresh.at(-1)!.radiance[c]) / 2
              ) as unknown as V3)
            : r.radiance,
      }));
      const expected = buildSnapshot(
        layout,
        records,
        [],
        (p) => [p[0], p[1], -p[2]],
        policy,
        false,
        false,
        1e-5,
        undefined,
        0,
        0,
        old.length,
        scene.surfaceTriangle
      );
      const actual: { birth: number; position: V3; radiance: V3 }[] =
        Array.from({ length: result[bankWords] }, (_, i) => ({
          birth: result[bankWords + columns[2] + i],
          position: Array.from(
            rf.subarray(
              bankWords + columns[0] + i * 3,
              bankWords + columns[0] + i * 3 + 3
            )
          ) as unknown as V3,
          radiance: Array.from(
            rf.subarray(
              bankWords + columns[3] + i * 3,
              bankWords + columns[3] + i * 3 + 3
            )
          ) as unknown as V3,
        }));
      expect(
        actual.map((r) => r.birth).sort((a, b) => a - b),
        'policy ' + policy
      ).toEqual(expected.records.map((r) => r.birth).sort((a, b) => a - b));
      for (const r of actual) {
        const e = expected.records.find((e) => e.birth === r.birth)!;
        r.position.forEach((v, c) => expect(v).toBeCloseTo(e.position[c], 6));
        r.radiance.forEach((v, c) => expect(v).toBeCloseTo(e.radiance[c], 6));
      }
      expect(await device.popErrorScope()).toBeNull();
      read.unmap();
      read.destroy();
      population.dispose();
      population = undefined;
      geometry.dispose();
      geometry = undefined;
      registry.dispose();
      registry = undefined;
    }
  } finally {
    population?.dispose();
    geometry?.dispose();
    registry?.dispose();
    gpu.dispose();
  }
}, 60000);
