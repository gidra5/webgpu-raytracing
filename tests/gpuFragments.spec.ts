import { expect, it } from 'vitest';
import { vec3, mat4 } from 'gl-matrix';
import { createGPU } from '../src/gpu';
import { createSceneUploader } from '../src/scene/upload';
import { createFace, type Model } from '../src/scene/geometry';
import { facesBVH } from '../src/bv';
import { defaultMultiviewSettings } from '../src/multiview/types';
import { resolveCache, type V3 } from '../src/multiview/projection';
import { buildSnapshot, type Fragment } from '../src/multiview/cache';
import { createGpuFragmentBuilder } from '../src/multiview/gpuFragments';
import { pageRanges } from '../src/multiview/pages';
import { createBufferPages, writePages } from '../src/multiview/pages';
import { createGpuSlotPool } from '../src/multiview/gpuSlotPool';
import { createGpuGeometrySources } from '../src/multiview/gpuGeometrySources';
import {
  CACHE_PARAMETER_BYTES,
  writeCacheDescriptors,
} from '../src/multiview/descriptors';

it('forms separated GPU geometry layers without CPU payload processing on a nonnested grid', async () => {
  const canvas = document.createElement('canvas'),
    gpu = await createGPU(canvas.getContext('webgpu')!),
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
  const vertices = [
    [-4, -4, -2],
    [4, -4, -2],
    [0, 4, -2],
    [-4, -4, -4],
    [4, -4, -4],
    [0, 4, -4],
  ].map((p) => vec3.fromValues(p[0], p[1], p[2]));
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
    name: 'Separated layers',
    vertices,
    faces,
    normals: [vec3.fromValues(0, 0, 1)],
    uvs: [vec3.create()],
    bvh: facesBVH(faces, vertices),
  };
  let builder: ReturnType<typeof createGpuFragmentBuilder> | undefined;
  let registry: ReturnType<typeof createGpuGeometrySources> | undefined;
  let pool: ReturnType<typeof createGpuSlotPool> | undefined;
  device.pushErrorScope('validation');
  try {
    const scene = await createSceneUploader(gpu).loadModelsToBuffers([model]);
    const points = [
      { position: [0.4, 0.1, -2] as V3, face: 0 },
      { position: [0.6, 0.2, -4] as V3, face: 1 },
      { position: [1, 0.2, -4] as V3, face: 1 },
    ];
    pool = createGpuSlotPool(device, 4, [3, 2, 1, 3]);
    const sampleData = new Uint32Array(pool.pages.size / 4),
      sampleF = new Float32Array(sampleData.buffer);
    sampleData[0] = 2;
    points.slice(1).forEach((p, i) => {
      sampleData[pool!.layout.live + i] = 1;
      sampleF.set(p.position, pool!.layout.columns[0] + i * 3);
      sampleData.set([p.face, 0x80000000], pool!.layout.columns[1] + i * 2);
      sampleData[pool!.layout.columns[2] + i] = 1;
    });
    writePages(device.queue, pool.pages, sampleData);
    const work = createBufferPages(
      320,
      device.limits.maxStorageBufferBindingSize,
      'Geometry test input',
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      (words, label, usage) =>
        device.createBuffer({ size: Math.max(16, words * 4), label, usage })
    );
    const workData = new Uint32Array(320),
      workF = new Float32Array(workData.buffer);
    workData[4] = 1;
    workData[16] = 0;
    workF.set(points[0].position, 18);
    workF.set([0, 0, 1], 21);
    workData[24] = 0;
    workData[25] = 0;
    writePages(device.queue, work, workData);
    const params = new Uint32Array(CACHE_PARAMETER_BYTES / 4);
    writeCacheDescriptors(params, layout);
    params[16] = layout.layers.length;
    params.set(pool.layout.columns, 4);
    params.set([2, 192, 4, 21], 28);
    params.set([4, 16, 16, 0], 32);
    params.set([0, 1, pool.layout.live, 0], 48);
    new Float32Array(params.buffer)[54] = 1e-5;
    const parameters = device.createBuffer({
      size: params.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(parameters, 0, params);
    const matrix = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(matrix, 0, new Float32Array(mat4.create()));
    registry = createGpuGeometrySources(device, layout, 16, {
      samples: pool.pages,
      work,
      sampleCapacity: 4,
      exportCapacity: 4,
      geometryCapacity: 16,
      parameters,
      world: matrix,
      inverse: matrix,
      faces: scene.facesBuffer,
      models: scene.modelsBuffer,
    });
    builder = createGpuFragmentBuilder(
      device,
      layout,
      registry.buffer,
      16,
      scene.facesBuffer,
      scene.modelsBuffer,
      matrix,
      matrix,
      { tolerance: 1e-5 }
    );
    const validation = await device.popErrorScope();
    expect(validation?.message ?? null).toBeNull();
    device.pushErrorScope('validation');
    const encoder = device.createCommandEncoder();
    registry.encode(encoder, { reset: true });
    builder.encode(encoder);
    const read = device.createBuffer({
      size: builder.cells.size + 16,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    for (const r of pageRanges(builder.cells, 0, builder.cells.size))
      encoder.copyBufferToBuffer(r.buffer, r.offset, read, r.source, r.bytes);
    encoder.copyBufferToBuffer(
      registry.buffer,
      0,
      read,
      builder.cells.size,
      16
    );
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const actual = new Uint32Array(read.getMappedRange()),
      floats = new Float32Array(actual.buffer);
    expect(actual[0]).toBe(0);
    expect(actual[builder.cells.size / 4]).toBe(3);
    const geometry: Omit<Fragment, 'min' | 'max' | 'samples'>[] = points.map(
      (p) => ({ ...p, object: 0, normal: [0, 0, 1], dataset: 0, x: 0, y: 0 })
    );
    const reference = buildSnapshot(
      layout,
      [],
      geometry,
      (p) => [p[0], p[1], -p[2]],
      0,
      false,
      false,
      1e-5,
      undefined,
      0,
      0,
      0,
      scene.surfaceTriangle
    );
    let occupied = 0;
    for (const d of layout.layers)
      for (let y = 0; y < d.height; y++)
        for (let x = 0; x < d.width; x++) {
          const cell = builder.starts[d.index] + x + y * d.width,
            at = 8 + cell * 4,
            expected = reference.fragments.find(
              (f) => f.dataset === d.index && f.x === x && f.y === y
            );
          expect(actual[at + 1], `dataset ${d.index}, ${x}/${y}`).toBe(
            expected?.object ?? 0xffffffff
          );
          if (expected) {
            occupied++;
            expect(actual[at]).toBe(expected.face);
            expect(Math.abs(floats[at + 2] - expected.min)).toBeLessThan(5e-5);
            expect(Math.abs(floats[at + 3] - expected.max)).toBeLessThan(5e-5);
          }
        }
    expect(occupied).toBe(3);
    const before = new Uint32Array(actual.slice(0, builder.cells.size / 4));
    read.unmap();
    // Removing the lighting population must not erase geometric discoveries.
    device.queue.writeBuffer(pool.pages.buffers[0], 0, new Uint32Array([0]));
    const again = device.createCommandEncoder();
    registry.encode(again);
    builder.encode(again);
    for (const r of pageRanges(builder.cells, 0, builder.cells.size))
      again.copyBufferToBuffer(r.buffer, r.offset, read, r.source, r.bytes);
    again.copyBufferToBuffer(registry.buffer, 0, read, builder.cells.size, 16);
    device.queue.submit([again.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const after = new Uint32Array(read.getMappedRange());
    expect(after[builder.cells.size / 4]).toBe(3);
    expect(Array.from(after.subarray(0, builder.cells.size / 4))).toEqual(
      Array.from(before)
    );
    read.unmap();
    expect(await device.popErrorScope()).toBeNull();
  } finally {
    builder?.dispose();
    registry?.dispose();
    pool?.dispose();
    gpu.dispose();
  }
}, 30000);
