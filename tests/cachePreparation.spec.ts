import { expect, it, vi } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import {
  cacheRecordWords,
  NormalsType,
  SampleRetention,
  SkyboxType,
} from '../src/store';
import { sparseRecordFields } from '../src/sparseHistory';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it('grows the shared point pool after GPU allocation pressure without recompiling rendering kernels', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:16px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    skybox: SkyboxType.None,
    sunIntensity: 0,
    randomSeed: 42,
    normalsType: NormalsType.Flat,
    camera: { jitterStrength: 0, near: 0.01, far: 20 },
    gBuffer: {
      layers: 4,
      samples: 1,
      neighborSamples: 1,
      graceSamples: 1,
      policy: SampleRetention.KeepFirst,
    },
    reprojection: {
      secondaryPlanes: true,
      secondaryViews: false,
      secondaryDepthResolution: 128,
    },
    rayBudget: {
      enabled: true,
      unit: 'samples',
      scaling: 'per-pixel',
      perPixel: 1,
    },
    gi: { enabled: true, paused: false, bouncesDepth: 1 },
  });
  const renderer = await createRenderer(canvas, state);
  const gpu = renderer.debugGPU!;
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  const native = vi.spyOn(gpu.device, 'createComputePipelineAsync');
  const recordWords = cacheRecordWords(state.store);
  const fields = sparseRecordFields(recordWords);
  const poolBuffer = () => {
    const pool = [...gpu.resources].find(
      (r): r is GPUBuffer =>
        'size' in r && r.label === 'Stable cache point pool'
    );
    expect(pool, 'the fixture must use the shared point pool').toBeDefined();
    return pool!;
  };
  const inventory = async () => {
    const pool = poolBuffer();
    const data = new Uint32Array(
      await renderer.readBuffer(pool.label, 0, pool.size)
    );
    const points = new Map<number, number[]>();
    for (let id = 0; id < Math.min(data[0], data[2]); id++) {
      if (data[4 + data[2] * recordWords + id] === 0) continue;
      const at = 4 + id * recordWords;
      expect(data[at + 8], 'live points retain their birth').toBeGreaterThan(0);
      points.set(id, Array.from(data.slice(at, at + recordWords)));
    }
    expect(data[3], 'point-pool allocation overflow').toBe(0);
    return { pool, capacity: data[2], points };
  };
  const auxiliaryBytes = () =>
    renderer.memoryReport.resources
      .filter((r) => /^Secondary samples [01]$/.test(r.label))
      .reduce((sum, r) => sum + r.bytes, 0);
  try {
    const model = wall([
      [-8, -8, -2],
      [8, -8, -2],
      [8, 8, -2],
      [-8, 8, -2],
    ]);
    model.faces.forEach((face) => (face.materialIdx = 0));
    await renderer.loadScene({
      name: 'Runtime point-pool growth',
      models: [model],
      materials: [
        {
          name: 'Emitter',
          color: vec3.create(),
          emission: vec3.fromValues(1, 2, 3),
        },
      ],
    });
    await renderer.renderFrame(0);
    await renderer.renderFrame(1);
    const before = await inventory();
    const beforeImage = await renderer.captureLinear();
    const beforeAuxiliary = auxiliaryBytes();
    const revision = state.runtime.historyRevision;
    expect(before.points.size).toBeGreaterThanOrEqual(16 * 16);
    expect(
      native.mock.calls.some(([d]) => d.compute.entryPoint === 'jobRun')
    ).toBe(true);
    for (let pixel = 0; pixel < 16 * 16; pixel++) {
      expect(
        Array.from(beforeImage.pixels.slice(pixel * 4, pixel * 4 + 3))
      ).toEqual([1, 2, 3]);
      expect(beforeImage.pixels[pixel * 4 + 3]).toBeGreaterThan(0);
    }
    native.mockClear();

    // Model a full allocator without fabricating live points: unused, unmarked
    // slots below highWater are valid dead records and will be reclaimed normally.
    gpu.device.queue.writeBuffer(
      before.pool,
      0,
      new Uint32Array([before.capacity, 0])
    );
    await renderer.renderFrame(2);
    const dispatch = new Uint32Array(
      await renderer.readBuffer('Ray job dispatch state', 0, 128)
    );
    expect(
      dispatch[23],
      'the GPU must request a larger point pool'
    ).toBeGreaterThan(before.capacity);
    expect(dispatch[26], 'the guarded frame must not fail').toBe(0);

    // Freeze lighting after the denied dispatch. This isolates retention and
    // resource rebinding from subsequent GI updates while async feedback grows it.
    state.setSettings({ gi: { paused: true } });
    let after = await inventory();
    for (
      let frame = 3;
      frame < 9 && after.capacity === before.capacity;
      frame++
    ) {
      await gpu.device.queue.onSubmittedWorkDone();
      await new Promise((resolve) => setTimeout(resolve, 0));
      await renderer.renderFrame(frame);
      after = await inventory();
    }
    expect(after.capacity).toBeGreaterThan(before.capacity);
    expect(after.pool).not.toBe(before.pool);
    expect(
      auxiliaryBytes(),
      'sparse arena buffers must also rebind after growth'
    ).toBeGreaterThan(beforeAuxiliary);
    await renderer.renderFrame(10);
    await renderer.renderFrame(11);
    after = await inventory();
    expect(after.points.size).toBe(before.points.size);
    for (const [id, record] of before.points) {
      const retained = after.points.get(id);
      expect(retained).toBeDefined();
      // Classification refreshes only the high visibility-frame bits even
      // while GI is paused. They are not persistent radiance/update state.
      const actual = retained!.slice(),
        expected = record.slice();
      actual[fields.flags] &= 0x1ff;
      expected[fields.flags] &= 0x1ff;
      expect(
        actual,
        `physical point ${id} must retain identity, color and GI state`
      ).toEqual(expected);
      expect(retained![fields.state]).toBe(record[fields.state]);
      expect(retained![fields.state + 1]).toBe(record[fields.state + 1]);
    }
    const afterImage = await renderer.captureLinear();
    expect(Array.from(afterImage.pixels)).toEqual(
      Array.from(beforeImage.pixels)
    );
    expect(state.runtime.historyRevision).toBe(revision);
    expect(state.runtime.error).toBe('');
    expect(errors).toEqual([]);
    // Refinement pyramids change shape with pool capacity. Their tiny reduction
    // kernels may compile; the lighting and cache kernels must stay native-cached.
    expect(
      native.mock.calls
        .map(([d]) => d.compute.entryPoint)
        .filter((entry) => entry !== 'rayBuildPriority')
    ).toEqual([]);
  } finally {
    native.mockRestore();
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 180000);
