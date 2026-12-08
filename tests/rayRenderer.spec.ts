import { expect, it, vi } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import {
  SampleRetention,
  SamplingMethod,
  SkyboxType,
  NormalsType,
  VisibilityMode,
} from '../src/store';
const dispatchState = (words: Uint32Array) => ({
  remaining: words[14],
  batchJobs: words[16],
  failed: words[26],
});
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it('keeps job storage constant across budget changes and publishes only complete estimates', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:16px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    skybox: SkyboxType.None,
    sunIntensity: 0,
    camera: { jitterStrength: 0, far: 20 },
    gBuffer: {
      layers: 1,
      samples: 1,
      neighborSamples: 0,
      graceSamples: 0,
      policy: SampleRetention.KeepFirst,
    },
    gi: { enabled: false, bouncesDepth: 2 },
    reprojection: {
      secondaryPlanes: true,
      secondaryViews: false,
      secondaryDepthResolution: 4,
    },
    rayBudget: { enabled: true, unit: 'queries', scaling: 'fixed', fixed: 1 },
  });
  const renderer = await createRenderer(canvas, state);
  try {
    const model = wall([
      [-8, -8, -2],
      [8, -8, -2],
      [8, 8, -2],
      [-8, 8, -2],
    ]);
    model.faces.forEach((f) => (f.materialIdx = 0));
    await renderer.loadScene({
      name: 'Queue growth fixture',
      models: [model],
      materials: [
        {
          name: 'Diffuse',
          color: vec3.fromValues(1, 1, 1),
          emission: vec3.create(),
        },
      ],
    });
    await renderer.renderFrame(0);

    const counters = renderer.memoryReport.resources.find(
      (r) => r.label === 'Ray job dispatch state'
    )!;
    expect(counters.bytes).toBe(128);
    expect(
      renderer.memoryReport.resources.some(
        (r) => r.label === 'Persistent ray queue'
      )
    ).toBe(false);
    const statistics = async () =>
      dispatchState(
        new Uint32Array(
          await renderer.readBuffer('Ray job dispatch state', 0, 128)
        )
      );
    // One scheduled job executes even though it performs two queries.
    expect(await statistics()).toMatchObject({
      remaining: 0,
      batchJobs: 1,
      failed: 0,
    });
    const revision = state.runtime.historyRevision;
    state.setSettings({
      rayBudget: { fixed: 256 },
      reprojection: { debug: true },
    });
    await renderer.renderFrame(1);
    expect(
      renderer.memoryReport.resources.find(
        (r) => r.label === 'Ray job dispatch state'
      )!.bytes
    ).toBe(128);
    expect(await statistics()).toMatchObject({
      remaining: 0,
    });
    state.setSettings({
      rayBudget: { unit: 'samples' },
      reprojection: { debug: false },
    });
    await renderer.renderFrame(2);
    expect(await statistics()).toMatchObject({
      remaining: 0,
      failed: 0,
    });
    const image = await renderer.captureLinear();
    for (let pixel = 0; pixel < 256; pixel++)
      expect(image.pixels[pixel * 4 + 3]).toBeGreaterThan(0);
    expect(state.runtime.historyRevision).toBe(revision);
    expect(state.runtime.error).toBe('');
  } finally {
    await renderer.dispose();
    canvas.remove();
  }
}, 180000);

it('renders complete cache jobs, preserving history on budget edits and camera motion', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    skybox: SkyboxType.None,
    randomSeed: 712,
    normalsType: NormalsType.Flat,
    sampling: { method: SamplingMethod.WhiteNoise },
    camera: { jitterStrength: 0, far: 20 },
    gBuffer: {
      layers: 2,
      samples: 1,
      neighborSamples: 0,
      graceSamples: 1,
      policy: SampleRetention.KeepFirst,
    },
    reprojection: {
      secondaryPlanes: true,
      secondaryViews: false,
      secondaryDepthResolution: 8,
    },
    rayBudget: {
      enabled: true,
      unit: 'samples',
      scaling: 'per-pixel',
      perPixel: 1,
    },
    gi: { enabled: false, bouncesDepth: 1 },
  });
  const renderer = await createRenderer(canvas, state);
  const native = vi.spyOn(GPUDevice.prototype, 'createComputePipelineAsync');
  try {
    const model = wall([
      [-8, -8, -2],
      [8, -8, -2],
      [8, 8, -2],
      [-8, 8, -2],
    ]);
    model.faces.forEach((f) => (f.materialIdx = 0));
    await renderer.loadScene({
      name: 'Budgeted cache fixture',
      models: [model],
      materials: [
        {
          name: 'Emitter',
          color: vec3.fromValues(1, 1, 1),
          emission: vec3.fromValues(0.2, 0.3, 0.4),
        },
      ],
    });
    const completionWait = vi.spyOn(
      renderer.debugGPU.device.queue,
      'onSubmittedWorkDone'
    );
    await renderer.renderFrame(0);
    expect(state.runtime.error).toBe('');
    expect(completionWait).not.toHaveBeenCalled();
    completionWait.mockRestore();
    const stats = async () =>
      dispatchState(
        new Uint32Array(
          await renderer.readBuffer('Ray job dispatch state', 0, 128)
        )
      );
    const initialStats = await stats();
    await expect(
      renderer.readBuffer('Ray job dispatch state', 0, 127)
    ).rejects.toThrow('Invalid diagnostic buffer range');
    expect(state.runtime.error).toBe('');
    expect(initialStats).toMatchObject({
      remaining: 0,
      batchJobs: 64,
    });
    let image = await renderer.captureLinear();
    for (let i = 0; i < 64; i++) {
      expect(image.pixels[i * 4 + 3]).toBeGreaterThan(0);
      expect(image.pixels[i * 4]).toBeCloseTo(0.2, 4);
    }
    const revision = state.runtime.historyRevision;
    const compiled = native.mock.calls.length;
    state.setSettings({
      rayBudget: { unit: 'queries', scaling: 'fixed', fixed: 0 },
    });
    await renderer.renderFrame(1);
    expect(await stats()).toMatchObject({
      remaining: 0,
      failed: 0,
    });
    expect(state.runtime.historyRevision).toBe(revision);
    expect(
      native.mock.calls.slice(compiled).map((c) => c[0].compute.entryPoint)
    ).toEqual([]);
    state.setSettings({
      gi: { enabled: true, bouncesDepth: 1 },
      sampling: { visibilityMode: VisibilityMode.RatioRR },
      rayBudget: { fixed: 1 },
    });
    await renderer.renderFrame(2);
    expect((await stats()).batchJobs).toBeLessThanOrEqual(1);
    for (let frame = 3; frame < 7; frame++) {
      state.setRuntime('position', vec3.fromValues((frame - 3) * 0.01, 0, 0));
      state.cameraMoved();
      await renderer.renderFrame(frame);
      expect((await stats()).batchJobs).toBeLessThanOrEqual(1);
    }
    state.setSettings({ rayBudget: { fixed: 0 } });
    await renderer.renderFrame(8);
    expect((await stats()).remaining).toBe(0);
    expect(state.runtime.error).toBe('');
  } finally {
    native.mockRestore();
    await renderer.dispose();
    canvas.remove();
  }
}, 240000);

it.each(['samples', 'queries'] as const)(
  'keeps %s budgets and completed observations valid across sparse growth',
  async (unit) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:32px;height:24px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      skybox: SkyboxType.None,
      normalsType: NormalsType.Flat,
      randomSeed: 41,
      camera: { jitterStrength: 0, far: 20 },
      gBuffer: {
        layers: 1,
        samples: 1,
        neighborSamples: 0,
        graceSamples: 0,
        policy: SampleRetention.KeepFirst,
      },
      gi: { enabled: false, bouncesDepth: 1 },
      reprojection: {
        secondaryPlanes: true,
        secondaryViews: false,
        secondaryDepthResolution: 4,
      },
      sampling: { method: SamplingMethod.WhiteNoise },
      rayBudget: { enabled: true, unit, scaling: 'per-pixel', perPixel: 1 },
    });
    const renderer = await createRenderer(canvas, state);
    try {
      const model = wall([
        [-8, -8, -2],
        [8, -8, -2],
        [8, 8, -2],
        [-8, 8, -2],
      ]);
      model.faces.forEach((f) => (f.materialIdx = 0));
      await renderer.loadScene({
        name: 'Allocation retry ray fixture',
        models: [model],
        materials: [
          {
            name: 'Emitter',
            color: vec3.fromValues(1, 1, 1),
            emission: vec3.fromValues(0.2, 0.3, 0.4),
          },
        ],
      });
      let completed = 0;
      for (let frame = 0; frame < 5 && completed === 0; frame++) {
        await renderer.renderFrame(frame);
        const cost = dispatchState(
          new Uint32Array(
            await renderer.readBuffer('Ray job dispatch state', 0, 128)
          )
        );
        expect(cost.batchJobs).toBeLessThanOrEqual(768);
        expect(cost.remaining).toBe(0);
        completed = cost.batchJobs;
        if (unit === 'samples') expect(completed).toBe(768);
      }
      if (unit === 'samples') expect(completed).toBe(768);
      else expect(completed).toBeGreaterThan(0);

      for (let frame = 0; frame < 3; frame++)
        await renderer.renderFrame(10 + frame);
      const filled = await renderer.captureLinear();
      for (let pixel = 0; pixel < 768; pixel++)
        expect(filled.pixels[pixel * 4 + 3]).toBeGreaterThan(0);
      expect(state.runtime.error).toBe('');
    } finally {
      await renderer.dispose();
      canvas.remove();
    }
  },
  180000
);
