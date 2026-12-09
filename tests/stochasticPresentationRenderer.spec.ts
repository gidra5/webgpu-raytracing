import { expect, it, vi } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { SampleRetention, SkyboxType } from '../src/store';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it('changes stochastic presentation at runtime without changing a frozen cache or compiling pipelines', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:12px;height:12px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    randomSeed: 42,
    skybox: SkyboxType.None,
    sunIntensity: 0,
    camera: { jitterStrength: 1, far: 20 },
    gi: { enabled: true, warmStart: false, bouncesDepth: 1 },
    gBuffer: {
      layers: 2,
      samples: 2,
      neighborSamples: 1,
      graceSamples: 1,
      policy: SampleRetention.KeepFirst,
    },
    reprojection: {
      secondaryPlanes: true,
      secondaryViews: true,
      secondaryDepthResolution: 4,
      layerResolutionScale: 0.75,
    },
    reconstructionOptions: {
      stochasticGather: false,
      gatherStopProbability: 0.5,
      cacheFill: false,
      uvGradientFill: false,
      storeJacobian: false,
      storeHessian: false,
      emaEnabled: false,
      fillHoles: false,
    },
    rayBudget: { enabled: true, scaling: 'per-pixel', perPixel: 1 },
  });
  const renderer = await createRenderer(canvas, state),
    gpu = renderer.debugGPU!,
    errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  try {
    const model = wall([
      [-4, -4, -2],
      [4, -4, -2],
      [4, 4, -2],
      [-4, 4, -2],
    ]);
    for (const face of model.faces) face.materialIdx = 0;
    const emission = [1, 0.5, 0.25];
    await renderer.loadScene({
      name: 'Stochastic presentation emitter',
      models: [model],
      materials: [
        {
          name: 'Emitter',
          color: vec3.create(),
          emission: vec3.fromValues(...(emission as [number, number, number])),
        },
      ],
    });
    for (let frame = 0; frame < 12; frame++) await renderer.renderFrame(frame);
    state.setSettings({ rayBudget: { perPixel: 0 } });
    await renderer.renderFrame(12);
    const baseline = (await renderer.captureLinear()).pixels;
    const counts = Array.from(
      { length: baseline.length / 4 },
      (_, i) => baseline[i * 4 + 3]
    );
    expect(counts.some((count) => count > 1)).toBe(true);
    const revision = state.runtime.historyRevision;
    const compile = vi.spyOn(gpu.device, 'createComputePipeline');
    const compileAsync = vi.spyOn(gpu.device, 'createComputePipelineAsync');
    try {
      let frame = 13;
      for (const [enabled, probability] of [
        [true, 1],
        [true, 0],
        [true, 0.5],
        [false, 0.5],
      ] as const) {
        state.setSettings({
          reconstructionOptions: {
            stochasticGather: enabled,
            gatherStopProbability: probability,
          },
        });
        expect(state.runtime.historyRevision).toBe(revision);
        await renderer.renderFrame(frame++);
        expect(state.runtime.rays.allowance).toBe(0);
        const actual = (await renderer.captureLinear()).pixels;
        for (let pixel = 0; pixel < counts.length; pixel++) {
          const count = actual[pixel * 4 + 3];
          if (counts[pixel] === 0) {
            expect(count).toBe(0);
            continue;
          }
          if (enabled && probability === 1) expect(count).toBe(1);
          else if (!enabled || probability === 0)
            expect(count).toBe(counts[pixel]);
          else {
            expect(count).toBeGreaterThanOrEqual(1);
            expect(count).toBeLessThanOrEqual(counts[pixel]);
          }
          for (let channel = 0; channel < 3; channel++) {
            expect(actual[pixel * 4 + channel]).toBeCloseTo(
              baseline[pixel * 4 + channel],
              5
            );
            expect(actual[pixel * 4 + channel]).toBeCloseTo(
              emission[channel],
              5
            );
          }
        }
      }
      expect(compile).not.toHaveBeenCalled();
      expect(compileAsync).not.toHaveBeenCalled();
      expect(errors).toEqual([]);
      expect(state.runtime.error).toBe('');
    } finally {
      compile.mockRestore();
      compileAsync.mockRestore();
    }
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 300000);
