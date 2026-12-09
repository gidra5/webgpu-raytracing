import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { SampleRetention, SkyboxType } from '../src/store';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it.each([false, true])(
  'retains layer-selected exact visibility connections across camera motion and clears them on history reset (secondary views=%s)',
  async (secondaryViews) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:24px;height:24px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      randomSeed: 13,
      skybox: SkyboxType.None,
      camera: { near: 0.01, far: 30, jitterStrength: 0 },
      reprojection: {
        secondaryPlanes: true,
        secondaryViews,
        secondaryDepthResolution: 32,
      },
      gBuffer: {
        layers: 1,
        samples: 1,
        neighborSamples: 1,
        graceSamples: 1,
        policy: SampleRetention.KeepFirst,
      },
      gi: {
        enabled: true,
        bouncesDepth: 1,
        layerPairPropagation: true,
        warmStart: false,
      },
      rayBudget: {
        enabled: true,
        unit: 'samples',
        scaling: 'per-pixel',
        perPixel: 1,
      },
      bloom: { enabled: false },
      motionBlur: { enabled: false },
    });
    const renderer = await createRenderer(canvas, state),
      device = renderer.debugGPU!.device;
    const errors: string[] = [];
    device.addEventListener('uncapturederror', (event) =>
      errors.push(event.error.message)
    );
    const lower = wall([
        [-4, -1, 0],
        [4, -1, 0],
        [4, -1, -8],
        [-4, -1, -8],
      ]),
      upper = wall([
        [-4, 1, 0],
        [-4, 1, -8],
        [4, 1, -8],
        [4, 1, 0],
      ]);
    for (const model of [lower, upper])
      for (const face of model.faces) face.materialIdx = 0;
    const render = async () => {
      await renderer.renderFrame(performance.now());
      await device.queue.onSubmittedWorkDone();
      expect(state.runtime.error).toBe('');
      expect(errors).toEqual([]);
    };
    const links = async () =>
      new Uint32Array(await renderer.readBuffer('GI layer-pair connections'));
    try {
      await renderer.loadScene({
        name: 'Facing GI layers',
        models: [lower, upper],
        materials: [
          {
            name: 'Diffuse emitter',
            color: vec3.fromValues(0.7, 0.7, 0.7),
            emission: vec3.fromValues(0.1, 0.2, 0.3),
          },
        ],
      });
      state.setCamera([0, 0, 3], [0, 0, 0, 1]);
      for (let i = 0; i < 32; i++) await render();
      const before = await links(),
        valid: number[] = [];
      for (let i = 0; i < before.length; i += 6)
        if (before[i] !== 0 && before[i] !== 0xffffffff) valid.push(i);
      expect(valid.length).toBeGreaterThan(0);
      for (const at of valid) {
        expect(before[at + 1]).toBeGreaterThan(0);
        expect(before[at + 2]).toBeGreaterThan(0);
        const f = new Float32Array(before.buffer, at * 4 + 12, 3);
        expect(
          Array.from(f).every((x) => Number.isFinite(x) && x >= 0 && x <= 0.5)
        ).toBe(true);
      }
      state.setRuntime('position', vec3.fromValues(0.02, 0, 3));
      state.cameraMoved();
      await render();
      const after = await links();
      expect(
        valid.some(
          (at) =>
            after[at] === before[at] &&
            after[at + 1] === before[at + 1] &&
            after[at + 2] === before[at + 2]
        )
      ).toBe(true);
      await renderer.restartSampling();
      await render();
      const reset = await links();
      expect(Array.from(reset).every((x) => x === 0)).toBe(true);
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  120000
);
