import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { cacheRecordWords, SampleRetention, SkyboxType } from '../src/store';
import { sparseRecordFields } from '../src/sparseHistory';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it.each([
  { gi: true, views: true },
  { gi: false, views: false },
])(
  'fits a known affine field in the renderer and preserves display-only reconstruction ($gi, $views)',
  async ({ gi, views }) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:12px;height:12px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      randomSeed: 42,
      skybox: SkyboxType.None,
      sunIntensity: 0,
      camera: { jitterStrength: 0, far: 20 },
      gi: { enabled: gi, warmStart: false, bouncesDepth: 1 },
      reconstructionOptions: {
        cacheFill: false,
        uvGradientFill: false,
        storeJacobian: true,
        storeHessian: false,
      },
      gBuffer: {
        layers: 2,
        samples: 1,
        neighborSamples: 0,
        graceSamples: 1,
        policy: SampleRetention.KeepFirst,
      },
      reprojection: {
        secondaryPlanes: true,
        secondaryViews: views,
        secondaryDepthResolution: 4,
        layerResolutionScale: 0.75,
      },
      rayBudget: {
        enabled: true,
        unit: 'samples',
        scaling: 'per-pixel',
        perPixel: 1,
      },
    });
    const renderer = await createRenderer(canvas, state),
      gpu = renderer.debugGPU!;
    const errors: string[] = [];
    gpu.device.addEventListener('uncapturederror', (e) =>
      errors.push(e.error.message)
    );
    try {
      await renderer.loadScene({
        name: 'Affine cache field',
        models: [
          wall([
            [-8, -8, -2],
            [8, -8, -2],
            [8, 8, -2],
            [-8, 8, -2],
          ]),
        ],
        materials: [
          {
            name: 'Emitter',
            color: vec3.create(),
            emission: vec3.fromValues(1, 1, 1),
          },
        ],
      });
      for (let frame = 0; frame < 8; frame++) await renderer.renderFrame(frame);
      await gpu.device.queue.onSubmittedWorkDone();
      const words = cacheRecordWords(state.store),
        fields = sparseRecordFields(words);
      const pool = [...gpu.resources].find(
        (r) => r.label === 'Stable cache point pool'
      ) as GPUBuffer;
      const data = new Uint32Array(await renderer.readBuffer(pool.label)),
        floats = new Float32Array(data.buffer);
      const live: number[] = [];
      for (let point = 0; point < data[0]; point++) {
        const base = 4 + point * words;
        if (!data[4 + data[2] * words + point] || !data[base + 8]) continue;
        live.push(point);
        const x = floats[base],
          y = floats[base + 1];
        floats[base + 4] = 5 + 0.2 * x + 0.3 * y;
        floats[base + 5] = 3 - 0.4 * x + 0.1 * y;
        floats[base + 6] = 2 + 0.05 * x - 0.2 * y;
        data[base + 8] = state.runtime.counter;
        if (fields.gi) {
          data[base + fields.state] = 8;
          data[base + fields.state + 1] = state.runtime.counter;
        }
      }
      expect(live.length).toBeGreaterThan(80);
      gpu.device.queue.writeBuffer(pool, 0, data);
      state.setSettings({
        rayBudget: { perPixel: 0 },
        reconstructionOptions: { uvGradientFill: true },
      });
      await renderer.renderFrame(8);
      const fitted = new Float32Array(await renderer.readBuffer(pool.label));
      let established = 0;
      for (const point of live) {
        const base = 4 + point * words,
          gradient = base + fields.gradient;
        if (Math.abs(fitted[gradient]) < 0.001) continue;
        established++;
        const face = new Uint32Array(fitted.buffer)[base + 3];
        const expected =
          face === 0
            ? [3.2, -6.4, 0.8, 8, -4.8, -2.4]
            : [8, -4.8, -2.4, 4.8, 1.6, -3.2];
        // The fit uses a small relative ridge; allow its sub-percent bias at
        // triangle-edge stencils while still checking every signed RGB slope.
        expected.forEach((value, i) =>
          expect(Math.abs(fitted[gradient + i] - value)).toBeLessThan(0.01)
        );
        expect(fitted[base + 4]).toBe(floats[base + 4]);
      }
      expect(established).toBeGreaterThan(40);
      expect(
        (await renderer.inspectSamples(5, 5, 0)).samples[0].radianceGradient
      ).toBeDefined();
      const counter = state.runtime.counter,
        revision = state.runtime.historyRevision;
      state.setSettings({ reconstructionOptions: { uvGradientFill: true } });
      expect(state.runtime.counter).toBe(counter);
      for (const fillHoles of [false, true, false, true]) {
        state.setSettings({
          reconstructionOptions: { fillHoles, holeIterations: 1 },
        });
        await renderer.renderFrame(9);
        expect(
          (await renderer.captureLinear()).pixels.every(Number.isFinite)
        ).toBe(true);
        expect(state.runtime.historyRevision).toBe(revision);
      }
      expect(errors).toEqual([]);
      expect(state.runtime.error).toBe('');
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  300000
);
