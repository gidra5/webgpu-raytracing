import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { cacheRecordWords, SampleRetention, SkyboxType } from '../src/store';
import { sparseRecordFields } from '../src/sparseHistory';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it.each([
  { jacobian: true, hessian: true, views: true },
  { jacobian: false, hessian: true, views: false },
  { jacobian: false, hessian: false, views: false },
])(
  'reconstructs with optional derivative records in the renderer ($jacobian, $hessian, $views)',
  async ({ jacobian, hessian, views }) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:12px;height:12px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      randomSeed: 42,
      skybox: SkyboxType.None,
      sunIntensity: 0,
      camera: { jitterStrength: 0, far: 20 },
      gi: { enabled: true, warmStart: true, bouncesDepth: 1 },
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
      reconstructionOptions: {
        storeJacobian: jacobian,
        storeHessian: hessian,
        uvGradientFill: true,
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
      model.uvs = [
        vec3.fromValues(0, 0, 0),
        vec3.fromValues(1, 0, 0),
        vec3.fromValues(1, 1, 0),
        vec3.fromValues(0, 1, 0),
      ];
      for (const face of model.faces)
        for (const point of face.points) point.texture = point.position;
      await renderer.loadScene({
        name: 'Quadratic UV radiance field',
        models: [model],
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
        fields = sparseRecordFields(words),
        pool = [...gpu.resources].find(
          (resource) => resource.label === 'Stable cache point pool'
        ) as GPUBuffer,
        data = new Uint32Array(await renderer.readBuffer(pool.label)),
        floats = new Float32Array(data.buffer),
        live: number[] = [];
      expect(fields.gradients).toBe(jacobian);
      expect(fields.hessians).toBe(hessian);
      for (let point = 0; point < data[0]; point++) {
        const base = 4 + point * words;
        if (!data[4 + data[2] * words + point] || !data[base + 8]) continue;
        live.push(point);
        const u = (floats[base] + 4) / 8,
          v = (floats[base + 1] + 4) / 8;
        floats[base + 4] = 3 + u + 2 * v + u * u + u * v + 1.5 * v * v;
        floats[base + 5] =
          2 - 0.5 * u + v - 0.5 * u * u + 2 * u * v + 0.25 * v * v;
        floats[base + 6] =
          1 + 0.25 * u - 0.5 * v + 0.25 * u * u - 0.75 * u * v + 0.75 * v * v;
        data[base + 8] = state.runtime.counter;
        data[base + fields.state] = 8;
        data[base + fields.state + 1] = state.runtime.counter;
      }
      expect(live.length).toBeGreaterThan(80);
      gpu.device.queue.writeBuffer(pool, 0, data);
      state.setSettings({ rayBudget: { perPixel: 0 } });
      await renderer.renderFrame(8);
      const fitted = new Float32Array(await renderer.readBuffer(pool.label));
      if (hessian) {
        let established = 0;
        for (const point of live) {
          const base = 4 + point * words,
            at = base + fields.hessian;
          if (Math.abs(fitted[at]) < 0.001) continue;
          established++;
          const expected = [2, -1, 0.5, 1, 2, -0.75, 1, 2, -0.75, 3, 0.5, 1.5];
          expected.forEach((value, i) =>
            expect(Math.abs(fitted[at + i] - value)).toBeLessThan(0.15)
          );
          if (jacobian) {
            const u = (fitted[base] + 4) / 8,
              v = (fitted[base + 1] + 4) / 8;
            const expectedJacobian = [
              1 + 2 * u + v,
              -0.5 - u + 2 * v,
              0.25 + 0.5 * u - 0.75 * v,
              2 + u + 3 * v,
              1 + 2 * u + 0.5 * v,
              -0.5 - 0.75 * u + 1.5 * v,
            ];
            expectedJacobian.forEach((value, i) =>
              expect(
                Math.abs(fitted[base + fields.gradient + i] - value)
              ).toBeLessThan(0.01)
            );
          }
          expect(fitted[base + 4]).toBe(floats[base + 4]);
        }
        expect(established).toBeGreaterThan(20);
      }
      const inspection = (await renderer.inspectSamples(5, 5, 0)).samples;
      expect(inspection.length).toBeGreaterThan(0);
      expect(inspection.some((sample) => !!sample.radianceGradient)).toBe(
        jacobian
      );
      expect(inspection.some((sample) => !!sample.radianceHessian)).toBe(
        hessian
      );

      // Remove actual observations without adding lighting work. Reconstruction
      // must still fill some of their pixels, including with no derivative tail.
      const sparse = new Uint32Array(fitted.buffer);
      live.forEach((point, i) => {
        if (i % 3 === 0) sparse[4 + point * words + 8] = 0;
      });
      gpu.device.queue.writeBuffer(pool, 0, sparse);
      await renderer.renderFrame(9);
      const image = (await renderer.captureLinear()).pixels;
      expect(image.every(Number.isFinite)).toBe(true);
      let reconstructed = 0;
      for (let i = 0; i < image.length; i += 4)
        if (image[i + 3] === 0 && image[i] > 0) reconstructed++;
      expect(reconstructed).toBeGreaterThan(0);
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
