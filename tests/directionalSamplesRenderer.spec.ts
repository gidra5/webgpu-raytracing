import { it, expect } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { cacheRecordWords, SkyboxType, SampleRetention } from '../src/store';
import { sparseRecordFields } from '../src/sparseHistory';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it.each([
  { j: false, h: false },
  { j: true, h: false },
  { j: false, h: true },
  { j: true, h: true },
])(
  'stores directed observations, weights BRDF once and retains them through movement ($j,$h)',
  async ({ j, h }) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:12px;height:12px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      randomSeed: 42,
      skybox: SkyboxType.None,
      sunIntensity: 0,
      gi: { enabled: true, bouncesDepth: 2 },
      gBuffer: {
        samples: 2,
        layers: 2,
        neighborSamples: 1,
        graceSamples: 1,
        policy: SampleRetention.KeepFirst,
      },
      camera: { jitterStrength: 1, far: 20 },
      reprojection: {
        secondaryPlanes: true,
        secondaryViews: true,
        secondaryDepthResolution: 4,
        layerResolutionScale: 0.75,
      },
      reconstructionOptions: {
        stochasticGather: false,
        cacheFill: true,
        storeJacobian: j,
        storeHessian: h,
        uvGradientFill: false,
        emaEnabled: false,
        fillHoles: false,
      },
      rayBudget: { enabled: true, scaling: 'per-pixel', perPixel: 1 },
    });
    expect(state.store.gi.enabled).toBe(true);
    const renderer = await createRenderer(canvas, state),
      gpu = renderer.debugGPU!,
      errors: string[] = [];
    gpu.device.addEventListener('uncapturederror', (e) =>
      errors.push(e.error.message)
    );
    try {
      const model = wall([
        [-4, -4, -2],
        [4, -4, -2],
        [4, 4, -2],
        [-4, 4, -2],
      ]);
      model.normals = [vec3.fromValues(0, 0, 1)];
      for (const face of model.faces) face.materialIdx = 0;
      await renderer.loadScene({
        name: 'Directional cache',
        models: [model],
        materials: [
          {
            name: 'Diffuse emitter',
            color: vec3.fromValues(0.5, 0.25, 0.125),
            emission: vec3.fromValues(1, 1, 1),
          },
        ],
      });
      for (let frame = 0; frame < 20; frame++)
        await renderer.renderFrame(frame);
      const initial = (await renderer.captureLinear()).pixels;
      for (let at = 0; at < initial.length; at += 4) {
        if (initial[at + 3] > 0)
          for (let c = 0; c < 3; c++) expect(initial[at + c]).toBeCloseTo(1, 4);
      }
      const pool = () =>
        [...gpu.resources].find(
          (r) => r.label === 'Stable cache point pool'
        ) as GPUBuffer;
      const words = cacheRecordWords(state.store),
        fields = sparseRecordFields(words);
      let data = new Uint32Array(await renderer.readBuffer(pool().label)),
        floats = new Float32Array(data.buffer);
      let real = 0;
      for (let p = 0; p < Math.min(data[0], data[2]); p++) {
        if (!(data[4 + data[2] * words + p] & 1)) continue;
        const at = 4 + p * words;
        if (data[at + 8] === 0) continue;
        expect(floats[at + fields.direction + 3]).toBeGreaterThan(0);
        expect(
          Math.hypot(
            ...floats.slice(at + fields.direction, at + fields.direction + 3)
          )
        ).toBeCloseTo(1, 5);
        real += Number(data[at + fields.direction + 7] > 0);
        floats.set([2, 4, 8], at + 4);
        floats.set([0, 0, 1, 1, 0, 0, 0], at + fields.direction);
        // The RGB MC product already includes the BSDF / proposal factor.
        floats.fill(
          1 / Math.PI,
          at + fields.direction + 11,
          at + fields.direction + 14
        );
        floats.fill(0, at + fields.direction + 27, at + fields.direction + 82);
      }
      expect(real).toBeGreaterThan(0);
      expect(words).toBe(126);
      expect(fields.optical).toBe(0);
      gpu.device.queue.writeBuffer(pool(), 0, data);
      // Freeze sampling so presentation reads only our controlled patches.
      state.setSettings({ rayBudget: { perPixel: 0 } });
      await renderer.renderFrame(20);
      const image = (await renderer.captureLinear()).pixels;
      let covered = 0;
      for (let at = 0; at < image.length; at += 4) {
        if (image[at + 3] === 0) continue;
        covered++;
        for (let c = 0; c < 3; c++)
          expect(image[at + c]).toBeCloseTo(1 / Math.PI, 4);
      }
      expect(covered).toBeGreaterThan(0);
      state.setRuntime('position', [0.15, 0, 0]);
      state.cameraMoved();
      for (let frame = 21; frame < 25; frame++)
        await renderer.renderFrame(frame);
      expect(
        (await renderer.captureLinear()).pixels.every(Number.isFinite)
      ).toBe(true);
      data = new Uint32Array(await renderer.readBuffer(pool().label));
      const predicted: number[] = [];
      for (let p = 0; p < Math.min(data[0], data[2]); p++)
        if ((data[4 + data[2] * words + p] & 3) === 3) predicted.push(p);
      expect(predicted.length).toBeGreaterThan(0);
      state.setSettings({ rayBudget: { perPixel: 1 } });
      for (let frame = 25; frame < 33; frame++)
        await renderer.renderFrame(frame);
      const refined = new Uint32Array(await renderer.readBuffer(pool().label));
      let initialized = 0;
      for (const p of predicted) {
        const at = 4 + p * words;
        if (!(refined[4 + refined[2] * words + p] & 1)) continue;
        // A synthetic patch has no observations. Its first real observation
        // supplies the incoming ray, keeping the same geometric anchor.
        expect(Array.from(refined.slice(at, at + 4))).toEqual(
          Array.from(data.slice(at, at + 4))
        );
        if (refined[at + fields.direction + 7] > 0) {
          initialized++;
          expect(refined[4 + refined[2] * words + p] & 2).toBe(0);
        }
      }
      expect(initialized).toBeGreaterThan(0);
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
