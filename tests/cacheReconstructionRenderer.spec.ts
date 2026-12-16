import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { cacheRecordWords, SampleRetention, SkyboxType } from '../src/store';
import { sparseRecordFields } from '../src/sparseHistory';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it.each([
  { gi: true, jacobian: true },
  { gi: false, jacobian: true },
  { gi: false, jacobian: false },
])(
  'retains zero-count Gaussian predictions and initializes their radiance in place under Keep first (GI $gi, Jacobian $jacobian)',
  async ({ gi, jacobian }) => {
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
      gBuffer: {
        layers: 2,
        samples: 1,
        neighborSamples: 1,
        graceSamples: 1,
        policy: SampleRetention.KeepFirst,
      },
      reprojection: {
        secondaryPlanes: true,
        secondaryViews: gi,
        secondaryDepthResolution: 4,
        layerResolutionScale: 0.75,
      },
      reconstructionOptions: {
        cacheFill: false,
        uvGradientFill: false,
        storeJacobian: jacobian,
        storeHessian: gi,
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
    const pool = () =>
      [...gpu.resources].find(
        (resource) => resource.label === 'Stable cache point pool'
      ) as GPUBuffer;
    const predictionIds = (data: Uint32Array, words: number) => {
      const result: number[] = [];
      for (let point = 0; point < Math.min(data[0], data[2]); point++)
        if ((data[4 + data[2] * words + point] & 3) === 3) result.push(point);
      return result;
    };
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
      for (const face of model.faces) {
        face.materialIdx = 0;
        for (const point of face.points) point.texture = point.position;
      }
      await renderer.loadScene({
        name: 'Post-reprojection cell reconstruction',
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
        data = new Uint32Array(await renderer.readBuffer(pool().label)),
        values = new Float32Array(data.buffer);
      for (let point = 0; point < Math.min(data[0], data[2]); point++) {
        const base = 4 + point * words;
        if (
          (data[4 + data[2] * words + point] & 1) === 0 ||
          data[base + 8] === 0
        )
          continue;
        const u = (values[base] + 4) / 8,
          v = (values[base + 1] + 4) / 8;
        values[base + 4] = 3 + 0.4 * u + 0.3 * v;
        values[base + 5] = 2 + 0.2 * u - 0.2 * v;
        values[base + 6] = 1 + 0.1 * u + 0.05 * v;
        // Supply a joint Gaussian for the affine incident field above. The
        // two triangles use different barycentric axes on this unit quad.
        const d = base + fields.direction;
        data[d + 7] = 8;
        data[d + 14] = 8;
        values[d + 15] = 8;
        values[d + 16] = 8;
        const cov = d + 27;
        values.fill(0, cov, cov + 55);
        const dx = [0.4, 0.2, 0.1],
          dy = [0.3, -0.2, 0.05];
        const axes =
          data[base + 3] === 0
            ? [dx, dx.map((v, i) => v + dy[i])]
            : [dx.map((v, i) => v + dy[i]), dy];
        const basis = [
          [1, 0],
          [0, 1],
          [0, 0],
          [0, 0],
          [0, 0],
          [0, 0],
          [0, 0],
          ...dx.map((_, i) => [axes[0][i], axes[1][i]]),
        ];
        for (let i = 0; i < 10; i++)
          for (let j = i; j < 10; j++)
            values[cov + (i * (19 - i)) / 2 + j] =
              0.02 * (basis[i][0] * basis[j][0] + basis[i][1] * basis[j][1]);
        // A broad distribution of incident directions for the synthetic donor.
        values[cov + 19] = 1;
        values[cov + 27] = 1;
        data[base + 8] = state.runtime.counter;
        if (gi) {
          data[base + fields.state] = 8;
          data[base + fields.state + 1] = state.runtime.counter;
        }
      }
      gpu.device.queue.writeBuffer(pool(), 0, data);
      state.setSettings({ rayBudget: { perPixel: 0 } });
      state.setRuntime('position', [0.22, 0, 0]);
      state.cameraMoved();
      await renderer.renderFrame(8);
      expect(
        predictionIds(
          new Uint32Array(await renderer.readBuffer(pool().label)),
          words
        )
      ).toHaveLength(0);
      const revision = state.runtime.historyRevision;
      state.setSettings({ reconstructionOptions: { cacheFill: true } });
      expect(state.runtime.historyRevision).toBe(revision);
      await renderer.renderFrame(9);
      const filled = new Uint32Array(await renderer.readBuffer(pool().label)),
        colors = new Float32Array(filled.buffer),
        generated = predictionIds(filled, words);
      expect(generated.length).toBeGreaterThan(0);
      expect(state.runtime.rays.allowance).toBe(0);
      for (const point of generated) {
        const base = 4 + point * words,
          u = (colors[base] + 4) / 8,
          v = (colors[base + 1] + 4) / 8;
        [
          3 + 0.4 * u + 0.3 * v,
          2 + 0.2 * u - 0.2 * v,
          1 + 0.1 * u + 0.05 * v,
        ].forEach((value, i) =>
          expect(Math.abs(colors[base + 4 + i] - value)).toBeLessThan(0.1)
        );
        if (gi) expect(filled[base + fields.state]).toBe(0);
      }
      await renderer.renderFrame(10);
      const retained = new Uint32Array(await renderer.readBuffer(pool().label));
      expect(predictionIds(retained, words).length).toBeGreaterThanOrEqual(
        generated.length
      );
      expect(
        (await renderer.captureLinear()).pixels.every(Number.isFinite)
      ).toBe(true);
      state.setSettings({ rayBudget: { perPixel: 1 } });
      for (let frame = 11; frame < 16; frame++)
        await renderer.renderFrame(frame);
      const refined = new Uint32Array(await renderer.readBuffer(pool().label));
      const realColors = new Float32Array(refined.buffer);
      let initialized = 0;
      for (const point of generated) {
        const base = 4 + point * words;
        expect(refined[4 + refined[2] * words + point] & 1).toBe(1);
        expect(Array.from(refined.subarray(base, base + 4))).toEqual(
          Array.from(filled.subarray(base, base + 4))
        );
        expect(refined[base + 7]).toBe(filled[base + 7]);
        expect(refined[base + 8]).toBe(filled[base + 8]);
        if ((refined[4 + refined[2] * words + point] & 2) === 0) {
          initialized++;
          for (let c = 0; c < 3; c++)
            expect(
              realColors[base + fields.direction + 4 + c] +
                realColors[base + fields.direction + 11 + c]
            ).toBeCloseTo(1, 5);
          if (gi) expect(refined[base + fields.state]).toBeGreaterThan(0);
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
