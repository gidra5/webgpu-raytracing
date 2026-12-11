import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import {
  cacheRecordWords,
  NormalsType,
  SampleRetention,
  ShadingModel,
  SkyboxType,
} from '../src/store';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';
import { sparseRecordFields } from '../src/sparseHistory';
import { splitPointPoolLayout } from '../src/pointPoolPaging';

it.each([false, true])(
  'continues rendering and replacing points when stable-pool growth is denied (GI: %s)',
  async (gi) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:64px;height:64px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      shadingModel: gi ? ShadingModel.Diffuse : ShadingModel.MetallicRoughness,
      directionalSamples: !gi,
      normalsType: NormalsType.Flat,
      skybox: SkyboxType.None,
      sunIntensity: 0,
      environmentIntensity: 0,
      gi: { enabled: gi, bouncesDepth: 1, warmStart: false },
      rayBudget: { enabled: true, scaling: 'per-pixel', perPixel: 1 },
      gBuffer: {
        samples: 2,
        neighborSamples: 0,
        graceSamples: 0,
        layers: 1,
        policy: SampleRetention.ReplaceOldest,
      },
      reprojection: {
        secondaryPlanes: true,
        secondaryViews: false,
        secondaryDepthResolution: 8,
        cellFootprint: 1,
      },
      camera: { jitterStrength: 1, near: 0.01, far: 50 },
      reconstructionOptions: {
        storeJacobian: false,
        storeHessian: false,
        cacheFill: false,
        uvGradientFill: false,
        fillHoles: false,
        emaEnabled: false,
      },
    });
    const renderer = await createRenderer(canvas, state),
      device = renderer.debugGPU!.device,
      words = cacheRecordWords(state.store),
      errors: string[] = [];
    device.addEventListener('uncapturederror', (e) =>
      errors.push(e.error.message)
    );
    const create = device.createBuffer;
    let denied = 0;
    // Enough for the initial 4096 points plus frame metadata, but no growth.
    // Other renderer allocations keep their actual device limits.
    const limit = 16 + 4096 * (words + 2) * 4 + 8 * (1 + 4096 + 8192);
    const fields = sparseRecordFields(words);
    const split = fields.optical
      ? splitPointPoolLayout(
          words,
          fields.optical,
          87,
          4096,
          8192,
          Math.min(
            device.limits.maxBufferSize,
            device.limits.maxStorageBufferBindingSize
          )
        )
      : undefined;
    device.createBuffer = function (descriptor) {
      const poolLimit =
        descriptor.label === 'Stable cache point pool'
          ? (split?.hotBytes ?? limit)
          : descriptor.label === 'Stable cache optical pool'
            ? split?.opticalBytes
            : undefined;
      if (poolLimit !== undefined && descriptor.size > poolLimit) {
        denied++;
        throw Error('Injected point-pool memory limit');
      }
      return create.call(this, descriptor);
    };
    try {
      const model = wall([
        [-100, -100, -2],
        [100, -100, -2],
        [100, 100, -2],
        [-100, 100, -2],
      ]);
      model.faces.forEach((f) => (f.materialIdx = 0));
      await renderer.loadScene({
        name: 'Bounded point-pool replacement',
        models: [model],
        materials: [
          {
            name: 'Emitter',
            metallic: -1,
            color: vec3.create(),
            emission: vec3.fromValues(1, 2, 3),
          },
        ],
      });
      for (let frame = 0; frame < 12; frame++) {
        await renderer.renderFrame(frame);
        await device.queue.onSubmittedWorkDone();
        await new Promise((resolve) => setTimeout(resolve, 0));
        expect(state.runtime.error).toBe('');
      }
      const image = await renderer.captureLinear();
      for (let pixel = 0; pixel < 4096; pixel++) {
        expect(image.pixels[pixel * 4 + 3]).toBeGreaterThan(0);
        for (let c = 0; c < 3; c++)
          expect(image.pixels[pixel * 4 + c]).toBeCloseTo(c + 1, 5);
      }
      const resource = renderer.memoryReport.resources.find(
        (r) => r.label === 'Stable cache point pool'
      )!;
      const data = new Uint32Array(await renderer.readBuffer(resource.label));
      expect(data[2]).toBe(4096);
      expect(data[0]).toBeLessThanOrEqual(data[2]);
      let refreshed = 0,
        live = 0;
      for (let i = 0; i < data[0]; i++)
        if (data[4 + data[2] * words + i] & 1) {
          live++;
          if (data[4 + i * words + 8] > 2) refreshed++;
        }
      expect(live).toBe(4096);
      expect(refreshed).toBeGreaterThan(1024);
      expect(denied).toBeGreaterThan(0);
      const control = new Uint32Array(
        await renderer.readBuffer('Ray job dispatch state', 0, 128)
      );
      expect(control[14], 'memory pressure must not stop the job budget').toBe(
        0
      );
      expect(control[16]).toBe(4096);
      expect(control[26]).toBe(0);
      expect(errors).toEqual([]);
    } finally {
      device.createBuffer = create;
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  180000
);
