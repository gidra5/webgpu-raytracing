import { it, expect } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';
import { ShadingModel, SkyboxType, SampleRetention } from '../src/store';

it.each([false, true])(
  'fills primary cells before replacing coarse rescue samples (derivatives: %s)',
  async (derivatives) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:96px;height:64px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      shadingModel: ShadingModel.MetallicRoughness,
      directionalSamples: true,
      randomSeed: 42,
      skybox: SkyboxType.None,
      sunIntensity: 0,
      environmentIntensity: 0,
      gi: { enabled: false, bouncesDepth: 2 },
      rayBudget: { enabled: true, scaling: 'per-pixel', perPixel: 1 },
      gBuffer: {
        samples: 1,
        layers: 1,
        neighborSamples: 1,
        graceSamples: 1,
        policy: SampleRetention.ReplaceOldest,
      },
      camera: { jitterStrength: 0, far: 50 },
      reprojection: {
        secondaryPlanes: true,
        secondaryViews: false,
        secondaryDepthResolution: 8,
      },
      reconstructionOptions: {
        storeJacobian: derivatives,
        storeHessian: derivatives,
        cacheFill: false,
        uvGradientFill: false,
        stochasticGather: false,
        emaEnabled: false,
        fillHoles: false,
      },
    });
    state.setRuntime('position', [0, 0, 3]);
    const renderer = await createRenderer(canvas, state),
      errors: string[] = [];
    renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
      errors.push(e.error.message)
    );
    try {
      const planes = [-2, 2].map((y) => {
        const points = [
          [-50, y, 2],
          [50, y, 2],
          [50, y, -20],
          [-50, y, -20],
        ];
        if (y > 0) points.reverse();
        const model = wall(points);
        model.normals = [vec3.fromValues(0, y > 0 ? -1 : 1, 0)];
        for (const face of model.faces) face.materialIdx = 0;
        return model;
      });
      await renderer.loadScene({
        name: 'Grazing emissive planes',
        models: planes,
        materials: [
          {
            name: 'White emitter',
            color: vec3.create(),
            emission: vec3.fromValues(1, 1, 1),
            doubleSided: true,
          },
        ],
      });
      for (let f = 0; f < 8; f++) await renderer.renderFrame(f);
      // Fresh observations must not conceal holes in retained storage.
      state.setSettings({ rayBudget: { perPixel: 0 } });
      await renderer.renderFrame(9);
      const image = await renderer.captureLinear();
      let eligible = 0,
        missing = 0;
      for (let y = 0; y < 64; y++)
        for (let x = 0; x < 96; x++) {
          const v = Math.abs((((2 * (y + 0.5)) / 64 - 1) * 64) / 96);
          if (v < 2 / 23 + 0.005) continue;
          eligible++;
          const at = (y * 96 + x) * 4;
          if (image.pixels[at + 3] === 0) missing++;
          else
            for (let c = 0; c < 3; c++)
              expect(image.pixels[at + c]).toBeCloseTo(1, 5);
        }
      expect(eligible).toBeGreaterThan(4000);
      expect(missing).toBe(0);
      expect(errors).toEqual([]);
      expect(state.runtime.error).toBe('');
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  120000
);
