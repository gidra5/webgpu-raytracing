import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { SampleRetention, ShadingModel, SkyboxType } from '../src/store';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it('keeps the sky radiance when a saved glass chain resumes into a miss', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:4px;height:4px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    shadingModel: ShadingModel.MetallicRoughness,
    directionalSamples: true,
    skybox: SkyboxType.Plain,
    sunIntensity: 0,
    environmentIntensity: 1,
    randomSeed: 42,
    camera: { jitterStrength: 0 },
    gi: { enabled: false, bouncesDepth: 2 },
    rayBudget: { enabled: true, scaling: 'per-pixel', perPixel: 4 },
    reprojection: {
      secondaryPlanes: true,
      secondaryViews: true,
      secondaryDepthResolution: 8,
    },
    gBuffer: {
      samples: 2,
      neighborSamples: 1,
      graceSamples: 1,
      layers: 3,
      policy: SampleRetention.KeepFirst,
    },
    reconstructionOptions: {
      emaEnabled: false,
      fillHoles: false,
      storeJacobian: false,
      storeHessian: false,
      cacheFill: false,
      uvGradientFill: false,
    },
  });
  const renderer = await createRenderer(canvas, state),
    errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    const models = [-1, -2].map((z) => {
      const model = wall([
        [-20, -20, z],
        [20, -20, z],
        [20, 20, z],
        [-20, 20, z],
      ]);
      model.normals = [vec3.fromValues(0, 0, 1)];
      model.faces.forEach((f) => (f.materialIdx = 0));
      return model;
    });
    await renderer.loadScene({
      name: 'Glass chain into plain sky',
      models,
      materials: [
        {
          name: 'Clear',
          color: vec3.fromValues(1, 1, 1),
          emission: vec3.create(),
          metallic: 0,
          roughness: 0,
          transmission: 1,
          ior: 1,
          doubleSided: true,
        },
      ],
    });
    state.setCamera([0, 0, 0], [0, 0, 0, 1]);
    for (let frame = 0; frame < 24; frame++) await renderer.renderFrame(frame);
    const image = (await renderer.captureLinear()).pixels;
    for (let p = 0; p < image.length; p += 4) {
      expect(image[p + 3]).toBeGreaterThan(0);
      for (let c = 0; c < 3; c++) expect(image[p + c]).toBeCloseTo(0.2, 3);
    }
    expect(errors).toEqual([]);
    expect(state.runtime.error).toBe('');
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
