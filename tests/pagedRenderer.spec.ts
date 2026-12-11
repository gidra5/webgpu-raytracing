import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { setPointPoolPageBytes } from '../src/pointPool';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';
import { ShadingModel, SkyboxType } from '../src/store';

it.each([false, true])(
  'uses paged records and frame metadata in the complete renderer (GI=%s)',
  async (gi) => {
    setPointPoolPageBytes(32768);
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:4px;height:4px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      randomSeed: 42,
      shadingModel: gi ? ShadingModel.Diffuse : ShadingModel.MetallicRoughness,
      directionalSamples: !gi,
      skybox: SkyboxType.None,
      sunIntensity: 0,
      gi: { enabled: gi, bouncesDepth: 2 },
      gBuffer: { layers: 1, samples: 1, neighborSamples: 0, graceSamples: 0 },
      rayBudget: { enabled: true, scaling: 'per-pixel', perPixel: 4 },
      reprojection: {
        secondaryPlanes: true,
        secondaryViews: true,
        secondaryDepthResolution: 8,
      },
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
      errors: string[] = [];
    renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
      errors.push(e.error.message)
    );
    try {
      const model = wall([
        [-20, -20, -2],
        [20, -20, -2],
        [20, 20, -2],
        [-20, 20, -2],
      ]);
      model.normals = [vec3.fromValues(0, 0, 1)];
      model.faces.forEach((f) => (f.materialIdx = 0));
      await renderer.loadScene({
        name: 'Paged emitter',
        models: [model],
        materials: [
          {
            name: 'Emitter',
            color: vec3.create(),
            emission: vec3.fromValues(1, 2, 3),
          },
        ],
      });
      state.setCamera([0, 0, 0], [0, 0, 0, 1]);
      for (let i = 0; i < 4; i++) await renderer.renderFrame(i);
      expect(
        [...renderer.debugGPU!.resources].some(
          (r) =>
            r.label ===
            (gi
              ? 'Stable cache point pool page 2'
              : 'Stable cache optical pool')
        )
      ).toBe(true);
      const image = (await renderer.captureLinear()).pixels;
      for (let i = 0; i < image.length; i += 4) {
        expect(Array.from(image.slice(i, i + 3))).toEqual([1, 2, 3]);
        expect(image[i + 3]).toBeGreaterThan(0);
      }
      const sample = await renderer.inspectSamples(2, 2);
      expect(sample.samples.length).toBeGreaterThan(0);
      expect(errors).toEqual([]);
      expect(state.runtime.error).toBe('');
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
      setPointPoolPageBytes();
    }
  },
  // Cold optical/overflow variants compile several large retention shaders.
  600000
);
