import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { wall } from './support/secondaryScene';
import {
  createAppState,
  ProjectionType,
  SampleRetention,
  ShadingModel,
  SkyboxType,
} from '../src/store';

it.each([false, true])(
  'connects diagnostic queries to live geometry maps (secondary views %s)',
  async (views) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:16px;height:16px';
    document.body.append(canvas);
    const state = createAppState();
    state.setSettings({
      resolutionScale: 1,
      debugVisibilityLocal: false,
      shadingModel: ShadingModel.Diffuse,
      directionalSamples: false,
      skybox: SkyboxType.None,
      sunIntensity: 0,
      camera: { projectionType: ProjectionType.Perspective },
      rayBudget: { enabled: true, scaling: 'per-pixel', perPixel: 1 },
      gi: { enabled: false, bouncesDepth: 1 },
      gBuffer: {
        layers: 2,
        samples: 1,
        neighborSamples: 0,
        graceSamples: 0,
        policy: SampleRetention.KeepFirst,
      },
      reprojection: {
        enabled: true,
        secondaryPlanes: true,
        secondaryViews: views,
        secondaryDepthResolution: 8,
        layerResolutionScale: 0.75,
      },
      reconstructionOptions: {
        storeJacobian: false,
        storeHessian: false,
        cacheFill: false,
        uvGradientFill: false,
        emaEnabled: false,
        fillHoles: false,
      },
    });
    const renderer = await createRenderer(canvas, state),
      errors: string[] = [];
    renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
      errors.push(e.error.message)
    );
    try {
      const model = wall([
        [-2, -2, -2],
        [0.2, -2, -2],
        [0.2, 2, -2],
        [-2, 2, -2],
      ]);
      model.faces.forEach((f) => (f.materialIdx = 0));
      await renderer.loadScene({
        name: 'Visibility edge',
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
      await renderer.renderFrame(0);
      expect(
        [...renderer.debugGPU!.resources].filter((r) =>
          r.label.startsWith('Visibility ')
        )
      ).toHaveLength(0);
      const revision = state.runtime.historyRevision;
      state.setSettings({ debugVisibility: true });
      expect(state.runtime.historyRevision).toBe(revision);
      await renderer.renderFrame(1);
      expect(
        state.runtime.visibility.available,
        state.runtime.visibility.reason
      ).toBe(true);
      expect(state.runtime.visibility.boundaryCells).toBeGreaterThan(0);
      const snapshot = await renderer.visibilitySnapshot();
      expect(snapshot.grids.some((g) => g.layer === 1 && g.width === 12)).toBe(
        true
      );
      expect(snapshot.grids.some((g) => g.plane > 0)).toBe(true);
      const result = await renderer.queryVisibility(
        [
          { a: [-0.5, 0.13, 0], b: [-0.5, 0.13, -3], radius: 0.3 },
          { a: [0.6, 0.13, 0], b: [0.6, 0.13, -3], radius: 0.3 },
        ],
        true
      );
      expect(result.map((r) => r.visibility)).toEqual([0, 1]);
      expect(result.map((r) => r.referenceVisibility)).toEqual([0, 1]);
      // Exercise the optional overlay and query-vector render pipelines.
      const image = await renderer.renderFrame(2, true);
      expect(errors).toEqual([]);
      expect(image).toBeDefined();
      if (!image) throw new Error('Expected a captured diagnostic frame');
      expect(
        Array.from({ length: image.pixels.length / 4 }, (_, i) => i * 4).some(
          (i) =>
            image.pixels[i] < 100 &&
            image.pixels[i + 1] > 120 &&
            image.pixels[i + 2] > 150
        )
      ).toBe(true);
      state.setRuntime('position', [0.1, 0, 0]);
      state.cameraMoved();
      await expect(
        renderer.queryVisibility([{ a: [0, 0, 0], b: [0, 0, -3], radius: 0 }])
      ).rejects.toThrow('Render a frame');
      await renderer.renderFrame(3);
      expect(
        state.runtime.visibility.available,
        state.runtime.visibility.reason
      ).toBe(true);
      state.setSettings({ debugVisibilityLocal: true });
      await renderer.renderFrame(4);
      const local = await renderer.visibilitySnapshot();
      expect(local.models).toBeDefined();
      const words = new Uint32Array(local.models!.buffer);
      const grid = local.grids[0];
      const cell = Array.from(
        { length: grid.width * grid.height },
        (_, i) => grid.first + i
      ).find((i) => words[i * 32 + 15] === 1)!;
      expect(cell).toBeDefined();
      const center = Array.from(
        local.models!.slice(cell * 32 + 20, cell * 32 + 23)
      );
      const normal = Array.from(
        local.models!.slice(cell * 32 + 16, cell * 32 + 19)
      );
      const localResult = await renderer.queryVisibility(
        [
          {
            a: center.map((v, k) => v + normal[k] * 0.5) as [
              number,
              number,
              number,
            ],
            b: center.map((v, k) => v - normal[k] * 0.5) as [
              number,
              number,
              number,
            ],
            radius: 0,
            cell: {
              plane: grid.plane,
              layer: grid.layer,
              x: (cell - grid.first) % grid.width,
              y: Math.floor((cell - grid.first) / grid.width),
            },
          },
        ],
        true
      );
      expect(localResult[0].visibility).toBe(0);
      expect(localResult[0].referenceVisibility).toBe(0);
      expect(
        [...renderer.debugGPU!.resources].some(
          (r) => r.label === 'Visibility primary raster models'
        )
      ).toBe(true);
      state.setSettings({ debugVisibility: false });
      await renderer.renderFrame(5);
      expect(state.runtime.visibility.available).toBe(false);
      expect(
        [...renderer.debugGPU!.resources].filter((r) =>
          r.label.startsWith('Visibility ')
        )
      ).toHaveLength(0);
      expect(errors).toEqual([]);
      expect(state.runtime.error).toBe('');
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  240000
);
