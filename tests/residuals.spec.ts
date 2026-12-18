import { expect, it } from 'vitest';
import { readResidual, RESIDUAL_BYTES } from '../src/rays/residuals';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import {
  MeshLightSampling,
  ReconstructionFilter,
  NormalsType,
  SampleRetention,
  SkyboxType,
} from '../src/store';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';
import { PATH_BYTES } from '../src/rays/pathCache';

it.each([false, true])(
  'corrects graph and image with independent references (sparse %s)',
  async (sparse) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:8px;height:8px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      meshLightSampling: sparse
        ? MeshLightSampling.Resampled
        : MeshLightSampling.Area,
      pathCache: { percent: 50, capacity: 251 },
      residuals: {
        graphPercent: 100,
        reuse: true,
        imagePercent: sparse ? 25 : 100,
        bounces: 2,
      },
      reconstruction: ReconstructionFilter.GradientDomain,
      skybox: SkyboxType.None,
      normalsType: NormalsType.Flat,
      randomSeed: 42,
      rayBudget: {
        enabled: true,
        unit: 'samples',
        scaling: 'fixed',
        fixed: 512,
        perPixel: 1,
      },
      camera: { jitterStrength: 0, near: 0.01, far: 20 },
      gBuffer: {
        layers: 2,
        samples: 2,
        neighborSamples: 1,
        graceSamples: 1,
        policy: SampleRetention.KeepFirst,
      },
      reprojection: {
        layerResolutionScale: 1,
        secondaryViews: true,
        secondaryPlanes: true,
        secondaryDepthResolution: 16,
      },

      gi: {
        enabled: sparse,
        bouncesDepth: 2,
      },
      reconstructionOptions: { storeJacobian: false, storeHessian: false },
    });
    // This fixture puts one surface on each side of the camera. The app's
    // Overview preset starts outside both planes, so pin the intended pose.
    state.setCamera([0, 0, 0], [0, 0, 0, 1]);
    const front = wall([
      [-4, -4, -2],
      [4, -4, -2],
      [4, 4, -2],
      [-4, 4, -2],
    ]);
    front.faces.forEach((f) => (f.materialIdx = 0));
    const back = wall([
      [-4, -4, 1],
      [-4, 4, 1],
      [4, 4, 1],
      [4, -4, 1],
    ]);
    back.faces.forEach((f) => (f.materialIdx = 1));

    const renderer = await createRenderer(canvas, state);
    const errors: string[] = [];
    const gpu = renderer.debugGPU!;
    gpu.device.addEventListener('uncapturederror', (e) => {
      if (!errors.length) console.error(e.error.message);
      errors.push(e.error.message);
    });
    try {
      await renderer.loadScene({
        name: 'Residual test',
        models: [front, back],
        materials: [
          {
            name: 'Receiver',
            color: vec3.fromValues(0.5, 0.5, 0.5),
            emission: vec3.fromValues(0.2, 0.3, 0.4),
          },
          {
            name: 'Emitter',
            color: vec3.fromValues(0.5, 0.5, 0.5),
            emission: vec3.fromValues(1, 2, 3),
          },
        ],
      });
      for (let i = 0; i < 8; i++) {
        await renderer.renderFrame(i);
        await gpu.device.queue.onSubmittedWorkDone();
        expect(errors).toEqual([]);
        expect(state.runtime.error).toBe('');
      }
      const image = await renderer.readBuffer('Image residual statistics');
      const pixel = readResidual(image, 0);
      expect(pixel.count).toBe(8);
      if (sparse) {
        const rows = Array.from(
          { length: image.byteLength / RESIDUAL_BYTES },
          (_, i) => readResidual(image, i)
        );
        expect(
          rows.every((r) => r.count === 8 && r.corrected.every(Number.isFinite))
        ).toBe(true);
        const probes = rows.reduce((sum, r) => sum + r.probes, 0);
        expect(probes).toBeGreaterThan(0);
        expect(probes).toBeLessThan(8 * rows.length);
        expect(rows.some((r) => r.variance.some((x) => x > 0))).toBe(true);
        expect(
          rows.every((r) => r.probability >= 0.125 && r.probability <= 0.25)
        ).toBe(true);
      } else {
        expect(pixel.probes).toBe(8);
        expect(pixel.corrected.every(Number.isFinite)).toBe(true);
        expect(pixel.corrected[0]).toBeGreaterThanOrEqual(0.199);
      }
      const proposals = new Float32Array(
        await renderer.readBuffer('Residual proposal reservoirs')
      );
      expect(proposals.some((v, k) => k % 7 === 3 && v > 1)).toBe(true);
      const graph = await renderer.readBuffer('Graph residual statistics');
      const cap = new Uint32Array(
        await renderer.readBuffer('Stable cache point pool', 0, 16)
      )[2];
      const paths = new Uint32Array(
        await renderer.readBuffer('Path connections')
      );
      let patches = 0,
        live = 0;
      for (let i = 0; i < cap; i++) if (readResidual(graph, i).count) patches++;
      expect(patches).toBeGreaterThan(0);
      for (let i = 0; i < 251; i++)
        if (
          paths[(i * PATH_BYTES) / 4 + 7] &&
          readResidual(graph, cap + i).count
        )
          live++;
      expect(live).toBeGreaterThan(0);
      expect(graph.byteLength).toBe((cap + 251 + 2 * 125) * RESIDUAL_BYTES);
      state.setRuntime('position', [0.2, 0, 0]);
      state.cameraMoved();
      await renderer.renderFrame(8);
      expect(
        readResidual(await renderer.readBuffer('Image residual statistics'), 0)
          .count
      ).toBe(1);
      state.setSettings({ residuals: { imagePercent: 0, graphPercent: 0 } });
      expect(
        [...gpu.resources].some((r) => r.label?.includes('residual statistics'))
      ).toBe(false);
      expect(errors).toEqual([]);
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  240000
);
