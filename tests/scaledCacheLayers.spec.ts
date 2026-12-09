import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { SampleRetention, SkyboxType } from '../src/store';
import { sparseHistoryLayoutFromHeader } from '../src/sparseHistory';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it.each([false, true])(
  'stores scaled cache layers with secondary views %s while presenting full-resolution camera peels',
  async (secondaryViews) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:16px;height:16px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      randomSeed: 42,
      skybox: SkyboxType.None,
      sunIntensity: 0,
      camera: { jitterStrength: 1, far: 20 },
      gBuffer: {
        layers: 4,
        samples: 1,
        neighborSamples: 1,
        graceSamples: 1,
        policy: SampleRetention.KeepFirst,
      },
      gi: { enabled: true, bouncesDepth: 1 },
      reprojection: {
        secondaryViews,
        secondaryPlanes: true,
        secondaryDepthResolution: 16,
        layerResolutionScale: 0.75,
      },
      rayBudget: {
        enabled: true,
        unit: 'samples',
        scaling: 'per-pixel',
        perPixel: 4,
      },
    });
    const renderer = await createRenderer(canvas, state);
    const errors: string[] = [];
    renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
      errors.push(e.error.message)
    );
    try {
      await renderer.loadScene({
        name: 'Scaled parallel cache layers',
        models: [2, 3, 4, 5].map((z) =>
          wall([
            [-12, -12, -z],
            [12, -12, -z],
            [12, 12, -z],
            [-12, 12, -z],
          ])
        ),
        materials: [
          {
            name: 'Emitter',
            color: vec3.create(),
            emission: vec3.fromValues(1, 1, 1),
          },
        ],
      });
      for (let i = 0; i < 20; i++) await renderer.renderFrame(i);
      const header = new Uint32Array(
        await renderer.readBuffer('Sample history 0', 0, 80)
      );
      const layout = sparseHistoryLayoutFromHeader(header)!;
      expect(layout.planes[0].levels.map((l) => [l.width, l.height])).toEqual([
        [16, 16],
        [12, 12],
        [9, 9],
        [7, 7],
      ]);
      expect(layout.cells).toBe(530);
      expect(layout.cells).toBeLessThan(16 * 16 * 4);
      const snapshot = await renderer.cacheSnapshot();
      if (secondaryViews) {
        expect(
          snapshot!.layout.layers
            .filter((l) => l.view === 0 && l.plane === 0)
            .map((l) => [l.width, l.height])
        ).toEqual([
          [16, 16],
          [12, 12],
          [9, 9],
          [7, 7],
        ]);
        expect(
          snapshot!.fragments.some(
            (f) => snapshot!.layout.layers[f.dataset].layer > 0
          )
        ).toBe(true);
      }
      const image = await renderer.captureLinear();
      expect([image.width, image.height]).toEqual([16, 16]);
      expect(image.pixels.every(Number.isFinite)).toBe(true);
      const filled = Array.from(
        { length: 256 },
        (_, p) => image.pixels[p * 4 + 3] > 0
      ).filter(Boolean).length;
      expect(filled).toBe(256);
      // Growing job storage rebuilds scratch without moving the camera. Packed
      // own/neighbor/grace groups must be recovered before stationary copying.
      state.setSettings({ rayBudget: { perPixel: 8 } });
      await renderer.renderFrame(21);
      await renderer.renderFrame(22);
      const auxiliary = sparseHistoryLayoutFromHeader(
        new Uint32Array(await renderer.readBuffer('Secondary samples 0'))
      )!;
      const countCells = layout.cells + auxiliary.cells;
      const packedCounts = new Uint32Array(
        await renderer.readBuffer(
          'Cell admission and presentation scratch',
          (4 + 16 * 16 * 4) * 4,
          countCells * 2 * 4
        )
      );
      for (const packed of packedCounts) {
        expect(packed & 255).toBeLessThanOrEqual(1);
        expect((packed >>> 8) & 255).toBeLessThanOrEqual(1);
        expect((packed >>> 16) & 255).toBeLessThanOrEqual(1);
      }
      // Exclude all fresh-frame contributions: retained samples alone must
      // remain visible for several stationary frames with no lighting jobs.
      state.setSettings({ rayBudget: { perPixel: 0 } });
      await renderer.renderFrame(23);
      const frozen = await renderer.captureLinear();
      const frozenCounts = Array.from(
        { length: 256 },
        (_, p) => frozen.pixels[p * 4 + 3]
      );
      expect(frozenCounts.every((n) => n > 0)).toBe(true);
      for (let frame = 24; frame < 27; frame++) {
        await renderer.renderFrame(frame);
        const retained = await renderer.captureLinear();
        expect(
          Array.from({ length: 256 }, (_, p) => retained.pixels[p * 4 + 3])
        ).toEqual(frozenCounts);
      }
      state.setRuntime('position', vec3.fromValues(0.05, 0, 0));
      state.cameraMoved();
      await renderer.renderFrame(27);
      await renderer.debugGPU!.device.queue.onSubmittedWorkDone();
      const presented = await renderer.captureLinear();
      expect(presented.pixels.every(Number.isFinite)).toBe(true);
      expect(
        (await renderer.inspectSamples(8, 8, 0)).samples.length
      ).toBeGreaterThan(0);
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
