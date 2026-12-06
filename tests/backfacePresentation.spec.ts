import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { SampleRetention, Tonemapping } from '../src/store';
import { createTestState } from './support/appState';
import { cube, wall } from './support/secondaryScene';

it.each([false, true])(
  'reveals the front surface behind a culled back without removing cached peels (rescue: %s)',
  async (rescue) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:16px;height:16px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      camera: { jitterStrength: 0, near: 0.01, far: 50 },
      gBuffer: { layers: 3, samples: 1, policy: SampleRetention.KeepFirst },
      reprojection: { secondaryPlanes: rescue, secondaryDepthResolution: 32 },
      gi: { enabled: false, bouncesDepth: 1 },
      tonemapping: Tonemapping.None,
      exposure: 1,
      bloom: { enabled: false },
      motionBlur: { enabled: false },
    });
    const renderer = await createRenderer(canvas, state);
    let time = 0;
    const pixel = async () => {
      const frame = await renderer.renderFrame(time++, true);
      expect(state.runtime.error).toBe('');
      if (!frame) throw Error('Missing display capture');
      const i = (8 + 8 * frame.width) * 4;
      return Array.from(frame.pixels.slice(i, i + 4));
    };
    try {
      const scene = {
        name: 'Backface presentation',
        models: [
          cube(),
          wall([
            [-8, -8, -2],
            [8, -8, -2],
            [8, 8, -2],
            [-8, 8, -2],
          ]),
        ],
        materials: [
          {
            name: 'Cube',
            color: vec3.create(),
            emission: vec3.fromValues(0, 1, 0),
          },
          {
            name: 'Wall',
            color: vec3.create(),
            emission: vec3.fromValues(1, 0, 0),
          },
        ],
      };
      await renderer.loadScene(scene);
      state.setCamera([0, 0, 5], [0, 0, 0, 1]);
      expect(await pixel()).toEqual([0, 255, 0, 255]);
      state.setSettings({ pixelRenderProbability: 0, depthLayer: 1 });
      expect(await pixel()).toEqual([255, 0, 0, 255]);
      // Culling affects the displayed image, not the surface's radiance cache.
      const rear = await renderer.captureLinear(1),
        i = (8 + 8 * 16) * 4;
      expect(rear.pixels[i + 1]).toBeCloseTo(1, 5);
      expect(rear.pixels[i + 3]).toBeGreaterThan(0);
      state.setSettings({ reconstructionOptions: { fillHoles: true } });
      expect(await pixel()).toEqual([255, 0, 0, 255]);
      state.setRuntime('position', vec3.fromValues(0.04, 0, 5));
      state.cameraMoved();
      expect(await pixel()).toEqual([255, 0, 0, 255]);
      state.setSettings({ depthLayer: 2 });
      expect(await pixel()).toEqual([255, 0, 0, 255]);
      // Explicitly double-sided materials remain visible on an exit peel.
      await renderer.loadScene({
        ...scene,
        materials: scene.materials.map((m) => ({ ...m, doubleSided: true })),
      });
      state.setSettings({ pixelRenderProbability: 1, depthLayer: 1 });
      expect(await pixel()).toEqual([0, 255, 0, 255]);

      // The ordinary image must also look through a back-facing foreground
      // sheet at geometric layer zero, including more than one consecutive back.
      const back = (z: number) => {
        const model = wall([
          [-8, -8, z],
          [-8, 8, z],
          [8, 8, z],
          [8, -8, z],
        ]);
        for (const face of model.faces) face.materialIdx = 0;
        return model;
      };
      await renderer.loadScene({
        name: 'Back-facing foreground sheets',
        models: [back(1), back(0), scene.models[1]],
        materials: scene.materials,
      });
      state.setSettings({
        depthLayer: 0,
        reconstructionOptions: { fillHoles: false },
      });
      state.setCamera([0, 0, 5], [0, 0, 0, 1]);
      expect(await pixel()).toEqual([255, 0, 0, 255]);
      const frontCache = await renderer.captureLinear(0);
      expect(frontCache.pixels[i + 1]).toBeCloseTo(1, 5);
      expect(frontCache.pixels[i + 3]).toBeGreaterThan(0);
      state.setSettings({
        pixelRenderProbability: 0,
        reconstructionOptions: { fillHoles: true },
      });
      expect(await pixel()).toEqual([255, 0, 0, 255]);
      state.setRuntime('position', vec3.fromValues(0.04, 0, 5));
      state.cameraMoved();
      expect(await pixel()).toEqual([255, 0, 0, 255]);
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  120000
);
