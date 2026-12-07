import { expect, it } from 'vitest';
import { quat, vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { NormalsType, SampleRetention, SkyboxType } from '../src/store';
import { CacheResolution } from '../src/multiview/types';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it.each([
  SampleRetention.KeepFirst,
  SampleRetention.ReplaceOldest,
  SampleRetention.UniformReservoir,
])(
  'admits and evolves offscreen GI nodes under retention %i, then migrates paused nodes',
  async (policy) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:8px;height:8px';
    document.body.append(canvas);
    const state = createTestState();
    const views = JSON.parse(
      JSON.stringify(state.store.multiview.views)
    ) as typeof state.store.multiview.views;
    for (const view of views) {
      view.enabled = true;
      view.resolutionMode = CacheResolution.Absolute;
      view.resolution = { u: 8, v: 8, w: 16 };
      view.layers = 2;
    }
    state.setSettings({
      skybox: SkyboxType.None,
      normalsType: NormalsType.Flat,
      randomSeed: 42,
      camera: { jitterStrength: 0, near: 0.01, far: 20 },
      gBuffer: {
        layers: 2,
        samples: 2,
        neighborSamples: 1,
        graceSamples: 1,
        policy,
      },
      reprojection: {
        secondaryViews: true,
        secondaryPlanes: true,
        secondaryDepthResolution: 16,
      },
      multiview: { views },
      gi: {
        enabled: true,
        progressive: true,
        bouncesDepth: 1,
        walkDepth: 2,
        cacheSize: 2,
      },
    });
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
    renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
      errors.push(e.error.message)
    );
    try {
      await renderer.loadScene({
        name: 'GI on both sides of the camera',
        models: [front, back],
        materials: [
          {
            name: 'Receiver',
            color: vec3.fromValues(0.5, 0.5, 0.5),
            emission: vec3.create(),
          },
          {
            name: 'Rear surface',
            color: vec3.fromValues(0.5, 0.5, 0.5),
            emission: vec3.fromValues(1, 2, 3),
          },
        ],
      });
      for (let i = 0; i < 8; i++) {
        await renderer.renderFrame(i);
        expect(state.runtime.error).toBe('');
        expect(errors).toEqual([]);
      }
      const samples = await renderer.inspectSecondary();
      expect(samples.some((s) => s.view > 0 && s.gi && !s.gi.primary)).toBe(
        true
      );
      expect(samples.some((s) => s.gi && s.gi.updates > 0)).toBe(true);
      const metrics = await renderer.inspectGI();
      expect(metrics!.referencePaths).toBeGreaterThan(0);
      expect(metrics!.invalidUpdates).toBe(0);
      expect(samples.every((s) => s.radiance.every(Number.isFinite))).toBe(
        true
      );
      state.setSettings({ gi: { paused: true }, pixelRenderProbability: 0 });
      const frozen = await renderer.inspectSamples(4, 4);
      await renderer.renderFrame(10);
      expect(
        (await renderer.inspectSamples(4, 4)).samples.map((s) => s.gi?.updates)
      ).toEqual(frozen.samples.map((s) => s.gi?.updates));
      state.setRuntime('orientation', quat.fromValues(0, 1, 0, 0));
      state.cameraMoved();
      await renderer.renderFrame(11);
      expect(state.runtime.error).toBe('');
      expect(errors).toEqual([]);
      const after = await renderer.inspectSecondary();
      const prior = new Map<string, number | undefined>(
        samples.map(
          (s) =>
            [
              s.object +
                '/' +
                s.face +
                '/' +
                s.side +
                '/' +
                s.position.join(','),
              s.gi?.updates,
            ] as const
        )
      );
      expect(
        after.some(
          (s) =>
            s.gi &&
            s.gi.updates > 0 &&
            prior.get(
              s.object +
                '/' +
                s.face +
                '/' +
                s.side +
                '/' +
                s.position.join(',')
            ) === s.gi.updates
        )
      ).toBe(true);
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  480000
);
