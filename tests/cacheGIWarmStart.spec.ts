import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';
import { SampleRetention, SkyboxType } from '../src/store';

it('initializes new migrated GI points with one prior step and preserves independent initialization when disabled', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    randomSeed: 42,
    skybox: SkyboxType.None,
    camera: { jitterStrength: 1, far: 20 },
    gBuffer: {
      layers: 1,
      samples: 1,
      neighborSamples: 0,
      graceSamples: 0,
      policy: SampleRetention.KeepFirst,
    },
    reprojection: {
      secondaryPlanes: true,
      secondaryViews: false,
      secondaryDepthResolution: 16,
    },
    gi: {
      enabled: true,
      progressive: true,
      walkDepth: 1,
      cacheSize: 0,
      referencesPerPath: 1,
      bouncesDepth: 1,
    },
  });
  const receiver = wall([
    [-4, -4, -2],
    [4, -4, -2],
    [4, 4, -2],
    [-4, 4, -2],
  ]);
  receiver.faces.forEach((f) => (f.materialIdx = 0));
  const renderer = await createRenderer(canvas, state);
  try {
    await renderer.loadScene({
      name: 'GI initialization after translation',
      models: [receiver],
      materials: [
        {
          name: 'Constant field',
          color: vec3.create(),
          emission: vec3.fromValues(1, 2, 3),
        },
      ],
    });
    for (const warmStart of [false, true]) {
      state.setSettings({ gi: { warmStart } });
      state.setCamera([0, 0, 0]);
      for (let i = 0; i < 16; i++) await renderer.renderFrame(i);
      state.setRuntime('position', [0.125, 0, 0]);
      state.cameraMoved();
      await renderer.renderFrame(17);
      expect(state.runtime.error).toBe('');
      const records = (
        await Promise.all(
          Array.from({ length: 64 }, (_, p) =>
            renderer.inspectSamples(p % 8, Math.floor(p / 8))
          )
        )
      )
        .flatMap((r) => r.samples)
        .filter((s) => s.birth === state.runtime.counter);
      expect(
        records.length,
        'translation must create new observation points'
      ).toBeGreaterThan(0);
      if (warmStart) {
        expect(records.some((s) => s.gi?.updates === 2)).toBe(true);
        expect(
          records.every((s) => s.gi!.updates <= 2),
          'do not copy a neighbor update count'
        ).toBe(true);
      } else expect(records.every((s) => s.gi?.updates === 1)).toBe(true);
      for (const record of records)
        expect(record.contribution).toEqual([1, 2, 3]);
    }
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 240000);
