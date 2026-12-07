import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { NormalsType, SampleRetention, SkyboxType } from '../src/store';
import { CacheResolution } from '../src/multiview/types';
import { createTestState } from './support/appState';
import { sampleKey } from './support/sampleKey';
import { wall } from './support/secondaryScene';

it('preserves emitter radiance when publishing BRDF path hits and refining progressive GI', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:4px;height:4px';
  document.body.append(canvas);
  const state = createTestState();
  const views = JSON.parse(
    JSON.stringify(state.store.multiview.views)
  ) as typeof state.store.multiview.views;
  views.forEach((v, i) => {
    v.enabled = i < 2;
    v.resolutionMode = CacheResolution.Absolute;
    v.resolution = { u: 4, v: 4, w: 8 };
    v.layers = 1;
  });
  state.setSettings({
    skybox: SkyboxType.None,
    normalsType: NormalsType.Flat,
    randomSeed: 42,
    camera: { jitterStrength: 0, near: 0.01, far: 20 },
    gBuffer: {
      layers: 1,
      samples: 2,
      neighborSamples: 0,
      graceSamples: 1,
      policy: SampleRetention.KeepFirst,
    },
    reprojection: { secondaryViews: true, secondaryPlanes: false },
    multiview: { views },
    gi: {
      enabled: true,
      progressive: false,
      bouncesDepth: 2,
      walkDepth: 1,
      cacheSize: 0,
      layerProbability: 1,
      referencesPerPath: 0,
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
  async function population() {
    const auxiliary = await renderer.inspectSecondary();
    const keys = new Map(
      auxiliary.map(
        (s) =>
          [
            JSON.stringify([s.position, s.object, s.face, s.side, s.birth]),
            s.gi?.updates ?? 0,
          ] as const
      )
    );
    for (let y = 0; y < 4; y++)
      for (let x = 0; x < 4; x++) {
        for (const s of (await renderer.inspectSamples(x, y)).samples)
          keys.set(sampleKey(s), s.gi?.updates ?? 0);
      }
    return keys;
  }
  let previous = new Map<string, number>();
  async function stable() {
    const next = await population();
    for (const [key, updates] of previous) {
      expect(next.has(key), 'Keep first lost stationary record ' + key).toBe(
        true
      );
      expect(next.get(key)!).toBeGreaterThanOrEqual(updates);
    }
    previous = next;
  }
  try {
    await renderer.loadScene({
      name: 'Independent cached GI references',
      models: [front, back],
      materials: [
        {
          name: 'Receiver',
          color: vec3.fromValues(0.5, 0.5, 0.5),
          emission: vec3.create(),
        },
        {
          name: 'Rear emitter',
          color: vec3.fromValues(0.5, 0.5, 0.5),
          emission: vec3.fromValues(1, 2, 3),
        },
      ],
    });
    for (let i = 0; i < 8; i++) {
      await renderer.renderFrame(i);
      expect(state.runtime.error).toBe('');
      const metrics = (await renderer.inspectGI())!;
      await stable();
      expect(metrics.invalidUpdates).toBe(0);
      expect(
        Array.from((await renderer.captureLinear()).pixels).every(
          Number.isFinite
        )
      ).toBe(true);
    }

    const rear = await renderer.inspectSecondary();
    expect(rear.some((s) => s.view === 1 && s.gi && s.gi.updates > 0)).toBe(
      true
    );
    const emitted = async (requirePopulation = true) => {
      const points = (await renderer.inspectSecondary()).filter(
        (s) => s.object === 1
      );
      if (requirePopulation) expect(points.length).toBeGreaterThan(0);
      for (const point of points)
        for (let c = 0; c < 3; c++)
          expect(
            point.radiance[c],
            'cached point omitted its own emission'
          ).toBeGreaterThanOrEqual(c + 1 - 1e-5);
    };
    await emitted();
    state.setSettings({
      gi: { progressive: true, bouncesDepth: 1, referencesPerPath: 1 },
    });
    previous.clear();
    let hits = 0;
    for (let i = 0; i < 20; i++) {
      await renderer.renderFrame(10 + i);
      expect(state.runtime.error).toBe('');
      hits += (await renderer.inspectGI())!.radianceCacheHits;
      await stable();
      await emitted(false);
    }
    await emitted();
    expect(hits).toBeGreaterThan(0);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 180000);
