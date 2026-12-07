import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { NormalsType, SampleRetention, SkyboxType } from '../src/store';
import { CacheResolution } from '../src/multiview/types';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it('keeps stationary Keep-first coverage while progressive GI learns from offscreen auxiliary nodes', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:4px;height:4px';
  document.body.append(canvas);
  const state = createTestState();
  const views = structuredClone(
    state.store.multiview.views.map((v) => ({
      ...v,
      resolution: { ...v.resolution },
    }))
  );
  views.forEach((v) => {
    v.enabled = true;
    v.resolutionMode = CacheResolution.Absolute;
    v.resolution = { u: 4, v: 4, w: 8 };
    v.layers = 2;
  });
  state.setSettings({
    skybox: SkyboxType.None,
    normalsType: NormalsType.Flat,
    randomSeed: 391,
    camera: { jitterStrength: 1, far: 20 },
    gBuffer: {
      layers: 2,
      samples: 1,
      neighborSamples: 1,
      graceSamples: 1,
      policy: SampleRetention.KeepFirst,
    },
    reprojection: {
      secondaryPlanes: true,
      secondaryViews: true,
      secondaryDepthResolution: 8,
    },
    multiview: { views },
    gi: {
      enabled: true,
      progressive: true,
      bouncesDepth: 1,
      walkDepth: 1,
      cacheSize: 0,
      referencesPerPath: 1,
    },
  });
  const front = wall([
    [-4, -4, -2],
    [4, -4, -2],
    [4, 4, -2],
    [-4, 4, -2],
  ]);
  front.faces.forEach((f) => (f.materialIdx = 0));
  const side = wall([
    [3, -4, -2],
    [3, -4, 4],
    [3, 4, 4],
    [3, 4, -2],
  ]);
  side.faces.forEach((f) => (f.materialIdx = 1));
  const renderer = await createRenderer(canvas, state);
  const key = (s: {
    position: number[];
    object: number;
    face: number;
    side: number;
    birth: number;
  }) => JSON.stringify([s.position, s.object, s.face, s.side, s.birth]);
  let previous = new Map<string, number>();
  let previousCoverage = new Float32Array(16);
  let cacheHits = 0;
  try {
    await renderer.loadScene({
      name: 'Offscreen red light bounce',
      models: [front, side],
      materials: [
        {
          name: 'Receiver',
          color: vec3.fromValues(0.8, 0.8, 0.8),
          emission: vec3.create(),
        },
        {
          name: 'Red wall',
          color: vec3.fromValues(0.8, 0.1, 0.1),
          emission: vec3.create(),
        },
      ],
      lights: [
        {
          type: 'directional',
          color: [1, 1, 1],
          intensity: Math.PI,
          position: [0, 0, 0],
          direction: [1, 0, 0],
        },
      ],
    });
    for (let frame = 0; frame < 96; frame++) {
      await renderer.renderFrame(frame);
      expect(state.runtime.error).toBe('');
      const metrics = (await renderer.inspectGI())!;
      cacheHits += metrics.radianceCacheHits;
      expect(metrics.invalidUpdates).toBe(0);
      const image = await renderer.captureLinear();
      for (let p = 0; p < 16; p++) {
        expect(image.pixels[p * 4 + 3]).toBeGreaterThanOrEqual(
          previousCoverage[p]
        );
        previousCoverage[p] = image.pixels[p * 4 + 3];
      }
      if (frame % 8 === 0) {
        const all = (await renderer.inspectSecondary()).map((s) => ({
          key: key(s),
          updates: s.gi!.updates,
        }));
        for (let y = 0; y < 4; y++)
          for (let x = 0; x < 4; x++)
            for (const s of (await renderer.inspectSamples(x, y)).samples)
              all.push({
                key: JSON.stringify([
                  s.position,
                  s.objectIdx,
                  s.faceIdx,
                  s.frontFace,
                  s.birth,
                ]),
                updates: s.gi!.updates,
              });
        const next = new Map(all.map((s) => [s.key, s.updates] as const));
        for (const [k, n] of previous) {
          expect(next.has(k), 'stationary point was evicted').toBe(true);
          expect(next.get(k)!).toBeGreaterThanOrEqual(n);
        }
        previous = next;
      }
    }
    expect(cacheHits).toBeGreaterThan(0);
    const image = await renderer.captureLinear();
    let red = 0,
      green = 0;
    for (let p = 0; p < 16; p++) {
      const n = image.pixels[p * 4 + 3];
      if (n) {
        red += image.pixels[p * 4] / n;
        green += image.pixels[p * 4 + 1] / n;
      }
    }
    expect(red / 16).toBeGreaterThan(0.01);
    expect(red).toBeGreaterThan(green * 2);
    state.setSettings({ gi: { paused: true } });
    const frozen = Array.from((await renderer.captureLinear()).pixels);
    for (let i = 0; i < 3; i++) await renderer.renderFrame(100 + i);
    expect(Array.from((await renderer.captureLinear()).pixels)).toEqual(frozen);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 240000);
