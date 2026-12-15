import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import {
  BlitView,
  SampleRetention,
  SkyboxType,
  Tonemapping,
} from '../src/store';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it('displays one image while inspecting a hidden, scaled cache cell directly', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:16px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    skybox: SkyboxType.None,
    tonemapping: Tonemapping.None,
    exposure: 1,
    randomSeed: 42,
    camera: { near: 0.01, far: 20, jitterStrength: 0 },
    gBuffer: {
      layers: 3,
      samples: 1,
      neighborSamples: 0,
      graceSamples: 0,
      policy: SampleRetention.KeepFirst,
    },
    reprojection: {
      secondaryPlanes: true,
      secondaryViews: false,
      secondaryDepthResolution: 16,
      layerResolutionScale: 0.5,
    },
    rayBudget: {
      enabled: true,
      unit: 'samples',
      scaling: 'fixed',
      fixed: 2048,
    },
    gi: { enabled: false, bouncesDepth: 1 },
    bloom: { enabled: false },
    motionBlur: { enabled: false },
  });
  const renderer = await createRenderer(canvas, state);
  try {
    const models = [-2, -4].map((z, i) => {
      const m = wall([
        [-8, -8, z],
        [8, -8, z],
        [8, 8, z],
        [-8, 8, z],
      ]);
      m.faces.forEach((face) => (face.materialIdx = i));
      return m;
    });
    await renderer.loadScene({
      name: 'Cache inspector',
      models,
      materials: [
        {
          name: 'Front',
          color: vec3.create(),
          emission: vec3.fromValues(1, 0, 0),
        },
        {
          name: 'Rear',
          color: vec3.create(),
          emission: vec3.fromValues(0, 1, 0),
        },
      ],
    });
    state.setCamera([0, 0, 0], [0, 0, 0, 1]);
    for (let frame = 0; frame < 5; frame++) await renderer.renderFrame(frame);
    const front = await renderer.captureLinear();
    expect(front.pixels[0]).toBeCloseTo(1);
    expect(front.pixels[1]).toBe(0);
    await expect(renderer.captureLinear(1)).rejects.toThrow(
      'Invalid capture depth layer'
    );
    const revision = state.runtime.historyRevision;
    // Inspect occupancy independently of radiance. A directional sample on
    // this unlit emitter stores its emission in the separate direct field.
    state.setSettings({
      blitView: BlitView.HistorySamples,
      depthLayer: 1,
      rayBudget: { fixed: 0 },
    });
    const rear = await renderer.renderFrame(5, true);
    if (!rear) throw Error('Missing cache capture');
    const pixel =
      rear.pixels.findIndex((v, i) => i % 4 === 1 && v === 255) >> 2;
    expect(pixel).toBeGreaterThanOrEqual(0);
    const cell = await renderer.inspectSamples(
      pixel % 16,
      Math.floor(pixel / 16),
      1
    );
    expect(cell.samples[0].directionDirect).toEqual([0, 1, 0]);
    expect(cell.samples[0].contribution).toEqual([0, 0, 0]);
    const retained = await renderer.captureLinear();
    expect(retained.pixels.some((v, i) => i % 4 === 1 && v !== 0)).toBe(false);
    state.setSettings({ blitView: BlitView.CacheLayer, depthLayer: 2 });
    const empty = await renderer.renderFrame(6, true);
    if (!empty) throw Error('Missing empty layer capture');
    expect(empty.pixels.some((v, i) => i % 4 !== 3 && v !== 0)).toBe(false);
    expect(state.runtime.historyRevision).toBe(revision);
    expect(state.runtime.error).toBe('');
  } finally {
    await renderer.dispose();
    canvas.remove();
  }
}, 240000);
