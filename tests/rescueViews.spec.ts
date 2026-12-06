import { expect, it } from 'vitest';
import { vec3, quat } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { createTestState } from './support/appState';
import { cube } from './support/secondaryScene';
import { CacheResolution } from '../src/multiview/types';
import { rescueViewLayout } from '../src/cacheViews';
import { usesSixViewRescue } from '../src/store';
import { secondaryCacheActive } from '../src/secondaryCache';
import { multiviewActive } from '../src/multiview/resources';

it('resolves a forward-preserving rescue layout without deep/per-plane customization', () => {
  const state = createTestState();
  try {
    state.setSettings({
      gBuffer: { layers: 3 },
      reprojection: { secondaryPlanes: true, secondaryDepthResolution: 32 },
      multiview: { enabled: true, depthResolution: 32 },
    });
    const r = rescueViewLayout(state.store, 80, 48);
    expect(r.planes).toHaveLength(29);
    expect(r.planes[0]).toMatchObject({
      view: 0,
      kind: 1,
      width: 80,
      height: 32,
      layers: 3,
    });
    expect(r.planes[4]).toMatchObject({
      view: 1,
      kind: 0,
      width: 40,
      height: 24,
      layers: 2,
    });
    expect(r.planes[9]).toMatchObject({
      view: 2,
      kind: 0,
      width: 12,
      height: 12,
      layers: 2,
    });
  } finally {
    state.disposeState();
  }
});

it('keeps secondary views and planes independent of the legacy backend', () => {
  const state = createTestState();
  try {
    expect(usesSixViewRescue(state.store)).toBe(false);
    state.setSettings({
      reprojection: { secondaryViews: true, secondaryPlanes: false },
    });
    expect(usesSixViewRescue(state.store)).toBe(true);
    expect(secondaryCacheActive(state.store)).toBe(true);
    expect(multiviewActive(state.store)).toBe(false);
    const xy = rescueViewLayout(state.store, 80, 48);
    expect(xy.planes).toHaveLength(5);
    expect(xy.planes.every((p) => p.kind === 0 && p.view > 0)).toBe(true);
    state.setSettings({ reprojection: { secondaryPlanes: true } });
    expect(rescueViewLayout(state.store, 80, 48).planes).toHaveLength(29);
    state.setSettings({ reprojection: { secondaryViews: false } });
    expect(usesSixViewRescue(state.store)).toBe(false);
    expect(secondaryCacheActive(state.store)).toBe(true);
    expect(state.store.reprojection.secondaryPlanes).toBe(true);
    expect(() =>
      state.setSettings({ reprojection: { secondaryViews: 1 as any } })
    ).toThrow('secondary');
  } finally {
    state.disposeState();
  }
});

it('rasterizes and retains the same observations through side/back views without extra lighting', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:16px';
  document.body.append(canvas);
  const state = createTestState();
  const views = JSON.parse(
    JSON.stringify(state.store.multiview.views)
  ) as typeof state.store.multiview.views;
  views.forEach((v) => {
    v.enabled = true;
    v.resolutionMode = CacheResolution.Absolute;
    v.resolution = { u: 16, v: 16, w: 32 };
    v.planes.forEach((p) => (p.layers = 3));
  });
  state.setSettings({
    randomSeed: 42,
    pixelRenderProbability: 1,
    multiview: { enabled: true, views },
    reprojection: {
      secondaryViews: true,
      secondaryPlanes: true,
      secondaryDepthResolution: 32,
      cellFootprint: 2,
    },
    gBuffer: { layers: 3, samples: 1, neighborSamples: 1, graceSamples: 2 },
    camera: { near: 0.01, far: 50 },
    gi: { enabled: false, bouncesDepth: 1, samplesPerBounce: 1 },
    bloom: { enabled: false },
    motionBlur: { enabled: false },
  });
  const renderer = await createRenderer(canvas, state);
  const errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    await renderer.loadScene({
      name: 'Six rescue cube',
      models: [cube()],
      materials: [
        {
          name: 'Green',
          color: vec3.create(),
          emission: vec3.fromValues(0, 1, 0),
          doubleSided: true,
        },
      ],
    });
    state.setCamera([0, 0, 5], [0, 0, 0, 1]);
    await renderer.renderFrame(0);
    expect(state.runtime.error).toBe('');
    expect(errors).toEqual([]);
    expect(state.runtime.multiview.active).toBe(true);
    state.setSettings({ pixelRenderProbability: 0 });
    let side = 0;
    for (const angle of [0.4, 0.8, 1.2, 1.6, 2, 2.4, 2.8, Math.PI]) {
      state.setRuntime(
        'orientation',
        quat.fromValues(0, Math.sin(angle / 2), 0, Math.cos(angle / 2))
      );
      state.cameraMoved();
      await renderer.renderFrame(angle);
      expect(state.runtime.error).toBe('');
      expect(errors).toEqual([]);
      const s = await renderer.inspectSecondary();
      side = Math.max(side, s.filter((p) => p.view > 0).length);
    }
    expect(side).toBeGreaterThan(0);
    const samples = await renderer.inspectSecondary();
    expect(samples.some((s) => s.view === 1)).toBe(true);
    expect(samples.every((s) => s.birth === 1)).toBe(true);
    expect(
      renderer.memoryReport.resources.some(
        (r) => r.label === 'Multiview sample columns'
      )
    ).toBe(false);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 180000);

it('supports XY secondary views with rescue planes disabled', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createTestState(),
    views = JSON.parse(
      JSON.stringify(state.store.multiview.views)
    ) as typeof state.store.multiview.views;
  views.forEach((v, i) => {
    v.enabled = i === 1;
    v.resolutionMode = CacheResolution.Absolute;
    v.resolution = { u: 8, v: 8, w: 8 };
    v.planes.forEach((p) => (p.layers = 2));
  });
  state.setSettings({
    multiview: { enabled: false, views },
    reprojection: {
      secondaryViews: true,
      secondaryPlanes: false,
      secondaryDepthResolution: 8,
    },
    gBuffer: { layers: 2, samples: 1, neighborSamples: 1, graceSamples: 1 },
    camera: { near: 0.01, far: 50 },
    gi: { enabled: false, bouncesDepth: 1 },
    pixelRenderProbability: 1,
  });
  const renderer = await createRenderer(canvas, state),
    errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    await renderer.loadScene({
      name: 'XY rescue cube',
      models: [cube()],
      materials: [
        {
          name: 'Green',
          color: vec3.create(),
          emission: vec3.fromValues(0, 1, 0),
          doubleSided: true,
        },
      ],
    });
    state.setCamera([0, 0, 5], [0, 0, 0, 1]);
    await renderer.renderFrame(0);
    expect(state.runtime.error).toBe('');
    expect(errors).toEqual([]);
    const first = await renderer.cacheSnapshot();
    expect(first!.records.length).toBeGreaterThan(0);
    expect(first!.layout.layers.every((d) => d.plane === 0)).toBe(true);
    state.setSettings({ pixelRenderProbability: 0 });
    state.setRuntime('orientation', quat.fromValues(0, 1, 0, 0));
    state.cameraMoved();
    await renderer.renderFrame(1);
    expect(state.runtime.error).toBe('');
    expect(errors).toEqual([]);
    const samples = await renderer.inspectSecondary();
    expect(samples.length).toBeGreaterThan(0);
    expect(
      samples.every((s) => s.view === 1 && s.plane === 0 && s.birth === 1)
    ).toBe(true);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 180000);
