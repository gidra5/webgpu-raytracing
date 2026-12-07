import { expect, it, vi } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { SampleRetention, SkyboxType } from '../src/store';
import { CacheResolution } from '../src/multiview/types';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it('grows occupied GI arenas after a probability edit without compiling pipelines', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createTestState();
  const views = state.store.multiview.views.map((v, i) => ({
    ...v,
    enabled: i < 2,
    resolutionMode: CacheResolution.Absolute,
    resolution: { u: 4, v: 4, w: 8 },
    layers: 1,
  }));
  state.setSettings({
    skybox: SkyboxType.None,
    randomSeed: 42,
    pixelRenderProbability: 0.001,
    camera: { jitterStrength: 1, far: 20 },
    gBuffer: {
      layers: 3,
      samples: 1,
      neighborSamples: 0,
      graceSamples: 0,
      policy: SampleRetention.KeepFirst,
    },
    reprojection: { secondaryPlanes: false, secondaryViews: true },
    multiview: { views },
    gi: {
      enabled: true,
      progressive: true,
      bouncesDepth: 1,
      walkDepth: 1,
      cacheSize: 2,
      referencesPerPath: 0,
    },
  });
  const native = vi.spyOn(GPUDevice.prototype, 'createComputePipelineAsync');
  const sync = vi.spyOn(GPUDevice.prototype, 'createComputePipeline');
  const raster = vi.spyOn(GPUDevice.prototype, 'createRenderPipeline');
  const renderer = await createRenderer(canvas, state);
  const models = [-2, -3, -4].map((z) => {
    const m = wall([
      [-8, -8, z],
      [8, -8, z],
      [8, 8, z],
      [-8, 8, z],
    ]);
    m.faces.forEach((f) => (f.materialIdx = 0));
    return m;
  });
  const memory = () =>
    renderer
      .debugGPU!.memoryReport.resources.filter((r) =>
        r.label.startsWith('Sample history ')
      )
      .reduce((n, r) => n + r.bytes, 0);
  try {
    await renderer.loadScene({
      name: 'Progressive sparse arena growth',
      models,
      materials: [
        {
          name: 'Emission',
          color: vec3.create(),
          emission: vec3.fromValues(1, 2, 3),
        },
      ],
    });
    await renderer.renderFrame(0);
    const before = memory();
    native.mockClear();
    sync.mockClear();
    raster.mockClear();
    for (const probability of [1, 0.25, 0, 0.75]) {
      state.setSettings({
        pixelRenderProbability: probability,
        gi: { warmStart: probability >= 0.5 },
      });
      for (let i = 0; i < 3; i++) {
        await renderer.renderFrame(performance.now());
        expect(state.runtime.error).toBe('');
      }
    }
    expect(memory()).toBeGreaterThan(before);
    expect(native.mock.calls.map(([d]) => d.compute.entryPoint)).toEqual([]);
    expect(sync).not.toHaveBeenCalled();
    expect(raster).not.toHaveBeenCalled();
    for (let layer = 0; layer < 3; layer++) {
      const sample = await renderer.inspectSamples(4, 4, layer);
      expect(sample.samples.length).toBe(1);
      expect(sample.samples[0].contribution).toEqual([1, 2, 3]);
    }
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
    native.mockRestore();
    sync.mockRestore();
    raster.mockRestore();
  }
}, 180000);
