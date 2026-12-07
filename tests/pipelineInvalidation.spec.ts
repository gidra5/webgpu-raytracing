import { expect, it, vi } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import {
  MeshLightSampling,
  NormalsType,
  SampleRetention,
  SkyboxType,
  VisibilityMode,
} from '../src/store';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it('updates numeric lighting without compilation and isolates structural shading changes from cache passes', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    skybox: SkyboxType.Plain,
    normalsType: NormalsType.Flat,
    sunDirection: [0, 0, 1],
    sunIntensity: 1,
    meshLightSampling: MeshLightSampling.Area,
    camera: { jitterStrength: 0 },
    gBuffer: {
      layers: 2,
      samples: 1,
      neighborSamples: 0,
      graceSamples: 0,
      policy: SampleRetention.ReplaceOldest,
    },
    gi: { enabled: false, bouncesDepth: 1 },
    reprojection: { secondaryPlanes: true, secondaryDepthResolution: 16 },
    sampling: { visibilityMode: VisibilityMode.RatioRR },
  });
  const native = vi.spyOn(GPUDevice.prototype, 'createComputePipelineAsync');
  const raster = vi.spyOn(GPUDevice.prototype, 'createRenderPipeline');
  const renderer = await createRenderer(canvas, state);
  const receiver = wall([
    [-4, -4, -2],
    [4, -4, -2],
    [4, 4, -2],
    [-4, 4, -2],
  ]);
  receiver.faces.forEach((f) => (f.materialIdx = 0));
  receiver.normals = [vec3.fromValues(0, 0, 1)];
  const frame = async () => {
    await renderer.renderFrame(performance.now());
    expect(state.runtime.error).toBe('');
    return (await renderer.captureLinear()).pixels[(4 + 4 * 8) * 4];
  };
  try {
    await renderer.loadScene({
      name: 'Pipeline invalidation fixture',
      models: [receiver],
      materials: [
        {
          name: 'White diffuse',
          color: vec3.fromValues(1, 1, 1),
          emission: vec3.create(),
        },
      ],
    });
    const first = await frame();
    expect(first).toBeGreaterThan(0);
    native.mockClear();
    raster.mockClear();
    state.setSettings({ sunIntensity: 2 });
    expect(await frame()).toBeCloseTo(first * 2, 4);
    state.setSettings({
      sampling: {
        visibilityCheckProbability: 0.5,
        visibilityCellSize: 0.7,
        visibilityWarmup: 3,
      },
    });
    await frame();
    state.setSettings({
      environmentIntensity: 2,
      exposure: 1.5,
      normalsType: NormalsType.Interpolated,
      gi: { bouncesDepth: 2 },
    });
    await frame();
    expect(native).not.toHaveBeenCalled();
    expect(raster).not.toHaveBeenCalled();
    state.setSettings({
      sampling: { visibilityMode: VisibilityMode.AssumeVisible },
    });
    await frame();
    const changed = native.mock.calls.map(
      ([d]) => d.compute.entryPoint ?? 'main'
    );
    expect(changed.length).toBeGreaterThan(0);
    expect(changed.filter((name) => name.startsWith('rescue'))).toEqual([]);
    native.mockClear();
    raster.mockClear();
    state.setSettings({ sampling: { visibilityMode: VisibilityMode.RatioRR } });
    await frame();
    expect(native).not.toHaveBeenCalled();
    expect(raster).not.toHaveBeenCalled();
    console.info(
      'Pipeline changes: numeric=0; structural lighting=',
      changed,
      '; switch back=0'
    );
  } finally {
    renderer.dispose();
    canvas.remove();
    native.mockRestore();
    raster.mockRestore();
  }
}, 120000);
