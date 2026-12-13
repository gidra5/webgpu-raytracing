import { expect, it } from 'vitest';
import { createRenderer } from '../src/render';
import { loadReferenceScene } from '../src/scene/presets';
import { SampleRetention, SkyboxType } from '../src/store';
import { createTestState } from './support/appState';

it('keeps reference-scene Taylor reconstruction stable during backward motion', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:48px;height:48px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    randomSeed: 42,
    skybox: SkyboxType.None,
    sunIntensity: 0,
    environmentIntensity: 0,
    gi: { enabled: true, warmStart: true, bouncesDepth: 1 },
    gBuffer: {
      layers: 4,
      samples: 1,
      neighborSamples: 1,
      graceSamples: 1,
      policy: SampleRetention.KeepFirst,
    },
    reprojection: {
      secondaryPlanes: true,
      secondaryViews: true,
      secondaryDepthResolution: 16,
      layerResolutionScale: 0.75,
    },
    reconstructionOptions: {
      cacheFill: true,
      uvGradientFill: false,
      storeJacobian: true,
      storeHessian: true,
      fillHoles: false,
      emaEnabled: false,
    },
    rayBudget: { enabled: true, scaling: 'per-pixel', perPixel: 1 },
  });
  const renderer = await createRenderer(canvas, state),
    errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  try {
    // This check assumes no material can produce more blue than red or green.
    // Keep the new room and its geometry, but make its blue cube neutral here.
    const scene = await loadReferenceScene();
    scene.materials.find((m) => m.name === 'Blue cube')?.color.fill(0.5);
    await renderer.loadScene(scene);
    state.setCamera([0, 0, 2]);
    let frame = 0;
    for (; frame < 32; frame++) await renderer.renderFrame(frame);
    const metrics: {
      z: number;
      blue: number;
      negative: number;
      covered: number;
    }[] = [];
    for (const z of [2, 2.2, 2.4, 2.8, 3.2, 4, 5, 6, 5, 4, 3, 2]) {
      state.setRuntime('position', [0, 0, z]);
      state.cameraMoved();
      for (let step = 0; step < 2; step++) await renderer.renderFrame(frame++);
      const image = (await renderer.captureLinear()).pixels;
      let blue = 0,
        negative = 0,
        covered = 0;
      for (let pixel = 0; pixel < 48 * 48; pixel++) {
        const at = pixel * 4;
        if (image[at + 3] <= 0) continue;
        covered++;
        const r = image[at],
          g = image[at + 1],
          b = image[at + 2];
        const tolerance = Math.max(
          1e-3,
          1e-3 * Math.max(Math.abs(r), Math.abs(g), Math.abs(b))
        );
        blue += Number(b > Math.min(r, g) + tolerance);
        negative += Number(Math.min(r, g, b) < -tolerance);
      }
      metrics.push({ z, blue, negative, covered });
    }
    expect(errors).toEqual([]);
    expect(state.runtime.error).toBe('');
    expect(metrics.every((entry) => entry.covered > 0)).toBe(true);
    expect(metrics.map((entry) => entry.negative)).toEqual(
      metrics.map(() => 0)
    );
    expect(metrics.map((entry) => entry.blue)).toEqual(metrics.map(() => 0));
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 300000);
