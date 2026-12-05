import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { NormalsType, SampleRetention, SkyboxType } from '../src/store';
import { createTestState } from './support/appState';
import { cube, wall } from './support/secondaryScene';

it('evaluates peeled single-sided diffuse surfaces in their outward hemisphere with opaque visibility', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    normalsType: NormalsType.Flat,
    skybox: SkyboxType.Plain,
    environmentIntensity: 0,
    sunIntensity: 1,
    randomSeed: 42,
    camera: { jitterStrength: 0, near: 0.01, far: 50 },
    gBuffer: { layers: 3, samples: 1, policy: SampleRetention.KeepFirst },
    gi: { enabled: false, bouncesDepth: 1, samplesPerBounce: 1 },
    reprojection: { secondaryPlanes: false },
    bloom: { enabled: false },
    motionBlur: { enabled: false },
  });
  const renderer = await createRenderer(canvas, state);
  try {
    for (const c of [
      { sun: 1, block: false, cutout: false, front: 0.5, rear: 0 },
      { sun: -1, block: false, cutout: false, front: 0, rear: 0.5 },
      { sun: -1, block: true, cutout: false, front: 0, rear: 0 },
      { sun: -1, block: true, cutout: true, front: 0, rear: 0.5 },
    ]) {
      const blocker = wall([
        [-8, 8, -2],
        [8, 8, -2],
        [8, -8, -2],
        [-8, -8, -2],
      ]);
      await renderer.loadScene({
        name: 'Peeled outward radiance',
        models: [cube(), ...(c.block ? [blocker] : [])],
        materials: [
          {
            name: 'Diffuse cube',
            color: vec3.fromValues(0.5, 0.5, 0.5),
            emission: vec3.create(),
          },
          {
            name: 'Back-facing blocker',
            color: vec3.create(),
            emission: vec3.create(),
            ...(c.cutout ? { opacity: 0, alphaCutoff: 0.5 } : {}),
          },
        ],
      });
      state.setSettings({ sunDirection: [0, 0, c.sun] });
      state.setCamera([0, 0, 5], [0, 0, 0, 1]);
      await renderer.renderFrame(0);
      const front = await renderer.captureLinear(0),
        rear = await renderer.captureLinear(1),
        i = (4 + 4 * 8) * 4;
      console.log('Peeled sun', c, {
        front: Array.from(front.pixels.slice(i, i + 4)),
        rear: Array.from(rear.pixels.slice(i, i + 4)),
      });
      expect(state.runtime.error).toBe('');
      expect(front.pixels[i + 3]).toBeGreaterThan(0);
      expect(rear.pixels[i + 3]).toBeGreaterThan(0);
      expect(front.pixels[i], JSON.stringify(c)).toBeCloseTo(c.front, 4);
      expect(rear.pixels[i], JSON.stringify(c)).toBeCloseTo(c.rear, 4);
    }
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
