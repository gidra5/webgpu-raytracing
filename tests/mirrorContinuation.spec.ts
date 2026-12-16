import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { ShadingModel, SkyboxType } from '../src/store';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it('streams perfect reflections past the last stored vertex and accumulates the terminal light', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:32px;height:16px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    randomSeed: 42,
    skybox: SkyboxType.None,
    sunIntensity: 0,
    shadingModel: ShadingModel.MetallicRoughness,
    gi: { enabled: false, bouncesDepth: 3 },
    gBuffer: { samples: 1, layers: 1, neighborSamples: 1, graceSamples: 1 },
    camera: { jitterStrength: 0, far: 100, fov: Math.PI / 2 },
    reprojection: {
      enabled: true,
      secondaryViews: true,
      secondaryPlanes: true,
      secondaryDepthResolution: 4,
    },
    reconstructionOptions: {
      stochasticGather: false,
      cacheFill: false,
      fillHoles: false,
      emaEnabled: false,
    },
    rayBudget: { enabled: true, scaling: 'per-pixel', perPixel: 1 },
    pathCache: { percent: 0 },
  });
  state.setCamera([0, 0, 0]);
  const renderer = await createRenderer(canvas, state);
  const errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    const x = 1.75;
    const a = wall([
      [-24, -24, -1],
      [x, -24, -1],
      [x, 24, -1],
      [-24, 24, -1],
    ]);
    const b = wall([
      [x, -24, 1],
      [-24, -24, 1],
      [-24, 24, 1],
      [x, 24, 1],
    ]);
    const end = (lo: number, hi: number) =>
      wall([
        [x, lo, -1],
        [x, lo, 1],
        [x, hi, 1],
        [x, hi, -1],
      ]);
    const c = end(-1, 1);
    const panels = [end(-24, -1), end(1, 24)];
    for (const panel of panels) {
      panel.normals = [vec3.fromValues(-1, 0, 0)];
      for (const face of panel.faces) face.materialIdx = 2;
    }
    const opposite = wall([
      [-x, -24, 1],
      [-x, -24, -1],
      [-x, 24, -1],
      [-x, 24, 1],
    ]);
    opposite.normals = [vec3.fromValues(1, 0, 0)];
    for (const face of opposite.faces) face.materialIdx = 0;
    a.normals = [vec3.fromValues(0, 0, 1)];
    b.normals = [vec3.fromValues(0, 0, -1)];
    c.normals = [vec3.fromValues(-1, 0, 0)];
    for (const face of [...a.faces, ...b.faces]) face.materialIdx = 0;
    await renderer.loadScene({
      name: 'Parallel mirrors',
      models: [a, b, c, opposite, ...panels],
      materials: [
        {
          name: 'Mirror',
          color: vec3.fromValues(0.96, 0.96, 0.96),
          metallic: 1,
          roughness: 0,
          emission: vec3.create(),
        },
        {
          name: 'Emitter',
          color: vec3.create(),
          emission: vec3.fromValues(1, 0.5, 0.25),
        },
        {
          name: 'Diffuse panels',
          color: vec3.fromValues(0.8, 0.8, 0.8),
          metallic: 0,
          roughness: 1,
          emission: vec3.create(),
        },
      ],
    });
    for (let frame = 0; frame < 80; frame++) {
      await renderer.renderFrame(frame);
      if (frame !== 0 && frame !== 79) continue;
      const image = await renderer.captureLinear();
      // The centre ray of pixel 17 travels 1.75/(1.5/16)=18.67 in
      // unfolded z, crossing nine mirrors before it meets the emitter.
      const at = 4 * (17 + 8 * image.width);
      expect(image.pixels[at + 3]).toBeGreaterThan(0);
      for (let k = 0; k < 3; k++)
        expect(image.pixels[at + k]).toBeCloseTo(0.96 ** 9 / 2 ** k, 3);
      // These rows see diffuse panels coplanar with the emitter. They
      // receive no direct light. Only a diffuse bounce followed by more
      // reflections can reach the light after the first nine mirrors.
      if (frame === 79) {
        const indirect = [6, 9].map(
          (y) => image.pixels[4 * (17 + y * image.width)]
        );
        expect(indirect[0] + indirect[1]).toBeGreaterThan(0.001);
      }
    }
    expect(errors).toEqual([]);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 240000);
