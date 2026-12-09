import { it, expect } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';
import { ShadingModel, SkyboxType, SampleRetention } from '../src/store';

it('transmits through both glass interfaces and preserves emitter hits after mirror reflection', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    shadingModel: ShadingModel.MetallicRoughness,
    directionalSamples: false,
    skybox: SkyboxType.None,
    sunIntensity: 0,
    environmentIntensity: 0,
    randomSeed: 42,
    gi: { enabled: false, bouncesDepth: 8, samplesPerBounce: 16 },
    rayBudget: { enabled: false },
    camera: { jitterStrength: 0 },
    gBuffer: { samples: 64, layers: 1, policy: SampleRetention.KeepFirst },
    reconstructionOptions: { emaEnabled: false, fillHoles: false },
  });
  const renderer = await createRenderer(canvas, state),
    errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  function plane(z: number, front: boolean, material: number) {
    const points = [
      [-20, -20, z],
      [20, -20, z],
      [20, 20, z],
      [-20, 20, z],
    ];
    if (!front) points.reverse();
    const model = wall(points);
    model.normals = [vec3.fromValues(0, 0, front ? 1 : -1)];
    for (const face of model.faces) face.materialIdx = material;
    return model;
  }
  const white = vec3.fromValues(1, 1, 1),
    black = vec3.create();
  try {
    for (const mirror of [false, true]) {
      await renderer.loadScene({
        name: mirror ? 'Mirror emitter' : 'Glass slab',
        models: mirror
          ? [plane(-2, true, 0), plane(1, false, 1)]
          : [plane(-2, true, 0), plane(-2.2, false, 0), plane(-3, true, 1)],
        materials: [
          {
            name: mirror ? 'Mirror' : 'Glass',
            color: white,
            emission: black,
            metallic: mirror ? 1 : 0,
            roughness: 0,
            transmission: mirror ? 0 : 1,
            ior: 1.5,
            doubleSided: !mirror,
          },
          { name: 'Emitter', color: black, emission: white },
        ],
      });
      for (let frame = 0; frame < 4; frame++) await renderer.renderFrame(frame);
      const image = (await renderer.captureLinear()).pixels;
      let mean = 0;
      for (let p = 0; p < image.length; p += 4) {
        expect(image[p + 3]).toBeGreaterThan(0);
        expect(Number.isFinite(image[p])).toBe(true);
        mean += image[p];
        expect(image[p + 1]).toBeCloseTo(image[p], 5);
        expect(image[p + 2]).toBeCloseTo(image[p], 5);
      }
      mean /= image.length / 4;
      if (mirror) expect(mean).toBeCloseTo(1, 4);
      else {
        expect(mean).toBeGreaterThan(0.7);
        expect(mean).toBeLessThanOrEqual(1.01);
      }
      expect(errors).toEqual([]);
      expect(state.runtime.error).toBe('');
    }
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 180000);
