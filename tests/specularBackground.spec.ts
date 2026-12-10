import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import {
  cacheRecordWords,
  SampleRetention,
  ShadingModel,
  SkyboxType,
} from '../src/store';
import { sparseRecordFields } from '../src/sparseHistory';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it('keeps the sky radiance when a saved glass chain resumes into a miss', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:4px;height:4px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    shadingModel: ShadingModel.MetallicRoughness,
    directionalSamples: true,
    skybox: SkyboxType.Plain,
    sunIntensity: 0,
    environmentIntensity: 1,
    randomSeed: 42,
    camera: { jitterStrength: 0 },
    gi: { enabled: false, bouncesDepth: 2 },
    rayBudget: { enabled: true, scaling: 'per-pixel', perPixel: 4 },
    reprojection: {
      secondaryPlanes: true,
      secondaryViews: true,
      secondaryDepthResolution: 8,
    },
    gBuffer: {
      samples: 1,
      neighborSamples: 0,
      graceSamples: 0,
      layers: 3,
      policy: SampleRetention.KeepFirst,
    },
    reconstructionOptions: {
      emaEnabled: false,
      fillHoles: false,
      storeJacobian: false,
      storeHessian: false,
      cacheFill: false,
      uvGradientFill: false,
    },
  });
  const renderer = await createRenderer(canvas, state),
    errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    const models = [-1, -2].map((z) => {
      const model = wall([
        [-20, -20, z],
        [20, -20, z],
        [20, 20, z],
        [-20, 20, z],
      ]);
      model.normals = [vec3.fromValues(0, 0, 1)];
      model.faces.forEach((f) => (f.materialIdx = 0));
      return model;
    });
    await renderer.loadScene({
      name: 'Glass chain into plain sky',
      models,
      materials: [
        {
          name: 'Clear',
          color: vec3.fromValues(1, 1, 1),
          emission: vec3.create(),
          metallic: 0,
          roughness: 0,
          transmission: 1,
          ior: 1,
          doubleSided: true,
        },
      ],
    });
    console.info('Single-slot specular fixture loaded');
    state.setCamera([0, 0, 0], [0, 0, 0, 1]);
    for (let frame = 0; frame < 24; frame++) await renderer.renderFrame(frame);
    console.info('Single-slot specular fixture reached frame 24');
    let image = (await renderer.captureLinear()).pixels;
    // A bounded reservoir may pick a newly pending representative. Wait for a
    // completed frame rather than assuming every chain finishes at frame 24.
    for (
      let frame = 24;
      frame < 80 && image.some((v, i) => i % 4 === 3 && v === 0);
      frame++
    ) {
      await renderer.renderFrame(frame);
      image = (await renderer.captureLinear()).pixels;
    }
    for (let p = 0; p < image.length; p += 4) {
      expect(image[p + 3]).toBeGreaterThan(0);
      for (let c = 0; c < 3; c++) expect(image[p + c]).toBeCloseTo(0.2, 3);
    }
    const words = cacheRecordWords(state.store),
      fields = sparseRecordFields(words);
    const mass = async () => {
      const raw = new Uint32Array(
        await renderer.readBuffer('Stable cache point pool')
      );
      const groups = new Map<string, number>();
      for (let point = 0; point < Math.min(raw[0], raw[2]); point++)
        if (
          (raw[4 + raw[2] * words + point] & 1) !== 0 &&
          (raw[4 + point * words + 7] & 0x7fffffff) === 0
        ) {
          const base = 4 + point * words;
          const key = [
            ...raw.slice(base, base + 4),
            ...raw.slice(
              base + fields.direction + 8,
              base + fields.direction + 11
            ),
          ].join(',');
          groups.set(
            key,
            (groups.get(key) ?? 0) + raw[base + fields.connection + 16]
          );
        }
      return groups;
    };
    const before = await mass();
    for (let frame = 80; frame < 84; frame++) await renderer.renderFrame(frame);
    const after = await mass();
    const oldMass = [...before.values()].reduce((a, b) => a + b, 0),
      newMass = [...before.keys()].reduce((a, k) => a + (after.get(k) ?? 0), 0);
    console.info('Occupied Keep-first query mass', {
      before: oldMass,
      after: newMass,
      groups: before.size,
    });
    expect(newMass).toBeGreaterThan(oldMass);
    expect(errors).toEqual([]);
    expect(state.runtime.error).toBe('');
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 240000);
