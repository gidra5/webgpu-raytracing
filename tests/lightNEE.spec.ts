import { expect, it } from 'vitest';
import { mat4, vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import {
  MeshLightSampling,
  NormalsType,
  SkyboxType,
  SampleRetention,
} from '../src/store';
import type { Material, PunctualLight } from '../src/scene/geometry';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

const pixel = (4 + 4 * 8) * 4;
function fixture(
  kind: 'area' | PunctualLight['type'],
  blocked = false,
  cutout = false
) {
  const receiver = wall([
    [-4, -4, -2],
    [4, -4, -2],
    [4, 4, -2],
    [-4, 4, -2],
  ]);
  receiver.normals = [vec3.fromValues(0, 0, 1)];
  receiver.faces.forEach((f) => (f.materialIdx = 0));
  const models = [receiver];
  const materials: Material[] = [
    {
      name: 'Diffuse receiver',
      color: vec3.fromValues(1, 1, 1),
      emission: vec3.create(),
    },
    {
      name: 'Off-camera emitter',
      color: vec3.create(),
      emission: vec3.fromValues(6, 6, 6),
    },
    {
      name: 'Shadow blocker',
      color: vec3.create(),
      emission: vec3.create(),
      doubleSided: true,
      ...(cutout ? { alphaCutoff: 0.5, baseColorTexture: { index: 0 } } : {}),
    },
  ];
  if (kind === 'area') {
    // Outside the camera frustum, facing the receiver rather than the camera.
    const emitter = wall([
      [1.75, -0.25, -1],
      [1.75, 0.25, -1],
      [2.25, 0.25, -1],
      [2.25, -0.25, -1],
    ]);
    emitter.normals = [vec3.fromValues(0, 0, -1)];
    models.push(emitter);
  } else materials[1].emission = vec3.create();
  if (blocked) {
    const blocker = wall([
      [0.5, -1, -1.5],
      [1.6, -1, -1.5],
      [1.6, 1, -1.5],
      [0.5, 1, -1.5],
    ]);
    blocker.faces.forEach((f) => (f.materialIdx = 2));
    models.push(blocker);
  }
  const lights: PunctualLight[] =
    kind === 'area'
      ? []
      : [
          {
            type: kind,
            color: [1, 2, 3],
            intensity: 4,
            position: [2, 0, -1],
            direction: [-2 / Math.sqrt(5), 0, -1 / Math.sqrt(5)],
            innerCone: 0.7,
            outerCone: 1,
          },
        ];
  return { name: 'Direct light NEE fixture', models, materials, lights };
}

it('lights a non-emissive receiver at one bounce using off-camera NEE, including cutout shadows', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    randomSeed: 42,
    meshLightSampling: MeshLightSampling.Area,
    skybox: SkyboxType.None,
    normalsType: NormalsType.Flat,
    camera: { jitterStrength: 0 },
    gBuffer: {
      layers: 1,
      samples: 1,
      neighborSamples: 0,
      graceSamples: 0,
      policy: SampleRetention.ReplaceOldest,
    },
    gi: { enabled: false, bouncesDepth: 1 },
  });
  const renderer = await createRenderer(canvas, state);
  const mean = async (frames = 32) => {
    const sum = [0, 0, 0];
    for (let i = 0; i < frames; i++) {
      await renderer.renderFrame(i);
      const image = await renderer.captureLinear();
      for (let c = 0; c < 3; c++) sum[c] += image.pixels[pixel + c] / frames;
    }
    expect(state.runtime.error).toBe('');
    return sum;
  };
  try {
    await renderer.loadScene(fixture('area'));
    const one = await mean();
    // Independent midpoint quadrature of Le/pi * cos(receiver)*cos(light)/r² dA.
    let expected = 0;
    for (let y = 0; y < 64; y++)
      for (let x = 0; x < 64; x++) {
        const dx = 1.75 + ((x + 0.5) * 0.5) / 64 - 0.25,
          dy = -0.25 + ((y + 0.5) * 0.5) / 64 - 0.25;
        const r2 = dx * dx + dy * dy + 1;
        expected += ((6 / Math.PI / (r2 * r2)) * 0.25) / (64 * 64);
      }
    expect(one[0]).toBeGreaterThan(expected * 0.9);
    expect(one[0]).toBeLessThan(expected * 1.1);
    expect(one[1]).toBeCloseTo(one[0], 5);
    // BSDF emitter hits must not count the already sampled direct light twice.
    state.setSettings({ gi: { bouncesDepth: 2 } });
    const two = await mean();
    expect(two[0]).toBeGreaterThan(expected * 0.9);
    expect(two[0]).toBeLessThan(expected * 1.1);
    state.setSettings({ gi: { bouncesDepth: 1 } });
    await renderer.loadScene(fixture('area', true));
    expect((await mean(2))[0]).toBeLessThan(1e-6);
    const transparent = new OffscreenCanvas(1, 1);
    transparent.getContext('2d')!.clearRect(0, 0, 1, 1);
    const bytes = new Uint8Array(
      await (await transparent.convertToBlob()).arrayBuffer()
    );
    await renderer.loadScene({
      ...fixture('area', true, true),
      textures: [{ name: 'Transparent cutout', mimeType: 'image/png', bytes }],
    });
    const throughCutout = await mean();
    expect(throughCutout[0]).toBeGreaterThan(expected * 0.9);
    expect(throughCutout[0]).toBeLessThan(expected * 1.1);
    for (const kind of ['point', 'spot', 'directional'] as const) {
      await renderer.loadScene(fixture(kind));
      const value = await mean(1);
      const direct =
        kind === 'directional'
          ? 4 / (Math.PI * Math.sqrt(5))
          : 4 / (Math.PI * Math.pow(4.125, 1.5));
      value.forEach((channel, c) =>
        expect(channel).toBeCloseTo(direct * (c + 1), 3)
      );
      await renderer.loadScene(fixture(kind, true));
      expect((await mean(1))[0]).toBeLessThan(1e-6);
    }
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 180000);

it('reduces variance for a large nearby mesh light without changing its radiance', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    randomSeed: 42,
    skybox: SkyboxType.None,
    normalsType: NormalsType.Flat,
    camera: { jitterStrength: 0 },
    gBuffer: {
      layers: 1,
      samples: 1,
      neighborSamples: 0,
      graceSamples: 0,
      policy: SampleRetention.ReplaceOldest,
    },
    gi: { enabled: false, bouncesDepth: 1 },
  });
  // Camera lies between the receiver and its light, so the light fills almost
  // the entire receiver hemisphere without obstructing primary visibility.
  state.setCamera([0, 0, -1.5]);
  const scene = fixture('area');
  scene.models[1] = wall([
    [-1, -2, 0],
    [-1, 2, 0],
    [1, 2, 0],
    [1, -2, 0],
  ]);
  const world = mat4.fromTranslation(mat4.create(), [0, 0, -1]);
  mat4.scale(world, world, [4, 2, 1]);
  scene.models[1].matrix = world;
  const renderer = await createRenderer(canvas, state);
  const statistics = async (method: MeshLightSampling, bouncesDepth = 1) => {
    state.setSettings({ meshLightSampling: method, gi: { bouncesDepth } });
    const sums = new Float64Array(64),
      squares = new Float64Array(64);
    const frames = 128;
    for (let i = 0; i < frames; i++) {
      await renderer.renderFrame(i);
      const image = await renderer.captureLinear();
      for (let p = 0; p < 64; p++) {
        const value = image.pixels[p * 4];
        expect(Number.isFinite(value)).toBe(true);
        sums[p] += value / frames;
        squares[p] += (value * value) / frames;
      }
    }
    expect(state.runtime.error).toBe('');
    return {
      mean: sums.reduce((a, b) => a + b, 0) / 64,
      variance: squares.reduce((a, b, p) => a + b - sums[p] * sums[p], 0) / 64,
    };
  };
  try {
    await renderer.loadScene(scene);
    const area = await statistics(MeshLightSampling.Area);
    const mixture = await statistics(MeshLightSampling.AreaBRDFMixture);
    const twoBounces = await statistics(MeshLightSampling.AreaBRDFMixture, 2);
    // Independent surface quadrature; all 64 receiver points are close enough
    // to the center for this comparison (less than 0.2% radiance variation).
    let expected = 0;
    for (let y = 0; y < 256; y++)
      for (let x = 0; x < 256; x++) {
        const dx = -4 + ((x + 0.5) * 8) / 256,
          dy = -4 + ((y + 0.5) * 8) / 256;
        expected +=
          ((6 / Math.PI / (1 + dx * dx + dy * dy) ** 2) * 64) / 256 ** 2;
      }
    for (const result of [area, mixture, twoBounces]) {
      expect(result.mean).toBeGreaterThan(expected * 0.9);
      expect(result.mean).toBeLessThan(expected * 1.1);
    }
    expect(mixture.variance).toBeLessThan(area.variance * 0.4);
    console.info('Nearby mesh-light NEE', {
      expected,
      area,
      mixture,
      twoBounces,
    });
    state.setSettings({ gi: { bouncesDepth: 1 } });
    const blocker = wall([
      [-4, -4, -1.25],
      [4, -4, -1.25],
      [4, 4, -1.25],
      [-4, 4, -1.25],
    ]);
    blocker.faces.forEach((f) => (f.materialIdx = 2));
    await renderer.loadScene({ ...scene, models: [...scene.models, blocker] });
    await renderer.renderFrame(0);
    expect((await renderer.captureLinear()).pixels[pixel]).toBeLessThan(1e-6);
    const transparent = new OffscreenCanvas(1, 1);
    transparent.getContext('2d')!.clearRect(0, 0, 1, 1);
    const bytes = new Uint8Array(
      await (await transparent.convertToBlob()).arrayBuffer()
    );
    scene.materials[2] = {
      ...scene.materials[2],
      alphaCutoff: 0.5,
      baseColorTexture: { index: 0 },
    };
    await renderer.loadScene({
      ...scene,
      models: [...scene.models, blocker],
      textures: [{ name: 'Cutout', mimeType: 'image/png', bytes }],
    });
    const cutout = await statistics(MeshLightSampling.AreaBRDFMixture);
    expect(cutout.mean).toBeGreaterThan(expected * 0.9);
    expect(cutout.mean).toBeLessThan(expected * 1.1);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 180000);
