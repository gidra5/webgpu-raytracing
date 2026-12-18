import { expect, it } from 'vitest';
import { mat4, vec3 } from 'gl-matrix';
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

function fixture(colored = false) {
  const receiver = wall([
    [-4, -4, -2],
    [4, -4, -2],
    [4, 4, -2],
    [-4, 4, -2],
  ]);
  receiver.faces.forEach((f) => (f.materialIdx = 0));
  const emitter = wall([
    [1.75, -0.25, -1],
    [1.75, 0.25, -1],
    [2.25, 0.25, -1],
    [2.25, -0.25, -1],
  ]);
  const blocker = wall([
    [0.5, -1, -1.5],
    [1.6, -1, -1.5],
    [1.6, 1, -1.5],
    [0.5, 1, -1.5],
  ]);
  blocker.faces.forEach((f) => (f.materialIdx = 2));
  const materials = [
    {
      name: 'Receiver',
      color: vec3.fromValues(1, 1, 1),
      emission: vec3.create(),
    },
    {
      name: 'Blocked emitter',
      color: vec3.create(),
      emission: vec3.fromValues(6, colored ? 0 : 6, colored ? 0 : 6),
    },
    {
      name: 'Blocker',
      color: vec3.create(),
      emission: vec3.create(),
      doubleSided: true,
    },
    {
      name: 'Visible blue emitter',
      color: vec3.create(),
      emission: vec3.fromValues(0, 0, 6),
    },
  ];
  const models = [receiver, emitter, blocker];
  if (colored) {
    const blue = wall([
      [-2.25, -0.25, -1],
      [-2.25, 0.25, -1],
      [-1.75, 0.25, -1],
      [-1.75, -0.25, -1],
    ]);
    blue.faces.forEach((f) => (f.materialIdx = 3));
    models.push(blue);
  }
  return { name: 'Visibility correction fixture', models, materials };
}

it('keeps fully blocked lighting black with Keep first at full probability and during cold start', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    randomSeed: 42,
    skybox: SkyboxType.None,
    normalsType: NormalsType.Flat,
    camera: { jitterStrength: 0 },
    meshLightSampling: MeshLightSampling.Area,
    gBuffer: {
      layers: 1,
      samples: 1,
      neighborSamples: 0,
      graceSamples: 0,
      policy: SampleRetention.KeepFirst,
    },
    gi: { enabled: false, bouncesDepth: 1 },
    sampling: {
      visibilityMode: VisibilityMode.RatioRR,
      visibilityCheckProbability: 1,
    },
  });
  const renderer = await createRenderer(canvas, state),
    pixel = (4 + 4 * 8) * 4;
  try {
    await renderer.loadScene(fixture());
    for (const probability of [1, 0.25]) {
      state.setSettings({
        sampling: { visibilityCheckProbability: probability },
      });
      for (let i = 0; i < 8; i++) {
        await renderer.renderFrame(i);
        expect(state.runtime.error).toBe('');
        const color = (await renderer.captureLinear()).pixels.slice(
          pixel,
          pixel + 3
        );
        expect(Array.from(color).every((c) => Math.abs(c) < 1e-7)).toBe(true);
      }
    }
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);

it('preserves signed RR observations, falls back to traced lighting for retired visibility modes', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    randomSeed: 42,
    skybox: SkyboxType.None,
    normalsType: NormalsType.Flat,
    meshLightSampling: MeshLightSampling.Area,
    camera: { jitterStrength: 0 },
    gBuffer: {
      layers: 1,
      samples: 1,
      neighborSamples: 0,
      graceSamples: 0,
      policy: SampleRetention.ReplaceOldest,
    },
    gi: { enabled: false, bouncesDepth: 1 },
    sampling: {
      visibilityMode: VisibilityMode.AssumeVisible,
      visibilityCheckProbability: 0.25,
    },
  });
  const renderer = await createRenderer(canvas, state),
    pixel = (4 + 4 * 8) * 4;
  const capture = async () => {
    await renderer.renderFrame(performance.now());
    expect(state.runtime.error).toBe('');
    return (await renderer.captureLinear()).pixels.slice(pixel, pixel + 3);
  };
  try {
    await renderer.loadScene(fixture());
    let sum = 0,
      square = 0,
      negative = 0;
    for (let i = 0; i < 128; i++) {
      const color = await capture(),
        value = color[0];
      expect(Number.isFinite(value)).toBe(true);
      sum += value;
      square += value * value;
      negative += Number(value < 0);
    }
    expect(negative).toBeGreaterThan(10);
    expect(Math.abs(sum / 128)).toBeLessThan(6 * Math.sqrt(square / 128 / 128));
    const saved = await renderer.inspectSamples(4, 4);
    expect(saved.samples).toHaveLength(1);
    for (const mode of [
      VisibilityMode.RatioRR,
      VisibilityMode.AdaptiveRatioRR,
      VisibilityMode.RatioScale,
    ]) {
      state.setSettings({ sampling: { visibilityMode: mode } });
      for (let i = 0; i < 8; i++) {
        const color = await capture();
        expect(Array.from(color).every(Number.isFinite)).toBe(true);
        if (i >= 3)
          for (const value of color) expect(Math.abs(value)).toBeLessThan(1e-7);
      }
      expect(
        state.runtime.memory?.resources.find(
          (r) => r.label === 'Visibility ratio learning'
        )?.bytes
      ).toBeUndefined();
    }
    await renderer.loadScene(fixture(true));
    let blue = 0;
    for (let i = 0; i < 64; i++) {
      const color = await capture();
      if (i >= 32) {
        expect(Math.abs(color[0])).toBeLessThan(1e-7);
        expect(Math.abs(color[1])).toBeLessThan(1e-7);
        blue += color[2];
      }
    }
    expect(blue).toBeGreaterThan(0);
    // The fallback also works with secondary planes.
    state.setSettings({
      sampling: { visibilityMode: VisibilityMode.RatioRR },
      reprojection: { secondaryPlanes: true, secondaryDepthResolution: 32 },
    });
    await capture();
    expect(state.runtime.error).toBe('');
    state.setSettings({ sampling: { visibilityMode: VisibilityMode.Off } });
    await capture();
    expect(
      state.runtime.memory?.resources.some(
        (r) => r.label === 'Visibility ratio learning'
      )
    ).toBe(false);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 180000);

it('uses traced area lighting for saved analytic-diffuse settings', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    randomSeed: 42,
    skybox: SkyboxType.None,
    meshLightSampling: MeshLightSampling.AnalyticDiffuse,
    normalsType: NormalsType.Interpolated,
    camera: { jitterStrength: 0 },
    gBuffer: {
      layers: 1,
      samples: 1,
      neighborSamples: 0,
      graceSamples: 0,
      policy: SampleRetention.ReplaceOldest,
    },
    gi: { enabled: false, bouncesDepth: 1 },
    sampling: { visibilityMode: VisibilityMode.Off },
  });
  state.setCamera([0, 0, -1.5]);
  const scene = fixture();
  scene.models = scene.models.slice(0, 1);
  scene.models[0].normals = [vec3.fromValues(0, 0, 1)];
  const light = wall([
    [-1, -2, 0],
    [-1, 2, 0],
    [1, 2, 0],
    [1, -2, 0],
  ]);
  light.matrix = mat4.fromTranslation(mat4.create(), [0, 0, -1]);
  mat4.scale(light.matrix, light.matrix, [4, 2, 1]);
  scene.models.push(light);
  const renderer = await createRenderer(canvas, state),
    pixel = (4 + 4 * 8) * 4;
  const capture = async () => {
    await renderer.renderFrame(performance.now());
    expect(state.runtime.error).toBe('');
    return (await renderer.captureLinear()).pixels[pixel];
  };
  try {
    await renderer.loadScene(scene);
    const legacy = await capture();
    expect(legacy).toBeGreaterThan(0);
    expect(Number.isFinite(legacy)).toBe(true);
    // Same seed and geometry must produce the ordinary area-sampling result.
    state.setSettings({ meshLightSampling: MeshLightSampling.Area });
    await renderer.loadScene(scene);
    expect(await capture()).toBeCloseTo(legacy, 5);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 180000);
