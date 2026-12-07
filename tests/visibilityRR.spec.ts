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
import { VISIBILITY_BYTES } from '../src/visibilityCache';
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
      visibilityCellSize: 0.01,
      visibilityWarmup: 4,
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

it('preserves signed RR observations, learns RGB ratios, resets lighting and frees optional resources', async () => {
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
      visibilityWarmup: 2,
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
    for (const mode of [VisibilityMode.RatioRR, VisibilityMode.RatioScale]) {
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
      ).toBe(VISIBILITY_BYTES);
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
    let expectedBlue = 0;
    for (let y = 0; y < 128; y++)
      for (let x = 0; x < 128; x++) {
        const dx = -2.25 + ((x + 0.5) * 0.5) / 128 - 0.25,
          dy = -0.25 + ((y + 0.5) * 0.5) / 128 - 0.25;
        expectedBlue +=
          ((6 / Math.PI / (1 + dx * dx + dy * dy) ** 2) * 0.25) / 128 ** 2;
      }
    expect(Math.abs(blue / 32 - expectedBlue)).toBeLessThan(
      expectedBlue * 0.005
    );
    // Real primary/rescue bindings must also fit with the optional predictor.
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

it('renders clean analytic diffuse triangle lighting with paired ratio shadows and independent RR correction', async () => {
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
    sampling: { visibilityMode: VisibilityMode.Off, visibilityWarmup: 2 },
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
    let expected = 0;
    const N = 256;
    for (let y = 0; y < N; y++)
      for (let x = 0; x < N; x++) {
        const dx = -4 + ((x + 0.5) * 8) / N - 0.0625,
          dy = -4 + ((y + 0.5) * 8) / N - 0.0625;
        expected +=
          ((6 / Math.PI / (1 + dx * dx + dy * dy) ** 2) * 64) / N ** 2;
      }
    const first = await capture();
    expect(Math.abs(first - expected)).toBeLessThan(0.002);
    for (let i = 0; i < 8; i++) expect(await capture()).toBe(first);
    // RR on an analytic baseline must also stay noise-free when visibility is 1.
    state.setSettings({
      sampling: { visibilityMode: VisibilityMode.AssumeVisible },
    });
    for (let i = 0; i < 8; i++) expect(await capture()).toBe(first);
    state.setSettings({ sampling: { visibilityMode: VisibilityMode.RatioRR } });
    // Cold predictors seed physical traced observations rather than signed U-F
    // residuals. Once warm, a fully visible ratio is exactly 1 and noise-free.
    for (let i = 0; i < 2; i++) expect(await capture()).toBeGreaterThan(0);
    for (let i = 0; i < 8; i++) expect(await capture()).toBe(first);
    // A receiver normal whose horizon cuts the light exercises polygon clipping.
    scene.models[0].normals = [vec3.fromValues(1, 0, 0)];
    await renderer.loadScene(scene);
    expected = 0;
    for (let y = 0; y < N; y++)
      for (let x = 0; x < N; x++) {
        const dx = -4 + ((x + 0.5) * 8) / N - 0.0625,
          dy = -4 + ((y + 0.5) * 8) / N - 0.0625;
        expected +=
          ((((6 / Math.PI) * Math.max(0, dx)) / (1 + dx * dx + dy * dy) ** 2) *
            64) /
          N ** 2;
      }
    // Changing the normals resets learning. This horizon rejects some light
    // draws, so allow enough positive-energy checks to warm its new ratio.
    for (let i = 0; i < 32; i++)
      expect(Number.isFinite(await capture())).toBe(true);
    const grazing = await capture();
    expect(Math.abs(grazing - expected)).toBeLessThan(0.002);
    for (let i = 0; i < 4; i++) expect(await capture()).toBe(grazing);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 180000);
