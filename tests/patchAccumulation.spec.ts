import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { cacheRecordWords, SampleRetention, SkyboxType } from '../src/store';
import { patchLayout } from '../src/gaussian';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it('covers an undersampled emitter and shares new observations without replacing established patches', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:24px;height:20px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    randomSeed: 42,
    skybox: SkyboxType.None,
    sunIntensity: 0,
    gi: { enabled: false, bouncesDepth: 2 },
    gBuffer: {
      samples: 2,
      layers: 1,
      neighborSamples: 1,
      graceSamples: 1,
      policy: SampleRetention.ReplaceOldest,
    },
    camera: { jitterStrength: 1, far: 20 },
    reprojection: {
      enabled: true,
      secondaryViews: true,
      secondaryPlanes: true,
      secondaryDepthResolution: 4,
    },
    reconstructionOptions: {
      stochasticGather: false,
      cacheFill: false,
      uvGradientFill: false,
      fillHoles: false,
      emaEnabled: false,
    },
    rayBudget: { enabled: true, scaling: 'fixed', fixed: 128 },
  });
  const renderer = await createRenderer(canvas, state);
  const errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    const model = wall([
      [-4, -4, -2],
      [4, -4, -2],
      [4, 4, -2],
      [-4, 4, -2],
    ]);
    model.normals = [vec3.fromValues(0, 0, 1)];
    for (const face of model.faces) face.materialIdx = 0;
    await renderer.loadScene({
      name: 'Flat emitter',
      models: [model],
      materials: [
        {
          name: 'White',
          color: vec3.fromValues(0.5, 0.5, 0.5),
          emission: vec3.fromValues(1, 1, 1),
        },
      ],
    });
    const words = cacheRecordWords(state.store),
      f = patchLayout(words);
    const records = async () => {
      const raw = new Uint32Array(
        await renderer.readBuffer('Stable cache point pool')
      );
      const data = new Float32Array(raw.buffer);
      const active = new Map<
        number,
        { birth: number; evidence: number; updates: number }
      >();
      for (let i = 0; i < Math.min(raw[0], raw[2]); i++) {
        if (!(raw[4 + raw[2] * words + i] & 1)) continue;
        const off = 4 + i * words;
        active.set(i, {
          birth: raw[off + 8],
          evidence: data[off + f.evidence],
          updates: raw[off + f.direction + 7],
        });
      }
      return active;
    };
    await renderer.renderFrame(0);
    const first = await renderer.captureLinear();
    let lit = 0;
    for (let i = 0; i < first.pixels.length; i += 4)
      if (Math.abs(first.pixels[i] - 1) < 0.001) lit++;
    expect(lit).toBeGreaterThan(first.width * first.height * 0.8);
    const initial = await records();
    expect(initial.size).toBeGreaterThan(0);
    expect(initial.size).toBeLessThanOrEqual(128);
    for (let frame = 1; frame < 40; frame++) await renderer.renderFrame(frame);
    const final = await records();
    let progressed = 0,
      evidence = 0,
      touches = 0;
    for (const [id, s] of final) {
      const prev = initial.get(id);
      if (prev) {
        expect(prev.birth).toBe(s.birth);
        if (s.evidence > prev.evidence) progressed++;
      }
      evidence += s.evidence;
      touches += s.updates;
    }
    expect(progressed).toBeGreaterThan(initial.size * 0.8);
    expect(evidence).toBeGreaterThan(final.size);
    expect(touches).toBeGreaterThan(evidence + 1);
    expect(evidence).toBeLessThanOrEqual(128 * 40 + 0.01);
    const { pixels } = await renderer.captureLinear();
    for (let i = 0; i < pixels.length; i += 4)
      expect(pixels[i]).toBeCloseTo(1, 4);
    state.setSettings({
      motionBlur: {
        enabled: true,
        sampleTrue: true,
        trueSamples: 2,
        shutterAngle: 360,
      },
      camera: { circleOfConfusion: 0.02 },
      rayBudget: { fixed: 480 },
    });
    for (let i = 0; i < 3; i++) await renderer.renderFrame(50 + i);
    const timed = await records();
    expect(timed.size).toBeGreaterThan(0);
    const pool = new Float32Array(
      await renderer.readBuffer('Stable cache point pool')
    );
    // Upper triangle, diagonal (6,6) in a 10-dimensional covariance.
    let varied = 0;
    for (const id of timed.keys()) {
      const t = pool[4 + id * words + f.covariance + 45];
      if (t > 0) varied++;
    }
    expect(varied).toBeGreaterThan(0);
    expect(errors).toEqual([]);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 240000);
