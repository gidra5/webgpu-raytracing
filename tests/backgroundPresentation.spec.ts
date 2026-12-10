import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { SampleRetention, SkyboxType, Tonemapping } from '../src/store';
import {
  sparseHistoryAddress,
  sparseHistoryLayoutFromHeader,
} from '../src/sparseHistory';
import { createTestState } from './support/appState';
import { cube } from './support/secondaryScene';

it('queries visible sky without retaining misses, filling opaque holes, or allocating background fallback', async () => {
  // A tiny uniform HDR fixture, decoded by parse-hdr as RGB (128,64,32)/255.
  const header = new TextEncoder().encode(
    '#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 2\n'
  );
  const pixels = new Uint8Array([
    128, 64, 32, 128, 128, 64, 32, 128, 128, 64, 32, 128, 128, 64, 32, 128,
  ]);
  const url = URL.createObjectURL(
    new Blob([header, pixels], { type: 'image/vnd.radiance' })
  );
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:16px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    randomSeed: 42,
    camera: { jitterStrength: 0, near: 0.01, far: 50 },
    skybox: SkyboxType.Exr,
    environmentIntensity: 1,
    pixelRenderProbability: 0,
    reprojection: {
      secondaryPlanes: true,
      secondaryDepthResolution: 16,
    },
    gBuffer: { layers: 4, samples: 1, policy: SampleRetention.KeepFirst },
    gi: { enabled: false, bouncesDepth: 1, samplesPerBounce: 1 },
    reconstructionOptions: { fillHoles: true, emaEnabled: false },
    bloom: { enabled: false },
    motionBlur: { enabled: false },
    tonemapping: Tonemapping.None,
    exposure: 1,
  });
  const renderer = await createRenderer(canvas, state);
  const sky = [128, 64, 32].map((v) => Math.fround(v / 255));
  let frames = 0;
  const frame = async () => {
    const display = await renderer.renderFrame(frames++, true);
    expect(state.runtime.error).toBe('');
    if (!display) throw new Error('Missing display capture');
    return display;
  };
  const checkHistory = async () => {
    let finite = 0;
    for (const label of [
      'Sample history ' + ((frames - 1) % 2),
      'Secondary samples ' + (frames % 2),
    ]) {
      const raw = new Uint32Array(await renderer.readBuffer(label));
      const layout = sparseHistoryLayoutFromHeader(raw)!;
      for (let slot = 0; slot < layout.cells * layout.capacity; slot++) {
        const at = sparseHistoryAddress(layout, raw, slot);
        if (at < 0 || raw[at + 8] === 0) continue;
        expect(raw[at + 7]).not.toBe(0xffffffff);
        finite++;
      }
    }

    return finite;
  };
  try {
    await renderer.loadScene({
      name: 'Direct background',
      environmentURL: url,
      models: [cube()],
      materials: [
        {
          name: 'Green',
          color: vec3.create(),
          emission: vec3.fromValues(0, 1, 0),
        },
      ],
    });
    state.setCamera([0, 0, 5], [0, 0, 0, 1]);
    let display = await frame();
    expect(await checkHistory()).toBe(0);
    const center = (8 + 8 * 16) * 4;
    // Strict probability zero leaves finite surfaces empty even with hole filling.
    expect(Array.from(display.pixels.slice(center, center + 3))).toEqual([
      0, 0, 0,
    ]);
    for (let layer = 0; layer < 4; layer++) {
      const raw = await renderer.captureLinear(layer);
      expect(Array.from(raw.pixels.slice(0, 4))).toEqual([...sky, 0]);
    }
    state.setSettings({ pixelRenderProbability: 1 });
    display = await frame();
    expect(await checkHistory()).toBeGreaterThan(0);
    expect(Array.from(display.pixels.slice(center, center + 3))).toEqual([
      0, 255, 0,
    ]);
    // Current-frame misses can participate in edge AA, but disappear from counts
    // as soon as fresh observation generation is disabled.
    expect((await renderer.captureLinear()).pixels[3]).toBe(1);
    state.setSettings({ pixelRenderProbability: 0 });
    state.setRuntime('position', vec3.fromValues(0.04, 0, 5));
    state.cameraMoved();
    await frame();
    expect(await checkHistory()).toBeGreaterThan(0);
    expect(
      Array.from((await renderer.captureLinear()).pixels.slice(0, 4))
    ).toEqual([...sky, 0]);
    // Moving a previously sampled finite surface into this display pixel must
    // immediately hide the direct sky, even if it has no cached lighting.
    state.setRuntime('position', vec3.fromValues(0, 0, 1.1));
    state.cameraMoved();
    await frame();
    expect((await renderer.captureLinear()).pixels[0]).toBe(0);
    state.setSettings({ skybox: SkyboxType.Plain });
    state.setCamera([0, 0, 5], [0, 0, 0, 1]);
    await frame();
    expect(
      Array.from((await renderer.captureLinear()).pixels.slice(0, 4))
    ).toEqual([Math.fround(0.2), Math.fround(0.2), Math.fround(0.2), 0]);
    state.setSettings({ skybox: SkyboxType.None });
    await frame();
    expect(
      Array.from((await renderer.captureLinear()).pixels.slice(0, 4))
    ).toEqual([0, 0, 0, 0]);
    expect(await checkHistory()).toBe(0);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
    URL.revokeObjectURL(url);
  }
}, 120000);
