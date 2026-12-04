import { expect, it } from 'vitest';
import { createRoot, createSignal } from 'solid-js';
import { createStore } from 'solid-js/store';
import { createGPU } from '../src/gpu';
import { createBloom } from '../src/bloom';
import { bloomLayout } from '../src/shaders/bloom';
import {
  BloomEstimator,
  LensShape,
  defaultSettings,
  normalizeSettings,
  classifySettings,
} from '../src/store';

it('validates bloom settings and preserves traced samples', () => {
  expect(classifySettings({ bloom: { enabled: true, radius: 3 } })).toBe(
    'display'
  );
  const settings = normalizeSettings(defaultSettings, {
    bloom: { radius: 0, samples: 100, historyFrames: 0, strength: -1 },
  });
  expect(settings.bloom).toMatchObject({
    radius: 1,
    samples: 64,
    historyFrames: 1,
    strength: 0,
  });
  for (const patch of [{ radius: NaN }, { enabled: 1 }, { estimator: 2 }])
    expect(() =>
      normalizeSettings(defaultSettings, { bloom: patch as any })
    ).toThrow();
});

async function readTexture(
  gpu: Awaited<ReturnType<typeof createGPU>>,
  texture: GPUTexture
) {
  const { width, height, depthOrArrayLayers: layers } = texture;
  const stride = Math.ceil((width * 16) / 256) * 256;
  const readback = gpu.device.createBuffer({
    size: stride * height * layers,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = gpu.device.createCommandEncoder();
    encoder.copyTextureToBuffer(
      { texture },
      { buffer: readback, bytesPerRow: stride, rowsPerImage: height },
      [width, height, layers]
    );
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(readback.getMappedRange());
    const result = new Float32Array(width * height * layers * 4);
    for (let y = 0; y < height * layers; y++)
      result.set(
        values.subarray((y * stride) / 4, (y * stride) / 4 + width * 4),
        y * width * 4
      );
    readback.unmap();
    return result;
  } finally {
    readback.destroy();
  }
}

it('converges with aperture pairs and spatial/temporal RIS, refreshes radiance, caps history, and releases bloom', async () => {
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  const width = 13,
    height = 9,
    layers = 2;
  const pixels = new Float32Array(width * height * layers * 4);
  const emitters = [
    { layer: 0, x: 4, y: 3, rgb: [12, 4, 2] },
    { layer: 0, x: 10, y: 6, rgb: [1, 3, 5] },
    { layer: 1, x: 12, y: 8, rgb: [2, 8, 4] },
    { layer: 1, x: 1, y: 2, rgb: [5, 2, 1] },
  ];
  // Raw radiance is a sum with a retained-count alpha, not normalized RGB.
  for (const e of emitters)
    pixels.set(
      [...e.rgb.map((v) => v * 4), 4],
      ((e.layer * height + e.y) * width + e.x) * 4
    );
  const input = gpu.createTexture(
    { width, height, depthOrArrayLayers: layers, data: pixels },
    { usage: GPUTextureUsage.STORAGE_BINDING }
  );
  let dispose = () => {};
  gpu.device.pushErrorScope('validation');
  const { bloom, setIndex, setSettings } = createRoot((cleanup) => {
    dispose = cleanup;
    const [settings, setSettings] = createStore(
      structuredClone(defaultSettings)
    );
    setSettings('camera', 'lensShape', LensShape.Square);
    setSettings('bloom', {
      enabled: true,
      radius: 2.5,
      samples: 64,
      historyFrames: 256,
      threshold: 0.5,
    });
    const [index, setIndex] = createSignal(0);
    return {
      bloom: createBloom(
        gpu,
        settings,
        () => ({ texture: input, normalized: false }),
        index
      ),
      setIndex,
      setSettings,
    };
  });
  try {
    const sinc = (x: number) =>
      Math.abs(x) < 1e-10 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
    const expected = new Float32Array(pixels.length);
    for (let layer = 0; layer < layers; layer++)
      for (let y = 0; y < height; y++)
        for (let x = 0; x < width; x++) {
          for (const e of emitters.filter((e) => e.layer === layer)) {
            const lum =
              e.rgb[0] * 0.2126 + e.rgb[1] * 0.7152 + e.rgb[2] * 0.0722;
            const kernel =
              (sinc((x - e.x) / 2.5) * sinc((y - e.y) / 2.5)) ** 2 / 2.5 ** 2;
            for (let c = 0; c < 3; c++)
              expected[((layer * height + y) * width + x) * 4 + c] +=
                ((e.rgb[c] * Math.max(0, lum - 0.5)) / lum) * kernel;
          }
        }
    for (const [
      estimator,
      spatialReuse,
      apertureVarianceReduction,
      temporalReuse,
    ] of [
      [BloomEstimator.ReservoirPSF, false, true, false],
      [BloomEstimator.ReservoirPSF, true, true, false],
      [BloomEstimator.ReservoirPSF, false, true, true],
      [BloomEstimator.ReservoirPSF, true, true, true],
      [BloomEstimator.AperturePair, false, true, false],
      [BloomEstimator.AperturePair, false, false, false],
    ] as const) {
      setSettings('bloom', {
        estimator,
        spatialReuse,
        apertureVarianceReduction,
        temporalReuse,
      });
      const resources = [...gpu.resources].filter((r) =>
        r.label.startsWith('Bloom ')
      );
      for (let frame = 0; frame < 256; frame++) {
        setIndex(frame % 2);
        const encoder = gpu.device.createCommandEncoder();
        bloom.encode(
          encoder,
          Math.imul(frame + 1, 747796405) >>> 0,
          frame === 0
        );
        gpu.device.queue.submit([encoder.finish()]);
      }
      expect((await gpu.device.popErrorScope())?.message).toBeUndefined();
      gpu.device.pushErrorScope('validation');
      const output = await readTexture(gpu, bloom.output()!);
      let error = 0,
        energy = 0;
      for (let i = 0; i < output.length; i++) {
        expect(Number.isFinite(output[i])).toBe(true);
        if (i % 4 === 3) {
          expect(output[i]).toBe(256);
          continue;
        }
        error += (output[i] - expected[i]) ** 2;
        energy += expected[i] ** 2;
      }
      expect(
        Math.sqrt(error / energy),
        JSON.stringify({
          estimator,
          spatialReuse,
          apertureVarianceReduction,
          temporalReuse,
        })
      ).toBeLessThan(
        estimator === BloomEstimator.AperturePair && !apertureVarianceReduction
          ? 0.22
          : 0.08
      );
      expect(
        [...gpu.resources].filter((r) => r.label.startsWith('Bloom '))
      ).toEqual(resources);
      if (temporalReuse) {
        const reservoir = [...gpu.resources].find(
          (r) => r.label === 'Bloom reservoir 1'
        ) as GPUTexture;
        const stats = await readTexture(gpu, reservoir);
        for (let i = 3; i < stats.length; i += 4) expect(stats[i]).toBe(64 * 9);
      }
      // Changing source radiance plus reset removes old bloom immediately.
      gpu.device.queue.writeTexture(
        { texture: input },
        new Float32Array(pixels.length),
        { bytesPerRow: width * 16, rowsPerImage: height },
        [width, height, layers]
      );
      setIndex(0);
      const encoder = gpu.device.createCommandEncoder();
      bloom.encode(encoder, 42, true);
      gpu.device.queue.submit([encoder.finish()]);
      const black = await readTexture(gpu, bloom.output()!);
      for (let i = 0; i < black.length; i++)
        expect(black[i]).toBe(i % 4 === 3 ? 1 : 0);
      if (temporalReuse) {
        const reservoir = [...gpu.resources].find(
          (r) => r.label === 'Bloom reservoir 0'
        ) as GPUTexture;
        const stats = await readTexture(gpu, reservoir);
        for (let i = 3; i < stats.length; i += 4) expect(stats[i]).toBe(64);
      }
      gpu.device.queue.writeTexture(
        { texture: input },
        pixels,
        { bytesPerRow: width * 16, rowsPerImage: height },
        [width, height, layers]
      );
    }
    // Reservoir history must fetch current source radiance rather than
    // retaining the previous frame's bright RGB. Disable resolved EMA so this
    // assertion isolates actual reservoir reuse.
    setSettings('bloom', {
      estimator: BloomEstimator.ReservoirPSF,
      temporalReuse: true,
      historyFrames: 1,
      samples: 8,
    });
    setIndex(0);
    let encoder = gpu.device.createCommandEncoder();
    bloom.encode(encoder, 123, true);
    gpu.device.queue.submit([encoder.finish()]);
    gpu.device.queue.writeTexture(
      { texture: input },
      new Float32Array(pixels.length),
      { bytesPerRow: width * 16, rowsPerImage: height },
      [width, height, layers]
    );
    setIndex(1);
    encoder = gpu.device.createCommandEncoder();
    bloom.encode(encoder, 456, false);
    gpu.device.queue.submit([encoder.finish()]);
    const refreshed = await readTexture(gpu, bloom.output()!);
    for (let i = 0; i < refreshed.length; i++)
      expect(refreshed[i]).toBe(i % 4 === 3 ? 1 : 0);
    const temporal = [...gpu.resources].find(
      (r) => r.label === 'Bloom reservoir 1'
    ) as GPUTexture;
    const temporalStats = await readTexture(gpu, temporal);
    for (let i = 3; i < temporalStats.length; i += 4)
      expect(temporalStats[i]).toBe(16);
    gpu.device.queue.writeTexture(
      { texture: input },
      pixels,
      { bytesPerRow: width * 16, rowsPerImage: height },
      [width, height, layers]
    );
    const interactiveErrors: number[] = [];
    for (const apertureVarianceReduction of [false, true]) {
      setSettings('bloom', {
        estimator: BloomEstimator.AperturePair,
        apertureVarianceReduction,
        samples: 8,
        historyFrames: 1,
      });
      setIndex(0);
      const encoder = gpu.device.createCommandEncoder();
      bloom.encode(encoder, 1234, true);
      gpu.device.queue.submit([encoder.finish()]);
      const output = await readTexture(gpu, bloom.output()!);
      let error = 0;
      for (let i = 0; i < output.length; i++) {
        if (i % 4 === 3) continue;
        if (apertureVarianceReduction)
          expect(output[i]).toBeGreaterThanOrEqual(0);
        error += (output[i] - expected[i]) ** 2;
      }
      interactiveErrors.push(error);
    }
    expect(interactiveErrors[1]).toBeLessThan(interactiveErrors[0] * 0.1);
    expect((await gpu.device.popErrorScope())?.message).toBeUndefined();
    expect(bloomLayout(width, height, layers).levels.at(-1)).toMatchObject({
      width: 1,
      height: 1,
    });
    setSettings('bloom', 'enabled', false);
    expect(bloom.output()).toBeUndefined();
    expect([...gpu.resources].some((r) => r.label.startsWith('Bloom '))).toBe(
      false
    );
  } finally {
    dispose();
    gpu.dispose();
  }
}, 120000);

it('compiles both bloom estimators with reconstruction and releases resized resources', async () => {
  const { createRenderer } = await import('../src/render');
  const { createTestState } = await import('./support/appState');
  const { vec3 } = await import('gl-matrix');
  const { createFace } = await import('../src/scene/geometry');
  const { facesBVH } = await import('../src/bv');
  const { ReconstructionFilter } = await import('../src/store');
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:32px;height:24px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    reconstructionOptions: {
      emaEnabled: false,
      fillHoles: false,
      diffuseLighting: false,
    },
    gi: { bouncesDepth: 1 },
    gBuffer: { samples: 1, layers: 2 },
  });
  const renderer = await createRenderer(canvas, state);
  const gpu = renderer.debugGPU!;
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    const vertices = [
      vec3.fromValues(-10, -10, -2),
      vec3.fromValues(10, -10, -2),
      vec3.fromValues(0, 10, -2),
    ];
    const faces = [
      createFace({
        idx: 0,
        materialIdx: 0,
        p0: vertices[0],
        p1: vertices[1],
        p2: vertices[2],
        points: [0, 1, 2].map((position) => ({
          position,
          normal: 0,
          texture: 0,
        })) as any,
      }),
    ];
    await renderer.loadScene({
      name: 'Bloom emitter',
      models: [
        {
          name: 'Plane',
          vertices,
          faces,
          normals: [vec3.fromValues(0, 0, 1)],
          uvs: [vec3.create()],
          bvh: facesBVH(faces, vertices),
        },
      ],
      materials: [
        {
          name: 'Emitter',
          color: vec3.create(),
          emission: vec3.fromValues(2, 4, 8),
        },
      ],
    });
    const rawHistories = [...gpu.resources].filter((r) =>
      r.label.startsWith('Sample history ')
    );
    const revision = state.runtime.historyRevision;
    gpu.device.pushErrorScope('validation');
    for (const estimator of [
      BloomEstimator.ReservoirPSF,
      BloomEstimator.AperturePair,
    ]) {
      state.setSettings({ bloom: { enabled: true, estimator, radius: 2.5 } });
      for (const reconstruction of [
        ReconstructionFilter.Box,
        ReconstructionFilter.SVGF,
        ReconstructionFilter.None,
      ]) {
        state.setSettings({
          reconstruction,
          reconstructionOptions: { emaEnabled: true, fillHoles: true },
        });
        expect(
          [...gpu.resources].filter((r) => r.label.startsWith('Bloom '))
        ).toHaveLength(estimator === BloomEstimator.ReservoirPSF ? 7 : 5);
      }
    }
    expect(
      [...gpu.resources].filter((r) => r.label.startsWith('Sample history '))
    ).toEqual(rawHistories);
    expect(state.runtime.historyRevision).toBe(revision);
    const bloomResources = [...gpu.resources].filter((r) =>
      r.label.startsWith('Bloom ')
    );
    state.setSettings({ bloom: { strength: 0.75 } });
    expect(
      [...gpu.resources].filter((r) => r.label.startsWith('Bloom '))
    ).toEqual(bloomResources);
    state.setSettings({ resolutionScale: 0.5 });
    expect(
      [...gpu.resources]
        .filter((r) => r.label.startsWith('Bloom history '))
        .map((r) => (r as GPUTexture).width)
    ).toEqual([16, 16]);
    expect((await gpu.device.popErrorScope())?.message).toBeUndefined();
    expect(errors).toEqual([]);
    state.setSettings({ bloom: { enabled: false } });
    expect([...gpu.resources].some((r) => r.label.startsWith('Bloom '))).toBe(
      false
    );
    await renderer.dispose();
    expect(renderer.memoryBytes).toBe(0);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
