import { expect, it } from 'vitest';
import { createRoot } from 'solid-js';
import { createStore } from 'solid-js/store';
import {
  apertureDistribution,
  createAperture,
  APERTURE_SIZE,
  SPECTRUM_OVERSAMPLING,
} from '../src/aperture';
import { bloomCommon } from '../src/shaders/bloom';
import { createGPU } from '../src/gpu';
import { defaultSettings, LensShape } from '../src/store';

it('uses transmission for lens rays and amplitude for diffraction pairs', () => {
  const d = apertureDistribution(new Float32Array([1, 0.25, 0, 0]), 2);
  expect(d.cdf[0]).toBeCloseTo(0.8);
  expect(d.cdf[1]).toBeCloseTo(2 / 3);
  expect(d.cdf.at(-1)).toBe(1);
  expect(d.factor).toBeCloseTo(0.45);
  expect(d.spectrum[0]).toBeCloseTo(d.factor);
  expect(() => apertureDistribution(new Float32Array(4), 2)).toThrow(
    'transmission'
  );
  expect(() =>
    apertureDistribution(new Float32Array([NaN, 1, 0, 0]), 2)
  ).toThrow('transmission');
});

it('matches an independent Fourier sum for an asymmetric aperture', () => {
  const size = 4;
  const mask = new Float32Array([
    1, 0, 0, 0, 0.25, 1, 0, 0, 0, 0.5, 1, 0, 0, 0, 0, 0,
  ]);
  const d = apertureDistribution(mask, size);
  const Z = mask.reduce((a, b) => a + b) / (size * size);
  for (const [x, y] of [
    [0, 0],
    [3, 7],
    [12, 21],
    [31, 1],
  ]) {
    let real = 0,
      imaginary = 0;
    mask.forEach((t, i) => {
      const phase =
        (-2 * Math.PI * (x * (i % size) + y * Math.floor(i / size))) /
        d.spectrumSize;
      real += (Math.sqrt(t) * Math.cos(phase)) / (size * size);
      imaginary += (Math.sqrt(t) * Math.sin(phase)) / (size * size);
    });
    expect(d.spectrum[(y * d.spectrumSize + x) * 4]).toBeCloseTo(
      (real * real + imaginary * imaginary) / Z,
      6
    );
  }
});

it('shares a loaded texture between GPU lens sampling and its diffraction PSF', async () => {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = APERTURE_SIZE;
  const context = canvas.getContext('2d')!;
  context.fillStyle = 'white';
  // A slit one texel wide and full height: asymmetric Fourier lobes.
  context.fillRect(APERTURE_SIZE / 2, 0, 1, APERTURE_SIZE);
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  let dispose = () => {};
  const aperture = createRoot((cleanup) => {
    dispose = cleanup;
    const [settings] = createStore({
      ...structuredClone(defaultSettings),
      bloom: { ...defaultSettings.bloom, enabled: true },
      camera: {
        ...defaultSettings.camera,
        lensShape: LensShape.Texture,
        apertureTexture: canvas.toDataURL(),
      },
    });
    return createAperture(gpu, settings);
  });
  try {
    await aperture.ready();
    const data = aperture.data();
    expect(data.factor).toBeCloseTo(1 / APERTURE_SIZE, 5);
    expect(data.texture.width).toBe(APERTURE_SIZE);
    gpu.device.pushErrorScope('validation');
    const dummy = gpu.createTexture(
      { width: 1, height: 1 },
      { usage: GPUTextureUsage.STORAGE_BINDING }
    );
    const output = gpu.createStorageBuffer(
      64 * 16,
      'Aperture fixture',
      GPUBufferUsage.COPY_SRC
    );
    const pipeline = gpu.computePipeline({
      shader: (x) => `
      ${aperture.sampling(x)}
      ${x.bindTexture('apertureSpectrum', 'unfilterable-float', data.spectrum)}
      ${x.bindVarBuffer('storage', 'output:array<vec4f>', output)}
      ${x.bindStorageTexture('inputImage', 'read-only', dummy, true)}
      const viewport=vec2u(32,32);
      ${bloomCommon({ ...defaultSettings.bloom, radius: 1 }, true, data.factor)}
      @compute @workgroup_size(64)
      fn main(@builtin(global_invocation_id) id:vec3u) {
        let u=vec2f((f32(id.x)+0.5)/64.0,0.25);
        let lens=aperturePosition(u,false)*2.0;
        let pair=aperturePosition(u,true)*2.0;
        output[id.x]=vec4f(lens.x,pair.x,kernel(vec2f(1,0)),kernel(vec2f(0,1)));
      }
    `,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pass.setBindGroup(0, pipeline.bindGroups[0]);
      pass.dispatchWorkgroups(1);
    });
    const readback = gpu.device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    encoder.copyBufferToBuffer(output, readback);
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    expect((await gpu.device.popErrorScope())?.message).toBeUndefined();
    const result = new Float32Array(readback.getMappedRange());
    for (let i = 0; i < 64; i++) {
      expect(result[i * 4]).toBeGreaterThanOrEqual(0);
      expect(result[i * 4]).toBeLessThan(2 / APERTURE_SIZE);
      expect(result[i * 4 + 1]).toBe(result[i * 4]);
      expect(result[i * 4 + 2]).toBeGreaterThan(0.03);
      expect(result[i * 4 + 3]).toBeLessThan(1e-10);
    }
    readback.unmap();
    readback.destroy();
    expect(data.spectrum.width).toBe(APERTURE_SIZE * SPECTRUM_OVERSAMPLING);
  } finally {
    dispose();
    gpu.dispose();
  }
}, 60000);
