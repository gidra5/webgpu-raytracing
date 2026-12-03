import { expect, it } from 'vitest';
import { mat4 } from 'gl-matrix';
import { createGPU } from '../src/gpu';
import { spatialShader } from '../src/shaders/reconstruction';
import {
  ReconstructionFilter as Filter,
  defaultReconstructionOptions,
} from '../src/store';

it('normalizes spatial kernels at image borders and prevents cross-surface bleeding', async () => {
  const canvas = document.createElement('canvas');
  canvas.width = 8;
  canvas.height = 4;
  const gpu = await createGPU(canvas.getContext('webgpu')!);
  const device = gpu.device;
  try {
    const pixels = new Float32Array(8 * 4 * 4),
      geometry = new ArrayBuffer(8 * 4 * 64);
    const floats = new Float32Array(geometry),
      words = new Uint32Array(geometry);
    for (let i = 0; i < 32; i++) {
      const right = i % 8 >= 4;
      pixels.set([right ? 4 : 1, right ? 4 : 1, right ? 4 : 1, 1], i * 4);
      floats.set([0, 0, 1, 1], i * 16 + 4);
      floats.set([i % 8, Math.floor(i / 8), -2], i * 16 + 8);
      words[i * 16 + 11] = right ? 1 : 0;
      floats.set([0, 0, 1, 0], i * 16 + 12);
    }
    const input = gpu.createTexture(
      { width: 8, height: 4, depthOrArrayLayers: 1, data: pixels },
      { usage: GPUTextureUsage.STORAGE_BINDING }
    );
    const output = gpu.createTexture(
      { width: 8, height: 4, depthOrArrayLayers: 1 },
      { usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC }
    );
    const history = gpu.createStorageBuffer(
      geometry.byteLength,
      'Spatial geometry',
      GPUBufferUsage.COPY_DST
    );
    gpu.writeBuffer(history, 0, geometry);
    const camera = gpu.createUniformBuffer(64);
    gpu.writeBuffer(camera, 0, mat4.create() as Float32Array);
    for (const filter of [
      Filter.Box,
      Filter.Tent,
      Filter.Gaussian,
      Filter.Bilateral,
      Filter.Atrous,
      Filter.SVGF,
      Filter.ASVGF,
    ]) {
      device.pushErrorScope('validation');
      device.queue.writeTexture(
        { texture: input },
        pixels,
        { bytesPerRow: 8 * 16, rowsPerImage: 4 },
        [8, 4, 1]
      );
      const p = gpu.computePipeline({
        shader: (x) => `
        ${x.bindStorageTexture('inputImage', 'read-only', input, true)}
        ${x.bindStorageTexture('outputImage', 'write-only', output, true)}
        ${x.bindVarBuffer('read-only-storage', 'currentReconstruction:array<ReconstructionPixel>', history)}
        ${x.bindVarBuffer('uniform', 'filterView:mat4x4f', camera)}
        ${spatialShader(filter, 1)}
      `,
      });
      const encoder = device.createCommandEncoder();
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(p.pipeline);
        pass.setBindGroup(0, p.bindGroups[0]);
        pass.dispatchWorkgroups(1, 1, 1);
      });
      const buffer = device.createBuffer({
        size: 4 * 256,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      encoder.copyTextureToBuffer(
        { texture: output },
        { buffer, bytesPerRow: 256 },
        [8, 4, 1]
      );
      device.queue.submit([encoder.finish()]);
      await buffer.mapAsync(GPUMapMode.READ);
      const values = new Float32Array(buffer.getMappedRange());
      expect([...values].every(Number.isFinite)).toBe(true);
      expect(values[0]).toBeCloseTo(1, 5);
      expect(values[7 * 4]).toBeCloseTo(4, 5);
      if (filter >= Filter.Bilateral) {
        expect(values[3 * 4]).toBeCloseTo(1, 5);
        expect(values[4 * 4]).toBeCloseTo(4, 5);
      } else {
        expect(values[3 * 4]).toBeGreaterThan(1);
        expect(values[4 * 4]).toBeLessThan(4);
      }
      buffer.unmap();
      buffer.destroy();
      if (filter < Filter.Bilateral) {
        const impulse = new Float32Array(8 * 4 * 4);
        impulse[(4 + 2 * 8) * 4] = 1;
        device.queue.writeTexture(
          { texture: input },
          impulse,
          { bytesPerRow: 8 * 16, rowsPerImage: 4 },
          [8, 4, 1]
        );
        const impulseEncoder = device.createCommandEncoder();
        gpu.computePass(impulseEncoder, {}, (pass) => {
          pass.setPipeline(p.pipeline);
          pass.setBindGroup(0, p.bindGroups[0]);
          pass.dispatchWorkgroups(1, 1, 1);
        });
        const impulseReadback = device.createBuffer({
          size: 4 * 256,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        impulseEncoder.copyTextureToBuffer(
          { texture: output },
          { buffer: impulseReadback, bytesPerRow: 256 },
          [8, 4, 1]
        );
        device.queue.submit([impulseEncoder.finish()]);
        await impulseReadback.mapAsync(GPUMapMode.READ);
        const response = new Float32Array(impulseReadback.getMappedRange());
        for (let y = 0; y < 4; y++)
          for (let x = 0; x < 8; x++)
            if (Math.abs(x - 4) > 1 || Math.abs(y - 2) > 1)
              expect(response[y * 64 + x * 4]).toBe(0);
        expect(response[2 * 64 + 4 * 4]).toBeGreaterThanOrEqual(1 / 9 - 1e-6);
        impulseReadback.unmap();
        impulseReadback.destroy();
      }
      expect(await device.popErrorScope()).toBeNull();
    }
  } finally {
    gpu.dispose();
  }
}, 60000);

it('fills unsampled pixels from their visible surface without filling real black detail', async () => {
  const canvas = document.createElement('canvas');
  const gpu = await createGPU(canvas.getContext('webgpu')!);
  const { device } = gpu;
  const width = 12,
    height = 8,
    layers = 2;
  try {
    const pixels = new Float32Array(width * height * layers * 4);
    const records = new ArrayBuffer(width * height * layers * 64),
      floats = new Float32Array(records),
      words = new Uint32Array(records);
    const expected = (x: number, l: number) =>
      x < 6 ? (l === 0 ? 1 : 0.5) : l === 0 ? 0.25 : 3;
    const hole = (x: number, y: number) =>
      (x === 5 && y === 4) || (x >= 1 && x <= 2 && y >= 3 && y <= 4);
    for (let l = 0; l < layers; l++)
      for (let y = 0; y < height; y++)
        for (let x = 0; x < width; x++) {
          const idx = x + y * width + l * width * height;
          const value =
            x === 8 && y === 2
              ? 0
              : expected(x, l) + (x === 9 && y === 6 ? 0.13 : 0);
          pixels.set(
            hole(x, y) ? [0, 0, 0, -1] : [value, value, value, 0],
            idx * 4
          );
          floats.set(
            [
              0,
              0,
              0,
              hole(x, y) ? -1 : 0,
              0,
              0,
              hole(x, y) ? 0 : 1,
              1,
              x,
              y,
              -2 - l,
              0,
              0,
              0,
              1,
              0,
            ],
            idx * 16
          );
          words[idx * 16 + 11] = x < 6 ? 0 : 1;
        }
    const textures = [0, 1].map((i) =>
      gpu.createTexture(
        {
          width,
          height,
          depthOrArrayLayers: layers,
          ...(i === 0 ? { data: pixels } : {}),
        },
        { usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC }
      )
    );
    const geometry = gpu.createStorageBuffer(
      records.byteLength,
      'Anchored geometry',
      GPUBufferUsage.COPY_DST
    );
    gpu.writeBuffer(geometry, 0, records);
    const camera = gpu.createUniformBuffer(64);
    gpu.writeBuffer(camera, 0, mat4.create() as Float32Array);
    for (const filter of [
      Filter.Bilateral,
      Filter.Atrous,
      Filter.SVGF,
      Filter.ASVGF,
    ]) {
      device.pushErrorScope('validation');
      device.queue.writeTexture(
        { texture: textures[0] },
        pixels,
        { bytesPerRow: width * 16, rowsPerImage: height },
        [width, height, layers]
      );
      const encoder = device.createCommandEncoder();
      const steps = filter === Filter.Bilateral ? [1] : [1, 2, 4, 8];
      for (const [i, step] of steps.entries()) {
        const p = gpu.computePipeline({
          shader: (x) => `
          ${x.bindStorageTexture('inputImage', 'read-only', textures[i % 2], true)}
          ${x.bindStorageTexture('outputImage', 'write-only', textures[(i + 1) % 2], true)}
          ${x.bindVarBuffer('read-only-storage', 'currentReconstruction:array<ReconstructionPixel>', geometry)}
          ${x.bindVarBuffer('uniform', 'filterView:mat4x4f', camera)}
          ${spatialShader(filter, step, { ...defaultReconstructionOptions, fillHoles: true }, true)}
        `,
        });
        gpu.computePass(encoder, {}, (pass) => {
          pass.setPipeline(p.pipeline);
          pass.setBindGroup(0, p.bindGroups[0]);
          pass.dispatchWorkgroups(
            Math.ceil(width / 8),
            Math.ceil(height / 8),
            layers
          );
        });
      }
      const buffer = device.createBuffer({
        size: 256 * height * layers,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      encoder.copyTextureToBuffer(
        { texture: textures[steps.length % 2] },
        { buffer, bytesPerRow: 256, rowsPerImage: height },
        [width, height, layers]
      );
      device.queue.submit([encoder.finish()]);
      await buffer.mapAsync(GPUMapMode.READ);
      const result = new Float32Array(buffer.getMappedRange());
      for (let l = 0; l < layers; l++)
        for (let y = 0; y < height; y++)
          for (let x = 0; x < width; x++) {
            const idx = (y + l * height) * 64 + x * 4;
            expect(result[idx]).toBeCloseTo(
              hole(x, y)
                ? expected(x, l)
                : pixels[(x + y * width + l * width * height) * 4],
              4
            );
            expect(result[idx + 3]).toBeGreaterThanOrEqual(0);
          }
      buffer.unmap();
      buffer.destroy();
      expect(await device.popErrorScope()).toBeNull();
    }
  } finally {
    gpu.dispose();
  }
}, 60000);
