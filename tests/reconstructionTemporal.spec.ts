import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { temporalShader, spatialShader } from '../src/shaders/reconstruction';
import {
  ReconstructionFilter as Filter,
  defaultReconstructionOptions,
} from '../src/store';

it('denoises frozen samples, preserves deterministic detail, and adapts temporal history', async () => {
  const canvas = document.createElement('canvas');
  const gpu = await createGPU(canvas.getContext('webgpu')!);
  const device = gpu.device;
  try {
    const size = 4,
      count = size * size;
    const raw = gpu.createTexture(
      {
        width: size,
        height: size,
        depthOrArrayLayers: 1,
        data: new Float32Array(count * 4)
          .fill(4)
          .map((x, i) => (i % 4 === 3 ? 1 : x)),
      },
      { usage: GPUTextureUsage.STORAGE_BINDING }
    );
    const output = gpu.createTexture(
      { width: size, height: size, depthOrArrayLayers: 1 },
      { usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC }
    );
    const previous = gpu.createStorageBuffer(
        count * 64,
        'Previous temporal data',
        GPUBufferUsage.COPY_DST
      ),
      current = gpu.createStorageBuffer(
        count * 64,
        'Current temporal data',
        GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      );
    const probeValues = new Float32Array(2 * 2 * 5 * 4);
    const probes = gpu.createTexture(
      { width: 2, height: 2, depthOrArrayLayers: 5 },
      { usage: GPUTextureUsage.STORAGE_BINDING }
    );
    for (const [
      filter,
      gradient,
      oldObject,
      expected,
      frozenNoise = 0,
      transport = 0,
      missing = 0,
      historyLimit = 32,
      sourceConfidence = 0,
    ] of [
      [Filter.SVGF, 0, 0, 4, 0, 0, 0, 32, 1],
      [Filter.SVGF, 0, 0, 1 + 3 / 11, 0, 0, 0, 32, 2],
      [Filter.SVGF, 0, 0, 4, 0, 0, 0, 32, 3],
      [Filter.SVGF, 0, 0, 4, 0, 0, 0, 32, 4],
      [Filter.SVGF, 0, 0, 1 + 3 / 11],
      [Filter.ASVGF, 0, 0, 1 + 3 / 11],
      [Filter.ASVGF, 1, 0, 4],
      [Filter.SVGF, 0, 1, 4],
      [Filter.SVGF, 0, 0, 4, 0, 0, 0, 1],
      [Filter.Atrous, 0, 0, 0, 1],
      [Filter.SVGF, 0, 0, 0, 1],
      [Filter.ASVGF, 0, 0, 0, 1],
      [Filter.SVGF, 0, 0, 0, 2],
      [Filter.ASVGF, 0, 0, 0, 1, 1],
      [Filter.SVGF, 0, 0, 1, 0, 0, 1],
      [Filter.SVGF, 0, 1, 0, 0, 0, 1],
    ]) {
      const history = new ArrayBuffer(count * 64),
        floats = new Float32Array(history),
        words = new Uint32Array(history);
      for (let i = 0; i < count; i++) {
        floats.set(
          [
            1,
            1,
            1,
            0.1,
            1,
            1,
            10,
            1,
            (i % size) + 0.5,
            Math.floor(i / size) + 0.5,
            -2,
            0,
            0,
            0,
            1,
            0,
          ],
          i * 16
        );
        words[i * 16 + 11] = oldObject;
      }
      if (frozenNoise) {
        const pixels = new Float32Array(count * 4);
        for (let i = 0; i < count; i++) {
          const lum = ((i % size) + Math.floor(i / size)) % 2 === 0 ? 1 : 4;
          pixels.set([lum, lum, lum, 1], i * 4);
          // A frozen noisy mean has zero temporal variance, even after many
          // frames. It still needs spatial denoising.
          floats.set([lum, lum, lum, 0, lum, lum * lum, 20, 1], i * 16);
        }
        device.queue.writeTexture(
          { texture: raw },
          pixels,
          { bytesPerRow: size * 16, rowsPerImage: size },
          [size, size, 1]
        );
      }
      if (missing) {
        device.queue.writeTexture(
          { texture: raw },
          new Float32Array(count * 4),
          { bytesPerRow: size * 16, rowsPerImage: size },
          [size, size, 1]
        );
        const anchors = history.slice(0),
          values = new Float32Array(anchors),
          ids = new Uint32Array(anchors);
        for (let i = 0; i < count; i++) {
          values.set([0, 0, 0, -1, 0, 0, 0, 1], i * 16);
          ids[i * 16 + 11] = 0;
        }
        gpu.writeBuffer(current, 0, anchors);
      }
      gpu.writeBuffer(previous, 0, history);
      for (let i = 0; i < 4; i++) {
        probeValues.set(
          [(i % 2) * 3 + 0.5, Math.floor(i / 2) * 3 + 0.5, -2, 0],
          i * 4
        );
        probeValues[(3 * 4 + i) * 4 + 3] = gradient;
      }
      device.queue.writeTexture(
        { texture: probes },
        probeValues,
        { bytesPerRow: 32, rowsPerImage: 2 },
        [2, 2, 5]
      );
      device.pushErrorScope('validation');
      const pipeline = gpu.computePipeline({
        shader: (x) => `
        struct GIState{updates:u32,lastUpdate:u32,owner:u32,flags:u32}
        struct HistorySample{gi:GIState,position:vec3f,objectIdx:u32,birth:u32,faceIdx:u32,frontFace:u32,contribution:vec3f,weight:f32}
        const SAMPLE_CAPACITY=${frozenNoise === 2 || sourceConfidence === 4 ? 4 : 1}u;const MISS_OBJECT=0xffffffffu;
        const viewport=vec2u(4);const viewportf=vec2f(viewport);
        const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));
        const previousViewInvMatrix=viewMatrix;
        struct Model{inverseWorld:mat4x4f} const models=array<Model,1>(Model(viewMatrix));
        struct Face{plane:vec3f} const faces=array<Face,1>(Face(vec3f(0,0,1)));
        struct Frame{counter:u32} const frame=Frame(1u);
        fn fixtureGeometry(slot:u32)->HistorySample{let bucket=slot/SAMPLE_CAPACITY;return HistorySample(GIState(10u,1u,0u,0u),vec3f(f32(bucket%4u)+0.5,f32(bucket/4u)+0.5,-2),0u,${missing ? 0 : 1}u,0u,1u,vec3f(0),1.0);}
        ${!transport ? 'fn loadCurrentGeometry(slot:u32)->HistorySample{return fixtureGeometry(slot);}' : ''}
        fn loadCurrentSample(slot:u32)->HistorySample{var s=fixtureGeometry(slot);let bucket=slot/SAMPLE_CAPACITY;s.contribution=textureLoad(rawImage,vec2u(bucket%4u,bucket/4u),0).rgb;return s;}
        fn loadPreviousSample(slot:u32)->HistorySample{var s=fixtureGeometry(slot);s.birth=${sourceConfidence === 2 || (!sourceConfidence && !frozenNoise) ? 42 : 1}u;s.contribution=vec3f(1);return s;}
        fn projectHistorySampleInView(s:HistorySample,m:mat4x4f)->vec3f{return vec3f(s.position.xy,2);}
        ${x.bindVarBuffer('read-only-storage', 'previousReconstruction:array<ReconstructionPixel>', previous)}
        ${x.bindVarBuffer('storage', 'currentReconstruction:array<ReconstructionPixel>', current)}
        ${x.bindStorageTexture('rawImage', 'read-only', raw, true)}
        ${x.bindStorageTexture('outputImage', 'write-only', output, true)}
        ${filter === Filter.ASVGF ? x.bindStorageTexture('probes', 'read-only', probes, true) : ''}
        ${temporalShader(filter, Boolean(transport), sourceConfidence < 3, Boolean(missing), { ...defaultReconstructionOptions, maxHistory: historyLimit }, sourceConfidence >= 3 ? 'gi' : 'mc')}
      `,
      });
      const readback = device.createBuffer({
        size: count * 64,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      const encoder = device.createCommandEncoder();
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(pipeline.pipeline);
        pass.setBindGroup(0, pipeline.bindGroups[0]);
        pass.dispatchWorkgroups(1, 1, 1);
      });
      encoder.copyBufferToBuffer(current, readback);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const result = new Float32Array(readback.getMappedRange());
      expect([...result].every(Number.isFinite)).toBe(true);
      for (let i = 0; i < count; i++) {
        const noisy = ((i % size) + Math.floor(i / size)) % 2 === 0 ? 1 : 4;
        expect(result[i * 16]).toBeCloseTo(frozenNoise ? noisy : expected, 4);
        if (frozenNoise === 1) expect(result[i * 16 + 3]).toBeGreaterThan(1);
        if (frozenNoise === 2) expect(result[i * 16 + 3]).toBeCloseTo(0, 5);
        if (missing && oldObject !== 0) expect(result[i * 16 + 3]).toBe(-1);
        else expect(result[i * 16 + 3]).toBeGreaterThanOrEqual(0);
        if (gradient === 1 || oldObject !== 0)
          expect(result[i * 16 + 6]).toBeCloseTo(
            missing && oldObject !== 0 ? 0 : 1
          );
      }
      const first = result.slice();
      readback.unmap();
      if (sourceConfidence) {
        const count = sourceConfidence === 1 ? 1 : 11;
        expect(first[6]).toBeCloseTo(count, 4);
        for (let repeat = 0; repeat < 3; repeat++) {
          const repeatEncoder = device.createCommandEncoder();
          repeatEncoder.copyBufferToBuffer(current, previous);
          gpu.computePass(repeatEncoder, {}, (pass) => {
            pass.setPipeline(pipeline.pipeline);
            pass.setBindGroup(0, pipeline.bindGroups[0]);
            pass.dispatchWorkgroups(1, 1, 1);
          });
          repeatEncoder.copyBufferToBuffer(current, readback);
          device.queue.submit([repeatEncoder.finish()]);
          await readback.mapAsync(GPUMapMode.READ);
          const repeated = new Float32Array(readback.getMappedRange());
          expect(repeated[6]).toBeCloseTo(count, 4);
          expect(repeated[0]).toBeCloseTo(first[0], 4);
          expect(repeated[3]).toBeCloseTo(first[3], 5);
          readback.unmap();
        }
      }
      readback.destroy();
      if (frozenNoise) {
        const scratch = gpu.createTexture(
          { width: size, height: size, depthOrArrayLayers: 1 },
          { usage: GPUTextureUsage.STORAGE_BINDING }
        );
        const camera = gpu.createUniformBuffer(64);
        gpu.writeBuffer(
          camera,
          0,
          new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
        );
        const spatialEncoder = device.createCommandEncoder();
        for (const [iteration, step] of [1, 2, 4, 8].entries()) {
          const p = gpu.computePipeline({
            shader: (x) => `
            ${x.bindStorageTexture('inputImage', 'read-only', iteration % 2 === 0 ? output : scratch, true)}
            ${x.bindStorageTexture('outputImage', 'write-only', iteration % 2 === 0 ? scratch : output, true)}
            ${x.bindVarBuffer('read-only-storage', 'currentReconstruction:array<ReconstructionPixel>', current)}
            ${x.bindVarBuffer('uniform', 'filterView:mat4x4f', camera)}
            ${spatialShader(filter, step)}
          `,
          });
          gpu.computePass(spatialEncoder, {}, (pass) => {
            pass.setPipeline(p.pipeline);
            pass.setBindGroup(0, p.bindGroups[0]);
            pass.dispatchWorkgroups(1, 1, 1);
          });
        }
        const filtered = device.createBuffer({
          size: size * 256,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        spatialEncoder.copyTextureToBuffer(
          { texture: output },
          { buffer: filtered, bytesPerRow: 256 },
          [size, size, 1]
        );
        device.queue.submit([spatialEncoder.finish()]);
        await filtered.mapAsync(GPUMapMode.READ);
        const denoised = new Float32Array(filtered.getMappedRange());
        let mse = 0;
        for (let y = 0; y < size; y++)
          for (let x = 0; x < size; x++)
            mse += (denoised[y * 64 + x * 4] - 2.5) ** 2 / count;
        if (frozenNoise === 2)
          expect(mse).toBeCloseTo(2.25, 4); // Consistent samples identify real contrast.
        else expect(mse).toBeLessThan(0.25); // Require >88% noise reduction (raw MSE: 2.25).
        filtered.unmap();
        filtered.destroy();
        scratch.destroy();
        camera.destroy();
      }
      expect(await device.popErrorScope()).toBeNull();
    }
  } finally {
    gpu.dispose();
  }
}, 60000);
