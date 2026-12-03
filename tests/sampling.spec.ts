import { expect, it } from 'vitest';
import { createRoot } from 'solid-js';
import { createTestState } from './support/appState';
import { createSamplingResources } from '../src/sampling/resources';
import {
  SamplingClock,
  SamplingMethod,
  unitFloat,
} from '../src/sampling/types';
import samplingWGSL from '../src/shaders/sampling';
import rng from '../src/shaders/rng';
import utils from '../src/shaders/utils';
import type { GPUContext } from '../src/gpu';
import { sobolReference } from './support/samplingReference';
import { samplingHash } from '../src/sampling/types';
import {
  createRSequenceSteps,
  rSequenceSteps,
} from '../src/sampling/rsequence';

it('constructs Roberts R1/R2 and nonrepeating full-dimensional increments', () => {
  expect(Array.from(createRSequenceSteps(1))).toEqual([0x9e3779b9]);
  expect(Array.from(createRSequenceSteps(2))).toEqual([0xc13fa9a9, 0x91e10da5]);
  expect(new Set(rSequenceSteps).size).toBe(256);
  expect([...rSequenceSteps].every((x) => (x & 1) === 1)).toBe(true);
});

it('keeps sampling time independent of accumulation age and supports reproducible restarts', () => {
  const clock = new SamplingClock();
  expect(clock.configure(712, SamplingMethod.FAST)).toBe(true);
  clock.advance(3);
  clock.advance(2);
  expect([clock.frame, clock.observationBase]).toEqual([2, 5]);
  expect(clock.configure(712, SamplingMethod.FAST)).toBe(false);
  expect([clock.frame, clock.observationBase, clock.resolvedSeed]).toEqual([
    2, 5, 712,
  ]);
  clock.restart();
  expect([clock.frame, clock.observationBase, clock.resolvedSeed]).toEqual([
    0, 0, 712,
  ]);
  clock.configure(0, SamplingMethod.FAST);
  const seed = clock.resolvedSeed;
  clock.advance(1);
  clock.configure(0, SamplingMethod.FAST);
  expect(clock.resolvedSeed).toBe(seed);
  expect(unitFloat(0xffffffff)).toBe(1 - 1 / 16777216);
  clock.frame = 0xffffffff;
  clock.advance(1);
  expect(clock.frame).toBe(0);
});

it('samples every backend on the GPU with valid marginals, strict thresholds and native domains', async () => {
  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: 'high-performance',
  });
  expect(adapter).not.toBeNull();
  const device = await adapter!.requestDevice();
  const owned = new Set<GPUBuffer | GPUTexture>();
  const gpu = {
    device,
    tagResource: (r: GPUBuffer | GPUTexture) => {
      owned.add(r);
      return r;
    },
    createUniformBuffer: (size: number, label: string) =>
      device.createBuffer({
        size,
        label,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      }),
  } as unknown as GPUContext;
  const state = createTestState();
  let dispose = () => {};
  const masks = createRoot((d) => {
    dispose = d;
    return createSamplingResources(gpu, state);
  });
  const frames = 66,
    pixels = 256,
    words = 8,
    total = frames * pixels;
  const output = device.createBuffer({
    size: total * words * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    device.pushErrorScope('validation');
    const module = device.createShaderModule({
      code: `
      ${rng}${utils}${samplingWGSL}
      @group(0) @binding(0) var<uniform> sampling:SamplingParameters;
      @group(0) @binding(1) var samplingMasks:texture_2d_array<u32>;
      @group(0) @binding(2) var<storage,read_write> result:array<vec4f>;
      const viewport=vec2u(32,8);
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
        if id.x>=256u{return;}beginSampling(vec2u(id.x%32u,id.x/32u),0u,0u,0u);
        let u=sample2D(0u);let p=sample1D(224u);let d=sampleDiffuseDirection(vec3f(0,0,1));
        let lens=sampleLensPosition(false);let triangle=sample_intriangle(u);
        let index=(id.x+sampling.sequence.y*256u)*2u;
        result[index]=vec4f(u,p,d.z);
        result[index+1u]=vec4f(dot(lens,lens),triangle,independent1D(12u));
      }`,
    });
    const info = await module.getCompilationInfo();
    expect(
      info.messages.filter((m) => m.type === 'error').map((m) => m.message)
    ).toEqual([]);
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    for (const method of [
      SamplingMethod.FAST,
      SamplingMethod.STBN,
      SamplingMethod.Stratified,
      SamplingMethod.Sobol,
      SamplingMethod.WhiteNoise,
      SamplingMethod.RSequence,
    ]) {
      state.setSettings({ randomSeed: 20250802, sampling: { method } });
      await Promise.resolve();
      await masks.ready();
      masks.clock.configure(state.store.randomSeed, method);
      masks.clock.restart();
      masks.update();
      expect(
        state.runtime.sampling.active,
        JSON.stringify(state.runtime.sampling)
      ).toBe(method);
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: masks.uniform } },
          {
            binding: 1,
            resource: masks.texture().createView({ dimension: '2d-array' }),
          },
          { binding: 2, resource: { buffer: output } },
        ],
      });
      for (let frame = 0; frame < frames; frame++) {
        masks.update();
        const encoder = device.createCommandEncoder(),
          pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(4);
        pass.end();
        device.queue.submit([encoder.finish()]);
        masks.clock.advance(1);
      }
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(output, readback);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const values = new Float32Array(readback.getMappedRange());
      const validation = await device.popErrorScope();
      expect(validation?.message).toBeUndefined();
      device.pushErrorScope('validation');
      let sx = 0,
        sy = 0,
        sp = 0,
        sz = 0,
        sr = 0,
        stx = 0,
        sty = 0,
        selected = 0;
      const histogram = Array(16).fill(0);
      for (let i = 0; i < total; i++) {
        const at = i * words,
          [x, y, p, z, r, tx, ty, control] = values.slice(at, at + 8);
        if (method === SamplingMethod.Sobol) {
          const pixel = i % pixels,
            index = Math.floor(i / pixels);
          const key = (dimension: number) =>
            samplingHash(
              20250802 ^
                Math.imul(pixel, 0x9e3779b9) ^
                Math.imul(dimension, 0x967a889b)
            );
          expect(x).toBe(sobolReference(index, 0, key(0)));
          expect(y).toBe(sobolReference(index, 1, key(1)));
        }
        if (method === SamplingMethod.RSequence) {
          const pixel = i % pixels,
            index = Math.floor(i / pixels);
          for (const [d, value] of [
            [0, x],
            [1, y],
            [224, p],
          ]) {
            const key = samplingHash(
              20250802 ^ Math.imul(pixel, 0x9e3779b9) ^ Math.imul(d, 0x967a889b)
            );
            const bits =
              (Math.imul(index, rSequenceSteps[d]) + key + 0x80000000) >>> 0;
            expect(value).toBe((bits >>> 8) / 16777216);
          }
        }
        expect(
          [x, y, p, control].every((v) => Number.isFinite(v) && v >= 0 && v < 1)
        ).toBe(true);
        expect(z).toBeGreaterThanOrEqual(0);
        expect(z).toBeLessThanOrEqual(1.000001);
        expect(r).toBeLessThanOrEqual(1.000001);
        expect(tx + ty).toBeLessThanOrEqual(1.000001);
        histogram[
          Math.min(3, Math.floor(x * 4)) + 4 * Math.min(3, Math.floor(y * 4))
        ]++;
        sx += x;
        sy += y;
        sp += p;
        sz += z;
        sr += r;
        stx += tx;
        sty += ty;
        selected += Number(p < 0.01);
      }
      readback.unmap();
      for (const mean of [sx, sy, sp, sr].map((s) => s / total))
        expect(
          Math.abs(mean - 0.5),
          SamplingMethod[method] +
            JSON.stringify({
              sx: sx / total,
              sy: sy / total,
              sp: sp / total,
              sr: sr / total,
              status: state.runtime.sampling,
            })
        ).toBeLessThan(0.025);
      expect(Math.abs(sz / total - 2 / 3), SamplingMethod[method]).toBeLessThan(
        0.025
      );
      for (const sum of [stx, sty])
        expect(Math.abs(sum / total - 1 / 3)).toBeLessThan(0.02);
      expect(
        Math.abs(selected / total - 0.01),
        SamplingMethod[method]
      ).toBeLessThan(0.003);
      expect(Math.min(...histogram)).toBeGreaterThan(750);
      expect(Math.max(...histogram)).toBeLessThan(1300);
      expect(state.runtime.sampling.active).toBe(method);
      expect(state.runtime.sampling.fallback).toBe('');
      if (
        method === SamplingMethod.Sobol ||
        method === SamplingMethod.RSequence
      ) {
        masks.clock.frame = 0;
        masks.clock.observationBase = 0xfffffff0;
        masks.update();
        const encoder = device.createCommandEncoder(),
          pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(4);
        pass.end();
        encoder.copyBufferToBuffer(output, readback);
        device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        const high = new Float32Array(readback.getMappedRange());
        for (let pixel = 0; pixel < pixels; pixel++)
          expect(high[pixel * words]).toBe(
            method === SamplingMethod.Sobol
              ? sobolReference(
                  0xfffffff0,
                  0,
                  samplingHash(20250802 ^ Math.imul(pixel, 0x9e3779b9))
                )
              : (((Math.imul(0xfffffff0, rSequenceSteps[0]) +
                  samplingHash(20250802 ^ Math.imul(pixel, 0x9e3779b9)) +
                  0x80000000) >>>
                  0) >>>
                  8) /
                  16777216
          );
        readback.unmap();
      }
    }
    expect((await device.popErrorScope())?.message).toBeUndefined();
    // A mask allocation that exceeds device limits must leave a usable sampler.
    state.setSettings({ sampling: { method: SamplingMethod.FAST } });
    const limitedGPU = {
      ...gpu,
      device: {
        queue: device.queue,
        limits: { maxTextureDimension2D: 1, maxTextureArrayLayers: 1 },
        createTexture: device.createTexture.bind(device),
      },
    } as unknown as GPUContext;
    let disposeFallback = () => {};
    const fallback = createRoot((d) => {
      disposeFallback = d;
      return createSamplingResources(limitedGPU, state);
    });
    try {
      await Promise.resolve();
      await fallback.ready();
      fallback.update();
      expect(state.runtime.sampling.active).toBe(SamplingMethod.Sobol);
      expect(state.runtime.sampling.fallback).toContain('cannot allocate');
    } finally {
      disposeFallback();
    }
    await masks.ready();
  } finally {
    dispose();
    state.disposeState();
    owned.forEach((r) => r.destroy());
    output.destroy();
    readback.destroy();
    device.destroy();
  }
}, 120000);
