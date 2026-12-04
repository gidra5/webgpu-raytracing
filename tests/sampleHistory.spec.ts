import { expect, it } from 'vitest';
import { makeShaderDataDefinitions } from 'webgpu-utils';
import structs from '../src/shaders/structs';
import {
  sampleHistoryLayout,
  sampleHistoryTypes,
  sampleRetentionWGSL,
  LOGICAL_SAMPLE_BYTES,
  STORED_SAMPLE_BYTES,
  unpackHistoryReadback,
  validateSampleHistoryAllocation,
} from '../src/shaders/sampleHistory';
import { SampleRetention } from '../src/store';

it('preserves birth ranges, HDR values, sides and lens data in column readback', () => {
  for (const lens of [false, true]) {
    const layout = sampleHistoryLayout(1, 3, false, 0, { cacheSize: 0 }, lens);
    const data = new ArrayBuffer(layout.sampleBytes * 3),
      u = new Uint32Array(data),
      f = new Float32Array(data);
    const at = (name: string, i: number) =>
      layout.sampleArrays
        .slice(
          0,
          layout.sampleArrays.findIndex((field) => field.name === name)
        )
        .reduce((sum, field) => sum + 3 * field.stride, 0) /
        4 +
      (i * layout.sampleArrays.find((field) => field.name === name)!.stride) /
        4;
    for (let i = 0; i < 3; i++) {
      u[at('births', i)] = 65536 + i;
      u.set(
        [42, i === 2 ? 0xffffffff : i === 0 ? 0x7ffffffe : 0xfffffffe],
        at('surfaces', i)
      );
      f.set([1.25, -2.5, 100000], at('positions', i));
      f.set([65536, 1e-8, 17.25], at('radiance', i));
      u.set([0xffffffff, 65537, 0, 7], at('states', i));
      if (lens) f.set([0.125, -0.75], at('lenses', i));
    }
    const unpacked = unpackHistoryReadback(data, layout, 3),
      out = new Uint32Array(unpacked),
      values = new Float32Array(unpacked);
    for (let i = 0; i < 3; i++) {
      const o = (i * layout.logicalSampleBytes) / 4;
      expect(Array.from(values.slice(o, o + 3))).toEqual([1.25, -2.5, 100000]);
      expect(out[o + 7]).toBe(i === 2 ? 0xffffffff : 0x7ffffffe);
      expect(out[o + 8]).toBe(65536 + i);
      expect(out[o + 9]).toBe(0);
      expect(values[o + 10]).toBe(1);
      expect(out[o + 11]).toBe(i === 1 ? 1 : 0);
      expect(values[o + 4]).toBe(65536);
      expect(out[o + 12]).toBe(0xffffffff);
      if (lens)
        expect(Array.from(values.slice(o + 16, o + 18))).toEqual([
          0.125, -0.75,
        ]);
    }
    const fields = makeShaderDataDefinitions(
      structs + sampleHistoryTypes(1, 3, false, 0, { cacheSize: 0 }, lens, true)
    ).structs.SampleHistory.fields;
    expect(fields.geometry).toBeUndefined();
    expect(fields.weight).toBeUndefined();
  }
});

it('validates histories against device limits without application budgets', () => {
  const limits = {
    maxTextureDimension2D: 16384,
    maxBufferSize: 2147483644,
    maxStorageBufferBindingSize: 2147483644,
  };
  const allocation = validateSampleHistoryAllocation(1920, 1080, 2, 8, limits);
  expect(allocation.totalBytes).toBeGreaterThan(2.25 * 1024 ** 3);
  expect(allocation.totalBytes).toBeLessThan(4 * 1024 ** 3);
  expect(() =>
    validateSampleHistoryAllocation(1920, 1080, 2, 16, limits)
  ).toThrow('per buffer');
  expect(() => validateSampleHistoryAllocation(16385, 1, 1, 1, limits)).toThrow(
    'texture dimension'
  );
});

it('matches GPU sample/history alignment, including odd viewport sizes', () => {
  for (const pixels of [1, 9, 64])
    for (const capacity of [1, 4, 7])
      for (const lens of [false, true])
        for (const reservoir of [false, true]) {
          const layout = sampleHistoryLayout(
            pixels,
            capacity,
            false,
            0,
            undefined,
            lens,
            reservoir
          );
          const defs = makeShaderDataDefinitions(
            structs +
              sampleHistoryTypes(
                pixels,
                capacity,
                false,
                0,
                undefined,
                lens,
                false,
                reservoir
              )
          );
          expect(defs.structs.HistorySample.size).toBe(
            LOGICAL_SAMPLE_BYTES + (lens ? 16 : 0)
          );
          expect(defs.structs.SampleHistory.size).toBe(layout.bytes);
          expect(layout.sampleBytes).toBe(
            STORED_SAMPLE_BYTES + (lens ? 8 : 0) + (reservoir ? 4 : 0)
          );
          expect(Boolean(defs.structs.SampleHistory.fields.priorities)).toBe(
            reservoir
          );
          expect(defs.structs.SampleHistory.fields.samples).toBeUndefined();
          expect(defs.structs.SampleHistory.fields.geometry).toBeUndefined();
          expect(defs.structs.SampleHistory.fields.heads).toBeUndefined();
          for (const field of layout.sampleArrays)
            expect(defs.structs.SampleHistory.fields[field.name].offset).toBe(
              field.offset
            );
        }
});

it('retains complete records deterministically with oldest, first, and uniform-priority policies', async () => {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter!.requestDevice();
  device.pushErrorScope('validation');
  const capacity = 4,
    streams = 512,
    rows = streams * 2;
  const size = rows * capacity * LOGICAL_SAMPLE_BYTES;
  const output = device.createBuffer({
    size,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    for (const policy of [
      SampleRetention.ReplaceOldest,
      SampleRetention.KeepFirst,
      SampleRetention.UniformReservoir,
    ]) {
      const module = device.createShaderModule({
        code: `
        ${structs}${sampleHistoryTypes(1, capacity)}${sampleRetentionWGSL(capacity, policy)}
        @group(0) @binding(0) var<storage,read_write> output:array<HistorySample>;
        @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) {
          if id.x>=${rows}u{return;}
          var selected:array<HistorySample,${capacity}>;var count=0u;
          for(var i=0u;i<32u;i++) {
            let j=select(i,31u-i,id.x>=${streams}u);
            let s=HistorySample(vec3f(f32(j)+0.25,12.5,2),7u,vec3f(f32(j),1,2),3u,j+1u,(id.x%${streams}u)*32u+j,1.0,1u);
            retainSample(&selected,&count,s);

          }
          for(var i=0u;i<${capacity}u;i++){output[id.x*${capacity}u+i]=selected[i];}
        }
      `,
      });
      const pipeline = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: output } }],
      });
      const encoder = device.createCommandEncoder(),
        pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(rows / 64);
      pass.end();
      encoder.copyBufferToBuffer(output, readback);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const bytes = readback.getMappedRange(),
        u = new Uint32Array(bytes),
        f = new Float32Array(bytes);
      const histogram = Array(32).fill(0);
      for (let row = 0; row < streams; row++) {
        const births: number[] = [];
        for (let i = 0; i < capacity; i++) {
          const offset = ((row * capacity + i) * LOGICAL_SAMPLE_BYTES) / 4;
          const reverse =
            (((row + streams) * capacity + i) * LOGICAL_SAMPLE_BYTES) / 4;
          expect(u[offset + 8]).toBe(u[reverse + 8]);
          expect(u[offset + 9]).toBe(u[reverse + 9]);
          expect(f[offset]).toBe(u[offset + 8] - 1 + 0.25);
          expect(f[offset + 4]).toBe(u[offset + 8] - 1);
          expect(f[offset + 10]).toBe(1);
          births.push(u[offset + 8]);
          histogram[u[offset + 8] - 1]++;
        }
        if (policy === SampleRetention.ReplaceOldest)
          expect(births).toEqual([32, 31, 30, 29]);
        if (policy === SampleRetention.KeepFirst)
          expect(births).toEqual([1, 2, 3, 4]);
      }
      if (policy === SampleRetention.UniformReservoir) {
        // Across independent streams, all ages should have a similar chance.
        for (const frequency of histogram)
          expect(frequency).toBeGreaterThan(30);
        for (const frequency of histogram) expect(frequency).toBeLessThan(100);
      }
      readback.unmap();
    }
    expect(await device.popErrorScope()).toBeNull();
  } finally {
    output.destroy();
    readback.destroy();
    device.destroy();
  }
});

it('limits fresh growth to N while replacement preserves an inherited overfull population', async () => {
  const adapter = await navigator.gpu.requestAdapter(),
    device = await adapter!.requestDevice();
  const capacity = 4,
    nominal = 2,
    initialCounts = [0, 3, 4],
    size = initialCounts.length * capacity * LOGICAL_SAMPLE_BYTES;
  const output = device.createBuffer({
    size,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const read = device.createBuffer({
    size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const priority = (birth: number) => birth * 7919;
  const rank = (birth: number) => {
    let x =
      (priority(birth) ^ (Math.imul(birth, 747796405) + 2891336453)) >>> 0;
    x = Math.imul(x ^ (x >>> 16), 2246822519) >>> 0;
    x = Math.imul(x ^ (x >>> 13), 3266489917) >>> 0;
    return (x ^ (x >>> 16)) >>> 0;
  };
  device.pushErrorScope('validation');
  try {
    for (const policy of [
      SampleRetention.KeepFirst,
      SampleRetention.ReplaceOldest,
      SampleRetention.UniformReservoir,
    ]) {
      const module = device.createShaderModule({
        code: /*wgsl*/ `
        ${structs}${sampleHistoryTypes(1, capacity)}${sampleRetentionWGSL(capacity, policy, nominal)}
        @group(0) @binding(0) var<storage,read_write> output:array<HistorySample>;
        fn observation(birth:u32)->HistorySample{return HistorySample(vec3f(f32(birth),2,3),7u,vec3f(f32(birth),1,2),3u,birth,birth*7919u,1,1u);}
        @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3u){
          let inherited=array<u32,3>(0u,3u,4u);var selected:array<HistorySample,${capacity}>;var count=0u;
          for(var i=0u;i<inherited[id.x];i++){retainSample(&selected,&count,observation(10u+i));}
          for(var i=100u;i<110u;i++){retainFreshSample(&selected,&count,observation(i));}
          for(var i=0u;i<${capacity}u;i++){output[id.x*${capacity}u+i]=selected[i];}
        }
      `,
      });
      const pipeline = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: output } }],
      });
      const encoder = device.createCommandEncoder(),
        pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(3);
      pass.end();
      encoder.copyBufferToBuffer(output, read);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const words = new Uint32Array(read.getMappedRange());
      for (let row = 0; row < initialCounts.length; row++) {
        const compare = (a: number, b: number) =>
          policy === SampleRetention.KeepFirst
            ? a - b
            : policy === SampleRetention.ReplaceOldest
              ? b - a
              : rank(a) - rank(b) || a - b;
        let expected = Array.from(
          { length: initialCounts[row] },
          (_, i) => 10 + i
        ).sort(compare);
        for (let birth = 100; birth < 110; birth++)
          expected = [...expected, birth]
            .sort(compare)
            .slice(0, Math.max(expected.length, nominal));
        const births = Array.from(
          { length: capacity },
          (_, i) => words[(row * capacity + i) * 12 + 8]
        ).filter(Boolean);
        expect(births).toEqual(expected);
        expect(births.length).toBe(Math.max(initialCounts[row], nominal));
      }
      read.unmap();
    }
    expect(await device.popErrorScope()).toBeNull();
  } finally {
    output.destroy();
    read.destroy();
    device.destroy();
  }
});
