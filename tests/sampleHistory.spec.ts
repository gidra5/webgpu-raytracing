import { expect, it } from 'vitest';
import { makeShaderDataDefinitions } from 'webgpu-utils';
import structs from '../src/shaders/structs';
import {
  sampleHistoryLayout,
  sampleHistoryTypes,
  sampleRetentionWGSL,
  SAMPLE_BYTES,
  validateSampleHistoryAllocation,
} from '../src/shaders/sampleHistory';
import { SampleRetention } from '../src/store';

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
    validateSampleHistoryAllocation(1920, 1080, 2, 10, limits)
  ).toThrow('per buffer');
  expect(() => validateSampleHistoryAllocation(16385, 1, 1, 1, limits)).toThrow(
    'texture dimension'
  );
});

it('matches GPU sample/history alignment, including odd viewport sizes', () => {
  for (const pixels of [1, 9, 64])
    for (const capacity of [1, 4, 7])
      for (const lens of [false, true]) {
        const layout = sampleHistoryLayout(
          pixels,
          capacity,
          false,
          0,
          undefined,
          lens
        );
        const defs = makeShaderDataDefinitions(
          structs +
            sampleHistoryTypes(pixels, capacity, false, 0, undefined, lens)
        );
        expect(defs.structs.HistorySample.size).toBe(
          SAMPLE_BYTES + (lens ? 16 : 0)
        );
        expect(defs.structs.SampleHistory.size).toBe(layout.bytes);
        expect(defs.structs.SampleHistory.fields.samples.offset).toBe(
          layout.samplesOffset
        );
        expect(defs.structs.SampleHistory.fields.heads.offset).toBe(
          layout.headsOffset
        );
        expect(layout.samplesOffset % 256).toBe(0);
      }
});

it('retains complete records deterministically with oldest, first, and uniform-priority policies', async () => {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter!.requestDevice();
  device.pushErrorScope('validation');
  const capacity = 4,
    streams = 512,
    rows = streams * 2;
  const size = rows * capacity * SAMPLE_BYTES;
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
            retainSample(&selected,&count,s); // A duplicate must not gain another slot.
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
          const offset = ((row * capacity + i) * SAMPLE_BYTES) / 4;
          const reverse = (((row + streams) * capacity + i) * SAMPLE_BYTES) / 4;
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
