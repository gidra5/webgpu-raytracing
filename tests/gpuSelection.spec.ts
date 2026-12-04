import { expect, it } from 'vitest';
import { createGpuBucketWorklist } from '../src/multiview/gpuWorklist';
import { createGpuBucketSelection } from '../src/multiview/gpuSelection';
import { pageRanges } from '../src/multiview/pages';

it('selects bounded semantic ranks independently of scatter order and without dense bucket payloads', async () => {
  const adapter = await navigator.gpu.requestAdapter();
  expect(adapter).toBeTruthy();
  const device = await adapter!.requestDevice();
  device.pushErrorScope('validation');
  const buckets = 257,
    capacity = 2047;
  const work = createGpuBucketWorklist(device, buckets, capacity, {
      pageLimit: 8192,
    }),
    selection = createGpuBucketSelection(device, work, { pageLimit: 8192 });
  const input = device.createBuffer({
      size: 16 + capacity * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }),
    limits = device.createBuffer({
      size: buckets * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  const keys = Array.from({ length: capacity }, (_, i) =>
    i % 7 === 0 ? 0xffffffff : i % 3 === 0 ? 0 : (i * 137 + 17) % buckets
  );
  const caps = Uint32Array.from({ length: buckets }, (_, i) =>
    i === 0 ? 64 : i % 4
  );
  device.queue.writeBuffer(
    input,
    0,
    new Uint32Array([capacity, 0, 0, 0, ...keys])
  );
  device.queue.writeBuffer(limits, 0, caps);
  try {
    for (let repetition = 0; repetition < 3; repetition++) {
      const encoder = device.createCommandEncoder();
      work.encode(encoder, input);
      selection.encode(encoder, input, limits);
      const staging = device.createBuffer({
        size: selection.pages.size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      for (const r of pageRanges(selection.pages, 0, selection.pages.size))
        encoder.copyBufferToBuffer(
          r.buffer,
          r.offset,
          staging,
          r.source,
          r.bytes
        );
      device.queue.submit([encoder.finish()]);
      try {
        await staging.mapAsync(GPUMapMode.READ);
        const data = new Uint32Array(staging.getMappedRange());
        expect(data[0]).toBe(0);
        let expectedTotal = 0;
        for (let b = 0; b < buckets; b++) {
          const expected = keys
            .flatMap((key, i) => (key === b ? [i] : []))
            .slice(0, caps[b]);
          expectedTotal += expected.length;
          const start = data[selection.layout.starts + b],
            end = data[selection.layout.starts + b + 1];
          expect(
            Array.from(
              data.subarray(
                selection.layout.winners + start,
                selection.layout.winners + end
              )
            )
          ).toEqual(expected);
        }
        expect(data[1]).toBe(expectedTotal);
      } finally {
        staging.destroy();
      }
    }
    expect(await device.popErrorScope()).toBeNull();
  } finally {
    input.destroy();
    limits.destroy();
    selection.dispose();
    work.dispose();
    device.destroy();
  }
});
