import { expect, it } from 'vitest';
import { createGpuOrder } from '../src/multiview/gpuOrder';
import { pageRanges } from '../src/multiview/pages';

it('matches stable CPU lexicographic ordering across partial blocks, pages and changing GPU counts', async () => {
  const adapter = await navigator.gpu.requestAdapter();
  expect(adapter).toBeTruthy();
  const device = await adapter!.requestDevice();
  device.pushErrorScope('validation');
  const capacity = 1023,
    keyWords = 3;
  const sort = createGpuOrder(device, capacity, keyWords, { pageLimit: 8192 });
  const input = device.createBuffer({
    size: 16 + capacity * keyWords * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const data = new Uint32Array(4 + capacity * keyWords);
  for (let i = 0; i < capacity; i++)
    data.set([i % 17, (i * 7) % 31, 0], 4 + i * keyWords);
  try {
    for (const count of [1023, 0, 1, 255, 256, 257, 813]) {
      data[0] = count;
      device.queue.writeBuffer(input, 0, data);
      const encoder = device.createCommandEncoder();
      sort.encode(encoder, input);
      const staging = device.createBuffer({
        size: sort.pages.size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      for (const r of pageRanges(sort.pages, 0, sort.pages.size))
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
        const result = new Uint32Array(staging.getMappedRange());
        const expected = Array.from({ length: count }, (_, i) => i).sort(
          (a, b) => {
            for (let k = 0; k < keyWords; k++) {
              const d = data[4 + a * keyWords + k] - data[4 + b * keyWords + k];
              if (d) return d;
            }
            return a - b;
          }
        );
        expect(result[0]).toBe(0);
        expect(
          Array.from(
            result.subarray(sort.layout.sorted, sort.layout.sorted + count)
          )
        ).toEqual(expected);
        expected.forEach((source, i) =>
          expect(result[sort.layout.inverse + source]).toBe(i)
        );
      } finally {
        staging.destroy();
      }
    }
    expect(await device.popErrorScope()).toBeNull();
  } finally {
    input.destroy();
    sort.dispose();
    device.destroy();
  }
});
