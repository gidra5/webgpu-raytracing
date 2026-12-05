import { expect, it } from 'vitest';
import { createGpuBucketWorklist } from '../src/multiview/gpuWorklist';
import { pageRanges } from '../src/multiview/pages';

it.each([false, true])(
  'builds GPU-only bucket ranges across scan and page boundaries and flags invalid reservations (indirect: %s)',
  async (indirect) => {
    const adapter = await navigator.gpu.requestAdapter();
    expect(adapter).toBeTruthy();
    const device = await adapter!.requestDevice();
    device.pushErrorScope('validation');
    const work = createGpuBucketWorklist(device, 257, 1023, {
      pageLimit: 4096,
      indirect,
    });
    const input = device.createBuffer({
      size: 16 + 1023 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const read = async () => {
      const words = work.pages.size / 4;
      const staging = device.createBuffer({
        size: words * 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      try {
        const encoder = device.createCommandEncoder();
        for (const r of pageRanges(work.pages, 0, words * 4))
          encoder.copyBufferToBuffer(
            r.buffer,
            r.offset,
            staging,
            r.source,
            r.bytes
          );
        device.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        return new Uint32Array(staging.getMappedRange().slice(0));
      } finally {
        staging.destroy();
      }
    };
    const run = async (keys: number[], count = keys.length) => {
      const data = new Uint32Array(1027);
      data[0] = count;
      data.set(keys, 4);
      device.queue.writeBuffer(input, 0, data);
      const encoder = device.createCommandEncoder();
      work.encode(encoder, input);
      device.queue.submit([encoder.finish()]);
      return read();
    };
    try {
      const keys = Array.from({ length: 1023 }, (_, i) =>
        i % 7 === 0 ? 0xffffffff : (i * 167 + 19) % 257
      );
      const packed = await run(keys);
      expect(packed[0]).toBe(0);
      const starts = packed.subarray(
        work.layout.starts,
        work.layout.starts + 258
      );
      expect(starts[0]).toBe(0);
      for (let bucket = 0; bucket < 257; bucket++) {
        const expected = keys.flatMap((key, i) => (key === bucket ? [i] : []));
        const actual = Array.from(
          packed.subarray(
            work.layout.items + starts[bucket],
            work.layout.items + starts[bucket + 1]
          )
        ).sort((a, b) => a - b);
        expect(actual).toEqual(expected);
      }
      expect(packed[1]).toBe(keys.filter((k) => k !== 0xffffffff).length);
      const empty = await run([]);
      expect(empty[0]).toBe(0);
      expect(empty[1]).toBe(0);
      expect(
        Array.from(
          empty.subarray(work.layout.starts, work.layout.starts + 258)
        ).every((v) => v === 0)
      ).toBe(true);
      const invalid = await run([257, 0]);
      expect(invalid[0] & 2).toBe(2);
      expect(invalid[1]).toBe(1);
      const overflow = await run(keys, 1024);
      expect(overflow[0] & 1).toBe(1);
      expect(await device.popErrorScope()).toBeNull();
    } finally {
      input.destroy();
      work.dispose();
      device.destroy();
    }
  }
);
