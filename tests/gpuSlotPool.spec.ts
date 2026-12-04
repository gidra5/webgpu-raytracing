import { expect, it } from 'vitest';
import { createGpuSlotPool, EMPTY_SLOT } from '../src/multiview/gpuSlotPool';
import { pageRanges } from '../src/multiview/pages';

it('keeps stable GPU slots and column data across reuse, rollback, paged growth and failed growth', async () => {
  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: 'high-performance',
  });
  expect(adapter).toBeTruthy();
  const device = await adapter!.requestDevice();
  device.pushErrorScope('validation');
  const owned: GPUBuffer[] = [];
  const pool = createGpuSlotPool(device, 4, [3, 2], { pageLimit: 128 });
  const request = (values: number[]) => {
    const b = device.createBuffer({
      size: 16 + values.length * 4,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });
    owned.push(b);
    device.queue.writeBuffer(
      b,
      0,
      new Uint32Array([values.length, 0, 0, 0, ...values])
    );
    return b;
  };
  const read = async (buffer: GPUBuffer, size = buffer.size) => {
    const b = device.createBuffer({
      size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    try {
      const e = device.createCommandEncoder();
      e.copyBufferToBuffer(buffer, 0, b, 0, size);
      device.queue.submit([e.finish()]);
      await b.mapAsync(GPUMapMode.READ);
      return new Uint32Array(b.getMappedRange().slice(0));
    } finally {
      b.destroy();
    }
  };
  const run = async (work: (encoder: GPUCommandEncoder) => void) => {
    const e = device.createCommandEncoder();
    work(e);
    device.queue.submit([e.finish()]);
    await device.queue.onSubmittedWorkDone();
  };
  const header = () => read(pool.pages.buffers[0], 32);
  const whole = async () => {
    const result = new Uint32Array(pool.layout.words);
    for (const r of pageRanges(pool.pages, 0, result.byteLength))
      result.set(
        (await read(r.buffer, r.bytes)).subarray(0, r.bytes / 4),
        r.source / 4
      );
    return result;
  };
  try {
    const a = request(Array(6).fill(0));
    await run((e) => pool.allocate(e, a, 6));
    const slots = Array.from((await read(a)).subarray(4));
    expect(slots.filter((s) => s === EMPTY_SLOT)).toHaveLength(2);
    expect(new Set(slots.filter((s) => s !== EMPTY_SLOT))).toEqual(
      new Set([0, 1, 2, 3])
    );
    expect(Array.from((await header()).subarray(0, 3))).toEqual([4, 0, 2]);
    await run((e) => pool.rollback(e, a, 6));
    expect((await header())[1]).toBe(4);
    expect(
      Array.from((await read(a)).subarray(4)).every((s) => s === EMPTY_SLOT)
    ).toBe(true);
    const b = request([0, 0]);
    await run((e) => {
      pool.clearFailures(e);
      pool.allocate(e, b, 2);
    });
    const handles = Array.from((await read(b)).subarray(4));
    expect(new Set(handles).size).toBe(2);
    const release = request([handles[0], handles[0], 999999]);
    await run((e) => pool.release(e, release, 3));
    expect((await header())[1]).toBe(3);
    const before = pool.layout;
    const positions = new Uint32Array(12).map((_, i) => i + 100);
    for (const r of pageRanges(
      pool.pages,
      before.columns[0] * 4,
      positions.byteLength
    ))
      device.queue.writeBuffer(
        r.buffer,
        r.offset,
        positions.buffer,
        r.source,
        r.bytes
      );
    await pool.grow(8);
    expect(pool.generation).toBe(1);
    expect(pool.layout.capacity).toBe(8);
    const grown = await whole();
    expect(
      Array.from(
        grown.subarray(pool.layout.columns[0], pool.layout.columns[0] + 12)
      )
    ).toEqual(Array.from(positions));
    expect(grown[pool.layout.live + handles[1]]).toBe(1);
    expect(grown[pool.layout.live + handles[0]]).toBe(0);
    const previous = pool.pages;
    await expect(pool.grow(16)).rejects.toThrow('two device-sized pages');
    expect(pool.pages).toBe(previous);
    expect(pool.layout.capacity).toBe(8);
    const c = request(Array(8).fill(0));
    await run((e) => {
      pool.clearFailures(e);
      pool.allocate(e, c, 8);
    });
    expect((await header())[2]).toBe(1);
    await run((e) => pool.rollback(e, c, 8));
    const final = await whole();
    expect(
      Array.from(final.subarray(pool.layout.live, pool.layout.live + 8)).filter(
        (v) => v === 1
      )
    ).toHaveLength(1);
    expect(final[pool.layout.live + handles[1]]).toBe(1);
    expect(await device.popErrorScope()).toBeNull();
  } finally {
    pool.dispose();
    owned.forEach((b) => b.destroy());
    device.destroy();
  }
});
