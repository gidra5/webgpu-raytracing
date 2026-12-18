import { it, expect } from 'vitest';
import { createGPU } from '../src/gpu';
import { PATH_BYTES } from '../src/rays/pathCache';
import { migratePaths } from '../src/rays/pathResize';

it('keeps lower levels, rewrites internal links and preserves point handles when changing path tiers', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const device = gpu.device;
  const buf = (n: number) =>
    gpu.createStorageBuffer(
      n * PATH_BYTES,
      'Paths',
      GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    );
  const a = buf(8),
    b = buf(3),
    c = buf(5);
  const w = PATH_BYTES / 4;
  const src = new Uint32Array(w * 8);
  const put = (
    slot: number,
    level: number,
    left: number,
    right: number,
    log: number
  ) => {
    src.set(
      [left, right, left + 10, right + 10, 5, 7, level, level * 2],
      slot * w
    );
    src[slot * w + 15] = slot + 10;
    new Float32Array(src.buffer)[slot * w + 11] = log;
  };
  put(7, 1, 5, 8, 0);
  put(4, 1, 7, 28, -2);
  put(0, 2, 4, 7, -1);
  put(2, 2, 7, 0x80000000, -8);
  const out = device.createBuffer({
    size: c.size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    device.queue.writeBuffer(a, 0, src);
    device.pushErrorScope('validation');
    migratePaths(gpu, a, b);
    migratePaths(gpu, b, c);
    const err = await device.popErrorScope();
    if (err) throw Error(err.message);
    const cmd = device.createCommandEncoder();
    cmd.copyBufferToBuffer(c, 0, out, 0, c.size);
    device.queue.submit([cmd.finish()]);
    await out.mapAsync(GPUMapMode.READ);
    const words = new Uint32Array(out.getMappedRange());
    expect([
      words[15],
      words[w + 15],
      words[2 * w + 15],
      words[3 * w + 7],
    ]).toEqual([17, 14, 10, 0]);
    expect([...words.slice(2 * w, 2 * w + 4)]).toEqual([1, 0, 14, 17]);
    expect(words[w + 1]).toBe(28);
  } finally {
    out.destroy();
    a.destroy();
    b.destroy();
    c.destroy();
    device.destroy();
  }
});
