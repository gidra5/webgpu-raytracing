import { expect, it } from 'vitest';
import { createRoot } from 'solid-js';
import { createGPU } from '../src/gpu';
import { createPointPool, pointPoolGrowth } from '../src/pointPool';

it('grows past a page limit without moving existing pages or changing handles', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  let stop = () => {};
  const words = 13,
    limit = 1048576;
  const pool = createRoot((dispose) => {
    stop = dispose;
    return createPointPool(gpu, () => words, {
      pageBytes: limit,
      initialCapacity: 64,
    });
  })()!;
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  async function write(first: number, last: number) {
    const pipeline = await gpu.computePipelineAsync({
      shader: (x) => `${pool.shader(x)}
      @compute @workgroup_size(64)fn main(@builtin(global_invocation_id)id:vec3u){let p=id.x+${first}u;if p>=${last}u{return;}for(var k=0u;k<13u;k++){pointPoolStore(p*13u+k,p*100u+k);}pointPoolMark(p);pointPoolSetReconstructed(p,p%3u==0u);}`,
    });
    const e = gpu.device.createCommandEncoder();
    gpu.computePass(e, {}, (p) => {
      p.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((g, i) => p.setBindGroup(i, g));
      p.dispatchWorkgroups(Math.ceil((last - first) / 64));
    });
    gpu.device.queue.submit([e.finish()]);
    await gpu.device.queue.onSubmittedWorkDone();
  }
  async function check(count: number) {
    const bytes = await pool.readBytes();
    const raw = new Uint32Array(bytes);
    expect(raw[2]).toBe(pool.capacity);
    for (let p = 0; p < count; p++) {
      for (let k = 0; k < words; k++)
        expect(raw[4 + p * words + k]).toBe(p * 100 + k);
      expect(raw[4 + pool.capacity * words + p]).toBe(p % 3 === 0 ? 3 : 1);
    }
  }
  try {
    const single = pointPoolGrowth(words, 0, 0, 18, limit).maximum;
    await pool.ensure(single, 18);
    const firstPage = pool.buffer();
    await write(0, pool.capacity);
    const old = pool.capacity;
    gpu.device.queue.writeBuffer(firstPage, 0, new Uint32Array([old, 0]));
    await pool.ensure(single + 1, 18);
    expect(pool.buffers()).toHaveLength(2);
    expect(pool.buffer()).toBe(firstPage);
    expect(pool.capacity).toBeGreaterThan(single);
    expect(pool.byteLength).toBeGreaterThan(limit);
    await check(old);
    await write(old, pool.capacity);
    const prior = pool.capacity;
    gpu.device.queue.writeBuffer(firstPage, 0, new Uint32Array([prior, 0]));
    const oldPages = pool.buffers(),
      createBuffer = gpu.device.createBuffer.bind(gpu.device);
    gpu.device.createBuffer = function (d) {
      if (d.label === 'Stable cache point pool page 2')
        throw Error('Simulated page allocation failure');
      return createBuffer(d);
    };
    try {
      await expect(pool.ensure(prior + 1000, 18)).rejects.toThrow(
        /previous cache retained/
      );
    } finally {
      gpu.device.createBuffer = createBuffer;
    }
    expect(pool.capacity).toBe(prior);
    expect(pool.buffers()).toEqual(oldPages);
    await check(prior);
    await pool.ensure(prior + 1000, 18);
    expect(pool.buffer()).toBe(firstPage);
    await check(prior);
    await write(prior, pool.capacity);
    expect(pool.buffers().every((b) => b.size <= limit)).toBe(true);
    await check(pool.capacity);
    // Exercise marks, reclamation and the free stack on both sides of the page.
    gpu.device.queue.writeBuffer(
      firstPage,
      0,
      new Uint32Array([pool.capacity, 0])
    );
    const clear = await gpu.computePipelineAsync({
      shader: (x) =>
        `${pool.shader(x)}@compute @workgroup_size(64)fn main(@builtin(global_invocation_id)id:vec3u){if id.x<pointPool.capacity&&id.x%2u==1u{pointPoolUnmark(id.x);}}`,
    });
    const e = gpu.device.createCommandEncoder();
    gpu.computePass(e, {}, (p) => {
      p.setPipeline(clear.pipeline);
      clear.bindGroups.forEach((g, i) => p.setBindGroup(i, g));
      p.dispatchWorkgroups(Math.ceil(pool.capacity / 64));
    });
    pool.reclaim(e);
    gpu.device.queue.submit([e.finish()]);
    await gpu.device.queue.onSubmittedWorkDone();
    const header = new Uint32Array(await pool.readBytes(0, 16));
    expect(header[1]).toBe(Math.floor(pool.capacity / 2));
    const cross = pool.buffer().size - 8;
    const range = await pool.readBytes(cross, 32);
    expect(range.byteLength).toBe(32);
    expect(errors).toEqual([]);
  } finally {
    stop();
    gpu.dispose();
  }
}, 120000);
