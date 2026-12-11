import { expect, it } from 'vitest';
import { createRoot, createSignal } from 'solid-js';
import { createGPU } from '../src/gpu';
import { createPointPool, pointPoolGrowth } from '../src/pointPool';

it('keeps the compiled pool interface across growth and the first page transition', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  let stop = () => {};
  const pool = createRoot((dispose) => {
    stop = dispose;
    return createPointPool(gpu, () => 13, {
      pageBytes: 65536,
      initialCapacity: 8,
      maxBytes: () => 131072,
    });
  })()!;
  try {
    const source = (x: Parameters<typeof pool.shader>[0]) => `${pool.shader(x)}
      @compute @workgroup_size(1)fn stablePoolInterface(){pointPoolStore(0u,pointPoolLoad(0u)+1u);}`;
    const initial = await gpu.computePipelineAsync({
      shader: source,
      entryPoint: 'stablePoolInterface',
    });
    await pool.ensure(64, 19);
    const grown = await gpu.computePipelineAsync({
      shader: source,
      entryPoint: 'stablePoolInterface',
    });
    expect(grown.pipeline).toBe(initial.pipeline);
    const single = pointPoolGrowth(13, 0, 0, 19, 65536).maximum;
    await pool.ensure(single + 1, 19);
    expect(pool.buffers()).toHaveLength(2);
    for (const buffer of pool.buffers()) {
      const allocation = gpu.memoryReport.resources.find(
        (resource) => resource.label === buffer.label
      )!;
      const records = allocation.layout!.find(
        (section) => section.name === 'Unique point records'
      )!;
      expect(records.count).toBe(pool.capacity);
      expect(records.stride).toBe(13 * 4);
      expect(records.offset + records.bytes).toBeLessThanOrEqual(buffer.size);
    }
    const paged = await gpu.computePipelineAsync({
      shader: source,
      entryPoint: 'stablePoolInterface',
    });
    expect(paged.pipeline === initial.pipeline).toBe(
      gpu.device.limits.maxStorageBuffersPerShaderStage >= 16
    );
  } finally {
    stop();
    gpu.dispose();
  }
});

it.each([0.75, 1.5])(
  'bounds the complete pool to %s pages and rebuilds when the budget changes',
  async (fraction) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const pageBytes = 65536,
      fresh = 19,
      words = 169;
    let stop = () => {};
    const [budget, setBudget] = createSignal(pageBytes * fraction);
    const current = createRoot((dispose) => {
      stop = dispose;
      return createPointPool(gpu, () => words, {
        pageBytes,
        initialCapacity: 8,
        maxBytes: budget,
      });
    });
    try {
      const pool = current()!;
      expect(pool.atLimit).toBe(false);
      await pool.ensure(1000000, fresh);
      expect(pool.atLimit).toBe(true);
      expect(pool.buffers()).toHaveLength(fraction > 1 ? 2 : 1);
      expect(pool.byteLength).toBeLessThanOrEqual(budget());
      expect(budget() - pool.byteLength).toBeLessThan((words + 4) * 4);
      const capacity = pool.capacity,
        buffers = pool.buffers();
      // Exhaustion is a retained-cache state, not another allocation/error.
      await pool.ensure(2000000, fresh);
      expect(pool.capacity).toBe(capacity);
      expect(pool.buffers()).toEqual(buffers);
      gpu.device.queue.writeBuffer(pool.buffer(), 16, new Uint32Array([123]));
      expect(new Uint32Array(await pool.readBytes(16, 4))[0]).toBe(123);
      setBudget(pageBytes * 0.5);
      expect(current()).not.toBe(pool);
      expect(current()!.byteLength).toBeLessThanOrEqual(budget());
      await current()!.ensure(1000000, fresh);
      expect(current()!.buffers()).toHaveLength(1);
      expect(current()!.byteLength).toBeLessThanOrEqual(budget());
    } finally {
      stop();
      gpu.dispose();
    }
  }
);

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
