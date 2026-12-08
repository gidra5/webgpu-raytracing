import { expect, it } from 'vitest';
import { createRoot, createSignal } from 'solid-js';
import { createGPU } from '../src/gpu';
import { createPointPool } from '../src/pointPool';
import {
  createSparseHistory,
  sparseHistoryWGSL,
  sparseHistoryAddress,
} from '../src/sparseHistory';

it('moves references across banks and grids without copying points; grows, reclaims and reuses handles', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  let dispose = () => {},
    change = (n: number) => {
      void n;
    };
  const resources = createRoot((stop) => {
    dispose = stop;
    const [capacity, setCapacity] = createSignal(2);
    change = setCapacity;
    const pool = createPointPool(gpu, () => 13);
    const indices = createSparseHistory(gpu, () => ({
      grids: [{ width: 4, height: 4, layers: 3 }],
      capacity: capacity(),
      recordWords: 13,
      shared: true,
      label: 'Pool test indices',
    }));
    return { pool, indices };
  });
  const read = async (buffer: GPUBuffer) => {
    const staging = gpu.device.createBuffer({
      size: buffer.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
      const e = gpu.device.createCommandEncoder();
      e.copyBufferToBuffer(buffer, staging);
      gpu.device.queue.submit([e.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      return new Uint32Array(staging.getMappedRange().slice(0));
    } finally {
      staging.destroy();
    }
  };
  try {
    const pool = resources.pool()!;
    const run = (code: string) => {
      const arena = resources.indices()!;
      const p = gpu.computePipeline({
        shader: (x) =>
          pool.shader(x) +
          'struct Index{values:array<atomic<u32>>}' +
          x.bindVarBuffer('storage', 'current:Index', arena.buffers()[1]) +
          x.bindVarBuffer('storage', 'previous:Index', arena.buffers()[0]) +
          sparseHistoryWGSL('s', arena.layout, 'current', 'previous') +
          '@compute @workgroup_size(1)fn main(){' +
          code +
          '}',
      });
      const e = gpu.device.createCommandEncoder();
      gpu.computePass(e, {}, (pass) => {
        pass.setPipeline(p.pipeline);
        p.bindGroups.forEach((b, i) => pass.setBindGroup(i, b));
        pass.dispatchWorkgroups(1);
      });
      gpu.device.queue.submit([e.finish()]);
    };
    run(
      'var w:array<u32,13>;w[0]=17u;w[8]=1u;sStore(0u,w);sSetReference(32u,1u);sSetReference(0u,0u);'
    );
    const initial = await read(pool.buffer());
    expect(initial[0]).toBe(1);
    expect(initial[4]).toBe(17);
    let arena = resources.indices()!;
    let index = await read(arena.buffers()[1]);
    expect(sparseHistoryAddress(arena.layout, index, 32)).toBe(0);
    expect(arena.buffers()[0].size).toBe(
      (arena.layout.payload +
        (arena.layout.dense + arena.reservation) * arena.layout.capacity) *
        4
    );
    const e = gpu.device.createCommandEncoder();
    pool.begin(e, false);
    gpu.device.queue.submit([e.finish()]);
    run('sSetReference(34u,1u);atomicStore(&pointPool.values[4u],123u);');
    const finish = gpu.device.createCommandEncoder();
    pool.reclaim(finish);
    gpu.device.queue.submit([finish.finish()]);
    expect((await read(pool.buffer()))[4 + 4]).toBe(123);
    await pool.ensure(5000);
    expect(pool.capacity).toBe(8192);
    expect((await read(pool.buffer()))[4 + 4]).toBe(123);
    const before = pool.buffer(),
      allocate = gpu.device.createBuffer;
    gpu.device.createBuffer = (descriptor) => {
      if (descriptor.label === 'Stable cache point pool')
        throw Error('Injected pool growth failure');
      return allocate.call(gpu.device, descriptor);
    };
    try {
      await expect(pool.ensure(16384)).rejects.toThrow(
        'Injected pool growth failure'
      );
      expect(pool.buffer()).toBe(before);
      expect(pool.capacity).toBe(8192);
    } finally {
      gpu.device.createBuffer = allocate;
    }
    change(3);
    arena = resources.indices()!;
    index = await read(arena.buffers()[1]);
    expect(sparseHistoryAddress(arena.layout, index, 51)).toBe(0);
    const clear = gpu.device.createCommandEncoder();
    pool.begin(clear, false);
    pool.reclaim(clear);
    gpu.device.queue.submit([clear.finish()]);
    expect((await read(pool.buffer()))[1]).toBe(1);
    run('var w:array<u32,13>;w[0]=42u;w[8]=2u;sStore(0u,w);');
    const reused = await read(pool.buffer());
    expect(reused[0]).toBe(1);
    expect(reused[1]).toBe(0);
    expect(reused[4]).toBe(42);
  } finally {
    dispose();
    gpu.dispose();
  }
}, 60000);
