import { expect, it, vi } from 'vitest';
import { createRoot, createSignal } from 'solid-js';
import { makeShaderDataDefinitions } from 'webgpu-utils';
import { createGPU, type GPUContext } from '../src/gpu';
import { createPointPool, pointPoolWGSL } from '../src/pointPool';
import {
  createSparseHistory,
  sparseHistoryWGSL,
  sparseHistoryAddress,
} from '../src/sparseHistory';

it.each([9, 13, 14])(
  'preserves the point-pool byte ABI with runtime storage at %i words',
  (words) => {
    const nativeStages = typeof GPUShaderStage !== 'undefined';
    if (!nativeStages)
      vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 });
    try {
      const source = pointPoolWGSL(words);
      const structure = source.match(/struct PointPool\{[^}]+\}/)![0];
      const layout = makeShaderDataDefinitions(structure).structs.PointPool;
      expect(layout.fields.capacity.offset).toBe(8);
      expect(layout.fields.values).toMatchObject({
        offset: 16,
        type: {
          size: 0,
          numElements: 0,
          elementType: { size: 4, type: 'u32' },
        },
      });
      expect(layout.size).toBe(16);
    } finally {
      if (!nativeStages) vi.unstubAllGlobals();
    }
  }
);

it('destroys an unpublished replacement when disposal happens during allocation validation', async () => {
  const nativeUsage = typeof GPUBufferUsage !== 'undefined';
  if (!nativeUsage)
    vi.stubGlobal('GPUBufferUsage', { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8 });
  let settleValidation!: () => void, settleAllocation!: () => void;
  const validation = new Promise<GPUError | null>((resolve) => {
    settleValidation = () => resolve(null);
  });
  const allocation = new Promise<GPUError | null>((resolve) => {
    settleAllocation = () => resolve(null);
  });
  const buffers: { destroy: ReturnType<typeof vi.fn> }[] = [];
  const device = {
    limits: { maxBufferSize: 1 << 28, maxStorageBufferBindingSize: 1 << 28 },
    queue: { writeBuffer: vi.fn(), submit: vi.fn() },
    createBuffer: vi.fn((descriptor: GPUBufferDescriptor) => {
      const buffer = { ...descriptor, destroy: vi.fn() };
      buffers.push(buffer);
      return buffer;
    }),
    pushErrorScope: vi.fn(),
    popErrorScope: vi
      .fn()
      .mockReturnValueOnce(validation)
      .mockReturnValueOnce(allocation),
    createCommandEncoder: vi.fn(),
  };
  const gpu = {
    device,
    tagResource: (buffer: GPUBuffer) => buffer,
  } as unknown as GPUContext;
  let stop = () => {};
  const pool = createRoot((dispose) => {
    stop = dispose;
    return createPointPool(gpu, () => 13);
  })()!;
  try {
    const original = pool.buffer();
    const growing = pool.ensure(5000, 64);
    expect(buffers).toHaveLength(2);
    expect(device.popErrorScope).toHaveBeenCalledTimes(1);
    pool.dispose();
    expect(buffers[0].destroy).toHaveBeenCalledOnce();
    expect(buffers[1].destroy).not.toHaveBeenCalled();
    settleValidation();
    await Promise.resolve();
    expect(device.popErrorScope).toHaveBeenCalledTimes(2);
    settleAllocation();
    await expect(growing).rejects.toMatchObject({ name: 'AbortError' });
    expect(buffers[1].destroy).toHaveBeenCalledOnce();
    expect(device.createCommandEncoder).not.toHaveBeenCalled();
    expect(device.queue.submit).not.toHaveBeenCalled();
    expect(pool.buffer()).toBe(original);
    expect(pool.capacity).toBe(4096);
    expect(pool.metadataFreshReservation).toBeUndefined();
    await expect(pool.ensure(1)).rejects.toMatchObject({ name: 'AbortError' });
    expect(buffers).toHaveLength(2);
    pool.dispose();
    expect(buffers[0].destroy).toHaveBeenCalledOnce();
  } finally {
    stop();
    if (!nativeUsage) vi.unstubAllGlobals();
  }
});

it('grows frame metadata with the point pool in one allocation without changing shaders or retained state', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  let dispose = () => {};
  const pool = createRoot((stop) => {
    dispose = stop;
    return createPointPool(gpu, () => 13);
  })()!;
  const createBuffer = gpu.device.createBuffer;
  let allocations = 0;
  gpu.device.createBuffer = (descriptor) => {
    if (descriptor.label === 'Stable cache point pool') allocations++;
    return createBuffer.call(gpu.device, descriptor);
  };
  const read = async () => {
    const staging = gpu.device.createBuffer({
      size: pool.buffer().size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
      const encoder = gpu.device.createCommandEncoder();
      encoder.copyBufferToBuffer(pool.buffer(), staging);
      gpu.device.queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      return new Uint32Array(staging.getMappedRange().slice(0));
    } finally {
      staging.destroy();
    }
  };
  const writeTail = () => {
    const pipeline = gpu.computePipeline({
      shader: (x) => `${pool.shader(x)}
        @compute @workgroup_size(1) fn main(){
          let start=pointPool.capacity*15u;
          let column=(arrayLength(&pointPool.values)-start)/2u;
          pointPool.values[start]=101u;
          pointPool.values[start+column-1u]=102u;
          pointPool.values[start+column]=103u;
          pointPool.values[start+column*2u-1u]=104u;
        }`,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(1);
    });
    gpu.device.queue.submit([encoder.finish()]);
    return pipeline.pipeline;
  };
  const checkRetained = (data: Uint32Array) => {
    expect(Array.from(data.slice(0, 4))).toEqual([3, 1, pool.capacity, 0]);
    expect(data[4]).toBe(17);
    expect(data[4 + 8]).toBe(11);
    expect(data[4 + 2 * 13]).toBe(42);
    expect(data[4 + 2 * 13 + 8]).toBe(22);
    expect(data[4 + pool.capacity * 13]).toBe(1);
    expect(data[4 + pool.capacity * 13 + 2]).toBe(1);
    expect(data[4 + pool.capacity * 14]).toBe(1);
  };
  try {
    const original = pool.buffer();
    expect(original.size).toBe(16 + pool.capacity * 15 * 4);
    expect(pool.metadataFreshReservation).toBeUndefined();
    const initial = new Uint32Array(original.size / 4);
    initial.set([3, 1, pool.capacity, 0]);
    initial[4] = 17;
    initial[4 + 8] = 11;
    initial[4 + 2 * 13] = 42;
    initial[4 + 2 * 13 + 8] = 22;
    initial[4 + pool.capacity * 13] = 1;
    initial[4 + pool.capacity * 13 + 2] = 1;
    initial[4 + pool.capacity * 14] = 1;
    gpu.device.queue.writeBuffer(original, 0, initial);

    // Both changes are covered by one allocation, not a pool resize followed
    // by a second metadata-only allocation.
    await pool.ensure(5000, 17);
    expect(allocations).toBe(1);
    expect(pool.capacity).toBe(8192);
    expect(pool.metadataFreshReservation).toBe(17);
    expect(pool.metadataByteOffset).toBe(16 + 8192 * 15 * 4);
    expect(pool.buffer().size).toBe(
      pool.metadataByteOffset + 2 * (1 + 8192 + 17) * 4
    );
    checkRetained(await read());
    const firstPipeline = writeTail();
    let data = await read();
    let start = pool.metadataByteOffset / 4;
    let column = 1 + pool.capacity + 17;
    expect([
      data[start],
      data[start + column - 1],
      data[start + column],
      data[start + 2 * column - 1],
    ]).toEqual([101, 102, 103, 104]);

    await pool.ensure(5000, 53);
    expect(allocations).toBe(2);
    expect(pool.capacity).toBe(8192);
    expect(pool.metadataFreshReservation).toBe(53);
    data = await read();
    checkRetained(data);
    expect(
      data.slice(pool.metadataByteOffset / 4).every((word) => word === 0)
    ).toBe(true);
    expect(writeTail()).toBe(firstPipeline);

    await pool.ensure(17000, 99);
    expect(allocations).toBe(3);
    expect(pool.capacity).toBe(32768);
    expect(pool.metadataFreshReservation).toBe(99);
    data = await read();
    checkRetained(data);
    expect(
      data.slice(pool.metadataByteOffset / 4).every((word) => word === 0)
    ).toBe(true);
    expect(writeTail()).toBe(firstPipeline);
    data = await read();
    start = pool.metadataByteOffset / 4;
    column = 1 + pool.capacity + 99;
    expect(data[start + 2 * column - 1]).toBe(104);

    const before = pool.buffer();
    await pool.ensure(1);
    await pool.ensure(1, 0);
    expect(pool.buffer()).toBe(before);
    expect(pool.metadataFreshReservation).toBe(99);
    expect(allocations).toBe(3);
    gpu.device.createBuffer = (descriptor) => {
      if (descriptor.label === 'Stable cache point pool')
        throw Error('Injected metadata growth failure');
      return createBuffer.call(gpu.device, descriptor);
    };
    await expect(pool.ensure(pool.capacity, 100)).rejects.toThrow(
      'Injected metadata growth failure'
    );
    expect(pool.buffer()).toBe(before);
    expect(pool.metadataFreshReservation).toBe(99);
    checkRetained(await read());
  } finally {
    gpu.device.createBuffer = createBuffer;
    dispose();
    gpu.dispose();
  }
}, 60000);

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
    run('sSetReference(34u,1u);pointPool.values[4u]=123u;');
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

it('reclaims mixed live/dead slots across partial workgroups without duplicating free handles', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  let dispose = () => {};
  const pool = createRoot((stop) => {
    dispose = stop;
    return createPointPool(gpu, () => 13);
  })()!;
  const bound = 1027,
    free = bound - Math.ceil(bound / 3),
    capacity = pool.capacity;
  const output = gpu.device.createBuffer({
    size: free * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readback = gpu.device.createBuffer({
    size: pool.buffer().size + output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const data = new Uint32Array(pool.buffer().size / 4);
    data.set([bound, 0, capacity, 0]);
    for (let point = 0; point < bound; point++) {
      data[4 + point * 13 + 8] = 1;
      data[4 + capacity * 13 + point] = Number(point % 3 === 0);
    }
    gpu.device.queue.writeBuffer(pool.buffer(), 0, data);
    let encoder = gpu.device.createCommandEncoder();
    pool.reclaim(encoder);
    encoder.copyBufferToBuffer(
      pool.buffer(),
      0,
      readback,
      0,
      pool.buffer().size
    );
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    let words = new Uint32Array(readback.getMappedRange()).slice();
    readback.unmap();
    expect(words[0]).toBe(bound);
    expect(words[1]).toBe(free);
    const handles = Array.from(
      words.slice(4 + capacity * 14, 4 + capacity * 14 + free)
    );
    expect(new Set(handles).size).toBe(free);
    expect(handles.every((point) => point < bound && point % 3 !== 0)).toBe(
      true
    );
    for (let point = 0; point < bound; point++)
      expect(words[4 + point * 13 + 8]).toBe(Number(point % 3 === 0));
    const allocate = gpu.computePipeline({
      shader: (x) =>
        pool.shader(x) +
        x.bindVarBuffer('storage', 'allocated:array<u32>', output) +
        '@compute @workgroup_size(64)fn main(@builtin(global_invocation_id) id:vec3u){if id.x<' +
        free +
        'u{allocated[id.x]=pointPoolAllocate();}}',
    });
    encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(allocate.pipeline);
      allocate.bindGroups.forEach((b, i) => pass.setBindGroup(i, b));
      pass.dispatchWorkgroups(Math.ceil(free / 64));
    });
    encoder.copyBufferToBuffer(
      pool.buffer(),
      0,
      readback,
      0,
      pool.buffer().size
    );
    encoder.copyBufferToBuffer(
      output,
      0,
      readback,
      pool.buffer().size,
      output.size
    );
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    words = new Uint32Array(readback.getMappedRange()).slice();
    readback.unmap();
    const reused = Array.from(words.slice(pool.buffer().size / 4));
    expect(new Set(reused).size).toBe(free);
    expect(reused.every((point) => handles.includes(point))).toBe(true);
    expect(words[0]).toBe(bound);
    expect(words[1]).toBe(0);
    expect(words[3]).toBe(0);
  } finally {
    output.destroy();
    readback.destroy();
    dispose();
    gpu.dispose();
  }
}, 60000);

it('reserves concurrent workgroup batches across the free stack and new tail without unused IDs', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  let dispose = () => {};
  const pool = createRoot((stop) => {
    dispose = stop;
    return createPointPool(gpu, () => 13);
  })()!;
  const bound = 1027;
  const available = Array.from({ length: bound }, (_, i) => i).filter(
    (i) => i % 3 !== 0
  );
  const requests = available.length + 73;
  const output = gpu.device.createBuffer({
    size: requests * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readback = gpu.device.createBuffer({
    size: pool.buffer().size + output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const initial = new Uint32Array(pool.buffer().size / 4);
    initial.set([bound, available.length, pool.capacity, 0]);
    for (let point = 0; point < bound; point++)
      initial[4 + pool.capacity * 13 + point] = Number(point % 3 === 0);
    initial.set(available, 4 + pool.capacity * 14);
    gpu.device.queue.writeBuffer(pool.buffer(), 0, initial);
    const pipeline = gpu.computePipeline({
      shader: (x) => `
        ${pool.shader(x)}
        ${x.bindVarBuffer('storage', 'allocated:array<u32>', output)}
        var<workgroup> reservation:vec3u;
        @compute @workgroup_size(64)fn main(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_id) local:vec3u){
          let first=group.x*64u;let count=min(64u,${requests}u-first);
          if local.x==0u{reservation=pointPoolReserve(count);}
          workgroupBarrier();
          if local.x<count{allocated[first+local.x]=pointPoolReserved(reservation,local.x);}
        }
      `,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(Math.ceil(requests / 64));
    });
    encoder.copyBufferToBuffer(
      pool.buffer(),
      0,
      readback,
      0,
      pool.buffer().size
    );
    encoder.copyBufferToBuffer(
      output,
      0,
      readback,
      pool.buffer().size,
      output.size
    );
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const words = new Uint32Array(readback.getMappedRange()).slice();
    readback.unmap();
    const allocated = Array.from(words.slice(pool.buffer().size / 4));
    const expected = available.concat(
      Array.from({ length: 73 }, (_, i) => bound + i)
    );
    expect(new Set(allocated).size).toBe(requests);
    expect(allocated.sort((a, b) => a - b)).toEqual(
      expected.sort((a, b) => a - b)
    );
    expect(words[0]).toBe(bound + 73);
    expect(words[1]).toBe(0);
    expect(words[3]).toBe(0);
    expect(
      expected.every((point) => words[4 + pool.capacity * 13 + point] === 1)
    ).toBe(true);
    for (let point = 0; point < bound; point += 3)
      expect(words[4 + pool.capacity * 13 + point]).toBe(1);
  } finally {
    output.destroy();
    readback.destroy();
    dispose();
    gpu.dispose();
  }
}, 60000);
