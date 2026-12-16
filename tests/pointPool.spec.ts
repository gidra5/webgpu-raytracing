import { expect, it, vi } from 'vitest';
import { createComputed, createRoot, createSignal } from 'solid-js';
import { makeShaderDataDefinitions } from 'webgpu-utils';
import { createGPU, type GPUContext } from '../src/gpu';
import {
  createPointPool,
  pointPoolWGSL,
  pointPoolGrowth,
} from '../src/pointPool';
import {
  createSparseHistory,
  sparseHistoryWGSL,
  sparseHistoryAddress,
} from '../src/sparseHistory';
import {
  cacheRecordWords,
  defaultSettings,
  normalizeSettings,
  SampleRetention,
  ShadingModel,
} from '../src/store';

it('fits the current Gaussian patch layout and preserves the historical optical capacity comparison', () => {
  const settings = normalizeSettings(defaultSettings, {
    shadingModel: ShadingModel.MetallicRoughness,
    gi: { enabled: false, bouncesDepth: 8 },
    gBuffer: { policy: SampleRetention.ReplaceOldest },
    reconstructionOptions: { cacheFill: false, uvGradientFill: false },
  });
  const fresh = 65536 * 8,
    MiB = 1048576,
    previous = pointPoolGrowth(169, 0, 2 ** 24, fresh, 3072 * MiB),
    optical = pointPoolGrowth(127, 0, 2 ** 24, fresh, 2328 * MiB),
    current = pointPoolGrowth(
      cacheRecordWords(settings),
      0,
      2 ** 24,
      fresh,
      settings.reprojection.pointPoolMiB * MiB
    );
  expect(cacheRecordWords(settings)).toBe(115);
  expect(settings.reprojection.pointPoolMiB).toBe(2328);
  expect(previous.capacity).toBe(4648888);
  expect(optical.capacity).toBe(4650554);
  expect(optical.capacity).toBeGreaterThanOrEqual(previous.capacity);
  expect(optical.capacity / previous.capacity).toBeLessThan(1.001);
  expect(current.capacity).toBe(5119518);
  expect(current.capacity).toBeGreaterThan(optical.capacity);
  expect(current.bytes).toBeLessThan(previous.bytes - 743 * MiB);
});

it('grows large directional pools without a power-of-two jump past the binding limit', () => {
  const limit = 2 ** 31,
    current = 2 ** 22,
    fresh = 2 ** 19;
  const next = pointPoolGrowth(83, current, current + 1, fresh, limit);
  expect(next.capacity).toBe(current * 1.25);
  expect(next.bytes).toBe(
    16 + next.capacity * 85 * 4 + 8 * (1 + next.capacity + fresh)
  );
  expect(next.bytes).toBeLessThan(limit);
  const capped = pointPoolGrowth(83, next.capacity, 2 ** 24, fresh, limit);
  expect(capped.capacity).toBe(capped.maximum);
  expect(capped.bytes).toBeLessThanOrEqual(limit);
  expect(limit - capped.bytes).toBeLessThan(87 * 4);
  expect(pointPoolGrowth(83, capped.capacity, 2 ** 24, fresh, limit)).toEqual(
    capped
  );
  expect(() => pointPoolGrowth(83, current, current, 2 ** 28, limit)).toThrow(
    'frame metadata'
  );
});

it('drains large replacements and releases their source before publishing new bindings', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  let stop = () => {};
  const pool = createRoot((dispose) => {
    stop = dispose;
    return createPointPool(gpu, () => 13);
  })()!;
  const old = pool.buffer(),
    events: string[] = [],
    errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  gpu.device.queue.writeBuffer(old, 16, new Uint32Array([1234]));
  const drain = gpu.device.queue.onSubmittedWorkDone.bind(gpu.device.queue);
  const wait = vi
    .spyOn(gpu.device.queue, 'onSubmittedWorkDone')
    .mockImplementation(async () => {
      await drain();
      events.push('drained');
    });
  const make = gpu.device.createBuffer.bind(gpu.device);
  const allocation = vi
    .spyOn(gpu.device, 'createBuffer')
    .mockImplementation((d) => {
      if (d.label === 'Stable cache point pool') events.push('allocated');
      return make(d);
    });
  const destroy = old.destroy.bind(old),
    retire = vi.spyOn(old, 'destroy').mockImplementation(() => {
      events.push('retired');
      destroy();
    });
  let watch = () => {};
  createRoot((dispose) => {
    watch = dispose;
    createComputed(() => {
      if (pool.buffer() !== old) events.push('published');
    });
  });
  try {
    await pool.ensure(1200000, 17);
    expect(events).toEqual([
      'drained',
      'allocated',
      'drained',
      'retired',
      'published',
    ]);
    const read = gpu.device.createBuffer({
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
      const e = gpu.device.createCommandEncoder();
      e.copyBufferToBuffer(pool.buffer(), 16, read, 0, 4);
      gpu.device.queue.submit([e.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      expect(new Uint32Array(read.getMappedRange())[0]).toBe(1234);
      read.unmap();
    } finally {
      read.destroy();
    }
    expect(errors).toEqual([]);
  } finally {
    watch();
    allocation.mockRestore();
    wait.mockRestore();
    retire.mockRestore();
    stop();
    gpu.dispose();
  }
});

it('uses the capacity below a binding limit even when the next power of two will not fit', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const device = new Proxy(gpu.device, {
    get(target, key) {
      if (key === 'limits')
        return {
          maxBufferSize: 512 * 1024,
          maxStorageBufferBindingSize: 512 * 1024,
        };
      const value = Reflect.get(target, key, target);
      return typeof value === 'function' ? value.bind(target) : value;
    },
  });
  let stop = () => {};
  const pool = createRoot((dispose) => {
    stop = dispose;
    return createPointPool({ ...gpu, device }, () => 13);
  })()!;
  try {
    await pool.ensure(5000, 17, 4600);
    expect(pool.capacity).toBe(4600);
    expect(pool.atLimit).toBe(true);
    await pool.ensure(5000, 17);
    expect(pool.capacity).toBeGreaterThanOrEqual(5000);
    expect(pool.capacity).toBeLessThan(8192);
    expect(pool.buffer().size).toBeLessThanOrEqual(512 * 1024);
    const previous = pool.buffer();
    await pool.ensure(1000000, 17);
    expect(pool.buffer()).toBe(previous);
    expect(() =>
      pointPoolGrowth(13, pool.capacity, pool.capacity, 1000000, 512 * 1024)
    ).toThrow('previous cache is retained');
  } finally {
    stop();
    gpu.dispose();
  }
});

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
    // The renderer clears references in its existing cache-initialization pass.
    // This standalone allocator fixture performs that point visit explicitly.
    run('pointPoolClearReference(0u);');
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

it('preserves prediction provenance while clearing references, growing, reclaiming and reusing points', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  let dispose = () => {};
  const pool = createRoot((stop) => {
    dispose = stop;
    return createPointPool(gpu, () => 13);
  })()!;
  const run = (body: string) => {
    const pipeline = gpu.computePipeline({
      shader: (x) =>
        `${pool.shader(x)}@compute @workgroup_size(1) fn main(){${body}}`,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(1);
    });
    gpu.device.queue.submit([encoder.finish()]);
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
  try {
    run(`for(var p=0u;p<3u;p++){let at=pointPoolAllocate();pointPool.values[at*13u+8u]=11u;}
      pointPoolSetReconstructed(0u,true);pointPoolSetReconstructed(2u,true);pointPoolUnmark(2u);`);
    let encoder = gpu.device.createCommandEncoder();
    pool.begin(encoder, false);
    gpu.device.queue.submit([encoder.finish()]);
    let data = await read();
    expect(
      Array.from(data.slice(4 + pool.capacity * 13, 7 + pool.capacity * 13))
    ).toEqual([3, 1, 2]);

    run(
      'for(var p=0u;p<3u;p++){pointPoolClearReference(p);}pointPoolMark(0u);'
    );
    encoder = gpu.device.createCommandEncoder();
    pool.reclaim(encoder);
    gpu.device.queue.submit([encoder.finish()]);
    data = await read();
    expect(data[1]).toBe(2);
    expect(
      Array.from(data.slice(4 + pool.capacity * 13, 7 + pool.capacity * 13))
    ).toEqual([3, 0, 0]);
    expect([0, 1, 2].map((p) => data[4 + p * 13 + 8])).toEqual([11, 0, 0]);

    await pool.ensure(5000);
    data = await read();
    expect(data[4 + pool.capacity * 13]).toBe(3);
    run(
      'let first=pointPoolAllocate();let second=pointPoolAllocate();pointPool.values[first*13u+8u]=12u;pointPool.values[second*13u+8u]=12u;pointPoolSetReconstructed(0u,false);'
    );
    data = await read();
    expect(data[0]).toBe(3);
    expect(data[1]).toBe(0);
    expect(
      Array.from(data.slice(4 + pool.capacity * 13, 7 + pool.capacity * 13))
    ).toEqual([1, 1, 1]);
    encoder = gpu.device.createCommandEncoder();
    pool.begin(encoder, true);
    gpu.device.queue.submit([encoder.finish()]);
    data = await read();
    expect(Array.from(data.slice(0, 2))).toEqual([0, 0]);
    expect(
      data
        .slice(4 + pool.capacity * 13, 4 + pool.capacity * 14)
        .every((word) => word === 0)
    ).toBe(true);
  } finally {
    dispose();
    gpu.dispose();
  }
}, 60000);

it('bounds optional reservations and reports growth without allocating past the pool', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  let dispose = () => {};
  const pool = createRoot((stop) => {
    dispose = stop;
    return createPointPool(gpu, () => 13);
  })()!;
  const output = gpu.createStorageBuffer(
    11 * 4,
    'Optional pool reservations',
    GPUBufferUsage.COPY_SRC
  );
  const readback = gpu.device.createBuffer({
    size: pool.buffer().size + output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const capacity = pool.capacity;
    const initial = new Uint32Array(pool.buffer().size / 4);
    initial.set([capacity - 2, 2, capacity, 0]);
    initial.set([1, 3], 4 + capacity * 14);
    initial[4 + capacity * 13 + 1] = 2;
    initial[4 + capacity * 13 + 3] = 2;
    gpu.device.queue.writeBuffer(pool.buffer(), 0, initial);
    const pipeline = gpu.computePipeline({
      shader: (x) => `${pool.shader(x)}
        ${x.bindVarBuffer('storage', 'result:array<u32>', output)}
        @compute @workgroup_size(1)fn main(){
          let first=pointPoolTryReserve(10u);for(var k=0u;k<4u;k++){result[k]=first[k];}
          for(var k=0u;k<first.w;k++){result[4u+k]=pointPoolReserved(first.xyz,k);}
          let second=pointPoolTryReserve(7u);result[8u]=second.w;
          result[9u]=atomicLoad(&pointPool.highWater);result[10u]=atomicLoad(&pointPool.overflow);
        }`,
    });
    let encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(1);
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
    const data = new Uint32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    const result = data.slice(pool.buffer().size / 4);
    expect(Array.from(result.slice(0, 4))).toEqual([0, 2, capacity - 2, 4]);
    expect(Array.from(result.slice(4, 8)).sort((a, b) => a - b)).toEqual([
      1,
      3,
      capacity - 2,
      capacity - 1,
    ]);
    expect(Array.from(result.slice(8))).toEqual([
      0,
      capacity,
      (0x80000000 | (capacity + 7)) >>> 0,
    ]);
    expect(data[0]).toBe(capacity);
    expect(data[1]).toBe(0);
    for (const point of result.slice(4, 8))
      expect(data[4 + capacity * 13 + point]).toBe(1);

    encoder = gpu.device.createCommandEncoder();
    pool.begin(encoder, false);
    encoder.copyBufferToBuffer(pool.buffer(), 0, readback, 0, 16);
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ, 0, 16);
    expect(new Uint32Array(readback.getMappedRange(0, 16))[3]).toBe(0);
    readback.unmap();
  } finally {
    output.destroy();
    readback.destroy();
    dispose();
    gpu.dispose();
  }
}, 60000);

it('leaves optional deep cells unpublished on exhaustion with one bounded growth request', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  let dispose = () => {};
  const resources = createRoot((stop) => {
    dispose = stop;
    return {
      pool: createPointPool(gpu, () => 13)()!,
      indices: createSparseHistory(gpu, () => ({
        grids: [{ width: 4, height: 4, layers: 2 }],
        capacity: 1,
        recordWords: 13,
        shared: true,
        label: 'Optional deep-cell fixture',
      }))()!,
    };
  });
  const { pool, indices } = resources;
  const source = indices.buffers()[0];
  const output = gpu.createStorageBuffer(
    16 * 4,
    'Optional deep-cell results',
    GPUBufferUsage.COPY_SRC
  );
  const readback = gpu.device.createBuffer({
    size: source.size + output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const pipeline = gpu.computePipeline({
      shader: (x) => `${pool.shader(x)}struct Words{values:array<atomic<u32>>}
        ${x.bindVarBuffer('storage', 'current:Words', source)}
        ${x.bindVarBuffer('storage', 'result:array<u32>', output)}
        ${sparseHistoryWGSL('s', indices.layout, 'current', 'current')}
        @compute @workgroup_size(16)fn main(@builtin(global_invocation_id) id:vec3u){result[id.x]=sTryEnsureCell(16u+id.x);}`,
    });
    const run = async (reset: boolean) => {
      const encoder = gpu.device.createCommandEncoder();
      if (reset) indices.begin(encoder, 0, false);
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(pipeline.pipeline);
        pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
        pass.dispatchWorkgroups(1);
      });
      encoder.copyBufferToBuffer(source, 0, readback, 0, source.size);
      encoder.copyBufferToBuffer(output, 0, readback, source.size, output.size);
      gpu.device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const data = new Uint32Array(readback.getMappedRange().slice(0));
      readback.unmap();
      return data;
    };
    expect(indices.reservation).toBe(8);
    const first = await run(true);
    const second = await run(false);
    for (const data of [first, second]) {
      expect(data[0]).toBe(9);
      expect(data[1]).toBe(0x80000000);
      const directory = data.slice(
        indices.layout.directory,
        indices.layout.directory + 16
      );
      const occupied = Array.from(directory).filter((handle) => handle !== 0);
      expect(occupied.sort((a, b) => a - b)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
      expect(
        Array.from(
          data.slice(indices.layout.lookup, indices.layout.lookup + 16)
        )
      ).toEqual(Array.from(directory));
      const result = data.slice(source.size / 4);
      for (let i = 0; i < 16; i++)
        expect(result[i]).toBe(
          directory[i] === 0 ? 0xffffffff : 16 + directory[i] - 1
        );
    }
    expect(Array.from(first)).toEqual(Array.from(second));
  } finally {
    output.destroy();
    readback.destroy();
    dispose();
    gpu.dispose();
  }
}, 60000);
