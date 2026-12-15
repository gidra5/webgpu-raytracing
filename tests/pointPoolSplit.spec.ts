import { expect, it, vi } from 'vitest';
import { createRoot } from 'solid-js';
import { createGPU } from '../src/gpu';
import { createPointPool } from '../src/pointPool';

it('retries only the requested capacity if optical preallocation runs out of memory', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  let stop = () => {};
  const pool = createRoot((dispose) => {
    stop = dispose;
    return createPointPool(gpu, () => 127, {
      splitOptical: true,
      initialCapacity: 8,
      maxBytes: () => 131072,
    });
  })()!;
  const pop = gpu.device.popErrorScope.bind(gpu.device);
  const scope = vi
    .spyOn(gpu.device, 'popErrorScope')
    .mockImplementationOnce(pop)
    .mockImplementationOnce(async () => {
      await pop();
      return new GPUOutOfMemoryError('test allocation failure');
    });
  try {
    await pool.ensure(8, 32, { points: 512, fresh: 256 });
    expect(scope).toHaveBeenCalledTimes(4);
    expect(pool.capacity).toBe(8);
    expect(pool.metadataFreshReservation).toBe(32);
    expect(pool.atLimit).toBe(false);
  } finally {
    scope.mockRestore();
    stop();
    gpu.dispose();
  }
}, 60000);

it('keeps both buffers stable through optical warm-up and allowance edits', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  let stop = () => {};
  const pool = createRoot((dispose) => {
    stop = dispose;
    return createPointPool(gpu, () => 127, {
      splitOptical: true,
      pageBytes: 65536,
      initialCapacity: 8,
      maxBytes: () => 131072,
    });
  })()!;
  try {
    await pool.ensure(16, 32, { points: 512, fresh: 256 });
    expect(pool.atLimit).toBe(true);
    expect(pool.byteLength).toBeLessThanOrEqual(131072);
    expect(pool.metadataFreshReservation).toBe(256);
    const buffers = pool.buffers();
    for (const request of [32, 64, 128, 256]) {
      await pool.ensure(request, request);
      pool.buffers().forEach((buffer, i) => expect(buffer).toBe(buffers[i]));
    }
    const header = new Uint32Array(await pool.readBytes(0, 16));
    expect(Array.from(header)).toEqual([0, 0, pool.capacity, 0]);
  } finally {
    stop();
    gpu.dispose();
  }
}, 60000);

it.each([32768, 65536])(
  'leaves startup metadata headroom with a %s-byte total split pool budget',
  async (maxBytes) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    let stop = () => {};
    const pool = createRoot((dispose) => {
      stop = dispose;
      return createPointPool(gpu, () => 127, {
        splitOptical: true,
        initialCapacity: 4096,
        pageBytes: 32768,
        maxBytes: () => maxBytes,
      });
    })()!;
    try {
      const initial = pool.capacity;
      expect(initial).toBeGreaterThan(8);
      expect(pool.byteLength).toBeLessThanOrEqual(maxBytes / 2);
      await pool.ensure(8, 64);
      expect(pool.capacity).toBe(initial);
      expect(pool.metadataFreshReservation).toBe(64);
      expect(pool.byteLength).toBeLessThanOrEqual(maxBytes);
      expect(Array.from(new Uint32Array(await pool.readBytes(0, 16)))).toEqual([
        0,
        0,
        initial,
        0,
      ]);
    } finally {
      stop();
      gpu.dispose();
    }
  },
  60000
);

it.each([127, 169])(
  'preserves logical records, allocator state and reset metadata across hot/optical growth (%s words)',
  async (words) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    let stop = () => {};
    const pool = createRoot((dispose) => {
      stop = dispose;
      return createPointPool(gpu, () => words, {
        splitOptical: true,
        initialCapacity: 8,
        pageBytes: 65536,
        maxBytes: () => 131072,
      });
    })()!;
    const check = gpu.createStorageBuffer(
      4,
      'Split point record errors',
      GPUBufferUsage.COPY_SRC
    );
    const read = gpu.device.createBuffer({
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const run = async (body: string) => {
      const job = await gpu.computePipelineAsync({
        shader: (
          x
        ) => `${pool.shader(x)}${x.bindVarBuffer('storage', 'errors:array<u32>', check)}
      fn pattern(point:u32,field:u32)->u32{return 0x10000u+point*1000u+field;}
      fn write(point:u32){var record:array<u32,${words}>;for(var field=0u;field<${words}u;field++){record[field]=pattern(point,field);}pointPoolWrite(point,record);}
      @compute @workgroup_size(1)fn main(){${body}}
    `,
      });
      const encoder = gpu.device.createCommandEncoder(),
        pass = encoder.beginComputePass();
      pass.setPipeline(job.pipeline);
      job.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(1);
      pass.end();
      gpu.device.queue.submit([encoder.finish()]);
      await gpu.device.queue.onSubmittedWorkDone();
    };
    const expected = (point: number) =>
      Array.from(
        { length: words },
        (_, field) => 0x10000 + point * 1000 + field
      );
    try {
      await pool.ensure(8, 5);
      expect(pool.splitOptical).toBe(true);
      expect(pool.requiresPageFences).toBe(false);
      expect(pool.buffers()).toHaveLength(2);
      expect(pool.byteLength).toBe(pool.logicalByteLength + 16);
      await run(`for(var p=0u;p<8u;p++){let point=pointPoolAllocate();write(point);pointPoolSetReconstructed(point,(p&1u)!=0u);}pointPoolRelease(3u);
      let metadata=pointPool.capacity*${words + 2}u;pointPoolStore(metadata,77u);pointPoolStore(metadata+1u,88u);`);
      const before = new Uint32Array(await pool.readRecords(0, 8));
      for (let point = 0; point < 8; point++) {
        const record = expected(point);
        if (point === 3) record[8] = 0;
        expect(
          Array.from(before.slice(point * words, (point + 1) * words))
        ).toEqual(record);
      }
      await pool.ensure(1000000, 5);
      expect(pool.requiresPageFences).toBe(true);
      expect(pool.atLimit).toBe(true);
      const after = new Uint32Array(await pool.readRecords(0, 8));
      expect(after).toEqual(before);
      const header = new Uint32Array(await pool.readBytes(0, 16));
      expect(Array.from(header)).toEqual([8, 1, pool.capacity, 0]);
      const marks = new Uint32Array(
        await pool.readBytes(16 + pool.capacity * words * 4, 8 * 4)
      );
      expect(Array.from(marks)).toEqual([1, 3, 1, 2, 1, 3, 1, 3]);
      const free = new Uint32Array(
        await pool.readBytes(16 + pool.capacity * (words + 1) * 4, 4)
      );
      expect(free[0]).toBe(3);
      const metadata = new Uint32Array(
        await pool.readBytes(
          pool.metadataByteOffset,
          2 * (1 + pool.capacity + 5) * 4
        )
      );
      expect(metadata.every((value) => value === 0)).toBe(true);
      // This also exercises cold overflow relocation when only metadata grows.
      await pool.ensure(pool.capacity, 11);
      expect(new Uint32Array(await pool.readRecords(0, 8))).toEqual(before);
      const routing = new Uint32Array(
        await (async () => {
          const staging = gpu.device.createBuffer({
            size: 16,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
          });
          try {
            const encoder = gpu.device.createCommandEncoder();
            encoder.copyBufferToBuffer(pool.buffers()[1], 0, staging, 0, 16);
            gpu.device.queue.submit([encoder.finish()]);
            await staging.mapAsync(GPUMapMode.READ);
            return staging.getMappedRange().slice(0);
          } finally {
            staging.destroy();
          }
        })()
      );
      const crossing = Math.floor(routing[1] / 87),
        points = [...new Set([crossing - 1, crossing, pool.capacity - 1])];
      await run(`let points=array<u32,${points.length}>(${points.map((point) => `${point}u`).join(',')});var failed=0u;
      for(var n=0u;n<${points.length}u;n++){let point=points[n];write(point);let record=pointPoolReadRecord(point,${words}u);
        for(var field=0u;field<${words}u;field++){let value=pattern(point,field);failed+=u32(record[field]!=value||pointPoolRecordWord(point,field)!=value||pointPoolLoad(point*${words}u+field)!=value);}
        pointPoolRecordStore(point,40u,pattern(point,40u));
      }errors[0]=failed;`);
      for (const point of points)
        expect(
          Array.from(new Uint32Array(await pool.readRecords(point, 1)))
        ).toEqual(expected(point));
      const encoder = gpu.device.createCommandEncoder();
      encoder.copyBufferToBuffer(check, read);
      gpu.device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      expect(new Uint32Array(read.getMappedRange())[0]).toBe(0);
      read.unmap();
      const last = pool.capacity - 1,
        firstField = 39,
        fieldCount = Math.min(words - firstField, 89);
      const clear = gpu.device.createCommandEncoder();
      pool.clearBytes(
        clear,
        16 + (last * words + firstField) * 4,
        fieldCount * 4
      );
      pool.clearBytes(clear, 16, words * 2 * 4);
      gpu.device.queue.submit([clear.finish()]);
      const cleared = expected(last);
      cleared.fill(0, firstField, firstField + fieldCount);
      expect(
        Array.from(new Uint32Array(await pool.readRecords(last, 1)))
      ).toEqual(cleared);
      expect(
        new Uint32Array(await pool.readRecords(0, 2)).every(
          (value) => value === 0
        )
      ).toBe(true);
    } finally {
      if (read.mapState === 'mapped') read.unmap();
      read.destroy();
      check.destroy();
      stop();
      gpu.dispose();
    }
  },
  90000
);
