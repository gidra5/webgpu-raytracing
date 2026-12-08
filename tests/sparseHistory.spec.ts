import { expect, it } from 'vitest';
import { createRoot, createSignal } from 'solid-js';
import { createGPU } from '../src/gpu';
import {
  createSparseHistory,
  sparseHistoryAddress,
  sparseHistoryWGSL,
  gatherSparseSamples,
} from '../src/sparseHistory';

it('drops unused reservation slack when layers shrink and preserves matching grids', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  let dispose = () => {},
    change = (n: number) => {
      void n;
    };
  const history = createRoot((stop) => {
    dispose = stop;
    const [layers, setLayers] = createSignal(8);
    change = setLayers;
    return createSparseHistory(gpu, () => ({
      grids: [
        { key: 'a', width: 16, height: 16, layers: layers() },
        { key: 'b', width: 8, height: 8, layers: 2 },
      ],
      capacity: 2,
      recordWords: 13,
      label: 'Layer reduction',
    }));
  });
  try {
    const previous = history()!;
    await previous.ensure(4096);
    const source = previous.buffers()[0];
    const pipeline = gpu.computePipeline({
      shader: (x) =>
        `struct Words{values:array<atomic<u32>>}${x.bindVarBuffer('storage', 'current:Words', source)}${sparseHistoryWGSL('s', previous.layout, 'current', 'current')}@compute @workgroup_size(1)fn main(){var w:array<u32,13>;w[0]=11u;w[8]=99u;sStore(${(16 * 16 * 8 + 64) * 2}u,w);}`,
    });
    const e = gpu.device.createCommandEncoder();
    gpu.computePass(e, {}, (p) => {
      p.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((g, i) => p.setBindGroup(i, g));
      p.dispatchWorkgroups(1);
    });
    gpu.device.queue.submit([e.finish()]);
    change(1);
    const current = history()!,
      buffer = current.buffers()[0],
      read = gpu.device.createBuffer({
        size: buffer.size,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
    try {
      const e = gpu.device.createCommandEncoder();
      e.copyBufferToBuffer(buffer, read);
      gpu.device.queue.submit([e.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const words = new Uint32Array(read.getMappedRange());
      const at = sparseHistoryAddress(current.layout, words, (256 + 64) * 2);
      expect(at).toBeGreaterThan(0);
      expect(words[at]).toBe(11);
      expect(words[at + 8]).toBe(99);
      expect(current.reservation).toBeLessThan(previous.reservation);
      read.unmap();
    } finally {
      read.destroy();
    }
  } finally {
    dispose();
    gpu.dispose();
  }
});

it('resizes both banks without moving live handles and recovers from allocation failure', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  let dispose = () => {};
  const arena = createRoot((stop) => {
    dispose = stop;
    return createSparseHistory(gpu, () => ({
      grids: [{ width: 16, height: 16, layers: 8 }],
      capacity: 4,
      recordWords: 13,
      label: 'Managed arena',
    }));
  })()!;
  try {
    for (let bank = 0; bank < 2; bank++) {
      const source = arena.buffers()[bank];
      const p = gpu.computePipeline({
        shader: (x) =>
          `struct Words{values:array<atomic<u32>>}${x.bindVarBuffer('storage', 'current:Words', source)}${sparseHistoryWGSL('s', arena.layout, 'current', 'current')}@compute @workgroup_size(1)fn main(){var w:array<u32,13>;w[0]=${bank + 17}u;w[8]=71u;w[9]=19u;sStore(${256 * 4}u,w);}`,
      });
      const e = gpu.device.createCommandEncoder();
      gpu.computePass(e, {}, (pass) => {
        pass.setPipeline(p.pipeline);
        p.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
        pass.dispatchWorkgroups(1);
      });
      gpu.device.queue.submit([e.finish()]);
    }
    await arena.ensure(4096);
    await arena.repack(8);
    for (let bank = 0; bank < 2; bank++) {
      const source = arena.buffers()[bank],
        read = gpu.device.createBuffer({
          size: source.size,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
      try {
        const e = gpu.device.createCommandEncoder();
        e.copyBufferToBuffer(source, read);
        gpu.device.queue.submit([e.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const words = new Uint32Array(read.getMappedRange());
        const at = sparseHistoryAddress(arena.layout, words, 256 * 4);
        expect(at).toBeGreaterThan(0);
        expect(Array.from(words.slice(at, at + 10))).toMatchObject({
          0: bank + 17,
          8: 71,
          9: 19,
        });
        expect(words[14]).toBe(1);
        expect(words[15]).toBe(8);
        read.unmap();
      } finally {
        read.destroy();
      }
    }
    const old = arena.buffers(),
      create = gpu.device.createBuffer;
    gpu.device.createBuffer = (d) => {
      if (d.label === 'Managed arena 1') throw Error('Injected failure');
      return create.call(gpu.device, d);
    };
    try {
      await expect(arena.ensure(64)).rejects.toThrow(
        'previous cache is retained'
      );
      expect(arena.buffers()).toBe(old);
      expect(arena.sampleReservation).toBe(8);
    } finally {
      gpu.device.createBuffer = create;
    }
  } finally {
    dispose();
    gpu.dispose();
  }
});

it('allocates no payload for empty quotas, including layer zero', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  let dispose = () => {};
  const arena = createRoot((stop) => {
    dispose = stop;
    return createSparseHistory(gpu, () => ({
      grids: [{ width: 8, height: 8, layers: 8 }],
      capacity: 64,
      recordWords: 13,
      label: 'Empty quota test',
    }));
  });
  const r = arena()!,
    source = r.buffers()[0];
  const read = gpu.device.createBuffer({
    size: source.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    // Even the initial page plus all cell handles is smaller than dense layer-zero payloads.
    expect(source.size).toBeLessThan(8 * 8 * 64 * 13 * 4);
    const pipeline = gpu.computePipeline({
      shader: (x) => `
      struct Words{values:array<atomic<u32>>}
      ${x.bindVarBuffer('storage', 'current:Words', source)}
      ${sparseHistoryWGSL('s', r.layout, 'current', 'current')}
      @compute @workgroup_size(1)fn main(){var sample:array<u32,13>;sample[8]=1u;sStore(0u,sample);}
    `,
    });
    const e = gpu.device.createCommandEncoder();
    r.begin(e, 0, false);
    const pass = e.beginComputePass();
    pass.setPipeline(pipeline.pipeline);
    pipeline.bindGroups.forEach((b, i) => pass.setBindGroup(i, b));
    pass.dispatchWorkgroups(1);
    pass.end();
    e.copyBufferToBuffer(source, read);
    gpu.device.queue.submit([e.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const words = new Uint32Array(read.getMappedRange());
    expect(words[14]).toBe(1);
    expect(sparseHistoryAddress(r.layout, words, 0)).toBeGreaterThan(0);
    for (let slot = 1; slot < 8 * 8 * 64 * 8; slot++)
      expect(sparseHistoryAddress(r.layout, words, slot)).toBe(-1);
    read.unmap();
  } finally {
    read.destroy();
    dispose();
    gpu.dispose();
  }
});

it.each([10, 14])(
  'grows sparse payloads and preserves deep cells and GI metadata (%i words)',
  async (recordWords) => {
    const gpu = await createGPU(
      document.createElement('canvas').getContext('webgpu')!
    );
    let dispose = () => {};
    let setCapacity = (value: number) => {
      void value;
    };
    const arena = createRoot((stop) => {
      dispose = stop;
      const [capacity, updateCapacity] = createSignal(2);
      setCapacity = updateCapacity;
      return createSparseHistory(gpu, () => ({
        grids: [
          { width: 9, height: 7, layers: 4 },
          { width: 5, height: 7, layers: 4 },
        ],
        capacity: capacity(),
        label: 'Sparse test',
        recordWords,
      }));
    });
    const { device } = gpu;
    try {
      const layout = arena()!.layout;
      let attempts = 0;
      for (;;) {
        const r = arena()!;
        const pipeline = gpu.computePipeline({
          shader: (x) => `
        struct Words{values:array<atomic<u32>>}
        ${x.bindVarBuffer('storage', 'current:Words', r.buffers()[0])}
        ${sparseHistoryWGSL('s', layout, 'current', 'current')}
        @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
          let cell=id.x;if cell>=${layout.cells}u{return;}
          // A whole first deep layer is empty, but the following ones are live.
          let info=sCell(cell);if cell>=63u&&cell<126u{return;}
          var words:array<u32,${recordWords}>;words[0]=cell;words[8]=cell+1u;${recordWords >= 14 ? 'words[10]=71u;words[11]=9u;words[13]=3u;' : ''}
          sStore(cell*2u,words);words[0]^=123u;sStore(cell*2u+1u,words);
        }`,
        });
        const encoder = device.createCommandEncoder();
        r.begin(encoder, 0, false);
        gpu.computePass(encoder, {}, (pass) => {
          pass.setPipeline(pipeline.pipeline);
          pipeline.bindGroups.forEach((b, i) => pass.setBindGroup(i, b));
          pass.dispatchWorkgroups(Math.ceil(layout.cells / 64));
        });
        r.encodeStatus(encoder, 0);
        device.queue.submit([encoder.finish()]);
        r.mapStatus();
        attempts++;
        if (attempts === 1) {
          const previous = r.buffers().slice(),
            samples = r.sampleReservation;
          const create = device.createBuffer;
          device.createBuffer = (descriptor) => {
            if (descriptor.label === 'Sparse test 0')
              throw Error('Injected allocation failure');
            return create.call(device, descriptor);
          };
          try {
            await expect(r.finish(0)).rejects.toThrow(
              'previous cache is retained'
            );
            expect(r.buffers()).toEqual(previous);
            expect(r.sampleReservation).toBe(samples);
            expect(gpu.resources.has(previous[1])).toBe(true);
          } finally {
            device.createBuffer = create;
          }
          continue;
        }
        if (await r.finish(0)) break;
        expect(attempts).toBeLessThan(8);
      }
      expect(attempts).toBeGreaterThan(1);
      const buffer = arena()!.buffers()[0];
      const read = device.createBuffer({
        size: buffer.size,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      try {
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(buffer, read);
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const words = new Uint32Array(read.getMappedRange());
        for (let cell = 0; cell < layout.cells; cell++) {
          const at = sparseHistoryAddress(layout, words, cell * 2);
          if (cell >= 63 && cell < 126) {
            expect(at).toBe(-1);
            continue;
          }
          expect(at).toBeGreaterThanOrEqual(layout.payload);
          expect(words[at]).toBe(cell);
          expect(words[at + 8]).toBe(cell + 1);
          expect(words[sparseHistoryAddress(layout, words, cell * 2 + 1)]).toBe(
            cell ^ 123
          );
          expect(
            words[sparseHistoryAddress(layout, words, cell * 2 + 1) + 8]
          ).toBe(cell + 1);
        }
        read.unmap();
      } finally {
        read.destroy();
      }
      const old = arena()!.buffers().slice();
      setCapacity(3);
      const next = arena()!;
      const copied = device.createBuffer({
        size: next.buffers()[0].size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      try {
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(next.buffers()[0], copied);
        device.queue.submit([encoder.finish()]);
        await copied.mapAsync(GPUMapMode.READ);
        const words = new Uint32Array(copied.getMappedRange());
        for (let cell = 0; cell < layout.cells; cell++) {
          const at = sparseHistoryAddress(next.layout, words, cell * 3);
          if (cell >= 63 && cell < 126) {
            expect(at).toBe(-1);
            continue;
          }
          expect(words[at]).toBe(cell);
          expect(
            words[sparseHistoryAddress(next.layout, words, cell * 3 + 1)]
          ).toBe(cell ^ 123);
          expect(sparseHistoryAddress(next.layout, words, cell * 3 + 2)).toBe(
            -1
          );
        }
        if (recordWords >= 14) {
          const at = sparseHistoryAddress(next.layout, words, 0);
          expect(words[at + 10]).toBe(71);
          expect(words[at + 11]).toBe(9);
          expect(words[at + 13]).toBe(3);
        }
        expect([...gpu.resources]).not.toContain(old[0]);
        expect([...gpu.resources]).not.toContain(old[1]);
        copied.unmap();
      } finally {
        copied.destroy();
      }
      const probe = device.createBuffer({
        size: recordWords * 2 * 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const probeEncoder = device.createCommandEncoder();
      const cleanup = gatherSparseSamples(
        gpu,
        probeEncoder,
        next.buffers()[0],
        next.layout,
        0,
        2,
        probe
      );
      try {
        device.queue.submit([probeEncoder.finish()]);
        await probe.mapAsync(GPUMapMode.READ);
        const words = new Uint32Array(probe.getMappedRange());
        expect(words[8]).toBe(1);
        expect(words[recordWords + 8]).toBe(1);
        expect(words[recordWords]).toBe(123);
        probe.unmap();
      } finally {
        cleanup();
        probe.destroy();
      }
    } finally {
      dispose();
      gpu.dispose();
    }
  }
);
