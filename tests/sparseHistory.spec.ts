import { expect, it } from 'vitest';
import { createRoot, createSignal } from 'solid-js';
import { createGPU } from '../src/gpu';
import {
  createSparseHistory,
  sparseHistoryAddress,
  sparseHistoryWGSL,
  gatherSparseSamples,
} from '../src/sparseHistory';

it.each([10, 22])(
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
          var words:array<u32,${recordWords}>;words[0]=cell;words[8]=cell+1u;${recordWords >= 14 ? 'words[10]=71u;words[11]=9u;words[13]=3u;words[14]=42u;' : ''}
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
          expect(words[at + recordWords]).toBe(cell ^ 123);
          expect(words[at + recordWords + 8]).toBe(cell + 1);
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
          expect(words[at + recordWords]).toBe(cell ^ 123);
          expect(words[at + recordWords * 2 + 8]).toBe(0);
        }
        if (recordWords >= 14) {
          const at = sparseHistoryAddress(next.layout, words, 0);
          expect(words[at + 10]).toBe(71);
          expect(words[at + 11]).toBe(9);
          expect(words[at + 13]).toBe(3);
          expect(words[at + 14]).toBe(42);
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
