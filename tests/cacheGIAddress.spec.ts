import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import {
  sparseHistoryLayout,
  sparseHistoryAddress,
  type SparseHistoryLayout,
} from '../src/sparseHistory';
import {
  cacheGIAddress,
  cacheGIDescriptors,
} from '../src/shaders/cacheGIAddress';

it('addresses dense, sparse, missing and mixed-resolution GI records like the CPU reference', async () => {
  const C = 3,
    W = 22;
  const primary = sparseHistoryLayout(
    [{ width: 7, height: 5, layers: 4 }],
    C,
    W
  );
  const aux = sparseHistoryLayout(
    [
      { width: 5, height: 7, layers: 3 },
      { width: 3, height: 4, layers: 4 },
      { width: 2, height: 9, layers: 2 },
    ],
    C,
    W
  );
  const make = (layout: SparseHistoryLayout) => {
    const data = new Uint32Array(layout.payload + layout.cells * C * W);
    let handle = 0;
    for (const p of layout.planes)
      for (
        let cell = p.first;
        cell < p.first + p.width * p.height * p.layers;
        cell++
      ) {
        const deep = cell >= p.first + p.width * p.height;
        if (deep) {
          if (cell % 3 !== 0) continue;
          const at = cell - p.dense - p.width * p.height;
          data[layout.directory + at] = ++handle;
          data[layout.lookup + at] = handle;
        }
        for (let k = 0; k < C; k++) {
          const at = sparseHistoryAddress(layout, data, cell * C + k);
          data[at + 8] = 1;
          data[at + 10] = (cell * C + k) ^ 12345;
        }
      }
    return data;
  };
  const p = make(primary),
    a = make(aux),
    metadata = cacheGIDescriptors(primary, aux, {
      primary: (p.length - primary.payload) / W,
      total: (p.length - primary.payload + a.length - aux.payload) / W,
    });
  const primarySlots = primary.cells * C,
    total = primarySlots + aux.cells * C;
  const physical = (p.length - primary.payload) / W;
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  try {
    const input = [p, a, metadata].map((data) => {
      const buffer = gpu.createStorageBuffer(
        data.byteLength,
        'GI addressing fixture',
        GPUBufferUsage.COPY_DST
      );
      gpu.writeBuffer(buffer, 0, data);
      return buffer;
    });
    const output = gpu.createStorageBuffer(
      total * 16,
      'GI address results',
      GPUBufferUsage.COPY_SRC
    );
    const read = gpu.device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
      const job = gpu.computePipeline({
        shader: (x) => `
        struct Primary{allocation:array<u32,${primary.lookup}>,values:array<u32>}
        struct Auxiliary{allocation:array<u32,${aux.lookup}>,values:array<u32>}
        struct Descriptor{payloads:vec4u,dimensions:vec4u,capacities:vec4u,planes:array<vec4u,${aux.planes.length}>}
        const SAMPLE_CAPACITY=${C}u;
        ${x.bindVarBuffer('read-only-storage', 'currentHistory:Primary', input[0])}
        ${x.bindVarBuffer('read-only-storage', 'rescueCurrent:Auxiliary', input[1])}
        ${x.bindVarBuffer('read-only-storage', 'cacheGI:Descriptor', input[2])}
        ${x.bindVarBuffer('storage', 'output:array<vec4u>', output)}
        ${cacheGIAddress(W, primarySlots)}
        @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){if id.x>=${total}u{return;}let at=giAddress(id.x);output[id.x]=vec4u(at,giPhysical(id.x),giWord(at,10u));}
      `,
      });
      const encoder = gpu.device.createCommandEncoder();
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(job.pipeline);
        job.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
        pass.dispatchWorkgroups(Math.ceil(total / 64));
      });
      encoder.copyBufferToBuffer(output, read);
      gpu.device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const result = new Uint32Array(read.getMappedRange());
      for (let slot = 0; slot < total; slot++) {
        const isPrimary = slot < primarySlots,
          layout = isPrimary ? primary : aux,
          data = isPrimary ? p : a,
          local = isPrimary ? slot : slot - primarySlots;
        const at = sparseHistoryAddress(layout, data, local);
        const expected =
          at < 0
            ? [+isPrimary, 0xffffffff, 0xffffffff, 0]
            : [
                +isPrimary,
                at - layout.lookup,
                (isPrimary ? 0 : physical) + (at - layout.payload) / W,
                data[at + 10],
              ];
        expect(
          Array.from(result.subarray(slot * 4, slot * 4 + 4)),
          String(slot)
        ).toEqual(expected);
      }
      read.unmap();
    } finally {
      read.destroy();
    }
  } finally {
    gpu.dispose();
  }
});
