import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { cacheFootprintWGSL } from '../src/shaders/cacheFootprint';

it('bounds planar fragments on all five projections, including grazing and singular footprints', async () => {
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  const { device } = gpu;
  // Independent double-precision point evaluation supplies dense interior probes.
  const bounds = [1.2, 0.8, 0.01, 40],
    linear = 1,
    log = Math.log(41 / 1.01),
    dims = [16, 12, 32];
  const cases = [
    { plane: 0, cell: [8, 6], n: [0, 0, 1], d: 4 },
    { plane: 0, cell: [10, 7], n: [0.4, -0.3, 1], d: 4 },
    { plane: 1, cell: [8, 18], n: [0, 1, 0], d: 0.6 },
    { plane: 2, cell: [8, 18], n: [0, -1, 0], d: 0.6 },
    { plane: 3, cell: [6, 18], n: [1, 0, 0], d: 0.6 },
    { plane: 4, cell: [6, 18], n: [-1, 0, 0], d: 0.6 },
    { plane: 0, cell: [8, 6], n: [1, 0, 0], d: 1 },
  ];
  const values = new Float32Array(cases.length * 8);
  cases.forEach((c, i) =>
    values.set([c.plane, ...c.cell, 2, ...c.n, c.d], i * 8)
  );
  const input = gpu.createStorageBuffer(
      values.byteLength,
      'Footprint cases',
      GPUBufferUsage.COPY_DST
    ),
    output = gpu.createStorageBuffer(
      cases.length * 16,
      'Footprint ranges',
      GPUBufferUsage.COPY_SRC
    );
  gpu.writeBuffer(input, 0, values);
  const pipeline = gpu.computePipeline({
    shader: (x) => `
    ${x.bindVarBuffer('read-only-storage', 'cases:array<vec4f>', input)}
    ${x.bindVarBuffer('storage', 'ranges:array<vec4f>', output)}
    ${cacheFootprintWGSL}
    @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3u){
      let c=cases[id.x*2u];let e=cases[id.x*2u+1u];let range=footprintInterval(u32(c.x),vec2u(c.yz),c.w,e,vec4f(${bounds}),vec2f(${linear},${log}),vec3u(${dims}));ranges[id.x]=vec4f(range,0);
    }`,
  });
  const read = device.createBuffer({
    size: cases.length * 16,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pass.setBindGroup(0, pipeline.bindGroups[0]);
      pass.dispatchWorkgroups(cases.length);
    });
    encoder.copyBufferToBuffer(output, read);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const ranges = new Float32Array(read.getMappedRange());
    for (let k = 0; k < cases.length; k++) {
      const c = cases[k],
        a = ranges[k * 4],
        b = ranges[k * 4 + 1];
      if (k === cases.length - 1) {
        expect(ranges[k * 4 + 2]).toBe(0);
        continue;
      }
      expect(ranges[k * 4 + 2]).toBe(1);
      const size =
        c.plane === 0
          ? dims.slice(0, 2)
          : [c.plane < 3 ? dims[0] : dims[1], dims[2]];
      for (let y = 0; y <= 20; y++)
        for (let x = 0; x <= 20; x++) {
          const q = [c.cell[0] - 0.5 + x / 10, c.cell[1] - 0.5 + y / 10];
          let depth: number;
          if (c.plane === 0) {
            const u = ((q[0] / size[0]) * 2 - 1) * bounds[0],
              v = ((q[1] / size[1]) * 2 - 1) * bounds[1];
            depth = c.d / (c.n[0] * u + c.n[1] * v + c.n[2]);
          } else {
            const z = 1.01 * Math.exp((q[1] / size[1]) * log) - 1,
              u =
                ((q[0] / size[0]) * 2 - 1) *
                (c.plane < 3 ? bounds[0] : bounds[1]);
            const divisor = c.plane < 3 ? c.n[1] : c.n[0],
              other = c.plane < 3 ? c.n[0] : c.n[1];
            depth =
              ((c.plane % 2 ? 1 : -1) * (c.d / z - other * u - c.n[2])) /
              divisor;
          }
          const maximum = c.plane === 0 ? 40 : c.plane < 3 ? 0.8 : 1.2;
          if (depth < 0 || depth > maximum) continue;
          expect(depth).toBeGreaterThanOrEqual(a - 2e-5);
          expect(depth).toBeLessThanOrEqual(b + 2e-5);
        }
    }
    read.unmap();
  } finally {
    read.destroy();
    gpu.dispose();
  }
});
