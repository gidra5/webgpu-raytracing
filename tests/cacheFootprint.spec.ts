import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { cacheFootprintWGSL } from '../src/shaders/cacheFootprint';

it('clips grazing camera footprints to finite near/far bounds without whole-plane searches', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const cases = [
    { pixel: [7, 6], equation: [1, 0, 0.01, 0.001] },
    { pixel: [7, 6], equation: [-1, 0, -0.01, -0.001] },
    { pixel: [8, 6], equation: [1, 0, 0, 0.02] },
    { pixel: [7, 6], equation: [1, 0, 0, 0.02] },
    { pixel: [8, 6], equation: [0, 0, 1, 4] },
  ];
  const output = gpu.createStorageBuffer(
    cases.length * 9 * 16,
    'Clipped patches',
    GPUBufferUsage.COPY_SRC
  );
  const read = gpu.device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const job = await gpu.computePipelineAsync({
      shader: (x) => `
      ${x.bindVarBuffer('storage', 'output:array<vec4f>', output)}
      ${cacheFootprintWGSL}
      @compute @workgroup_size(1) fn main(){
        ${cases
          .map(
            (c, i) => `{
          let p=cameraFootprintPatch(vec2u(${c.pixel}),vec4f(${c.equation}),vec4f(1,1,.1,10),vec2u(16,12));
          output[${i * 9}]=vec4f(f32(p.count));for(var k=0u;k<p.count;k++){output[${i * 9 + 1}u+k]=vec4f(p.points[k],1);}
        }`
          )
          .join('\n')}
      }`,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(job.pipeline);
      pass.setBindGroup(0, job.bindGroups[0]);
      pass.dispatchWorkgroups(1);
    });
    encoder.copyBufferToBuffer(output, read);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(read.getMappedRange());
    cases.forEach((c, i) => {
      const count = values[i * 36];
      if (i === 3) {
        expect(count).toBe(0);
        return;
      }
      expect(count).toBeGreaterThanOrEqual(3);
      expect(count).toBeLessThanOrEqual(6);
      const minimum = [Infinity, Infinity, Infinity],
        maximum = [-Infinity, -Infinity, -Infinity];
      for (let k = 0; k < count; k++) {
        const p = Array.from(
          values.slice(i * 36 + 4 + k * 4, i * 36 + 7 + k * 4)
        );
        expect(p[2]).toBeGreaterThanOrEqual(0.1 - 1e-6);
        expect(p[2]).toBeLessThanOrEqual(10 + 1e-5);
        expect(
          Math.abs(
            p.reduce((v, x, a) => v + c.equation[a] * x, 0) - c.equation[3]
          )
        ).toBeLessThan(2e-6);
        const q = [p[0] / p[2], p[1] / p[2], p[2]];
        q.forEach((v, a) => {
          minimum[a] = Math.min(minimum[a], v);
          maximum[a] = Math.max(maximum[a], v);
        });
      }
      // Independent dense ray/plane intersections must remain inside the patch.
      for (let y = 0; y <= 50; y++)
        for (let x = 0; x <= 50; x++) {
          const ray = [
            ((c.pixel[0] + x / 50) / 16) * 2 - 1,
            ((c.pixel[1] + y / 50) / 12) * 2 - 1,
            1,
          ];
          const z =
            c.equation[3] / ray.reduce((v, a, k) => v + c.equation[k] * a, 0);
          if (!(z >= 0.1 && z <= 10)) continue;
          [ray[0], ray[1], z].forEach((v, a) => {
            expect(v).toBeGreaterThanOrEqual(minimum[a] - 2e-5);
            expect(v).toBeLessThanOrEqual(maximum[a] + 2e-5);
          });
        }
      if (i === 2) expect(maximum[0] - minimum[0]).toBeLessThan(0.125);
    });
    read.unmap();
  } finally {
    read.destroy();
    gpu.dispose();
  }
});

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
