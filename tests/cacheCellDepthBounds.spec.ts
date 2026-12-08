import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { cacheCellDepthBoundsWGSL } from '../src/shaders/cacheViewProjection';

it('keeps depth-slab bounds below distance to every known contained point', async () => {
  const cases: {
    query: number[];
    point: number[];
    range: number[];
    kind: number;
  }[] = [];
  let state = 0x8e721bc9;
  const random = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
  for (let kind = 0; kind < 5; kind++) {
    for (const exponent of [-12, -6, 0, 6, 12]) {
      for (const slopeExponent of [-12, -6, 0, 6, 12, 20]) {
        for (let sample = 0; sample < 32; sample++) {
          const z = Math.fround(10 ** exponent * (0.5 + random()));
          const point = [
            Math.fround((random() * 2 - 1) * z),
            Math.fround((random() * 2 - 1) * z),
            z,
          ];
          const axis = kind < 3 ? 1 : 0;
          const sign = kind % 2 === 1 ? 1 : -1;
          if (kind > 0)
            point[axis] = Math.fround(sign * z * 10 ** slopeExponent);
          const depth = kind === 0 ? z : (sign * point[axis]) / z;
          const spread = 0.001 + random() * 0.5;
          const range = [
            Math.fround(depth * (1 - spread)),
            Math.fround(depth * (1 + spread)),
            1,
          ];
          expect(depth).toBeGreaterThanOrEqual(range[0]);
          expect(depth).toBeLessThanOrEqual(range[1]);
          const scale = Math.max(...point.map(Math.abs));
          const query =
            sample % 4 === 0
              ? [...point]
              : sample % 4 === 1
                ? point.map((v) =>
                    Math.fround(v * (1 + (random() - 0.5) * 1e-6))
                  )
                : [
                    Math.fround((random() * 4 - 2) * scale),
                    Math.fround((random() * 4 - 2) * scale),
                    Math.fround(z * (0.1 + random() * 3)),
                  ];
          cases.push({ query, point, range, kind });
        }
      }
    }
  }
  const valid = cases.length;
  for (const range of [
    [2, 1, 1],
    [1, 2, 0],
    [NaN, 2, 1],
    [0, Infinity, 1],
  ])
    cases.push({ query: [0, 0, 1], point: [0, 0, 2], range, kind: 1 });
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const input = gpu.createStorageBuffer(
    cases.length * 48,
    'Depth-slab property inputs',
    GPUBufferUsage.COPY_DST
  );
  const output = gpu.createStorageBuffer(
    cases.length * 4,
    'Depth-slab lower bounds',
    GPUBufferUsage.COPY_SRC
  );
  const read = gpu.device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const data = new Float32Array(cases.length * 12);
  cases.forEach((c, i) => {
    data.set([...c.query, c.kind, ...c.point, 0, ...c.range, 0], i * 12);
  });
  gpu.device.queue.writeBuffer(input, 0, data);
  gpu.device.pushErrorScope('validation');
  try {
    const pipeline = await gpu.computePipelineAsync({
      shader: (x) => `
        ${cacheCellDepthBoundsWGSL}
        struct Case{query:vec4f,point:vec4f,range:vec4f}
        ${x.bindVarBuffer('read-only-storage', 'cases:array<Case>', input)}
        ${x.bindVarBuffer('storage', 'bounds:array<f32>', output)}
        @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
          if id.x<${cases.length}u{let c=cases[id.x];bounds[id.x]=cacheCellDepthDistanceLowerBound(c.query.xyz,u32(c.query.w),c.range.xyz);}
        }`,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(Math.ceil(cases.length / 64));
    });
    encoder.copyBufferToBuffer(output, read);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const bounds = new Float32Array(read.getMappedRange());
    let positive = 0;
    for (let i = 0; i < valid; i++) {
      const c = cases[i];
      const distance = Math.hypot(...c.query.map((v, k) => v - c.point[k]));
      const tolerance =
        2e-6 * Math.max(1, ...c.query.map(Math.abs), ...c.point.map(Math.abs));
      expect(Number.isFinite(bounds[i]), 'finite bound ' + i).toBe(true);
      expect(bounds[i], 'nonnegative bound ' + i).toBeGreaterThanOrEqual(0);
      expect(bounds[i], 'conservative bound ' + i).toBeLessThanOrEqual(
        distance + tolerance
      );
      positive += Number(bounds[i] > tolerance);
    }
    expect(positive).toBeGreaterThan(100);
    expect(Array.from(bounds.subarray(valid))).toEqual([0, 0, 0, 0]);
    read.unmap();
    expect(await gpu.device.popErrorScope()).toBeNull();
  } finally {
    read.destroy();
    input.destroy();
    output.destroy();
    gpu.dispose();
  }
}, 60000);
