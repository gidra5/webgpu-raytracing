import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import structs from '../src/shaders/structs';
import constants from '../src/shaders/constants';
import intervals from '../src/shaders/intervals';
import intersections from '../src/shaders/rayIntersect';

it('keeps parallel, boundary and clipped box queries consistent with slab intervals', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const cases: number[][] = [];
  const add = (p: number[], d: number[], lo = 0, hi = 100) =>
    cases.push([...p, lo, ...d, hi, -1, -1, -1, 0, 1, 1, 1, 0]);
  // Parallel origins inside, exactly on either boundary, and just outside.
  for (let axis = 0; axis < 3; axis++)
    for (const side of [-1.001, -1, -0.5, 0, 1, 1.001])
      for (const sign of [-1, 1]) {
        const p = [0, 0, 0],
          d = [0, 0, 0];
        p[axis] = side;
        d[(axis + 1) % 3] = sign;
        add(p, d);
        d[axis] = sign * 1e-25; // Deliberately treated as parallel.
        add(p, d);
      }
  add([0, 0, 4], [0, 0, -1], 0, 2.99);
  add([0, 0, 4], [0, 0, -1], 0, 3);
  add([0, 0, 4], [0, 0, -1], 5, 5);
  add([0, 0, 4], [0, 0, -1], 5.01, 6);
  add([0, 0, 4], [0, 0, -1], 6, 5);
  // Independent deterministic corpus, including negative/zero ray components.
  let seed = 20261208;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
  for (let i = 0; i < 1027; i++) {
    const p = Array.from({ length: 3 }, () => (random() - 0.5) * 8);
    const d = Array.from({ length: 3 }, () => (random() - 0.5) * 2);
    if (i % 3 === 0) d[i % 3] = -0;
    add(p, d, random(), 2 + random() * 10);
  }
  const data = new Float32Array(cases.flat());
  const input = gpu.createStorageBuffer(
    data.byteLength,
    'Box query fixtures',
    GPUBufferUsage.COPY_DST
  );
  const output = gpu.createStorageBuffer(
    cases.length * 8,
    'Box query results',
    GPUBufferUsage.COPY_SRC
  );
  const readback = gpu.device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  gpu.device.pushErrorScope('validation');
  try {
    gpu.device.queue.writeBuffer(input, 0, data);
    const { pipeline, bindGroups } = gpu.computePipeline({
      shader: (x) => `
      ${structs}${constants}${intervals}${intersections}
      fn faceVertex(f:Face,i:u32)->vec3f{return f.p0;}
      fn visibleMaterial(f:Face,uv:vec2f,front:bool)->bool{return true;}
      ${x.bindVarBuffer('read-only-storage', 'fixtures:array<vec4f>', input)}
      ${x.bindVarBuffer('storage', 'results:array<vec2f>', output)}
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
        if id.x>=${cases.length}u{return;}let at=id.x*4u;
        let ray=Ray(fixtures[at].xyz,fixtures[at+1u].xyz);
        let bound=BoundingVolume(fixtures[at+2u].xyz,0,fixtures[at+3u].xyz,0u);
        let hit=intersectBox(prepareBoxRay(ray),bound,Interval(fixtures[at].w,fixtures[at+1u].w));
        results[id.x]=vec2f(f32(hit.hit),hit.t);
      }`,
    });
    const encoder = gpu.device.createCommandEncoder(),
      pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
    pass.dispatchWorkgroups(Math.ceil(cases.length / 64));
    pass.end();
    encoder.copyBufferToBuffer(output, readback);
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const actual = new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    for (let i = 0; i < cases.length; i++) {
      const at = i * 16;
      let near = data[at + 3],
        far = data[at + 7],
        outside = false;
      for (let axis = 0; axis < 3; axis++) {
        const p = data[at + axis],
          d = data[at + 4 + axis];
        if (Math.abs(d) < 1e-20) {
          outside ||= p < -1 || p > 1;
          continue;
        }
        const a = (-1 - p) / d,
          b = (1 - p) / d;
        near = Math.max(near, Math.min(a, b));
        far = Math.min(far, Math.max(a, b));
      }
      const hit = !outside && near <= far;
      expect(actual[i * 2], `box case ${i}`).toBe(Number(hit));
      if (hit)
        expect(actual[i * 2 + 1], `box distance ${i}`).toBeCloseTo(near, 5);
      expect(Number.isFinite(actual[i * 2 + 1]), `finite box result ${i}`).toBe(
        true
      );
    }
    expect((await gpu.device.popErrorScope())?.message).toBeUndefined();
  } finally {
    readback.destroy();
    gpu.dispose();
  }
});
