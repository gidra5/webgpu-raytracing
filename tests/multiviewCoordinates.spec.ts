import { expect, it } from 'vitest';
import { viewBasisWGSL } from '../src/cacheViews';
import { defaultMultiviewSettings } from '../src/multiview/types';
import { resolveCache, type V3 } from '../src/multiview/projection';
import {
  ownerView,
  toView,
  fromView,
  phi,
  inversePhi,
} from './support/cacheCoordinates';

it('preserves exclusive view ownership and logarithmic coordinate round trips', () => {
  const layout = resolveCache(
    defaultMultiviewSettings(),
    { fov: 1.7, fovOrientation: 0, projectionType: 2, near: 0.01, far: 1000 },
    320,
    180
  );
  for (const p of [
    [1, 2, 3],
    [-4, 2, -3],
    [10, -5, 0.1],
    [0, -2, 0.1],
    [0, 0, -5],
  ] as V3[]) {
    const id = ownerView(p, layout.a, layout.b),
      local = toView(p, id),
      v = layout.views[id];
    expect(local[2]).toBeGreaterThan(0);
    const world = fromView(inversePhi(phi(local, v), v), id);
    world.forEach((x, i) => expect(x).toBeCloseTo(p[i], 9));
  }
  expect(ownerView([1, 1, 1], 1, 1)).toBe(0);
  expect(ownerView([1, 1, -1], 1, 1)).toBe(1);
  expect(ownerView([2, 2, 1], 1, 1)).toBe(2);
});

it('agrees with the active GPU view basis and seam tie order', async () => {
  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: 'high-performance',
  });
  expect(adapter).toBeTruthy();
  const device = await adapter!.requestDevice();
  device.pushErrorScope('validation');
  const points: V3[] = [
    [1, 1, 1],
    [-1, -1, -1],
    [2, 2, 1],
    [-2, 1, 0],
    [0, 2, 1],
    [0, -2, 1],
    [0.5, 0.25, 4],
  ];
  const input = new Float32Array(points.flatMap((p) => [...p, 0]));
  const storage = device.createBuffer({
    size: input.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(storage, 0, input);
  const output = device.createBuffer({
    size: input.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const read = device.createBuffer({
    size: input.byteLength,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    const module = device.createShaderModule({
      code:
        viewBasisWGSL +
        `
   @group(0) @binding(0) var<storage,read> input:array<vec4f>;
   @group(0) @binding(1) var<storage,read_write> output:array<vec4f>;
   @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) i:vec3u){
    let p=input[i.x].xyz;let owner=cacheViewOwner(p,vec2f(1));let local=cacheViewPoint(p,owner);
    output[i.x]=vec4f(cacheFromView(local,owner),f32(owner));
   }`,
    });
    const pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [storage, output].map((buffer, binding) => ({
        binding,
        resource: { buffer },
      })),
    });
    const encoder = device.createCommandEncoder(),
      pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(points.length);
    pass.end();
    encoder.copyBufferToBuffer(output, 0, read, 0, input.byteLength);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(read.getMappedRange());
    points.forEach((p, i) => {
      expect(Array.from(data.subarray(i * 4, i * 4 + 3))).toEqual(p);
      expect(data[i * 4 + 3]).toBe(ownerView(p, 1, 1));
    });
    read.unmap();
    expect(await device.popErrorScope()).toBeNull();
  } finally {
    storage.destroy();
    output.destroy();
    read.destroy();
    device.destroy();
  }
});
