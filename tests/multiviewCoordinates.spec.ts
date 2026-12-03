import { expect, it } from 'vitest';
import coordinates from '../src/shaders/multiviewCoordinates';
import { defaultMultiviewSettings } from '../src/multiview/types';
import {
  resolveCache,
  ownerView,
  toView,
  phi,
  inversePhi,
  type V3,
} from '../src/multiview/projection';

it('agrees with native f32 GPU projection, seam ownership and logarithmic inversion', async () => {
  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: 'high-performance',
  });
  expect(adapter).toBeTruthy();
  const device = await adapter!.requestDevice();
  device.pushErrorScope('validation');
  const resources: GPUBuffer[] = [];
  const buffer = (size: number, usage: number) => {
    const b = device.createBuffer({ size, usage });
    resources.push(b);
    return b;
  };
  try {
    const layout = resolveCache(
      defaultMultiviewSettings(),
      { fov: 1.7, fovOrientation: 0, projectionType: 2, near: 0.01, far: 1000 },
      320,
      180,
      1
    );
    const cfg = new Float32Array(160);
    cfg.set([layout.a, layout.b, layout.near, layout.far], 44);
    for (const v of layout.views)
      cfg.set(
        [
          v.halfU,
          v.halfV,
          v.near,
          v.far,
          v.b,
          v.logRange,
          v.scale,
          0,
          v.axes.u,
          v.axes.v,
          v.axes.w,
          0,
          0,
          0,
          0,
          0,
        ],
        64 + v.id * 16
      );
    const count = 1024,
      input = new Float32Array(count * 4);
    for (let i = 0; i < count; i++)
      input.set(
        [
          Math.sin(i * 7.3 + 0.1) * 100,
          Math.sin(i * 9.1 + 0.3) * 100,
          Math.sin(i * 3.7 + 0.7) * 100,
          0,
        ],
        i * 4
      );
    input.set([layout.a, layout.b, 1, 0], 0);
    const params = buffer(
        cfg.byteLength,
        GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      ),
      points = buffer(
        input.byteLength,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
      ),
      output = buffer(
        count * 32,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
      ),
      readback = buffer(
        count * 32,
        GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
      );
    device.queue.writeBuffer(params, 0, cfg);
    device.queue.writeBuffer(points, 0, input);
    const code = `struct MVParameters {c:array<vec4u,16>,views:array<vec4f,24>}
      @group(0) @binding(0) var<uniform> mvParameters:MVParameters;
      @group(0) @binding(1) var<storage,read> points:array<vec4f>;
      @group(0) @binding(2) var<storage,read_write> output:array<vec4f>;
      const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));const viewInvMatrix=viewMatrix;
      ${coordinates}
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){if id.x>=${count}u{return;}
      let point=points[id.x].xyz;let owner=mvViewOwner(point);let p=mvView(point,owner);let q=vec3f(p.xy/p.z,mvDepth(p.z,owner));let z=mvDepthInverse(q.z,owner);
      output[id.x*2u]=vec4f(q,f32(owner));let cell=mvCell(q,vec4u(owner,0,0,32),vec4u(32,1,0,0));output[id.x*2u+1u]=vec4f(mvFromView(vec3f(q.xy*z,z),owner),f32(cell.x+cell.y*32));}`;
    const pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code }),
        entryPoint: 'main',
      },
    });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [params, points, output].map((buffer, binding) => ({
        binding,
        resource: { buffer },
      })),
    });
    const encoder = device.createCommandEncoder(),
      pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(count / 64);
    pass.end();
    encoder.copyBufferToBuffer(output, 0, readback, 0, count * 32);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(readback.getMappedRange());
    expect(result[7]).toBe(1023);
    for (let i = 0; i < count; i++) {
      const p = Array.from(input.subarray(i * 4, i * 4 + 3)) as unknown as V3;
      const owner = ownerView(p, Math.fround(layout.a), Math.fround(layout.b));
      expect(result[i * 8 + 3]).toBe(owner);
      const q = phi(toView(p, owner), layout.views[owner]);
      q.forEach((v, k) =>
        expect(Math.abs(result[i * 8 + k] - v)).toBeLessThan(2e-6)
      );
      p.forEach((v, k) =>
        expect(Math.abs(result[i * 8 + 4 + k] - v)).toBeLessThan(0.001)
      );
      expect(inversePhi(q, layout.views[owner]).every(Number.isFinite)).toBe(
        true
      );
    }
    readback.unmap();
    expect(await device.popErrorScope()).toBeNull();
  } finally {
    for (const b of resources) b.destroy();
    device.destroy();
  }
});
