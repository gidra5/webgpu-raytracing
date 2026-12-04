import { expect, it } from 'vitest';
import coordinates from '../src/shaders/multiviewCoordinates';
import footprint from '../src/shaders/multiviewFootprint';
import {
  defaultMultiviewSettings,
  type CacheLayer,
} from '../src/multiview/types';
import {
  resolveCache,
  phi,
  planePoint,
  triangleFragmentInterval,
  type V3,
} from '../src/multiview/projection';
import type { SurfaceTriangle } from '../src/multiview/surfaces';

it('agrees on clipped f32 triangle footprints in all views and planes on anisotropic grids', async () => {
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
  const cases: {
    triangle: SurfaceTriangle;
    view: number;
    d: CacheLayer;
    x: number;
    y: number;
    expected: readonly [number, number] | undefined;
  }[] = [];
  for (const v of layout.views)
    for (let plane = 0; plane < 5; plane++)
      for (let i = 0; i < 20; i++) {
        const width = i % 2 ? 17 : 5,
          height = i % 2 ? 9 : 13;
        const z = 1 + i * 7,
          u = Math.sin(i * 3.7) * v.halfU * 0.8,
          vv = Math.sin(i * 7.1) * v.halfV * 0.8;
        const p: V3 = [u * z, vv * z, z],
          a: V3 = [z * v.halfU * 0.3, z * v.halfV * 0.1, z * 0.2],
          b: V3 = [-z * v.halfU * 0.1, z * v.halfV * 0.4, -z * 0.1];
        const triangle = [
          p.map((x, k) => Math.fround(x + a[k])),
          p.map((x, k) => Math.fround(x + b[k])),
          p.map((x, k) => Math.fround(x - a[k] - b[k])),
        ] as unknown as SurfaceTriangle;
        const q = planePoint(phi(p, v), plane),
          half = plane < 3 ? v.halfU : v.halfV;
        const x = Math.max(
          0,
          Math.min(width - 1, Math.floor(((q[0] / half) * 0.5 + 0.5) * width))
        );
        const y = Math.max(
          0,
          Math.min(
            height - 1,
            Math.floor(
              (plane === 0 ? (q[1] / v.halfV) * 0.5 + 0.5 : q[1]) * height
            )
          )
        );
        const d = {
          ...layout.layers.find((d) => d.view === v.id && d.plane === plane)!,
          width,
          height,
        };
        cases.push({
          triangle,
          view: v.id,
          d,
          x,
          y,
          expected: triangleFragmentInterval(triangle, v, d, x, y),
        });
      }
  const raw = new ArrayBuffer(cases.length * 80),
    f = new Float32Array(raw),
    u = new Uint32Array(raw);
  cases.forEach((c, i) => {
    c.triangle.forEach((p, k) => f.set(p, i * 20 + k * 4));
    u.set(
      [c.view, c.d.plane, c.d.width, c.d.height, c.x, c.y, 0, 0],
      i * 20 + 12
    );
  });
  const adapter = await navigator.gpu.requestAdapter();
  expect(adapter).toBeTruthy();
  const device = await adapter!.requestDevice();
  device.pushErrorScope('validation');
  const buffers: GPUBuffer[] = [];
  const buffer = (size: number, usage: number) => {
    const b = device.createBuffer({ size, usage });
    buffers.push(b);
    return b;
  };
  try {
    const parameters = buffer(
        cfg.byteLength,
        GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      ),
      input = buffer(
        raw.byteLength,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
      ),
      output = buffer(
        cases.length * 16,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
      ),
      read = buffer(
        output.size,
        GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
      );
    device.queue.writeBuffer(parameters, 0, cfg);
    device.queue.writeBuffer(input, 0, raw);
    const code = `struct Params{c:array<vec4u,16>,views:array<vec4f,24>}
      struct Case{triangle:array<vec4f,3>,config:vec4u,cell:vec4u}
      @group(0) @binding(0) var<uniform> mvParameters:Params;
      @group(0) @binding(1) var<storage,read> cases:array<Case>;
      @group(0) @binding(2) var<storage,read_write> output:array<vec4f>;
      const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));const viewInvMatrix=viewMatrix;
      ${coordinates}${footprint}
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){if id.x>=${cases.length}u{return;}let c=cases[id.x];output[id.x]=vec4f(mvTriangleInterval(array<vec3f,3>(c.triangle[0].xyz,c.triangle[1].xyz,c.triangle[2].xyz),c.config.x,c.config.y,c.config.zw,c.cell.xy),0);}`;
    const module = device.createShaderModule({ code });
    const compilation = await module.getCompilationInfo();
    expect(
      compilation.messages
        .filter((m) => m.type === 'error')
        .map((m) => m.message)
    ).toEqual([]);
    const pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module,
        entryPoint: 'main',
      },
    });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [parameters, input, output].map((buffer, binding) => ({
        binding,
        resource: { buffer },
      })),
    });
    const encoder = device.createCommandEncoder(),
      pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(cases.length / 64));
    pass.end();
    encoder.copyBufferToBuffer(output, 0, read, 0, output.size);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(read.getMappedRange());
    cases.forEach((c, i) => {
      expect(result[i * 4 + 2], `case ${i}`).toBe(c.expected ? 1 : 0);
      if (c.expected) {
        for (let k = 0; k < 2; k++)
          expect(
            Math.abs(result[i * 4 + k] - c.expected[k]),
            `case ${i}, end ${k}`
          ).toBeLessThan(5e-5);
      }
    });
    read.unmap();
    expect(await device.popErrorScope()).toBeNull();
  } finally {
    buffers.forEach((b) => b.destroy());
    device.destroy();
  }
});
