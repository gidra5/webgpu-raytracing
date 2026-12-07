import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { triangleCosineIntegralWGSL } from '../src/shaders/analyticDiffuse';

type V = [number, number, number];
function quadrature(p: V, n: V, a: V, b: V, c: V) {
  const e = b.map((x, i) => x - a[i]),
    f = c.map((x, i) => x - a[i]);
  const g = [
    e[1] * f[2] - e[2] * f[1],
    e[2] * f[0] - e[0] * f[2],
    e[0] * f[1] - e[1] * f[0],
  ];
  const length = Math.hypot(...g),
    N = 192;
  if (!length) return 0;
  const normal = g.map((v) => v / length);
  let sum = 0;
  const sample = (u: number, v: number) => {
    const d = a.map((x, i) => x + e[i] * u + f[i] * v - p[i]);
    const r2 = d.reduce((s, x) => s + x * x, 0);
    return (
      (Math.max(
        0,
        n.reduce((s, x, i) => s + x * d[i], 0)
      ) *
        Math.abs(normal.reduce((s, x, i) => s + x * d[i], 0))) /
      (r2 * r2)
    );
  };
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N - i; j++) {
      sum += sample((i + 1 / 3) / N, (j + 1 / 3) / N);
      if (i + j < N - 1) sum += sample((i + 2 / 3) / N, (j + 2 / 3) / N);
    }
  return (sum * length) / (2 * N * N);
}

it('integrates triangle lights across the horizon, reversed winding, anisotropic geometry and distance', async () => {
  const cases: [V, V, V, V, V][] = [
    [
      [0, 0, 0],
      [0, 0, 1],
      [-1, -1, 1],
      [-1, 1, 1],
      [1, 1, 1],
    ],
    [
      [0, 0, 0],
      [1, 0, 0],
      [-1, -1, 1],
      [-1, 1, 1],
      [1, 1, 1],
    ],
    [
      [0, 0, 0],
      [0, 0, 1],
      [1, 1, 1],
      [-1, 1, 1],
      [-1, -1, 1],
    ],
    [
      [0, 0, 0],
      [0, 0, 1],
      [-1, -1, -1],
      [-1, 1, -1],
      [1, 1, -1],
    ],
    [
      [0, 0, 0],
      [0, 0, 1],
      [-1, -1, 1000],
      [-1, 1, 1000],
      [1, 1, 1000],
    ],
    [
      [0.25, 0.25, -2],
      [0, 0, 1],
      [1.75, -0.25, -1],
      [1.75, 0.25, -1],
      [2.25, 0.25, -1],
    ],
    [
      [0, 0, 0],
      [0, 1, 0],
      [-4, -2, 1],
      [-4, 2, 1],
      [4, 2, 1],
    ],
    [
      [0, 0, 0],
      [1, 0, 0],
      [0, 1, 1],
      [0, -1, 1],
      [0, 1, 2],
    ],
    [
      [0, 0, 0],
      [0, 0, 1],
      [0, 0, 1],
      [1, 0, 1],
      [2, 0, 1],
    ],
  ];
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  const device = gpu.device;
  const input = gpu.createStorageBuffer(
    cases.length * 80,
    'Analytic test triangles',
    GPUBufferUsage.COPY_DST
  );
  const output = gpu.createStorageBuffer(
    cases.length * 4,
    'Analytic cosine integrals',
    GPUBufferUsage.COPY_SRC
  );
  const readback = device.createBuffer({
    size: cases.length * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  device.pushErrorScope('validation');
  try {
    device.queue.writeBuffer(
      input,
      0,
      new Float32Array(cases.flatMap((row) => row.flatMap((v) => [...v, 0])))
    );
    const pipeline = await gpu.computePipelineAsync({
      shader: (x) => `
      ${x.bindVarBuffer('read-only-storage', 'triangles:array<vec4f>', input)}
      ${x.bindVarBuffer('storage', 'integrals:array<f32>', output)}
      const PI=3.141592653589793;
      ${triangleCosineIntegralWGSL}
      @compute @workgroup_size(1)fn main(@builtin(global_invocation_id) id:vec3u){let at=id.x*5u;
        integrals[id.x]=diffuseTriangleCosineIntegral(triangles[at].xyz,triangles[at+1u].xyz,triangles[at+2u].xyz,triangles[at+3u].xyz,triangles[at+4u].xyz);
      }`,
    });
    const e = device.createCommandEncoder(),
      pass = e.beginComputePass();
    pass.setPipeline(pipeline.pipeline);
    pipeline.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
    pass.dispatchWorkgroups(cases.length);
    pass.end();
    e.copyBufferToBuffer(output, 0, readback, 0, cases.length * 4);
    device.queue.submit([e.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const values = Array.from(new Float32Array(readback.getMappedRange()));
    readback.unmap();
    values.forEach((v, i) => {
      const expected = quadrature(...cases[i]);
      expect(Number.isFinite(v)).toBe(true);
      expect(Math.abs(v - expected), 'case ' + i).toBeLessThan(
        Math.max(1e-8, expected * 0.002)
      );
    });
    expect((await device.popErrorScope())?.message).toBeUndefined();
  } finally {
    input.destroy();
    output.destroy();
    readback.destroy();
    gpu.dispose();
  }
});
