import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import {
  createImportanceHierarchy,
  importanceLayout,
  refinementPriority,
} from '../src/rays/importance';

it('uses compact mip levels for rectangular populations and favors underdeveloped points', () => {
  expect(importanceLayout(9)).toEqual({
    capacity: 9,
    levels: [
      { offset: 0, count: 9 },
      { offset: 9, count: 3 },
      { offset: 12, count: 1 },
    ],
    words: 13,
  });
  expect(importanceLayout(1920 * 1080).words).toBeLessThan(1920 * 1080 * 1.334);
  expect(refinementPriority(0, 1, 0, 0)).toBe(2);
  expect(refinementPriority(0, 1, 0, 0, 1)).toBe(1);
  expect(refinementPriority(0, 1, 0, 3, 1)).toBe(0.25);
  expect(refinementPriority(0, 1, 0, 3)).toBe(0.5);
  expect(refinementPriority(1000, 0, 64, 0)).toBeGreaterThan(1);
  expect(refinementPriority(1000, 0, 0, 0)).toBeLessThan(0.04);
});

it('descends GPU sums with exact weighted ownership, zero leaves, and dynamic priorities', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  const weights = gpu.createStorageBuffer(
    36,
    'Selection weights',
    GPUBufferUsage.COPY_DST
  );
  const output = gpu.createStorageBuffer(
    4096 * 4,
    'Selected leaves',
    GPUBufferUsage.COPY_SRC
  );
  const tree = createImportanceHierarchy(
    gpu,
    9,
    (x) => `
    ${x.bindVarBuffer('read-only-storage', 'weights:array<f32>', weights)}
    fn rayImportanceWeight(index:u32)->f32{return weights[index];}
  `
  );
  const read = gpu.device.createBuffer({
    size: output.size + tree.buffer.size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    await tree.prepare();
    const select = await gpu.computePipelineAsync({
      shader: (x) => `
        ${tree.bindings(x)}${tree.shader}
        ${x.bindVarBuffer('storage', 'selected:array<u32>', output)}
        @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
          selected[id.x]=rayImportancePick((f32(id.x)+.5)/4096.);
        }`,
    });
    const run = async (values: number[]) => {
      gpu.device.queue.writeBuffer(weights, 0, new Float32Array(values));
      const encoder = gpu.device.createCommandEncoder();
      tree.encode(encoder);
      const pass = encoder.beginComputePass();
      pass.setPipeline(select.pipeline);
      select.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(64);
      pass.end();
      encoder.copyBufferToBuffer(output, 0, read, 0, output.size);
      encoder.copyBufferToBuffer(
        tree.buffer,
        0,
        read,
        output.size,
        tree.buffer.size
      );
      gpu.device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const mapped = read.getMappedRange();
      const selected = new Uint32Array(mapped, 0, 4096).slice();
      const sums = new Float32Array(mapped, output.size).slice();
      read.unmap();
      return { selected, sums };
    };
    const first = await run([0, 1, 2, 0, 7, NaN, -3, Infinity, 3]);
    expect(first.sums.at(-1)).toBe(13);
    const counts = Array(9).fill(0);
    for (const leaf of first.selected) {
      expect(leaf).toBeLessThan(9);
      counts[leaf]++;
    }
    for (const [index, weight] of [0, 1, 2, 0, 7, 0, 0, 0, 3].entries())
      expect(
        Math.abs(counts[index] - (weight / 13) * 4096)
      ).toBeLessThanOrEqual(1);
    const second = await run([0, 0, 0, 0, 0, 0, 0, 0, 2]);
    expect(Array.from(new Set(second.selected))).toEqual([8]);
    const empty = await run(Array(9).fill(0));
    expect(Array.from(new Set(empty.selected))).toEqual([0xffffffff]);
    expect(errors).toEqual([]);
  } finally {
    read.destroy();
    tree.dispose();
    output.destroy();
    weights.destroy();
    gpu.dispose();
  }
}, 60000);
