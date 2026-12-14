import { expect, it } from 'vitest';
import { giAtomicWGSL } from '../src/shaders/giMath';

it('counts zero-channel GI observations while preserving signed corrections under contention', async () => {
  const adapter = await navigator.gpu.requestAdapter();
  expect(adapter).not.toBeNull();
  const device = await adapter!.requestDevice();
  const storage = device.createBuffer({
    size: 128,
    usage:
      GPUBufferUsage.STORAGE |
      GPUBufferUsage.COPY_SRC |
      GPUBufferUsage.COPY_DST,
  });
  const readback = device.createBuffer({
    size: storage.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const initial = new Float32Array(32);
  for (let slot = 0; slot < 4; slot++) initial.set([1, -2, 4], slot * 8);
  device.queue.writeBuffer(storage, 0, initial);
  device.pushErrorScope('validation');
  try {
    const module = device.createShaderModule({
      code: `
        fn giPhysical(s:u32)->u32{return s;}
      fn giAccumWord(p:u32,c:u32)->u32{return p*8u+c;}
        struct History {values:array<atomic<u32>,32>}
        @group(0) @binding(0) var<storage,read_write> cacheGI:History;
        ${giAtomicWGSL}
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) id:vec3u) {
          let slot=id.x%4u;
          let deltas=array<vec3f,4>(vec3f(0),vec3f(0,-2,0.125),vec3f(-0.,1.5,-0.),vec3f(1,-1,0));
          giPublish(slot,deltas[slot]);
          giPublish(slot,vec3f(0));
          giPublish(slot,vec3f(bitcast<f32>(0x7fc00000u|id.y),1,1));
        }`,
    });
    const compilation = await module.getCompilationInfo();
    expect(compilation.messages.filter((m) => m.type === 'error')).toEqual([]);
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: storage } }],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(4);
    pass.end();
    encoder.copyBufferToBuffer(storage, readback);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const mapped = readback.getMappedRange();
    const values = new Float32Array(mapped);
    const words = new Uint32Array(mapped);
    const expected = [
      [1, -2, 4],
      [1, -130, 12],
      [1, 94, 4],
      [65, -66, 4],
    ];
    for (let slot = 0; slot < 4; slot++) {
      expect([...values.subarray(slot * 8, slot * 8 + 3)]).toEqual(
        expected[slot]
      );
      expect(words[slot * 8 + 3]).toBe(128);
      expect(words[slot * 8 + 7]).toBe(0);
    }
    readback.unmap();
    expect(await device.popErrorScope()).toBeNull();
  } finally {
    readback.destroy();
    storage.destroy();
    device.destroy();
  }
});
