import { expect, it } from 'vitest';
import {
  createBufferPages,
  writePages,
  clearPages,
  pageRanges,
} from '../src/multiview/pages';
import access from '../src/shaders/multiviewPages';

it('splits uploads, clears and atomic GPU work at page boundaries', async () => {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter!.requestDevice();
  device.pushErrorScope('validation');
  const owned: GPUBuffer[] = [];
  const buffer = (words: number, label: string, usage: number) => {
    const b = device.createBuffer({ label, size: words * 4, usage });
    owned.push(b);
    return b;
  };
  try {
    const usage =
      GPUBufferUsage.STORAGE |
      GPUBufferUsage.COPY_DST |
      GPUBufferUsage.COPY_SRC;
    const samples = createBufferPages(16, 32, 'Sample pages', usage, buffer),
      index = createBufferPages(16, 32, 'Index pages', usage, buffer),
      work = createBufferPages(16, 32, 'Work pages', usage, buffer);
    writePages(
      device.queue,
      samples,
      new Uint32Array(Array.from({ length: 16 }, (_, i) => i + 10))
    );
    writePages(
      device.queue,
      index,
      new Uint32Array(Array.from({ length: 16 }, (_, i) => i * 2))
    );
    expect(pageRanges(work, 28, 12).map((r) => r.bytes)).toEqual([4, 8]);
    expect(() => pageRanges(work, 0, 68)).toThrow();
    expect(() => createBufferPages(17, 32, 'Overflow', usage, buffer)).toThrow(
      'two device-sized pages'
    );
    const params = buffer(
        64,
        'Page parameters',
        GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      ),
      u = new Uint32Array(64);
    u.set([8, 8, 8, 0], 56);
    device.queue.writeBuffer(params, 0, u);
    const bindings = [
      samples.buffers[0],
      samples.buffers[1],
      index.buffers[0],
      index.buffers[1],
      work.buffers[0],
      work.buffers[1],
      params,
    ];
    const code = `struct MVWords{values:array<u32>}struct MVAtomicWords{values:array<atomic<u32>>}struct Parameters{c:array<vec4u,16>}
      @group(0) @binding(0) var<storage,read> mvSamples:MVWords;@group(0) @binding(1) var<storage,read> mvSamples1:MVWords;
      @group(0) @binding(2) var<storage,read> mvIndex:MVWords;@group(0) @binding(3) var<storage,read> mvIndex1:MVWords;
      @group(0) @binding(4) var<storage,read_write> mvWork:MVAtomicWords;@group(0) @binding(5) var<storage,read_write> mvWork1:MVAtomicWords;
      @group(0) @binding(6) var<uniform> mvParameters:Parameters;
      ${access()}
      @compute @workgroup_size(16) fn main(@builtin(local_invocation_index) i:u32){mvPut(i,mvSampleWord(i));mvAdd(i,mvIndexWord(i));let expected=i*3u+10u;loop{let x=mvExchange(i,expected,expected+1u);if x.exchanged{break;}}mvMax(i,expected+2u);}`;
    const pipeline = device.createComputePipeline({
        layout: 'auto',
        compute: {
          module: device.createShaderModule({ code }),
          entryPoint: 'main',
        },
      }),
      group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: bindings.map((buffer, binding) => ({
          binding,
          resource: { buffer },
        })),
      });
    const out = buffer(
        16,
        'Read pages',
        GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
      ),
      encoder = device.createCommandEncoder();
    clearPages(encoder, work, 0, 64);
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(1);
    pass.end();
    for (const r of pageRanges(work, 0, 64))
      encoder.copyBufferToBuffer(r.buffer, r.offset, out, r.source, r.bytes);
    device.queue.submit([encoder.finish()]);
    await out.mapAsync(GPUMapMode.READ);
    expect(Array.from(new Uint32Array(out.getMappedRange()))).toEqual(
      Array.from({ length: 16 }, (_, i) => i * 3 + 12)
    );
    out.unmap();
    expect(await device.popErrorScope()).toBeNull();
  } finally {
    for (const b of owned) b.destroy();
    device.destroy();
  }
});
