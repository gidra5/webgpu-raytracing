import { expect, it } from 'vitest';
import pixelSampling from '../src/shaders/pixelSampling';
import { samplingModule } from '../src/shaders/sampling';
import { SamplingMethod } from '../src/sampling/types';
import rng from '../src/shaders/rng';
import utils from '../src/shaders/utils';

it('gives each pixel the configured frequency across fixed-seed frames', async () => {
  const adapter = await navigator.gpu.requestAdapter();
  expect(adapter).not.toBeNull();
  const device = await adapter!.requestDevice();
  const bytes = 192 * 4;
  const masks = device.createTexture({
    size: [1, 1, 1],
    format: 'rgba8uint',
    usage: GPUTextureUsage.TEXTURE_BINDING,
  });
  const counts = device.createBuffer({
    size: bytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    size: bytes,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    device.pushErrorScope('validation');
    const module = device.createShaderModule({
      code: /* wgsl */ `
        struct Frame {counter:u32,renderProbability:f32}
        var<private> frame:Frame;
        var<private> seed:u32;
        var<private> sampling:SamplingParameters;
        const viewport=vec2u(16,12);
        @group(0) @binding(0) var<storage,read_write> counts:array<atomic<u32>,192>;
        @group(0) @binding(1) var samplingMasks:texture_2d_array<u32>;
        ${rng}${utils}${samplingModule(SamplingMethod.WhiteNoise)}
        ${pixelSampling}
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) id:vec3u) {
          if id.x>=192u||id.y>=4096u{return;}
          frame=Frame(id.y,0.25);
          // Match the renderer's fixed-seed stream, independently of the
          // pixel-selection hash: it must not cancel this temporal progression.
          seed=891u+frame.counter*747796405u;
          sampling.sequence=vec4u(891u,frame.counter,frame.counter,${SamplingMethod.WhiteNoise}u);
          if pixelRenders(vec2u(id.x%16u,id.x/16u)){atomicAdd(&counts[id.x],1u);}
        }
      `,
    });
    expect(
      (await module.getCompilationInfo()).messages
        .filter((m) => m.type === 'error')
        .map((m) => m.message)
    ).toEqual([]);
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: counts } },
        { binding: 1, resource: masks.createView({ dimension: '2d-array' }) },
      ],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(3, 4096);
    pass.end();
    encoder.copyBufferToBuffer(counts, readback);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    expect((await device.popErrorScope())?.message).toBeUndefined();
    const frequencies = new Uint32Array(readback.getMappedRange());
    // Expected count is 1,024 with a standard deviation of ~28. The bounds
    // allow ordinary noise but reject correlated/starved fixed-seed pixels.
    expect(Math.min(...frequencies)).toBeGreaterThan(850);
    expect(Math.max(...frequencies)).toBeLessThan(1200);
    readback.unmap();
  } finally {
    counts.destroy();
    masks.destroy();
    readback.destroy();
    device.destroy();
  }
});
