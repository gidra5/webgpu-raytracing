import { expect, it } from 'vitest';
import giSampling from '../src/shaders/giSampling';

it('keeps coherent GI coordinates uniform per pixel, correlated nearby, and inside [0,1)', async () => {
  const adapter = await navigator.gpu.requestAdapter();
  expect(adapter).not.toBeNull();
  const device = await adapter!.requestDevice();
  const output = device.createBuffer({
    size: 32 * 96,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    device.pushErrorScope('validation');
    const module = device.createShaderModule({
      code: /* wgsl */ `
      ${giSampling}
      struct Moments {sums:vec4f,delta:f32,invalid:u32,_padding:vec2u,histogram:array<u32,16>}
      @group(0) @binding(0) var<storage,read_write> results:array<Moments,32>;
      fn original(pixel:u32,frame:u32)->vec2f {
        let h=(pixel*277803737u)^(frame*747796405u);
        return vec2f(vec2u(giSamplingHash(h)>>8u,giSamplingHash(h^0xa511e9b3u)>>8u))/16777216.0;
      }
      @compute @workgroup_size(32)
      fn main(@builtin(global_invocation_id) id:vec3u){
        var sums=vec4f(0);var delta=0.0;var invalid=0u;var histogram:array<u32,16>;
        for(var frame=0u;frame<8192u;frame++){
          let seed=20250802u+frame*747796405u;
          let pixel=vec2u(id.x,3);let extent=vec2u(64,32);let salt=0x735a2d97u;
          let u=giCoherent2(original(id.x,frame),pixel,seed,id.x%2u,extent,salt);
          let neighbor=giCoherent2(original(id.x+1u,frame),pixel+vec2u(1,0),seed,id.x%2u,extent,salt);
          sums+=vec4f(u,u*u);delta+=dot(u-neighbor,u-neighbor)*0.5;
          if any(u<vec2f(0))||any(u>=vec2f(1))||!all(abs(u)<vec2f(3.402823e38)){invalid++;}
          else{let bin=vec2u(u*4.0);histogram[bin.x+bin.y*4u]++;}
        }
        // Force a base coordinate of zero and a tiny negative offset: fract's
        // f32 rounding must not publish exactly 1 (a zero-PDF grazing direction).
        let edge=giCoherent2(vec2f(0.49999994),vec2u(0),0x735a2d97u,0u,vec2u(64,32),0x735a2d97u);
        if any(edge<vec2f(0))||any(edge>=vec2f(1)){invalid++;}
        results[id.x]=Moments(sums/8192.0,delta/8192.0,invalid,vec2u(0),histogram);
      }
    `,
    });
    const compilation = await module.getCompilationInfo();
    expect(
      compilation.messages
        .filter((message) => message.type === 'error')
        .map((message) => message.message)
        .join('\n')
    ).toBe('');
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: output } }],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(output, readback);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const data = readback.getMappedRange();
    const floats = new Float32Array(data),
      integers = new Uint32Array(data);
    for (let pixel = 0; pixel < 32; pixel++) {
      const offset = pixel * 24;
      expect(Math.abs(floats[offset] - 0.5)).toBeLessThan(0.025);
      expect(Math.abs(floats[offset + 1] - 0.5)).toBeLessThan(0.025);
      expect(Math.abs(floats[offset + 2] - 1 / 3)).toBeLessThan(0.025);
      expect(Math.abs(floats[offset + 3] - 1 / 3)).toBeLessThan(0.025);
      // Independent neighboring coordinates have mean squared difference 1/6.
      expect(floats[offset + 4]).toBeLessThan(0.07);
      expect(integers[offset + 5]).toBe(0);
      const histogram = integers.slice(offset + 8, offset + 24);
      expect(histogram.reduce((sum, count) => sum + count, 0)).toBe(8192);
      // Each of the 16 cells has probability 1/16: expected count 512, SD ~22.
      expect(Math.min(...histogram)).toBeGreaterThan(390);
      expect(Math.max(...histogram)).toBeLessThan(650);
    }
    readback.unmap();
    const error = await device.popErrorScope();
    expect(error?.message).toBeUndefined();
  } finally {
    output.destroy();
    readback.destroy();
    device.destroy();
  }
});
