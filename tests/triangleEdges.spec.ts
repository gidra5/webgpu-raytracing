import { expect, it } from 'vitest';
import structs from '../src/shaders/structs';
import constants from '../src/shaders/constants';
import intervals from '../src/shaders/intervals';
import intersections from '../src/shaders/rayIntersect';
it('closes native-f32 shared triangle edges without accepting distant outside points', async () => {
  const adapter = await navigator.gpu.requestAdapter(),
    device = await adapter!.requestDevice();
  device.pushErrorScope('validation');
  const output = device.createBuffer({
      size: 258 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    }),
    read = device.createBuffer({
      size: 258 * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  try {
    const code = `${structs}${constants}${intervals}
    fn faceVertex(f:Face,i:u32)->vec3f{if i==0u{return f.p0;}return f.p0+select(f.e1,f.e2,i==2u);}
    fn visibleMaterial(f:Face,uv:vec2f,front:bool)->bool{return true;}
    ${intersections}
    @group(0) @binding(0) var<storage,read_write> result:array<u32>;
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){if id.x>=258u{return;}
      var a:Face;a.p0=vec3f(-10,-10,-2);a.e1=vec3f(20,0,0);a.e2=vec3f(20,20,0);var b=a;b.e1=vec3f(20,20,0);b.e2=vec3f(0,20,0);
      var direction=vec3f((f32(id.x%16u)+.5)/8.0-1.0,(f32(id.x/16u)+.5)/8.0-1.0,-1);
      if id.x>=256u{direction=vec3f(5.001,0,-1);if id.x==257u{direction=vec3f(-5.001,0,-1);}}
      let ray=Ray(vec3f(0),normalize(direction));let x=intersectTriangle(ray,a,Interval(.01,1000),false);let y=intersectTriangle(ray,b,Interval(.01,1000),false);result[id.x]=u32(x.hit||y.hit);
    }`;
    const pipeline = device.createComputePipeline({
        layout: 'auto',
        compute: {
          module: device.createShaderModule({ code }),
          entryPoint: 'main',
        },
      }),
      group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: output } }],
      });
    const encoder = device.createCommandEncoder(),
      pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(5);
    pass.end();
    encoder.copyBufferToBuffer(output, 0, read, 0, 258 * 4);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = new Uint32Array(read.getMappedRange());
    expect(Array.from(data.subarray(0, 256))).toEqual(Array(256).fill(1));
    expect(Array.from(data.subarray(256))).toEqual([0, 0]);
    read.unmap();
    expect(await device.popErrorScope()).toBeNull();
  } finally {
    output.destroy();
    read.destroy();
    device.destroy();
  }
});
