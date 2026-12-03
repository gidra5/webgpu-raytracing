import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import {
  anchorShader,
  reconstructionTypes,
} from '../src/shaders/reconstruction';

it('traces geometry only for unsampled pixels and keeps their radiance missing', async () => {
  const canvas = document.createElement('canvas');
  const gpu = await createGPU(canvas.getContext('webgpu')!);
  const { device } = gpu;
  try {
    device.pushErrorScope('validation');
    const records = gpu.createStorageBuffer(
      4 * 64,
      'Anchors',
      GPUBufferUsage.COPY_SRC
    );
    const queries = gpu.createStorageBuffer(
      4,
      'Anchor query count',
      GPUBufferUsage.COPY_SRC
    );
    const p = gpu.computePipeline({
      shader: (x) => `
      ${reconstructionTypes}
      ${x.bindVarBuffer('storage', 'anchorRecords:array<ReconstructionPixel>', records)}
      ${x.bindVarBuffer('storage', 'queries:atomic<u32>', queries)}
      struct Sample{birth:u32}
      fn loadCurrentGeometry(slot:u32)->Sample{return Sample(select(1u,0u,slot==1u||slot==2u));}
      const viewport=vec2u(4,1);const SAMPLE_CAPACITY=1u;const MISS_OBJECT=0xffffffffu;
      const anchorNear=0.01;const anchorFar=100.0;const seed=1u;
      var<private> layer:u32;var<private> counter:u32;var<private> rng_state:u32;
      struct Frame{counter:u32} const frame=Frame(0u);
      const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));
      struct Model{inverseWorld:mat4x4f} const models=array<Model,2>(Model(viewMatrix),Model(viewMatrix));
      struct Face{plane:vec3f} const faces=array<Face,1>(Face(vec3f(0,0,1)));
      struct Ray{pos:vec3f,dir:vec3f} struct Interval{min:f32,max:f32}
      struct Hit{hit:bool,barycentric:vec3f,objectIdx:u32,faceIdx:u32}
      fn cameraRay(pixel:vec2f,view:mat4x4f)->Ray{return Ray(vec3f(pixel,0),vec3f(0,0,-1));}
      fn scene(ray:Ray,interval:Interval)->Hit{
        atomicAdd(&queries,1u);
        return Hit(interval.min<2.0,vec3f(2,0,0),u32(ray.pos.x>=2.0),0u);
      }
      ${anchorShader(false)}
    `,
      entryPoint: 'reconstructionAnchors',
    });
    const encoder = device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(p.pipeline);
      pass.setBindGroup(0, p.bindGroups[0]);
      pass.dispatchWorkgroups(1, 1, 1);
    });
    const readback = device.createBuffer({
      size: 260,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    encoder.copyBufferToBuffer(records, 0, readback, 0, 256);
    encoder.copyBufferToBuffer(queries, 0, readback, 256, 4);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const data = readback.getMappedRange();
    const result = new Float32Array(data),
      words = new Uint32Array(data);
    expect(words[64]).toBe(2);
    for (const pixel of [0, 3]) expect(result[pixel * 16 + 7]).toBe(0);
    for (const pixel of [1, 2]) {
      expect(result[pixel * 16 + 3]).toBe(-1);
      expect(result[pixel * 16 + 7]).toBe(1);
      expect([...result.slice(pixel * 16 + 8, pixel * 16 + 11)]).toEqual([
        pixel + 0.5,
        0.5,
        -2,
      ]);
      expect(words[pixel * 16 + 11]).toBe(pixel - 1);
      expect([...result.slice(pixel * 16 + 12, pixel * 16 + 15)]).toEqual([
        0, 0, 1,
      ]);
    }
    readback.unmap();
    readback.destroy();
    expect(await device.popErrorScope()).toBeNull();
  } finally {
    gpu.dispose();
  }
}, 60000);
