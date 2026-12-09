import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { sparseRecordFields } from '../src/sparseHistory';
import { stableCacheGIUpdate } from '../src/shaders/cacheGIStable';
import giMath from '../src/shaders/giMath';

it('commits coupled corrections without counting them as independent GI observations', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  const n = 5,
    words = 13,
    fields = sparseRecordFields(words);
  const data = new Uint32Array(n * words + 4),
    f = new Float32Array(data.buffer);
  data[0] = n;
  for (let p = 0; p < n; p++) {
    const at = 4 + p * words;
    f.set([10, 20, 30], at + 4);
    data[at + fields.state] = 5;
    data[at + fields.state + 1] = 7;
    f[at + fields.error] = 0.25;
  }
  const accumulation = new Uint32Array(n * 5),
    a = new Float32Array(accumulation.buffer);
  a.set([4, 6, 8], 0);
  accumulation[3] = 0x40000002;
  a.set([1, -2, 3], 5);
  accumulation[8] = 0x80000000;
  a.set([6, 10, 14], 10);
  accumulation[13] = 0x80000002;
  a.set([99, 99, 99], 20);
  accumulation[23] = 0x80000000;
  accumulation[24] = 1;
  const pool = gpu.createStorageBuffer(
    data.byteLength,
    'Coupled update fixture points',
    GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  );
  const corrections = gpu.createStorageBuffer(
    accumulation.byteLength,
    'Coupled update fixture corrections',
    GPUBufferUsage.COPY_DST
  );
  gpu.device.queue.writeBuffer(pool, 0, data);
  gpu.device.queue.writeBuffer(corrections, 0, accumulation);
  const readback = gpu.device.createBuffer({
    size: data.byteLength,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const pipeline = await gpu.computePipelineAsync({
      shader: (x) => `
      struct Pool{capacity:u32,pad0:u32,pad1:u32,pad2:u32,values:array<u32,${n * words}>}
      struct Corrections{values:array<atomic<u32>,${n * 5}>}
      ${x.bindVarBuffer('storage', 'pointPool:Pool', pool)}
      ${x.bindVarBuffer('storage', 'cacheGI:Corrections', corrections)}
      struct Parameters{gain:f32,offset:f32,exponent:f32,errorRate:f32}
      const giParameters=Parameters(1.,1.,.51,.1);
      struct Frame{counter:u32}const frame=Frame(100u);
      fn rescueInvocation(id:vec3u)->u32{return id.x;}
      fn pointPoolReferenced(p:u32)->bool{return p<${n}u;}
      fn giAccumWord(p:u32,c:u32)->u32{return p*5u+select(c,4u,c==7u);}
      ${giMath}
      ${stableCacheGIUpdate(words, true)}
      `,
      entryPoint: 'cacheGIUpdate',
    });
    const e = gpu.device.createCommandEncoder();
    gpu.computePass(e, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
      pass.dispatchWorkgroups(1);
    });
    e.copyBufferToBuffer(pool, readback);
    gpu.device.queue.submit([e.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const out = new Uint32Array(readback.getMappedRange()),
      values = new Float32Array(out.buffer);
    expect(errors).toEqual([]);
    const expected = [
      [12, 23, 34],
      [11, 18, 33],
      [13, 25, 37],
      [10, 20, 30],
      [10, 20, 30],
    ];
    for (let p = 0; p < n; p++) {
      const at = 4 + p * words;
      expect(Array.from(values.slice(at + 4, at + 7))).toEqual(expected[p]);
      expect(out[at + fields.state]).toBe(p === 0 || p === 2 ? 6 : 5);
      expect(out[at + fields.state + 1]).toBe(p < 3 ? 101 : 7);
    }
    expect(values[4 + words + fields.error]).toBe(0.25);
    readback.unmap();
  } finally {
    gpu.dispose();
  }
});
