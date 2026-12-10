import { expect, it } from 'vitest';
import { createGPU, type PipelineBuilder } from '../src/gpu';
import { sparseRecordFields } from '../src/sparseHistory';
import {
  stableCacheGISeeds,
  stableCacheGIUpdate,
  stableCacheGIObservation,
} from '../src/shaders/cacheGIStable';
import { pointPoolWGSL } from '../src/pointPool';
import { pointPoolAccessWGSL } from '../src/pointPoolPaging';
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
    size: data.byteLength + n * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const provenance = gpu.createStorageBuffer(
    n * 4,
    'Synthetic GI provenance fixture',
    GPUBufferUsage.COPY_SRC
  );
  try {
    const pipeline = await gpu.computePipelineAsync({
      shader: (x) => `
      struct Pool{capacity:u32,pad0:u32,pad1:u32,pad2:u32,values:array<u32,${n * words}>}
      ${pointPoolAccessWGSL()}
      struct Corrections{values:array<atomic<u32>,${n * 5}>}
      ${x.bindVarBuffer('storage', 'pointPool:Pool', pool)}
      ${x.bindVarBuffer('storage', 'cacheGI:Corrections', corrections)}
      ${x.bindVarBuffer('storage', 'provenance:array<u32>', provenance)}
      struct Parameters{gain:f32,offset:f32,exponent:f32,errorRate:f32}
      const giParameters=Parameters(1.,1.,.51,.1);
      struct Frame{counter:u32}const frame=Frame(100u);
      fn rescueInvocation(id:vec3u)->u32{return id.x;}
      fn pointPoolReferenced(p:u32)->bool{return p<${n}u;}
      fn pointPoolSetReconstructed(p:u32,reconstructed:bool){provenance[p]=u32(!reconstructed);}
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
    e.copyBufferToBuffer(pool, 0, readback, 0, pool.size);
    e.copyBufferToBuffer(provenance, 0, readback, pool.size, provenance.size);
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
    expect(Array.from(out.slice(data.length))).toEqual([1, 0, 1, 0, 0]);
    readback.unmap();
  } finally {
    gpu.dispose();
  }
});

it.each(
  [13, 19, 25, 31].flatMap((words) =>
    [false, true].map((layerPairs) => ({ words, layerPairs }))
  )
)(
  'initializes a zero-count predicted GI point in place on its first observation (words=$words, coupled=$layerPairs)',
  async ({ words, layerPairs }) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const count = 4,
      fields = sparseRecordFields(words);
    const data = new Uint32Array(4 + count * (words + 2));
    const floats = new Float32Array(data.buffer);
    data.set([count, 0, count, 0]);
    for (let point = 0; point < count; point++) {
      const at = 4 + point * words;
      floats.set([1.25, -2, 3.5], at);
      data[at + 3] = 9;
      floats.set(point === 2 ? [3, 4, 5] : [1e20, 1e20, 1e20], at + 4);
      data[at + 7] = 0x80000002;
      data[at + 8] = 101;
      data[at + fields.state] = point === 2 ? 1 : 0;
      data[at + fields.state + 1] = point === 0 || point === 3 ? 101 : 0;
      floats[at + fields.error] = 1;
      for (let k = fields.gradient; k < words; k++) floats[at + k] = k + 0.125;
      data[4 + count * words + point] = point === 2 ? 1 : 3;
    }
    const pool = gpu.createStorageBuffer(
      data.byteLength,
      'Zero-count GI points',
      GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    );
    const corrections = gpu.createStorageBuffer(
      count * 5 * 4,
      'First real GI correction',
      GPUBufferUsage.COPY_DST
    );
    const readback = gpu.device.createBuffer({
      size: data.byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    gpu.device.queue.writeBuffer(pool, 0, data);
    gpu.device.pushErrorScope('validation');
    try {
      const shader = (x: PipelineBuilder) => `
      ${pointPoolWGSL(words)}
      struct Corrections{values:array<atomic<u32>,${count * 5}>}
      ${x.bindVarBuffer('storage', 'pointPool:PointPool', pool)}
      ${x.bindVarBuffer('storage', 'cacheGI:Corrections', corrections)}
      struct Parameters{gain:f32,offset:f32,exponent:f32,errorRate:f32}
      const giParameters=Parameters(1.,1.,.51,.1);
      struct Frame{counter:u32}const frame=Frame(100u);
      struct GIState{updates:u32}struct HistorySample{contribution:vec3f,gi:GIState}
      fn rescueInvocation(id:vec3u)->u32{return id.x;}
      fn giAccumWord(p:u32,c:u32)->u32{return p*5u+select(c,4u,c==7u);}
      ${giMath}
      ${stableCacheGIObservation}
      ${stableCacheGISeeds(words)}
      ${stableCacheGIUpdate(words, layerPairs)}
      @compute @workgroup_size(1)fn publish(){
        let initial=bitcast<vec3f>(vec3u(pointPool.values[4u],pointPool.values[5u],pointPool.values[6u]));
        let previous=HistorySample(initial,GIState(pointPool.values[${fields.state}u]));
        let delta=giObservationDelta(previous,vec3f(2,3,4));
        for(var c=0u;c<3u;c++){atomicStore(&cacheGI.values[c],bitcast<u32>(delta[c]));}
        atomicStore(&cacheGI.values[3u],1u);
        ${layerPairs ? 'for(var c=0u;c<3u;c++){atomicStore(&cacheGI.values[15u+c],bitcast<u32>(99.));}atomicStore(&cacheGI.values[18u],0x40000000u);' : ''}
      }`;
      const pipelines = await Promise.all(
        ['cacheGIFinishSeeds', 'publish', 'cacheGIUpdate'].map((entryPoint) =>
          gpu.computePipelineAsync({ shader, entryPoint })
        )
      );
      const encoder = gpu.device.createCommandEncoder();
      for (const pipeline of pipelines)
        gpu.computePass(encoder, {}, (pass) => {
          pass.setPipeline(pipeline.pipeline);
          pipeline.bindGroups.forEach((group, i) =>
            pass.setBindGroup(i, group)
          );
          pass.dispatchWorkgroups(1);
        });
      encoder.copyBufferToBuffer(pool, readback);
      gpu.device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const result = new Uint32Array(readback.getMappedRange().slice(0));
      const values = new Float32Array(result.buffer);
      readback.unmap();
      expect(await gpu.device.popErrorScope()).toBeNull();
      expect(Array.from(result.slice(0, 4))).toEqual([count, 0, count, 0]);
      for (const word of [0, 1, 2, 3, 7, 8])
        expect(result[4 + word]).toBe(data[4 + word]);
      expect(Array.from(values.slice(8, 11))).toEqual([2, 3, 4]);
      expect(result[4 + fields.state]).toBe(1);
      expect(result[4 + fields.state + 1]).toBe(101);
      expect(result[4 + count * words]).toBe(1);
      expect(
        result.slice(4 + fields.gradient, 4 + words).every((word) => word === 0)
      ).toBe(true);
      const prediction = 4 + words;
      expect(result[prediction + fields.state]).toBe(0);
      expect(result[prediction + fields.state + 1]).toBe(0);
      expect(Array.from(result.slice(prediction + 4, prediction + 7))).toEqual(
        Array.from(data.slice(prediction + 4, prediction + 7))
      );
      expect(result[4 + count * words + 1]).toBe(3);
      const observedSeed = 4 + 2 * words;
      expect(result[observedSeed + fields.state]).toBe(1);
      expect(result[observedSeed + fields.state + 1]).toBe(101);
      expect(
        Array.from(values.slice(observedSeed + 4, observedSeed + 7))
      ).toEqual([3, 4, 5]);
      const coupledPrediction = 4 + 3 * words;
      expect(result[coupledPrediction + fields.state]).toBe(0);
      expect(result[4 + count * words + 3]).toBe(3);
      expect(
        Array.from(result.slice(coupledPrediction, coupledPrediction + words))
      ).toEqual(
        Array.from(data.slice(coupledPrediction, coupledPrediction + words))
      );
    } finally {
      readback.destroy();
      gpu.dispose();
    }
  }
);
