import { expect, it } from 'vitest';
import { createGPU, type PipelineBuilder } from '../src/gpu';
import { sparseRecordFields } from '../src/sparseHistory';
import {
  stableCacheGISeeds,
  stableCacheGIUpdate,
  stableCacheGIObservation,
} from '../src/shaders/cacheGIStable';
import { pointPoolWGSL } from '../src/pointPool';
import giMath from '../src/shaders/giMath';

it.each([20, 32, 50, 62].map((words) => ({ words })))(
  'initializes a zero-count predicted GI point in place on its first observation (words=$words)',
  async ({ words }) => {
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
      count * 8 * 4,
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
      struct Corrections{values:array<atomic<u32>,${count * 8}>}
      ${x.bindVarBuffer('storage', 'pointPool:PointPool', pool)}
      ${x.bindVarBuffer('storage', 'cacheGI:Corrections', corrections)}
      struct Parameters{gain:f32,offset:f32,exponent:f32,errorRate:f32}
      const giParameters=Parameters(1.,1.,.51,.1);
      const f32max=3.402823e38;struct Frame{counter:u32}const frame=Frame(100u);
      struct GIState{updates:u32}struct HistorySample{contribution:vec3f,gi:GIState}
      fn rescueInvocation(id:vec3u)->u32{return id.x;}
      fn giAccumWord(p:u32,c:u32)->u32{return p*8u+c;}
      ${giMath}
      ${stableCacheGIObservation}
      ${stableCacheGISeeds(words)}
      ${stableCacheGIUpdate(words)}
      @compute @workgroup_size(1)fn publish(){
        let initial=bitcast<vec3f>(vec3u(pointPool.values[4u],pointPool.values[5u],pointPool.values[6u]));
        let previous=HistorySample(initial,GIState(pointPool.values[${fields.state}u]));
        let delta=giObservationDelta(previous,vec3f(2,3,4));
        for(var c=0u;c<3u;c++){atomicStore(&cacheGI.values[c],bitcast<u32>(delta[c]));}
        atomicStore(&cacheGI.values[3u],1u);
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
