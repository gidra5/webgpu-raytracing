import { expect, it } from 'vitest';
import { makeShaderDataDefinitions } from 'webgpu-utils';
import { createGPU } from '../src/gpu';
import { createRayJobs } from '../src/rays/jobs';
import { createRayPriorities, rayTargetWGSL } from '../src/rays/targets';

it('keeps native sampling shader source stable when occupied populations grow', () => {
  const before = { pixels: 1024, refinement: 256, discovery: 2048, samples: 1 };
  expect(rayTargetWGSL({ ...before, refinement: 65536, discovery: 8192 })).toBe(
    rayTargetWGSL(before)
  );
});

it('covers every cold pixel once, then samples priorities without duplicate in-flight coverage', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  const mode = gpu.createUniformBuffer(16, 'Priority fixture mode');
  const audit = gpu.createStorageBuffer(
    1024,
    'Coverage and selection audit',
    GPUBufferUsage.COPY_SRC
  );
  const priorities = createRayPriorities(
    gpu,
    { pixels: 35, refinement: 10, discovery: 5, samples: 1 },
    (x) => `
    ${x.bindVarBuffer('uniform', 'mode:vec4u', mode)}
    fn rayCoverageWeight(index:u32)->f32{return select(0.,1.,mode.x==0u);}
    fn rayRefinementWeight(index:u32)->f32{if mode.x==0u{return 0.;}return select(select(0.,1.,index==3u),3.,index==7u);}
    fn rayDiscoveryWeight(index:u32)->f32{return select(0.,2.,mode.x!=0u&&index==2u);}
  `
  );
  const queue = createRayJobs(gpu, {
    capacity: 7,
    payloadWords: 4,
    maximumSteps: 4,
    shader: (x) => `
      ${priorities.shader}${priorities.bindings(x)}
      ${x.bindVarBuffer('storage', 'audit:array<atomic<u32>>', audit)}
      fn waveSeed(slot:u32,serial:u32)->bool{
        let selection=rayChooseTarget(rayTargetHash(serial),serial+1u);
        if selection.kind==0xffffffffu{return false;}
        rayJob.data[0]=selection.kind;rayJob.data[1]=selection.index;rayJob.data[2]=selection.owner;
        if serial<35u{atomicStore(&audit[100u+serial],selection.index);}
        rayJob.state=WAVE_CLOSEST;return true;
      }
      fn waveShade(slot:u32){}
      fn waveClosest(slot:u32){rayJob.state=WAVE_COMPLETE;}
      fn waveShadow(slot:u32){}
      fn waveCommit(slot:u32){
        let data=rayJob.data;let selection=RayTarget(data[0],data[1],data[2]);
        atomicAdd(&audit[selection.kind],1u);
        if selection.kind==0u{atomicAdd(&audit[8u+selection.index],1u);}
        if selection.kind==1u{atomicAdd(&audit[64u+selection.index],1u);}
        if selection.kind==2u{atomicAdd(&audit[80u+selection.index],1u);}
        rayReleaseTarget(selection);
      }
    `,
  });
  const read = gpu.device.createBuffer({
    size: 128 + audit.size + priorities.buffer.size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    const definition = makeShaderDataDefinitions(
      Array.from(
        priorities.shader.matchAll(/\bstruct\s+\w+\s*\{[^}]+\}/g),
        (m) => m[0]
      ).join('\n')
    );
    expect(definition.structs.RayPriorities.size).toBe(
      priorities.layout.weightsWord * 4
    );
    await priorities.prepare();
    await queue.prepare();
    const run = async (allowance: number, frame: number, build: boolean) => {
      const encoder = gpu.device.createCommandEncoder();
      if (build) priorities.encode(encoder);
      queue.begin(encoder, allowance, 'samples', 1, frame);
      for (let i = 0; i < Math.ceil(allowance / queue.capacity); i++)
        queue.encode(encoder);
      encoder.copyBufferToBuffer(queue.control, 0, read, 0, 128);
      encoder.copyBufferToBuffer(audit, 0, read, 128, audit.size);
      encoder.copyBufferToBuffer(
        priorities.buffer,
        0,
        read,
        128 + audit.size,
        priorities.buffer.size
      );
      gpu.device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const data = new Uint32Array(read.getMappedRange()).slice();
      read.unmap();
      return {
        failure: data[26],
        counts: data.slice(32, 32 + audit.size / 4),
        priorities: data.slice(32 + audit.size / 4),
      };
    };
    let result = await run(35, 1, true);
    expect(result.failure).toBe(0);
    expect(Array.from(result.counts.slice(8, 43))).toEqual(Array(35).fill(1));
    expect(Array.from(result.counts.slice(0, 4))).toEqual([35, 0, 0, 0]);
    const firstBatch = Array.from(result.counts.slice(100, 107));
    expect(new Set(firstBatch).size).toBe(7);
    expect(Math.max(...firstBatch) - Math.min(...firstBatch)).toBeGreaterThan(
      17
    );
    expect(result.priorities[priorities.layout.controlWord]).toBe(35);
    expect(
      Array.from(
        result.priorities.slice(
          priorities.layout.controlWord + 4,
          priorities.layout.outputWord
        )
      )
    ).toEqual(Array(35).fill(0));
    gpu.device.queue.writeBuffer(mode, 0, new Uint32Array([1, 0, 0, 0]));
    result = await run(1024, 2, true);
    expect(result.failure).toBe(0);
    expect(result.counts[0]).toBe(35);
    expect(result.counts[1] / 1024).toBeGreaterThan(0.7);
    expect(result.counts[1] / 1024).toBeLessThan(0.82);
    expect(result.counts[2] / 1024).toBeGreaterThan(0.13);
    expect(result.counts[2] / 1024).toBeLessThan(0.25);
    expect(result.counts[3] / 1024).toBeGreaterThan(0.025);
    expect(result.counts[3] / 1024).toBeLessThan(0.08);
    expect(result.counts[67] + result.counts[71]).toBe(result.counts[1]);
    expect(result.counts[82]).toBe(result.counts[2]);
    expect(result.counts[71] / result.counts[1]).toBeGreaterThan(0.68);
    expect(result.counts[71] / result.counts[1]).toBeLessThan(0.82);
    expect(errors).toEqual([]);
  } finally {
    read.destroy();
    queue.dispose();
    priorities.dispose();
    audit.destroy();
    mode.destroy();
    gpu.dispose();
  }
}, 60000);
