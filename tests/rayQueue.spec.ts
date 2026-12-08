import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { createRayJobs, resolveRayAllowance } from '../src/rays/jobs';

it('resolves query and observation allowances', () => {
  expect(resolveRayAllowance('queries', 'per-pixel', 0.1, 9, 25)).toBe(2);
  expect(resolveRayAllowance('samples', 'fixed', 1, 19, 25)).toBe(19);
});

it('limits zero-query surface jobs to the actual budget, not the scratch reservation', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const jobs = createRayJobs(gpu, {
    capacity: 128,
    payloadWords: 4,
    maximumSteps: 2,
    shader: () => `
      fn waveSeed(slot:u32,serial:u32)->bool{rayJob.state=WAVE_COMPLETE;return true;}
      fn waveShade(slot:u32){} fn waveClosest(slot:u32){} fn waveShadow(slot:u32){} fn waveCommit(slot:u32){}
    `,
  });
  const read = gpu.device.createBuffer({
    size: 128,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    await jobs.prepare();
    const encoder = gpu.device.createCommandEncoder();
    jobs.begin(encoder, 3, 'queries', 1, 1);
    jobs.encode(encoder);
    encoder.copyBufferToBuffer(jobs.control, 0, read, 0, 128);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const words = new Uint32Array(read.getMappedRange());
    expect({
      remaining: words[14],
      serial: words[0],
    }).toMatchObject({
      remaining: 0,
      serial: 3,
    });
    read.unmap();
  } finally {
    read.destroy();
    jobs.dispose();
    gpu.dispose();
  }
});

it('dispatches the requested jobs independently of query cost and constant-sized persistent storage', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  const output = gpu.createStorageBuffer(
    4096,
    'Completed observations and traversal audit',
    GPUBufferUsage.COPY_SRC
  );
  const queue = createRayJobs(gpu, {
    capacity: 8,
    payloadWords: 8,
    maximumSteps: 32,
    shader: (x) => /* wgsl */ `
      ${x.bindVarBuffer('storage', 'audit:array<atomic<u32>>', output)}
      fn waveSeed(slot:u32,serial:u32)->bool {
        // Snapshot the random address when work starts, not when it resumes.
        rayJob.data[0]=0u;
        rayJob.data[1]=waveParameters.frame;
        rayJob.data[2]=0u;
        rayJob.data[3]=0u;
        return true;
      }
      fn waveShade(slot:u32){
        let step=rayJob.data[0];
        if step==4u{rayJob.state=WAVE_COMPLETE;}
        else{rayJob.state=select(WAVE_CLOSEST,WAVE_SHADOW,(step&1u)!=0u);}
      }
      fn trace(slot:u32,shadow:bool){
        let step=rayJob.data[0];
        let serial=rayJob.serial;
        atomicAdd(&audit[128u+serial],1u);
        // Every stage contributes once. A replay or a partial commit changes
        // this signature, even when its traversal counter looks plausible.
        rayJob.data[2]+=select(3u,7u,shadow)*(step+1u);
        rayJob.data[3]|=1u<<step;
        rayJob.data[0]=step+1u;
        rayJob.state=WAVE_SHADE;
      }
      fn waveClosest(slot:u32){trace(slot,false);}
      fn waveShadow(slot:u32){trace(slot,true);}
      fn waveCommit(slot:u32){
        let serial=rayJob.serial;
        atomicAdd(&audit[0],1u);
        atomicStore(&audit[1u+serial],rayJob.data[2]);
        atomicStore(&audit[256u+serial],rayJob.data[1]);
        atomicStore(&audit[384u+serial],rayJob.data[3]);
      }
    `,
  });
  const read = gpu.device.createBuffer({
    size: 128 + output.size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    expect(queue.control.size).toBe(128);
    expect(queue.indirect.size).toBe(12);
    await queue.prepare();
    const run = async (
      budget: number,
      unit: 'queries' | 'samples',
      frame: number,
      batches = Math.ceil(budget / 8)
    ) => {
      const encoder = gpu.device.createCommandEncoder();
      queue.begin(encoder, budget, unit, 1, frame);
      for (let b = 0; b < batches; b++) queue.encode(encoder);
      encoder.copyBufferToBuffer(queue.control, 0, read, 0, 128);
      encoder.copyBufferToBuffer(output, 0, read, 128, output.size);
      gpu.device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const words = new Uint32Array(read.getMappedRange()).slice();
      read.unmap();
      return { failure: words[26], audit: words.slice(32) };
    };
    let completed = 0;
    for (const [i, budget] of [0, 1, 3, 4, 9, 17, 2, 0].entries()) {
      const r = await run(budget, 'queries', 20 + i);
      expect(r.failure).toBe(0);
      completed += budget;
      expect(r.audit[0]).toBe(completed);
    }
    const final = await run(19, 'samples', 31, 3);
    expect(final.failure).toBe(0);
    expect(final.audit[0]).toBe(completed + 19);
    for (let serial = 0; serial < completed + 19; serial++) {
      expect(final.audit[1 + serial]).toBe(54);
      expect(final.audit[128 + serial]).toBe(4);
      expect(final.audit[384 + serial]).toBe(15);
    }
    expect(errors).toEqual([]);
  } finally {
    read.destroy();
    output.destroy();
    queue.dispose();
    gpu.dispose();
  }
}, 60000);
