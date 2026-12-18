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

it.each([false, true])(
  'selects and commits each serial exactly once with small batch spreading (sweep %s)',
  async (sweepGroups) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const sizes = [130, 1024, 259, 2048, 2049];
    const count = sizes.reduce((a, b) => a + b);
    const bytes = count * 12;
    const audit = gpu.createStorageBuffer(
      bytes,
      'Job audit',
      GPUBufferUsage.COPY_SRC
    );
    const read = gpu.device.createBuffer({
      size: bytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const jobs = createRayJobs(gpu, {
      capacity: 511,
      payloadWords: 4,
      maximumSteps: 1,
      sweepGroups,
      spreadSmallBatches: true,
      selectTargets: true,
      shader: (x) => `
      ${x.bindVarBuffer('storage', 'audit:array<atomic<u32>>', audit)}
      fn waveSelect(slot:u32,serial:u32){
        atomicAdd(&audit[serial*3u],slot+1u);
        atomicStore(&audit[serial*3u+2u],waveParameters.groupsPerBlock);
      }
      fn waveSeed(slot:u32,serial:u32)->bool{rayJob.state=WAVE_COMPLETE;return true;}
      fn waveClosest(slot:u32){}
      fn waveShadow(slot:u32){}
      fn waveShade(slot:u32){}
      fn waveCommit(slot:u32){atomicAdd(&audit[rayJob.serial*3u+1u],slot+1u);}
    `,
    });
    try {
      await jobs.prepare();
      for (const [i, n] of sizes.entries()) {
        let cmd = gpu.device.createCommandEncoder();
        jobs.begin(cmd, n, 'samples', 1, i);
        for (let j = 0; j < n; j += jobs.capacity) {
          // Interleave split and ordinary dispatches, including a short
          // final window. The following batch must reset its base to zero.
          if (j === 0 && i > 0) {
            const count = Math.min(n, jobs.capacity);
            for (let first = 0; first < count; first += 128) {
              jobs.encode(cmd, first, Math.min(128, count - first));
              gpu.device.queue.submit([cmd.finish()]);
              cmd = gpu.device.createCommandEncoder();
            }
          } else jobs.encode(cmd);
        }
        gpu.device.queue.submit([cmd.finish()]);
      }
      const cmd = gpu.device.createCommandEncoder();
      cmd.copyBufferToBuffer(audit, 0, read, 0, bytes);
      gpu.device.queue.submit([cmd.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const actual = new Uint32Array(read.getMappedRange());
      let serial = 0;
      for (const [index, n] of sizes.entries())
        for (let i = 0; i < n; i++, serial++) {
          const expected = (i % jobs.capacity) + 1;
          if (
            actual[3 * serial] !== expected ||
            actual[3 * serial + 1] !== expected ||
            actual[3 * serial + 2] !==
              (n > 2048 ? 1 : sweepGroups ? [1, 4, 16, 64][index] : 16)
          )
            throw Error('Wrong slot or multiplicity for serial ' + serial);
        }
    } finally {
      jobs.dispose();
      audit.destroy();
      read.destroy();
      gpu.dispose();
    }
  }
);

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
