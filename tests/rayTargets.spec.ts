import { cameraCellWeightWGSL } from '../src/rays/cache';
import { expect, it } from 'vitest';
import { makeShaderDataDefinitions } from 'webgpu-utils';
import { createGPU } from '../src/gpu';
import { createRayJobs } from '../src/rays/jobs';
import { createRayPriorities, rayTargetWGSL } from '../src/rays/targets';

it('distributes a cold-start prefix over rows and columns at power-of-two widths', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const histogram = gpu.createStorageBuffer(
    512 * 4,
    'Cold-start spatial distribution',
    GPUBufferUsage.COPY_SRC
  );
  const read = gpu.device.createBuffer({
    size: histogram.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const p = await gpu.computePipelineAsync({
      shader: (
        x
      ) => `${rayTargetWGSL({ pixels: 256 * 256, refinement: 1, discovery: 1, samples: 1 })}
      ${x.bindVarBuffer('storage', 'histogram:array<atomic<u32>>', histogram)}
      @compute @workgroup_size(64)fn main(@builtin(global_invocation_id)id:vec3u){if id.x>=4096u{return;}let pixel=rayInitialPixel(id.x);atomicAdd(&histogram[pixel%256u],1u);atomicAdd(&histogram[256u+pixel/256u],1u);}`,
    });
    const e = gpu.device.createCommandEncoder();
    gpu.computePass(e, {}, (pass) => {
      pass.setPipeline(p.pipeline);
      p.bindGroups.forEach((b, i) => pass.setBindGroup(i, b));
      pass.dispatchWorkgroups(64);
    });
    e.copyBufferToBuffer(histogram, read);
    gpu.device.queue.submit([e.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = new Uint32Array(read.getMappedRange());
    for (const bins of [data.slice(0, 256), data.slice(256)]) {
      expect(bins.filter(Boolean).length).toBeGreaterThanOrEqual(250);
      expect(Math.max(...bins)).toBeLessThan(64);
      expect(bins.reduce((a, b) => a + b, 0)).toBe(4096);
    }
  } finally {
    read.destroy();
    histogram.destroy();
    gpu.dispose();
  }
});

it('limits reflected demand to recent hits on the same nearby surface', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const priorities = createRayPriorities(
    gpu,
    {
      pixels: 8,
      refinement: 8,
      discovery: 1,
      samples: 1,
      receiverFeedback: true,
    },
    () => ''
  );
  const read = gpu.device.createBuffer({
    size: 24,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const probe = await gpu.computePipelineAsync({
      shader: (x) => `
      ${priorities.shader}${priorities.bindings(x)}
      @compute @workgroup_size(1) fn main(){
        let p=vec3f(.02,.02,-4.1);
        let key=rayReceiverKey(p,vec3f(0),7u,1u);
        rayPriorities.weights[102]=rayReceiverDemand(key,0u);
        rayRequestReceiver(key,32u);
        rayPriorities.weights[103]=rayReceiverDemand(rayReceiverKey(p+vec3f(.01),vec3f(0),7u,1u),33u);
        rayPriorities.weights[104]=rayReceiverDemand(rayReceiverKey(p,vec3f(0),7u,2u),33u);
        rayPriorities.weights[105]=rayReceiverDemand(rayReceiverKey(p,vec3f(0),8u,1u),33u);
        rayPriorities.weights[106]=rayReceiverDemand(rayReceiverKey(p+vec3f(1,0,0),vec3f(0),7u,1u),33u);
        rayPriorities.weights[107]=rayReceiverDemand(key,64u);
      }`,
    });
    const encoder = gpu.device.createCommandEncoder();
    priorities.reset(encoder);
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(probe.pipeline);
      probe.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
      pass.dispatchWorkgroups(1);
    });
    encoder.copyBufferToBuffer(
      priorities.buffer,
      (priorities.layout.weightsWord + priorities.layout.descriptorWords) * 4,
      read,
      0,
      24
    );
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    expect(Array.from(new Float32Array(read.getMappedRange()))).toEqual([
      0,
      31 / 32,
      0,
      0,
      0,
      0,
    ]);
  } finally {
    read.destroy();
    priorities.dispose();
    gpu.dispose();
  }
});

it('samples only non-full camera cells in proportion to free own slots', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const mode = gpu.createUniformBuffer(16, 'Coverage fixture'),
    audit = gpu.createStorageBuffer(
      40,
      'Free slots audit',
      GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    );
  const p = createRayPriorities(
    gpu,
    { pixels: 8, refinement: 1, discovery: 1, samples: 3 },
    (x) => `
    ${x.bindVarBuffer('uniform', 'mode:vec4u', mode)}
    const viewport=vec2u(8,1);const MISS_OBJECT=0xffffffffu;
    struct Surface{object:u32}
    fn primaryRasterSurface(pixel:vec2u,peel:u32)->Surface{return Surface(select(0u,MISS_OBJECT,pixel.x==7u));}
    fn cacheCell(plane:u32,pixel:vec2u,peel:u32)->u32{return pixel.x;}
    fn cacheCoreCount(cell:u32)->u32{return select(3u,array(3u,1u,2u,0u,3u,3u,3u,0u)[cell],mode.x==1u);}
    ${cameraCellWeightWGSL(3)}
    fn rayRefinementWeight(index:u32)->f32{return 0.;}
    fn rayDiscoveryWeight(index:u32)->f32{return 0.;}
  `
  );
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    await p.prepare();
    const sampling = await gpu.computePipelineAsync({
      shader: (x) => `
      ${p.shader}${p.bindings(x)}${x.bindVarBuffer('storage', 'audit:array<atomic<u32>,10>', audit)}
      @compute @workgroup_size(64)fn main(@builtin(global_invocation_id)id:vec3u){
        if id.x>=4096u{return;}let pixel=rayCoveragePick((f32(id.x)+.5)/4096.);
        if pixel<8u{atomicAdd(&audit[pixel],1u);}else{atomicAdd(&audit[9],1u);}
        if id.x==0u{atomicStore(&audit[8],bitcast<u32>(rayCoverageTotal()));}
      }`,
    });
    for (const missing of [0, 1]) {
      gpu.device.queue.writeBuffer(
        mode,
        0,
        new Uint32Array([missing, 0, 0, 0])
      );
      const e = gpu.device.createCommandEncoder();
      e.clearBuffer(audit);
      p.reset(e);
      p.encode(e);
      gpu.computePass(e, {}, (pass) => {
        pass.setPipeline(sampling.pipeline);
        sampling.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
        pass.dispatchWorkgroups(64);
      });
      const read = gpu.device.createBuffer({
        size: 40,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      try {
        e.copyBufferToBuffer(audit, 0, read, 0, 40);
        gpu.device.queue.submit([e.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const counts = new Uint32Array(read.getMappedRange()),
          values = new Float32Array(counts.buffer);
        expect(values[8]).toBe(missing * 6);
        expect(counts[9]).toBe(missing ? 0 : 4096);
        for (let pixel = 0; pixel < 8; pixel++) {
          const expected =
            (missing * 4096 * [0, 2, 1, 3, 0, 0, 0, 0][pixel]) / 6;
          expect(Math.abs(counts[pixel] - expected)).toBeLessThan(2);
        }
      } finally {
        read.destroy();
      }
    }
    expect(errors).toEqual([]);
  } finally {
    p.dispose();
    mode.destroy();
    audit.destroy();
    gpu.dispose();
  }
});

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
    selectTargets: true,
    shader: (x) => `
      ${priorities.shader}${priorities.bindings(x)}
      ${x.bindVarBuffer('storage', 'audit:array<atomic<u32>>', audit)}
      fn waveSelect(slot:u32,serial:u32){
        let selection=rayChooseBatchTarget(rayTargetHash(serial),serial+1u,rayDispatch.batchCount);
        atomicStore(&audit[160u+2u*slot],selection.kind);
        atomicStore(&audit[161u+2u*slot],selection.index);
      }
      fn waveSeed(slot:u32,serial:u32)->bool{
        let selection=RayTarget(atomicLoad(&audit[160u+2u*slot]),atomicLoad(&audit[161u+2u*slot]),serial+1u);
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
          priorities.layout.claimWord,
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

    // Simulate a full store early in the initial sweep, with seven camera
    // slots still missing after the release passes. Preserve the weighted
    // refinement tree from the previous dispatch.
    gpu.device.queue.writeBuffer(
      priorities.buffer,
      0,
      new Uint32Array([0, 0, 0, 7])
    );
    const before = result.counts;
    result = await run(70, 3, false);
    const camera = result.counts[0] - before[0];
    const refined = result.counts[1] - before[1];
    expect(camera).toBeGreaterThan(0);
    expect(refined).toBeGreaterThan(48);
    expect(camera + refined).toBe(70);
    expect(result.priorities[0]).toBe(camera);
    expect(result.counts[67] + result.counts[71]).toBe(result.counts[1]);
    // The same routing applies to planned refinements even when releases
    // succeeded. Without pressure, resume the sweep at precisely that cursor.
    gpu.device.queue.writeBuffer(
      priorities.buffer,
      0,
      new Uint32Array([0, 0, 0, 0, 6])
    );
    const planned = await run(70, 3, false);
    expect(planned.counts[1] - result.counts[1]).toBeGreaterThan(48);
    expect(planned.priorities[0]).toBe(planned.counts[0] - result.counts[0]);
    const resumed = await run(7, 4, true);
    expect(resumed.priorities[3]).toBe(0);
    expect(resumed.priorities[4]).toBe(0);
    expect(resumed.counts[0] - planned.counts[0]).toBe(7);
    expect(resumed.priorities[0]).toBe(planned.priorities[0] + 7);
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

it('preserves weighted frequencies and full-frame coverage with ordered CDF addresses', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const frames = 256,
    jobs = 256,
    bins = 64,
    header = 12;
  const results = gpu.createStorageBuffer(
    (header + frames * bins) * 4,
    'Ordered importance distribution',
    GPUBufferUsage.COPY_SRC
  );
  const read = gpu.device.createBuffer({
    size: results.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const priorities = createRayPriorities(
    gpu,
    { pixels: bins, refinement: 4, discovery: 1, samples: 1 },
    () => `
      fn rayCoverageWeight(index:u32)->f32{return 0.;}
      fn rayRefinementWeight(index:u32)->f32{return select(select(0.,1.,index==0u),3.,index==2u);}
      fn rayDiscoveryWeight(index:u32)->f32{return 0.;}
    `
  );
  gpu.device.pushErrorScope('validation');
  try {
    await priorities.prepare();
    const pipeline = await gpu.computePipelineAsync({
      shader: (x) => `
        ${priorities.shader}${priorities.bindings(x)}
        ${x.bindVarBuffer('storage', 'result:array<atomic<u32>>', results)}
        @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
          if id.x>=${frames * jobs}u{return;}
          let frame=id.x/${jobs}u;let slot=id.x%${jobs}u;
          rayConfigureTargetCDF(slot,${jobs}u,rayTargetHash(frame^0x3820a73du));
          let seed=rayTargetHash(id.x^0x3b29ee6fu);
          let unit=rayTargetCDFUnit(seed,0u);let point=rayRefinementPick(unit);
          atomicAdd(&result[point],1u);
          if slot==0u{atomicAdd(&result[4u+point],1u);}
          let retry=rayRefinementPick(rayTargetCDFUnit(seed^0x9e3779b9u,1u));
          atomicAdd(&result[8u+retry],1u);
          let bin=min(${bins - 1}u,u32(unit*${bins}.));
          atomicAdd(&result[${header}u+frame*${bins}u+bin],1u);
        }`,
    });
    const encoder = gpu.device.createCommandEncoder();
    priorities.encode(encoder);
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups((frames * jobs) / 64);
    });
    encoder.copyBufferToBuffer(results, read);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const counts = new Uint32Array(read.getMappedRange());
    const expected = [0.25, 0, 0.75, 0];
    for (let i = 0; i < expected.length; i++) {
      expect(counts[i] / (frames * jobs)).toBeCloseTo(expected[i], 2);
      expect(counts[8 + i] / (frames * jobs)).toBeCloseTo(expected[i], 2);
      // A fixed invocation must remain unbiased across frames as well; a
      // stationary, unshifted CDF grid would fail this separate marginal check.
      expect(Math.abs(counts[4 + i] / frames - expected[i])).toBeLessThan(0.08);
    }
    for (let frame = 0; frame < frames; frame++) {
      const coverage = counts.subarray(
        header + frame * bins,
        header + (frame + 1) * bins
      );
      expect(Math.min(...coverage)).toBeGreaterThanOrEqual(3);
      expect(Math.max(...coverage)).toBeLessThanOrEqual(5);
    }
    read.unmap();
    expect(await gpu.device.popErrorScope()).toBeNull();
  } finally {
    read.destroy();
    results.destroy();
    priorities.dispose();
    gpu.dispose();
  }
}, 60000);
