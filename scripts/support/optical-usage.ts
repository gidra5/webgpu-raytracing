import type { GPUContext, PipelineBuilder } from '../../src/gpu';
import type { PointPool } from '../../src/pointPool';
import { sparseRecordFields } from '../../src/sparseHistory';

// Snapshot outside timed phases. Count retained evidence, since several
// patches can receive fractional responsibility for one path observation.
export async function measurePatchUsage(pool: PointPool) {
  const stride = pool.words;
  const fields = sparseRecordFields(stride);
  if (!('evidence' in fields) || !fields.evidence) return;
  const header = new Uint32Array(await pool.readBytes(0, 16));
  const count = Math.min(header[0], pool.capacity);
  const marks = count
    ? new Uint32Array(
        await pool.readBytes(16 + pool.capacity * stride * 4, count * 4)
      )
    : new Uint32Array();
  let live = 0,
    predicted = 0,
    refined = 0,
    evidence = 0,
    updates = 0;
  for (let base = 0; base < count; base += 32768) {
    const data = await pool.readRecords(base, Math.min(32768, count - base));
    const u = new Uint32Array(data),
      f = new Float32Array(data);
    for (let at = 0; at < u.length; at += stride) {
      const mark = marks[base + at / stride];
      if (!(mark & 1)) continue;
      live++;
      if (mark & 2) predicted++;
      const n = u[at + fields.direction + 7];
      if (n > 1) refined++;
      updates += n;
      evidence += f[at + fields.evidence];
    }
  }
  return {
    live,
    predicted,
    refined,
    updates,
    evidence,
    capacity: pool.capacity,
  };
}

/** An explicit post-capture benchmark census; ordinary rendering has no counters. */
export async function measureOpticalUsage(gpu: GPUContext, pool?: PointPool) {
  if (!pool)
    return {
      supported: false,
      reason: 'Renderer does not expose its canonical point pool.',
    };
  const fields = sparseRecordFields(pool.words);
  if (!fields.optical)
    return {
      supported: false,
      capacity: pool.capacity,
      reason: 'Records have no optical payload.',
    };
  const groupCount = Math.ceil(pool.capacity / 256);
  const groupsX = Math.min(
    groupCount,
    gpu.device.limits.maxComputeWorkgroupsPerDimension
  );
  const partial = gpu.device.createBuffer({
    label: 'Benchmark optical usage partials',
    size: groupCount * 16,
    usage: GPUBufferUsage.STORAGE,
  });
  const output = gpu.device.createBuffer({
    label: 'Benchmark optical usage totals',
    size: 32,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readback = gpu.device.createBuffer({
    size: 32,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const shader = (x: PipelineBuilder) => `
      ${pool.shader(x, true)}
      ${x.bindVarBuffer('storage', 'usagePartial:array<vec4u>', partial)}
      ${x.bindVarBuffer('storage', 'usageOutput:array<vec4u>', output)}
      var<workgroup> usageValues:array<vec4u,256>;
      fn usageReduce(lane:u32){
        workgroupBarrier();
        for(var stride=128u;stride>0u;stride/=2u){
          if lane<stride{usageValues[lane]+=usageValues[lane+stride];}workgroupBarrier();
        }
      }
      @compute @workgroup_size(256) fn usageGather(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
        let index=group.x+group.y*${groupsX}u;let point=index*256u+lane;var value=vec4u(0);
        if point<pointPool.capacity&&pointPoolReferenced(point){
          value.x=1u;let base=point*${pool.words}u;value.y=u32(pointPoolLoad(base+8u)!=0u);
          let signature=pointPoolLoad(base+${fields.optical}u);
          if signature!=0u{
            value.z=1u;let count=pointPoolLoad(base+${fields.optical + 3}u);
            value.w=u32((signature&0x80000000u)!=0u&&count>0u&&count<=18u&&pointPoolLoad(base+${fields.optical + 86}u)==0x504c4e31u);
          }
        }
        usageValues[lane]=value;usageReduce(lane);
        if lane==0u&&index<${groupCount}u{usagePartial[index]=usageValues[0];}
      }
      @compute @workgroup_size(256) fn usageFinish(@builtin(local_invocation_index) lane:u32){
        var value=vec4u(0);for(var group=lane;group<${groupCount}u;group+=256u){value+=usagePartial[group];}
        usageValues[lane]=value;usageReduce(lane);
        if lane==0u{usageOutput[0]=usageValues[0];usageOutput[1]=vec4u(pointPool.capacity,pointPoolHighWater(),0u,0u);}
      }`;
    const gather = await gpu.computePipelineAsync({
      shader,
      entryPoint: 'usageGather',
    });
    const finish = await gpu.computePipelineAsync({
      shader,
      entryPoint: 'usageFinish',
    });
    const encoder = gpu.device.createCommandEncoder();
    for (const [pipeline, x, y] of [
      [gather, groupsX, Math.ceil(groupCount / groupsX)],
      [finish, 1, 1],
    ] as const) {
      const pass = encoder.beginComputePass({
        label: 'Benchmark optical usage',
      });
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(x, y);
      pass.end();
    }
    encoder.copyBufferToBuffer(output, 0, readback, 0, 32);
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const [live, initialized, validOptical, planar, capacity, highWater] =
      new Uint32Array(readback.getMappedRange());
    return {
      supported: true,
      capacity,
      highWater,
      live,
      initialized,
      validOptical,
      planar,
      taylor: validOptical - planar,
      opticalValidFractionOfLive: live ? validOptical / live : 0,
      liveFractionOfCapacity: capacity ? live / capacity : 0,
      definitions:
        'Live means reference-marked; initialized means nonzero birth; validOptical means a nonzero stored signature; planar additionally checks the planar tag, interface count and magic. Taylor is validOptical minus planar.',
    };
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    partial.destroy();
    output.destroy();
    readback.destroy();
  }
}
