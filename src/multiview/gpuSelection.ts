import { createBufferPages, clearPages, type BufferPages } from './pages';
import type { createGpuBucketWorklist } from './gpuWorklist';

/** Select the smallest semantic ranks in each bucket, independently of GPU
 * arrival order. Candidate ordinal must already be the total retention order
 * (GpuOrder supplies it). Counts are clamped to per-bucket limits and scanned,
 * so winner storage is bounded by the candidate reservation, not buckets × N.
 * Atomic insertion propagates displaced ranks; no per-cell lock is required.
 */
export function createGpuBucketSelection(
  device: GPUDevice,
  work: ReturnType<typeof createGpuBucketWorklist>,
  options: {
    pageLimit?: number;
    label?: string;
    tag?: (buffer: GPUBuffer) => GPUBuffer;
    constantLimit?: number;
    reserveOnly?: boolean;
  } = {}
) {
  if (
    options.constantLimit !== undefined &&
    (!Number.isSafeInteger(options.constantLimit) ||
      options.constantLimit < 0 ||
      options.constantLimit > 0xffffffff)
  )
    throw Error('Invalid constant bucket capacity');
  const { buckets, capacity } = work,
    blocks = Math.ceil(buckets / 256),
    width = device.limits.maxComputeWorkgroupsPerDimension;
  const layout = {
    starts: 8,
    winners: 9 + buckets,
    totals: 9 + buckets + capacity,
    blockStarts: 9 + buckets + capacity + blocks,
  };
  const words = layout.blockStarts + blocks,
    label = options.label ?? 'Cache bucket selection';
  const made: GPUBuffer[] = [];
  let pages: BufferPages;
  try {
    pages = createBufferPages(
      words,
      Math.min(
        device.limits.maxBufferSize,
        device.limits.maxStorageBufferBindingSize,
        options.pageLimit ?? Infinity
      ),
      label,
      GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
      (words, name, usage) => {
        const b = device.createBuffer({
          label: name,
          size: Math.max(16, words * 4),
          usage,
        });
        made.push(b);
        return options.tag?.(b) ?? b;
      }
    );
  } catch (error) {
    made.forEach((b) => b.destroy());
    throw error;
  }
  const code = /*wgsl*/ `
    struct AtomicWords{v:array<atomic<u32>>}struct Words{v:array<u32>}
    @group(0) @binding(0) var<storage,read_write> a:AtomicWords;
    @group(0) @binding(1) var<storage,read_write> b:AtomicWords;
    @group(0) @binding(2) var<storage,read> work:Words;
    @group(0) @binding(3) var<storage,read> work1:Words;
    @group(0) @binding(4) var<storage,read> input:Words;
    @group(0) @binding(5) var<storage,read> limits:Words;
    fn load(i:u32)->u32{if i<${pages.pageWords}u{return atomicLoad(&a.v[i]);}return atomicLoad(&b.v[i-${pages.pageWords}u]);}
    fn store(i:u32,x:u32){if i<${pages.pageWords}u{atomicStore(&a.v[i],x);}else{atomicStore(&b.v[i-${pages.pageWords}u],x);}}
    fn minimum(i:u32,x:u32)->u32{if i<${pages.pageWords}u{return atomicMin(&a.v[i],x);}return atomicMin(&b.v[i-${pages.pageWords}u],x);}
    fn source(i:u32)->u32{if i<${work.pages.pageWords}u{return work.v[i];}return work1.v[i-${work.pages.pageWords}u];}
    fn item(id:vec3u)->u32{return id.x+id.y*${width}u*64u;}
    @compute @workgroup_size(64) fn initialize(@builtin(global_invocation_id) id:vec3u){let i=item(id);if i==0u{atomicOr(&a.v[0],source(0u));}if i<min(load(1u),${capacity}u){store(${layout.winners}u+i,0xffffffffu);}}
    var<workgroup> prefix:array<u32,256>;
    @compute @workgroup_size(256) fn scan(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_id) local:vec3u){
      let block=group.x+group.y*${width}u;if block>=${blocks}u{return;}let i=block*256u+local.x;var value=0u;if i<${buckets}u{value=min(source(${work.layout.counts}u+i),${options.constantLimit === undefined ? 'limits.v[i]' : options.constantLimit + 'u'});}prefix[local.x]=value;workgroupBarrier();
      for(var offset=1u;offset<256u;offset*=2u){let previous=prefix[local.x];var delta=0u;if local.x>=offset{delta=prefix[local.x-offset];}workgroupBarrier();prefix[local.x]=previous+delta;workgroupBarrier();}
      if i<${buckets}u{store(${layout.starts}u+i,prefix[local.x]-value);}if local.x==255u{store(${layout.totals}u+block,prefix[local.x]);}
    }
    @compute @workgroup_size(1) fn blockScan(){var total=0u;for(var block=0u;block<${blocks}u;block++){store(${layout.blockStarts}u+block,total);total+=load(${layout.totals}u+block);}store(${layout.starts}u+${buckets}u,total);store(1u,total);if total>${capacity}u{atomicOr(&a.v[0],4u);}}
    @compute @workgroup_size(64) fn addBlocks(@builtin(global_invocation_id) id:vec3u){let i=item(id);if i>=${buckets}u{return;}store(${layout.starts}u+i,load(${layout.starts}u+i)+load(${layout.blockStarts}u+i/256u));}
    @compute @workgroup_size(64) fn insert(@builtin(global_invocation_id) id:vec3u){let i=item(id);if i>=min(input.v[0],${capacity}u){return;}let key=input.v[4u+i];if key>=${buckets}u{return;}let start=load(${layout.starts}u+key);let end=load(${layout.starts}u+key+1u);if end>${capacity}u{return;}var rank=i;for(var at=start;at<end;at++){let old=minimum(${layout.winners}u+at,rank);rank=max(old,rank);if rank==0xffffffffu{break;}}}
  `;
  let binding: GPUBindGroupLayout,
    pipelines: Record<
      'initialize' | 'scan' | 'blockScan' | 'addBlocks' | 'insert',
      GPUComputePipeline
    >;
  try {
    binding = device.createBindGroupLayout({
      entries: [0, 1, 2, 3, 4, 5].map((binding) => ({
        binding,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: binding < 2 ? 'storage' : 'read-only-storage' },
      })),
    });
    const pipelineLayout = device.createPipelineLayout({
        bindGroupLayouts: [binding],
      }),
      module = device.createShaderModule({ label, code });
    pipelines = Object.fromEntries(
      ['initialize', 'scan', 'blockScan', 'addBlocks', 'insert'].map(
        (entry) => [
          entry,
          device.createComputePipeline({
            label: label + ' ' + entry,
            layout: pipelineLayout,
            compute: { module, entryPoint: entry },
          }),
        ]
      )
    ) as typeof pipelines;
  } catch (error) {
    made.forEach((b) => b.destroy());
    throw error;
  }
  const groups = new WeakMap<GPUBuffer, WeakMap<GPUBuffer, GPUBindGroup>>();
  let disposed = false;
  return {
    pages,
    layout,
    encode(
      encoder: GPUCommandEncoder,
      assignments: GPUBuffer,
      limits?: GPUBuffer
    ) {
      if (disposed) throw Error(label + ' is disposed');
      if (
        assignments.size < 16 + capacity * 4 ||
        (options.constantLimit === undefined &&
          (!limits || limits.size < buckets * 4))
      )
        throw Error('GPU selection inputs are smaller than their reservations');
      const capacities = limits ?? assignments;
      let byLimits = groups.get(assignments);
      if (!byLimits) {
        byLimits = new WeakMap();
        groups.set(assignments, byLimits);
      }
      let group = byLimits.get(capacities);
      if (!group) {
        group = device.createBindGroup({
          layout: binding,
          entries: [
            ...pages.buffers,
            ...work.pages.buffers,
            assignments,
            capacities,
          ].map((buffer, binding) => ({
            binding,
            resource:
              binding === 4
                ? { buffer, size: 16 + capacity * 4 }
                : binding === 5
                  ? {
                      buffer,
                      size:
                        options.constantLimit === undefined ? buckets * 4 : 16,
                    }
                  : { buffer },
          })),
        });
        byLimits.set(capacities, group);
      }
      clearPages(encoder, pages, 0, 32);
      for (const [entry, count] of [
        ['scan', blocks],
        ['blockScan', 1],
        ['addBlocks', Math.ceil(buckets / 64)],
        ['initialize', Math.ceil(capacity / 64)],
        ...(!options.reserveOnly
          ? [['insert', Math.ceil(capacity / 64)] as const]
          : []),
      ] as const) {
        const y = Math.ceil(count / width);
        if (y > width)
          throw Error('GPU selection dispatch exceeds device limits');
        const pass = encoder.beginComputePass({ label: label + ' ' + entry });
        pass.setPipeline(pipelines[entry]);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.min(count, width), y);
        pass.end();
      }
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      made.forEach((b) => b.destroy());
    },
  };
}
