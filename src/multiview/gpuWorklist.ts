import { createBufferPages, clearPages, type BufferPages } from './pages';

/** Dense count/scan/scatter scratch. The input is a GPU-produced count followed
 * by three reserved words and one bucket ID per candidate. 0xffffffff skips a
 * candidate. Items are candidate indices, with deterministic selection left to
 * the consumer; atomic scatter order is deliberately not a retention policy.
 * Header status bits: 1=input overflow, 2=invalid bucket, 4=output overflow.
 * A nonzero status prevents publishing the proposed cache index.
 */
export function createGpuBucketWorklist(
  device: GPUDevice,
  buckets: number,
  capacity: number,
  options: {
    pageLimit?: number;
    label?: string;
    tag?: (buffer: GPUBuffer) => GPUBuffer;
    indirect?: boolean;
  } = {}
) {
  if (
    !Number.isSafeInteger(buckets) ||
    buckets < 1 ||
    !Number.isSafeInteger(capacity) ||
    capacity < 1
  )
    throw Error('Invalid GPU bucket worklist layout');
  const blocks = Math.ceil(buckets / 256);
  const layout = {
    counts: 8,
    starts: 8 + buckets,
    cursors: 9 + 2 * buckets,
    items: 9 + 3 * buckets,
    blockTotals: 9 + 3 * buckets + capacity,
    blockStarts: 9 + 3 * buckets + capacity + blocks,
  };
  const words = layout.blockStarts + blocks;
  if (words >= 0xffffffff) throw Error('GPU worklist exceeds word addressing');
  const made: GPUBuffer[] = [];
  let pages: BufferPages;
  const label = options.label ?? 'Cache bucket worklist';
  const limit = Math.min(
    device.limits.maxBufferSize,
    device.limits.maxStorageBufferBindingSize,
    options.pageLimit ?? Infinity
  );
  try {
    pages = createBufferPages(
      words,
      limit,
      label,
      GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST |
        (options.indirect ? GPUBufferUsage.INDIRECT : 0),
      (words, name, usage) => {
        const buffer = device.createBuffer({
          label: name,
          size: Math.max(16, words * 4),
          usage,
        });
        made.push(buffer);
        return options.tag?.(buffer) ?? buffer;
      }
    );
  } catch (error) {
    made.forEach((b) => b.destroy());
    throw error;
  }
  const width = device.limits.maxComputeWorkgroupsPerDimension;
  let indirect: GPUBuffer | undefined;
  const code = /*wgsl*/ `
    struct Words{v:array<atomic<u32>>} struct Input{v:array<u32>}
    @group(0) @binding(0) var<storage,read_write> a:Words;
    @group(0) @binding(1) var<storage,read_write> b:Words;
    @group(0) @binding(2) var<storage,read> input:Input;
    fn load(i:u32)->u32{if i<${pages.pageWords}u{return atomicLoad(&a.v[i]);}return atomicLoad(&b.v[i-${pages.pageWords}u]);}
    fn store(i:u32,x:u32){if i<${pages.pageWords}u{atomicStore(&a.v[i],x);}else{atomicStore(&b.v[i-${pages.pageWords}u],x);}}
    fn add(i:u32,x:u32)->u32{if i<${pages.pageWords}u{return atomicAdd(&a.v[i],x);}return atomicAdd(&b.v[i-${pages.pageWords}u],x);}
    fn item(id:vec3u)->u32{return id.x+id.y*${width}u*64u;}
    @compute @workgroup_size(1) fn prepareDispatch(){let groups=(min(input.v[0],${capacity}u)+63u)/64u;store(2u,min(groups,${width}u));store(3u,max(1u,(groups+${width - 1}u)/${width}u));store(4u,1u);}
    @compute @workgroup_size(64) fn count(@builtin(global_invocation_id) id:vec3u){
      let i=item(id);if i==0u&&input.v[0]>${capacity}u{atomicOr(&a.v[0],1u);}
      if i>=min(input.v[0],${capacity}u){return;}let key=input.v[4u+i];if key==0xffffffffu{return;}
      if key>=${buckets}u{atomicOr(&a.v[0],2u);return;}add(${layout.counts}u+key,1u);
    }
    var<workgroup> prefix:array<u32,256>;
    @compute @workgroup_size(256) fn scan(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_id) local:vec3u){
      let block=group.x+group.y*${width}u;if block>=${blocks}u{return;}
      let i=block*256u+local.x;var value=0u;if i<${buckets}u{value=load(${layout.counts}u+i);}prefix[local.x]=value;workgroupBarrier();
      for(var offset=1u;offset<256u;offset*=2u){let previous=prefix[local.x];var delta=0u;if local.x>=offset{delta=prefix[local.x-offset];}workgroupBarrier();prefix[local.x]=previous+delta;workgroupBarrier();}
      if i<${buckets}u{store(${layout.starts}u+i,prefix[local.x]-value);}if local.x==255u{store(${layout.blockTotals}u+block,prefix[local.x]);}
    }
    @compute @workgroup_size(1) fn blockScan(){var total=0u;for(var block=0u;block<${blocks}u;block++){store(${layout.blockStarts}u+block,total);total+=load(${layout.blockTotals}u+block);}store(${layout.starts}u+${buckets}u,total);store(1u,total);if total>${capacity}u{atomicOr(&a.v[0],4u);}}
    @compute @workgroup_size(64) fn addBlocks(@builtin(global_invocation_id) id:vec3u){let i=item(id);if i>=${buckets}u{return;}add(${layout.starts}u+i,load(${layout.blockStarts}u+i/256u));}
    @compute @workgroup_size(64) fn scatter(@builtin(global_invocation_id) id:vec3u){let i=item(id);if i>=min(input.v[0],${capacity}u){return;}let key=input.v[4u+i];if key>=${buckets}u{return;}let at=load(${layout.starts}u+key)+add(${layout.cursors}u+key,1u);if at>=${capacity}u{atomicOr(&a.v[0],4u);return;}store(${layout.items}u+at,i);}
  `;
  let pipelines: Record<
      'count' | 'scan' | 'blockScan' | 'addBlocks' | 'scatter',
      GPUComputePipeline
    > & { prepareDispatch: GPUComputePipeline },
    binding: GPUBindGroupLayout;
  try {
    if (options.indirect) {
      indirect = device.createBuffer({
        label: label + ' indirect arguments',
        size: 16,
        usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
      });
      options.tag?.(indirect);
    }
    binding = device.createBindGroupLayout({
      entries: [0, 1, 2].map((binding) => ({
        binding,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: binding === 2 ? 'read-only-storage' : 'storage' },
      })),
    });
    const pipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [binding],
    });
    const module = device.createShaderModule({ label, code });
    pipelines = Object.fromEntries(
      [
        'count',
        'scan',
        'blockScan',
        'addBlocks',
        'scatter',
        'prepareDispatch',
      ].map((entry) => [
        entry,
        device.createComputePipeline({
          label: label + ' ' + entry,
          layout: pipelineLayout,
          compute: { module, entryPoint: entry },
        }),
      ])
    ) as typeof pipelines;
  } catch (error) {
    pages.buffers.forEach((b) => b.destroy());
    indirect?.destroy();
    throw error;
  }
  const groups = new WeakMap<GPUBuffer, GPUBindGroup>();
  let disposed = false;
  return {
    pages,
    layout,
    capacity,
    buckets,
    encode(encoder: GPUCommandEncoder, assignments: GPUBuffer) {
      if (disposed) throw Error(label + ' is disposed');
      if (assignments.size < 16 + capacity * 4)
        throw Error('GPU assignment worklist is smaller than its reservation');
      let group = groups.get(assignments);
      if (!group) {
        group = device.createBindGroup({
          layout: binding,
          entries: [...pages.buffers, assignments].map((buffer, binding) => ({
            binding,
            resource:
              binding === 2 ? { buffer, size: 16 + capacity * 4 } : { buffer },
          })),
        });
        groups.set(assignments, group);
      }
      clearPages(encoder, pages, 0, 32);
      clearPages(encoder, pages, layout.counts * 4, buckets * 4);
      clearPages(encoder, pages, layout.cursors * 4, buckets * 4);
      if (options.indirect) {
        const pass = encoder.beginComputePass({
          label: label + ' prepare indirect',
        });
        pass.setPipeline(pipelines.prepareDispatch);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(1);
        pass.end();
        encoder.copyBufferToBuffer(pages.buffers[0], 8, indirect!, 0, 12);
      }
      for (const [entry, count] of [
        ['count', Math.ceil(capacity / 64)],
        ['scan', blocks],
        ['blockScan', 1],
        ['addBlocks', Math.ceil(buckets / 64)],
        ['scatter', Math.ceil(capacity / 64)],
      ] as const) {
        const y = Math.ceil(count / width);
        if (y > width)
          throw Error('GPU worklist dispatch exceeds device limits');
        const pass = encoder.beginComputePass({ label: label + ' ' + entry });
        pass.setPipeline(pipelines[entry]);
        pass.setBindGroup(0, group);
        if (options.indirect && (entry === 'count' || entry === 'scatter'))
          pass.dispatchWorkgroupsIndirect(indirect!, 0);
        else pass.dispatchWorkgroups(Math.min(count, width), y);
        pass.end();
      }
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      pages.buffers.forEach((b) => b.destroy());
      indirect?.destroy();
    },
  };
}
