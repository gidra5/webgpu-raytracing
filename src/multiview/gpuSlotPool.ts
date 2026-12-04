import { createBufferPages, pageRanges, type BufferPages } from './pages';

export const EMPTY_SLOT = 0xffffffff;
export type PoolLayout = {
  capacity: number;
  live: number;
  columns: number[];
  words: number;
  strides: readonly number[];
};
export function poolLayout(
  capacity: number,
  strides: readonly number[]
): PoolLayout {
  if (
    !Number.isSafeInteger(capacity) ||
    capacity < 1 ||
    strides.some((n) => !Number.isSafeInteger(n) || n < 1)
  )
    throw Error('Invalid GPU slot pool layout');
  let words = 8 + 2 * capacity;
  const columns = strides.map((stride) => {
    const at = words;
    words += stride * capacity;
    return at;
  });
  if (!Number.isSafeInteger(words) || words >= 0xffffffff)
    throw Error('GPU slot pool exceeds word addressing');
  return {
    capacity,
    live: 8 + capacity,
    columns,
    words,
    strides: [...strides],
  };
}

/** Fixed handles survive compaction and pool growth. Release and allocation are
 * separate dispatches, so a freed stack entry is published before any pop reads
 * it; no spin lock or cross-workgroup forward-progress assumption is used. */
export function createGpuSlotPool(
  device: GPUDevice,
  initialCapacity: number,
  strides: readonly number[],
  options: {
    label?: string;
    pageLimit?: number;
    tag?: (buffer: GPUBuffer) => GPUBuffer;
  } = {}
) {
  strides = [...strides];
  const label = options.label ?? 'Resident cache pool';
  const limit = Math.min(
    device.limits.maxBufferSize,
    device.limits.maxStorageBufferBindingSize,
    options.pageLimit ?? Infinity
  );
  const dispatchWidth = device.limits.maxComputeWorkgroupsPerDimension;
  let disposed = false,
    generation = 0,
    growing = false;
  const create = (capacity: number) => {
    const layout = poolLayout(capacity, strides);
    const made: GPUBuffer[] = [];
    let pages: BufferPages;
    try {
      pages = createBufferPages(
        layout.words,
        limit,
        label,
        GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_SRC |
          GPUBufferUsage.COPY_DST,
        (words, name, usage) => {
          const buffer = device.createBuffer({
            size: Math.max(16, words * 4),
            label: name,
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
    const code = /*wgsl*/ `
      struct Words{v:array<atomic<u32>>}
      @group(0) @binding(0) var<storage,read_write> a:Words;
      @group(0) @binding(1) var<storage,read_write> b:Words;
      @group(0) @binding(2) var<storage,read_write> requests:Words;
      fn load(i:u32)->u32{if i<${pages.pageWords}u{return atomicLoad(&a.v[i]);}return atomicLoad(&b.v[i-${pages.pageWords}u]);}
      fn store(i:u32,x:u32){if i<${pages.pageWords}u{atomicStore(&a.v[i],x);}else{atomicStore(&b.v[i-${pages.pageWords}u],x);}}
      fn exchange(i:u32,x:u32)->u32{if i<${pages.pageWords}u{return atomicExchange(&a.v[i],x);}return atomicExchange(&b.v[i-${pages.pageWords}u],x);}
      fn releaseSlot(slot:u32){if slot>=${capacity}u{return;}if exchange(${layout.live}u+slot,0u)==0u{return;}let free=atomicAdd(&a.v[1],1u);store(8u+free,slot);}
      @compute @workgroup_size(64) fn release(@builtin(global_invocation_id) id:vec3u){let i=id.x+id.y*${dispatchWidth}u*64u;if i>=min(atomicLoad(&requests.v[0]),arrayLength(&requests.v)-4u){return;}releaseSlot(atomicLoad(&requests.v[4u+i]));}
      @compute @workgroup_size(64) fn allocate(@builtin(global_invocation_id) id:vec3u){
        let i=id.x+id.y*${dispatchWidth}u*64u;if i>=min(atomicLoad(&requests.v[0]),arrayLength(&requests.v)-4u){return;}
        var slot=0xffffffffu;var free=atomicLoad(&a.v[1]);
        while free>0u{let result=atomicCompareExchangeWeak(&a.v[1],free,free-1u);if result.exchanged{slot=load(8u+free-1u);break;}free=result.old_value;}
        if slot==0xffffffffu{var high=atomicLoad(&a.v[0]);loop{if high>=${capacity}u{break;}let result=atomicCompareExchangeWeak(&a.v[0],high,high+1u);if result.exchanged{slot=high;break;}high=result.old_value;}}
        if slot!=0xffffffffu{store(${layout.live}u+slot,1u);}else{atomicAdd(&a.v[2],1u);}
        atomicStore(&requests.v[4u+i],slot);
      }
      @compute @workgroup_size(64) fn rollback(@builtin(global_invocation_id) id:vec3u){if atomicLoad(&a.v[2])==0u{return;}let i=id.x+id.y*${dispatchWidth}u*64u;if i>=min(atomicLoad(&requests.v[0]),arrayLength(&requests.v)-4u){return;}releaseSlot(atomicLoad(&requests.v[4u+i]));atomicStore(&requests.v[4u+i],0xffffffffu);}
    `;
    try {
      const module = device.createShaderModule({ label, code });
      const pipelines = Object.fromEntries(
        ['release', 'allocate', 'rollback'].map((entry) => [
          entry,
          device.createComputePipeline({
            label: label + ' ' + entry,
            layout: 'auto',
            compute: { module, entryPoint: entry },
          }),
        ])
      ) as Record<'release' | 'allocate' | 'rollback', GPUComputePipeline>;
      return { layout, pages, pipelines };
    } catch (error) {
      pages.buffers.forEach((b) => b.destroy());
      throw error;
    }
  };
  let current = create(initialCapacity);
  function check() {
    if (disposed) throw Error(label + ' is disposed');
  }
  function encode(
    entry: 'release' | 'allocate' | 'rollback',
    encoder: GPUCommandEncoder,
    requests: GPUBuffer,
    maximumRequests: number
  ) {
    check();
    if (
      !Number.isSafeInteger(maximumRequests) ||
      maximumRequests < 0 ||
      16 + maximumRequests * 4 > requests.size
    )
      throw Error('Invalid GPU request worklist capacity');
    if (!maximumRequests) return;
    const groups = Math.ceil(maximumRequests / 64);
    if (
      Math.ceil(groups / dispatchWidth) >
      device.limits.maxComputeWorkgroupsPerDimension
    )
      throw Error('Split the GPU pool worklist into device-sized dispatches');
    const pipeline = current.pipelines[entry];
    if (growing) throw Error('Finish GPU pool growth before encoding new work');
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [...current.pages.buffers, requests].map((buffer, binding) => ({
        binding,
        resource:
          binding === 2
            ? { buffer, size: 16 + maximumRequests * 4 }
            : { buffer },
      })),
    });
    const pass = encoder.beginComputePass({ label: label + ' ' + entry });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(
      Math.min(groups, dispatchWidth),
      Math.ceil(groups / dispatchWidth)
    );
    pass.end();
  }
  return {
    get pages() {
      check();
      return current.pages;
    },
    get layout() {
      check();
      return current.layout;
    },
    get generation() {
      return generation;
    },
    allocate: (
      encoder: GPUCommandEncoder,
      requests: GPUBuffer,
      maximumRequests: number
    ) => encode('allocate', encoder, requests, maximumRequests),
    release: (
      encoder: GPUCommandEncoder,
      requests: GPUBuffer,
      maximumRequests: number
    ) => encode('release', encoder, requests, maximumRequests),
    rollback: (
      encoder: GPUCommandEncoder,
      requests: GPUBuffer,
      maximumRequests: number
    ) => encode('rollback', encoder, requests, maximumRequests),
    clearFailures(encoder: GPUCommandEncoder) {
      check();
      if (growing)
        throw Error('Finish GPU pool growth before encoding new work');
      encoder.clearBuffer(current.pages.buffers[0], 8, 4);
    },
    async grow(capacity: number) {
      check();
      if (capacity <= current.layout.capacity) return;
      if (growing) throw Error('GPU pool growth is already pending');
      growing = true;
      try {
        const previous = current;
        device.pushErrorScope('out-of-memory');
        device.pushErrorScope('validation');
        let next: ReturnType<typeof create> | undefined, failure: unknown;
        try {
          next = create(capacity);
        } catch (error) {
          failure = error;
        }
        const validation = await device.popErrorScope(),
          memory = await device.popErrorScope();
        if (disposed || failure || validation || memory) {
          next?.pages.buffers.forEach((b) => b.destroy());
          throw (
            failure ??
            Error(
              validation?.message ?? memory?.message ?? label + ' is disposed'
            )
          );
        }
        const encoder = device.createCommandEncoder({
          label: label + ' growth',
        });
        const copy = (from: number, to: number, words: number) => {
          const source = pageRanges(previous.pages, from * 4, words * 4),
            target = pageRanges(next!.pages, to * 4, words * 4);
          for (const a of source)
            for (const b of target) {
              const start = Math.max(a.source, b.source),
                end = Math.min(a.source + a.bytes, b.source + b.bytes);
              if (end > start)
                encoder.copyBufferToBuffer(
                  a.buffer,
                  a.offset + start - a.source,
                  b.buffer,
                  b.offset + start - b.source,
                  end - start
                );
            }
        };
        copy(0, 0, 8);
        copy(8, 8, previous.layout.capacity);
        copy(previous.layout.live, next!.layout.live, previous.layout.capacity);
        strides.forEach((stride, i) =>
          copy(
            previous.layout.columns[i],
            next!.layout.columns[i],
            previous.layout.capacity * stride
          )
        );
        encoder.clearBuffer(next!.pages.buffers[0], 8, 4);
        device.queue.submit([encoder.finish()]);
        try {
          await device.queue.onSubmittedWorkDone();
          check();
        } catch (error) {
          next!.pages.buffers.forEach((b) => b.destroy());
          throw error;
        }
        current = next!;
        generation++;
        previous.pages.buffers.forEach((b) => b.destroy());
      } finally {
        growing = false;
      }
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      current.pages.buffers.forEach((b) => b.destroy());
    },
  };
}
