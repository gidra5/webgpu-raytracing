import { createMemo, createSignal, onCleanup } from 'solid-js';
import type { GPUContext, PipelineBuilder } from './gpu';

/** One copy of a point, independent of its previous/current cache-cell owners.
 * Two u32 per slot are allocator metadata: reference mark and free-stack entry.
 * Reclaim runs after all previous-frame readers, never during migration. */
export function pointPoolWGSL(words: number) {
  return /*wgsl*/ `
    struct PointPool{highWater:atomic<u32>,freeCount:atomic<u32>,capacity:u32,overflow:atomic<u32>,values:array<atomic<u32>>}
    fn pointPoolWrite(point:u32,words:array<u32,${words}>){for(var k=0u;k<${words}u;k++){atomicStore(&pointPool.values[point*${words}u+k],words[k]);}}
    fn pointPoolMark(point:u32){atomicStore(&pointPool.values[pointPool.capacity*${words}u+point],1u);}
    fn pointPoolReferenced(point:u32)->bool{return point<atomicLoad(&pointPool.highWater)&&atomicLoad(&pointPool.values[pointPool.capacity*${words}u+point])!=0u;}
    fn pointPoolAllocate()->u32{
      var count=atomicLoad(&pointPool.freeCount);
      loop{if count==0u{break;}let claim=atomicCompareExchangeWeak(&pointPool.freeCount,count,count-1u);
        if claim.exchanged{let point=atomicLoad(&pointPool.values[pointPool.capacity*${words + 1}u+count-1u]);pointPoolMark(point);return point;}count=claim.old_value;}
      let point=atomicAdd(&pointPool.highWater,1u);if point>=pointPool.capacity{atomicAdd(&pointPool.overflow,1u);return 0xffffffffu;}pointPoolMark(point);return point;
    }
    @compute @workgroup_size(64) fn pointPoolBegin(@builtin(global_invocation_id) id:vec3u){
      let point=id.x+id.y*65535u*64u;if point>=min(pointPool.capacity,atomicLoad(&pointPool.highWater)){return;}
      atomicStore(&pointPool.values[pointPool.capacity*${words}u+point],0u);
    }
    @compute @workgroup_size(64) fn pointPoolReclaim(@builtin(global_invocation_id) id:vec3u){
      let point=id.x+id.y*65535u*64u;if point>=min(pointPool.capacity,atomicLoad(&pointPool.highWater))||pointPoolReferenced(point){return;}
      atomicStore(&pointPool.values[point*${words}u+8u],0u);
      let free=atomicAdd(&pointPool.freeCount,1u);atomicStore(&pointPool.values[pointPool.capacity*${words + 1}u+free],point);
    }
  `;
}
export function createPointPool(
  gpu: GPUContext,
  options: () => number | undefined
) {
  const configured = createMemo(options);
  return createMemo((previous: ReturnType<typeof make> | undefined) => {
    const words = configured();
    if (previous?.words === words) return previous;
    previous?.dispose();
    return words === undefined ? undefined : make(words);
  });
  function make(words: number) {
    let capacity = 4096;
    const allocate = (count: number) => {
      const result = gpu.tagResource(
        gpu.device.createBuffer({
          label: 'Stable cache point pool',
          size: 16 + count * (words + 2) * 4,
          usage:
            GPUBufferUsage.STORAGE |
            GPUBufferUsage.COPY_SRC |
            GPUBufferUsage.COPY_DST,
        }),
        'history',
        [
          { name: 'Allocator header', offset: 0, bytes: 16 },
          {
            name: 'Unique point records',
            offset: 16,
            bytes: count * words * 4,
            count,
            stride: words * 4,
          },
          {
            name: 'Reference marks and free slots',
            offset: 16 + count * words * 4,
            bytes: count * 8,
            count,
            stride: 8,
          },
        ]
      );
      gpu.device.queue.writeBuffer(result, 8, new Uint32Array([count, 0]));
      return result;
    };
    const [buffer, setBuffer] = createSignal(allocate(capacity));
    const shader = (x: PipelineBuilder) =>
      pointPoolWGSL(words) +
      x.bindVarBuffer('storage', 'pointPool:PointPool', buffer());
    function dispatch(encoder: GPUCommandEncoder, entryPoint: string) {
      const pipeline = gpu.computePipeline({ shader, entryPoint });
      gpu.computePass(encoder, { label: entryPoint }, (pass) => {
        pass.setPipeline(pipeline.pipeline);
        pipeline.bindGroups.forEach((b, i) => pass.setBindGroup(i, b));
        const groups = Math.ceil(capacity / 64);
        pass.dispatchWorkgroups(
          Math.min(groups, 65535),
          Math.ceil(groups / 65535)
        );
      });
    }
    let disposed = false;
    const result = {
      words,
      buffer,
      shader,
      get capacity() {
        buffer();
        return capacity;
      },
      async ensure(request: number) {
        if (request <= capacity) return;
        const count = 2 ** Math.ceil(Math.log2(Math.max(4096, request)));
        if (
          16 + count * (words + 2) * 4 >
          Math.min(
            gpu.device.limits.maxBufferSize,
            gpu.device.limits.maxStorageBufferBindingSize
          )
        )
          throw Error(
            'Stable point pool exceeds the device buffer limit; the previous cache is retained.'
          );
        gpu.device.pushErrorScope('out-of-memory');
        gpu.device.pushErrorScope('validation');
        let next: GPUBuffer | undefined, failure: unknown;
        try {
          next = allocate(count);
        } catch (error) {
          failure = error;
        }
        const validation = await gpu.device.popErrorScope();
        const allocation = await gpu.device.popErrorScope();
        if (failure || validation || allocation) {
          next?.destroy();
          throw Error(String(failure ?? validation ?? allocation));
        }
        const candidate = next!;
        const old = buffer();
        const encoder = gpu.device.createCommandEncoder();
        encoder.copyBufferToBuffer(old, 0, candidate, 0, 8);
        encoder.copyBufferToBuffer(
          old,
          16,
          candidate,
          16,
          capacity * words * 4
        );
        encoder.copyBufferToBuffer(
          old,
          16 + capacity * words * 4,
          candidate,
          16 + count * words * 4,
          capacity * 4
        );
        encoder.copyBufferToBuffer(
          old,
          16 + capacity * (words + 1) * 4,
          candidate,
          16 + count * (words + 1) * 4,
          capacity * 4
        );
        gpu.device.queue.submit([encoder.finish()]);
        capacity = count;
        setBuffer(candidate);
        old.destroy();
      },
      begin(encoder: GPUCommandEncoder, reset: boolean) {
        if (reset) {
          encoder.clearBuffer(buffer(), 0, 8);
          encoder.clearBuffer(buffer(), 12, 4);
        }
        dispatch(encoder, 'pointPoolBegin');
      },
      reclaim(encoder: GPUCommandEncoder) {
        encoder.clearBuffer(buffer(), 4, 4);
        dispatch(encoder, 'pointPoolReclaim');
      },
      dispose() {
        if (!disposed) {
          disposed = true;
          buffer().destroy();
        }
      },
    };
    onCleanup(result.dispose);
    return result;
  }
}
export type PointPool = NonNullable<
  ReturnType<ReturnType<typeof createPointPool>>
>;
