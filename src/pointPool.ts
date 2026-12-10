import { createMemo, createSignal, onCleanup } from 'solid-js';
import type { GPUContext, PipelineBuilder } from './gpu';

/** Limit the combined records, allocator and frame metadata, not just payloads.
 * Large pools grow by 25% to avoid multi-GiB power-of-two jumps. */
export function pointPoolGrowth(
  words: number,
  capacity: number,
  request: number,
  freshSources: number | undefined,
  byteLimit: number
) {
  if (!Number.isSafeInteger(request) || request < 0)
    throw Error('Point pool capacity must be a nonnegative integer.');
  const fixed = 16 + (freshSources === undefined ? 0 : 8 * (1 + freshSources));
  const stride = (words + 2 + (freshSources === undefined ? 0 : 2)) * 4;
  const maximum = Math.max(0, Math.floor((byteLimit - fixed) / stride));
  if (maximum < capacity)
    throw Error(
      `Stable point pool frame metadata needs ${((fixed + capacity * stride) / 1048576).toFixed(1)} MiB, exceeding the ${Math.floor(byteLimit / 1048576)} MiB buffer limit; the previous cache is retained.`
    );
  let count = capacity;
  if (request > capacity) {
    count = 2 ** Math.ceil(Math.log2(Math.max(4096, request)));
    if (fixed + count * stride > 64 * 1048576)
      count = Math.ceil(Math.max(request, capacity * 1.25) / 256) * 256;
    count = Math.min(count, maximum);
  }
  return { capacity: count, maximum, bytes: fixed + count * stride };
}

/** One copy of a point, independent of its previous/current cache-cell owners.
 * Two u32 per slot are allocator metadata: reference mark and free-stack entry.
 * Reclaim runs after all previous-frame readers, never during migration. */
export function pointPoolWGSL(words: number) {
  return /*wgsl*/ `
    // One canonical cell owns each point. Payload, marks and free-stack entries
    // have one writer per pass; allocator claims still require atomic headers.
    // Runtime offsets keep the byte ABI and shader source stable during growth.
    struct PointPool{highWater:atomic<u32>,freeCount:atomic<u32>,capacity:u32,overflow:atomic<u32>,values:array<u32>}
    fn pointPoolWrite(point:u32,words:array<u32,${words}>){for(var k=0u;k<${words}u;k++){pointPool.values[point*${words}u+k]=words[k];}}
    // One existing mark word holds live-reference and prediction provenance.
    // Clearing only bit zero preserves provenance through ordinary reprojection.
    fn pointPoolMark(point:u32){pointPool.values[pointPool.capacity*${words}u+point]|=1u;}
    fn pointPoolUnmark(point:u32){pointPool.values[pointPool.capacity*${words}u+point]&=0xfffffffeu;}
    fn pointPoolClearReference(point:u32){if point<pointPool.capacity{pointPoolUnmark(point);}}
    fn pointPoolReconstructed(point:u32)->bool{return point<pointPool.capacity&&(pointPool.values[pointPool.capacity*${words}u+point]&2u)!=0u;}
    fn pointPoolSetReconstructed(point:u32,reconstructed:bool){if point<pointPool.capacity{let at=pointPool.capacity*${words}u+point;pointPool.values[at]=(pointPool.values[at]&0xfffffffdu)|select(0u,2u,reconstructed);}}
    // Every unused slot has a zero mark (including after reset and growth).
    // The live mark proves allocation without contending on the global high-water atomic.
    fn pointPoolReferenced(point:u32)->bool{return point<pointPool.capacity&&(pointPool.values[pointPool.capacity*${words}u+point]&1u)!=0u;}
    fn pointPoolAllocate()->u32{
      var count=atomicLoad(&pointPool.freeCount);
      loop{if count==0u{break;}let claim=atomicCompareExchangeWeak(&pointPool.freeCount,count,count-1u);
        if claim.exchanged{let point=pointPool.values[pointPool.capacity*${words + 1}u+count-1u];pointPool.values[pointPool.capacity*${words}u+point]=1u;return point;}count=claim.old_value;}
      let point=atomicAdd(&pointPool.highWater,1u);if point>=pointPool.capacity{atomicAdd(&pointPool.overflow,1u);return 0xffffffffu;}pointPool.values[pointPool.capacity*${words}u+point]=1u;return point;
    }
    // One workgroup leader reserves IDs for exactly its accepted fresh points.
    // Reclamation runs in another pass, so no free entries are pushed here.
    // x/y describe a popped stack range; z starts the newly allocated tail.
    fn pointPoolReserve(count:u32)->vec3u{
      var available=atomicLoad(&pointPool.freeCount);var taken=0u;
      loop{taken=min(available,count);if taken==0u{break;}
        let claim=atomicCompareExchangeWeak(&pointPool.freeCount,available,available-taken);
        if claim.exchanged{break;}available=claim.old_value;
      }
      var tail=0u;if count>taken{tail=atomicAdd(&pointPool.highWater,count-taken);}
      return vec3u(available-taken,taken,tail);
    }
    // Optional reconstruction may use only currently available capacity. A
    // tagged request asks the normal asynchronous allocator to grow next frame.
    fn pointPoolTryReserve(count:u32)->vec4u{
      if count==0u{return vec4u(0);}
      var available=atomicLoad(&pointPool.freeCount);var taken=0u;
      loop{taken=min(available,count);if taken==0u{break;}
        let claim=atomicCompareExchangeWeak(&pointPool.freeCount,available,available-taken);
        if claim.exchanged{break;}available=claim.old_value;
      }
      let wanted=count-taken;var tail=atomicLoad(&pointPool.highWater);var accepted=0u;
      loop{let start=min(tail,pointPool.capacity);let take=min(wanted,pointPool.capacity-start);
        if take==0u{tail=start;break;}
        let claim=atomicCompareExchangeWeak(&pointPool.highWater,tail,start+take);
        if claim.exchanged{tail=start;accepted=take;break;}tail=claim.old_value;
      }
      if accepted<wanted{let required=min(0x7fffffffu,max(pointPool.capacity+1u,tail+wanted));atomicMax(&pointPool.overflow,0x80000000u|required);}
      return vec4u(available-taken,taken,tail,taken+accepted);
    }
    fn pointPoolReserved(reservation:vec3u,index:u32)->u32{
      var point=reservation.z+index-reservation.y;
      if index<reservation.y{point=pointPool.values[pointPool.capacity*${words + 1}u+reservation.x+reservation.y-1u-index];}
      if point>=pointPool.capacity{atomicAdd(&pointPool.overflow,1u);return 0xffffffffu;}
      pointPool.values[pointPool.capacity*${words}u+point]=1u;return point;
    }
    var<workgroup> reclaimCount:atomic<u32>;
    var<workgroup> reclaimBase:u32;
    var<workgroup> reclaimBound:u32;
    @compute @workgroup_size(256) fn pointPoolReclaim(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_id) local:vec3u){
      if local.x==0u{atomicStore(&reclaimCount,0u);reclaimBound=min(pointPool.capacity,atomicLoad(&pointPool.highWater));}
      workgroupBarrier();
      let point=id.x+id.y*65535u*256u;var index=0xffffffffu;
      if point<reclaimBound&&(pointPool.values[pointPool.capacity*${words}u+point]&1u)==0u{
        pointPool.values[point*${words}u+8u]=0u;
        pointPool.values[pointPool.capacity*${words}u+point]=0u;
        index=atomicAdd(&reclaimCount,1u);
      }
      workgroupBarrier();
      if local.x==0u{let count=atomicLoad(&reclaimCount);reclaimBase=0u;if count!=0u{reclaimBase=atomicAdd(&pointPool.freeCount,count);}}
      workgroupBarrier();
      if index!=0xffffffffu{pointPool.values[pointPool.capacity*${words + 1}u+reclaimBase+index]=point;}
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
    let metadataFreshReservation: number | undefined;
    const metadataOffset = (count: number) => 16 + count * (words + 2) * 4;
    const allocationSize = (count: number, freshSources?: number) =>
      metadataOffset(count) +
      (freshSources === undefined ? 0 : 2 * (1 + count + freshSources) * 4);
    const allocate = (count: number, freshSources?: number) => {
      const result = gpu.tagResource(
        gpu.device.createBuffer({
          label: 'Stable cache point pool',
          size: allocationSize(count, freshSources),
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
          ...(freshSources === undefined
            ? []
            : [
                {
                  name: 'Frame cache destinations and owner states',
                  offset: metadataOffset(count),
                  bytes: 2 * (1 + count + freshSources) * 4,
                },
              ]),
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
        const groups = Math.ceil(capacity / 256);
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
      get metadataFreshReservation() {
        buffer();
        return metadataFreshReservation;
      },
      get metadataByteOffset() {
        buffer();
        return metadataOffset(capacity);
      },
      /** Explicit freshSources enables frame-local plain metadata after the
       * legacy point/mark/free-stack layout. Its reservation grows monotonically.
       * Resize only between frames: scratch metadata is rebuilt rather than
       * copied, while retained points, marks and free handles remain intact. */
      async ensure(request: number, freshSources?: number) {
        if (disposed)
          throw new DOMException('Point pool was disposed.', 'AbortError');
        if (
          freshSources !== undefined &&
          (!Number.isSafeInteger(freshSources) || freshSources < 0)
        )
          throw Error(
            'Fresh-source metadata reservation must be a nonnegative integer.'
          );
        const freshReservation =
          freshSources === undefined
            ? metadataFreshReservation
            : Math.max(metadataFreshReservation ?? 0, freshSources);
        const { capacity: count } = pointPoolGrowth(
          words,
          capacity,
          request,
          freshReservation,
          Math.min(
            gpu.device.limits.maxBufferSize,
            gpu.device.limits.maxStorageBufferBindingSize
          )
        );
        if (count === capacity && freshReservation === metadataFreshReservation)
          return;
        const largeReplacement =
          Math.max(buffer().size, allocationSize(count, freshReservation)) >=
          64 * 1048576;
        // Growth is rare. Retire submitted readers before creating another
        // multi-GiB allocation, rather than overlapping several frame epochs.
        if (largeReplacement) {
          await gpu.device.queue.onSubmittedWorkDone();
          if (disposed)
            throw new DOMException('Point pool was disposed.', 'AbortError');
        }
        gpu.device.pushErrorScope('out-of-memory');
        gpu.device.pushErrorScope('validation');
        let next: GPUBuffer | undefined, failure: unknown;
        try {
          next = allocate(count, freshReservation);
        } catch (error) {
          failure = error;
        }
        const validation = await gpu.device.popErrorScope();
        const allocation = await gpu.device.popErrorScope();
        // Scene cancellation can dispose this pool while error scopes settle.
        // Do not publish a replacement that its disposed owner cannot release.
        if (disposed) {
          next?.destroy();
          throw new DOMException('Point pool was disposed.', 'AbortError');
        }
        if (failure || validation || allocation) {
          next?.destroy();
          const reason = failure ?? validation ?? allocation;
          const message =
            reason && typeof reason === 'object' && 'message' in reason
              ? String(reason.message)
              : String(reason);
          throw Error(
            `Stable cache growth from ${(buffer().size / 1048576).toFixed(1)} to ${(allocationSize(count, freshReservation) / 1048576).toFixed(1)} MiB failed; the previous cache is retained. ${message}`
          );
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
        if (largeReplacement) {
          try {
            await gpu.device.queue.onSubmittedWorkDone();
          } catch (error) {
            candidate.destroy();
            throw error;
          }
          if (disposed) {
            candidate.destroy();
            throw new DOMException('Point pool was disposed.', 'AbortError');
          }
        }
        capacity = count;
        metadataFreshReservation = freshReservation;
        // Release the completed source before the signal rebinds dependent
        // resources. Otherwise their replacements can overlap both pool copies.
        old.destroy();
        setBuffer(candidate);
      },
      begin(encoder: GPUCommandEncoder, reset: boolean) {
        encoder.clearBuffer(buffer(), 12, 4);
        if (reset) {
          encoder.clearBuffer(buffer(), 0, 8);
          encoder.clearBuffer(
            buffer(),
            16 + capacity * words * 4,
            capacity * 4
          );
        }
        // Ordinary frames clear live bits in the existing cache initialization
        // pass. A whole-buffer clear here would erase prediction provenance.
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
