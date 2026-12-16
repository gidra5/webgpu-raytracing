import { createMemo, createSignal, onCleanup } from 'solid-js';
import type { GPUContext, PipelineBuilder } from './gpu';
import { sparseRecordFields } from './sparseHistory';
import { createSplitPointPool } from './pointPoolSplit';
import {
  clearPoolBytes,
  copyPoolBytes,
  writePoolBytes,
  readPoolBytes,
  pointPoolAccessWGSL,
  splitPointPoolAccessWGSL,
} from './pointPoolPaging';
// Exercise the same device-limit path with small allocations in GPU tests.
let testPageBytes: number | undefined;
let testSplitOptical: boolean | undefined;
export function setPointPoolPageBytes(bytes?: number) {
  if (import.meta.env.DEV) testPageBytes = bytes;
}
export function setPointPoolSplitOptical(enabled?: boolean) {
  if (import.meta.env.DEV) testSplitOptical = enabled;
}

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
export function pointPoolWGSL(
  words: number,
  pageWords?: number,
  splitLayout?: {
    opticalOffset: number;
    opticalWords: number;
    overflow?: boolean;
  },
  readOnly = false
) {
  return /*wgsl*/ `
    // One canonical cell owns each point. Payload, marks and free-stack entries
    // have one writer per pass; allocator claims still require atomic headers.
    // Runtime offsets keep the byte ABI and shader source stable during growth.
    struct PointPool{highWater:${readOnly ? 'u32' : 'atomic<u32>'},freeCount:${readOnly ? 'u32' : 'atomic<u32>'},capacity:u32,overflow:${readOnly ? 'u32' : 'atomic<u32>'},values:array<u32>}
    fn pointPoolHighWater()->u32{return ${readOnly ? 'pointPool.highWater' : 'atomicLoad(&pointPool.highWater)'};}
    ${splitLayout ? splitPointPoolAccessWGSL(words, splitLayout.opticalOffset, splitLayout.opticalWords, splitLayout.overflow) : pointPoolAccessWGSL(pageWords)}
    ${
      splitLayout
        ? ''
        : /*wgsl*/ `
    fn pointPoolRecordWord(point:u32,field:u32)->u32{return pointPoolLoad(point*${words}u+field);}
    fn pointPoolRecordStore(point:u32,field:u32,value:u32){pointPoolStore(point*${words}u+field,value);}
    fn pointPoolReadRecord(point:u32,count:u32)->array<u32,${words}>{
      let base=point*${words}u;let n=min(count,${words}u);var record:array<u32,${words}>;
      ${
        pageWords === undefined
          ? 'for(var k=0u;k<n;k++){record[k]=pointPool.values[base+k];}'
          : `let split=${pageWords === 0 ? 'arrayLength(&pointPool.values)' : `${pageWords}u`};
      if base+n<=split{for(var k=0u;k<n;k++){record[k]=pointPool.values[base+k];}}
      else if base>=split{let at=base-split;for(var k=0u;k<n;k++){record[k]=pointPoolPage.values[at+k];}}
      else{for(var k=0u;k<n;k++){record[k]=pointPoolLoad(base+k);}}`
      }
      return record;
    }
    fn pointPoolWrite(point:u32,words:array<u32,${words}>){
      let base=point*${words}u;
      ${
        pageWords === undefined
          ? `for(var k=0u;k<${words}u;k++){pointPool.values[base+k]=words[k];}`
          : `let split=${pageWords === 0 ? 'arrayLength(&pointPool.values)' : `${pageWords}u`};
      if base+${words}u<=split{for(var k=0u;k<${words}u;k++){pointPool.values[base+k]=words[k];}}
      else if base>=split{let at=base-split;for(var k=0u;k<${words}u;k++){pointPoolPage.values[at+k]=words[k];}}
      else{for(var k=0u;k<${words}u;k++){pointPoolStore(base+k,words[k]);}}`
      }
      pointPoolInvalidateClassification(point);
    }
    `
    }
    fn pointPoolInvalidateClassification(point:u32){if point<pointPool.capacity{let at=pointPool.capacity*${words}u+point;pointPoolStore(at,pointPoolLoad(at)&0xfffffff3u);}}
    // Bits 0..2 hold live-reference, prediction provenance and classification
    // validity. Pixel gathering adds a 5-bit peel/result and 24-bit stamp.
    // The PBR classifier control uses a missing-direct bit and 28-bit stamp.
    // Shared GI excludes both stamp modes and uses bits 4..8 for layer and plane.
    // Clearing only bit zero preserves provenance through ordinary reprojection.
    fn pointPoolMark(point:u32){pointPoolStore(pointPool.capacity*${words}u+point,pointPoolLoad(pointPool.capacity*${words}u+point)|(1u));}
    fn pointPoolUnmark(point:u32){pointPoolStore(pointPool.capacity*${words}u+point,pointPoolLoad(pointPool.capacity*${words}u+point)&(0xfffffffeu));}
    fn pointPoolClearReference(point:u32){if point<pointPool.capacity{pointPoolUnmark(point);}}
    fn pointPoolReconstructed(point:u32)->bool{return point<pointPool.capacity&&(pointPoolLoad(pointPool.capacity*${words}u+point)&2u)!=0u;}
    fn pointPoolSetReconstructed(point:u32,reconstructed:bool){if point<pointPool.capacity{let at=pointPool.capacity*${words}u+point;pointPoolStore(at,(pointPoolLoad(at)&0xfffffffdu)|select(0u,2u,reconstructed));}}
    // Every unused slot has a zero mark (including after reset and growth).
    // The live mark proves allocation without contending on the global high-water atomic.
    fn pointPoolReferenced(point:u32)->bool{return point<pointPool.capacity&&(pointPoolLoad(pointPool.capacity*${words}u+point)&1u)!=0u;}
    // Only a cell's owner may release its record. A pass boundary separates
    // these pushes from allocation, so publishing the stack head first is safe.
    fn pointPoolRelease(point:u32){
      pointPoolUnmark(point);pointPoolStore(point*${words}u+8u,0u);
      let slot=atomicAdd(&pointPool.freeCount,1u);pointPoolStore(pointPool.capacity*${words + 1}u+slot,point);
    }
    fn pointPoolAllocate()->u32{
      var count=atomicLoad(&pointPool.freeCount);
      loop{if count==0u{break;}let claim=atomicCompareExchangeWeak(&pointPool.freeCount,count,count-1u);
        if claim.exchanged{let point=pointPoolLoad(pointPool.capacity*${words + 1}u+count-1u);pointPoolStore(pointPool.capacity*${words}u+point,1u);return point;}count=claim.old_value;}
      let point=atomicAdd(&pointPool.highWater,1u);if point>=pointPool.capacity{atomicAdd(&pointPool.overflow,1u);return 0xffffffffu;}pointPoolStore(pointPool.capacity*${words}u+point,1u);return point;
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
      if index<reservation.y{point=pointPoolLoad(pointPool.capacity*${words + 1}u+reservation.x+reservation.y-1u-index);}
      if point>=pointPool.capacity{atomicAdd(&pointPool.overflow,1u);return 0xffffffffu;}
      pointPoolStore(pointPool.capacity*${words}u+point,1u);return point;
    }
    var<workgroup> reclaimCount:atomic<u32>;
    var<workgroup> reclaimBase:u32;
    var<workgroup> reclaimBound:u32;
    @compute @workgroup_size(256) fn pointPoolReclaim(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_id) local:vec3u){
      if local.x==0u{atomicStore(&reclaimCount,0u);reclaimBound=min(pointPool.capacity,atomicLoad(&pointPool.highWater));}
      workgroupBarrier();
      let point=id.x+id.y*65535u*256u;var index=0xffffffffu;
      if point<reclaimBound&&(pointPoolLoad(pointPool.capacity*${words}u+point)&1u)==0u{
        pointPoolStore(point*${words}u+8u,0u);
        pointPoolStore(pointPool.capacity*${words}u+point,0u);
        index=atomicAdd(&reclaimCount,1u);
      }
      workgroupBarrier();
      if local.x==0u{let count=atomicLoad(&reclaimCount);reclaimBase=0u;if count!=0u{reclaimBase=atomicAdd(&pointPool.freeCount,count);}}
      workgroupBarrier();
      if index!=0xffffffffu{pointPoolStore(pointPool.capacity*${words + 1}u+reclaimBase+index,point);}
    }
  `;
}
export function createPointPool(
  gpu: GPUContext,
  options: () => number | undefined,
  paging: {
    pageBytes?: number;
    initialCapacity?: number;
    generation?: () => number;
    maxBytes?: () => number;
    reservePageBinding?: () => boolean;
    splitOptical?: boolean;
  } = {}
) {
  const configured = createMemo(() => ({
    words: options(),
    generation: paging.generation?.() ?? 0,
    maxBytes: paging.maxBytes?.() ?? Infinity,
    reservePageBinding: paging.reservePageBinding?.() ?? true,
    splitOptical: testSplitOptical ?? paging.splitOptical ?? false,
  }));
  let previousGeneration = -1;
  return createMemo((previous: ReturnType<typeof make> | undefined) => {
    const { words, maxBytes, reservePageBinding, splitOptical } = configured();
    const split = !!(
      splitOptical &&
      reservePageBinding &&
      gpu.device.limits.maxStorageBuffersPerShaderStage >= 16 &&
      words !== undefined &&
      sparseRecordFields(words).optical
    );
    if (
      previous?.words === words &&
      previousGeneration === configured().generation &&
      previous?.maxBytes === maxBytes &&
      previous?.reservePageBinding === reservePageBinding &&
      previous?.splitOptical === split
    )
      return previous;
    previousGeneration = configured().generation;
    previous?.dispose();
    return words === undefined
      ? undefined
      : make(words, maxBytes, reservePageBinding, split);
  });
  function make(
    words: number,
    maxBytes: number,
    reservePageBinding: boolean,
    splitOptical: boolean
  ) {
    if (splitOptical) {
      const fields = sparseRecordFields(words);
      return createSplitPointPool(gpu, {
        words,
        maxBytes,
        reservePageBinding,
        opticalOffset: fields.optical,
        opticalWords: fields.gradient - fields.optical,
        initialCapacity: paging.initialCapacity ?? 4096,
        pageLimit: Math.min(
          paging.pageBytes ?? testPageBytes ?? Infinity,
          gpu.device.limits.maxBufferSize,
          gpu.device.limits.maxStorageBufferBindingSize
        ),
        source: (readOnly, coldMayOverflow) =>
          pointPoolWGSL(
            words,
            undefined,
            {
              opticalOffset: fields.optical,
              opticalWords: fields.gradient - fields.optical,
              overflow: coldMayOverflow,
            },
            readOnly
          ),
      });
    }
    let page: GPUBuffer | undefined, pageWords: number | undefined;
    const pageLimit = Math.min(
      paging.pageBytes ?? testPageBytes ?? Infinity,
      maxBytes,
      gpu.device.limits.maxBufferSize,
      gpu.device.limits.maxStorageBufferBindingSize
    );
    // Keep the shader ABI fixed across the first page transition. The second
    // binding starts as four words, not a reservation of another large arena.
    // Low-binding-limit devices retain the existing single-page fallback.
    const pagePlaceholder =
      reservePageBinding &&
      maxBytes > pageLimit &&
      gpu.device.limits.maxStorageBuffersPerShaderStage >= 16
        ? gpu.tagResource(
            gpu.device.createBuffer({
              label: 'Stable cache page binding placeholder',
              size: 16,
              usage: GPUBufferUsage.STORAGE,
            }),
            'history'
          )
        : undefined;
    let capacity = Math.min(
      paging.initialCapacity ?? 4096,
      pointPoolGrowth(words, 0, 0, undefined, pageLimit).maximum
    );
    const [revision, setRevision] = createSignal(0);
    let growthLimit = Infinity;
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
    const [main, setBuffer] = createSignal(allocate(capacity));
    const buffer = () => {
      revision();
      return main();
    };
    const buffers = () => {
      revision();
      return page ? [main(), page] : [main()];
    };
    const shader = (x: PipelineBuilder, readOnly = false) =>
      pointPoolWGSL(
        words,
        pagePlaceholder ? 0 : pageWords,
        undefined,
        readOnly
      ) +
      x.bindVarBuffer(
        readOnly ? 'read-only-storage' : 'storage',
        'pointPool:PointPool',
        buffer()
      ) +
      (page || pagePlaceholder
        ? x.bindVarBuffer(
            readOnly ? 'read-only-storage' : 'storage',
            'pointPoolPage:PointPoolPage',
            page ?? pagePlaceholder!
          )
        : '');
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
      maxBytes,
      reservePageBinding,
      splitOptical: false,
      hotWords: words,
      opticalOffset: 0,
      opticalWords: 0,
      buffer,
      buffers,
      shader,
      get byteLength() {
        return buffers().reduce((n, b) => n + b.size, 0);
      },
      get logicalByteLength() {
        return result.byteLength;
      },
      get requiresPageFences() {
        return buffers().length > 1;
      },
      readRecords(first: number, count: number) {
        if (
          !Number.isSafeInteger(first) ||
          !Number.isSafeInteger(count) ||
          first < 0 ||
          count < 0 ||
          first + count > capacity
        )
          throw Error('Point record range is out of bounds.');
        return readPoolBytes(
          gpu.device,
          buffers(),
          16 + first * words * 4,
          count * words * 4
        );
      },
      readBytes(offset = 0, size = result.byteLength - offset) {
        return readPoolBytes(gpu.device, buffers(), offset, size);
      },
      clearBytes(encoder: GPUCommandEncoder, offset: number, size: number) {
        clearPoolBytes(encoder, buffers(), offset, size);
      },
      get capacity() {
        buffer();
        return capacity;
      },
      get atLimit() {
        buffer();
        if (capacity >= growthLimit) return true;
        const single = pointPoolGrowth(
          words,
          0,
          0,
          metadataFreshReservation,
          pageLimit
        );
        const firstBytes = page
          ? main().size
          : pointPoolGrowth(
              words,
              0,
              single.maximum,
              metadataFreshReservation,
              pageLimit
            ).bytes;
        const limit =
          !page && gpu.pointPoolPagingAvailable?.() === false
            ? pageLimit
            : Math.min(maxBytes, firstBytes + pageLimit);
        return (
          capacity >=
          pointPoolGrowth(words, 0, 0, metadataFreshReservation, limit).maximum
        );
      },
      get metadataFreshReservation() {
        buffer();
        return metadataFreshReservation;
      },
      get metadataByteOffset() {
        buffer();
        return metadataOffset(capacity);
      },
      get physicalMetadataByteOffset() {
        return metadataOffset(capacity);
      },
      /** Explicit freshSources enables frame-local plain metadata after the
       * legacy point/mark/free-stack layout. Its reservation grows monotonically.
       * Resize only between frames: scratch metadata is rebuilt rather than
       * copied, while retained points, marks and free handles remain intact. */
      async ensure(request: number, freshSources?: number, limit = Infinity) {
        growthLimit = Math.max(capacity, limit);
        request = Math.min(request, growthLimit);
        const traceGrowth =
          import.meta.env.DEV &&
          typeof location !== 'undefined' &&
          new URLSearchParams(location.search).has('gpu-stages');
        if (traceGrowth && request > capacity)
          console.log(
            '[pool] Requested growth',
            JSON.stringify({
              capacity,
              request,
              words,
              bytes: result.byteLength,
              paged: !!page,
            })
          );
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
        const local = pointPoolGrowth(words, 0, 0, freshReservation, pageLimit);
        // Exhaustion is normal: admission reuses victims rather than growing
        // beyond the configured residency budget. Do not promote a full pool
        // to a second binding when that budget already fits in the first one.
        if (
          page ||
          (pageLimit < maxBytes &&
            (request > local.maximum || capacity > local.maximum))
        ) {
          if (!page && gpu.pointPoolPagingAvailable?.() === false)
            throw Error(
              'Stable cache paging needs another storage-buffer binding; the previous cache is retained.'
            );
          if (!page && capacity < local.maximum) {
            await result.ensure(local.maximum, freshReservation, growthLimit);
          }
          const first = buffer(),
            old = page;
          const chunk = pageWords ?? (first.size - 16) / 4;
          const next = pointPoolGrowth(
            words,
            capacity,
            request,
            freshReservation,
            Math.min(
              maxBytes,
              first.size + pageLimit,
              allocationSize(growthLimit, freshReservation)
            )
          );
          if (
            next.capacity === capacity &&
            freshReservation === metadataFreshReservation
          )
            return;
          await gpu.device.queue.onSubmittedWorkDone();
          if (disposed)
            throw new DOMException('Point pool was disposed.', 'AbortError');
          let candidate: GPUBuffer | undefined, scratch: GPUBuffer | undefined;
          gpu.device.pushErrorScope('out-of-memory');
          gpu.device.pushErrorScope('validation');
          let failure: unknown;
          try {
            const size =
              allocationSize(next.capacity, freshReservation) - first.size;
            candidate =
              old && old.size >= size
                ? old
                : gpu.tagResource(
                    gpu.device.createBuffer({
                      label: 'Stable cache point pool page 2',
                      size,
                      usage:
                        GPUBufferUsage.STORAGE |
                        GPUBufferUsage.COPY_SRC |
                        GPUBufferUsage.COPY_DST,
                    }),
                    'history'
                  );
            scratch = gpu.device.createBuffer({
              label: 'Point pool metadata relocation',
              size: capacity * 8,
              usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
            });
          } catch (error) {
            failure = error;
          }
          const validation = await gpu.device.popErrorScope(),
            allocation = await gpu.device.popErrorScope();
          if (failure || validation || allocation || disposed) {
            if (candidate !== old) candidate?.destroy();
            scratch?.destroy();
            if (disposed)
              throw new DOMException('Point pool was disposed.', 'AbortError');
            throw Error(
              'Stable cache page allocation failed; previous cache retained. ' +
                String(failure ?? validation?.message ?? allocation?.message)
            );
          }
          try {
            if (traceGrowth)
              console.log(
                '[pool] Relocating paged metadata',
                JSON.stringify({
                  capacity,
                  next: next.capacity,
                  first: first.size,
                  second: candidate!.size,
                })
              );
            const encoder = gpu.device.createCommandEncoder();
            copyPoolBytes(
              encoder,
              buffers(),
              16 + capacity * words * 4,
              scratch!,
              0,
              capacity * 8
            );
            if (old && candidate !== old)
              encoder.copyBufferToBuffer(old, 0, candidate!, 0, old.size);
            const nextBuffers = [first, candidate!];
            clearPoolBytes(
              encoder,
              nextBuffers,
              16 + next.capacity * words * 4,
              allocationSize(next.capacity, freshReservation) -
                (16 + next.capacity * words * 4)
            );
            writePoolBytes(
              encoder,
              scratch!,
              0,
              nextBuffers,
              16 + next.capacity * words * 4,
              capacity * 4
            );
            writePoolBytes(
              encoder,
              scratch!,
              capacity * 4,
              nextBuffers,
              16 + next.capacity * (words + 1) * 4,
              capacity * 4
            );
            gpu.device.queue.submit([encoder.finish()]);
            await gpu.device.queue.onSubmittedWorkDone();
            if (traceGrowth) console.log('[pool] Paged relocation completed');
            if (disposed)
              throw new DOMException('Point pool was disposed.', 'AbortError');
            gpu.device.queue.writeBuffer(
              first,
              8,
              new Uint32Array([next.capacity, 0])
            );
            if (old && candidate !== old) old.destroy();
            page = candidate;
            pageWords = chunk;
            capacity = next.capacity;
            metadataFreshReservation = freshReservation;
            // The first allocation now contains a different slice of the
            // logical layout. Keep the Memory tab's per-page parts accurate.
            const sections = [
              { name: 'Allocator header', offset: 0, bytes: 16 },
              {
                name: 'Unique point records',
                offset: 16,
                bytes: capacity * words * 4,
                count: capacity,
                stride: words * 4,
              },
              {
                name: 'Reference marks and free slots',
                offset: 16 + capacity * words * 4,
                bytes: capacity * 8,
                count: capacity,
                stride: 8,
              },
              {
                name: 'Frame cache destinations and owner states',
                offset: metadataOffset(capacity),
                bytes:
                  allocationSize(capacity, freshReservation) -
                  metadataOffset(capacity),
              },
            ];
            let pageStart = 0;
            for (const physical of [first, page!]) {
              const parts = sections.flatMap((s) => {
                const start = Math.max(s.offset, pageStart),
                  end = Math.min(s.offset + s.bytes, pageStart + physical.size);
                return end > start
                  ? [
                      {
                        ...s,
                        offset: start - pageStart,
                        bytes: end - start,
                        ...(s.count !== undefined &&
                        (start !== s.offset || end !== s.offset + s.bytes)
                          ? { type: 'pool-wide record count' }
                          : {}),
                      },
                    ]
                  : [];
              });
              gpu.tagResource(physical, 'history', parts);
              pageStart += physical.size;
            }
            setRevision((n) => n + 1);
          } catch (error) {
            if (candidate !== old) candidate?.destroy();
            throw error;
          } finally {
            scratch?.destroy();
          }
          return;
        }
        const { capacity: count } = pointPoolGrowth(
          words,
          capacity,
          request,
          freshReservation,
          Math.min(pageLimit, allocationSize(growthLimit, freshReservation))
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
          clearPoolBytes(
            encoder,
            buffers(),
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
          buffers().forEach((b) => b.destroy());
          pagePlaceholder?.destroy();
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
