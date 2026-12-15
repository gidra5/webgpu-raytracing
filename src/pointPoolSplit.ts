import { createSignal, onCleanup } from 'solid-js';
import type { GPUContext, PipelineBuilder } from './gpu';
import { pointPoolGrowth } from './pointPool';
import {
  readPoolBytes,
  splitPointPoolLayout,
  splitPointPoolByteRanges,
  type SplitPointPoolLayout,
} from './pointPoolPaging';

class SplitPoolOutOfMemory extends Error {}

type Options = {
  words: number;
  opticalOffset: number;
  opticalWords: number;
  maxBytes: number;
  pageLimit: number;
  initialCapacity: number;
  reservePageBinding: boolean;
  source(readOnly: boolean, coldMayOverflow: boolean): string;
};

/** Dense stable IDs share a compact hot record and a separate optical record. */
export function createSplitPointPool(gpu: GPUContext, options: Options) {
  const {
    words,
    opticalOffset,
    opticalWords,
    maxBytes,
    pageLimit,
    reservePageBinding,
  } = options;
  const hotWords = words - opticalWords,
    budget = Math.min(maxBytes, pageLimit * 2);
  function maximum(fresh: number | undefined) {
    const total = pointPoolGrowth(words, 0, 0, fresh, budget - 16).maximum;
    const fixed = 16 + (fresh === undefined ? 0 : 8 * (1 + fresh));
    const hot = Math.max(
      0,
      Math.floor(
        (pageLimit - fixed) /
          (4 * (hotWords + 2 + Number(fresh !== undefined) * 2))
      )
    );
    return Math.min(total, hot);
  }
  // Metadata can only reduce this capacity. This factory-wide proof keeps
  // direct cold addressing stable across growth, without a routing branch.
  const coldMayOverflow =
    maximum(undefined) * opticalWords * 4 > pageLimit - 16;
  const layout = (capacity: number, fresh: number | undefined) =>
    splitPointPoolLayout(
      words,
      opticalOffset,
      opticalWords,
      capacity,
      fresh,
      pageLimit
    );
  function allocate(spec: SplitPointPoolLayout) {
    const usage =
      GPUBufferUsage.STORAGE |
      GPUBufferUsage.COPY_SRC |
      GPUBufferUsage.COPY_DST;
    let hot: GPUBuffer | undefined, optical: GPUBuffer | undefined;
    try {
      hot = gpu.tagResource(
        gpu.device.createBuffer({
          label: 'Stable cache point pool',
          size: spec.hotBytes,
          usage,
        }),
        'history',
        [
          { name: 'Allocator header', offset: 0, bytes: 16 },
          {
            name: 'Unique hot point records',
            offset: 16,
            bytes: spec.capacity * hotWords * 4,
            count: spec.capacity,
            stride: hotWords * 4,
          },
          {
            name: 'Reference marks and free slots',
            offset: 16 + spec.capacity * hotWords * 4,
            bytes: spec.capacity * 8,
            count: spec.capacity,
            stride: 8,
          },
          ...(spec.metadataWords
            ? [
                {
                  name: 'Frame cache destinations and owner states',
                  offset: 16 + spec.capacity * (hotWords + 2) * 4,
                  bytes: spec.metadataWords * 4,
                },
              ]
            : []),
          ...(spec.overflowWords
            ? [
                {
                  name: 'Optical record overflow',
                  offset: 16 + spec.hotOverflowBaseWords * 4,
                  bytes: spec.overflowWords * 4,
                  count: spec.capacity,
                  stride: opticalWords * 4,
                  type: 'pool-wide record count',
                },
              ]
            : []),
        ]
      );
      optical = gpu.tagResource(
        gpu.device.createBuffer({
          label: 'Stable cache optical pool',
          size: spec.opticalBytes,
          usage,
        }),
        'history',
        [
          { name: 'Optical routing header', offset: 0, bytes: 16 },
          {
            name: 'Dense optical records',
            offset: 16,
            bytes: spec.opticalResidentWords * 4,
            count: spec.capacity,
            stride: opticalWords * 4,
            ...(spec.overflowWords ? { type: 'pool-wide record count' } : {}),
          },
        ]
      );
      gpu.device.queue.writeBuffer(hot, 8, new Uint32Array([spec.capacity, 0]));
      gpu.device.queue.writeBuffer(
        optical,
        0,
        new Uint32Array([
          spec.hotOverflowBaseWords,
          spec.opticalResidentWords,
          hotWords,
          0,
        ])
      );
      return { layout: spec, hot, optical };
    } catch (error) {
      hot?.destroy();
      optical?.destroy();
      throw error;
    }
  }
  const [state, setState] = createSignal(
    allocate(
      layout(
        Math.min(
          options.initialCapacity,
          maximum(undefined),
          // Frame destinations are reserved by the first ensure(). Keep the
          // unused startup pool below one page and half the combined budget,
          // so a tiny device/test limit is not filled before metadata exists.
          pointPoolGrowth(
            words,
            0,
            0,
            undefined,
            Math.min(pageLimit, budget / 2) - 16
          ).maximum
        ),
        undefined
      )
    )
  );
  let disposed = false;
  const buffer = () => state().hot,
    buffers = () => [state().hot, state().optical];
  const shader = (x: PipelineBuilder, readOnly = false) =>
    options.source(readOnly, coldMayOverflow) +
    x.bindVarBuffer(
      readOnly ? 'read-only-storage' : 'storage',
      'pointPool:PointPool',
      state().hot
    ) +
    x.bindVarBuffer(
      readOnly ? 'read-only-storage' : 'storage',
      'pointPoolOptical:PointPoolOptical',
      state().optical
    );
  function coldRanges(
    spec: SplitPointPoolLayout,
    hot: GPUBuffer,
    optical: GPUBuffer,
    offset: number,
    size: number
  ) {
    const ranges: { buffer: GPUBuffer; offset: number; size: number }[] = [];
    const resident = spec.opticalResidentWords * 4;
    if (offset < resident && size) {
      const take = Math.min(size, resident - offset);
      ranges.push({ buffer: optical, offset: 16 + offset, size: take });
      offset += take;
      size -= take;
    }
    if (size)
      ranges.push({
        buffer: hot,
        offset: 16 + spec.hotOverflowBaseWords * 4 + offset - resident,
        size,
      });
    return ranges;
  }
  async function readRecordsFrom(
    current: ReturnType<typeof state>,
    first: number,
    count: number
  ) {
    const spec = current.layout;
    if (
      !Number.isSafeInteger(first) ||
      !Number.isSafeInteger(count) ||
      first < 0 ||
      count < 0 ||
      first + count > spec.capacity
    )
      throw Error('Point record range is out of bounds.');
    const hot = new Uint32Array(
      await readPoolBytes(
        gpu.device,
        [current.hot],
        16 + first * hotWords * 4,
        count * hotWords * 4
      )
    );
    const cold = new Uint32Array(count * opticalWords);
    let cursor = 0;
    for (const range of coldRanges(
      spec,
      current.hot,
      current.optical,
      first * opticalWords * 4,
      count * opticalWords * 4
    )) {
      const data = new Uint32Array(
        await readPoolBytes(
          gpu.device,
          [range.buffer],
          range.offset,
          range.size
        )
      );
      cold.set(data, cursor);
      cursor += data.length;
    }
    const result = new Uint32Array(count * words);
    for (let p = 0; p < count; p++) {
      result.set(
        hot.subarray(p * hotWords, p * hotWords + opticalOffset),
        p * words
      );
      result.set(
        cold.subarray(p * opticalWords, (p + 1) * opticalWords),
        p * words + opticalOffset
      );
      result.set(
        hot.subarray(p * hotWords + opticalOffset, (p + 1) * hotWords),
        p * words + opticalOffset + opticalWords
      );
    }
    return result.buffer;
  }
  async function readBytes(
    offset = 0,
    size = state().layout.logicalBytes - offset
  ) {
    const current = state(),
      spec = current.layout;
    if (
      !Number.isSafeInteger(offset) ||
      !Number.isSafeInteger(size) ||
      offset < 0 ||
      size < 0 ||
      offset % 4 ||
      size % 4 ||
      offset + size > spec.logicalBytes
    )
      throw Error('Point pool byte range is out of bounds.');
    const result = new Uint8Array(size),
      end = offset + size;
    const transfer = async (start: number, stop: number, physical: number) => {
      if (stop > start)
        result.set(
          new Uint8Array(
            await readPoolBytes(
              gpu.device,
              [current.hot],
              physical,
              stop - start
            )
          ),
          start - offset
        );
    };
    await transfer(offset, Math.min(end, 16), offset);
    const payloadEnd = 16 + spec.capacity * words * 4;
    const start = Math.max(offset, 16),
      stop = Math.min(end, payloadEnd);
    if (stop > start) {
      const first = Math.floor((start - 16) / (words * 4)),
        last = Math.ceil((stop - 16) / (words * 4));
      const records = new Uint8Array(
        await readRecordsFrom(current, first, last - first)
      );
      result.set(
        records.subarray(
          start - 16 - first * words * 4,
          stop - 16 - first * words * 4
        ),
        start - offset
      );
    }
    const tail = Math.max(offset, payloadEnd);
    await transfer(
      tail,
      end,
      16 + spec.capacity * hotWords * 4 + tail - payloadEnd
    );
    return result.buffer;
  }
  function clearBytes(
    encoder: GPUCommandEncoder,
    offset: number,
    size: number
  ) {
    const current = state(),
      spec = current.layout;
    if (
      !Number.isSafeInteger(offset) ||
      !Number.isSafeInteger(size) ||
      offset < 0 ||
      size < 0 ||
      offset % 4 ||
      size % 4 ||
      offset + size > spec.logicalBytes
    )
      throw Error('Point pool byte range is out of bounds.');
    const clearRanges = (start: number, bytes: number) => {
      for (const range of splitPointPoolByteRanges(spec, start, bytes))
        encoder.clearBuffer(
          range.buffer === 'hot' ? current.hot : current.optical,
          range.offset,
          range.size
        );
    };
    const end = offset + size,
      payloadEnd = 16 + spec.capacity * words * 4;
    if (offset < 16) clearRanges(offset, Math.min(end, 16) - offset);
    let start = Math.max(offset, 16),
      stop = Math.min(end, payloadEnd);
    if (stop > start) {
      const stride = words * 4;
      if ((start - 16) % stride) {
        const bytes = Math.min(stop - start, stride - ((start - 16) % stride));
        clearRanges(start, bytes);
        start += bytes;
      }
      const count = Math.floor((stop - start) / stride);
      if (count) {
        const first = (start - 16) / stride;
        encoder.clearBuffer(
          current.hot,
          16 + first * hotWords * 4,
          count * hotWords * 4
        );
        for (const range of coldRanges(
          spec,
          current.hot,
          current.optical,
          first * opticalWords * 4,
          count * opticalWords * 4
        ))
          encoder.clearBuffer(range.buffer, range.offset, range.size);
        start += count * stride;
      }
      if (stop > start) clearRanges(start, stop - start);
    }
    if (end > payloadEnd)
      clearRanges(
        Math.max(offset, payloadEnd),
        end - Math.max(offset, payloadEnd)
      );
  }
  function dispatch(encoder: GPUCommandEncoder, entryPoint: string) {
    const job = gpu.computePipeline({ shader, entryPoint });
    gpu.computePass(encoder, { label: entryPoint }, (pass) => {
      pass.setPipeline(job.pipeline);
      job.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      const groups = Math.ceil(state().layout.capacity / 256);
      pass.dispatchWorkgroups(
        Math.min(groups, 65535),
        Math.ceil(groups / 65535)
      );
    });
  }
  const result = {
    words,
    maxBytes,
    reservePageBinding,
    splitOptical: true,
    hotWords,
    opticalOffset,
    opticalWords,
    buffer,
    buffers,
    shader,
    get byteLength() {
      return state().layout.bytes;
    },
    get logicalByteLength() {
      return state().layout.logicalBytes;
    },
    get requiresPageFences() {
      return state().layout.overflowWords > 0;
    },
    get capacity() {
      return state().layout.capacity;
    },
    get atLimit() {
      return state().layout.capacity >= maximum(state().layout.freshSources);
    },
    get metadataFreshReservation() {
      return state().layout.freshSources;
    },
    get metadataByteOffset() {
      return 16 + state().layout.capacity * (words + 2) * 4;
    },
    get physicalMetadataByteOffset() {
      return 16 + state().layout.capacity * (hotWords + 2) * 4;
    },
    readBytes,
    clearBytes,
    readRecords(first: number, count: number) {
      return readRecordsFrom(state(), first, count);
    },
    async ensure(
      request: number,
      freshSources?: number,
      startup?: { points: number; fresh: number }
    ): Promise<void> {
      if (disposed)
        throw new DOMException('Point pool was disposed.', 'AbortError');
      const old = state(),
        previous = old.layout;
      if (
        startup &&
        previous.freshSources === undefined &&
        startup.points > request &&
        maximum(startup.fresh) >= request
      ) {
        try {
          await result.ensure(startup.points, startup.fresh);
          return;
        } catch (error) {
          // Only a rejected speculative allocation is safe to retry. Never
          // retry a failed copy, validation error, disposal or device loss.
          if (!(error instanceof SplitPoolOutOfMemory) || gpu.lostReason)
            throw error;
        }
      }
      const fresh =
        freshSources === undefined
          ? previous.freshSources
          : Math.max(previous.freshSources ?? 0, freshSources);
      const limit = maximum(fresh);
      if (limit < previous.capacity)
        throw Error(
          'Stable split point pool frame metadata exceeds its residency budget; the previous cache is retained.'
        );
      const growth = pointPoolGrowth(
        words,
        previous.capacity,
        request,
        fresh,
        budget - 16
      );
      const count = Math.min(growth.capacity, limit);
      if (count === previous.capacity && fresh === previous.freshSources)
        return;
      await gpu.device.queue.onSubmittedWorkDone();
      if (disposed)
        throw new DOMException('Point pool was disposed.', 'AbortError');
      gpu.device.pushErrorScope('out-of-memory');
      gpu.device.pushErrorScope('validation');
      let next: ReturnType<typeof allocate> | undefined, failure: unknown;
      try {
        next = allocate(layout(count, fresh));
      } catch (error) {
        failure = error;
      }
      const validation = await gpu.device.popErrorScope(),
        allocation = await gpu.device.popErrorScope();
      if (failure || validation || allocation || disposed) {
        next?.hot.destroy();
        next?.optical.destroy();
        if (disposed)
          throw new DOMException('Point pool was disposed.', 'AbortError');
        if (allocation && !validation && !failure)
          throw new SplitPoolOutOfMemory(
            'Stable split point pool growth failed; the previous cache is retained. ' +
              allocation.message
          );
        throw Error(
          'Stable split point pool growth failed; the previous cache is retained. ' +
            String(failure ?? validation?.message ?? allocation?.message)
        );
      }
      const candidate = next!,
        encoder = gpu.device.createCommandEncoder();
      encoder.copyBufferToBuffer(old.hot, 0, candidate.hot, 0, 8);
      if (previous.capacity) {
        encoder.copyBufferToBuffer(
          old.hot,
          16,
          candidate.hot,
          16,
          previous.capacity * hotWords * 4
        );
        encoder.copyBufferToBuffer(
          old.hot,
          16 + previous.capacity * hotWords * 4,
          candidate.hot,
          16 + count * hotWords * 4,
          previous.capacity * 4
        );
        encoder.copyBufferToBuffer(
          old.hot,
          16 + previous.capacity * (hotWords + 1) * 4,
          candidate.hot,
          16 + count * (hotWords + 1) * 4,
          previous.capacity * 4
        );
        const from = coldRanges(
          previous,
          old.hot,
          old.optical,
          0,
          previous.capacity * opticalWords * 4
        );
        const to = coldRanges(
          candidate.layout,
          candidate.hot,
          candidate.optical,
          0,
          previous.capacity * opticalWords * 4
        );
        let a = 0,
          b = 0,
          fromOffset = 0,
          toOffset = 0;
        while (a < from.length && b < to.length) {
          const bytes = Math.min(
            from[a].size - fromOffset,
            to[b].size - toOffset
          );
          encoder.copyBufferToBuffer(
            from[a].buffer,
            from[a].offset + fromOffset,
            to[b].buffer,
            to[b].offset + toOffset,
            bytes
          );
          fromOffset += bytes;
          toOffset += bytes;
          if (fromOffset === from[a].size) {
            a++;
            fromOffset = 0;
          }
          if (toOffset === to[b].size) {
            b++;
            toOffset = 0;
          }
        }
      }
      gpu.device.queue.submit([encoder.finish()]);
      try {
        await gpu.device.queue.onSubmittedWorkDone();
      } catch (error) {
        candidate.hot.destroy();
        candidate.optical.destroy();
        throw error;
      }
      if (disposed) {
        candidate.hot.destroy();
        candidate.optical.destroy();
        throw new DOMException('Point pool was disposed.', 'AbortError');
      }
      old.hot.destroy();
      old.optical.destroy();
      setState(candidate);
    },
    begin(encoder: GPUCommandEncoder, reset: boolean) {
      encoder.clearBuffer(state().hot, 12, 4);
      if (reset) {
        encoder.clearBuffer(state().hot, 0, 8);
        encoder.clearBuffer(
          state().hot,
          16 + state().layout.capacity * hotWords * 4,
          state().layout.capacity * 4
        );
      }
    },
    reclaim(encoder: GPUCommandEncoder) {
      encoder.clearBuffer(state().hot, 4, 4);
      dispatch(encoder, 'pointPoolReclaim');
    },
    dispose() {
      if (!disposed) {
        disposed = true;
        state().hot.destroy();
        state().optical.destroy();
      }
    },
  };
  onCleanup(result.dispose);
  return result;
}
