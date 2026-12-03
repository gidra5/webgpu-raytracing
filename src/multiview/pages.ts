/** Two bindings per pool keep storage below device limits without a linked layout.
 * A small second binding costs no meaningful payload when one page is sufficient.
 */
export type BufferPages = {
  buffers: GPUBuffer[];
  size: number;
  pageWords: number;
  allocatedBytes: number;
};
export function createBufferPages(
  words: number,
  limit: number,
  label: string,
  usage: number,
  create: (words: number, label: string, usage: number) => GPUBuffer
): BufferPages {
  const pageWords = Math.floor(limit / 4),
    size = Math.max(16, Math.ceil(words) * 4);
  if (size > pageWords * 8)
    throw Error(
      `${label} exceeds two device-sized pages. Reduce cache resolution or capacity.`
    );
  const first = create(Math.min(size / 4, pageWords), label + ' page 0', usage);
  const second = create(
    Math.max(4, size / 4 - pageWords),
    label + ' page 1',
    usage
  );
  return {
    buffers: [first, second],
    size,
    pageWords,
    allocatedBytes: first.size + second.size,
  };
}
export function pageRanges(pool: BufferPages, offset: number, bytes: number) {
  if (
    offset < 0 ||
    bytes < 0 ||
    offset + bytes > pool.size ||
    offset % 4 ||
    bytes % 4
  )
    throw Error('Invalid cache page range');
  const ranges: {
    buffer: GPUBuffer;
    offset: number;
    bytes: number;
    source: number;
  }[] = [];
  for (let source = 0; source < bytes; ) {
    const at = offset + source,
      page = Math.floor(at / (pool.pageWords * 4)),
      local = at % (pool.pageWords * 4),
      length = Math.min(bytes - source, pool.pageWords * 4 - local);
    ranges.push({
      buffer: pool.buffers[page],
      offset: local,
      bytes: length,
      source,
    });
    source += length;
  }
  return ranges;
}
export function writePages(
  queue: GPUQueue,
  pool: BufferPages,
  data: Uint32Array
) {
  for (const r of pageRanges(pool, 0, data.byteLength))
    queue.writeBuffer(
      r.buffer,
      r.offset,
      data.buffer,
      data.byteOffset + r.source,
      r.bytes
    );
}
export function clearPages(
  encoder: GPUCommandEncoder,
  pool: BufferPages,
  offset: number,
  bytes: number
) {
  for (const r of pageRanges(pool, offset, bytes))
    encoder.clearBuffer(r.buffer, r.offset, r.bytes);
}
