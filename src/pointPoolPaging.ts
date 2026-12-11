/** Logical pool bytes retain their original header/record/metadata ABI. Pages
 * are contiguous pieces, so handles never encode a physical buffer index. */
export function poolByteRanges(
  buffers: readonly GPUBuffer[],
  offset: number,
  size: number
) {
  const total = buffers.reduce((n, b) => n + b.size, 0);
  if (
    !Number.isSafeInteger(offset) ||
    !Number.isSafeInteger(size) ||
    offset < 0 ||
    size < 0 ||
    offset % 4 ||
    size % 4 ||
    offset + size > total
  )
    throw Error('Point pool byte range is out of bounds.');
  const result: { buffer: GPUBuffer; offset: number; size: number }[] = [];
  for (const buffer of buffers) {
    if (offset >= buffer.size) {
      offset -= buffer.size;
      continue;
    }
    const take = Math.min(size, buffer.size - offset);
    if (take) result.push({ buffer, offset, size: take });
    size -= take;
    offset = 0;
    if (!size) break;
  }
  return result;
}
export function copyPoolBytes(
  encoder: GPUCommandEncoder,
  from: readonly GPUBuffer[],
  offset: number,
  to: GPUBuffer,
  toOffset: number,
  size: number
) {
  for (const range of poolByteRanges(from, offset, size)) {
    encoder.copyBufferToBuffer(
      range.buffer,
      range.offset,
      to,
      toOffset,
      range.size
    );
    toOffset += range.size;
  }
}
export function writePoolBytes(
  encoder: GPUCommandEncoder,
  from: GPUBuffer,
  offset: number,
  to: readonly GPUBuffer[],
  toOffset: number,
  size: number
) {
  for (const range of poolByteRanges(to, toOffset, size)) {
    encoder.copyBufferToBuffer(
      from,
      offset,
      range.buffer,
      range.offset,
      range.size
    );
    offset += range.size;
  }
}
export function clearPoolBytes(
  encoder: GPUCommandEncoder,
  buffers: readonly GPUBuffer[],
  offset: number,
  size: number
) {
  for (const r of poolByteRanges(buffers, offset, size))
    encoder.clearBuffer(r.buffer, r.offset, r.size);
}
export async function readPoolBytes(
  device: GPUDevice,
  buffers: readonly GPUBuffer[],
  offset: number,
  size: number
) {
  const result = new Uint8Array(size);
  let position = 0;
  for (const range of poolByteRanges(buffers, offset, size)) {
    for (let at = 0; at < range.size; at += 16 * 1048576) {
      const bytes = Math.min(16 * 1048576, range.size - at);
      const read = device.createBuffer({
        size: bytes,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      try {
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(
          range.buffer,
          range.offset + at,
          read,
          0,
          bytes
        );
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        result.set(new Uint8Array(read.getMappedRange()), position);
        position += bytes;
        read.unmap();
      } finally {
        read.destroy();
      }
    }
  }
  return result.buffer;
}
export function pointPoolAccessWGSL(pageWords?: number) {
  return pageWords === undefined
    ? /*wgsl*/ `
  fn pointPoolLoad(index:u32)->u32{return pointPool.values[index];}
  fn pointPoolStore(index:u32,value:u32){pointPool.values[index]=value;}
`
    : /*wgsl*/ `
  struct PointPoolPage{values:array<u32>}
  fn pointPoolLoad(index:u32)->u32{let split=${pageWords === 0 ? 'arrayLength(&pointPool.values)' : `${pageWords}u`};if index<split{return pointPool.values[index];}return pointPoolPage.values[index-split];}
  fn pointPoolStore(index:u32,value:u32){let split=${pageWords === 0 ? 'arrayLength(&pointPool.values)' : `${pageWords}u`};if index<split{pointPool.values[index]=value;}else{pointPoolPage.values[index-split]=value;}}
`;
}
