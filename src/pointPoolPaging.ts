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

export function splitPointPoolLayout(
  words: number,
  opticalOffset: number,
  opticalWords: number,
  capacity: number,
  freshSources: number | undefined,
  pageLimit: number
) {
  if (
    ![words, opticalOffset, opticalWords, capacity].every(
      Number.isSafeInteger
    ) ||
    capacity < 0 ||
    opticalOffset < 0 ||
    opticalWords <= 0 ||
    opticalOffset + opticalWords > words ||
    pageLimit < 16
  )
    throw Error('Invalid split point pool layout.');
  const hotWords = words - opticalWords;
  const metadataWords =
    freshSources === undefined ? 0 : 2 * (1 + capacity + freshSources);
  const opticalResidentWords = Math.min(
    capacity * opticalWords,
    Math.floor((pageLimit - 16) / 4)
  );
  const hotOverflowBaseWords = capacity * (hotWords + 2) + metadataWords;
  const overflowWords = capacity * opticalWords - opticalResidentWords;
  const hotBytes = 16 + (hotOverflowBaseWords + overflowWords) * 4;
  const opticalBytes = 16 + opticalResidentWords * 4;
  const logicalBytes = 16 + capacity * (words + 2) * 4 + metadataWords * 4;
  if (hotBytes > pageLimit || opticalBytes > pageLimit)
    throw Error('Split point pool exceeds a physical buffer limit.');
  return {
    words,
    opticalOffset,
    opticalWords,
    capacity,
    freshSources,
    hotWords,
    metadataWords,
    opticalResidentWords,
    hotOverflowBaseWords,
    overflowWords,
    hotBytes,
    opticalBytes,
    logicalBytes,
    bytes: hotBytes + opticalBytes,
  };
}

export type SplitPointPoolLayout = ReturnType<typeof splitPointPoolLayout>;
export type SplitPointPoolRange = {
  buffer: 'hot' | 'optical';
  offset: number;
  size: number;
};
/** Logical bytes retain the old interleaved ABI. Physical ranges include headers. */
export function splitPointPoolByteRanges(
  layout: SplitPointPoolLayout,
  offset: number,
  size: number
) {
  if (
    !Number.isSafeInteger(offset) ||
    !Number.isSafeInteger(size) ||
    offset < 0 ||
    size < 0 ||
    offset % 4 ||
    size % 4 ||
    offset + size > layout.logicalBytes
  )
    throw Error('Split point pool byte range is out of bounds.');
  const result: SplitPointPoolRange[] = [];
  const add = (
    buffer: SplitPointPoolRange['buffer'],
    at: number,
    count: number
  ) => {
    const previous = result.at(-1);
    if (previous?.buffer === buffer && previous.offset + previous.size === at)
      previous.size += count;
    else result.push({ buffer, offset: at, size: count });
  };
  const payloadEnd = 16 + layout.capacity * layout.words * 4;
  while (size) {
    let buffer: SplitPointPoolRange['buffer'] = 'hot',
      at = offset,
      take: number;
    if (offset < 16) take = Math.min(size, 16 - offset);
    else if (offset >= payloadEnd) {
      at = 16 + layout.capacity * layout.hotWords * 4 + offset - payloadEnd;
      take = size;
    } else {
      const word = (offset - 16) / 4,
        point = Math.floor(word / layout.words),
        field = word % layout.words;
      if (field < layout.opticalOffset) {
        at = 16 + (point * layout.hotWords + field) * 4;
        take = Math.min(size, (layout.opticalOffset - field) * 4);
      } else if (field >= layout.opticalOffset + layout.opticalWords) {
        at = 16 + (point * layout.hotWords + field - layout.opticalWords) * 4;
        take = Math.min(size, (layout.words - field) * 4);
      } else {
        const cold = point * layout.opticalWords + field - layout.opticalOffset;
        const inOptical = cold < layout.opticalResidentWords;
        buffer = inOptical ? 'optical' : 'hot';
        at =
          16 +
          (inOptical
            ? cold
            : layout.hotOverflowBaseWords +
              cold -
              layout.opticalResidentWords) *
            4;
        take = Math.min(
          size,
          (layout.opticalOffset + layout.opticalWords - field) * 4,
          inOptical ? (layout.opticalResidentWords - cold) * 4 : Infinity
        );
      }
    }
    add(buffer, at, take);
    offset += take;
    size -= take;
  }
  return result;
}

/** Two physical bindings, with cold overflow after hot metadata when necessary. */
export function splitPointPoolAccessWGSL(
  words: number,
  opticalOffset: number,
  opticalWords: number,
  overflow = true
) {
  const hotWords = words - opticalWords,
    tail = opticalOffset + opticalWords;
  return /*wgsl*/ `
  struct PointPoolOptical{hotOverflowBase:u32,residentWords:u32,padding:vec2u,values:array<u32>}
  fn pointPoolRecordWord(point:u32,field:u32)->u32{
    if field<${opticalOffset}u{return pointPool.values[point*${hotWords}u+field];}
    if field>=${tail}u{return pointPool.values[point*${hotWords}u+field-${opticalWords}u];}
    let cold=point*${opticalWords}u+field-${opticalOffset}u;
    ${
      overflow
        ? `if cold<pointPoolOptical.residentWords{return pointPoolOptical.values[cold];}
    return pointPool.values[pointPoolOptical.hotOverflowBase+cold-pointPoolOptical.residentWords];`
        : 'return pointPoolOptical.values[cold];'
    }
  }
  fn pointPoolRecordStore(point:u32,field:u32,value:u32){
    if field<${opticalOffset}u{pointPool.values[point*${hotWords}u+field]=value;return;}
    if field>=${tail}u{pointPool.values[point*${hotWords}u+field-${opticalWords}u]=value;return;}
    let cold=point*${opticalWords}u+field-${opticalOffset}u;
    ${
      overflow
        ? `if cold<pointPoolOptical.residentWords{pointPoolOptical.values[cold]=value;}
    else{pointPool.values[pointPoolOptical.hotOverflowBase+cold-pointPoolOptical.residentWords]=value;}`
        : 'pointPoolOptical.values[cold]=value;'
    }
  }
  fn pointPoolLoad(index:u32)->u32{
    if index<pointPool.capacity*${words}u{return pointPoolRecordWord(index/${words}u,index%${words}u);}
    return pointPool.values[index-pointPool.capacity*${opticalWords}u];
  }
  fn pointPoolStore(index:u32,value:u32){
    if index<pointPool.capacity*${words}u{pointPoolRecordStore(index/${words}u,index%${words}u,value);}
    else{pointPool.values[index-pointPool.capacity*${opticalWords}u]=value;}
  }
  fn pointPoolReadRecord(point:u32,count:u32)->array<u32,${words}>{
    var record:array<u32,${words}>;let n=min(count,${words}u);let hot=point*${hotWords}u;
    for(var k=0u;k<min(n,${opticalOffset}u);k++){record[k]=pointPool.values[hot+k];}
    if n>${opticalOffset}u{
      let base=point*${opticalWords}u;let take=min(n-${opticalOffset}u,${opticalWords}u);
      ${
        overflow
          ? `if base+take<=pointPoolOptical.residentWords{for(var k=0u;k<take;k++){record[${opticalOffset}u+k]=pointPoolOptical.values[base+k];}}
      else if base>=pointPoolOptical.residentWords{let at=pointPoolOptical.hotOverflowBase+base-pointPoolOptical.residentWords;for(var k=0u;k<take;k++){record[${opticalOffset}u+k]=pointPool.values[at+k];}}
      else{for(var k=0u;k<take;k++){record[${opticalOffset}u+k]=pointPoolRecordWord(point,${opticalOffset}u+k);}}`
          : `for(var k=0u;k<take;k++){record[${opticalOffset}u+k]=pointPoolOptical.values[base+k];}`
      }
    }
    for(var k=${tail}u;k<n;k++){record[k]=pointPool.values[hot+k-${opticalWords}u];}return record;
  }
  fn pointPoolWrite(point:u32,record:array<u32,${words}>){
    let hot=point*${hotWords}u;for(var k=0u;k<${opticalOffset}u;k++){pointPool.values[hot+k]=record[k];}
    let base=point*${opticalWords}u;
    ${
      overflow
        ? `if base+${opticalWords}u<=pointPoolOptical.residentWords{for(var k=0u;k<${opticalWords}u;k++){pointPoolOptical.values[base+k]=record[${opticalOffset}u+k];}}
    else if base>=pointPoolOptical.residentWords{let at=pointPoolOptical.hotOverflowBase+base-pointPoolOptical.residentWords;for(var k=0u;k<${opticalWords}u;k++){pointPool.values[at+k]=record[${opticalOffset}u+k];}}
    else{for(var k=0u;k<${opticalWords}u;k++){pointPoolRecordStore(point,${opticalOffset}u+k,record[${opticalOffset}u+k]);}}`
        : `for(var k=0u;k<${opticalWords}u;k++){pointPoolOptical.values[base+k]=record[${opticalOffset}u+k];}`
    }
    for(var k=${tail}u;k<${words}u;k++){pointPool.values[hot+k-${opticalWords}u]=record[k];}pointPoolInvalidateClassification(point);
  }
  `;
}
