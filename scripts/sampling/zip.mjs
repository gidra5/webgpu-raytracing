import { inflateRawSync } from 'node:zlib';

/** Read selected files without extracting an archive onto the filesystem. */
export function readZip(data) {
  if (data.length < 22) throw Error('Invalid ZIP directory');
  let end = data.length - 22;
  while (
    end >= Math.max(0, data.length - 65558) &&
    data.readUInt32LE(end) !== 0x06054b50
  )
    end--;
  if (end < 0 || data.readUInt32LE(end) !== 0x06054b50)
    throw Error('Invalid ZIP directory');
  const entries = new Map();
  let offset = data.readUInt32LE(end + 16);
  const count = data.readUInt16LE(end + 10);
  for (let index = 0; index < count; index++) {
    if (offset + 46 > end || data.readUInt32LE(offset) !== 0x02014b50)
      throw Error('Invalid ZIP entry directory');
    const length = data.readUInt16LE(offset + 28),
      extra = data.readUInt16LE(offset + 30),
      comment = data.readUInt16LE(offset + 32);
    const name = data.subarray(offset + 46, offset + 46 + length).toString();
    entries.set(name, {
      method: data.readUInt16LE(offset + 10),
      compressed: data.readUInt32LE(offset + 20),
      size: data.readUInt32LE(offset + 24),
      local: data.readUInt32LE(offset + 42),
    });
    offset += 46 + length + extra + comment;
  }
  return {
    names: [...entries.keys()],
    read(name) {
      const entry = entries.get(name);
      if (!entry) throw Error('Missing ZIP entry: ' + name);
      if (
        entry.local + 30 > data.length ||
        data.readUInt32LE(entry.local) !== 0x04034b50
      )
        throw Error('Invalid ZIP local header');
      const start =
        entry.local +
        30 +
        data.readUInt16LE(entry.local + 26) +
        data.readUInt16LE(entry.local + 28);
      if (start + entry.compressed > data.length)
        throw Error('Truncated ZIP entry: ' + name);
      const packed = data.subarray(start, start + entry.compressed);
      const result =
        entry.method === 0
          ? packed
          : entry.method === 8
            ? inflateRawSync(packed)
            : undefined;
      if (!result || result.length !== entry.size)
        throw Error('Unsupported or invalid ZIP entry: ' + name);
      return result;
    },
  };
}
