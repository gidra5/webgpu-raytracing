// Validate compressed PNG bytes without allocating a decoded image for each large asset.
const table = Uint32Array.from({ length: 256 }, (_, byte) => {
  let value = byte;
  for (let bit = 0; bit < 8; bit++)
    value = (value >>> 1) ^ (value & 1 ? 0xedb88320 : 0);
  return value >>> 0;
});

export function validatePNG(bytes, name, { dropInvalidICC = false } = {}) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let offset = 8;
  while (offset + 12 <= bytes.length) {
    const length = view.getUint32(offset);
    if (offset + length + 12 > bytes.length)
      throw new Error('Truncated PNG: ' + name);
    let crc = 0xffffffff;
    for (let i = offset + 4; i < offset + 8 + length; i++)
      crc = table[(crc ^ bytes[i]) & 255] ^ (crc >>> 8);
    if ((crc ^ 0xffffffff) >>> 0 !== view.getUint32(offset + 8 + length)) {
      // TauBench 1.1 contains two broken ancillary iCCP profiles. Remove only
      // that metadata, then revalidate the entire PNG including all IDATs.
      if (dropInvalidICC && view.getUint32(offset + 4) === 0x69434350) {
        const cleaned = new Uint8Array(bytes.length - length - 12);
        cleaned.set(bytes.subarray(0, offset));
        cleaned.set(bytes.subarray(offset + length + 12), offset);
        return validatePNG(cleaned, name);
      }
      throw new Error(
        'PNG checksum failed: ' + name + '. Recreate the converted asset.'
      );
    }
    const end =
      bytes[offset + 4] === 73 &&
      bytes[offset + 5] === 69 &&
      bytes[offset + 6] === 78 &&
      bytes[offset + 7] === 68;
    offset += length + 12;
    if (end && offset === bytes.length) return bytes;
  }
  throw new Error('PNG has no complete end marker: ' + name);
}
