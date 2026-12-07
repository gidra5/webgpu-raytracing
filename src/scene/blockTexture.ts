/** Prepared native block textures. Numeric tables are never block-compressed. */
export type BlockTextureFormat =
  | 'bc7-rgba-unorm'
  | 'bc6h-rgb-ufloat'
  | 'bc6h-rgb-float';
export type BlockTextureSource = {
  uri: string;
  sha256: string;
  width: number;
  height: number;
  format: BlockTextureFormat;
};
export function parseBlockDDS(bytes: Uint8Array) {
  if (bytes.byteLength < 148)
    throw Error('Truncated block-texture DDS header.');
  const d = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (
    d.getUint32(0, true) !== 0x20534444 ||
    d.getUint32(4, true) !== 124 ||
    d.getUint32(76, true) !== 32 ||
    d.getUint32(84, true) !== 0x30315844 ||
    d.getUint32(132, true) !== 3 ||
    d.getUint32(140, true) !== 1 ||
    d.getUint32(136, true) & 4
  )
    throw Error('Expected a single DX10 2D block-texture DDS.');
  const code = d.getUint32(128, true);
  const format: BlockTextureFormat =
    code === 98
      ? 'bc7-rgba-unorm'
      : code === 95
        ? 'bc6h-rgb-ufloat'
        : code === 96
          ? 'bc6h-rgb-float'
          : (() => {
              throw Error('Unsupported DDS block format: ' + code);
            })();
  const width = d.getUint32(16, true),
    height = d.getUint32(12, true),
    levels = Math.max(1, d.getUint32(28, true));
  if (
    !width ||
    !height ||
    width % 4 ||
    height % 4 ||
    levels > 1 + Math.floor(Math.log2(Math.max(width, height)))
  )
    throw Error('Invalid block-texture dimensions or mip count.');
  let offset = 148;
  const mips = Array.from({ length: levels }, (_, mip) => {
    const w = Math.max(1, width >> mip),
      h = Math.max(1, height >> mip),
      bytesPerRow = Math.ceil(w / 4) * 16,
      size = bytesPerRow * Math.ceil(h / 4);
    if (offset + size > bytes.byteLength)
      throw Error('Truncated DDS mip payload.');
    const data = bytes.subarray(offset, offset + size);
    offset += size;
    return { width: w, height: h, bytesPerRow, data };
  });
  if (offset !== bytes.byteLength) throw Error('Unexpected trailing DDS data.');
  return { format, width, height, mips };
}
export async function fetchVerifiedBytes(
  uri: string,
  sha256: string,
  signal?: AbortSignal
) {
  const response = await fetch(uri, { signal });
  if (!response.ok) throw Error('Cannot load prepared texture: ' + uri);
  const bytes = new Uint8Array(await response.arrayBuffer());
  const hash = Array.from(
    new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)),
    (b) => b.toString(16).padStart(2, '0')
  ).join('');
  signal?.throwIfAborted();
  if (hash !== sha256)
    throw Error('Prepared texture checksum mismatch: ' + uri);
  return bytes;
}
export function uploadBlockMip(
  device: GPUDevice,
  texture: GPUTexture,
  mip: ReturnType<typeof parseBlockDDS>['mips'][number],
  level: number,
  layer = 0
) {
  device.queue.writeTexture(
    { texture, mipLevel: level, origin: [0, 0, layer] },
    mip.data,
    { bytesPerRow: mip.bytesPerRow, rowsPerImage: Math.ceil(mip.height / 4) },
    [Math.ceil(mip.width / 4) * 4, Math.ceil(mip.height / 4) * 4, 1]
  );
}
