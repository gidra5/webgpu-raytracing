/** 8x8 occupancy masks and a prefix/rank index. Empty pixels own no payload. */
export function popcount(x: number) {
  x -= (x >>> 1) & 0x55555555;
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}
export function sparseIndex(
  width: number,
  height: number,
  coordinates: readonly (readonly [number, number])[]
) {
  const columns = Math.ceil(width / 8),
    rows = Math.ceil(height / 8),
    masks = new Uint32Array(columns * rows * 2),
    offsets = new Uint32Array(columns * rows + 1);
  for (const [x, y] of coordinates) {
    if (x < 0 || x >= width || y < 0 || y >= height)
      throw Error('Sparse coordinate outside grid');
    const tile = Math.floor(x / 8) + Math.floor(y / 8) * columns,
      bit = (x % 8) + (y % 8) * 8;
    masks[tile * 2 + (bit >>> 5)] |= 1 << (bit & 31);
  }
  for (let i = 0; i < columns * rows; i++)
    offsets[i + 1] =
      offsets[i] + popcount(masks[i * 2]) + popcount(masks[i * 2 + 1]);
  return {
    masks,
    offsets,
    count: offsets[offsets.length - 1],
    lookup(x: number, y: number) {
      if (x < 0 || x >= width || y < 0 || y >= height) return -1;
      const tile = Math.floor(x / 8) + Math.floor(y / 8) * columns,
        bit = (x % 8) + (y % 8) * 8,
        word = bit >>> 5,
        mask = masks[tile * 2 + word];
      if ((mask & (1 << (bit & 31))) === 0) return -1;
      const below = (2 ** (bit & 31) - 1) >>> 0;
      return (
        offsets[tile] +
        (word ? popcount(masks[tile * 2]) : 0) +
        popcount(mask & below)
      );
    },
  };
}
