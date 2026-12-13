import type { GPUContext } from '../gpu';
import type { VisibilityGrid } from './types';

export type VisibilityRasterSource = {
  texture: GPUTexture;
  view: number;
  kind: number;
  width: number;
  height: number;
  originX?: number;
  originY: number;
  baseLayer: number;
};
export type VisibilityRasterProvider = {
  sources(): VisibilityRasterSource[];
  planes(): { view: number; kind: number }[];
  supported(): boolean;
};
export const rasterVisibilitySupported = (gpu: GPUContext) =>
  gpu.device.features.has('subgroups') &&
  gpu.device.limits.maxColorAttachments >= 6 &&
  gpu.device.limits.maxColorAttachmentBytesPerSample >= 88;

/** Explicit diagnostic readback only. Normal construction stays entirely inside
 * the G-buffer render passes; reduced cache layers sample their raster centers. */
export async function snapshotRasterVisibility(
  gpu: GPUContext,
  grids: VisibilityGrid[],
  sources: VisibilityRasterSource[],
  planes: { view: number; kind: number }[]
) {
  const textures = [...new Set(sources.map((s) => s.texture))];
  const data = new Map<
    GPUTexture,
    { values: Float32Array; row: number; layer: number }
  >();
  for (const texture of textures) {
    const row = Math.ceil((texture.width * 16) / 256) * 256,
      layer = row * texture.height;
    const buffer = gpu.device.createBuffer({
      size: layer * texture.depthOrArrayLayers,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
      const encoder = gpu.device.createCommandEncoder();
      encoder.copyTextureToBuffer(
        { texture },
        { buffer, bytesPerRow: row, rowsPerImage: texture.height },
        [texture.width, texture.height, texture.depthOrArrayLayers]
      );
      gpu.device.queue.submit([encoder.finish()]);
      await buffer.mapAsync(GPUMapMode.READ);
      data.set(texture, {
        values: new Float32Array(buffer.getMappedRange().slice(0)),
        row: row / 4,
        layer: layer / 4,
      });
    } finally {
      buffer.destroy();
    }
  }
  const cells = grids.reduce((n, g) => n + g.width * g.height, 0),
    models = new Float32Array(cells * 32),
    words = new Uint32Array(models.buffer),
    states = new Uint32Array(cells);
  for (const grid of grids) {
    const plane = planes[grid.plane],
      source = sources.find(
        (s) => s.view === plane.view && s.kind === plane.kind
      );
    if (!source) throw Error('Raster visibility source is unavailable.');
    const read = data.get(source.texture)!;
    for (let y = 0; y < grid.height; y++)
      for (let x = 0; x < grid.width; x++) {
        const cell = grid.first + x + y * grid.width,
          at = cell * 32,
          px =
            (source.originX ?? 0) +
            Math.min(
              source.width - 1,
              Math.floor(((x + 0.5) * source.width) / grid.width)
            ),
          py =
            source.originY +
            Math.min(
              source.height - 1,
              Math.floor(((y + 0.5) * source.height) / grid.height)
            );
        const record = Array.from({ length: 4 }, (_, i) =>
          read.values.subarray(
            (source.baseLayer + grid.layer * 4 + i) * read.layer +
              py * read.row +
              px * 4,
            (source.baseLayer + grid.layer * 4 + i) * read.layer +
              py * read.row +
              px * 4 +
              4
          )
        );
        const status = Math.abs(record[0][3]),
          state = status === 4 ? 3 : status;
        models.set(record[0].subarray(0, 3), at);
        models[at + 3] = 1;
        models.set(record[1].subarray(0, 3), at + 4);
        models[at + 7] = 1;
        const edge = Array.from(
            record[1].subarray(0, 3),
            (v, k) => v - record[0][k]
          ),
          n = record[2];
        let inside = [
          n[1] * edge[2] - n[2] * edge[1],
          n[2] * edge[0] - n[0] * edge[2],
          n[0] * edge[1] - n[1] * edge[0],
        ];
        const length = Math.hypot(...inside);
        inside = inside.map(
          (v) => (v / Math.max(length, 1e-20)) * Math.sign(record[0][3])
        );
        models.set(inside, at + 8);
        models[at + 11] = status === 4 ? 1 : 0;
        words.set([cell, 0xffffffff, 0xffffffff, state], at + 12);
        models.set(record[2], at + 16);
        models.set(record[3].subarray(0, 3), at + 20);
        models[at + 23] = record[1][3];
        models.set(
          Array.from(record[3].subarray(0, 3), (v) => v - record[3][3]),
          at + 24
        );
        models.set(
          Array.from(record[3].subarray(0, 3), (v) => v + record[3][3]),
          at + 28
        );
        states[cell] = state === 2 ? cell + 4 : state === 3 ? 2 : 0;
      }
  }
  const boundaries = new Float32Array(
    Array.from(states).filter((s) => s >= 4).length * 16
  );
  let at = 0;
  states.forEach((s, i) => {
    if (s >= 4) {
      boundaries.set(models.subarray(i * 32, i * 32 + 16), at);
      at += 16;
    }
  });
  return { grids, states, boundaries, models };
}

export function rasterVisibilityBytes(sources: VisibilityRasterSource[]) {
  return [...new Set(sources.map((s) => s.texture))].reduce(
    (n, t) => n + t.width * t.height * t.depthOrArrayLayers * 16,
    0
  );
}
