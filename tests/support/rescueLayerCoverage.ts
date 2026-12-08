import type { createRenderer } from '../../src/render';
import { sampleHistoryLayout } from '../../src/shaders/sampleHistory';
import {
  sparseHistoryAddress,
  sparseHistoryLayoutFromHeader,
  sparseSamplePayload,
} from '../../src/sparseHistory';

/** Opt-in readback, outside measured frames. Measures a hypothetical prefix of
 * storage layers against the same retained population and visibility results.
 * It does not change placement or claim to model a smaller cache's retention. */
export async function rescueLayerCoverage(
  renderer: Awaited<ReturnType<typeof createRenderer>>,
  frame: number,
  width: number,
  height: number,
  layers: number,
  capacity: number,
  depthResolution: number
) {
  const primaryCells = width * height * layers;
  const layout = sampleHistoryLayout(primaryCells, capacity);
  const primary = new Uint32Array(
    await renderer.readBuffer('Sample history ' + ((frame - 1) % 2))
  );
  const secondary = new Uint32Array(
    await renderer.readBuffer('Secondary samples ' + (frame % 2))
  );
  const primaryLayout = sparseHistoryLayoutFromHeader(primary)!;
  const secondaryLayout = sparseHistoryLayoutFromHeader(secondary)!;
  const secondarySlots = secondaryLayout.cells * secondaryLayout.capacity;
  const scratch = new Uint32Array(
    await renderer.readBuffer('Cell admission and presentation scratch')
  );
  const offers = scratch[3] + (secondaryLayout.dense + secondary[2]) * capacity;
  const transient = scratch.length - (4 + scratch[2] * 2 + offers);
  if (transient < 0) throw Error('Invalid compact cache scratch layout');
  const { device, resources } = renderer.debugGPU!;
  const geometry = [...resources].find(
    (r) => r.label === 'Layer geometry normals and depth'
  ) as GPUTexture;
  const rowBytes = Math.ceil((width * 16) / 256) * 256;
  const read = device.createBuffer({
    size: rowBytes * height,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  let geometryWords: Float32Array;
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer(
      {
        texture: geometry,
        origin: { z: geometry.depthOrArrayLayers - layers },
      },
      { buffer: read, bytesPerRow: rowBytes },
      [width, height, 1]
    );
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    geometryWords = new Float32Array(read.getMappedRange().slice(0));
    read.unmap();
  } finally {
    read.destroy();
  }
  const edgePixel = (pixel: number) => {
    const x = pixel % width,
      y = Math.floor(pixel / width);
    const a = x * 4 + y * (rowBytes / 4),
      z = geometryWords[a + 3];
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx,
          ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
        const b = nx * 4 + ny * (rowBytes / 4);
        const dot =
          geometryWords[a] * geometryWords[b] +
          geometryWords[a + 1] * geometryWords[b + 1] +
          geometryWords[a + 2] * geometryWords[b + 2];
        // A repeatable diagnostic edge mask, not a production acceptance rule.
        if (
          Math.abs(z - geometryWords[b + 3]) >
            Math.max(0.1, Math.abs(z) * 0.1) ||
          dot < 0.8
        )
          return true;
      }
    return false;
  };
  const retainedByLayer = Array(layers).fill(0) as number[];
  const visibleByPlaneLayer = Array.from(
    { length: 5 },
    () => Array(layers).fill(0) as number[]
  );
  const pixelSets = Array.from({ length: layers }, () => new Set<number>());
  const edgeSets = Array.from({ length: layers }, () => new Set<number>());
  const edgeVisibleByPlaneLayer = Array.from(
    { length: 5 },
    () => Array(layers).fill(0) as number[]
  );
  let visible = 0;
  for (let source = 0; source < layout.slots + secondarySlots; source++) {
    const isPrimary = source < layout.slots;
    const words = isPrimary ? primary : secondary;
    const storage = isPrimary ? primaryLayout : secondaryLayout;
    const at = sparseHistoryAddress(
      storage,
      words,
      isPrimary ? source : source - layout.slots
    );
    if (at < 0) continue;
    const point =
      1 + (at - sparseSamplePayload(storage, words[2])) / storage.recordWords;
    const metadata = point + (isPrimary ? 0 : scratch[0]);
    let birth: number,
      object: number,
      plane = 0,
      layer: number;
    if (source < layout.slots) {
      birth = primary[at + 8];
      object = primary[at + 7];
      layer = Math.floor(source / capacity / (width * height));
    } else {
      const slot = source - layout.slots;
      birth = secondary[at + 8];
      object = secondary[at + 7];
      let cell = Math.floor(slot / capacity);
      for (const axis of [width, width, height, height]) {
        plane++;
        const cells = axis * depthResolution * layers;
        if (cell < cells) {
          layer = Math.floor(cell / (axis * depthResolution));
          break;
        }
        cell -= cells;
      }
    }
    if (!birth || object === 0xffffffff) continue;
    retainedByLayer[layer!]++;
    const displayCell = scratch[transient + 4 + metadata];
    // Classification uses the true sample position and current visibility. A
    // hidden sample does not count toward primary image coverage.
    if (displayCell >= width * height) continue;
    visible++;
    visibleByPlaneLayer[plane][layer!]++;
    if (edgePixel(displayCell)) {
      edgeVisibleByPlaneLayer[plane][layer!]++;
      for (let prefix = layer!; prefix < layers; prefix++)
        edgeSets[prefix].add(displayCell);
    }
    for (let prefix = layer!; prefix < layers; prefix++)
      pixelSets[prefix].add(displayCell);
  }
  return {
    retainedByLayer,
    visibleByPlaneLayer,
    edgeVisibleByPlaneLayer,
    visible,
    prefixes: [...new Set([1, 2, 4, layers])]
      .filter((n) => n <= layers)
      .map((n) => ({
        layers: n,
        visibleObservations: visibleByPlaneLayer.reduce(
          (sum, plane) => sum + plane.slice(0, n).reduce((a, b) => a + b, 0),
          0
        ),
        coveredPixels: pixelSets[n - 1].size,
        allLayerPixels: pixelSets[layers - 1].size,
        edgeCoveredPixels: edgeSets[n - 1].size,
        allLayerEdgePixels: edgeSets[layers - 1].size,
      })),
  };
}
