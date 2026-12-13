import type { GPUContext } from '../../src/gpu';

/** Explicit, untimed benchmark readbacks. The renderer has no telemetry pass. */
export async function inspectRasterBuild(
  gpu: GPUContext,
  encode: (e: GPUCommandEncoder) => void,
  textures: GPUTexture[],
  layers: number
) {
  const { device } = gpu;
  const args = [...gpu.resources].filter(
    (r): r is GPUBuffer =>
      r instanceof GPUBuffer && r.label.endsWith('chunk draw arguments')
  );
  const reads = args.map((a) =>
    device.createBuffer({
      size: a.size * layers,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    })
  );
  const e = device.createCommandEncoder();
  const original = e.beginRenderPass.bind(e);
  e.beginRenderPass = (d) => {
    const match =
      /^(Primary layer |Additional geometry batch layer )(\d+)$/.exec(
        d.label ?? ''
      );
    if (match) {
      const index = args.findIndex((a) =>
        a.label.startsWith(
          match[1].startsWith('Primary') ? 'Forward' : 'Additional'
        )
      );
      if (index >= 0)
        e.copyBufferToBuffer(
          args[index],
          0,
          reads[index],
          Number(match[2]) * args[index].size,
          args[index].size
        );
    }
    return original(d);
  };
  encode(e);
  device.queue.submit([e.finish()]);
  const candidates = [];
  for (const [i, read] of reads.entries()) {
    await read.mapAsync(GPUMapMode.READ);
    const words = new Uint32Array(read.getMappedRange());
    const projections = args[i].size / 16;
    candidates.push({
      label: args[i].label,
      perPeel: Array.from({ length: layers }, (_, l) =>
        Array.from(
          { length: projections },
          (_, p) => words[(l * projections + p) * 4 + 1]
        )
      ),
    });
    read.destroy();
  }
  const hashes = [];
  for (const t of textures) {
    const rowBytes = t.width * (t.format === 'rg32uint' ? 8 : 16);
    const stride = Math.ceil(rowBytes / 256) * 256;
    const read = device.createBuffer({
      size: stride * t.height,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const layerHashes = [];
    for (let l = 0; l < t.depthOrArrayLayers; l++) {
      const e = device.createCommandEncoder();
      e.copyTextureToBuffer(
        { texture: t, origin: [0, 0, l] },
        { buffer: read, bytesPerRow: stride },
        [t.width, t.height, 1]
      );
      device.queue.submit([e.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const raw = new Uint8Array(read.getMappedRange());
      const tight = new Uint8Array(rowBytes * t.height);
      for (let y = 0; y < t.height; y++)
        tight.set(
          raw.subarray(y * stride, y * stride + rowBytes),
          y * rowBytes
        );
      read.unmap();
      const digest = await crypto.subtle.digest('SHA-256', tight);
      layerHashes.push(
        Array.from(new Uint8Array(digest), (b) =>
          b.toString(16).padStart(2, '0')
        ).join('')
      );
    }
    read.destroy();
    hashes.push({
      label: t.label,
      width: t.width,
      height: t.height,
      format: t.format,
      layers: layerHashes,
    });
  }
  return { candidates, hashes };
}
