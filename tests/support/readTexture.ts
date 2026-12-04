import type { GPUContext } from '../../src/gpu';

export async function readTexture(gpu: GPUContext, texture: GPUTexture) {
  const { width, height, depthOrArrayLayers: layers } = texture;
  const stride = Math.ceil((width * 16) / 256) * 256;
  const readback = gpu.device.createBuffer({
    size: stride * height * layers,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = gpu.device.createCommandEncoder();
    encoder.copyTextureToBuffer(
      { texture },
      { buffer: readback, bytesPerRow: stride, rowsPerImage: height },
      [width, height, layers]
    );
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(readback.getMappedRange());
    const pixels = new Float32Array(width * height * layers * 4);
    for (let y = 0; y < height * layers; y++)
      pixels.set(
        data.subarray((y * stride) / 4, (y * stride) / 4 + width * 4),
        y * width * 4
      );
    readback.unmap();
    return pixels;
  } finally {
    readback.destroy();
  }
}
