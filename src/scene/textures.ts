import type { GPUContext } from '../gpu';
import type { TextureData } from './geometry';

/** One bounded array avoids per-material bind groups and unbounded descriptor counts. */
export async function uploadTextures(
  gpu: GPUContext,
  images: TextureData[] = [],
  options = { textureMaxSize: 1024, textureBudgetMiB: 2560 },
  progress?: (message: string) => void
) {
  if (images.length > gpu.device.limits.maxTextureArrayLayers)
    throw new Error(
      `Scene has ${images.length} textures; prepare a preview with fewer texture images.`
    );
  const budget = options.textureBudgetMiB * 1024 * 1024,
    count = Math.max(1, images.length);
  const size = images.length
    ? 2 **
      Math.floor(
        Math.log2(
          Math.min(
            options.textureMaxSize,
            gpu.device.limits.maxTextureDimension2D,
            Math.max(
              ...images.map((image) =>
                Math.max(
                  image.width ?? options.textureMaxSize,
                  image.height ?? options.textureMaxSize
                )
              )
            ),
            Math.sqrt(budget / ((count * 4 * 4) / 3))
          )
        )
      )
    : 1;
  if (images.length && size < 1)
    throw new Error('Texture budget exceeded. Prepare a smaller preview.');
  const mipLevelCount = Math.floor(Math.log2(size)) + 1;
  const texture = gpu.device.createTexture({
    label: 'Material texture array',
    size: [size, size, count],
    mipLevelCount,
    format: 'rgba8unorm',
    usage:
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.RENDER_ATTACHMENT,
  });
  try {
    for (let layer = 0; layer < images.length; layer++) {
      const image = images[layer];
      const blob = new Blob([new Uint8Array(image.bytes)], {
        type: image.mimeType,
      });
      progress?.(
        'Uploading texture ' +
          (layer + 1) +
          '/' +
          images.length +
          ' · ' +
          size +
          ' px'
      );
      let original: ImageBitmap;
      try {
        original = await createImageBitmap(blob, {
          premultiplyAlpha: 'none',
          colorSpaceConversion: 'none',
        });
      } catch (error) {
        throw new Error(
          'Cannot decode texture ' +
            (layer + 1) +
            '/' +
            images.length +
            ' ' +
            image.name +
            ' (' +
            image.mimeType +
            ', ' +
            image.bytes.byteLength +
            ' bytes): ' +
            String(error)
        );
      }
      try {
        for (let mip = 0; mip < mipLevelCount; mip++) {
          const width = Math.max(1, size >> mip);
          let bitmap: ImageBitmap;
          try {
            bitmap = await createImageBitmap(original, {
              resizeWidth: width,
              resizeHeight: width,
              resizeQuality: 'high',
              premultiplyAlpha: 'none',
              colorSpaceConversion: 'none',
            });
          } catch (error) {
            throw new Error(
              'Cannot resize texture ' +
                image.name +
                ' to ' +
                width +
                ' px: ' +
                String(error)
            );
          }
          try {
            // Canvas 2D loses RGB when alpha is zero. Data and emissive maps must retain it.
            gpu.device.queue.copyExternalImageToTexture(
              { source: bitmap },
              {
                texture,
                mipLevel: mip,
                origin: [0, 0, layer],
                premultipliedAlpha: false,
              },
              [width, width, 1]
            );
          } finally {
            bitmap.close();
          }
        }
      } finally {
        original.close();
      }
    }
    if (!images.length)
      gpu.device.queue.writeTexture(
        { texture },
        new Uint8Array([255, 255, 255, 255]),
        { bytesPerRow: 4 },
        [1, 1, 1]
      );
    return texture;
  } catch (error) {
    texture.destroy();
    throw error;
  }
}
