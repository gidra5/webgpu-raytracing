import type { GPUContext } from '../gpu';
import type { TextureData } from './geometry';

/** Small images stay small. Array/layer addresses fit the existing material word. */
export function planTextureArrays(
  images: { width: number; height: number }[],
  limits: Pick<
    GPUSupportedLimits,
    | 'maxTextureDimension2D'
    | 'maxTextureArrayLayers'
    | 'maxSampledTexturesPerShaderStage'
  >
) {
  const buckets = new Map<number, number[]>();
  images.forEach((image, index) => {
    const size = Math.min(
      limits.maxTextureDimension2D,
      2 ** Math.ceil(Math.log2(Math.max(1, image.width, image.height)))
    );
    if (!buckets.has(size)) buckets.set(size, []);
    buckets.get(size)!.push(index);
  });
  if (!buckets.size) buckets.set(1, []);
  const groups = [...buckets]
    .sort((a, b) => a[0] - b[0])
    .map(([size, indices]) => ({ size, indices }));
  // Reserve three environment bindings and one prepared sampling atlas. Merge the smallest
  // buckets if necessary; this preserves detail without imposing a byte budget.
  const maxArrays = Math.max(1, limits.maxSampledTexturesPerShaderStage - 4);
  const maxLayers = Math.min(65536, limits.maxTextureArrayLayers);
  const arrayCount = () =>
    groups.reduce(
      (count, group) =>
        count + Math.max(1, Math.ceil(group.indices.length / maxLayers)),
      0
    );
  while (arrayCount() > maxArrays && groups.length > 1) {
    groups[1].indices.push(...groups[0].indices);
    groups.shift();
  }
  const arrays = groups.flatMap((group) =>
    Array.from(
      { length: Math.max(1, Math.ceil(group.indices.length / maxLayers)) },
      (_, i) => ({
        size: group.size,
        indices: group.indices.slice(i * maxLayers, (i + 1) * maxLayers),
      })
    )
  );
  if (arrays.length > maxArrays)
    throw new Error(
      `Scene needs ${arrays.length} material texture arrays; this GPU supports ${maxArrays} alongside the environment. Select Reduced preview.`
    );
  const addresses = new Array<number>(images.length);
  arrays.forEach((array, index) =>
    array.indices.forEach((image, layer) => {
      addresses[image] = index * 65536 + layer;
    })
  );
  return { arrays, addresses, maxArrays };
}

/** Preserve prepared texture resolution within the adapter's real dimension limit. */
export async function uploadTextures(
  gpu: GPUContext,
  images: TextureData[] = [],
  progress?: (message: string) => void
) {
  const dimensions: { width: number; height: number }[] = [];
  for (const image of images) {
    if (image.width && image.height)
      dimensions.push({ width: image.width, height: image.height });
    else {
      const bitmap = await createImageBitmap(
        new Blob([new Uint8Array(image.bytes)], { type: image.mimeType })
      );
      dimensions.push({ width: bitmap.width, height: bitmap.height });
      bitmap.close();
    }
  }
  const plan = planTextureArrays(dimensions, gpu.device.limits);
  const textures: GPUTexture[] = [];
  const addresses = new Array<number>(images.length);
  const pending = [...plan.arrays];
  try {
    while (pending.length) {
      const array = pending.shift()!;
      const count = Math.max(1, array.indices.length),
        size = array.size;
      const mipLevelCount = Math.floor(Math.log2(size)) + 1;
      gpu.device.pushErrorScope('out-of-memory');
      gpu.device.pushErrorScope('validation');
      let texture: GPUTexture | undefined;
      let validation: GPUError | null, allocation: GPUError | null;
      try {
        texture = gpu.device.createTexture({
          label: 'Material texture array',
          size: [size, size, count],
          mipLevelCount,
          format: 'rgba8unorm',
          usage:
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.COPY_DST |
            GPUTextureUsage.RENDER_ATTACHMENT,
        });
      } finally {
        validation = await gpu.device.popErrorScope();
        allocation = await gpu.device.popErrorScope();
      }
      const error = allocation ?? validation;
      if (error) {
        texture?.destroy();
        // The API advertises dimensions/layers, not a maximum texture byte size.
        // Retry smaller allocations without discarding any texels or adding a budget.
        if (
          array.indices.length > 1 &&
          textures.length + pending.length + 2 <= plan.maxArrays
        ) {
          const half = Math.ceil(array.indices.length / 2);
          pending.unshift(
            { size, indices: array.indices.slice(0, half) },
            { size, indices: array.indices.slice(half) }
          );
          progress?.('Retrying texture allocation in smaller arrays…');
          continue;
        }
        throw new Error(
          'GPU allocation failed: ' +
            error.message +
            ' Select Reduced preview or free GPU memory and retry.'
        );
      }
      if (!texture) throw new Error('GPU texture creation failed.');
      gpu.tagResource(texture, 'materialTextures');
      textures.push(texture);
      for (let layer = 0; layer < array.indices.length; layer++) {
        const imageIndex = array.indices[layer],
          image = images[imageIndex];
        addresses[imageIndex] = (textures.length - 1) * 65536 + layer;
        const blob = new Blob([new Uint8Array(image.bytes)], {
          type: image.mimeType,
        });
        progress?.(
          'Uploading texture ' +
            (imageIndex + 1) +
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
              (imageIndex + 1) +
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
    }
    return {
      textures,
      addresses,
      resolution: Math.max(...textures.map((texture) => texture.width)),
    };
  } catch (error) {
    textures.forEach((texture) => texture.destroy());
    throw error;
  }
}
