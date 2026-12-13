import type { GPUContext } from '../gpu';
import type { Material, TextureData } from './geometry';
import {
  fetchVerifiedBytes,
  parseBlockDDS,
  uploadBlockMip,
} from './blockTexture';

/** Small images stay small. Array/layer addresses fit the existing material word. */
export function planTextureArrays(
  images: { width: number; height: number; format?: GPUTextureFormat }[],
  limits: Pick<
    GPUSupportedLimits,
    | 'maxTextureDimension2D'
    | 'maxTextureArrayLayers'
    | 'maxSampledTexturesPerShaderStage'
  >,
  cutouts: ReadonlySet<number> = new Set()
) {
  const buckets = new Map<
    string,
    { size: number; indices: number[]; format?: GPUTextureFormat }
  >();
  images.forEach((image, index) => {
    const size = Math.min(
      limits.maxTextureDimension2D,
      2 ** Math.ceil(Math.log2(Math.max(1, image.width, image.height)))
    );
    const key = `${image.format ?? 'rgba8unorm'}/${size}`;
    if (!buckets.has(key))
      buckets.set(key, {
        size,
        indices: [],
        ...(image.format ? { format: image.format } : {}),
      });
    buckets.get(key)!.indices.push(index);
  });
  if (!buckets.size) buckets.set('rgba8unorm/1', { size: 1, indices: [] });
  const groups = [...buckets.values()].sort((a, b) => a.size - b.size);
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
    const from = groups.findIndex((g) => !g.format);
    const to = groups.findIndex((g, i) => i > from && !g.format);
    // Native blocks cannot be resized or promoted into a larger array at upload.
    if (from < 0 || to < 0) break;
    groups[to].indices.push(...groups[from].indices);
    groups.splice(from, 1);
  }
  // Give the largest mixed buckets first choice of spare bindings. Packing
  // cutouts first still works when the device requires a shared last array.
  const layers = (count: number) => Math.ceil(count / maxLayers);
  let spare = maxArrays - arrayCount();
  const raster: typeof groups = [],
    shading: typeof groups = [];
  const batches = groups.map((group) => ({
    group,
    masked: group.indices.filter((i) => cutouts.has(i)),
    rest: group.indices.filter((i) => !cutouts.has(i)),
  }));
  for (const { group, masked, rest } of [...batches].reverse()) {
    const extra =
      layers(masked.length) +
      layers(rest.length) -
      layers(group.indices.length);
    if (extra && spare <= 0) {
      const room = layers(masked.length) * maxLayers - masked.length;
      masked.push(...rest.splice(0, room));
    } else spare -= extra;
  }
  for (const { group, masked, rest } of batches) {
    if (!group.indices.length) shading.push(group);
    for (const [indices, dest] of [
      [masked, raster],
      [rest, shading],
    ] as const)
      for (let i = 0; i < indices.length; i += maxLayers)
        dest.push({ ...group, indices: indices.slice(i, i + maxLayers) });
  }
  // Geometry binds only this prefix. Both pipelines use the same material
  // addresses, including images shared across material roles.
  const arrays = raster.concat(shading);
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
  progress?: (message: string) => void,
  signal?: AbortSignal,
  materials: readonly Material[] = []
) {
  const dimensions: {
    width: number;
    height: number;
    format?: GPUTextureFormat;
  }[] = [];
  for (const image of images) {
    if (image.native) {
      if (!gpu.device.features.has('texture-compression-bc'))
        throw Error('Prepared BC textures require texture-compression-bc.');
      dimensions.push({
        width: image.native.width,
        height: image.native.height,
        format: image.native.format,
      });
    } else if (image.width && image.height)
      dimensions.push({ width: image.width, height: image.height });
    else {
      const bitmap = await createImageBitmap(
        new Blob([new Uint8Array(image.bytes)], { type: image.mimeType })
      );
      dimensions.push({ width: bitmap.width, height: bitmap.height });
      bitmap.close();
    }
  }
  const cutouts = new Set<number>();
  for (const m of materials) {
    if ((m.alphaCutoff ?? -1) >= 0 && m.baseColorTexture)
      cutouts.add(m.baseColorTexture.index);
  }
  const plan = planTextureArrays(dimensions, gpu.device.limits, cutouts);
  const textures: GPUTexture[] = [];
  const addresses = new Array<number>(images.length);
  const pending = [...plan.arrays];
  let uploaded = 0;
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
          format: array.format ?? 'rgba8unorm',
          usage:
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.COPY_DST |
            (array.format ? 0 : GPUTextureUsage.RENDER_ATTACHMENT),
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
            {
              size,
              indices: array.indices.slice(0, half),
              ...(array.format ? { format: array.format } : {}),
            },
            {
              size,
              indices: array.indices.slice(half),
              ...(array.format ? { format: array.format } : {}),
            }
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
        signal?.throwIfAborted();
        uploaded++;
        if (image.native) {
          progress?.(
            `Uploading BC7 texture ${uploaded}/${images.length} · ${size} px`
          );
          const source = parseBlockDDS(
            await fetchVerifiedBytes(
              image.native.uri,
              image.native.sha256,
              signal
            )
          );
          if (
            source.format !== array.format ||
            source.width !== image.native.width ||
            source.height !== image.native.height
          )
            throw Error(
              'Prepared texture does not match its manifest: ' + image.name
            );
          const first = source.mips.findIndex(
            (m) => m.width === size && m.height === size
          );
          if (first < 0 || source.mips.length - first !== mipLevelCount)
            throw Error(
              'Prepared texture is missing its mip chain: ' + image.name
            );
          source.mips
            .slice(first)
            .forEach((mip, level) =>
              uploadBlockMip(gpu.device, texture!, mip, level, layer)
            );
          continue;
        }
        const blob = new Blob([new Uint8Array(image.bytes)], {
          type: image.mimeType,
        });
        progress?.(
          'Uploading texture ' +
            uploaded +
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
    // Allocation retries can split a planned array. Use final addresses.
    let rasterCount = 0;
    for (const index of cutouts)
      if (addresses[index] !== undefined)
        rasterCount = Math.max(rasterCount, (addresses[index] >>> 16) + 1);
    return {
      textures,
      rasterTextures: textures.slice(0, rasterCount),
      addresses,
      resolution: Math.max(...textures.map((texture) => texture.width)),
    };
  } catch (error) {
    textures.forEach((texture) => texture.destroy());
    throw error;
  }
}
