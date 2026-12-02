export const memoryCategories = {
  geometry: 'Mesh geometry and instances',
  acceleration: 'Acceleration structures',
  materials: 'Material and light data',
  materialTextures: 'Material textures',
  environment: 'Environment maps',
  history: 'Sample history and GI',
  frameImages: 'Frame images',
  uniforms: 'Camera and render parameters',
  diagnostics: 'Diagnostics and readback',
  other: 'Other resources',
} as const;
export type MemoryCategory = keyof typeof memoryCategories;
export type GPUMemoryLimits = Pick<
  GPUSupportedLimits,
  | 'maxBufferSize'
  | 'maxStorageBufferBindingSize'
  | 'maxTextureDimension2D'
  | 'maxTextureArrayLayers'
>;
export type GPUMemoryReport = {
  totalBytes: number;
  totalAvailableBytes: null;
  categories: {
    id: MemoryCategory;
    label: string;
    bytes: number;
    count: number;
  }[];
  limits: GPUMemoryLimits;
  largestBufferBytes: number;
  largestStorageBufferBytes: number;
  largestTextureDimension: number;
  largestTextureLayers: number;
};

/** Logical texture payload, including mipmaps, layers/depth and multisampling.
 * Driver padding, residency, canvas presentation and browser allocations are not exposed. */
export function textureAllocationBytes(
  texture: Pick<
    GPUTexture,
    | 'width'
    | 'height'
    | 'depthOrArrayLayers'
    | 'dimension'
    | 'format'
    | 'mipLevelCount'
    | 'sampleCount'
  >
) {
  const format = texture.format;
  const packed: Partial<Record<GPUTextureFormat, number>> = {
    rgb10a2unorm: 4,
    rgb10a2uint: 4,
    rg11b10ufloat: 4,
    rgb9e5ufloat: 4,
    depth16unorm: 2,
    depth24plus: 4,
    'depth24plus-stencil8': 4,
    depth32float: 4,
    'depth32float-stencil8': 8,
    stencil8: 1,
  };
  const channels =
    format.startsWith('rgba') || format.startsWith('bgra')
      ? 4
      : format.startsWith('rg')
        ? 2
        : 1;
  const texelBytes =
    packed[format] ??
    (channels * Number(format.match(/(8|16|32)/)?.[0] ?? 32)) / 8;
  let bytes = 0;
  for (let mip = 0; mip < texture.mipLevelCount; mip++)
    bytes +=
      Math.max(1, texture.width >> mip) *
      Math.max(1, texture.height >> mip) *
      (texture.dimension === '3d'
        ? Math.max(1, texture.depthOrArrayLayers >> mip)
        : texture.depthOrArrayLayers) *
      texelBytes *
      texture.sampleCount;
  return bytes;
}

type Resource = GPUBuffer | GPUTexture | GPUQuerySet;
/** Cache the breakdown until an allocation, release or explicit category changes. */
export function createMemoryTracker(
  resources: Set<Resource>,
  limits: GPUMemoryLimits
) {
  const categories = new WeakMap<Resource, MemoryCategory>();
  let cached: GPUMemoryReport | undefined;
  return {
    tag<T extends Resource>(resource: T, category: MemoryCategory): T {
      categories.set(resource, category);
      cached = undefined;
      return resource;
    },
    invalidate() {
      cached = undefined;
    },
    report(): GPUMemoryReport {
      if (cached) return cached;
      const rows = Object.entries(memoryCategories).map(([id, label]) => ({
        id: id as MemoryCategory,
        label,
        bytes: 0,
        count: 0,
      }));
      let largestBufferBytes = 0,
        largestStorageBufferBytes = 0,
        largestTextureDimension = 0,
        largestTextureLayers = 0;
      for (const resource of resources) {
        let bytes: number;
        let category = categories.get(resource);
        if ('size' in resource) {
          bytes = resource.size;
          largestBufferBytes = Math.max(largestBufferBytes, bytes);
          if (resource.usage & GPUBufferUsage.STORAGE)
            largestStorageBufferBytes = Math.max(
              largestStorageBufferBytes,
              bytes
            );
          category ??=
            resource.usage & GPUBufferUsage.UNIFORM
              ? 'uniforms'
              : resource.usage & GPUBufferUsage.MAP_READ
                ? 'diagnostics'
                : 'other';
        } else if ('width' in resource) {
          bytes = textureAllocationBytes(resource);
          if (resource.dimension === '2d') {
            largestTextureDimension = Math.max(
              largestTextureDimension,
              resource.width,
              resource.height
            );
            largestTextureLayers = Math.max(
              largestTextureLayers,
              resource.depthOrArrayLayers
            );
          }
        } else {
          bytes = resource.count * 8;
          category ??= 'diagnostics';
        }
        const row = rows.find((row) => row.id === (category ?? 'other'))!;
        row.bytes += bytes;
        row.count++;
      }
      return (cached = {
        totalBytes: rows.reduce((sum, row) => sum + row.bytes, 0),
        totalAvailableBytes: null,
        categories: rows.filter((row) => row.count > 0),
        limits: {
          maxBufferSize: limits.maxBufferSize,
          maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
          maxTextureDimension2D: limits.maxTextureDimension2D,
          maxTextureArrayLayers: limits.maxTextureArrayLayers,
        },
        largestBufferBytes,
        largestStorageBufferBytes,
        largestTextureDimension,
        largestTextureLayers,
      });
    },
  };
}
