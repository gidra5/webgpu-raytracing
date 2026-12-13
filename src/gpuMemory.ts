export const memoryCategories = {
  geometry: 'Mesh geometry and instances',
  acceleration: 'Acceleration structures',
  adaptive: 'Geometry fragment stacks',
  materials: 'Material and light data',
  materialTextures: 'Material textures',
  environment: 'Environment maps',
  sampling: 'Sampling patterns and tables',
  history: 'Viewport sample history and GI',
  multiview: 'Multiview scene cache',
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
  resources: MemoryAllocation[];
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

export type MemoryLayout = {
  name: string;
  type?: string;
  offset: number;
  bytes: number;
  count?: number;
  stride?: number;
  fields?: MemoryLayout[];
};
export type MemoryAllocation = {
  id: number;
  label: string;
  kind: 'Buffer' | 'Texture' | 'Query set';
  category: MemoryCategory;
  bytes: number;
  description: string;
  layout?: MemoryLayout[];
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
  if (format.startsWith('bc7-') || format.startsWith('bc6h-')) {
    let bytes = 0;
    for (let mip = 0; mip < texture.mipLevelCount; mip++)
      bytes +=
        Math.ceil(Math.max(1, texture.width >> mip) / 4) *
        Math.ceil(Math.max(1, texture.height >> mip) / 4) *
        16 *
        texture.depthOrArrayLayers *
        texture.sampleCount;
    return bytes;
  }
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
  const layouts = new WeakMap<Resource, MemoryLayout[]>();
  const ids = new WeakMap<Resource, number>();
  let nextId = 1;
  let cached: GPUMemoryReport | undefined;
  return {
    tag<T extends Resource>(
      resource: T,
      category: MemoryCategory,
      layout?: MemoryLayout[]
    ): T {
      categories.set(resource, category);
      if (layout) layouts.set(resource, layout);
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
      const allocations: MemoryAllocation[] = [];
      for (const resource of resources) {
        let bytes: number;
        let kind: MemoryAllocation['kind'];
        let description: string;
        let category = categories.get(resource);
        if ('size' in resource) {
          kind = 'Buffer';
          description = Object.entries(GPUBufferUsage)
            .filter(([, flag]) => resource.usage & flag)
            .map(([name]) => name)
            .join(' · ');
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
          kind = 'Texture';
          description = `${resource.width} × ${resource.height} × ${resource.depthOrArrayLayers} · ${resource.format} · ${resource.mipLevelCount} mip levels · ${resource.sampleCount} samples`;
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
          kind = 'Query set';
          description = `${resource.count} queries × 8 B`;
          bytes = resource.count * 8;
          category ??= 'diagnostics';
        }
        const row = rows.find((row) => row.id === (category ?? 'other'))!;
        row.bytes += bytes;
        row.count++;
        if (!ids.has(resource)) ids.set(resource, nextId++);
        allocations.push({
          id: ids.get(resource)!,
          label:
            resource.label ||
            `Unlabelled ${kind.toLowerCase()} ${ids.get(resource)}`,
          kind,
          category: row.id,
          bytes,
          description,
          layout: layouts.get(resource),
        });
      }
      return (cached = {
        totalBytes: rows.reduce((sum, row) => sum + row.bytes, 0),
        totalAvailableBytes: null,
        resources: allocations.sort((a, b) => b.bytes - a.bytes || a.id - b.id),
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
