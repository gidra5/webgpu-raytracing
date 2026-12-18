import { Accessor, createEffect, createMemo } from 'solid-js';
import { assert, omit, awaitAbortable } from './utils';
import { vec2, vec3 } from 'gl-matrix';
import { CreateTextureOptions } from 'webgpu-utils';
import { createMemoryTracker } from './gpuMemory';
import { createFrameProfiler } from './profiling';
import { linkComputeModule, LRUCache } from './shaderModule';

/** Include inherited WebIDL getters; object spread omits adapter limits. */
export function highestSupportedLimits(limits: GPUSupportedLimits) {
  const requested: Record<string, number> = {};
  for (const name in limits) {
    const value = limits[name];
    if (typeof value === 'number' && Number.isFinite(value))
      requested[name] = value;
  }
  return requested;
}

export type PipelineBuilder = {
  bindGroup(): string;
  bindVarBuffer(
    access: GPUBufferBindingType,
    type: string,
    buffer: GPUBuffer,
    options?: { size?: number; offset?: number; dynamic?: boolean }
  ): string;
  bindTexture(
    name: string,
    type: GPUTextureSampleType,
    texture: GPUTexture,
    isArray?: boolean
  ): string;
  bindSampler(
    name: string,
    type: GPUSamplerBindingType,
    sampler: GPUSampler
  ): string;
  bindStorageTexture(
    name: string,
    access: GPUStorageTextureAccess,
    texture: GPUTexture,
    isArray?: boolean
  ): string;
};
export type GPUContext = Awaited<ReturnType<typeof createGPU>>;

const contextOwner = Symbol.for('webgpu-raytracing.contextOwner');
export async function createGPU(context: GPUCanvasContext) {
  const profiling = createFrameProfiler(
    import.meta.env.DEV && new URLSearchParams(location.search).has('profile')
  );
  const resources = new Set<GPUBuffer | GPUTexture | GPUQuerySet>();
  const features: Partial<Record<GPUFeatureName, boolean>> = {};
  let presentationFormat: GPUTextureFormat;
  let device: GPUDevice;
  let lostReason: string | undefined;
  let memory: ReturnType<typeof createMemoryTracker>;
  let requestedLimits: Record<string, number>;
  let pointPoolStorageBindings = 0;
  const memoryListeners = new Set<() => void>();
  let memoryNotificationPending = false;
  const memoryChanged = () => {
    memory.invalidate();
    if (memoryNotificationPending) return;
    memoryNotificationPending = true;
    queueMicrotask(() => {
      memoryNotificationPending = false;
      for (const listener of memoryListeners) listener();
    });
  };
  let info: {
    vendor: string;
    architecture: string;
    device: string;
    description: string;
  };

  const getDevice = async (context: GPUCanvasContext) => {
    assert(navigator.gpu, 'WebGPU not supported');
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: 'high-performance',
    });
    assert(
      adapter,
      'The browser did not expose a WebGPU adapter. Check hardware acceleration and chrome://gpu (or edge://gpu). If this followed a GPU device loss, restart the browser to restore its GPU connection.'
    );
    info = {
      vendor: adapter.info.vendor,
      architecture: adapter.info.architecture,
      device: adapter.info.device,
      description: adapter.info.description,
    };

    const requiredFeatures: GPUFeatureName[] = [];
    if (adapter.features.has('subgroups')) requiredFeatures.push('subgroups');
    if (import.meta.env.DEV && adapter.features.has('depth32float-stencil8'))
      requiredFeatures.push('depth32float-stencil8');
    const canTimestamp = adapter.features.has('timestamp-query');

    if (canTimestamp) {
      features['timestamp-query'] = true;
      requiredFeatures.push('timestamp-query');
    }

    if (adapter.features.has('texture-compression-bc'))
      requiredFeatures.push('texture-compression-bc');
    if (adapter.features.has('indirect-first-instance')) {
      features['indirect-first-instance'] = true;
      requiredFeatures.push('indirect-first-instance');
    }
    requestedLimits = highestSupportedLimits(adapter.limits);
    device = await adapter.requestDevice({
      requiredFeatures,
      requiredLimits: requestedLimits,
    });
    memory = createMemoryTracker(resources, device.limits);
    void device.lost.then((info) => {
      lostReason = info.message || info.reason;
    });
    presentationFormat =
      navigator.gpu.getPreferredCanvasFormat?.() ?? 'bgra8unorm';

    for (const name of [
      'createBuffer',
      'createTexture',
      'createQuerySet',
    ] as const) {
      const create = device[name].bind(device) as (
        ...args: any[]
      ) => GPUBuffer | GPUTexture | GPUQuerySet;
      (device as any)[name] = (...args: any[]) => {
        const resource = create(...args);
        resources.add(resource);
        memoryChanged();
        const destroy = resource.destroy.bind(resource);
        resource.destroy = () => {
          resources.delete(resource);
          memoryChanged();
          destroy();
        };
        return resource;
      };
    }
    context.configure({
      device,
      format: presentationFormat,
      alphaMode: 'premultiplied',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });

    (context as any)[contextOwner] = device;
    return device;
  };

  type SubmitHandler = (
    encoder: GPUCommandEncoder,
    submit: () => void,
    wait?: boolean
  ) => Promise<void>;
  type TimestampHandler = {
    querySet?: GPUQuerySet;
    canTimestamp: boolean;
    submit: SubmitHandler;
  };
  type ResultHandler = (times: BigInt64Array<ArrayBuffer>) => void;
  const getTimestampHandler = (
    resultHandler: ResultHandler
  ): TimestampHandler => {
    if (!features['timestamp-query']) {
      return {
        canTimestamp: false,
        async submit(_, submit) {
          submit();
        },
      };
    }

    const querySet = device.createQuerySet({
      type: 'timestamp',
      count: 2,
    });

    // buffers with MAP_READ usage can only have COPY_DST as another usage
    // so we need to create intermediate buffer to be able to map for read
    const resolveBuffer = device.createBuffer({
      size: querySet.count * 8,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      label: 'Query Resolve Buffer',
    });
    const resultBuffer = device.createBuffer({
      size: resolveBuffer.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      label: 'Query Result Read-back Buffer',
    });

    return {
      querySet,
      canTimestamp: true,
      async submit(
        encoder: GPUCommandEncoder,
        submit: () => void,
        wait = true
      ) {
        encoder.resolveQuerySet(querySet, 0, querySet.count, resolveBuffer, 0);
        if (resultBuffer.mapState !== 'unmapped') {
          submit();
          return;
        }

        encoder.copyBufferToBuffer(resolveBuffer, resultBuffer);

        submit();

        const mapped = mapBuffer(
          resultBuffer,
          { mode: GPUMapMode.READ },
          (buffer) => {
            const times = new BigInt64Array(buffer);
            resultHandler(times);
          }
        );
        if (wait) await mapped;
        else void mapped.catch(() => {});
      },
    };
  };

  const mapBuffer = async (
    buffer: GPUBuffer,
    options: { mode: GPUMapModeFlags; offset?: GPUSize64; size?: GPUSize64 },
    handler: (buffer: ArrayBuffer) => void
  ): Promise<void> => {
    const { mode, offset, size } = options;
    await buffer.mapAsync(mode, offset, size);
    try {
      handler(buffer.getMappedRange());
    } finally {
      buffer.unmap();
    }
  };

  const writeBuffer = (
    buffer: GPUBuffer,
    offset: GPUSize64,
    data: GPUAllowSharedBufferSource,
    dataOffset?: GPUSize64,
    size?: GPUSize64
  ) => {
    device.queue.writeBuffer(buffer, offset, data, dataOffset, size);
  };

  const writeUint32Buffer = (buffer: GPUBuffer, data: number) => {
    device.queue.writeBuffer(buffer, 0, new Uint32Array([data]));
  };

  const writeFloat32Buffer = (buffer: GPUBuffer, data: number) => {
    device.queue.writeBuffer(buffer, 0, new Float32Array([data]));
  };
  const writeVec3fBuffer = (buffer: GPUBuffer, data: vec3) => {
    device.queue.writeBuffer(buffer, 0, new Float32Array(data));
  };
  const writeVec2fBuffer = (buffer: GPUBuffer, data: vec2) => {
    device.queue.writeBuffer(buffer, 0, new Float32Array(data));
  };

  const reactiveUniformBuffer = <T extends number | Iterable<number>>(
    size: number,
    value: Accessor<T>,
    usage: GPUBufferUsageFlags = 0,
    label?: string
  ) => {
    const buffer = createUniformBuffer(
      size * Float32Array.BYTES_PER_ELEMENT,
      label,
      usage
    );
    memory.tag(buffer, 'uniforms', [
      {
        name: 'Values',
        type: 'f32',
        offset: 0,
        bytes: size * 4,
        count: size,
        stride: 4,
      },
    ]);
    memoryChanged();
    createEffect(() => {
      const data = value();
      writeBuffer(
        buffer,
        0,
        new Float32Array(typeof data === 'number' ? [data] : data)
      );
    });

    return buffer;
  };

  const renderPass = (
    encoder: GPUCommandEncoder,
    descriptor: GPURenderPassDescriptor,
    handler: (renderPass: GPURenderPassEncoder) => void
  ) => {
    const renderPass = encoder.beginRenderPass(descriptor);
    handler(renderPass);
    renderPass.end();
  };

  const computePass = (
    encoder: GPUCommandEncoder,
    descriptor: GPUComputePassDescriptor,
    handler: (computePass: GPUComputePassEncoder) => void
  ) => {
    const computePass = encoder.beginComputePass(descriptor);
    handler(computePass);
    computePass.end();
  };

  const renderBundlePass = (
    descriptor: Partial<GPURenderBundleEncoderDescriptor>,
    handler: (renderPass: GPURenderBundleEncoder) => void
  ) => {
    const renderBundle = device.createRenderBundleEncoder({
      colorFormats: [presentationFormat],
      ...descriptor,
    });
    handler(renderBundle);
    return renderBundle.finish();
  };

  const bufferBuilder = (d: GPUBufferDescriptor = { size: 0, usage: 0 }) => {
    return {
      size(size: number) {
        return bufferBuilder({ ...d, size });
      },
      usage(usage: GPUBufferUsageFlags) {
        return bufferBuilder({ ...d, usage });
      },
      mapped() {
        return bufferBuilder({ ...d, mappedAtCreation: true });
      },
      label(label: string) {
        return bufferBuilder({ ...d, label });
      },
      build() {
        return device.createBuffer(d);
      },
    };
  };

  const createVertexBuffer = (
    size: number,
    label?: string,
    usage: GPUBufferUsageFlags = 0,
    mapped = false
  ) =>
    device.createBuffer({
      size,
      usage: GPUBufferUsage.VERTEX | usage,
      label,
      mappedAtCreation: mapped,
    });

  const createStorageBuffer = (
    size: number,
    label?: string,
    usage: GPUBufferUsageFlags = 0,
    mapped = false
  ) =>
    device.createBuffer({
      size,
      usage: GPUBufferUsage.STORAGE | usage,
      label,
      mappedAtCreation: mapped,
    });

  const createUniformBuffer = (
    size: number,
    label?: string,
    usage: GPUBufferUsageFlags = 0
  ) =>
    device.createBuffer({
      size,
      usage:
        GPUBufferUsage.UNIFORM |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC |
        usage,
      label,
    });

  type CreateTextureSource = {
    data?: GPUAllowSharedBufferSource;
    width: number;
    height: number;
    depthOrArrayLayers?: number;
  };
  const createTexture = (
    source: CreateTextureSource,
    options?: CreateTextureOptions & { label?: string }
  ) => {
    const depth = source.depthOrArrayLayers ?? 1;
    const texture = device.createTexture({
      size: [source.width, source.height, depth],
      format: 'rgba32float',
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        (options.usage ?? 0),
      ...omit(options, ['usage']),
    });

    if (source.data) {
      // Upload the pixel data to the texture
      device.queue.writeTexture(
        { texture },
        source.data,
        {
          bytesPerRow: source.width * 4 * Float32Array.BYTES_PER_ELEMENT, // 4 channels * 4 bytes/float
          rowsPerImage: source.height,
        },
        {
          width: source.width,
          height: source.height,
          depthOrArrayLayers: depth,
        }
      );
    }

    return texture;
  };

  const createBindGroup = (d: GPUBindGroupDescriptor) =>
    device.createBindGroup(d);

  type RenderPipelineDescriptor = {
    vertexShader: (builder: PipelineBuilder) => string;
    fragmentShader?: (builder: PipelineBuilder) => string;
    fragmentPresentationFormatTarget?: Omit<GPUColorTargetState, 'format'>;
    vertex?: Omit<GPUVertexState, 'module'>;
    fragment?: Omit<GPUFragmentState, 'module'>;
  } & Omit<GPURenderPipelineDescriptor, 'fragment' | 'vertex' | 'layout'>;
  type RenderPipelineBuilderResult = {
    pipeline: GPURenderPipeline;
    bindGroups: GPUBindGroup[];
  };

  type Binding = { symbol: string } & (
    | {
        kind: 'buffer';
        visibility: GPUShaderStage;
        type: GPUBufferBindingType;
        buffer: GPUBuffer;
        size?: number;
        offset?: number;
        dynamic?: boolean;
      }
    | {
        kind: 'texture';
        visibility: GPUShaderStage;
        type: GPUTextureSampleType;
        texture: GPUTexture;
        multisampled?: boolean;
        dimension?: GPUTextureViewDimension;
      }
    | {
        kind: 'storageTexture';
        visibility: GPUShaderStage;
        texture: GPUTexture;
        access: GPUStorageTextureAccess;
        multisampled?: boolean;
        dimension?: GPUTextureViewDimension;
      }
    | {
        kind: 'sampler';
        visibility: GPUShaderStage;
        type: GPUSamplerBindingType;
        sampler: GPUSampler;
      }
  );

  const createBindingBuilder = () => {
    const bindings: Binding[][] = [[]];
    let symbols: Set<string> | undefined;
    // Dispatchers supply dynamic offsets by layout, even when an entry point
    // does not read that buffer. Preserve their explicit binding contract.
    const used = (binding: Binding) =>
      (binding.kind === 'buffer' && binding.dynamic) ||
      !symbols ||
      symbols.has(binding.symbol);
    const createPipelineBuilder = (
      visibility: GPUShaderStage
    ): PipelineBuilder => ({
      bindGroup(): string {
        bindings.push([]);
        return '';
      },
      bindVarBuffer(
        access: GPUBufferBindingType,
        type: string,
        buffer: GPUBuffer,
        options: { size?: number; offset?: number; dynamic?: boolean } = {}
      ) {
        const group = bindings.length - 1;
        const binding = bindings[group].length;
        bindings[group].push({
          kind: 'buffer',
          symbol: type.slice(0, type.indexOf(':')).trim(),
          buffer,
          visibility,
          type: access,
          ...options,
        });
        const qualifier =
          access === 'read-only-storage'
            ? 'storage, read'
            : access === 'storage'
              ? 'storage, read_write'
              : 'uniform';
        return `@group(${group}) @binding(${binding}) var<${qualifier}> ${type};`;
      },
      bindTexture(
        name: string,
        type: GPUTextureSampleType,
        texture: GPUTexture,
        isArray = false
      ) {
        const group = bindings.length - 1;
        const binding = bindings[group].length;
        const dimension =
          texture.dimension === '2d' && isArray
            ? '2d-array'
            : texture.dimension;
        bindings[group].push({
          kind: 'texture',
          symbol: name,
          texture,
          visibility,
          type,
          dimension,
        });
        const valueType =
          type === 'float' || type === 'unfilterable-float'
            ? 'f32'
            : type === 'uint'
              ? 'u32'
              : type === 'sint'
                ? 'i32'
                : type;
        const containerType =
          texture.dimension === '1d'
            ? 'texture_1d'
            : texture.dimension === '2d'
              ? isArray
                ? 'texture_2d_array'
                : 'texture_2d'
              : 'texture_3d';
        return `@group(${group}) @binding(${binding}) var ${name}: ${containerType}<${valueType}>;`;
      },
      bindStorageTexture(
        name: string,
        access: GPUStorageTextureAccess,
        texture: GPUTexture,
        isArray = false
      ) {
        const group = bindings.length - 1;
        const binding = bindings[group].length;
        bindings[group].push({
          kind: 'storageTexture',
          symbol: name,
          texture,
          visibility,
          access,
          dimension:
            texture.dimension === '2d' && isArray
              ? '2d-array'
              : texture.dimension,
        });

        const containerType =
          texture.dimension === '1d'
            ? 'texture_storage_1d'
            : texture.dimension === '2d'
              ? isArray
                ? 'texture_storage_2d_array'
                : 'texture_storage_2d'
              : 'texture_storage_3d';

        const accessType =
          access === 'read-only'
            ? 'read'
            : access === 'write-only'
              ? 'write'
              : 'read_write';
        return `@group(${group}) @binding(${binding}) var ${name}: ${containerType}<${texture.format}, ${accessType}>;`;
      },

      bindSampler(
        name: string,
        type: GPUSamplerBindingType,
        sampler: GPUSampler
      ) {
        const group = bindings.length - 1;
        const binding = bindings[group].length;
        bindings[group].push({
          kind: 'sampler',
          symbol: name,
          sampler,
          visibility,
          type,
        });

        return `@group(${group}) @binding(${binding}) var ${name}: sampler;`;
      },
    });

    const layoutDescriptors = () =>
      bindings.map((group) => ({
        entries: group
          .map((binding, i): GPUBindGroupLayoutEntry => {
            if (binding.kind === 'texture') {
              const { visibility, type, dimension, multisampled } = binding;
              return {
                binding: i,
                visibility: visibility as unknown as number,
                texture: {
                  sampleType: type,
                  viewDimension: dimension,
                  multisampled,
                },
              };
            }
            if (binding.kind === 'storageTexture') {
              const { visibility, dimension, access, texture } = binding;
              return {
                binding: i,
                visibility: visibility as unknown as number,
                storageTexture: {
                  viewDimension: dimension,
                  access,
                  format: texture.format,
                },
              };
            }
            if (binding.kind === 'sampler') {
              const { visibility, type } = binding;
              return {
                binding: i,
                visibility: visibility as unknown as number,
                sampler: { type },
              };
            }

            const { visibility, type } = binding;
            return {
              binding: i,
              visibility: visibility as unknown as number,
              buffer: {
                type,
                ...(binding.dynamic ? { hasDynamicOffset: true } : {}),
                ...(binding.size ? { minBindingSize: binding.size } : {}),
              },
            };
          })
          .filter((_, i) => used(group[i])),
      }));
    return {
      createPipelineBuilder,
      useSymbols: (next: Set<string> | undefined) => {
        symbols = next;
      },
      layoutKey: () => JSON.stringify(layoutDescriptors()),
      bindingGroupLayouts: () =>
        layoutDescriptors().map((descriptor) =>
          device.createBindGroupLayout(descriptor)
        ),
      bindingGroups: (pipeline: GPURenderPipeline | GPUComputePipeline) =>
        bindings.map((group, i) =>
          device.createBindGroup({
            layout: pipeline.getBindGroupLayout(i),
            entries: group
              .map((binding, i): GPUBindGroupEntry | undefined => {
                if (!used(binding)) return;
                if (binding.kind === 'texture') {
                  const { texture, dimension } = binding;
                  return {
                    binding: i,
                    resource: texture.createView({ dimension }),
                  };
                }
                if (binding.kind === 'storageTexture') {
                  const { texture, dimension } = binding;
                  return {
                    binding: i,
                    resource: texture.createView({ dimension }),
                  };
                }

                if (binding.kind === 'sampler') {
                  const { sampler } = binding;
                  return { binding: i, resource: sampler };
                }

                const { buffer } = binding;
                return {
                  binding: i,
                  resource: {
                    buffer,
                    ...(binding.size ? { size: binding.size } : {}),
                    ...(binding.offset ? { offset: binding.offset } : {}),
                  },
                };
              })
              .filter((entry): entry is GPUBindGroupEntry => !!entry),
          })
        ),
    };
  };

  const pipelineSources = new WeakMap<
    GPURenderPipeline | GPUComputePipeline,
    string
  >();
  const computeVariants = new LRUCache<GPUComputePipeline>(96);
  const renderVariants = new LRUCache<GPURenderPipeline>(24);
  // A resize rebinds both banks. The full transport profile already prepares
  // 96 asynchronous entries plus synchronous helpers. Allow source variants
  // that link to the same native pipeline to survive the entire sweep.
  const linkedModules = new LRUCache<ReturnType<typeof linkComputeModule>>(
    import.meta.env.DEV && import.meta.env.VITE_LINK_CACHE_CONTROL === '1'
      ? computeVariants.capacity
      : 160
  );
  const pendingCompute = new Map<string, Promise<GPUComputePipeline>>();
  // A key-only shadow compares the same requests across budget and growth
  // decisions without running the expensive linker twice.
  const linkControl = profiling.enabled ? new LRUCache<boolean>(96) : undefined;
  const renderPipeline = (
    x: RenderPipelineDescriptor,
    prev?: GPURenderPipeline
  ): RenderPipelineBuilderResult => {
    const {
      createPipelineBuilder,
      bindingGroupLayouts,
      bindingGroups,
      layoutKey,
    } = createBindingBuilder();

    const fragmentCode = x.fragmentShader?.(
      createPipelineBuilder(
        GPUShaderStage.FRAGMENT as unknown as GPUShaderStage
      )
    );
    const vertexCode = x.vertexShader(
      createPipelineBuilder(GPUShaderStage.VERTEX as unknown as GPUShaderStage)
    );
    const key = JSON.stringify([
      fragmentCode,
      vertexCode,
      x.fragment,
      x.vertex,
      x.primitive,
      x.depthStencil,
      x.multisample,
      x.fragmentPresentationFormatTarget,
      layoutKey(),
    ]);
    if (prev && pipelineSources.get(prev) === key)
      return { pipeline: prev, bindGroups: bindingGroups(prev) };
    const cached = renderVariants.get(key);
    if (cached) return { pipeline: cached, bindGroups: bindingGroups(cached) };
    const fragmentShaderModule = fragmentCode
      ? device.createShaderModule({ code: fragmentCode })
      : undefined;
    const vertexShaderModule = device.createShaderModule({ code: vertexCode });
    const d: any = {
      layout: device.createPipelineLayout({
        bindGroupLayouts: bindingGroupLayouts(),
      }),
      vertex: {
        module: vertexShaderModule,
        ...x.vertex,
      },
      ...omit(x, ['vertex']),
    };

    if (fragmentShaderModule) {
      d.fragment = {
        module: fragmentShaderModule,
        targets: x.fragment?.targets ?? [
          {
            format: presentationFormat,
            ...x.fragmentPresentationFormatTarget,
          },
        ],
      };
    }

    const pipeline = device.createRenderPipeline(
      d as GPURenderPipelineDescriptor
    );
    pipelineSources.set(pipeline, key);
    renderVariants.set(key, pipeline);
    return { pipeline, bindGroups: bindingGroups(pipeline) };
  };

  type ComputePipelineDescriptor = {
    shader: (builder: PipelineBuilder) => string;
  } & Omit<GPUProgrammableStage, 'module'>;
  type ComputePipelineBuilderResult = {
    pipeline: GPUComputePipeline;
    bindGroups: GPUBindGroup[];
  };
  const computeDefinition = (x: ComputePipelineDescriptor) => {
    const {
      createPipelineBuilder,
      bindingGroupLayouts,
      bindingGroups,
      useSymbols,
      layoutKey,
    } = createBindingBuilder();

    const source = x.shader(
      createPipelineBuilder(GPUShaderStage.COMPUTE as unknown as GPUShaderStage)
    );
    const moduleKey = (x.entryPoint ?? 'main') + '\0' + source;
    if (linkControl) {
      profiling.count('shader.requests', 1);
      if (!linkControl.get(moduleKey)) {
        profiling.count('shader.missesAt96', 1);
        linkControl.set(moduleKey, true);
      }
    }
    const module =
      linkedModules.get(moduleKey) ??
      linkedModules.set(
        moduleKey,
        profiling.sync('shader.link', () =>
          linkComputeModule(source, x.entryPoint ?? 'main')
        )
      );
    const code = module.code;
    if (/\bpointPool\s*:\s*PointPool\b/.test(code)) {
      const count = (code.match(/\bvar\s*<\s*storage\b/g) ?? []).length;
      if (count > device.limits.maxStorageBuffersPerShaderStage)
        throw new Error(
          `${x.entryPoint ?? 'main'} needs ${count} storage buffers. The device supports ${device.limits.maxStorageBuffersPerShaderStage} per shader stage.`
        );
      pointPoolStorageBindings = Math.max(
        pointPoolStorageBindings,
        count -
          Number(/\bpointPoolPage\s*:/.test(code)) -
          Number(/\bpointPoolOptical\s*:/.test(code))
      );
    }
    useSymbols(module.symbols);
    const key =
      JSON.stringify([x.entryPoint ?? 'main', x.constants ?? {}, layoutKey()]) +
      code;
    return {
      key,
      bindingGroups,
      descriptor: (): GPUComputePipelineDescriptor => ({
        layout: device.createPipelineLayout({
          bindGroupLayouts: bindingGroupLayouts(),
        }),
        compute: { module: device.createShaderModule({ code }), ...x },
      }),
    };
  };
  const computePipeline = (
    x: ComputePipelineDescriptor,
    prev?: GPUComputePipeline
  ): ComputePipelineBuilderResult => {
    const definition = computeDefinition(x);
    const pipeline =
      prev && pipelineSources.get(prev) === definition.key
        ? prev
        : (computeVariants.get(definition.key) ??
          device.createComputePipeline(definition.descriptor()));
    pipelineSources.set(pipeline, definition.key);
    computeVariants.set(definition.key, pipeline);
    return { pipeline, bindGroups: definition.bindingGroups(pipeline) };
  };
  const computePipelineAsync = async (
    x: ComputePipelineDescriptor,
    prev?: GPUComputePipeline,
    onCompile?: () => void,
    signal?: AbortSignal
  ): Promise<ComputePipelineBuilderResult> => {
    signal?.throwIfAborted();
    const definition = computeDefinition(x);
    let pipeline = prev;
    if (!pipeline || pipelineSources.get(pipeline) !== definition.key) {
      pipeline = await awaitAbortable(
        prepareDefinition(definition, onCompile),
        signal
      );
    }
    signal?.throwIfAborted();
    pipelineSources.set(pipeline, definition.key);
    return { pipeline, bindGroups: definition.bindingGroups(pipeline) };
  };
  const compileCompute = async (descriptor: GPUComputePipelineDescriptor) => {
    try {
      return await device.createComputePipelineAsync(descriptor);
    } catch (error) {
      let messages: GPUCompilationMessage[] = [];
      try {
        messages = Array.from(
          (await descriptor.compute.module.getCompilationInfo()).messages
        ).filter((message) => message.type === 'error');
      } catch {
        // A lost device may prevent compilation diagnostics too.
      }
      if (messages.length)
        throw new Error(
          `Shader ${descriptor.compute.entryPoint ?? 'main'} failed: ` +
            messages
              .map((m) => `line ${m.lineNum}:${m.linePos}: ${m.message}`)
              .join('\n'),
          { cause: error }
        );
      throw error;
    }
  };

  const prepareDefinition = async (
    definition: ReturnType<typeof computeDefinition>,
    onCompile?: () => void
  ) => {
    const cached = computeVariants.get(definition.key);
    if (cached) return cached;
    let pending = pendingCompute.get(definition.key);
    if (!pending) {
      onCompile?.();
      pending = compileCompute(definition.descriptor()).then((pipeline) => {
        pipelineSources.set(pipeline, definition.key);
        computeVariants.set(definition.key, pipeline);
        return pipeline;
      });
      pendingCompute.set(definition.key, pending);
    }
    try {
      return await pending;
    } finally {
      if (pendingCompute.get(definition.key) === pending)
        pendingCompute.delete(definition.key);
    }
  };
  const reactiveComputePipeline = (x: ComputePipelineDescriptor) => {
    // Shader definitions can react to a resize without submitting synchronous
    // native compilation from a Solid update. Renderers prepare large kernels
    // explicitly at the next frame boundary; small standalone callers retain
    // the synchronous getter for compatibility.
    const definition = createMemo(() => computeDefinition(x));
    let previous: GPUComputePipeline | undefined;
    let bound: ReturnType<typeof definition> | undefined;
    let result: [GPUComputePipeline, GPUBindGroup[]];
    const get = () => {
      const next = definition();
      if (!previous || pipelineSources.get(previous) !== next.key) {
        previous =
          computeVariants.get(next.key) ??
          device.createComputePipeline(next.descriptor());
        pipelineSources.set(previous, next.key);
        computeVariants.set(next.key, previous);
        bound = undefined;
      }
      if (bound !== next) {
        result = [previous, next.bindingGroups(previous)];
        bound = next;
      }
      return result;
    };
    return Object.assign(get, {
      async prepare(onCompile?: () => void, signal?: AbortSignal) {
        signal?.throwIfAborted();
        const next = definition();
        if (previous && pipelineSources.get(previous) === next.key) return;
        previous = await awaitAbortable(
          prepareDefinition(next, onCompile),
          signal
        );
        pipelineSources.set(previous, next.key);
        bound = undefined;
      },
    });
  };

  type ComputeRunnerParams = {
    workgroups: [number, number, number];
  } & GPUComputePassDescriptor;
  const computePipelineRunner = (
    x: ComputePipelineDescriptor & { params: ComputeRunnerParams }
  ) => {
    const computePipeline = reactiveComputePipeline(x);
    return (
      encoder: GPUCommandEncoder,
      runParams?: Partial<ComputeRunnerParams>
    ) => {
      const params = { ...x.params, ...runParams };
      return computePass(encoder, params, (computePass) => {
        const [_computePipeline, computeBindGroups] = computePipeline();
        computePass.setPipeline(_computePipeline);
        computeBindGroups.forEach((bindGroup, i) =>
          computePass.setBindGroup(i, bindGroup)
        );
        computePass.dispatchWorkgroups(...params.workgroups);
      });
    };
  };

  await getDevice(context);
  return {
    getTimestampHandler,
    profiling,
    mapBuffer,
    writeBuffer,
    writeUint32Buffer,
    writeFloat32Buffer,
    writeVec3fBuffer,
    writeVec2fBuffer,
    reactiveUniformBuffer,
    renderPass,
    computePass,
    renderBundlePass,
    createVertexBuffer,
    createStorageBuffer,
    createUniformBuffer,
    createTexture,
    createBindGroup,
    renderPipeline,
    computePipeline,
    computePipelineAsync,
    reactiveComputePipeline,
    computePipelineRunner,
    device,
    resources,
    tagResource: <T extends GPUBuffer | GPUTexture | GPUQuerySet>(
      resource: T,
      category: Parameters<typeof memory.tag>[1],
      layout?: Parameters<typeof memory.tag>[2]
    ) => {
      memory.tag(resource, category, layout);
      memoryChanged();
      return resource;
    },
    onMemoryChange(listener: () => void) {
      memoryListeners.add(listener);
      return () => memoryListeners.delete(listener);
    },
    requestedLimits,
    pointPoolPagingAvailable: () =>
      pointPoolStorageBindings + 1 <=
      device.limits.maxStorageBuffersPerShaderStage,
    dispose() {
      computeVariants.clear();
      renderVariants.clear();
      linkedModules.clear();
      linkControl?.clear();
      pendingCompute.clear();
      for (const resource of resources) resource.destroy();
      resources.clear();
      memoryListeners.clear();
      if ((context as any)[contextOwner] === device) {
        context.unconfigure();
        delete (context as any)[contextOwner];
      }
      device.destroy();
    },
    get info() {
      return info;
    },
    get lostReason() {
      return lostReason;
    },
    get isCurrent() {
      return !lostReason && (context as any)[contextOwner] === device;
    },
    get memoryBytes() {
      return memory.report().totalBytes;
    },
    get memoryReport() {
      return memory.report();
    },
  };
}
