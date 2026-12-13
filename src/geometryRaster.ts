import { onCleanup } from 'solid-js';
import { RASTER_CHUNK_TRIANGLES } from './rasterChunks';
import type { RasterExperiment } from './rasterWork';
import { geometryMapShader } from './shaders/geometryMaps';
import {
  depthFinish,
  stackFragment,
  stackLayout,
} from './shaders/fragmentStack';

type Context = Parameters<RasterExperiment>[0];
type Resource = GPUBuffer | GPUTextureView | undefined;
type Scratch = { buffers: GPUBuffer[]; users: number };
type Inspection = {
  counters: GPUBuffer[];
  inspections: WeakSet<GPUCommandEncoder>;
};

export function stackSizes(
  pixels: number,
  inline: number,
  extra: number,
  local: boolean
) {
  const nodes = Math.max(1024, pixels * extra);
  return [
    pixels * 8,
    pixels * inline * 8,
    1024 + nodes * 12,
    ...(local ? [(pixels * inline + nodes) * 64] : []),
  ];
}

// GPU address limits apply to each binding separately. Keep the viewport fixed
// and restrict only the scissor when an atlas needs multiple strips.
export function stackRows(
  width: number,
  height: number,
  inline: number,
  extra: number,
  local: boolean,
  limit: number
) {
  let rows = height;
  while (Math.max(...stackSizes(rows * width, inline, extra, local)) > limit) {
    if (rows === 1)
      throw Error('Fragment stack row exceeds the GPU buffer limit.');
    rows = Math.ceil(rows / 2);
  }
  return rows;
}
const slice = (texture: GPUTexture, layer = 0) =>
  texture.createView({
    dimension: '2d',
    baseArrayLayer: layer,
    arrayLayerCount: 1,
  });
const tail = (texture?: GPUTexture, start = 1) =>
  texture?.createView({ dimension: '2d-array', baseArrayLayer: start });
function entries(resources: Resource[]): GPUBindGroupEntry[] {
  return resources.flatMap((r, binding) =>
    r ? [{ binding, resource: r instanceof GPUBuffer ? { buffer: r } : r }] : []
  );
}

// The Forward and additional maps run serially. A lease keeps their common
// scratch alive until both reactive owners have released it.
export function createStackRaster(
  variant: 'Stack' | 'Wide' = 'Stack',
  inspection?: Inspection,
  maxBufferBytes = Infinity
): RasterExperiment {
  const pools = new Set<Scratch>();
  return (ctx) => {
    const { gpu, work, scene, targets, layers, own } = ctx;
    const { device } = gpu;
    const stack = layers > 1 ? stackLayout(layers, variant) : undefined;
    const buffer = (
      size: number,
      label: string,
      usage: number = GPUBufferUsage.STORAGE
    ) => {
      return gpu.tagResource(
        device.createBuffer({
          size,
          label: 'Fragment stack ' + label,
          usage: usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        }),
        'adaptive'
      );
    };
    if (work.chunks.instanceCount * RASTER_CHUNK_TRIANGLES > 0xffffffff)
      throw Error('Too many raster chunks for a fragment identifier.');
    const local = !!targets[0].local,
      packed = !targets[0].identities;
    const limit = Math.min(
      maxBufferBytes,
      device.limits.maxBufferSize,
      device.limits.maxStorageBufferBindingSize
    );
    const rows = targets.map(({ geometry: g }) =>
      stack
        ? stackRows(g.width, g.height, stack.inline, stack.extra, local, limit)
        : g.height
    );
    let scratch: GPUBuffer[] = [];
    if (stack) {
      const pixels = Math.max(
        ...targets.map((t, i) => t.geometry.width * rows[i])
      );
      const sizes = stackSizes(pixels, stack.inline, stack.extra, local);
      let pool = [...pools].find(
        (p) =>
          p.buffers.length === sizes.length &&
          sizes.every((size, i) => size <= p.buffers[i].size)
      );
      if (!pool) {
        pool = { buffers: [], users: 0 };
        try {
          sizes.forEach((size, i) =>
            pool!.buffers.push(
              buffer(
                size,
                ['headers', 'inline hits', 'overflow hits', 'visibility'][i]
              )
            )
          );
        } catch (error) {
          pool.buffers.forEach((b) => b.destroy());
          throw error;
        }
        pools.add(pool);
      }
      scratch = pool.buffers;
      pool.users++;
      onCleanup(() => {
        if (--pool.users === 0) {
          pools.delete(pool);
          pool.buffers.forEach((b) => b.destroy());
        }
      });
    }
    const extra = stack
      ? device.createBindGroupLayout({
          entries: [0, ...scratch.map((_, i) => i + 1)].map((binding) => ({
            binding,
            visibility: GPUShaderStage.FRAGMENT,
            buffer: { type: binding ? 'storage' : 'uniform' },
          })),
        })
      : undefined;
    const layout = device.createPipelineLayout({
      bindGroupLayouts: extra ? [ctx.bindings, extra] : [ctx.bindings],
    });
    const module = device.createShaderModule({
      label: 'Geometry fragments',
      code: stack
        ? stackFragment(
            scene.materialTextures.length,
            packed,
            stack.inline,
            local,
            work.direct
          )
        : geometryMapShader(
            scene.materialTextures.length,
            packed,
            local,
            true,
            { direct: work.direct, declarations: '', accepted: '' }
          ),
    });
    const commands: ((encoder: GPUCommandEncoder) => void)[] = [];
    for (const [
      source,
      { geometry: g, identities, depth, local: models },
    ] of targets.entries()) {
      const reverse = packed || source === 0;
      const colors = [
        g,
        ...(identities ? [identities] : []),
        ...(models ? Array<GPUTexture>(4).fill(models) : []),
      ];
      const pipeline = device.createRenderPipeline({
        label: 'Geometry fragment collection',
        layout,
        vertex: { module, entryPoint: 'vertex' },
        fragment: {
          module,
          entryPoint: 'fragment',
          targets: colors.map((t) => ({ format: t.format })),
        },
        depthStencil: {
          format: depth.format,
          depthWriteEnabled: true,
          depthCompare: reverse ? 'greater' : 'less',
        },
      });
      const stats = stack && inspection ? buffer(16, 'inspection') : undefined;
      if (stats) {
        own(stats);
        inspection!.counters.push(stats);
      }
      const makeResolve = (measure: boolean) => {
        const common = `const K=${layers}u;const INVALID=0xffffffffu;struct Params{size:vec2u,index:u32,phase:u32}`;
        const code = depthFinish(
          common,
          packed,
          stack,
          measure,
          !packed && source !== 0,
          local
        );
        return device.createComputePipeline({
          label: 'Resolve geometry stack',
          layout: 'auto',
          compute: {
            module: device.createShaderModule({ code }),
            entryPoint: measure ? 'measureStack' : 'finish',
          },
        });
      };
      const resolve = stack && makeResolve(false),
        inspect = stats && makeResolve(true);
      const planes = work.projections.flatMap((p, i) =>
        p.source === source ? [{ p, i, group: ctx.group(i, 0) }] : []
      );
      for (let y = 0; y < g.height; y += rows[source]) {
        const h = Math.min(rows[source], g.height - y);
        const params = stack
          ? buffer(16, 'region', GPUBufferUsage.UNIFORM)
          : undefined;
        if (params) {
          own(params);
          device.queue.writeBuffer(
            params,
            0,
            new Uint32Array([g.width, h, source, y])
          );
        }
        const group =
          extra &&
          device.createBindGroup({
            layout: extra,
            entries: entries([params, ...scratch]),
          });
        const output = colors.map(
          (t, i): GPURenderPassColorAttachment => ({
            view: slice(t, t === models ? i - (packed ? 1 : 2) : 0),
            loadOp: y ? 'load' : 'clear',
            storeOp: 'store',
            clearValue:
              t === identities
                ? [0xffffffff, 0xffffffff, 0, 0]
                : t.format === 'rgba32uint'
                  ? [0, 0xffffffff, 0xffffffff, 0]
                  : [0, 0, 0, 0],
          })
        );
        const bind = (pipeline: GPUComputePipeline, measure: boolean) =>
          device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: entries([
              params,
              scratch[0],
              scratch[1],
              scratch[2],
              work.domains,
              work.chunks.chunks,
              work.chunks.instances,
              scene.facesBuffer,
              scene.modelsBuffer,
              work.inverse,
              slice(g),
              tail(g),
              tail(identities),
              measure ? stats : undefined,
              scratch[3],
              tail(models, 4),
            ]),
          });
        const normal = resolve && bind(resolve, false),
          measured = inspect && bind(inspect, true);
        commands.push((e) => {
          const measure = !!measured && inspection!.inspections.has(e);
          if (stack) {
            e.clearBuffer(scratch[0], 0, g.width * h * 8);
            e.clearBuffer(scratch[2], 0, 1024);
            if (measure && y === 0) e.clearBuffer(stats!);
          }
          const pass = e.beginRenderPass({
            label: 'Geometry fragment collection',
            colorAttachments: output,
            depthStencilAttachment: {
              view: depth.createView(),
              depthClearValue: reverse ? 0 : 1,
              depthLoadOp: 'clear',
              depthStoreOp: 'discard',
            },
          });
          pass.setPipeline(pipeline);
          if (group) pass.setBindGroup(1, group);
          for (const {
            p,
            i,
            group: [bindings, offset],
          } of planes) {
            const top = Math.max(y, p.y),
              bottom = Math.min(y + h, p.y + p.height);
            if (top >= bottom) continue;
            pass.setBindGroup(0, bindings, [offset]);
            pass.setViewport(p.x, p.y, p.width, p.height, 0, 1);
            pass.setScissorRect(p.x, top, p.width, bottom - top);
            if (work.direct)
              pass.draw(RASTER_CHUNK_TRIANGLES * 3, work.chunks.instanceCount);
            else pass.drawIndirect(work.arguments, work.offset(i));
          }
          pass.end();
          if (resolve && normal) {
            const c = e.beginComputePass({ label: 'Geometry stack resolve' });
            c.setPipeline(measure ? inspect! : resolve);
            c.setBindGroup(0, measure ? measured! : normal);
            c.dispatchWorkgroups(Math.ceil(g.width / 8), Math.ceil(h / 8));
            c.end();
          }
        });
      }
    }
    return (encoder, pose, revision) => {
      work.encode(
        encoder,
        0,
        [],
        work.beginFrame(pose, revision),
        undefined,
        0,
        true
      );
      for (const run of commands) run(encoder);
    };
  };
}

// Per-projection state is shared by all layers. Only benchmark comparators
// can request a previous-layer texture through the optional binding.
export function geometryEncoder(
  base: Omit<Context, 'bindings' | 'group'>,
  configs: GPUBuffer[],
  experiment?: RasterExperiment,
  raster = createStackRaster()
) {
  const { gpu, scene, work, layers, targets, own } = base,
    { device } = gpu;
  const packed = !targets[0].identities;
  const compare =
    import.meta.env.DEV && !!experiment && layers > 1 && !work.direct;
  const passes = compare ? layers : 1;
  const words = new Uint32Array(work.projections.length * passes * 64);
  work.projections.forEach((p, i) => {
    for (let l = 0; l < passes; l++)
      words.set(
        [p.kind === 0 ? 4 : p.kind - 1, l, p.x, p.y],
        (i * passes + l) * 64
      );
  });
  const params = gpu.tagResource(
    device.createBuffer({
      label: 'Geometry projection parameters',
      size: words.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    }),
    'frameImages'
  );
  own(params);
  device.queue.writeBuffer(params, 0, words);
  const sampler = device.createSampler({
    minFilter: 'linear',
    magFilter: 'linear',
    mipmapFilter: 'linear',
  });
  const placeholder = compare
    ? gpu.tagResource(
        device.createTexture({
          label: 'Benchmark empty layer',
          size: [1, 1],
          format: targets[0].geometry.format,
          usage: GPUTextureUsage.TEXTURE_BINDING,
        }),
        'diagnostics'
      )
    : undefined;
  if (placeholder) own(placeholder);
  const count = scene.materialTextures.length;
  const layout: GPUBindGroupLayoutEntry[] = [];
  for (let binding = 0; binding < 12 + count; binding++) {
    if (binding === 6 && !compare) continue;
    layout.push({
      binding,
      visibility:
        binding >= 9 + count
          ? GPUShaderStage.VERTEX
          : GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
      ...(binding < 4 || binding >= 9 + count
        ? { buffer: { type: 'read-only-storage' as const } }
        : binding === 4 || binding === 5 || binding === 8
          ? {
              buffer: {
                type: 'uniform' as const,
                ...(binding === 8
                  ? { hasDynamicOffset: true, minBindingSize: 16 }
                  : {}),
              },
            }
          : binding === 7
            ? { sampler: { type: 'filtering' as const } }
            : {
                texture: {
                  sampleType:
                    binding === 6
                      ? packed
                        ? ('uint' as const)
                        : ('unfilterable-float' as const)
                      : ('float' as const),
                  viewDimension:
                    binding === 6 ? ('2d' as const) : ('2d-array' as const),
                },
              }),
    });
  }
  const bindings = device.createBindGroupLayout({ entries: layout });
  const textures = scene.materialTextures.map((t) =>
    t.createView({ dimension: '2d-array' })
  );
  const ctx: Context = {
    ...base,
    bindings,
    group: (i, l, candidate = work.candidates(0)) => {
      const source = targets[work.projections[i].source].geometry;
      const previous = placeholder
        ? l
          ? slice(source, l - 1)
          : placeholder.createView()
        : undefined;
      return [
        device.createBindGroup({
          layout: bindings,
          entries: [
            ...entries([
              scene.facesBuffer,
              scene.modelsBuffer,
              scene.uvsBuffer,
              scene.materialsBuffer,
              configs[i],
              work.inverse,
              previous,
              undefined,
              undefined,
              ...textures,
              work.chunks.chunks,
              work.chunks.instances,
              candidate,
            ]),
            { binding: 7, resource: sampler },
            { binding: 8, resource: { buffer: params, size: 16 } },
          ],
        }),
        (i * passes + l) * 256,
      ];
    },
  };
  const encode = (compare ? experiment!(ctx) : undefined) ?? raster(ctx);
  if (!encode) throw Error('Cannot create geometry rasterizer.');
  return encode;
}
