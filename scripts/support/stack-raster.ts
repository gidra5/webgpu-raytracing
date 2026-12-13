import { nearbyPose } from '../../src/geometryRaster';
import { depthOrder } from './stack-order';
import { inspectChunks } from './stack-inspect';
import { compactMaps, atlasOffsets, readerTables } from './stack-atlas';
import { splitDraws, type LabScene } from './stack-chunks';
import { mat4 } from 'gl-matrix';
import { predictionWGSL, tileWGSL } from './stack-dispatch';
import { onCleanup } from 'solid-js';
import { RASTER_CHUNK_TRIANGLES } from '../../src/rasterChunks';
import type { RasterExperiment } from '../../src/rasterWork';
import { geometryMapShader } from '../../src/shaders/geometryMaps';
import {
  labOptions,
  labSizes,
  stackOffsets,
  labFragment,
  labFinish,
  statWords,
} from './stack-lab';
import { scaledBinLayout } from './adaptive-scale';

export const coldBuilds = new WeakSet<GPUCommandEncoder>();
type Resource = GPUBuffer | GPUTextureView | undefined;
type Scratch = { buffers: GPUBuffer[]; users: number };
type Inspection = {
  counters: GPUBuffer[];
  inspections: WeakSet<GPUCommandEncoder>;
};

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
export function createLabRaster(
  variant: string,
  inspection?: Inspection,
  maxBufferBytes = Infinity
): RasterExperiment {
  const pools = new Set<Scratch>();
  return (ctx) => {
    const { gpu, work, scene, targets, layers, own } = ctx;
    const { device } = gpu;
    const faceOrder = (scene as LabScene).faceOrder;
    const stack = layers > 1 ? labOptions(variant, layers) : undefined;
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
    function fitRows(w: number, h: number) {
      while (Math.max(...labSizes(stack!, w * h, local)) > limit) {
        if (h === 1) throw Error('Stack row exceeds binding limit');
        h = Math.ceil(h / 2);
      }
      return h;
    }
    const rows = targets.map(({ geometry: g }) =>
      stack ? fitRows(g.width, g.height) : g.height
    );
    const layouts = stack?.scaling
      ? targets.map(({ geometry: g }, source) => {
          const mask = scaledBinLayout(
            g.width,
            g.height,
            layers,
            work.projections.filter((p) => p.source === source),
            stack.scale
          ).requests;
          let sparse;
          if (stack.sparse) {
            // Banded visibility can run out of overflow space in just one
            // strip. Size the draw by its busiest set of requested cells.
            let h = stack.fit ? g.height : rows[source];
            for (;;) {
              sparse = stackOffsets(mask, h * g.width);
              const sizes = labSizes(stack, sparse.capacity, local);
              sizes[0] = h * g.width * stack.header;
              if (Math.max(...sizes) <= limit) break;
              if (h === 1) throw Error('Compact row exceeds binding limit');
              h = Math.ceil(h / 2);
            }
            rows[source] = h;
          }
          return { mask, sparse };
        })
      : [];
    let scratch: GPUBuffer[] = [];
    if (stack) {
      const pixels = Math.max(
        ...targets.map((t, i) => t.geometry.width * rows[i])
      );
      const entries = stack.sparse
        ? Math.max(...layouts.map((l) => l.sparse!.capacity))
        : pixels;
      const sizes = labSizes(stack, entries, local);
      sizes[0] = pixels * stack.header;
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
    const extraLayout = (measure: boolean) =>
      stack
        ? device.createBindGroupLayout({
            entries: [
              0,
              ...scratch.map((_, i) => i + 1),
              ...(measure ? [5] : []),
              ...(stack.tilePool ? [6] : []),
              ...(stack.scaling === 3 ? [7] : []),
              ...(stack.temporal || stack.history ? [8] : []),
              ...(stack.order ? [9] : []),
              ...(stack.sparse ? [10] : []),
            ].map((binding) => ({
              binding,
              visibility:
                binding === 9 ? GPUShaderStage.VERTEX : GPUShaderStage.FRAGMENT,
              buffer: {
                type:
                  binding >= 7
                    ? 'read-only-storage'
                    : binding
                      ? 'storage'
                      : 'uniform',
              },
            })),
          })
        : undefined;
    const extra = extraLayout(false);
    const layout = device.createPipelineLayout({
      bindGroupLayouts: extra ? [ctx.bindings, extra] : [ctx.bindings],
    });
    const split = stack?.split ? splitDraws(ctx) : undefined;
    const categories = split ? [0, 1, 2] : [undefined];
    const makeModule = (measure: boolean, category?: number) =>
      device.createShaderModule({
        label: 'Stack lab collection',
        code: stack
          ? labFragment(
              stack,
              scene.materialTextures.length,
              packed,
              local,
              work.direct,
              measure,
              category
            )
          : geometryMapShader(
              scene.materialTextures.length,
              packed,
              local,
              true,
              { direct: work.direct, declarations: '', accepted: '' }
            ),
      });
    const modules = categories.map((c) => makeModule(false, c));
    const order = stack?.nearFirst ? depthOrder(ctx) : undefined;
    const initialize: ((e: GPUCommandEncoder) => void)[] = [];
    const delta =
      stack?.temporal || stack?.history
        ? buffer(64, 'pose change', GPUBufferUsage.UNIFORM)
        : undefined;
    if (delta) own(delta);
    let last: mat4 | undefined,
      lastRevision = -1;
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
      const makeRaster = (module: GPUShaderModule, measure: boolean) =>
        device.createRenderPipeline({
          label: 'Geometry fragment collection',
          layout: measure
            ? device.createPipelineLayout({
                bindGroupLayouts: [ctx.bindings, extraLayout(true)!],
              })
            : layout,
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
      const pipelines = modules.map((m) => makeRaster(m, false));
      const stats =
        stack && inspection ? buffer(statWords * 4, 'inspection') : undefined;
      if (stats) {
        own(stats);
        inspection!.counters.push(stats);
      }
      const audit = stats ? inspectChunks(ctx, source, stats) : undefined;
      const measuredPipelines = stats
        ? categories.map((c) => makeRaster(makeModule(true, c), true))
        : undefined;
      const measuredRaster = measuredPipelines?.[0];
      const makeResolve = (measure: boolean, kind = 'all') => {
        const code = labFinish(
          stack!,
          packed,
          local,
          measure,
          !packed && source !== 0 && !stack!.short,
          kind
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
      const kind = stack?.tiles ? 'large' : 'all';
      const resolve = stack && makeResolve(false, kind),
        inspect = stats && makeResolve(true, kind);
      const small = stack?.tiles && makeResolve(false, 'small'),
        inspectSmall = stats && stack?.tiles && makeResolve(true, 'small');
      const planes = work.projections.flatMap((p, i) =>
        p.source === source ? [{ p, i, group: ctx.group(i, 0) }] : []
      );
      const requests = stack?.scaling
        ? buffer(
            g.width * g.height * (stack.pack ? 8 : 4),
            'requests',
            GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
          )
        : undefined;
      const index = layouts[source]?.sparse?.index;
      const stackIndex = index
        ? buffer(index.byteLength, 'sparse stack offsets')
        : undefined;
      if (stackIndex && index) {
        own(stackIndex);
        device.queue.writeBuffer(stackIndex, 0, index);
      }
      if (requests) {
        own(requests);
        const mask = layouts[source].mask;
        if (stack!.pack) {
          const { words, slices } = atlasOffsets(mask);
          if (slices !== g.depthOrArrayLayers)
            throw Error(
              'Expected ' +
                slices +
                ' compact slices for ' +
                g.label +
                ' but got ' +
                g.depthOrArrayLayers
            );
          if ('packedReaders' in globalThis) {
            const index = gpu.tagResource(
              device.createTexture({
                label: 'Packed geometry addresses',
                size: [g.width, g.height],
                format: 'rg32uint',
                usage:
                  GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
              }),
              'adaptive'
            );
            own(index);
            device.queue.writeTexture(
              { texture: index },
              words,
              { bytesPerRow: 8 * g.width },
              [g.width, g.height]
            );
            readerTables.set(g, index);
          }
          compactMaps.set(g, { layers, mask });
          device.queue.writeBuffer(requests, 0, words);
        } else device.queue.writeBuffer(requests, 0, Uint32Array.from(mask));
      }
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
        const tiles = stack?.tilePool
          ? buffer(4 * Math.ceil((g.width * h) / 64), 'tiles')
          : undefined;
        if (tiles) own(tiles);
        const aux = (
          size: number,
          label: string,
          flags = GPUBufferUsage.STORAGE as number
        ) => {
          let b = buffer(size, label, flags);
          own(b);
          return b;
        };
        const predictions = delta
          ? aux(
              g.width * h * (stack!.history ? 1 : stack!.bins - 1) * 4,
              'prediction'
            )
          : undefined;
        const gx = Math.ceil(g.width / 8),
          gy = Math.ceil(h / 8);
        const workTiles = stack?.tiles
          ? aux(gx * gy * 8, 'work tiles')
          : undefined;
        const args = workTiles
          ? aux(
              24,
              'tile arguments',
              GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT
            )
          : undefined;
        if (args) {
          if (gx * gy > device.limits.maxComputeWorkgroupsPerDimension)
            throw Error('Too many resolve tiles');
          device.queue.writeBuffer(
            args,
            0,
            new Uint32Array([0, 1, 1, 0, 1, 1])
          );
        }
        function dispatch(code: string, label: string, resources: Resource[]) {
          const pipeline = device.createComputePipeline({
            layout: 'auto',
            label,
            compute: { module: device.createShaderModule({ code, label }) },
          });
          const bindings = device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: entries(resources),
          });
          return (e: GPUCommandEncoder) => {
            let pass = e.beginComputePass({ label });
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, bindings);
            pass.dispatchWorkgroups(gx, gy);
            pass.end();
          };
        }
        const classify = args
          ? dispatch(tileWGSL(stack!), 'Resolve tile worklist', [
              params,
              scratch[0],
              workTiles,
              args,
            ])
          : undefined;
        const predict = delta
          ? dispatch(predictionWGSL(stack!, packed), 'Stack reprojection', [
              params,
              stack!.history && !stack!.warpBound ? undefined : work.domains,
              tail(g, 0),
              delta,
              predictions,
              ...(stack!.scaling ? [requests] : []),
            ])
          : undefined;

        const makeGroup = (layout: GPUBindGroupLayout, measure: boolean) =>
          device.createBindGroup({
            layout,
            entries: entries([
              params,
              scratch[0],
              scratch[1],
              scratch[2],
              scratch[3],
              measure ? stats : undefined,
              tiles,
              stack?.scaling === 3 ? requests : undefined,
              predictions,
              faceOrder,
              stackIndex,
            ]),
          });
        const group = extra && makeGroup(extra, false),
          measuredGroup =
            measuredRaster &&
            makeGroup(measuredRaster.getBindGroupLayout(1), true);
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
              stack?.grouped || (measure && !stack?.history)
                ? predictions
                : undefined,
              requests,
              workTiles,
              faceOrder,
              stackIndex,
            ]),
          });
        const normal = resolve && bind(resolve, false),
          measured = inspect && bind(inspect, true);
        const normalSmall = small && bind(small, false),
          measuredSmall = inspectSmall && bind(inspectSmall, true);
        if (predict) initialize.push(predict);
        commands.push((e) => {
          const measure = !!measured && inspection!.inspections.has(e);
          if (stack) {
            e.clearBuffer(scratch[0], 0, g.width * h * stack.header);
            e.clearBuffer(scratch[2], 0, 1024);
            if (tiles) e.clearBuffer(tiles);
            if (measure && y === 0) {
              e.clearBuffer(stats!);
              audit!(e);
            }
          }
          const pass = e.beginRenderPass({
            label:
              'Geometry fragment collection ' +
              (packed ? 'Secondary' : source ? 'Auxiliary' : 'Main'),
            colorAttachments: output,
            depthStencilAttachment: {
              view: depth.createView(),
              depthClearValue: reverse ? 0 : 1,
              depthLoadOp: 'clear',
              depthStoreOp: 'discard',
            },
          });
          for (let category = 0; category < categories.length; category++) {
            pass.setPipeline(
              (measure ? measuredPipelines! : pipelines)[category]
            );
            if (group) pass.setBindGroup(1, measure ? measuredGroup! : group);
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
                pass.draw(
                  RASTER_CHUNK_TRIANGLES * 3,
                  work.chunks.instanceCount
                );
              else if (split)
                pass.drawIndirect(split.buffer, (i * 3 + category) * 16);
              else pass.drawIndirect(work.arguments, work.offset(i));
            }
          }
          pass.end();
          if (resolve && normal) {
            if (args) {
              e.clearBuffer(args, 0, 4);
              e.clearBuffer(args, 12, 4);
              classify!(e);
              if (measure && y === 0) {
                e.copyBufferToBuffer(args, 0, stats!, 1119 * 4, 4);
                e.copyBufferToBuffer(args, 12, stats!, 1120 * 4, 4);
              }
            }
            const c = e.beginComputePass({
              label:
                'Geometry stack resolve ' +
                (packed ? 'Secondary' : source ? 'Auxiliary' : 'Main'),
            });
            c.setPipeline(measure ? inspect! : resolve);
            c.setBindGroup(0, measure ? measured! : normal);
            if (args) {
              c.dispatchWorkgroupsIndirect(args, 12);
              c.setPipeline(measure ? inspectSmall! : small!);
              c.setBindGroup(0, measure ? measuredSmall! : normalSmall!);
              c.dispatchWorkgroupsIndirect(args, 0);
            } else c.dispatchWorkgroups(gx, gy);
            c.end();
          }
        });
      }
    }
    return (encoder, pose, revision) => {
      if (delta) {
        const m = mat4.create();
        if (
          last &&
          lastRevision === revision &&
          !coldBuilds.has(encoder) &&
          (!stack?.history || nearbyPose(last, pose))
        )
          mat4.multiply(m, pose as mat4, mat4.invert(m, last));
        else m[15] = 0;
        last = mat4.clone(pose as mat4);
        lastRevision = revision;
        device.queue.writeBuffer(delta, 0, new Float32Array(m));
      }
      work.encode(
        encoder,
        0,
        [],
        work.beginFrame(pose, revision),
        undefined,
        0,
        true
      );
      order?.(encoder);
      split?.encode(encoder);
      for (const run of initialize) run(encoder);
      for (const run of commands) run(encoder);
    };
  };
}
