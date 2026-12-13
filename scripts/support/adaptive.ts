import { geometryGrid } from '../../src/geometryGrid';
import { compactMaps } from './stack-atlas';
import { createLabRaster } from './stack-raster';
import { labOptions } from './stack-lab';
import { stackLayout } from '../../src/shaders/fragmentStack';
import { createStackRaster, stackSizes } from '../../src/geometryRaster';
import { scaledBinLayout } from './adaptive-scale';
import { markLayout, compactMarks, type MarkMode } from './adaptive-marks';
import {
  depthRefine,
  depthFinish,
  type DepthPolicy,
} from './adaptive-depth-only';
import { RASTER_CHUNK_TRIANGLES } from '../../src/rasterChunks';
import { mat4 } from 'gl-matrix';
import { geometryMapShader } from '../../src/shaders/geometryMaps';
import type { RasterExperiment } from '../../src/rasterWork';
import { binShaders } from './adaptive-shaders';

export function depthTuning(variant: string) {
  const kind = variant.slice(0, -1);
  const option = [
    'Fast',
    'Stats',
    'Gather',
    'Planes',
    'Cull',
    'Focus',
    'Scaled',
    'Guard',
    'Fine',
    'Stack',
    'Wide',
  ] as const;
  return option.find((suffix) => kind.endsWith(suffix));
}

export type AdaptiveMode = 'A1' | 'A2' | 'B1' | 'B2';
type Context = Parameters<RasterExperiment>[0];
type Target = Context['targets'][number];
type Binding = GPUBuffer | GPUTextureView | undefined;
type Command = (e: GPUCommandEncoder) => void;

export function requirements(
  k: number,
  pixels: number,
  local: boolean,
  fragment = true,
  compact = false,
  hybrid = false,
  tuning?: ReturnType<typeof depthTuning>
) {
  const stack = stackLayout(k, tuning);
  if (stack) {
    const [bins, candidates, status, visibility = 0] = stackSizes(
      pixels,
      stack.inline,
      stack.extra,
      local
    );
    return { bins, candidates, status, saved: visibility, spill: 0 };
  }
  const b = Math.ceil(k / 2),
    record = local ? 96 : 32;
  if (compact)
    return {
      bins: pixels * b * (hybrid ? 36 : 20),
      candidates: pixels * k * 4,
      saved: 0,
      status: pixels * 8,
      spill: 0,
    };
  // Keep one inline hit per bin. Pool the remaining slots across depths and
  // pixels so a crowded interval can use space left by empty neighbors.
  const extra = fragment
    ? Math.max(1024, Math.ceil((pixels * Math.max(b, 6)) / 256) * 256)
    : 0;
  return {
    bins: pixels * b * 28,
    candidates: (fragment ? pixels * b + extra : pixels * b * 2) * record,
    saved: pixels * k * record,
    status: pixels * 8,
    spill: fragment ? 1024 + extra * 4 : 0,
  };
}

/** One benchmark run owns both map factories. Their three atlas builds run in
 * sequence, so allocate scratch once at the largest requested size. */
export function adaptiveExperiment(
  mode: AdaptiveMode,
  metrics = false,
  maxRows = 1,
  neighbors = true,
  boundedRounds = 2,
  policy?: DepthPolicy,
  upper = false,
  marking?: MarkMode,
  tuning?: ReturnType<typeof depthTuning>,
  lab?: string,
  maxBufferBytes = Infinity
) {
  const strict = mode.endsWith('2'),
    atomic = mode.startsWith('A');
  if (policy && mode !== 'A1')
    throw Error('Depth-only discovery requires bounded fragment mode');
  const compact = !!policy;
  const scaled = tuning === 'Scaled' || tuning === 'Guard';
  if (scaled && marking) throw Error('Scaling requires unmarked discovery');
  const requested = new Map<GPUTexture, () => Uint16Array>();
  const fast = !!tuning;
  const backward = fast && tuning !== 'Fast' && tuning !== 'Stats';
  const population = tuning === 'Stats';
  if (fast && policy !== 'compact')
    throw Error('Tuning requires compact depth discovery');
  const hybrid = marking === 'hybrid';
  const sizes = { ...requirements(2, 0, false), marks: 0, scan: 0, stream: 0 };
  const pool = new Map<keyof typeof sizes, GPUBuffer>();
  const counters: GPUBuffer[] = [];
  const inspections = new WeakSet<GPUCommandEncoder>();
  const fallback: string[] = [];
  const native = lab?.split('+').includes('native');
  const stack = native
    ? createStackRaster(
        'Stack',
        metrics ? { counters, inspections } : undefined,
        maxBufferBytes,
        lab?.includes('+spillonly') ? labOptions(lab, 8).margin : 0
      )
    : lab
      ? createLabRaster(
          lab,
          metrics ? { counters, inspections } : undefined,
          maxBufferBytes
        )
      : tuning === 'Stack' || tuning === 'Wide'
        ? createStackRaster(
            tuning,
            metrics ? { counters, inspections } : undefined,
            maxBufferBytes
          )
        : undefined;
  const attach: RasterExperiment = (ctx) => {
    const { gpu, work, targets, layers: k, own } = ctx,
      { device } = gpu;
    const limits = device.limits;
    if (
      (compact &&
        ((!stack && targets.some((t) => t.local)) ||
          work.chunks.instanceCount * RASTER_CHUNK_TRIANGLES > 0xffffffff)) ||
      (!atomic && !device.features.has('depth32float-stencil8')) ||
      limits.maxStorageBuffersPerShaderStage < 10 ||
      limits.maxBindGroups < 2 ||
      targets.some(
        (t) =>
          t.depth.format !== 'depth32float' ||
          (t.local && limits.maxColorAttachmentBytesPerSample < 96)
      )
    ) {
      fallback.push('device features or attachment limits');
      return;
    }
    const masks = targets.map((t, i) =>
      markLayout(
        marking,
        work.chunks.instanceCount,
        work.projections.filter((p) => p.source === i).length,
        t.geometry.width * t.geometry.height,
        work.candidates(0).size
      )
    );
    // CPU request masks for dense runs are constructed only during untimed
    // inspection. Scaled discovery also needs the prefix offsets on the GPU.
    const grids = targets.map(({ geometry: g }, i) => {
      const layout = () =>
        scaledBinLayout(
          g.width,
          g.height,
          k,
          work.projections.filter((p) => p.source === i),
          lab ? labOptions(lab, k).scale : 0.75,
          tuning === 'Guard'
        );
      const grid = scaled ? layout() : undefined;
      if (metrics) requested.set(g, () => (grid ?? layout()).requests);
      return grid;
    });
    if (native) {
      for (const [i, target] of targets.entries()) {
        const g = target.geometry;
        const grid = geometryGrid(
          g.width,
          g.height,
          k,
          work.projections.filter((p) => p.source === i),
          labOptions(lab!, k).scale
        );
        if (!grid || target.local)
          throw Error(
            'Native comparison requires a scaled cache without visibility'
          );
        target.grid = grid;
        compactMaps.set(g, { layers: k, mask: grid.mask });
      }
    }
    if (stack) return stack(ctx);
    const needed = targets.map((t, i) => ({
      ...masks[i].storage,
      ...requirements(
        k,
        t.geometry.width * t.geometry.height,
        !!t.local,
        atomic,
        compact,
        hybrid
      ),
      ...(grids[i]
        ? {
            bins: Math.max(20, grids[i].bins * 20),
            candidates: Math.max(8, grids[i].bins * 8),
          }
        : {}),
    }));
    if (
      masks.some((m) => m.words * 32 * m.planes > 0x7fffffff) ||
      needed.some(
        (s) =>
          Math.max(...Object.values(s)) >
          Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize)
      )
    ) {
      fallback.push('scratch binding size');
      return;
    }
    for (const n of needed)
      for (const key of Object.keys(n) as (keyof typeof sizes)[])
        sizes[key] = Math.max(n[key], sizes[key]);
    function buffer(
      size: number,
      label: string,
      usage: number = GPUBufferUsage.STORAGE
    ) {
      const r = gpu.tagResource(
        device.createBuffer({
          label: 'Adaptive ' + label,
          size,
          usage: usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        }),
        'adaptive'
      );
      own(r);
      return r;
    }
    const batches = targets.map((t, source) => createBatch(t, source));
    let previous: mat4 | undefined,
      revision = -1;
    const delta = buffer(64, 'pose change', GPUBufferUsage.UNIFORM);
    return (encoder, pose, rev) => {
      const matrix = mat4.create(),
        history = previous && rev === revision;
      if (history)
        mat4.multiply(matrix, pose as mat4, mat4.invert(matrix, previous!));
      device.queue.writeBuffer(delta, 0, new Float32Array(matrix));
      previous = mat4.clone(pose as mat4);
      revision = rev;
      for (const batch of batches) batch(encoder, !!history);
    };

    function createBatch(t: Target, source: number) {
      const { geometry: g, identities, depth, local } = t;
      const { width: w, height: h } = g,
        packed = !identities,
        reverse = packed || !source;
      const b = Math.ceil(k / 2),
        rounds = strict ? k : Math.min(k, boundedRounds);
      const planes = work.projections
        .map((p, i) => ({ ...p, i }))
        .filter((p) => p.source === source);
      // Offset viewports can perturb interpolated depth by a ULP. Reuse
      // the original atlas origin for exact runs to preserve bit parity.
      const rows =
        atomic || strict
          ? 1
          : Math.min(b, Math.floor(limits.maxTextureDimension2D / h), maxRows);
      const maskInfo = masks[source];
      const grid = grids[source];
      const addresses = grid
        ? buffer(grid.address.byteLength, 'scaled bin addresses')
        : undefined;
      if (addresses && grid)
        device.queue.writeBuffer(addresses, 0, grid.address);
      const addressArgs = addresses ? [addresses] : [];
      const shaders = binShaders(
        k,
        packed,
        !!local,
        strict,
        ctx.scene.materialTextures.length,
        rows,
        neighbors,
        atomic,
        upper,
        compact,
        marking,
        maskInfo.words,
        {
          planar:
            tuning === 'Planes' ||
            tuning === 'Fine' ||
            tuning === 'Cull' ||
            tuning === 'Focus',
          backward,
          focus: tuning === 'Focus',
          scaled,
        }
      );
      const params = buffer(256 * 128, 'parameters', GPUBufferUsage.UNIFORM);
      const parameterData = new Uint32Array(128 * 64);
      for (let i = 0; i < 128; i++)
        parameterData.set([w, h, i % 32, Math.floor(i / 32)], i * 64);
      device.queue.writeBuffer(params, 0, parameterData);
      function texture(
        format: GPUTextureFormat,
        label: string,
        width = w,
        height = h * rows,
        layers = 1,
        mipLevelCount = 1,
        storage = false
      ) {
        const r = gpu.tagResource(
          device.createTexture({
            label: 'Adaptive ' + label,
            size: [width, height, layers],
            format,
            mipLevelCount,
            usage:
              GPUTextureUsage.TEXTURE_BINDING |
              (storage
                ? GPUTextureUsage.STORAGE_BINDING
                : GPUTextureUsage.RENDER_ATTACHMENT),
          }),
          'adaptive'
        );
        own(r);
        return r;
      }
      const tx = Math.ceil(w / 8),
        ty = Math.ceil(h / 8);
      const tiles =
        atomic && (!compact || fast)
          ? [0, 1].map(() => {
              const list = buffer(16 + tx * ty * 4, 'unresolved tiles');
              const height = Math.ceil(
                (tx * ty) / limits.maxComputeWorkgroupsPerDimension
              );
              device.queue.writeBuffer(list, 8, new Uint32Array([height, 1]));
              return list;
            })
          : [];
      const indirect =
        atomic && (!compact || fast)
          ? buffer(12, 'tile dispatch', GPUBufferUsage.INDIRECT)
          : undefined;
      const ranges = texture(
        'rg32float',
        'interval bounds',
        tx,
        ty,
        1,
        Math.floor(Math.log2(Math.max(tx, ty))) + 1,
        true
      );
      const stats = metrics ? buffer(rounds * 16, 'round counts') : undefined;
      if (stats) counters.push(stats);
      const hw = atomic
        ? undefined
        : {
            keys: texture('rgba32uint', 'winner'),
            normals: texture('rgba32float', 'winner normal'),
            models: local
              ? texture('rgba32float', 'winner models', w, h, 4)
              : undefined,
            depth: texture('depth32float-stencil8', 'fragment counts'),
          };
      // Reuse one strip of projection atlases. Preserve the earlier compacted
      // streams while the last row is being prepared in the ordinary work list.
      const streams = Array.from({ length: rows - 1 }, () => ({
        candidates: buffer(work.candidates(0).size, 'strip candidates'),
        args: buffer(
          work.arguments.size,
          'strip draws',
          GPUBufferUsage.INDIRECT
        ),
      }));
      let commands: Command[] | undefined;
      let warm = false;
      return (encoder: GPUCommandEncoder, history: boolean) => {
        warm = history;
        commands ??= build();
        for (const op of commands) op(encoder);
      };
      function build() {
        function shared(name: keyof typeof sizes) {
          const old = pool.get(name);
          if (old && old.size >= sizes[name]) return old;
          const r = buffer(sizes[name], name);
          pool.set(name, r);
          return r;
        }
        const bins = shared('bins'),
          spill = atomic && !compact ? shared('spill') : undefined,
          candidates = shared('candidates'),
          saved = compact ? undefined : shared('saved'),
          status = shared('status');
        const marks = maskInfo.words ? shared('marks') : undefined;
        const streamBuffer = marks
          ? maskInfo.storage.stream
            ? shared('stream')
            : work.candidates(0)
          : undefined;
        const markedArgs = marks
          ? buffer(
              16 * planes.length,
              'marked draws',
              GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE
            )
          : undefined;
        const pack = marks
          ? compactMarks(
              device,
              maskInfo,
              marks,
              shared('scan'),
              streamBuffer!,
              markedArgs!
            )
          : undefined;
        const commands: Command[] = [];
        const pipelines = new Map<string, GPUComputePipeline>();
        function compute(
          label: string,
          code: string,
          entryPoint: string,
          resources: Binding[],
          index = 0,
          phase = 0,
          width = w,
          height = h
        ): Command {
          let pipeline = pipelines.get(entryPoint);
          if (!pipeline) {
            pipeline = device.createComputePipeline({
              label: entryPoint,
              layout: 'auto',
              compute: {
                module: device.createShaderModule({ label: entryPoint, code }),
                entryPoint,
              },
            });
            pipelines.set(entryPoint, pipeline);
          }
          const group = device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: resources.flatMap((r, binding) =>
              r
                ? [
                    {
                      binding,
                      resource:
                        r instanceof GPUBuffer
                          ? r === params
                            ? {
                                buffer: r,
                                offset: (phase * 32 + index) * 256,
                                size: 16,
                              }
                            : { buffer: r }
                          : r,
                    },
                  ]
                : []
            ),
          });
          return (e) => {
            const p = e.beginComputePass({ label: 'Adaptive ' + label });
            p.setPipeline(pipeline!);
            p.setBindGroup(0, group);
            if (
              indirect &&
              index > 0 &&
              (entryPoint === 'refine' || entryPoint === 'measureBins')
            )
              p.dispatchWorkgroupsIndirect(indirect, 0);
            else
              p.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
            p.end();
          };
        }
        const slice = (tex: GPUTexture, i = 0) =>
          tex.createView({
            dimension: '2d',
            baseArrayLayer: i,
            arrayLayerCount: 1,
          });
        const tail = (tex?: GPUTexture, i = 1) =>
          tex?.createView({ dimension: '2d-array', baseArrayLayer: i });
        commands.push((e) => {
          if (marks) e.clearBuffer(marks, 0, maskInfo.storage.marks);
          if (spill) e.clearBuffer(spill, 0, 1024);
          if (stats && inspections.has(e)) e.clearBuffer(stats);
          // The prediction grid aliases the unused candidate slots until round one.
          if (warm && !backward && (!atomic || b > 1))
            e.clearBuffer(candidates, 0, w * h * k * 4);
          if (
            atomic ||
            planes.reduce((n, p) => n + p.width * p.height, 0) !== w * h
          ) {
            e.clearBuffer(bins, 0, needed[source].bins);
            e.clearBuffer(status, 0, w * h * 8);
          }
        });
        for (const plane of planes) {
          const args = [plane.i, 0, plane.width, plane.height] as const;
          const predict = backward
            ? undefined
            : compute(
                'reprojection',
                shaders.setup,
                'predict',
                [
                  params,
                  undefined,
                  undefined,
                  work.domains,
                  candidates,
                  tail(g, 0),
                  delta,
                ],
                ...args
              );
          const initialize = [0, 1].map((flag) =>
            compute(
              'initialize',
              shaders.setup,
              'initialize',
              [
                params,
                bins,
                status,
                work.domains,
                ...(backward ? [undefined, tail(g, 0), delta] : [candidates]),
                ...(addresses ? [...Array(6).fill(undefined), addresses] : []),
              ],
              plane.i,
              flag,
              plane.width,
              plane.height
            )
          );
          commands.push((e) => {
            if (atomic && (!warm || b === 1)) return;
            if (warm) predict?.(e);
            initialize[Number(warm)](e);
          });
        }
        const mip = (i: number) =>
          ranges.createView({ baseMipLevel: i, mipLevelCount: 1 });
        const reductions = Array.from(
          { length: ranges.mipLevelCount - 1 },
          (_, i) =>
            compute(
              'reduce',
              shaders.summary,
              'reduce',
              [undefined, undefined, undefined, mip(i + 1), mip(i)],
              0,
              0,
              Math.max(1, tx >> (i + 1)),
              Math.max(1, ty >> (i + 1))
            )
        );
        function filter(phase: number, index = 0) {
          commands.push(
            compute(
              'intervals',
              shaders.summary,
              'summarize',
              [params, bins, status, mip(0)],
              index,
              phase
            ),
            ...reductions,
            (e) => work.encode(e, 0, [], false, ranges, source)
          );
        }
        const output = [
          g,
          ...(identities ? [identities] : []),
          ...(local ? [local, local, local, local] : []),
        ];
        const extra = device.createBindGroupLayout({
          entries: [
            {
              binding: 0,
              visibility: GPUShaderStage.FRAGMENT,
              buffer: { type: 'uniform' },
            },
            ...(spill || marks || addresses ? [1, 2, 3, 4] : [1, 2, 3]).map(
              (binding) => ({
                binding,
                visibility: GPUShaderStage.FRAGMENT,
                buffer: {
                  type:
                    binding === 3 || (binding === 4 && !!addresses)
                      ? ('read-only-storage' as const)
                      : ('storage' as const),
                },
              })
            ),
          ],
        });
        const layout = device.createPipelineLayout({
          bindGroupLayouts: [ctx.bindings, extra],
        });
        const groups = Array.from(
          { length: marks ? planes.length : b },
          (_, i) =>
            device.createBindGroup({
              layout: extra,
              entries: [
                params,
                bins,
                candidates,
                status,
                ...(marks ? [marks] : spill ? [spill] : addressArgs),
              ].map((buffer, binding) => ({
                binding,
                resource: binding
                  ? { buffer }
                  : { buffer, offset: i * 256, size: 16 },
              })),
            })
        );
        const render = new Map<string, GPURenderPipeline>();
        type Draw =
          | 'materialize'
          | 'front'
          | 'collect'
          | 'hardware'
          | 'fallback'
          | 'retry';
        function draw(
          kind: Draw,
          round: number,
          index = 0,
          far = false,
          layer = 0
        ) {
          const hardware = kind === 'hardware',
            mask = kind === 'fallback',
            final = kind === 'materialize',
            silent =
              kind === 'retry' ||
              (marking ? final : compact && kind === 'collect');
          const colors = hardware
            ? [
                hw!.keys,
                hw!.normals,
                ...(hw!.models ? Array<GPUTexture>(4).fill(hw!.models) : []),
              ]
            : silent
              ? []
              : output;
          const target = hardware ? hw!.depth : depth;
          const name = kind + Number(far);
          let pipeline = render.get(name);
          if (!pipeline) {
            const module = device.createShaderModule({
              label: 'Adaptive ' + name,
              code:
                kind === 'front'
                  ? geometryMapShader(
                      ctx.scene.materialTextures.length,
                      packed,
                      !!local,
                      true
                    )
                  : shaders.fragment(kind),
            });
            const op: GPUStencilFaceState = {
              compare: 'always',
              passOp: 'increment-clamp',
              depthFailOp: 'increment-clamp',
            };
            pipeline = device.createRenderPipeline({
              label: 'Adaptive ' + name,
              layout,
              vertex: { module, entryPoint: 'vertex' },
              fragment: {
                module,
                entryPoint: 'fragment',
                targets: colors.map((c) => ({ format: c.format })),
              },
              depthStencil: {
                format: target.format,
                depthCompare: silent
                  ? 'always'
                  : far
                    ? reverse
                      ? 'less'
                      : 'greater'
                    : reverse
                      ? 'greater'
                      : 'less',
                depthWriteEnabled: !silent,
                ...(hardware && !far
                  ? { stencilFront: op, stencilBack: op }
                  : {}),
              },
            });
            render.set(name, pipeline);
          }
          const count = hardware ? Math.min(rows, b - index) : 1;
          const views = Array.from({ length: count }, (_, row) => {
            const stream = row + 1 < count ? streams[row] : undefined;
            return planes.map((p, ordinal) => ({
              p,
              ordinal,
              group: ctx.group(
                p.i,
                layer,
                final && streamBuffer
                  ? streamBuffer
                  : kind === 'retry'
                    ? work.candidates(round, true)
                    : stream?.candidates
              ),
              row,
              args:
                final && markedArgs
                  ? markedArgs
                  : (stream?.args ?? work.arguments),
            }));
          }).flat();
          const desc: GPURenderPassDescriptor = {
            label:
              'Adaptive ' +
              (mask ? 'fallback' : round ? 'refinement' : 'initial') +
              ' ' +
              kind +
              (far ? ' far' : '') +
              ' round ' +
              round,
            colorAttachments: colors.map((tex, i) => ({
              view: slice(
                tex,
                tex === local || tex === hw?.models
                  ? layer * 4 + i - (colors.length - 4)
                  : layer
              ),
              clearValue:
                tex === identities
                  ? [0xffffffff, 0xffffffff, 0, 0]
                  : tex.format === 'rgba32uint'
                    ? [0, 0xffffffff, 0xffffffff, 0]
                    : [0, 0, 0, 0],
              loadOp: mask ? 'load' : 'clear',
              storeOp: 'store',
            })),
            depthStencilAttachment: {
              view: target.createView(),
              depthClearValue: reverse !== far ? 0 : 1,
              depthLoadOp: 'clear',
              depthStoreOp: 'discard',
              ...(hardware
                ? ({
                    stencilLoadOp: far ? 'load' : 'clear',
                    stencilStoreOp: 'store',
                    stencilClearValue: 0,
                  } as const)
                : {}),
            },
          };
          commands.push((e) => {
            const pass = e.beginRenderPass(desc);
            pass.setPipeline(pipeline!);
            for (const { p, group, row, args, ordinal } of views) {
              pass.setBindGroup(1, groups[marks ? ordinal : index + row]);
              pass.setBindGroup(0, group[0], [group[1]]);
              pass.setViewport(p.x, p.y + row * h, p.width, p.height, 0, 1);
              pass.setScissorRect(p.x, p.y + row * h, p.width, p.height);
              pass.drawIndirect(
                args,
                final && markedArgs ? ordinal * 16 : work.offset(p.i)
              );
            }
            pass.end();
          });
          if (hardware)
            for (let row = 0; row < count; row++)
              commands.push(
                compute(
                  'capture',
                  shaders.gather,
                  'capture',
                  [
                    params,
                    bins,
                    candidates,
                    slice(hw!.keys),
                    slice(hw!.normals),
                    hw!.depth.createView({ aspect: 'stencil-only' }),
                    hw!.models?.createView({ dimension: '2d-array' }),
                  ],
                  index + row,
                  Number(far)
                )
              );
        }
        commands.push((e) =>
          work.encode(
            e,
            0,
            targets.map((t) => t.geometry),
            false,
            undefined,
            source,
            tuning === 'Fine'
          )
        );
        draw(atomic ? 'collect' : 'front', 0);
        if (policy) {
          for (let r = 0; r < rounds; r++) {
            if (r) {
              commands.push(
                ...(fast
                  ? []
                  : [
                      compute(
                        'intervals',
                        shaders.summary,
                        'summarize',
                        [params, bins, status, mip(0)],
                        0,
                        0
                      ),
                    ]),
                ...reductions,
                (e) =>
                  work.encode(
                    e,
                    r,
                    [],
                    false,
                    ranges,
                    source,
                    tuning === 'Cull' || tuning === 'Fine'
                  )
              );
              draw('retry', r);
            }
            const phase = Number(r === rounds - 1);
            const inputs = [params, bins, candidates, status];
            const tileArgs = fast
              ? [
                  undefined,
                  undefined,
                  undefined,
                  tiles[r & 1],
                  tiles[(r + 1) & 1],
                  mip(0),
                  undefined,
                  ...addressArgs,
                ]
              : [];
            if (indirect)
              commands.push((e) => {
                if (r) e.copyBufferToBuffer(tiles[r & 1], 4, indirect, 0, 12);
                e.clearBuffer(tiles[(r + 1) & 1], 0, 8);
              });
            const refine = compute(
              'refine',
              depthRefine(
                shaders.common,
                policy,
                false,
                hybrid,
                fast,
                population
              ),
              'refine',
              [...inputs, undefined, hybrid ? marks : undefined, ...tileArgs],
              r,
              phase
            );
            const inspect =
              stats &&
              compute(
                'measure',
                depthRefine(
                  shaders.common,
                  policy,
                  true,
                  hybrid,
                  fast,
                  population
                ),
                'measureBins',
                [...inputs, stats, hybrid ? marks : undefined, ...tileArgs],
                r,
                phase
              );
            commands.push((e) =>
              (inspect && inspections.has(e) ? inspect : refine)(e)
            );
          }
          commands.push((e) => {
            // The depth array replaces the prediction grid. Bin metadata can now
            // be overwritten by one winning primitive token per selected depth.
            e.clearBuffer(bins, 0, needed[source].candidates);
            if (pack) pack(e);
            else if (rounds > 1)
              work.encode(
                e,
                0,
                targets.map((t) => t.geometry),
                false,
                undefined,
                source,
                tuning === 'Fine'
              );
          });
          draw('materialize', 0);
          commands.push(
            compute(
              'resolve',
              depthFinish(shaders.common, packed),
              'finish',
              [
                params,
                bins,
                candidates,
                status,
                work.domains,
                work.chunks.chunks,
                work.chunks.instances,
                ctx.scene.facesBuffer,
                ctx.scene.modelsBuffer,
                work.inverse,
                slice(g),
                tail(g),
                tail(identities),
                ...addressArgs,
              ],
              source
            )
          );
          return commands;
        }
        const resolve = shaders.resolve(atomic, false);
        const measured = metrics
          ? shaders
              .resolve(atomic, true)
              .replace('fn refine(', 'fn measureBins(')
          : undefined;
        for (let r = 0; r < rounds; r++) {
          if (atomic) {
            if (r) {
              commands.push(...reductions, (e) => {
                e.clearBuffer(spill!, 0, 1024);
                work.encode(e, r, [], false, ranges, source);
              });
              draw('retry', r);
            }
          } else {
            for (let i = 0; i < b; i += rows) {
              const count = Math.min(rows, b - i);
              for (let row = 0; row < count; row++) {
                filter(1, i + row);
                if (row + 1 < count)
                  commands.push((e) => {
                    const stream = streams[row];
                    e.copyBufferToBuffer(
                      work.candidates(0),
                      0,
                      stream.candidates,
                      0,
                      stream.candidates.size
                    );
                    e.copyBufferToBuffer(
                      work.arguments,
                      0,
                      stream.args,
                      0,
                      stream.args.size
                    );
                  });
              }
              draw('hardware', r, i);
              draw('hardware', r, i, true);
            }
          }
          const phase = Number(r === rounds - 1) + Number(!reverse) * 2;
          const inputs = [
            params,
            bins,
            candidates,
            saved,
            status,
            slice(g),
            identities ? slice(identities) : undefined,
          ];
          const sparse = atomic
            ? [spill, tiles[r & 1], tiles[(r + 1) & 1], mip(0)]
            : [];
          const refine = compute(
            'refine',
            resolve,
            'refine',
            [...inputs, undefined, ...sparse],
            r,
            phase
          );
          // Do not time global atomic counters. Only the explicit inspection
          // encoder gets the instrumented shader and its additional binding.
          const inspect =
            measured &&
            compute(
              'measure',
              measured,
              'measureBins',
              [...inputs, stats, ...sparse],
              r,
              phase
            );
          if (indirect)
            commands.push((e) => {
              if (r) e.copyBufferToBuffer(tiles[r & 1], 4, indirect, 0, 12);
              e.clearBuffer(tiles[(r + 1) & 1], 0, 8);
            });
          commands.push((e) =>
            (inspect && inspections.has(e) ? inspect : refine)(e)
          );
        }
        commands.push(
          compute('resolve', resolve, 'finish', [
            params,
            undefined,
            undefined,
            saved,
            status,
            slice(g),
            undefined,
            undefined,
            tail(g),
            tail(identities),
            tail(local, 4),
          ])
        );
        if (strict) {
          filter(3);
          for (let l = 1; l < k; l++) draw('fallback', rounds, 0, false, l);
        }
        return commands;
      }
    }
  };
  return { attach, counters, fallback, inspections, requested };
}
