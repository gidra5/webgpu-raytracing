import { regionReader, regionErrors } from './stack-regions';
import { clusterScene, prepareCluster } from './stack-chunks';
import { geometryEncoder } from '../../src/geometryRaster';
import { createRasterWork } from '../../src/rasterWork';
import { compactSlices } from './stack-atlas';
import { createRoot } from 'solid-js';
import { sequentialReference } from './sequential-reference';
import { createStackRaster, nearbyPose } from '../../src/geometryRaster';
import { glMatrix, quat, vec3 } from 'gl-matrix';
import { createRenderer } from '../../src/render';
import { createAppState, ShadingModel, SampleRetention } from '../../src/store';
import { loadReferenceScene, referencePreset } from '../../src/scene/presets';
import {
  loadCatalogScene,
  settingsForScene,
  sceneCamera,
} from '../../src/scene/catalog';
import { createGpuPassProfiler } from './gpu-pass-profiler.mjs';
import type { RasterExperiment } from '../../src/rasterWork';
import { createLabRaster } from './stack-raster';
import { labOptions } from './stack-lab';
import {
  checkpoint,
  census,
  Lineage,
  survival,
  type Owners,
  type Checkpoint,
} from './stack-audit';

type Run = {
  application?: boolean;
  originalOrder?: boolean;
  noHistory?: boolean;
  poolMiB?: number;
  cycle?: boolean;
  scale?: number;
  capture: string;
  packed: boolean;
  warm: number;
  steps: number;
  shade: string;
  policy: string;
  timing: boolean;
  paired: boolean;
  pairedOnly?: boolean;
  warmPair?: boolean;
  pairedHDR?: boolean;
};
type Options = {
  widths: number[];
  local: boolean[];
  adaptive: { variants: string[] };
  replay: Run;
};
const global = globalThis as typeof globalThis & {
  compactSlices?: (
    p: { width: number; height: number }[],
    w: number,
    h: number
  ) => number;
  packedReaders?: boolean;
  benchmarkGeometry?: RasterExperiment;
  migrationAudit?: (ctx: Checkpoint) => Promise<void>;
  cacheCensus?: (ctx: Checkpoint) => Promise<void>;
  noAdmissions?: boolean;
  saveAdaptiveFrame: (name: string, data: string) => Promise<void>;
};
export function compareHDR(
  a: Float32Array,
  b: Float32Array,
  w: number,
  prevA?: Float32Array,
  prevB?: Float32Array
) {
  let valid = 0,
    uncovered = 0,
    emptyBoth = 0,
    consecutive = 0;
  let e = 0,
    signal = 0,
    temporal = 0,
    holes = 0,
    persistent = 0,
    lit = 0,
    edgeErr = 0,
    edgeSignal = 0,
    edges = 0;
  for (let i = 0; i < a.length; i += 4) {
    let t = 0,
      v = 0;
    if (b[i + 3] > 0) valid++;
    else if (a[i + 3] > 0) {
      uncovered++;
      if (prevB && prevA && prevB[i + 3] <= 0 && prevA[i + 3] > 0)
        consecutive++;
    } else emptyBoth++;
    for (let j = i; j < i + 3; j++) {
      const d = b[j] - a[j];
      t += d * d;
      v += a[j] * a[j];
      if (prevA && prevB) temporal += (d - prevB[j] + prevA[j]) ** 2;
    }
    e += t;
    signal += v;
    if (v > 1e-10) {
      lit++;
      if (!b[i] && !b[i + 1] && !b[i + 2]) {
        holes++;
        if (prevB && !prevB[i] && !prevB[i + 1] && !prevB[i + 2]) persistent++;
      }
    }
    if (
      (i % (w * 4) && Math.abs(a[i] - a[i - 4]) > 0.25) ||
      (i >= w * 4 && Math.abs(a[i] - a[i - w * 4]) > 0.25)
    ) {
      edgeErr += t;
      edgeSignal += v;
      edges++;
    }
  }
  if (!Number.isFinite(temporal + signal + e)) throw Error('Invalid HDR');
  return {
    coverage: (valid * 4) / b.length,
    uncovered,
    emptyBoth,
    consecutive,
    rmse: Math.sqrt(e / Math.max(1e-12, signal)),
    temporal:
      prevA && prevB ? Math.sqrt(temporal / Math.max(1e-12, signal)) : null,
    highContrastRMSE: Math.sqrt(edgeErr / Math.max(1e-12, edgeSignal)),
    edges,
    holes,
    persistent,
    lit,
  };
}
// Read only the submitted bank. renderer.captureLinear() would acquire
// the renderer lock again and return the previously committed frame.
async function pairedImage(ctx: Checkpoint) {
  const d = ctx.gpu.device;
  const image = await ctx.present();
  const { width, height } = ctx.r;
  const pitch = Math.ceil(width / 16) * 16;
  const buffer = d.createBuffer({
    size: pitch * height * 16,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = d.createCommandEncoder();
    encoder.copyTextureToBuffer(
      { texture: image },
      { buffer, bytesPerRow: pitch * 16 },
      [width, height, 1]
    );
    d.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(buffer.getMappedRange());
    const linear = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) {
      const row = linear.subarray(y * width * 4, (y + 1) * width * 4);
      row.set(data.subarray(y * pitch * 4, (y * pitch + width) * 4));
      for (let x = 0; x < row.length; x += 4) {
        const w = Math.max(1, row[x + 3]);
        for (let c = 0; c < 3; c++) row[x + c] /= w;
      }
    }
    return linear;
  } finally {
    buffer.destroy();
  }
}
async function capture(
  name: string,
  w: number,
  h: number,
  image: Float32Array,
  ref?: Float32Array,
  exposure = 1
) {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!,
    buf = ctx.createImageData(w, h);
  for (let i = 0; i < image.length; i += 4) {
    const j = (h - 1 - Math.floor(i / (w * 4))) * w * 4 + (i % (w * 4));
    const delta = ref
      ? Math.max(...[0, 1, 2].map((c) => Math.abs(image[i + c] - ref[i + c])))
      : 0;
    for (let c = 0; c < 3; c++) {
      const x = Math.max(0, image[i + c] * exposure);
      buf.data[j + c] = ref
        ? 255 * Math.min(1, delta * exposure * [10, 2, 0.3][c])
        : 255 * (x / (1 + x)) ** (1 / 2.2);
    }
    buf.data[j + 3] = 255;
  }
  ctx.putImageData(buf, 0, 0);
  await global.saveAdaptiveFrame(
    name.replace(/[^a-z0-9-]/gi, '-'),
    canvas.toDataURL().split(',')[1]
  );
}
export async function replayFrames(
  progress: (r: unknown) => Promise<void>,
  sceneId: string,
  layersList: number[],
  options: Options
) {
  glMatrix.setMatrixArrayType(Array);
  const opts = options.replay;
  if (opts.application && (!opts.timing || opts.packed))
    throw Error('Application profiling requires a standalone timing run');
  if (opts.pairedOnly && (!opts.paired || opts.timing))
    throw Error('Paired-only mode needs migration replay');
  const scene =
    sceneId === 'reference'
      ? await loadReferenceScene()
      : await loadCatalogScene(
          sceneId,
          'full',
          (message) => void progress({ message }),
          undefined,
          true
        );
  const preset =
    sceneId === 'reference'
      ? referencePreset.settings
      : settingsForScene(scene, sceneId);
  const camera =
    sceneId === 'reference'
      ? { position: [8.408539, 0, -0.9], orientation: [0, 0, 0, 1] }
      : sceneCamera(scene);
  const errors: string[] = [],
    results: unknown[] = [];
  for (const width of options.widths)
    for (const layers of layersList)
      for (const local of options.local ?? [false])
        for (const shade of opts.shade.split(','))
          for (const policy of opts.policy.split(',')) {
            const height = width === 512 ? 384 : (width * 9) / 16;
            const variants = options.adaptive.variants.filter((v) =>
              v.startsWith('lab')
            );
            const scale = variants.length
              ? labOptions(variants[0], layers).scale
              : (opts.scale ?? 0.75);
            if (!(scale > 0 && scale <= 1))
              throw Error('Invalid benchmark scale');
            if (
              variants.some((v) => {
                const o = labOptions(v, layers);
                return o.scale !== scale;
              })
            )
              throw Error('Run one cache scale per trajectory');
            const config = {
              sceneId,
              width,
              height,
              layers,
              local,
              ...(opts.poolMiB ? { poolMiB: opts.poolMiB } : {}),
              shade,
              policy,
              scale,
            };
            const state = createAppState(),
              canvas = document.createElement('canvas');
            canvas.style.cssText =
              'width:' + width + 'px;height:' + height + 'px;display:block';
            document.body.append(canvas);
            state.setSettings({
              ...structuredClone(preset),
              resolutionScale: 1,
              randomSeed: 42,
              rayBudget: { enabled: true, scaling: 'fixed', fixed: 65536 },
              debugVisibility: local,
              debugVisibilityLocal: local,
              ...(shade === 'diffuse'
                ? {
                    shadingModel: ShadingModel.Diffuse,
                    directionalSamples: false,
                    gi: { enabled: false },
                  }
                : {}),
              gBuffer: {
                ...preset.gBuffer,
                layers,
                ...(policy === 'preset'
                  ? {}
                  : {
                      policy:
                        SampleRetention[policy as keyof typeof SampleRetention],
                    }),
              },
              reprojection: {
                ...preset.reprojection,
                secondaryViews: true,
                secondaryPlanes: true,
                secondaryDepthResolution: width === 512 ? 64 : 128,
                ...(opts.poolMiB ? { pointPoolMiB: opts.poolMiB } : {}),
                layerResolutionScale: scale,
                ...(shade === 'diffuse' ? { pathReprojection: false } : {}),
              },
            });
            const contexts: Parameters<RasterExperiment>[0][] = [],
              latest: [ArrayLike<number>, number][] = [];
            if (opts.packed) {
              if (
                !opts.timing ||
                variants.length !== 1 ||
                !labOptions(variants[0], layers).pack
              )
                throw Error('Use a single packed timing profile');
              global.compactSlices = (p, w, h) =>
                compactSlices(labOptions(variants[0], layers), p, w, h);
              global.packedReaders = true;
            } else if (variants.some((v) => labOptions(v, layers).pack))
              throw Error('Packed layout requires STACK_PACKED=1');
            const factory = opts.packed
              ? createLabRaster(variants[0])
              : createStackRaster();
            type Encode = NonNullable<ReturnType<RasterExperiment>>;
            const stack: Encode[] = [],
              referencePasses: Encode[] = [],
              pyramidResources = new Set<GPUBuffer | GPUTexture>(),
              scratch = new Set<GPUBuffer | GPUTexture>();
            let active = stack,
              dispose = () => {};
            type Cluster = ReturnType<typeof prepareCluster>;
            let packedCluster: Cluster | undefined;
            function clustered(
              ctx: Parameters<RasterExperiment>[0],
              cluster: Cluster,
              make: RasterExperiment
            ) {
              const { gpu, work, own } = ctx;
              const newWork = createRasterWork(
                gpu,
                cluster.scene,
                work.inverse,
                work.projections,
                layers,
                'Clustered',
                own
              );
              const { configs } = ctx as typeof ctx & {
                configs: GPUBuffer[];
              };
              if (!configs)
                throw Error('Missing clustered projection parameters');
              return geometryEncoder(
                { ...ctx, scene: cluster.scene, work: newWork },
                configs,
                make
              );
            }
            global.benchmarkGeometry = (ctx) => {
              const i = contexts.length;
              contexts.push({ ...ctx, own: (r) => scratch.add(r) });
              const preset = opts.packed
                ? labOptions(variants[0], layers)
                : undefined;
              if (preset?.order)
                packedCluster ??= prepareCluster(
                  ctx.gpu,
                  ctx.scene,
                  scene.models,
                  scene.materials,
                  preset
                );
              stack.push(
                packedCluster
                  ? clustered(ctx, packedCluster, factory)
                  : factory(ctx)!
              );
              return (e, p, r) => {
                latest[i] = [Array.from(p), r];
                active[i](e, p, r);
              };
            };
            function release() {
              active = stack;
              dispose();
              for (const b of scratch) b.destroy();
              scratch.clear();
            }
            async function variant(name: string) {
              release();
              if (opts.packed || name === 'stack' || name === 'repeat')
                return stack;
              if (name === 'sequential') {
                // RasterWork retains the culling pipelines and their pyramid
                // bindings between the paired and continuous phases. Keep the
                // matching reference textures alive for the same lifetime.
                if (!referencePasses.length) {
                  for (const ctx of contexts)
                    referencePasses.push(
                      sequentialReference({
                        ...ctx,
                        own: (b) => pyramidResources.add(b),
                      })!
                    );
                }
                return referencePasses;
              }
              const make = createLabRaster(name);
              const o = labOptions(name, layers);
              const cluster = o?.order
                ? await clusterScene(
                    contexts[0].gpu,
                    contexts[0].scene,
                    scene.models,
                    scene.materials,
                    o
                  )
                : undefined;
              return createRoot((d) => {
                dispose = () => {
                  d();
                  cluster?.dispose();
                };
                return contexts.map((ctx) => {
                  if (!cluster) return make(ctx)!;
                  return clustered(ctx, cluster, make);
                });
              });
            }
            const renderer = await createRenderer(canvas, state),
              gpu = renderer.debugGPU!,
              d = gpu.device;
            const profiler = createGpuPassProfiler(d);
            d.addEventListener('uncapturederror', (e) => {
              errors.push(e.error.message);
              console.error(e.error.message);
            });
            let regions: ReturnType<typeof regionReader> | undefined;
            try {
              await progress({ ...config, phase: 'setup' });
              const ticker = setInterval(
                () =>
                  void progress({
                    ...config,
                    phase: 'preparing',
                    title: state.runtime.loadingTitle,
                  }),
                30000
              );
              try {
                await renderer.loadScene(scene);
              } finally {
                clearInterval(ticker);
              }
              state.setRuntime('animation', 'followCamera', false);
              state.setRuntime('animation', 'playing', false);
              await progress({
                ...config,
                phase: 'loaded',
                directional: state.store.directionalSamples,
                paths: state.store.reprojection.pathReprojection,
                retention: state.store.gBuffer.policy,
                shading: state.store.shadingModel,
              });
              const move = (dx: number, angle: number) => {
                const q = quat.clone(camera.orientation as quat);
                state.setRuntime('orientation', quat.rotateY(q, q, angle));
                state.setRuntime(
                  'position',
                  vec3.fromValues(
                    camera.position[0] + dx,
                    camera.position[1],
                    camera.position[2]
                  )
                );
                state.cameraMoved();
              };
              // Heartbeats outside measured intervals distinguish shader setup
              // from slow frames on memory-constrained adapters.
              let heartbeat = performance.now();
              const mark = async (phase: string, index: number) => {
                if (performance.now() - heartbeat < 30000) return;
                heartbeat = performance.now();
                await progress({
                  ...config,
                  phase,
                  index,
                  bytes: gpu.memoryBytes,
                });
              };
              const render = async (now: number) => {
                state.setTime(now);
                await renderer.renderFrame(now);
                await d.queue.onSubmittedWorkDone();
                if (errors.length || gpu.lostReason || state.runtime.error)
                  throw Error(
                    errors[0] ?? gpu.lostReason ?? state.runtime.error
                  );
              };
              state.setCamera(camera.position, camera.orientation);
              for (let i = 0; i < 3; i++) await render(800 + i * 16);
              if (opts.application) {
                if (
                  ![...gpu.resources].some(
                    (t) => t.label === 'Scaled geometry addresses'
                  )
                )
                  throw Error('Expected the scaled renderer');
                if (
                  !opts.originalOrder &&
                  (sceneId === 'emerald-day' ||
                    sceneId === 'bistro-exterior') &&
                  ![...gpu.resources].some(
                    (t) => t.label === 'Raster face permutation'
                  )
                )
                  throw Error('Missing spatial raster order');
                if (
                  layers === 8 &&
                  (sceneId === 'emerald-day' ||
                    sceneId === 'bistro-exterior') &&
                  [...gpu.resources].some(
                    (t) => t.label === 'Fragment stack history region'
                  ) === !!(opts.noHistory || opts.originalOrder)
                )
                  throw Error('Unexpected previous-depth cutoff setting');
              } else if (!contexts.length)
                throw Error('Benchmark geometry hook inactive');
              const warm = async () => {
                state.setCamera(camera.position, camera.orientation);
                await renderer.restartSampling();
                for (let i = 0; i < opts.warm; i++) {
                  await render(1000 + i * 16);
                  await mark('warmup', i + 1);
                }
              };
              const start = 1000 + opts.warm * 16;
              if (opts.paired && !opts.timing) {
                await warm();
                await progress({ ...config, phase: 'warmed' });
                const ids = new Lineage();
                let original: Owners | undefined;
                global.cacheCensus = async (ctx) => {
                  original = ids.identify(await census(ctx));
                };
                await render(start);
                delete global.cacheCensus;
                if (!original?.samples.size)
                  throw Error('No canonical samples in paired input');
                const priorPose = latest.slice();
                global.migrationAudit = async (ctx) => {
                  await progress({
                    ...config,
                    phase: 'checkpoint',
                    input: ctx.r.input.size,
                    pool: ctx.pool.byteLength,
                  });
                  if (
                    opts.warmPair &&
                    !latest.every(
                      ([p, r], i) =>
                        r === priorPose[i][1] && nearbyPose(priorPose[i][0], p)
                    )
                  )
                    throw Error(
                      'Warm migration must not invalidate the previous-depth cutoff'
                    );
                  const saved = await checkpoint(ctx);
                  let control: Owners | undefined;
                  let basePixels: Float32Array | undefined;
                  let peelPixels: Float32Array | undefined;
                  for (const name of [
                    'stack',
                    'repeat',
                    'sequential',
                    ...variants,
                    'stack',
                  ]) {
                    if (control) {
                      await saved.restore();
                      const passes = await variant(name);
                      // Rebuild temporal history at the warm pose. The previous
                      // variant has already overwritten the geometry attachments.
                      if (
                        name.startsWith('lab') &&
                        (labOptions(name, layers).temporal ||
                          labOptions(name, layers).history)
                      ) {
                        const inverse = contexts[0].work.inverse;
                        const prev = d.createCommandEncoder();
                        d.queue.writeBuffer(
                          inverse,
                          0,
                          new Float32Array(priorPose[0][0])
                        );
                        passes.forEach((p, i) => p(prev, ...priorPose[i]));
                        d.queue.submit([prev.finish()]);
                        d.queue.writeBuffer(
                          inverse,
                          0,
                          new Float32Array(latest[0][0])
                        );
                      }
                      const e = d.createCommandEncoder();
                      passes.forEach((p, i) => p(e, ...latest[i]));
                      d.queue.submit([e.finish()]);
                      await d.queue.onSubmittedWorkDone();
                    }
                    await ctx.migrate();
                    const after = ids.identify(
                      await census({ ...ctx, bank: 1 - ctx.bank }),
                      false
                    );
                    const hdr: Record<string, number> = {};
                    if (opts.pairedHDR) {
                      const pixels = await pairedImage(ctx);
                      basePixels ??= pixels;
                      if (name === 'sequential') peelPixels = pixels;
                      const score = compareHDR(basePixels, pixels, width);
                      hdr.stackRMSE = score.rmse;
                      hdr.coverage = score.coverage;
                      hdr.uncovered = score.uncovered;
                      if (peelPixels)
                        hdr.peelRMSE = compareHDR(
                          peelPixels,
                          pixels,
                          width
                        ).rmse;
                      if (
                        opts.capture !== 'none' &&
                        (!control || name !== 'stack')
                      ) {
                        const tag = [
                          'paired',
                          width,
                          layers,
                          Number(local),
                          shade,
                          policy,
                          name,
                        ].join('-');
                        await capture(
                          tag,
                          width,
                          height,
                          pixels,
                          undefined,
                          state.store.exposure
                        );
                        if (control)
                          await capture(
                            tag + '-error',
                            width,
                            height,
                            pixels,
                            basePixels,
                            state.store.exposure
                          );
                      }
                    }
                    const result = {
                      ...config,
                      ...hdr,
                      phase: 'paired',
                      variant: name,
                      bytes: saved.total,
                      ...survival(
                        original!,
                        after,
                        control,
                        true,
                        undefined,
                        await saved.reasons()
                      ),
                    };
                    results.push(result);
                    await progress(result);
                    control ??= after;
                  }
                  await saved.restore();
                  await ctx.migrate(false);
                };
                move(0.025, opts.warmPair ? 0.005 : 0.07);
                global.noAdmissions = true;
                await render(start + 16);
                delete global.migrationAudit;
                delete global.noAdmissions;
              }
              if (opts.pairedOnly) continue;
              // Keep only the current and previous HDR frames resident. Long 1440p
              // trajectories otherwise need more than 15 GiB just for the two controls.
              const directory = await (
                await navigator.storage.getDirectory()
              ).getDirectoryHandle(crypto.randomUUID(), { create: true });
              if (!opts.timing) regions = regionReader(contexts[0]);
              const references = new Set<string>();
              async function reference(
                name: string,
                f: number,
                data?: Float32Array
              ) {
                const handle = await directory.getFileHandle(name + '-' + f, {
                  create: !!data,
                });
                if (data) {
                  const stream = await handle.createWritable();
                  await stream.write(data.buffer as ArrayBuffer);
                  await stream.close();
                  return data;
                }
                return new Float32Array(
                  await (await handle.getFile()).arrayBuffer()
                );
              }
              for (const name of opts.packed
                ? variants
                : opts.timing
                  ? ['stack', ...variants]
                  : ['sequential', 'stack', 'repeat', ...variants]) {
                if (!opts.application) active = await variant(name);
                const ids = new Lineage();
                await warm();
                const frames: unknown[] = [];
                const refs = new Map<string, Float32Array>();

                let prior: Owners | undefined,
                  current: Owners | undefined,
                  initial: Owners | undefined;
                let previousMask: Uint32Array | undefined;
                let previous: Float32Array | undefined;
                let elapsed = 0;
                let origin: Float32Array | undefined,
                  recovery: number | null = null,
                  prevCoverage = 0;
                if (!opts.timing)
                  global.cacheCensus = async (ctx) => {
                    current = ids.identify(await census(ctx));
                  };
                const count = opts.steps;
                const cycle = opts.timing && opts.cycle;
                const frameCount = cycle ? 32 : count + 8;
                for (let f = 0; f < frameCount; f++) {
                  const moving = (f & 8) !== 0;
                  if (cycle) {
                    if (moving) {
                      const progress = ((f % 8) + 1) / 8;
                      const x = f < 16 ? progress : 1 - progress;
                      move(0.2 * x, 0.04 * x);
                    }
                  } else {
                    const t = f / count;
                    if (f > 0 && f <= count) move(0.2 * t, 0.06 * t);
                    if (f === count + 1) move(1, 0.42);
                    if (f === count + 2) move(-0.65, -0.15);
                    if (f === count + 4) move(0, 0);
                  }
                  global.noAdmissions =
                    !opts.timing && f >= count + 2 && f <= count + 4;
                  await mark('frame', f);
                  if (opts.timing) profiler.begin();
                  const t0 = performance.now();
                  await render(start + 16 * f);
                  const wallMs = performance.now() - t0;
                  elapsed += wallMs;
                  const info = {
                    f,
                    frame: state.runtime.sampling.frame,
                    seed: state.runtime.sampling.resolvedSeed,
                    noAdmissions: global.noAdmissions,
                    bytes: gpu.memoryBytes,
                  };
                  if (opts.timing) {
                    const stages = (await profiler.end()) as Record<
                      string,
                      { gpuMs: number }
                    >;
                    frames.push({
                      ...info,
                      wallMs,
                      stages,
                      spanGpuMs: profiler.spanGpuMs,
                      ...(cycle ? { moving } : {}),
                      gpuMs: Object.values(stages).reduce(
                        (n, s) => n + s.gpuMs,
                        0
                      ),
                    });
                    continue;
                  }
                  const image = await renderer.captureLinear();
                  if (image.width !== width || image.height !== height)
                    throw Error('Unexpected image size');
                  if (!current) throw Error('No sample census');
                  const { pixels } = image;
                  initial ??= current;
                  const metrics: Record<string, unknown> = {};
                  origin ??= pixels;
                  if (f === 0 || f >= count + 4) {
                    const m = compareHDR(origin, pixels, width);
                    if (f === 0) prevCoverage = m.coverage;
                    else if (recovery === null && m.coverage >= prevCoverage)
                      recovery = f - count - 4;
                    metrics.returnRMSE = m.rmse;
                    metrics.returnCoverage = m.coverage;
                  }
                  const mask = references.size
                    ? await regions!.fetch()
                    : undefined;
                  for (const ref of references) {
                    const frame = await reference(ref, f);
                    metrics[ref] = compareHDR(
                      frame,
                      pixels,
                      width,
                      refs.get(ref),
                      previous
                    );
                    if (ref === 'stack')
                      metrics.regions = regionErrors(
                        frame,
                        pixels,
                        width,
                        mask!,
                        previousMask,
                        refs.get(ref),
                        previous
                      );
                    refs.set(ref, frame);
                  }
                  frames.push({
                    ...info,
                    ...metrics,
                    cohort: initial.samples.shared(current.samples),
                    ...(prior
                      ? survival(prior, current, undefined, false, ids)
                      : { occupancy: current.samples.size }),
                  });
                  if (
                    (opts.capture === 'all' ||
                      (opts.capture === 'representative' &&
                        layers === 8 &&
                        policy === 'ReplaceOldest' &&
                        f === count + 7)) &&
                    (f === count + 2 || f === count + 4 || f === count + 7)
                  ) {
                    const prefix = [
                      width,
                      layers,
                      Number(local),
                      shade,
                      policy,
                      name,
                      f,
                    ].join('-');
                    await capture(
                      prefix,
                      width,
                      height,
                      pixels,
                      undefined,
                      state.store.exposure
                    );
                    if (references.has('stack'))
                      await capture(
                        prefix + '-error',
                        width,
                        height,
                        pixels,
                        refs.get('stack')!,
                        state.store.exposure
                      );
                  }
                  previousMask = mask;
                  prior = current;
                  previous = pixels;
                  if (name === 'stack' || name === 'sequential')
                    await reference(name, f, pixels);
                }
                if (!opts.timing && (name === 'stack' || name === 'sequential'))
                  references.add(name);
                delete global.cacheCensus;
                delete global.noAdmissions;
                const throughput = [];
                if (opts.timing) {
                  for (const motion of [false, true]) {
                    await mark('throughput', Number(motion));
                    await render(
                      start + (frameCount + 1 + Number(motion) * 18) * 16
                    );
                    const t0 = performance.now();
                    for (let i = 1; i <= 16; i++) {
                      if (motion) {
                        const t = (i > 8 ? 16 - i : i) / 8;
                        move(0.2 * t, (cycle ? 0.04 : 0.06) * t);
                      }
                      const now =
                        start + (frameCount + 2 + i + Number(motion) * 18) * 16;
                      state.setTime(now);
                      await renderer.renderFrame(now);
                    }
                    await d.queue.onSubmittedWorkDone();
                    if (errors.length || gpu.lostReason || state.runtime.error)
                      throw Error(
                        errors[0] ?? gpu.lostReason ?? state.runtime.error
                      );
                    throughput.push({
                      motion,
                      ms: (performance.now() - t0) / 16,
                      bytes: gpu.memoryBytes,
                    });
                  }
                }
                const result = {
                  ...config,
                  throughput,
                  recovery,
                  phase: opts.timing ? 'timing' : 'trajectory',
                  variant: opts.application ? 'application' : name,
                  warm: opts.warm,
                  steps: count,
                  elapsed,
                  previewExposure: state.store.exposure,
                  frames,
                };
                results.push(result);
                await progress(result);
              }
              await (
                await navigator.storage.getDirectory()
              ).removeEntry(directory.name, { recursive: true });
            } finally {
              delete global.noAdmissions;
              delete global.cacheCensus;
              delete global.migrationAudit;
              delete global.benchmarkGeometry;
              delete global.compactSlices;
              delete global.packedReaders;
              release();
              for (const b of pyramidResources) b.destroy();
              packedCluster?.dispose();
              regions?.dispose();
              profiler.dispose();
              await renderer.dispose();
              state.disposeState();
              canvas.remove();
            }
          }
  return { results, errors };
}
