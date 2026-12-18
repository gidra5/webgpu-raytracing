import { glMatrix } from 'gl-matrix';
import { createComputed, createRoot, untrack } from 'solid-js';
import { createRenderer } from '../../src/render';
import type { BudgetReport } from '../../src/rays/budget';
import { createAppState, defaultSettings } from '../../src/store';
import { loadReferenceScene } from '../../src/scene/presets';
import referenceViews from '../../src/scene/referenceViews.json';
import { createGpuPassProfiler } from './gpu-pass-profiler.mjs';
import * as pointPoolDebug from '../../src/pointPool';
import { measureOpticalUsage, measurePatchUsage } from './optical-usage';
import {
  referenceError,
  rasterCoverage,
  readFrontIds,
  type OfflineReference,
} from './profile-quality';

type Options = {
  scene: string;
  autoBudget: boolean | null;
  width: number;
  height: number;
  warmup: number;
  frames: number;
  moveFrames: number;
  throughputFrames: number;
  budget: number;
  pose: keyof typeof referenceViews;
  stages: boolean;
  warmupTimestamps: boolean;
  poolMiB: number | null;
  pageMiB: number | null;
  splitOptical: boolean | null;
  usage: boolean;
  quality: boolean;
  nativeMarkers: boolean;
  motionBlur: boolean | null;
};
const checkpoint = (event: object): Promise<void> =>
  (
    window as unknown as {
      opticalProfileCheckpoint: (event: object) => Promise<void>;
    }
  ).opticalProfileCheckpoint(event);
const copy = <T>(value: T): T => JSON.parse(JSON.stringify(value));

/** Use interactive settings and the scene's own camera and lighting. With
 * automatic budgeting the fixed job count is a ceiling, not a guarantee. */
export async function profileOpticalCache(options: Options) {
  glMatrix.setMatrixArrayType(Array);
  const canvas = document.createElement('canvas');
  canvas.style.cssText = `width:${options.width}px;height:${options.height}px;display:block`;
  document.body.append(canvas);
  const state = createAppState();
  const splitDebug = pointPoolDebug as typeof pointPoolDebug & {
    setPointPoolSplitOptical?: (enabled?: boolean) => void;
  };
  const settings = structuredClone(defaultSettings);
  const reference = options.quality
    ? await (
        window as unknown as {
          opticalReference(): Promise<OfflineReference>;
        }
      ).opticalReference()
    : undefined;
  if (reference) {
    settings.gi.bouncesDepth = settings.residuals.bounces = reference.depth;
    settings.motionBlur.enabled = false;
  }
  if (options.poolMiB !== null)
    settings.reprojection.pointPoolMiB = options.poolMiB;
  if (options.pageMiB !== null)
    pointPoolDebug.setPointPoolPageBytes(options.pageMiB * 1048576);
  if (options.splitOptical !== null) {
    if (!splitDebug.setPointPoolSplitOptical)
      throw Error(
        'This source revision does not support the optical split override.'
      );
    splitDebug.setPointPoolSplitOptical(options.splitOptical);
  }
  state.setSettings({
    ...settings,
    ...(options.motionBlur == null
      ? {}
      : {
          motionBlur: { ...settings.motionBlur, enabled: options.motionBlur },
        }),
    performanceBudget: {
      ...settings.performanceBudget,
      enabled: options.autoBudget ?? settings.performanceBudget.enabled,
    },
    randomSeed: 42,
    rayBudget: { enabled: true, scaling: 'fixed', fixed: options.budget },
  });
  const view = referenceViews[options.pose];
  let position = [...view.position];
  state.setCamera(position, view.orientation);
  let phase = 'device',
    frame = -1,
    loss = '',
    disposed = false,
    peakBytes = 0;
  const errors: string[] = [],
    frames: object[] = [];
  const heartbeat = setInterval(
    () =>
      console.log(
        'optical-profile heartbeat',
        JSON.stringify({ phase, frame, title: state.runtime.loadingTitle })
      ),
    15000
  );
  await checkpoint({
    type: 'start',
    options,
    settings: copy(state.store),
    position,
  });
  const renderer = await createRenderer(canvas, state);
  const gpu = renderer.debugGPU!,
    device = gpu.device;
  const profiler = createGpuPassProfiler(device, options.nativeMarkers);
  // Install after the profiler so it still learns pipeline names.
  const compile = device.createComputePipelineAsync.bind(device);
  device.createComputePipelineAsync = async (descriptor) => {
    const entry = descriptor.compute.entryPoint ?? 'main',
      start = performance.now();
    console.log('optical-profile compile-start', entry);
    const pipeline = await compile(descriptor);
    console.log(
      'optical-profile compile-end',
      entry,
      (performance.now() - start).toFixed(1)
    );
    return pipeline;
  };
  device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  void device.lost.then((info) => {
    if (!disposed) loss = info.message || 'GPU device lost';
  });
  const check = () => {
    if (loss || state.runtime.error) throw Error(loss || state.runtime.error);
    if (errors.length) throw Error(errors.join('\n'));
  };
  const pages = () =>
    [...gpu.resources]
      .filter((r) =>
        /^Stable cache (?:point|optical) pool(?: page \d+)?$/.test(r.label)
      )
      .map((r) => ({ label: r.label, size: 'size' in r ? r.size : undefined }));
  // Capture the controller's existing asynchronous GPU feedback. Sampling
  // state at submission can duplicate one result and miss the following one.
  const burstCosts = new Map<
    number,
    Pick<BudgetReport, 'frame' | 'ms' | 'points' | 'times'> & { jobs: number }
  >();
  let burstStart = Infinity;
  const stopObserving = createRoot((dispose) => {
    createComputed(() => {
      const report = state.runtime.rays.budget;
      if (!report?.gpu || report.frame <= burstStart) return;
      untrack(() =>
        burstCosts.set(report.frame, {
          frame: report.frame,
          ms: report.ms,
          points: report.points,
          jobs: report.work.jobs,
          times: { ...report.times },
        })
      );
    });
    return dispose;
  });
  try {
    phase = 'scene';
    if (options.scene === 'reference') {
      await renderer.loadScene(await loadReferenceScene());
      state.setCamera(position, view.orientation);
    } else {
      const { loadCatalogScene, applyScene } = await import(
        '../../src/scene/catalog'
      );
      const scene = await loadCatalogScene(
        options.scene,
        'full',
        (message) => console.log('optical-profile', message),
        undefined,
        renderer.textureCompressionSupported
      );
      applyScene(state, scene, options.scene);
      await renderer.loadScene(scene);
      state.setRuntime('animation', 'playing', false);
      state.setRuntime('animation', 'followCamera', false);
      position = Array.from(state.runtime.position);
    }
    if (reference) {
      const s = state.store;
      for (const key of [
        'exposure',
        'skybox',
        'sunIntensity',
        'sunDirection',
        'environmentIntensity',
      ] as const) {
        if (JSON.stringify(reference[key]) !== JSON.stringify(s[key]))
          throw Error('Offline lighting mismatch: ' + key);
      }
      for (const [key, v] of Object.entries(reference.lens)) {
        if (v !== s.camera[key as keyof typeof s.camera])
          throw Error('Offline camera mismatch: ' + key);
      }
      if (
        s.gi.bouncesDepth !== reference.depth ||
        s.residuals.bounces !== reference.depth
      )
        throw Error('Offline depth mismatch');
      state.setCamera(...reference.camera);
      position = Array.from(state.runtime.position);
    }
    await device.queue.onSubmittedWorkDone();
    check();
    if (canvas.width !== options.width || canvas.height !== options.height)
      throw Error(`Unexpected profile size ${canvas.width}x${canvas.height}`);
    await checkpoint({
      type: 'setup',
      settings: copy(state.store),
      position,
      orientation: [...state.runtime.orientation],
      gpu: copy(gpu.info),
      width: canvas.width,
      height: canvas.height,
      memoryBytes: renderer.memoryBytes,
      memoryReport: copy(renderer.memoryReport),
    });
    let totalFrame = 0;
    const snapshot = async () => {
      if (
        reference &&
        state.runtime.counter > 0 &&
        [state.runtime.position, state.runtime.orientation].every((v, j) =>
          Array.from(v).every(
            (x, i) => Math.abs(x - reference.camera[j][i]) < 1e-5
          )
        )
      ) {
        const input = await renderer.captureLinear();
        const ids = [...gpu.resources].find(
          (r) => r.label === 'Layer geometry triangle and instance IDs'
        );
        const raster =
          ids &&
          'width' in ids &&
          ids.width === input.width &&
          ids.height === input.height
            ? rasterCoverage(input, await readFrontIds(device, ids))
            : undefined;
        const raw = referenceError(input, reference);
        const corrected = state.store.residuals.imagePercent
          ? referenceError(
              await renderer.captureLinear(0, true),
              reference,
              input.pixels
            )
          : undefined;
        await checkpoint({
          type: 'quality',
          raster,
          phase,
          frame: state.runtime.counter,
          raw,
          corrected,
        });
      }
      if (!options.usage) return;
      const pool = renderer.debugPointPool;
      const usage = pool && (await measurePatchUsage(pool));
      if (usage) await checkpoint({ type: 'patches', phase, ...usage });
    };
    for (const [kind, count] of [
      ['warmup', options.warmup],
      ['stationary', options.frames],
      ['moving', options.moveFrames],
    ] as const) {
      phase = kind;
      for (frame = 0; frame < count; frame++, totalFrame++) {
        // Translate rather than setCamera: camera revisions reset history.
        if (kind === 'moving') {
          const delta = (frame + 1) * 0.025;
          state.setRuntime('position', [
            position[0] + delta,
            position[1],
            position[2],
          ]);
          state.cameraMoved();
        }
        const measured = kind !== 'warmup' || options.warmupTimestamps;
        if (measured) profiler.begin();
        const previousBudget = state.runtime.rays.budget?.frame;
        const begin = performance.now();
        state.setTime(begin);
        await renderer.renderFrame(begin);
        const submitMs = performance.now() - begin;
        await device.queue.onSubmittedWorkDone();
        const wallMs = performance.now() - begin;
        check();
        const stages = measured
          ? ((await profiler.end()) as Record<
              string,
              { passes: number; gpuMs: number }
            >)
          : {};
        const gpuMs = Object.values(stages).reduce(
          (sum, stage) => sum + stage.gpuMs,
          0
        );
        peakBytes = Math.max(peakBytes, renderer.memoryBytes);
        if (state.store.performanceBudget.enabled) {
          const until = performance.now() + 500;
          while (
            state.runtime.rays.budget?.frame === previousBudget &&
            performance.now() < until
          )
            await new Promise((resolve) => setTimeout(resolve, 0));
          const feedback = state.runtime.rays.budget;
          if (!feedback?.gpu || feedback.frame !== totalFrame + 1)
            throw Error(
              `Missing GPU budget feedback for frame ${totalFrame + 1}`
            );
        }
        const record = {
          budget:
            state.runtime.rays.budget &&
            state.runtime.rays.budget.frame !== previousBudget
              ? copy(state.runtime.rays.budget)
              : undefined,
          type: 'frame',
          phase: kind,
          frame,
          totalFrame,
          counter: state.runtime.counter,
          position: [...state.runtime.position],
          submitMs,
          wallMs,
          gpuMs,
          stages,
          cpu: measured ? copy(gpu.profiling.lastFrame) : undefined,
          memoryBytes: renderer.memoryBytes,
          pages: pages(),
        };
        frames.push(record);
        await checkpoint(record);
      }
      await snapshot();
    }
    // Measure sustained rendering separately. Per-pass queries, checkpoint
    // IO and per-frame waits above make latency unsuitable for an FPS claim.
    const steps = options.throughputFrames;
    let throughputFrames = 0;
    if (steps) {
      burstStart = state.runtime.counter;
      const phases = ['stationary', 'reverse translation'];
      if (reference && steps === options.moveFrames) phases.push('recovery');
      for (const motion of phases) {
        phase = 'throughput-' + motion;
        const pending: Promise<void>[] = [];
        const completions: number[] = [];
        let scheduledJobs = 0;
        let framesWithJobs = 0;
        const startCounter = state.runtime.counter;
        const start = performance.now();
        for (frame = 0; frame < steps; frame++) {
          if (pending.length >= 2) await pending.shift();
          if (motion === 'reverse translation') {
            const offset = 0.025 * (options.moveFrames - frame - 1);
            state.setRuntime('position', [
              position[0] + offset,
              position[1],
              position[2],
            ]);
            state.cameraMoved();
          }
          const now = performance.now();
          state.setTime(now);
          await renderer.renderFrame(now);
          const allowance = state.runtime.rays.allowance;
          scheduledJobs += allowance;
          if (allowance > 0) framesWithJobs++;
          pending.push(
            device.queue.onSubmittedWorkDone().then(() => {
              completions.push(performance.now() - start);
            })
          );
          peakBytes = Math.max(peakBytes, renderer.memoryBytes);
          check();
        }
        await Promise.all(pending);
        check();
        if (state.runtime.counter - startCounter !== steps)
          throw Error(
            'Renderer did not advance through the entire throughput phase'
          );
        throughputFrames += steps;
        const elapsedMs = completions[steps - 1];
        const budgetSamples = Array.from(burstCosts.values()).filter(
          (entry) =>
            entry.frame > startCounter && entry.frame <= startCounter + steps
        );
        const intervals = completions
          .map((t, i) => t - (completions[i - 1] ?? 0))
          .sort((a, b) => a - b);
        await checkpoint({
          type: 'throughput',
          phase: motion,
          frames: steps,
          scheduledJobs,
          framesWithJobs,
          elapsedMs,
          fps: (1000 * steps) / elapsedMs,
          medianMs: intervals[Math.ceil(steps * 0.5) - 1],
          p95Ms: intervals[Math.ceil(steps * 0.95) - 1],
          worstMs: intervals[steps - 1],
          completions,
          budgetSamples,
        });
        await snapshot();
      }
    }
    phase = 'capture';
    const image = await renderer.captureLinear();
    const words = new Uint32Array(
      image.pixels.buffer,
      image.pixels.byteOffset,
      image.pixels.length
    );
    let hash = 2166136261,
      finite = true,
      minimum = Infinity,
      maximum = -Infinity;
    const sum = [0, 0, 0, 0];
    for (let i = 0; i < words.length; i++) {
      hash = Math.imul(hash ^ words[i], 16777619) >>> 0;
      const value = image.pixels[i];
      finite &&= Number.isFinite(value);
      minimum = Math.min(minimum, value);
      maximum = Math.max(maximum, value);
      sum[i % 4] += value;
    }
    const signature = {
      width: image.width,
      height: image.height,
      finite,
      minimum,
      maximum,
      mean: sum.map((v) => v / (words.length / 4)),
      fnv1a32: hash.toString(16).padStart(8, '0'),
    };
    await checkpoint({ type: 'capture-ready', signature });
    let usage: Awaited<ReturnType<typeof measureOpticalUsage>> | undefined;
    if (options.usage) {
      phase = 'usage';
      await checkpoint({ type: 'usage-start' });
      usage = await measureOpticalUsage(gpu, renderer.debugPointPool);
      await checkpoint({ type: 'usage', ...usage });
    }
    check();
    return {
      passed: finite && errors.length === 0,
      frames: frames.length + throughputFrames,
      peakBytes,
      pages: pages(),
      signature,
      usage,
      errors,
      memoryReport: copy(renderer.memoryReport),
    };
  } catch (error) {
    // Device removal may also reject a stage fence. Preserve the original
    // exception so its stage and batch information survives the loss event.
    const detail = String(error);
    const message =
      loss && !detail.includes(loss) ? detail + '\n' + loss : detail;
    await checkpoint({
      type: 'error',
      phase,
      frame,
      error: message,
      errors,
      memoryBytes: renderer.memoryBytes,
    });
    return {
      passed: false,
      error: message,
      frames: frames.length,
      phase,
      frame,
      peakBytes,
      errors,
    };
  } finally {
    stopObserving();
    clearInterval(heartbeat);
    disposed = true;
    profiler.dispose();
    await renderer.dispose();
    pointPoolDebug.setPointPoolPageBytes(undefined);
    splitDebug.setPointPoolSplitOptical?.(undefined);
    state.disposeState();
  }
}
