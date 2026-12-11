import { glMatrix } from 'gl-matrix';
import { createRenderer } from '../../src/render';
import { createAppState } from '../../src/store';
import { loadReferenceScene, referencePreset } from '../../src/scene/presets';
import { createGpuPassProfiler } from './gpu-pass-profiler.mjs';
import * as pointPoolDebug from '../../src/pointPool';
import { measureOpticalUsage } from './optical-usage';

type Options = {
  width: number;
  height: number;
  warmup: number;
  frames: number;
  moveFrames: number;
  budget: number;
  pose: 'reflective' | 'overview';
  stages: boolean;
  warmupTimestamps: boolean;
  poolMiB: number | null;
  pageMiB: number | null;
  splitOptical: boolean | null;
  usage: boolean;
};
const checkpoint = (event: object): Promise<void> =>
  (
    window as unknown as {
      opticalProfileCheckpoint: (event: object) => Promise<void>;
    }
  ).opticalProfileCheckpoint(event);
const copy = <T>(value: T): T => JSON.parse(JSON.stringify(value));

/** Preserve the real optical scene and preset; only seed and fixed job budget
 * are explicit so width/height comparisons do not silently alter workload. */
export async function profileOpticalCache(options: Options) {
  glMatrix.setMatrixArrayType(Array);
  const canvas = document.createElement('canvas');
  canvas.style.cssText = `width:${options.width}px;height:${options.height}px;display:block`;
  document.body.append(canvas);
  const state = createAppState();
  const splitDebug = pointPoolDebug as typeof pointPoolDebug & {
    setPointPoolSplitOptical?: (enabled?: boolean) => void;
  };
  const settings = structuredClone(referencePreset.settings);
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
    randomSeed: 42,
    rayBudget: { enabled: true, scaling: 'fixed', fixed: options.budget },
  });
  const position =
    options.pose === 'overview' ? [0, 0, 3] : [8.408539, 0, -0.9];
  state.setCamera(position);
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
  const profiler = createGpuPassProfiler(device);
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
  try {
    phase = 'scene';
    await renderer.loadScene(await loadReferenceScene());
    state.setCamera(position);
    await device.queue.onSubmittedWorkDone();
    check();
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
        const record = {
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
      frames: frames.length,
      peakBytes,
      pages: pages(),
      signature,
      usage,
      errors,
      memoryReport: copy(renderer.memoryReport),
    };
  } catch (error) {
    await checkpoint({
      type: 'error',
      phase,
      frame,
      error: loss || String(error),
      errors,
      memoryBytes: renderer.memoryBytes,
    });
    return {
      passed: false,
      error: loss || String(error),
      frames: frames.length,
      phase,
      frame,
      peakBytes,
      errors,
    };
  } finally {
    clearInterval(heartbeat);
    disposed = true;
    profiler.dispose();
    await renderer.dispose();
    pointPoolDebug.setPointPoolPageBytes(undefined);
    splitDebug.setPointPoolSplitOptical?.(undefined);
    state.disposeState();
  }
}
