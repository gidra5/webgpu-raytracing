import { sequentialReference } from './sequential-reference';
import { createStackRaster } from '../../src/geometryRaster';
import { glMatrix, quat, vec3 } from 'gl-matrix';
import { createRenderer } from '../../src/render';
import { createAppState, ShadingModel } from '../../src/store';
import { loadReferenceScene, referencePreset } from '../../src/scene/presets';
import {
  loadCatalogScene,
  settingsForScene,
  sceneCamera,
} from '../../src/scene/catalog';
import { createGpuPassProfiler } from './gpu-pass-profiler.mjs';
import type { RasterExperiment } from '../../src/rasterWork';
import { adaptiveExperiment } from './adaptive';
import type { Options } from './adaptive-benchmark';

function difference(
  ref: Float32Array,
  value: Float32Array,
  prevRef?: Float32Array,
  prev?: Float32Array
) {
  let error = 0,
    energy = 0,
    temporal = 0,
    visible = 0;
  for (let i = 0; i < value.length; i++) {
    if (i % 4 === 3) continue;
    const d = value[i] - ref[i];
    if (!Number.isFinite(d)) throw Error('Nonfinite radiance');
    error += d * d;
    energy += ref[i] * ref[i];
    visible += Number(Math.abs(d) > 0.1);
    if (prevRef && prev) temporal += (d - (prev[i] - prevRef[i])) ** 2;
  }
  return {
    relativeRMSE: Math.sqrt(error / Math.max(1e-12, energy)),
    temporalRMSE: prev ? Math.sqrt(temporal / Math.max(1e-12, energy)) : null,
    channelsOverPointOne: visible / (value.length * 0.75),
  };
}

/** The benchmark server injects the attachment callback into the two factories
 * in memory. The interactive app and the production bundle never import it. */
export async function compareFrames(
  progress: (v: unknown) => Promise<void>,
  sceneId: string,
  layersList: number[],
  options: {
    adaptive: Omit<Options, 'modes'> & {
      modes: (Options['modes'][number] | 'stack')[];
    };
    widths: number[];
    local?: boolean[];
  }
) {
  glMatrix.setMatrixArrayType(Array);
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
  const settings =
    sceneId === 'reference'
      ? referencePreset.settings
      : settingsForScene(scene, sceneId);
  const camera =
    sceneId === 'reference'
      ? { position: [8.408539, 0, -0.9], orientation: [0, 0, 0, 1] }
      : sceneCamera(scene);
  const errors: string[] = [],
    results = [];
  for (const width of options.widths.length ? options.widths : [512])
    for (const layers of layersList.length ? layersList : [4])
      for (const local of options.local ?? [false]) {
        const height = width === 512 ? 384 : (width * 9) / 16;
        const baseline: Float32Array[] = [];
        const scope = globalThis as typeof globalThis & {
          benchmarkGeometry?: RasterExperiment;
        };
        const contexts: Parameters<RasterExperiment>[0][] = [];
        const encoders: ReturnType<RasterExperiment>[] = [];
        const scratch = new Set<GPUBuffer | GPUTexture>();
        let useStack = false;
        const stack = createStackRaster();
        scope.benchmarkGeometry = (ctx) => {
          const index =
            contexts.push({ ...ctx, own: (r) => scratch.add(r) }) - 1;
          const reference = sequentialReference(ctx)!;
          const current = options.adaptive.modes.includes('stack')
            ? stack(ctx)
            : undefined;
          return (e, pose, rev) =>
            (encoders[index] ?? (useStack ? current! : reference))(
              e,
              pose,
              rev
            );
        };
        const canvas = document.createElement('canvas');
        canvas.style.cssText =
          'width:' + width + 'px;height:' + height + 'px;display:block';
        document.body.append(canvas);
        const state = createAppState();
        state.setSettings({
          ...structuredClone(settings),
          resolutionScale: 1,
          shadingModel: ShadingModel.Diffuse,
          directionalSamples: false,
          gi: { enabled: false },
          randomSeed: 42,
          rayBudget: { enabled: true, scaling: 'fixed', fixed: 65536 },
          gBuffer: { layers },
          debugVisibility: local,
          debugVisibilityLocal: local,
          reprojection: {
            ...settings.reprojection,
            pathReprojection: false,
            secondaryViews: true,
            secondaryPlanes: true,
            secondaryDepthResolution: width === 512 ? 64 : 128,
          },
        });
        const renderer = await createRenderer(canvas, state);
        const gpu = renderer.debugGPU!,
          device = gpu.device,
          profiler = createGpuPassProfiler(device);
        device.addEventListener('uncapturederror', (e) =>
          errors.push(e.error.message)
        );
        try {
          await progress({ phase: 'frame setup', sceneId, width, layers });
          await renderer.loadScene(scene);
          // Prime allocation and the previous camera before the first measured
          // restart. Every subsequent mode starts from this same end pose.
          const end = quat.rotateY(
            quat.create(),
            camera.orientation as quat,
            -0.15
          );
          state.setCamera(
            [camera.position[0] - 0.65, camera.position[1], camera.position[2]],
            Array.from(end)
          );
          for (let f = 0; f < 3; f++) await renderer.renderFrame(800 + f * 16);
          await device.queue.onSubmittedWorkDone();
          for (const mode of options.adaptive.modes) {
            const experiment =
              mode === 'baseline' || mode === 'stack' || layers === 1
                ? undefined
                : adaptiveExperiment(mode, false, options.adaptive.rows);
            useStack = mode === 'stack';
            encoders.length = 0;
            for (const r of scratch) r.destroy();
            scratch.clear();
            if (experiment) {
              for (const ctx of contexts) encoders.push(experiment.attach(ctx));
              if (!encoders.length || encoders.some((e) => !e))
                throw Error(
                  'Unsupported geometry setup ' + experiment.fallback.join(', ')
                );
            }
            state.setCamera(camera.position, camera.orientation);
            await renderer.restartSampling();
            let previous: Float32Array | undefined;
            const frames = [];
            const trajectory = [
              [0, 0],
              [0.025, 0],
              [0.025, 0.07],
              [1, 0.42],
              [-0.65, -0.15],
              [-0.65, -0.15],
            ];
            for (let f = -6; f < trajectory.length; f++) {
              const [dx, angle] = trajectory[Math.max(0, f)];
              if (f > 0 && f < 5) {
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
              }
              const now = 1000 + (6 + f) * 16;
              state.setTime(now);
              if (f >= 0) profiler.begin();
              await renderer.renderFrame(now);
              await device.queue.onSubmittedWorkDone();
              if (errors.length || gpu.lostReason || state.runtime.error)
                throw Error(errors[0] ?? gpu.lostReason ?? state.runtime.error);
              if (f < 0) continue;
              const stages = (await profiler.end()) as Record<
                string,
                { gpuMs: number }
              >;
              const image = await renderer.captureLinear();
              if (image.width !== width || image.height !== height)
                throw Error('Unexpected capture dimensions');
              if (!baseline[f]) baseline[f] = image.pixels;
              frames.push({
                f,
                sampleIndex: state.runtime.sampling.frame,
                seed: state.runtime.sampling.resolvedSeed,
                gpuMs: Object.values(stages).reduce((s, t) => s + t.gpuMs, 0),
                ...difference(
                  baseline[f],
                  image.pixels,
                  baseline[f - 1],
                  previous
                ),
              });
              if (f === 3 || f === 5) {
                const preview = document.createElement('canvas');
                preview.width = width;
                preview.height = height;
                const drawing = preview.getContext('2d')!;
                const rgba = drawing.createImageData(width, height);
                // Linear history starts at the bottom of the viewport.
                for (let y = 0; y < height; y++) {
                  const src = (height - 1 - y) * width * 4;
                  for (let j = 0; j < width * 4; j++) {
                    const x = Math.max(0, image.pixels[src + j]);
                    rgba.data[y * width * 4 + j] =
                      j % 4 === 3 ? 255 : 255 * Math.pow(x / (1 + x), 1 / 2.2);
                  }
                }
                drawing.putImageData(rgba, 0, 0);
                const save = (
                  window as unknown as {
                    saveAdaptiveFrame: (
                      name: string,
                      data: string
                    ) => Promise<void>;
                  }
                ).saveAdaptiveFrame;
                await save(
                  [width, layers, Number(local), results.length, mode, f].join(
                    '-'
                  ),
                  preview.toDataURL('image/png').split(',')[1]
                );
              }
              previous = image.pixels;
            }
            const allocation =
              renderer.memoryReport.categories.find((c) => c.id === 'adaptive')
                ?.bytes ?? 0;
            if (experiment && !allocation)
              throw Error(
                'Renderer did not use adaptive geometry: ' +
                  experiment.fallback.join(',')
              );
            const snapshot = options.adaptive.metrics
              ? await renderer.cacheSnapshot()
              : undefined;
            const result = {
              sceneId,
              mode,
              width,
              height,
              layers,
              local,
              allocation,
              frames,
              retained: snapshot?.records.length,
              survivors: snapshot?.records.filter(
                (r) => r.birth < state.runtime.counter
              ).length,
            };
            results.push(result);
            await progress(result);
          }
        } finally {
          for (const r of scratch) r.destroy();
          profiler.dispose();
          await renderer.dispose();
          state.disposeState();
          canvas.remove();
          delete scope.benchmarkGeometry;
        }
      }
  return { errors, results };
}
