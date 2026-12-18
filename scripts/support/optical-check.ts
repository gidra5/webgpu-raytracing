import { glMatrix } from 'gl-matrix';
import { createRenderer } from '../../src/render';
import { createAppState } from '../../src/store';
import { loadReferenceScene } from '../../src/scene/presets';
import { rayPriorityLayout } from '../../src/rays/targets';
import { usesSharedGI } from '../../src/store';

/** Explicit full-resolution regression: toy scenes never grew past the first
 * stable-pool buffer and therefore missed the D3D12 device-hang transition. */
export async function checkOpticalCache(options: {
  width: number;
  height: number;
  frames: number;
  budget: number;
  layers?: number;
  smoke: boolean;
  move?: boolean;
  compileAudit?: boolean;
}) {
  glMatrix.setMatrixArrayType(Array);
  const canvas = document.createElement('canvas');
  canvas.style.cssText = `width:${options.width}px;height:${options.height}px`;
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    ...(options.layers === undefined
      ? {}
      : { gBuffer: { layers: options.layers } }),
    resolutionScale: 1,
    randomSeed: 42,
    rayBudget: { enabled: true, scaling: 'fixed', fixed: options.budget },
    reprojection: { pathReprojection: true },
    ...(options.smoke ? { gi: { enabled: false, bouncesDepth: 2 } } : {}),
  });
  state.setCamera([0, 0, 3]);
  const renderer = await createRenderer(canvas, state);
  if (options.compileAudit) {
    const device = renderer.debugGPU!.device;
    const codes = new WeakMap<GPUShaderModule, string>(),
      previous = new Map<string, string>();
    const module = device.createShaderModule.bind(device);
    device.createShaderModule = (descriptor) => {
      const result = module(descriptor);
      codes.set(result, descriptor.code);
      return result;
    };
    const compile = device.createComputePipelineAsync.bind(device);
    device.createComputePipelineAsync = (descriptor) => {
      const code = codes.get(descriptor.compute.module) ?? '',
        entry = descriptor.compute.entryPoint ?? 'main';
      const old = previous.get(entry);
      let at = 0;
      if (old)
        while (at < Math.min(old.length, code.length) && old[at] === code[at])
          at++;
      console.log(
        'optical-check compile',
        JSON.stringify({
          entry,
          frame: state.runtime.counter,
          bytes: code.length,
          changed: old !== undefined,
          old: old?.slice(Math.max(0, at - 60), at + 160),
          next:
            old === undefined
              ? undefined
              : code.slice(Math.max(0, at - 60), at + 160),
        })
      );
      previous.set(entry, code);
      return compile(descriptor);
    };
  }
  const errors: string[] = [],
    times: number[] = [],
    deficits: { frame: number; value: number }[] = [];
  let disposed = false,
    loss = '',
    pages = 1,
    peakBytes = 0,
    finite = false;
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  void renderer.debugGPU!.device.lost.then((info) => {
    if (!disposed) loss = info.message || 'GPU device lost';
  });
  try {
    await renderer.loadScene(await loadReferenceScene());
    state.setCamera([0, 0, 3]);
    for (let frame = 0; frame < options.frames; frame++) {
      if (options.move && frame >= 80 && frame < 112) {
        state.setRuntime('position', [(frame - 79) * 0.025, 0, 3]);
        state.cameraMoved();
      }
      const begin = performance.now();
      await renderer.renderFrame(frame);
      await renderer.debugGPU!.device.queue.onSubmittedWorkDone();
      if (loss || state.runtime.error) throw Error(loss || state.runtime.error);
      times.push(performance.now() - begin);
      peakBytes = Math.max(peakBytes, renderer.memoryBytes);
      if (
        [...renderer.debugGPU!.resources].some(
          (r) =>
            r.label === 'Stable cache point pool page 2' ||
            r.label === 'Stable cache optical pool'
        )
      )
        pages = 2;
      if (frame % 10 === 0 || frame + 1 === options.frames) {
        const pixels = options.width * options.height;
        const layout = rayPriorityLayout({
          pixels,
          samples: state.store.gBuffer.samples,
          receiverFeedback: usesSharedGI(state.store),
          refinement: 1,
          discovery: 1,
        });
        const root = layout.trees[0].levels.at(-1)!.offset;
        const value = new Float32Array(
          await renderer.readBuffer(
            'Ray priorities and coverage claims',
            (layout.weightsWord + layout.offsets[0] + root) * 4,
            4
          )
        )[0];
        deficits.push({ frame: frame + 1, value });
        console.log(
          'optical-check',
          JSON.stringify({
            frame: frame + 1,
            ms: times.at(-1),
            bytes: renderer.memoryBytes,
            pages,
            deficit: value,
          })
        );
      }
    }
    const image = (await renderer.captureLinear()).pixels;
    finite = image.every(Number.isFinite);
    if (!image.some((value, i) => i % 4 !== 3 && value > 0))
      throw Error('Optical check returned an unlit image');
    if (!finite || errors.length)
      throw Error(errors.join('\n') || 'Nonfinite image');
    if (!options.smoke && pages < 2)
      throw Error('Run did not exercise the second pool buffer');
    return {
      passed: true,
      frames: times.length,
      pages,
      peakBytes,
      times,
      finite,
      errors,
      deficits,
    };
  } catch (error) {
    return {
      passed: false,
      frames: times.length,
      pages,
      peakBytes,
      times,
      finite,
      errors,
      deficits,
      error: loss || String(error),
    };
  } finally {
    disposed = true;
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}
