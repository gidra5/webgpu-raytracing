import { createEffect } from 'solid-js';
import { unwrap } from 'solid-js/store';
import { glMatrix, vec3, quat } from 'gl-matrix';
import { createAppState } from '../store';
import { createRenderer } from '../render';
import {
  loadCatalogScene,
  applyScene,
  sceneCamera,
  settingsForScene,
  sceneCatalog,
} from '../scene/catalog';
import type { SceneAsset, SceneCamera } from '../scene/gltf';
import type { RenderViewport } from '../renderSurface';
import type {
  RendererCommand,
  WorkerRequest,
  WorkerMessage,
  SceneSummary,
  WorkerFrame,
} from './protocol';

glMatrix.setMatrixArrayType(Array);
const state = createAppState();
let renderer: Awaited<ReturnType<typeof createRenderer>>;
let viewport: RenderViewport;
let scene: SceneAsset | undefined;
let resetCamera: SceneCamera | undefined;
let sceneId = 'reference',
  disposed = false,
  lastTelemetry = 0,
  lastPoseVersion = 0,
  lastCameraRevision = -1;
let loadRequest: { id: number; abort: AbortController } | undefined;
let runtimeRequest = 0;
let serial = Promise.resolve();
let running = false,
  loading = false;
let pendingInput: WorkerFrame | undefined, lastInput: WorkerFrame | undefined;
let cancelNext: (() => void) | undefined;
const persistentInput = (input: WorkerFrame): WorkerFrame => ({
  ...input,
  settings: undefined,
  animation: undefined,
  capture: false,
  time: undefined,
});
function errorMessage(error: unknown) {
  const lost = renderer?.deviceLostReason;
  if (!lost) return String(error);
  if (error instanceof Error && error.message.includes(lost))
    return error.message;
  return `GPU device lost: ${lost.replace(/[.\s]+$/, '')}. Reload the renderer to recover.`;
}
function scheduleFrame() {
  if (
    !running ||
    loading ||
    disposed ||
    cancelNext ||
    (!pendingInput && !lastInput)
  )
    return;
  const begin = () => {
    cancelNext = undefined;
    const draw = async () => {
      if (!running || loading || disposed) return;
      const input = pendingInput ?? lastInput;
      if (!input) return;
      pendingInput = undefined;
      lastInput = persistentInput(input);
      try {
        await drawFrame({ ...input, capture: false });
      } catch (error) {
        running = false;
        state.setRuntime('error', errorMessage(error));
        publish(true);
      }
    };
    serial = serial.then(draw, draw);
    void serial.then(scheduleFrame);
  };
  if (typeof requestAnimationFrame === 'function') {
    const id = requestAnimationFrame(begin);
    cancelNext = () => cancelAnimationFrame(id);
  } else {
    const id = setTimeout(begin, 16);
    cancelNext = () => clearTimeout(id);
  }
}
let telemetryTimer: ReturnType<typeof setTimeout> | undefined;
let lastMemory: unknown,
  lastLayers: unknown,
  lastClips: unknown,
  lastRetained = -1,
  lastCacheActive = false;
const clone = <T>(value: T): T => structuredClone(unwrap(value));
const send = (message: WorkerMessage) => postMessage(message);
function publish(force = false) {
  if (disposed) return;
  if (runtimeRequest !== (loadRequest?.id ?? 0)) return;
  if (!force && performance.now() - lastTelemetry < 100) return;
  lastTelemetry = performance.now();
  const r = state.runtime;
  const patch: Partial<typeof r> = {
    counter: r.counter,
    error: r.error,
    view: Array.from(r.view) as typeof r.view,
    loadingTitle: r.loadingTitle,
    loadMs: r.loadMs,
    sceneId: r.sceneId,
    sceneTitle: r.sceneTitle,
    sceneProfile: r.sceneProfile,
    gpuDescription: r.gpuDescription,
    timestampSupported: r.timestampSupported,
    historyBufferLimitBytes: r.historyBufferLimitBytes,
    memoryBytes: r.memoryBytes,
    timings: clone(r.timings),
    animation: clone(r.animation),
    sampling: clone(r.sampling),
    rays: clone(r.rays),
    visibility: clone(r.visibility),
  };
  if (r.clips !== lastClips) {
    patch.clips = clone(r.clips);
    lastClips = r.clips;
  }
  if (r.memory?.resources !== lastMemory) {
    patch.memory = clone(r.memory);
    lastMemory = r.memory?.resources;
  }
  if (
    r.multiview.layers !== lastLayers ||
    r.multiview.retained !== lastRetained ||
    r.multiview.active !== lastCacheActive
  ) {
    patch.multiview = clone(r.multiview);
    lastLayers = r.multiview.layers;
    lastRetained = r.multiview.retained;
    lastCacheActive = r.multiview.active;
  }
  send({
    kind: 'runtime',
    request: runtimeRequest,
    patch,
    ...(r.animation.followCamera
      ? {
          pose: {
            position: Array.from(r.position),
            orientation: Array.from(r.orientation),
            version: lastPoseVersion,
          },
        }
      : {}),
  });
}
createEffect(() => {
  state.runtime.loadingTitle;
  state.runtime.error;
  if (telemetryTimer === undefined)
    telemetryTimer = setTimeout(() => {
      telemetryTimer = undefined;
      publish(true);
    }, 100);
});
function summary(): SceneSummary {
  const camera = sceneCamera(scene!);
  return {
    id: sceneId,
    name: scene!.name,
    profile: scene!.profile ?? 'full',
    cameras: clone(scene!.cameras ?? [camera]),
    camera: resetCamera ?? {
      name: 'Reset',
      position: Array.from(state.runtime.position),
      orientation: Array.from(state.runtime.orientation),
    },
    defaults: settingsForScene(scene!, sceneId),
    pose: {
      position: Array.from(state.runtime.position),
      orientation: Array.from(state.runtime.orientation),
    },
    settings: clone(state.store),
  };
}
async function load(
  id: string,
  profile: 'full' | 'preview',
  abort: AbortController,
  request: number
) {
  if (!sceneCatalog.some((entry) => entry.id === id))
    throw Error('Unknown scene: ' + id);
  state.setRuntime('loadingTitle', 'Loading scene…');
  const start = performance.now();
  await renderer.unloadScene();
  scene = undefined;
  resetCamera = undefined;
  abort.signal.throwIfAborted();
  const input = await loadCatalogScene(
    id,
    profile,
    (message) => {
      abort.signal.throwIfAborted();
      state.setRuntime('loadingTitle', message);
    },
    abort.signal,
    renderer.textureCompressionSupported
  );
  abort.signal.throwIfAborted();
  // Prepare the final scene configuration once, before allocating its caches
  // and compiling pipelines. Applying it afterward compiled the old layout first.
  applyScene(state, input, id);
  await renderer.loadScene(input, abort.signal);
  abort.signal.throwIfAborted();
  resetCamera = {
    name: 'Reset',
    position: Array.from(state.runtime.position),
    orientation: Array.from(state.runtime.orientation),
  };
  scene = input;
  sceneId = id;
  state.setRuntime({
    sceneId: id,
    sceneTitle: input.name,
    sceneProfile: input.profile ?? 'full',
    error: '',
    loadMs: performance.now() - start,
    loadingTitle: null,
  });
  if (lastInput)
    lastInput = {
      ...persistentInput(lastInput),
      pose: {
        ...lastInput.pose,
        position: Array.from(state.runtime.position),
        orientation: Array.from(state.runtime.orientation),
      },
    };
  send({ kind: 'scene', request, scene: summary() });
  publish(true);
}
async function drawFrame(input: WorkerFrame) {
  const resized =
    viewport.width !== input.viewport.width ||
    viewport.height !== input.viewport.height ||
    viewport.pixelRatio !== input.viewport.pixelRatio;
  viewport = input.viewport;
  if (input.settings) {
    try {
      state.setSettings(input.settings);
      state.setRuntime('error', '');
    } catch (error) {
      send({
        kind: 'settingsRejected',
        request: runtimeRequest,
        version: input.settingsVersion,
        settings: clone(state.store),
        error: String(error),
      });
      state.setRuntime('error', String(error));
    }
  }
  if (resized) renderer.resize();
  if (input.animation) state.setRuntime('animation', input.animation);
  lastPoseVersion = input.pose.version;
  if (!state.runtime.animation.followCamera) {
    if (lastCameraRevision !== input.pose.revision) {
      state.setCamera(input.pose.position, input.pose.orientation);
      lastCameraRevision = input.pose.revision;
    } else if (
      input.pose.position.some((v, i) => v !== state.runtime.position[i]) ||
      input.pose.orientation.some((v, i) => v !== state.runtime.orientation[i])
    ) {
      state.setRuntime(
        'position',
        vec3.fromValues(...(input.pose.position as [number, number, number]))
      );
      state.setRuntime(
        'orientation',
        quat.fromValues(
          ...(input.pose.orientation as [number, number, number, number])
        )
      );
      state.cameraMoved();
    }
  }
  state.setTime(
    input.time === undefined
      ? performance.now()
      : input.time - performance.timeOrigin
  );
  const capture = await renderer.renderFrame(performance.now(), input.capture);
  publish(!!input.capture);
  return capture;
}
async function execute(
  id: number,
  command: RendererCommand,
  abort?: AbortController
): Promise<unknown> {
  switch (command.method) {
    case 'init':
      viewport = command.viewport;
      state.setSettings(command.settings);
      renderer = await createRenderer(command.canvas, state, () => viewport);
      publish(true);
      return;
    case 'load':
      try {
        runtimeRequest = id;
        abort!.signal.throwIfAborted();
        state.setSettings(command.settings);
        await load(command.sceneId, command.profile, abort!, id);
      } catch (error) {
        if (abort!.signal.aborted) throw error;
        if (
          !scene &&
          command.sceneId !== 'reference' &&
          !renderer.deviceLostReason
        )
          await load('reference', 'full', abort!, id);
        else if (scene)
          send({
            kind: 'scene',
            request: id,
            scene: summary(),
            preserveCamera: true,
          });
        abort!.signal.throwIfAborted();
        state.setRuntime({ error: errorMessage(error), loadingTitle: null });
        publish(true);
        throw error;
      }
      return;
    case 'frame':
      pendingInput = undefined;
      lastInput = persistentInput(command.frame);
      return drawFrame(command.frame);
    case 'start':
      if (!running) {
        // Animation resumes from its retained time, not the elapsed pause.
        state.setRuntime('timings', 'time', 0);
        state.setRuntime('timings', 'dt', 0);
      }
      running = true;
      scheduleFrame();
      return;
    case 'stop':
      running = false;
      cancelNext?.();
      cancelNext = undefined;
      publish(true);
      return;
    case 'input':
      return; // Input updates are coalesced by the message handler.
    case 'updateLighting':
      await renderer.updateLighting(command.change);
      publish(true);
      return;
    case 'restartSampling':
      await renderer.restartSampling();
      publish(true);
      return;
    case 'cacheSnapshot': {
      const snapshot = await renderer.cacheSnapshot();
      publish(true);
      return snapshot;
    }
    case 'captureLinear':
      return renderer.captureLinear(command.layer);
    case 'queryVisibility':
      return renderer.queryVisibility(command.queries, command.reference);
    case 'visibilitySnapshot':
      return renderer.visibilitySnapshot();
    case 'debugBlock': {
      if (!import.meta.env.DEV)
        throw Error('Development diagnostics are unavailable.');
      const end =
        performance.now() + Math.min(1000, Math.max(0, command.milliseconds));
      while (performance.now() < end) {
        /* Test that worker CPU stalls cannot block UI events. */
      }
      return;
    }
    case 'dispose':
      running = false;
      cancelNext?.();
      cancelNext = undefined;
      disposed = true;
      loadRequest?.abort.abort();
      if (telemetryTimer !== undefined) clearTimeout(telemetryTimer);
      await renderer?.dispose();
      state.disposeState();
      return;
  }
}
globalThis.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const message = event.data;
  if ('cancel' in message) {
    if (loadRequest?.id === message.cancel) loadRequest.abort.abort();
    return;
  }
  if (message.command.method === 'input') {
    const input = message.command.frame;
    pendingInput = {
      ...input,
      settings: input.settings ?? pendingInput?.settings,
      animation: { ...pendingInput?.animation, ...input.animation },
    };
    send({ id: message.id, ok: true, value: undefined });
    return;
  }
  if (
    message.command.method === 'stop' ||
    message.command.method === 'dispose'
  ) {
    running = false;
    cancelNext?.();
    cancelNext = undefined;
  }
  let abort: AbortController | undefined;
  if (message.command.method === 'load') {
    loading = true;
    pendingInput = undefined;
    cancelNext?.();
    cancelNext = undefined;
    loadRequest?.abort.abort();
    abort = new AbortController();
    loadRequest = { id: message.id, abort };
  }
  if (message.command.method === 'dispose') loadRequest?.abort.abort();
  const run = async () => {
    try {
      const value = await execute(message.id, message.command, abort);
      send({ id: message.id, ok: true, value });
    } catch (error) {
      if (abort?.signal.aborted && loadRequest?.id === message.id) {
        state.setRuntime('loadingTitle', null);
        publish(true);
      }
      send({
        id: message.id,
        ok: false,
        error: errorMessage(error),
        aborted: abort?.signal.aborted,
      });
    } finally {
      if (message.command.method === 'load' && loadRequest?.id === message.id) {
        loading = false;
        scheduleFrame();
      }
    }
  };
  serial = serial.then(run, run);
};
