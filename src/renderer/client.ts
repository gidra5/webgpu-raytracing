import { batch, createEffect, createRoot, createSignal } from 'solid-js';
import { unwrap } from 'solid-js/store';
import { vec3, quat } from 'gl-matrix';
import { appState, type AppState, type RendererSettings } from '../store';
import type { CapturedLinearFrame, CapturedFrame } from '../render';
import type { CacheSnapshot } from '../multiview/inspection';
import type { VisibilityQuery, VisibilityResult } from '../visibility/types';
import type {
  RendererCommand,
  WorkerMessage,
  WorkerRequest,
  SceneSummary,
  WorkerFrame,
} from './protocol';
import { createLatestFrame } from './latestFrame';

const clone = <T>(value: T): T => structuredClone(unwrap(value));
export const supportsRendererWorker = () =>
  typeof Worker !== 'undefined' &&
  typeof HTMLCanvasElement.prototype.transferControlToOffscreen === 'function';
/** The UI owns input/settings. Scene data, animation, GPU resources and frame work stay in one worker. */
export async function createWorkerRenderer(
  canvas: HTMLCanvasElement,
  state: AppState = appState,
  signal?: AbortSignal
) {
  signal?.throwIfAborted();
  // Check ownership before starting a worker, so a failed transfer cannot leak it.
  const offscreen = canvas.transferControlToOffscreen();
  const client = createRoot((disposeRoot) => {
    const worker = new Worker(
      new URL('./renderer.worker.ts', import.meta.url),
      { type: 'module', name: 'Scene renderer' }
    );
    const [scene, setScene] = createSignal<SceneSummary>();
    const pending = new Map<
      number,
      {
        resolve: (value: unknown) => void;
        reject: (reason: unknown) => void;
        cleanup: () => void;
      }
    >();
    let serial = 0,
      stopped = false,
      failed = false,
      automatic = false,
      paused = false,
      loading = false,
      activeLoad = 0;
    let settingsVersion = 0,
      lastSentSettings = -1,
      poseVersion = 0,
      applyingRemote = false;
    let settings = clone(state.store),
      animation = clone(state.runtime.animation);
    let animationChanges: Partial<typeof animation> = {};
    let lastInputStamp = '';
    let startSettings: RendererSettings | undefined;
    let loadAbort: AbortController | undefined;
    let disposal: Promise<void> | undefined;
    createEffect(() => {
      // Read through Solid's proxy so nested UI edits invalidate this snapshot.
      settings = JSON.parse(JSON.stringify(state.store));
      if (!applyingRemote) settingsVersion++;
    });
    createEffect(() => {
      const next = JSON.parse(
        JSON.stringify(state.runtime.animation)
      ) as typeof animation;
      if (!applyingRemote)
        for (const key of Object.keys(next) as (keyof typeof next)[])
          if (next[key] !== animation[key])
            (animationChanges as Record<string, unknown>)[key] = next[key];
      animation = next;
    });
    createEffect(() => {
      Array.from(state.runtime.position);
      Array.from(state.runtime.orientation);
      poseVersion++;
    });
    const viewport = () => ({
      width: Math.max(1, canvas.clientWidth),
      height: Math.max(1, canvas.clientHeight),
      pixelRatio: devicePixelRatio || 1,
    });
    const request = (
      command: RendererCommand,
      signal?: AbortSignal,
      transfer: Transferable[] = []
    ) => {
      const id = ++serial;
      const promise = new Promise<unknown>((resolve, reject) => {
        if (stopped && command.method !== 'dispose') {
          reject(new DOMException('Renderer disposed', 'AbortError'));
          return;
        }
        if (signal?.aborted) {
          reject(new DOMException('Cancelled', 'AbortError'));
          return;
        }
        const abort = () => {
          pending.delete(id);
          worker.postMessage({ cancel: id } satisfies WorkerRequest);
          reject(new DOMException('Cancelled', 'AbortError'));
        };
        pending.set(id, {
          resolve,
          reject,
          cleanup: () => signal?.removeEventListener('abort', abort),
        });
        signal?.addEventListener('abort', abort, { once: true });
        try {
          worker.postMessage({ id, command } satisfies WorkerRequest, transfer);
        } catch (error) {
          pending.delete(id);
          signal?.removeEventListener('abort', abort);
          reject(error);
        }
      });
      return { id, promise };
    };
    const remote = (action: () => void) => {
      applyingRemote = true;
      try {
        batch(action);
      } finally {
        applyingRemote = false;
      }
    };
    const submitFrame = async (
      capture = false,
      inputOnly = false,
      time?: number
    ) => {
      const input: WorkerFrame = {
        capture,
        time,
        viewport: viewport(),
        settingsVersion,
        pose: {
          position: Array.from(state.runtime.position),
          orientation: Array.from(state.runtime.orientation),
          revision: state.runtime.cameraRevision,
          version: poseVersion,
        },
      };
      if (lastSentSettings !== settingsVersion) {
        input.settings = settings;
        lastSentSettings = settingsVersion;
      }
      if (Object.keys(animationChanges).length) {
        input.animation = animationChanges;
        animationChanges = {};
      }
      return (await request({
        method: inputOnly ? 'input' : 'frame',
        frame: input,
      }).promise) as CapturedFrame | void;
    };
    const frames = createLatestFrame(
      () => submitFrame(false, true),
      (error) => {
        failed = true;
        frames.clear();
        state.setRuntime('error', String(error));
      }
    );
    worker.onmessage = (event: MessageEvent<WorkerMessage>) => {
      const message = event.data;
      if ('kind' in message) {
        // A retiring worker may finish a load or report device loss after a
        // replacement has mounted. Only its disposal acknowledgement still matters.
        if (stopped) return;
        if (message.kind === 'runtime') {
          // Queued telemetry from an aborted scene must not replace the latest
          // load's status, scene title, camera or allocation report.
          if (message.request !== activeLoad) return;
          remote(() => {
            state.setRuntime(message.patch);
            if (message.pose && message.pose.version === poseVersion) {
              state.setRuntime(
                'position',
                vec3.fromValues(
                  ...(message.pose.position as [number, number, number])
                )
              );
              state.setRuntime(
                'orientation',
                quat.fromValues(
                  ...(message.pose.orientation as [
                    number,
                    number,
                    number,
                    number,
                  ])
                )
              );
            }
          });
        } else if (message.kind === 'settingsRejected') {
          if (message.request !== activeLoad) return;
          if (message.version === settingsVersion)
            remote(() => state.setSettings(message.settings));
          state.setRuntime('error', message.error);
        } else if (message.kind === 'scene' && message.request === activeLoad) {
          animationChanges = {};
          const preserveCamera = message.preserveCamera && scene();
          const edited = Object.fromEntries(
            Object.keys(settings)
              .filter(
                (key) =>
                  JSON.stringify(settings[key]) !==
                  JSON.stringify(startSettings?.[key])
              )
              .map((key) => [key, settings[key]])
          );
          setScene(message.scene);
          remote(() => {
            state.setSettings(message.scene.settings);
            if (!preserveCamera)
              state.setCamera(
                message.scene.pose.position,
                message.scene.pose.orientation
              );
          });
          if (Object.keys(edited).length) state.setSettings(edited);
          lastSentSettings = -1;
        }
        return;
      }
      const entry = pending.get(message.id);
      if (!entry) return;
      pending.delete(message.id);
      entry.cleanup();
      if (message.ok === true) entry.resolve(message.value);
      else
        entry.reject(
          new DOMException(
            message.error,
            message.aborted ? 'AbortError' : 'OperationError'
          )
        );
    };
    const fail = (error: unknown) => {
      failed = true;
      frames.clear();
      if (!stopped) state.setRuntime('error', String(error));
      for (const entry of pending.values()) {
        entry.cleanup();
        entry.reject(error);
      }
      pending.clear();
    };
    worker.onerror = (event) =>
      fail(
        new Error(
          'Renderer worker stopped: ' +
            event.message +
            '. Reload to restart it.'
        )
      );
    worker.onmessageerror = () =>
      fail(
        new Error('Cannot read renderer worker response. Reload to restart it.')
      );
    const ready = request(
      { method: 'init', canvas: offscreen, viewport: viewport(), settings },
      undefined,
      [offscreen]
    ).promise;
    return {
      ready,
      scene,
      tick() {
        if (stopped || paused || failed || loading || !scene()) return;
        const size = viewport(),
          stamp = [
            poseVersion,
            settingsVersion,
            size.width,
            size.height,
            size.pixelRatio,
            JSON.stringify(animationChanges),
          ].join('/');
        if (stamp !== lastInputStamp || !automatic) {
          lastInputStamp = stamp;
          frames.offer(0);
        }
        if (!automatic) {
          automatic = true;
          void request({ method: 'start' }).promise.catch(fail);
        }
      },
      async stop() {
        paused = true;
        automatic = false;
        frames.clear();
        await request({ method: 'stop' }).promise;
      },
      resume() {
        paused = false;
        lastInputStamp = '';
      },
      renderFrame: (now = performance.now(), capture = false) =>
        submitFrame(capture, false, now + performance.timeOrigin),
      get memoryReport() {
        return state.runtime.memory;
      },
      async loadCatalogScene(
        id: string,
        profile: 'full' | 'preview' = 'full',
        signal?: AbortSignal
      ) {
        signal?.throwIfAborted();
        loadAbort?.abort();
        const abort = new AbortController();
        loadAbort = abort;
        const cancel = () => abort.abort();
        signal?.addEventListener('abort', cancel, { once: true });
        loading = true;
        frames.clear();
        startSettings = clone(state.store);
        const load = request(
          {
            method: 'load',
            sceneId: id,
            profile,
            settings: clone(state.store),
          },
          abort.signal
        );
        activeLoad = load.id;
        try {
          await load.promise;
          if (activeLoad === load.id) failed = false;
        } finally {
          signal?.removeEventListener('abort', cancel);
          if (activeLoad === load.id) loading = false;
        }
      },
      inspectGI: () => request({ method: 'inspectGI' }).promise,
      queryVisibility: (queries: VisibilityQuery[], reference = false) =>
        request({ method: 'queryVisibility', queries, reference })
          .promise as Promise<VisibilityResult[]>,
      visibilitySnapshot: () =>
        request({ method: 'visibilitySnapshot' }).promise,
      inspectTransport: () => request({ method: 'inspectTransport' }).promise,
      cacheSnapshot: () =>
        request({ method: 'cacheSnapshot' }).promise as Promise<
          CacheSnapshot | undefined
        >,
      captureLinear: (layer = 0) =>
        request({ method: 'captureLinear', layer })
          .promise as Promise<CapturedLinearFrame>,
      restartSampling: () => request({ method: 'restartSampling' }).promise,
      resize() {
        if (!paused && !loading && scene()) frames.offer(0);
      },
      debugBlock: (milliseconds: number) =>
        request({ method: 'debugBlock', milliseconds }).promise,
      dispose() {
        if (disposal) return disposal;
        stopped = true;
        frames.dispose();
        disposeRoot();
        for (const entry of pending.values()) {
          entry.cleanup();
          entry.reject(new DOMException('Renderer disposed', 'AbortError'));
        }
        pending.clear();
        disposal = (async () => {
          let timeout: ReturnType<typeof setTimeout> | undefined;
          try {
            await Promise.race([
              request({ method: 'dispose' }).promise,
              // Let queued GPU work release normally; terminate a stuck worker
              // eventually without blocking input or a page navigation.
              new Promise((resolve) => (timeout = setTimeout(resolve, 30000))),
            ]);
          } finally {
            clearTimeout(timeout);
            worker.onmessage = worker.onerror = worker.onmessageerror = null;
            worker.terminate();
            for (const entry of pending.values()) {
              entry.cleanup();
              entry.reject(new DOMException('Renderer disposed', 'AbortError'));
            }
            pending.clear();
          }
        })();
        return disposal;
      },
    };
  });
  const cancel = () => void client.dispose().catch(() => {});
  signal?.addEventListener('abort', cancel, { once: true });
  if (signal?.aborted) cancel();
  try {
    await client.ready;
    state.setRuntime('renderThread', 'worker');
    return client;
  } catch (error) {
    await client.dispose().catch(() => {});
    throw error;
  } finally {
    signal?.removeEventListener('abort', cancel);
  }
}
export type WorkerRenderer = Awaited<ReturnType<typeof createWorkerRenderer>>;
