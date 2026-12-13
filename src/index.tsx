import { render } from 'solid-js/web';
import { onMount, onCleanup, createSignal } from 'solid-js';
import { glMatrix } from 'gl-matrix';
import UI from './UI';
import { createControls } from './controls';
import type { createRenderer } from './render';
import {
  createWorkerRenderer,
  supportsRendererWorker,
  type WorkerRenderer,
} from './renderer/client';
import { appState, defaultSettings } from './store';
import {
  loadCatalogScene,
  availableScenes,
  sceneCatalog,
  resetScene,
  sceneCamera,
  settingsForScene,
} from './scene/catalog';
import { referenceCameras } from './scene/presets';
import type { SceneAsset } from './scene/gltf';
import { initialRenderPaused, persistRenderPaused } from './renderPause';

glMatrix.setMatrixArrayType(Array);
function App() {
  let renderer: Awaited<ReturnType<typeof createRenderer>> | undefined;
  let workerRenderer: WorkerRenderer | undefined;
  let startup: Promise<void> | undefined;
  const lifetime = new AbortController();
  let renderBusy = false;
  const params = new URLSearchParams(location.search);
  const manual =
    import.meta.env.DEV && params.has('capture') && params.has('manual');
  let frame = 0,
    stopped = false;
  let currentScene: SceneAsset | undefined;
  let sceneRequest: AbortController | undefined;
  const [available, setAvailable] = createSignal(new Set(['reference']));
  const [quality, setQuality] = createSignal<'full' | 'preview'>('full');
  const [selectedScene, setSelectedScene] = createSignal('reference');
  // Keep a development hot reload from restarting a deliberately paused GPU.
  const [renderPaused, setRenderPaused] = createSignal(
    initialRenderPaused(
      appState.store.startPaused,
      import.meta.hot?.data.renderPaused
    )
  );
  const toggleRendering = () => {
    const paused = !renderPaused();
    setRenderPaused(paused);
    persistRenderPaused(paused, import.meta.hot?.data);
    if (paused) {
      void workerRenderer
        ?.stop()
        .catch((error) => appState.setRuntime('error', String(error)));
    } else {
      appState.setRuntime('timings', 'time', 0);
      workerRenderer?.resume();
      renderer?.resize();
    }
  };
  let availabilityRequest = 0;
  const refreshAvailable = async (profile = quality()) => {
    const request = ++availabilityRequest;
    const scenes = await availableScenes(profile);
    if (!stopped && request === availabilityRequest) setAvailable(scenes);
  };
  // Context mode/transfer ownership survives disposal. A remount needs a fresh canvas.
  const previousCanvas = document.getElementById('canvas') as HTMLCanvasElement;
  const canvas = previousCanvas.cloneNode(false) as HTMLCanvasElement;
  previousCanvas.replaceWith(canvas);
  const controls = createControls(canvas);
  const reportLoading = (message: string) => {
    appState.setRuntime('loadingTitle', message);
    if (
      import.meta.env.DEV &&
      new URLSearchParams(location.search).has('capture')
    ) {
      const texture = /Uploading texture (\d+)/.exec(message);
      if (!texture || Number(texture[1]) % 64 === 0)
        console.log('[capture] ' + message);
    }
  };
  const selectScene = async (id: string, profile = quality()) => {
    setSelectedScene(id);
    setQuality(profile);
    sceneRequest?.abort();
    const request = new AbortController();
    sceneRequest = request;
    // Keep the latest choice while GPU initialization is still in progress.
    // Startup will load that choice as soon as its renderer is available.
    if (!workerRenderer && !renderer) return;
    const report = (message: string) => {
      request.signal.throwIfAborted();
      reportLoading(message);
    };
    appState.setRuntime('loadingTitle', 'Loading scene…');
    try {
      if (workerRenderer) {
        await workerRenderer.loadCatalogScene(id, profile, request.signal);
        request.signal.throwIfAborted();
        setSelectedScene(workerRenderer.scene()?.id ?? id);
        setQuality(workerRenderer.scene()?.profile ?? profile);
        return;
      }
      const start = performance.now();
      if (!sceneCatalog.some((entry) => entry.id === id))
        throw Error('Unknown scene: ' + id);
      await renderer!.unloadScene();
      request.signal.throwIfAborted();
      currentScene = undefined;
      const scene = await loadCatalogScene(
        id,
        profile,
        report,
        request.signal,
        renderer!.textureCompressionSupported
      );
      request.signal.throwIfAborted();
      resetScene(appState, scene, id, true);
      await renderer!.loadScene(scene, request.signal);
      request.signal.throwIfAborted();
      currentScene = scene;
      setQuality(profile);
      appState.setRuntime({
        sceneId: id,
        sceneTitle: scene.name,
        sceneProfile: scene.profile ?? 'full',
        error: '',
      });
      appState.setRuntime('loadMs', performance.now() - start);
    } catch (e) {
      if (request.signal.aborted) return;
      const loaded = workerRenderer?.scene();
      if (loaded) {
        setSelectedScene(loaded.id);
        setQuality(loaded.profile);
      }
      if (
        !currentScene &&
        id !== 'reference' &&
        renderer &&
        !renderer.deviceLostReason
      ) {
        try {
          const reference = await loadCatalogScene(
            'reference',
            'full',
            report,
            request.signal,
            renderer.textureCompressionSupported
          );
          request.signal.throwIfAborted();
          resetScene(appState, reference, 'reference');
          await renderer.loadScene(reference, request.signal);
          request.signal.throwIfAborted();
          currentScene = reference;
          setSelectedScene('reference');
          setQuality('full');
          appState.setRuntime({
            sceneId: 'reference',
            sceneTitle: reference.name,
          });
        } catch (fallbackError) {
          if (request.signal.aborted) return;
          e = fallbackError;
        }
      }
      request.signal.throwIfAborted();
      appState.setRuntime('error', String(e));
    } finally {
      if (sceneRequest === request) appState.setRuntime('loadingTitle', null);
    }
  };
  onMount(() => {
    const update = (now: number) => {
      if (stopped) return;
      if (!renderPaused() && (workerRenderer || !renderBusy)) controls.update();
      if (workerRenderer && !renderPaused()) workerRenderer.tick();
      else if (
        renderer &&
        !renderPaused() &&
        !renderBusy &&
        !sceneRequest?.signal.aborted &&
        !appState.runtime.loadingTitle
      ) {
        appState.setTime(now);
        renderBusy = true;
        void renderer
          .renderFrame(now)
          .catch((e) => appState.setRuntime('error', String(e)))
          .finally(() => (renderBusy = false));
      }
      frame = requestAnimationFrame(update);
    };
    if (!manual) frame = requestAnimationFrame(update);
    startup = (async () => {
      const retiring = import.meta.hot?.data.rendererDisposal as
        | Promise<void>
        | undefined;
      if (retiring) {
        reportLoading('Releasing previous renderer…');
        await retiring;
        lifetime.signal.throwIfAborted();
      }
      reportLoading('Connecting to GPU…');
      const direct =
        params.has('main-thread') ||
        (import.meta.env.DEV && params.has('capture') && !params.has('worker'));
      if (!direct && supportsRendererWorker()) {
        workerRenderer = await createWorkerRenderer(
          canvas,
          appState,
          lifetime.signal
        );
        if (renderPaused()) await workerRenderer.stop();
      } else renderer = await (await import('./render')).createRenderer(canvas);
      if (stopped) {
        await (workerRenderer ?? renderer)?.dispose();
        return;
      }
      void refreshAvailable();
      // Manual benchmarks can load their target directly without first compiling
      // the reference room's rendering pipelines.
      if (!manual || !params.has('deferScene'))
        await selectScene(selectedScene());
      if (import.meta.env.DEV && params.has('capture')) {
        (window as any).rendererTest = {
          state: appState,
          renderer: workerRenderer ?? renderer,
          controls,
          load: selectScene,
          scene: () => workerRenderer?.scene() ?? currentScene,
        };
      }
    })().catch((e) => {
      if (!stopped)
        appState.setRuntime({ error: String(e), loadingTitle: null });
    });
  });
  const resize = () => {
    if (!renderPaused()) (workerRenderer ?? renderer)?.resize();
  };
  window.addEventListener('resize', resize);
  onCleanup(() => {
    persistRenderPaused(renderPaused(), import.meta.hot?.data);
    stopped = true;
    lifetime.abort();
    sceneRequest?.abort();
    cancelAnimationFrame(frame);
    controls.dispose();
    if (
      import.meta.env.DEV &&
      (window as any).rendererTest?.renderer === (workerRenderer ?? renderer)
    )
      delete (window as any).rendererTest;
    const disposal =
      (workerRenderer ?? renderer)?.dispose() ?? startup?.then(() => {});
    if (import.meta.hot) import.meta.hot.data.rendererDisposal = disposal;
    void disposal?.catch(() => {});
    window.removeEventListener('resize', resize);
  });
  return (
    <UI
      actions={{
        renderPaused,
        toggleRendering,
        inspectTransport: async () =>
          (workerRenderer ?? renderer)?.inspectTransport(),
        inspectGI: async () => (workerRenderer ?? renderer)?.inspectGI(),
        cacheSnapshot: async () =>
          (workerRenderer ?? renderer)?.cacheSnapshot(),
        restartSampling: async () => {
          await (workerRenderer ?? renderer)?.restartSampling();
        },
        selectScene,
        selectedScene,
        quality,
        setQuality: async (profile) => {
          setQuality(profile);
          void refreshAvailable(profile);
          await selectScene(selectedScene(), profile);
        },
        scenes: () =>
          sceneCatalog.map((s) => ({
            id: s.id,
            name: s.name,
            available: available().has(s.id),
          })),
        resetCamera: () => {
          const summary = workerRenderer?.scene();
          if (summary) {
            appState.setCamera(
              summary.camera.position,
              summary.camera.orientation
            );
            return;
          }
          if (!currentScene) return;
          const c =
            appState.runtime.sceneId === 'reference'
              ? { position: [0, 0, 2], orientation: [0, 0, 0, 1] }
              : sceneCamera(currentScene);
          appState.setCamera(c.position, c.orientation);
        },
        resetSettings: () => {
          const summary = workerRenderer?.scene();
          if (summary) {
            appState.setSettings(summary.defaults);
            appState.setCamera(
              summary.camera.position,
              summary.camera.orientation
            );
            return;
          }
          if (currentScene)
            resetScene(appState, currentScene, appState.runtime.sceneId);
        },
        defaults: () =>
          workerRenderer?.scene()?.defaults ??
          (currentScene
            ? settingsForScene(currentScene, appState.runtime.sceneId)
            : structuredClone(defaultSettings)),
        cameras: () => {
          const summary = workerRenderer?.scene();
          if (summary) return summary.cameras;
          const id = appState.runtime.sceneId;
          return id === 'reference'
            ? referenceCameras.map((c) => ({
                ...c,
                orientation: ('orientation' in c
                  ? c.orientation
                  : undefined) ?? [0, 0, 0, 1],
              }))
            : currentScene?.cameras?.length
              ? currentScene.cameras
              : currentScene
                ? [sceneCamera(currentScene)]
                : [];
        },
      }}
    />
  );
}
const disposeApp = render(() => <App />, document.getElementById('root')!);
if (import.meta.hot) import.meta.hot.dispose(disposeApp);
