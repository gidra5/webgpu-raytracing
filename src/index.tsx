import { render } from 'solid-js/web';
import { onMount, onCleanup, createSignal } from 'solid-js';
import { glMatrix } from 'gl-matrix';
import UI from './UI';
import { createControls } from './controls';
import { createRenderer } from './render';
import { appState, defaultSettings } from './store';
import {
  loadCatalogScene,
  availableScenes,
  sceneCatalog,
  resetScene,
  sceneCamera,
  settingsForScene,
  resourcePreferences,
} from './scene/catalog';
import { referenceCameras } from './scene/presets';
import type { SceneAsset } from './scene/gltf';

glMatrix.setMatrixArrayType(Array);
function App() {
  let renderer: Awaited<ReturnType<typeof createRenderer>> | undefined;
  let frame = 0,
    stopped = false;
  let currentScene: SceneAsset | undefined;
  let sceneRequest: AbortController | undefined;
  const [available, setAvailable] = createSignal(new Set(['reference']));
  const [quality, setQuality] = createSignal<'full' | 'preview'>('full');
  const controls = createControls(
    document.getElementById('canvas') as HTMLCanvasElement
  );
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
    sceneRequest?.abort();
    const request = new AbortController();
    sceneRequest = request;
    const report = (message: string) => {
      request.signal.throwIfAborted();
      reportLoading(message);
    };
    appState.setRuntime('loadingTitle', 'Loading scene…');
    try {
      const start = performance.now();
      const scene = await loadCatalogScene(id, profile, report, request.signal);
      request.signal.throwIfAborted();
      await renderer.loadScene(scene, request.signal);
      request.signal.throwIfAborted();
      appState.setSettings(
        settingsForScene(scene, id, resourcePreferences(appState.store))
      );
      currentScene = scene;
      setQuality(profile);
      resetScene(appState, scene, id, true);
      appState.setRuntime({
        sceneId: id,
        sceneTitle: scene.name,
        sceneProfile: scene.profile ?? 'full',
        error: '',
      });
      appState.setRuntime('loadingTitle', 'Loading environment…');
      await renderer.whenReady();
      appState.setRuntime('loadMs', performance.now() - start);
    } catch (e) {
      if (request.signal.aborted) return;
      if (!currentScene && renderer && !renderer.deviceLostReason) {
        const reference = await loadCatalogScene('reference');
        await renderer.loadScene(reference);
        currentScene = reference;
        resetScene(appState, reference, 'reference');
        appState.setRuntime({
          sceneId: 'reference',
          sceneTitle: reference.name,
        });
      }
      appState.setRuntime('error', String(e));
    } finally {
      if (sceneRequest === request) appState.setRuntime('loadingTitle', null);
    }
  };
  onMount(() => {
    void (async () => {
      renderer = await createRenderer(
        document.getElementById('canvas') as HTMLCanvasElement
      );
      if (stopped) {
        renderer.dispose();
        return;
      }
      setAvailable(await availableScenes());
      await selectScene('reference');
      if (
        import.meta.env.DEV &&
        new URLSearchParams(location.search).has('capture')
      ) {
        (window as any).rendererTest = {
          state: appState,
          renderer,
          controls,
          load: selectScene,
          scene: () => currentScene,
        };
        if (new URLSearchParams(location.search).has('manual')) return;
      }
      const update = async (now: number) => {
        if (stopped) return;
        try {
          appState.setTime(now);
          controls.update();
          await renderer.renderFrame(now);
        } catch (e) {
          appState.setRuntime('error', String(e));
          return;
        }
        frame = requestAnimationFrame(update);
      };
      frame = requestAnimationFrame(update);
    })().catch((e) => appState.setRuntime('error', String(e)));
  });
  const resize = () => renderer?.resize();
  window.addEventListener('resize', resize);
  onCleanup(() => {
    stopped = true;
    sceneRequest?.abort();
    cancelAnimationFrame(frame);
    controls.dispose();
    if (
      import.meta.env.DEV &&
      (window as any).rendererTest?.renderer === renderer
    )
      delete (window as any).rendererTest;
    renderer?.dispose();
    window.removeEventListener('resize', resize);
  });
  return (
    <UI
      actions={{
        inspectTransport: async () => renderer?.inspectTransport(),
        inspectGI: async () => renderer?.inspectGI(),
        cacheSnapshot: async () => renderer?.cacheSnapshot(),
        restartSampling: async () => {
          await renderer?.restartSampling();
        },
        selectScene,
        quality,
        setQuality: async (profile) => {
          setQuality(profile);
          setAvailable(await availableScenes(profile));
          await selectScene(appState.runtime.sceneId, profile);
        },
        scenes: () =>
          sceneCatalog.map((s) => ({
            id: s.id,
            name: s.name,
            available: available().has(s.id),
          })),
        resetCamera: () => {
          if (!currentScene) return;
          const c =
            appState.runtime.sceneId === 'reference'
              ? { position: [0, 0, 2], orientation: [0, 0, 0, 1] }
              : sceneCamera(currentScene);
          appState.setCamera(c.position, c.orientation);
        },
        resetSettings: () => {
          if (currentScene)
            resetScene(appState, currentScene, appState.runtime.sceneId);
        },
        defaults: () =>
          currentScene
            ? settingsForScene(currentScene, appState.runtime.sceneId)
            : structuredClone(defaultSettings),
        cameras: () => {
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
