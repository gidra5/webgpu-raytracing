import { mat4, quat, vec2, vec3 } from 'gl-matrix';
import { batch, createRoot, createMemo, type Accessor } from 'solid-js';
import { createStore, reconcile } from 'solid-js/store';
export enum NormalsType {
  Flat,
  Interpolated,
}

export enum ProjectionType {
  Fisheye,
  Panini,
  Perspective,
  Orthographic,
}

export enum FovOrientation {
  Horizontal,
  Vertical,
  Diagonal,
}

export enum LensShape {
  Circle,
  Square,
}

export enum Tonemapping {
  Reinhard,
  Filmic,
  Aces,
  Lottes,
  None,
}

export enum SkyboxType {
  None,
  Plain,
  Exr,
}

export enum SampleRetention {
  ReplaceOldest,
  UniformReservoir,
  KeepFirst,
}

export enum ShadingModel {
  Diffuse,
  MetallicRoughness,
}

export enum BlitView {
  Image,
  PrevImage,
  Depth,
  PrevDepth,
  DepthDelta,
  Normals,
  HistorySamples,
  DepthBins,
  SampleVariance,
}

export const defaultSettings = {
  bouncesDepth: 4,
  samplesPerBounce: 1,
  shadingModel: ShadingModel.Diffuse,
  randomSeed: 0,
  exposure: 1,
  normalsType: NormalsType.Interpolated,
  tonemapping: Tonemapping.Aces,
  skybox: SkyboxType.Plain,
  environmentIntensity: 1,
  sunIntensity: 2,
  sunDirection: [1, 1, 1] as number[],
  reprojection: {
    enabled: true,
    pointAccuracy: 1e-4,
    doubleAccuracy: true,
    debug: false,
  },
  gBuffer: { layers: 2, samples: 4, policy: SampleRetention.ReplaceOldest },
  depthLayer: 0,
  resolutionScale: 1,
  textureMaxSize: 1024,
  textureBudgetMiB: 2560,
  historyBudgetMiB: 4096,
  bvh: { maxDepth: 32, leafSoftMaxSize: 4 },
  debugBVH: false,
  blitView: BlitView.Image,
  camera: {
    fov: Math.PI / 2,
    far: 1000,
    near: 0.01,
    fovOrientation: FovOrientation.Horizontal,
    focusDistance: 4,
    orthographicSize: 4,
    circleOfConfusion: 0,
    paniniDistance: 1,
    verticalCompression: 0,
    projectionType: ProjectionType.Perspective,
    lensShape: LensShape.Circle,
    jitterStrength: 1,
    sensitivity: 0.003,
    speed: 2,
    runSpeed: 5,
  },
};
export type RendererSettings = typeof defaultSettings;
export type CameraSettings = RendererSettings['camera'];
export type SettingsPatch = {
  [K in keyof RendererSettings]?: RendererSettings[K] extends object
    ? Partial<RendererSettings[K]>
    : RendererSettings[K];
};
/** Accept older flat camera settings at the input boundary. */
export function migrateSettingsPatch(input: SettingsPatch): SettingsPatch {
  const next = { ...input } as Record<string, any>;
  const camera = { ...next.camera };
  for (const name of [
    'fov',
    'far',
    'near',
    'fovOrientation',
    'focusDistance',
    'orthographicSize',
    'circleOfConfusion',
    'paniniDistance',
    'verticalCompression',
    'projectionType',
    'lensShape',
    'jitterStrength',
    'sensitivity',
    'speed',
    'runSpeed',
  ]) {
    if (name in next) {
      camera[name] = next[name];
      delete next[name];
    }
  }
  if (Object.keys(camera).length) next.camera = camera;
  return next as SettingsPatch;
}
export type SettingsEffect =
  | 'display'
  | 'controls'
  | 'history'
  | 'resources'
  | 'acceleration'
  | 'textures';
const ranges: Record<string, [number, number, boolean?]> = {
  bouncesDepth: [1, 16, true],
  samplesPerBounce: [1, 16, true],
  randomSeed: [0, 0xffffffff, true],
  'camera.fov': [Math.PI / 180, Math.PI * 0.99],
  'camera.near': [0.0001, 1000],
  'camera.far': [0.001, 1e7],
  'camera.focusDistance': [0.001, 1e6],
  'camera.orthographicSize': [0.001, 10000],
  'camera.circleOfConfusion': [0, 100],
  'camera.paniniDistance': [0, 10],
  'camera.verticalCompression': [0, 1],
  exposure: [0.00001, 10000],
  environmentIntensity: [0, 10000],
  sunIntensity: [0, 10000],
  resolutionScale: [0.1, 2],
  textureMaxSize: [64, 4096, true],
  textureBudgetMiB: [64, 4096, true],
  historyBudgetMiB: [64, 65536, true],
  'camera.jitterStrength': [0, 1],
  'camera.sensitivity': [0.0001, 0.1],
  'camera.speed': [0.001, 10000],
  'camera.runSpeed': [1, 100],
  'reprojection.pointAccuracy': [1e-8, 1],
  'gBuffer.layers': [1, 4, true],
  'gBuffer.samples': [1, 64, true],
  depthLayer: [0, 3, true],
  'bvh.maxDepth': [2, 32, true],
  'bvh.leafSoftMaxSize': [1, 64, true],
};
export function normalizeSettings(
  current: RendererSettings,
  patch: SettingsPatch
): RendererSettings {
  patch = migrateSettingsPatch(patch);
  const next = structuredClone(current);
  for (const [key, value] of Object.entries(patch)) {
    if (!(key in defaultSettings)) throw new Error('Unknown setting: ' + key);
    const values =
      typeof value === 'object' && !Array.isArray(value)
        ? Object.entries(value).map(([k, v]) => [key + '.' + k, v] as const)
        : [[key, value] as const];
    for (const [path, raw] of values) {
      let value = raw;
      if (typeof value === 'number') {
        if (!Number.isFinite(value)) throw new Error(path + ' must be finite');
        const range = ranges[path];
        if (range) {
          value = Math.min(range[1], Math.max(range[0], value));
          if (range[2]) value = Math.round(value);
        }
      }
      const [a, b] = path.split('.');
      if (b) {
        if (!(b in next[a])) throw new Error('Unknown setting: ' + path);
        next[a][b] = value;
      } else next[a] = value;
    }
  }
  if (next.camera.near >= next.camera.far)
    throw new Error('Near clipping distance must be less than far');
  if (
    next.sunDirection.length !== 3 ||
    !next.sunDirection.every(Number.isFinite) ||
    !next.sunDirection.some((v) => v !== 0)
  )
    throw new Error(
      'Sun direction must contain three finite values and cannot be zero.'
    );
  for (const [key, values] of Object.entries({
    projectionType: ProjectionType,
    fovOrientation: FovOrientation,
    lensShape: LensShape,
    normalsType: NormalsType,
    tonemapping: Tonemapping,
    skybox: SkyboxType,
    shadingModel: ShadingModel,
    blitView: BlitView,
  }))
    if (
      !Object.values(values).includes(
        key in next.camera ? next.camera[key] : next[key]
      )
    )
      throw new Error('Invalid setting: ' + key);
  if (!Object.values(SampleRetention).includes(next.gBuffer.policy))
    throw new Error('Invalid sample retention policy');
  next.depthLayer = Math.min(next.depthLayer, next.gBuffer.layers - 1);
  return next;
}
export function classifySettings(patch: SettingsPatch): SettingsEffect {
  patch = migrateSettingsPatch(patch);
  const keys = Object.keys(patch);
  if (
    keys.length === 1 &&
    keys[0] === 'reprojection' &&
    Object.keys(patch.reprojection!).every((key) => key === 'debug')
  )
    return 'display';
  if (keys.includes('bvh')) return 'acceleration';
  if (keys.some((k) => ['textureMaxSize', 'textureBudgetMiB'].includes(k)))
    return 'textures';
  if (
    keys.includes('resolutionScale') ||
    (patch.gBuffer && ('layers' in patch.gBuffer || 'samples' in patch.gBuffer))
  )
    return 'resources';
  if (
    keys.every((k) =>
      [
        'exposure',
        'tonemapping',
        'blitView',
        'depthLayer',
        'debugBVH',
        'historyBudgetMiB',
      ].includes(k)
    )
  )
    return 'display';
  if (
    keys.length === 1 &&
    patch.camera &&
    Object.keys(patch.camera).every((k) =>
      ['speed', 'runSpeed', 'sensitivity'].includes(k)
    )
  )
    return 'controls';
  return 'history';
}
export function createAppState() {
  return createRoot((disposeState) => {
    const [store, setStore] = createStore<RendererSettings>(
      structuredClone(defaultSettings)
    );
    const [runtime, setRuntime] = createStore({
      position: vec3.fromValues(0, 0, 0),
      orientation: quat.create(),
      view: vec2.fromValues(1, 1),
      counter: 0,
      historyRevision: 0,
      cameraRevision: 0,
      accelerationRevision: 0,
      textureRevision: 0,
      textureResolution: 0,
      sceneProfile: 'full' as 'full' | 'preview',
      loadingTitle: null as string | null,
      sceneId: 'reference',
      sceneTitle: 'Reference room',
      error: '',
      memoryBytes: 0,
      historyBufferLimitBytes: 0,
      gpuDescription: '',
      timestampSupported: false,
      loadMs: 0,
      clips: [] as { name: string; duration: number; camera?: boolean }[],
      animation: {
        clip: 0,
        playing: false,
        loop: true,
        speed: 1,
        time: 0,
        followCamera: false,
      },
      timings: { time: 0, dt: 0, render: { js: 0, gpu: 0 } },
      keyboard: [] as string[],
    });
    const resetCounter = () => {
      setRuntime('counter', 0);
      setRuntime('historyRevision', (v) => v + 1);
    };
    const validators = new Set<(settings: RendererSettings) => void>();
    const validateSettings = (
      validate: (settings: RendererSettings) => void
    ) => {
      validators.add(validate);
      return () => validators.delete(validate);
    };
    let settingsHeld = 0;
    let pendingSettings: RendererSettings | undefined;
    let pendingCamera:
      | { position: number[]; orientation: number[] }
      | undefined;
    const setSettings = (patch: SettingsPatch) => {
      patch = migrateSettingsPatch(patch);
      const current = JSON.parse(JSON.stringify(pendingSettings ?? store));
      const next = normalizeSettings(current, patch);
      for (const validate of validators) validate(next);
      if (settingsHeld) {
        pendingSettings = next;
        return classifySettings(patch);
      }
      const changed = Object.fromEntries(
        Object.keys(patch)
          .filter(
            (key) => JSON.stringify(current[key]) !== JSON.stringify(next[key])
          )
          .map((key) => [key, patch[key]])
      );
      if (!Object.keys(changed).length) return 'display' as SettingsEffect;
      const effect = classifySettings(changed);
      batch(() => {
        setStore(reconcile(next));
        if (effect === 'acceleration')
          setRuntime('accelerationRevision', (v) => v + 1);
        if (effect === 'textures') setRuntime('textureRevision', (v) => v + 1);
        if (!['display', 'controls'].includes(effect)) resetCounter();
      });
      return effect;
    };
    const viewMatrix = createMemo(() =>
      mat4.fromRotationTranslation(
        mat4.create(),
        runtime.orientation,
        runtime.position
      )
    );
    const viewInvMatrix = createMemo(() =>
      mat4.invert(mat4.create(), viewMatrix())
    );
    const aspectRatio = createMemo(
      () => Math.max(1, runtime.view[0]) / Math.max(1, runtime.view[1])
    );
    const hFovX = createMemo(() =>
      store.camera.fovOrientation === FovOrientation.Vertical
        ? Math.atan(Math.tan(store.camera.fov / 2) * aspectRatio())
        : store.camera.fovOrientation === FovOrientation.Diagonal
          ? Math.atan(
              (Math.tan(store.camera.fov / 2) * aspectRatio()) /
                Math.hypot(aspectRatio(), 1)
            )
          : store.camera.fov / 2
    );
    const hFovY = createMemo(() =>
      Math.atan(Math.tan(hFovX()) / aspectRatio())
    );
    const projectionMatrix = createMemo(() =>
      mat4.perspectiveZO(
        mat4.create(),
        2 * hFovY(),
        aspectRatio(),
        store.camera.near,
        store.camera.far
      )
    );
    const viewProjectionMatrix = createMemo(() =>
      mat4.multiply(mat4.create(), projectionMatrix(), viewInvMatrix())
    );
    const reprojectionFrustrum = createMemo(() => {
      const w = runtime.view[0],
        h = runtime.view[1];
      // Column-major mat3x4 maps camera-space points to pixel numerators/denominators.
      return [
        w / (2 * Math.tan(hFovX())),
        0,
        0,
        0,
        0,
        h / (2 * Math.tan(hFovY())),
        0,
        0,
        -w / 2,
        -h / 2,
        -1,
        -1,
      ];
    });
    const invMat = (mat: Accessor<mat4 | undefined>) =>
      createMemo(() => mat4.invert(mat4.create(), mat() ?? mat4.create()));
    const setView = (view: vec2) => {
      if (vec2.exactEquals(view, runtime.view)) return;
      setRuntime('view', view);
      resetCounter();
    };
    const setCamera = (
      position: number[],
      orientation: number[] = [0, 0, 0, 1]
    ) => {
      if (settingsHeld) {
        pendingCamera = {
          position: [...position],
          orientation: [...orientation],
        };
        return;
      }
      batch(() => {
        setRuntime('cameraRevision', (v) => v + 1);
        setRuntime(
          'position',
          vec3.fromValues(position[0], position[1], position[2])
        );
        setRuntime(
          'orientation',
          quat.fromValues(...(orientation as [number, number, number, number]))
        );
        resetCounter();
      });
    };
    const cameraMoved = () => {
      if (
        !store.reprojection.enabled ||
        store.camera.circleOfConfusion > 0 ||
        store.shadingModel !== ShadingModel.Diffuse ||
        ![ProjectionType.Perspective, ProjectionType.Orthographic].includes(
          store.camera.projectionType
        )
      )
        resetCounter();
    };
    const setTime = (time: number) => {
      setRuntime(
        'timings',
        'dt',
        runtime.timings.time
          ? Math.max(0, (time - runtime.timings.time) / 1000)
          : 0
      );
      setRuntime('timings', 'time', time);
    };
    return {
      disposeState,
      store,
      setStore,
      runtime,
      setRuntime,
      setSettings,
      holdSettings() {
        settingsHeld++;
        return () => {
          if (--settingsHeld) return;
          const settings = pendingSettings,
            camera = pendingCamera;
          pendingSettings = undefined;
          pendingCamera = undefined;
          if (settings) setSettings(settings);
          if (camera) setCamera(camera.position, camera.orientation);
        };
      },
      validateSettings,
      resetCounter,
      setCamera,
      cameraMoved,
      setTime,
      setView,
      viewMatrix,
      viewInvMatrix,
      viewProjectionMatrix,
      reprojectionFrustrum,
      invMat,
      incrementCounter: () => setRuntime('counter', (v) => v + 1),
      setRenderGPUTime: (t: number) =>
        setRuntime('timings', 'render', 'gpu', t),
      setRenderJSTime: (t: number) => setRuntime('timings', 'render', 'js', t),
    };
  });
}

export type AppState = ReturnType<typeof createAppState>;
export const appState = createAppState();
export const {
  store,
  runtime,
  setRuntime,
  setSettings,
  resetCounter,
  setCamera,
  setTime,
} = appState;
