import { createSignal, createEffect, For, Show, type JSX } from 'solid-js';
import {
  appState,
  ProjectionType,
  FovOrientation,
  LensShape,
  NormalsType,
  Tonemapping,
  SamplingMethod,
  ReconstructionFilter,
  EMAMotionMode,
  emaNeedsGeometry,
  BloomEstimator,
  reconstructionParameters,
  defaultReconstructionOptions,
  SkyboxType,
  MeshLightSampling,
  VisibilityMode,
  BlitView,
  SampleRetention,
  usesAdaptiveCache,
  viewportSampleCapacity,
  type SettingsPatch,
  type RendererSettings,
} from './store';
import type { SceneCamera } from './scene/gltf';
import './ui.css';
import MemoryReport from './MemoryReport';
import { MultiviewPreview, CacheLayerStatistics } from './MultiviewSettings';
import type { CacheSnapshot } from './multiview/inspection';
import { samplingNotices } from './sampling/notices';
import {
  raySchedulerActive,
  raySchedulerInactiveReason,
} from './rays/settings';
import { stages, type Stage } from './rays/budget';
import { secondaryCacheActive } from './secondaryCache';
import { sampleHistoryLayout } from './shaders/sampleHistory';
export type UIActions = {
  renderPaused?: () => boolean;
  toggleRendering?: () => void;
  cacheSnapshot?: () => Promise<CacheSnapshot | undefined>;
  restartSampling?: () => Promise<void>;
  selectScene: (id: string, profile?: 'full' | 'preview') => Promise<void>;
  selectedScene?: () => string;
  quality?: () => 'full' | 'preview';
  setQuality?: (quality: 'full' | 'preview') => Promise<void>;
  scenes: () => {
    id: string;
    name: string;
    available: boolean;
  }[];
  resetCamera: () => void;
  resetSettings: () => void;
  defaults: () => RendererSettings;
  cameras: () => SceneCamera[];
};
const stageLabels: Record<Stage, string> = {
  updates: 'Scene updates and setup',
  geometry: 'Geometry construction',
  migration: 'Reprojection and migration',
  jobs: 'Ray jobs and admission',
  patches: 'Patch probes',
  propagation: 'Connections and propagation',
  presentation: 'Projection and visible samples',
  composition: 'Fresh samples and hole filling',
  reconstruction: 'Reconstruction',
  image: 'Image probes',
  quality: 'Independent error probes',
  effects: 'Effects, display and feedback',
};
const tabs = ['Scene', 'Camera', 'Render', 'Memory', 'Debug'];
export default function UI(props: { actions: UIActions }) {
  const { store, runtime, setRuntime, setSettings } = appState;
  const historyMemoryMiB = () => {
    if (secondaryCacheActive(store) && runtime.memory)
      return (
        runtime.memory.resources
          .filter(
            (r) =>
              r.label.startsWith('Sample history ') ||
              r.label.startsWith('Frame radiance ')
          )
          .reduce((sum, r) => sum + r.bytes, 0) / 1048576
      );
    const pixels = runtime.view[0] * runtime.view[1] * store.gBuffer.layers;
    return (
      (2 *
        (sampleHistoryLayout(
          pixels,
          viewportSampleCapacity(store),
          store.camera.circleOfConfusion > 0
        ).bytes +
          pixels * 16)) /
      1048576
    );
  };
  const [tab, setTab] = createSignal('Scene'),
    [collapsed, setCollapsed] = createSignal(false);
  const [bvh, setBvh] = createSignal({ ...store.bvh });
  createEffect(() =>
    setBvh({
      maxDepth: store.bvh.maxDepth,
      leafSoftMaxSize: store.bvh.leafSoftMaxSize,
    })
  );
  const change = (patch: SettingsPatch) => {
    try {
      setSettings(patch);
      setRuntime('error', '');
      return true;
    } catch (e) {
      setRuntime('error', String(e));
      return false;
    }
  };
  const get = (path: string): any =>
    path.split('.').reduce((obj, key) => obj[key], store);
  const set = (path: string, value: unknown) => {
    const [a, b] = path.split('.');
    return change({ [a]: b ? { [b]: value } : value } as SettingsPatch);
  };
  const field = (label: string, child: JSX.Element) => (
    <label class="field">
      <span>{label}</span>
      {child}
    </label>
  );
  const number = (
    label: string,
    path: string,
    min?: number,
    max?: number,
    step: number | string = 'any',
    factor = 1
  ) =>
    field(
      label,
      <input
        type="number"
        value={get(path) * factor}
        min={min}
        max={max}
        step={step}
        onChange={(e) => {
          if (e.currentTarget.value !== '' && e.currentTarget.validity.valid) {
            if (!set(path, e.currentTarget.valueAsNumber / factor))
              e.currentTarget.value = String(get(path) * factor);
          } else e.currentTarget.value = String(get(path) * factor);
        }}
      />
    );
  const emaSamples = () => {
    const samples = 2 / store.reconstructionOptions.emaRate - 1;
    return Number.isFinite(samples) ? samples : '';
  };
  const check = (label: string, path: string, disabled?: () => boolean) =>
    field(
      label,
      <input
        type="checkbox"
        checked={get(path)}
        disabled={disabled?.() ?? false}
        onChange={(e) => {
          if (!set(path, e.currentTarget.checked))
            e.currentTarget.checked = Boolean(get(path));
        }}
      />
    );
  const select = (
    label: string,
    path: string,
    values: Record<string, string | number>
  ) =>
    field(
      label,
      <select
        aria-label={label}
        value={get(path)}
        onChange={(e) => {
          if (
            !set(
              path,
              typeof get(path) === 'string'
                ? e.currentTarget.value
                : Number(e.currentTarget.value)
            )
          )
            e.currentTarget.value = String(get(path));
        }}
      >
        <For
          each={Object.entries(values).filter(([k]) => Number.isNaN(Number(k)))}
        >
          {([k, v]) => (
            <option value={v}>
              {k === 'RSequence'
                ? 'R sequence (Roberts)'
                : k === 'Sobol'
                  ? 'Scrambled Sobol'
                  : k === 'ASVGF'
                    ? 'A-SVGF'
                    : k === 'Atrous'
                      ? 'À-trous'
                      : k === 'Exr'
                        ? 'HDR environment'
                        : k.replace(/([a-z])([A-Z])/g, '$1 $2')}
            </option>
          )}
        </For>
      </select>
    );
  const group = (
    title: string,
    children: JSX.Element,
    open = false,
    keys: string[] = [],
    collapsible = true
  ) => {
    const body = (
      <div class="group-body">
        {children}
        <Show when={keys.length}>
          <button
            class="reset"
            onClick={() => {
              const patch: SettingsPatch = {};
              const defaults = props.actions.defaults();
              for (const key of keys) {
                const [a, b] = key.split('.');
                if (b) patch[a] = { ...patch[a], [b]: defaults[a][b] };
                else patch[a] = defaults[a];
              }
              change(patch);
            }}
          >
            Reset {title.toLowerCase()}
          </button>
        </Show>
      </div>
    );
    return collapsible ? (
      <details open={open}>
        <summary>{title}</summary>
        {body}
      </details>
    ) : (
      <section class="settings-subsection" aria-label={title}>
        <h4>{title}</h4>
        {body}
      </section>
    );
  };
  return (
    <aside class="settings-panel" aria-label="Renderer settings">
      <header>
        <div>
          <strong>{runtime.sceneTitle}</strong>
          <small>
            {props.actions.renderPaused?.()
              ? `Paused · ${runtime.loadingTitle ?? `${runtime.counter} frames`}`
              : (runtime.loadingTitle ??
                `${runtime.timings.dt ? (1 / runtime.timings.dt).toFixed(1) : '—'} fps · ${runtime.timings.render.js.toFixed(1)} ms · ${runtime.counter} frames`)}
          </small>
        </div>
        <div class="settings-header-actions">
          <Show when={props.actions.toggleRendering}>
            <button
              aria-label={
                props.actions.renderPaused?.()
                  ? 'Resume rendering'
                  : 'Pause rendering'
              }
              title={
                props.actions.renderPaused?.()
                  ? 'Resume rendering'
                  : 'Pause rendering'
              }
              onClick={() => props.actions.toggleRendering?.()}
            >
              {props.actions.renderPaused?.() ? 'Resume' : 'Pause'}
            </button>
          </Show>
          <button
            aria-label={collapsed() ? 'Expand settings' : 'Collapse settings'}
            aria-expanded={!collapsed()}
            onClick={() => setCollapsed(!collapsed())}
          >
            {collapsed() ? '+' : '−'}
          </button>
        </div>
      </header>
      <div hidden={collapsed()}>
        <nav role="tablist" aria-label="Settings categories">
          <For each={tabs}>
            {(name) => (
              <button
                id={`tab-${name}`}
                role="tab"
                aria-selected={tab() === name}
                aria-controls={`panel-${name}`}
                tabIndex={tab() === name ? 0 : -1}
                onClick={() => setTab(name)}
                onKeyDown={(e) => {
                  if (
                    ['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)
                  ) {
                    e.preventDefault();
                    const index =
                      e.key === 'Home'
                        ? 0
                        : e.key === 'End'
                          ? tabs.length - 1
                          : (tabs.indexOf(name) +
                              (e.key === 'ArrowRight' ? 1 : tabs.length - 1)) %
                            tabs.length;
                    setTab(tabs[index]);
                    document.getElementById(`tab-${tabs[index]}`)?.focus();
                  }
                }}
              >
                {name}
              </button>
            )}
          </For>
        </nav>
        <div class="settings-scroll">
          <Show when={runtime.error}>
            <p role="alert" class="error">
              {runtime.error}
            </p>
            <Show
              when={/device.*lost|context.*configured|WebGPU adapter/i.test(
                runtime.error
              )}
            >
              <button onClick={() => location.reload()}>Reload renderer</button>
            </Show>
          </Show>
          <section
            id="panel-Scene"
            role="tabpanel"
            aria-labelledby="tab-Scene"
            hidden={tab() !== 'Scene'}
          >
            {group(
              'Scene',
              <>
                {field(
                  'Scene',
                  <select
                    value={props.actions.selectedScene?.() ?? runtime.sceneId}
                    onChange={(e) =>
                      void props.actions.selectScene(e.currentTarget.value)
                    }
                  >
                    <For each={props.actions.scenes()}>
                      {(s) => (
                        <option value={s.id}>
                          {s.name}
                          {s.available ? '' : ' · download needed'}
                        </option>
                      )}
                    </For>
                  </select>
                )}
                <Show when={props.actions.setQuality}>
                  {field(
                    'Asset detail',
                    <select
                      value={props.actions.quality?.() ?? 'full'}
                      onChange={(e) =>
                        void props.actions.setQuality?.(
                          e.currentTarget.value as 'full' | 'preview'
                        )
                      }
                    >
                      <option value="full">Source geometry</option>
                      <option value="preview">Reduced preview</option>
                    </select>
                  )}
                  <p class="hint">
                    Loaded:{' '}
                    {runtime.sceneProfile === 'preview'
                      ? 'reduced preview'
                      : 'source geometry'}
                    . GPU allocation details are in Render.
                  </p>
                </Show>
                <p class="hint">
                  Switching scenes keeps your render settings and loads the
                  scene’s camera, lighting and exposure.
                </p>
                <button onClick={props.actions.resetCamera}>
                  Reset camera
                </button>
                <button onClick={props.actions.resetSettings}>
                  Reset all settings
                </button>
                <Show when={props.actions.cameras().length}>
                  {field(
                    'Camera preset',
                    <select
                      onChange={(e) => {
                        const c =
                          props.actions.cameras()[
                            Number(e.currentTarget.value)
                          ];
                        appState.setCamera(
                          c.position,
                          'orientation' in c ? c.orientation : undefined
                        );
                      }}
                    >
                      <For each={props.actions.cameras()}>
                        {(c, i) => <option value={i()}>{c.name}</option>}
                      </For>
                    </select>
                  )}
                </Show>
              </>,
              true
            )}
            {group(
              'Surface shading',
              <>{select('Surface normals', 'normalsType', NormalsType)}</>,
              false,
              ['normalsType']
            )}
            {group(
              'Environment and lighting',
              <>
                {select('Environment', 'skybox', SkyboxType)}
                <Show when={store.skybox !== SkyboxType.None}>
                  {number('Environment intensity', 'environmentIntensity', 0)}
                </Show>
                <Show when={store.skybox === SkyboxType.Plain}>
                  {number('Sun intensity', 'sunIntensity', 0)}
                  <For each={['X', 'Y', 'Z']}>
                    {(axis, i) =>
                      field(
                        `Sun direction ${axis}`,
                        <input
                          type="number"
                          step="0.1"
                          value={store.sunDirection[i()]}
                          onChange={(e) => {
                            const value = [...store.sunDirection];
                            value[i()] = e.currentTarget.valueAsNumber;
                            if (
                              value.every(Number.isFinite) &&
                              value.some((v) => v !== 0)
                            )
                              change({ sunDirection: value });
                          }}
                        />
                      )
                    }
                  </For>
                </Show>
              </>,
              false,
              ['skybox', 'environmentIntensity', 'sunIntensity', 'sunDirection']
            )}
            {group(
              'Animation',
              <Show
                when={runtime.clips.length}
                fallback={<p>No animation clips in this scene.</p>}
              >
                {field(
                  'Clip',
                  <select
                    value={runtime.animation.clip}
                    onChange={(e) => {
                      setRuntime(
                        'animation',
                        'clip',
                        Number(e.currentTarget.value)
                      );
                      setRuntime('animation', 'time', 0);
                      setRuntime(
                        'animation',
                        'followCamera',
                        runtime.clips[Number(e.currentTarget.value)]?.camera ??
                          false
                      );
                    }}
                  >
                    <For each={runtime.clips}>
                      {(clip, i) => <option value={i()}>{clip.name}</option>}
                    </For>
                  </select>
                )}
                <button
                  onClick={() => setRuntime('animation', 'playing', (v) => !v)}
                >
                  {runtime.animation.playing ? 'Pause' : 'Play'}
                </button>
                <Show
                  when={
                    props.actions.cameras().length &&
                    runtime.sceneId !== 'reference'
                  }
                >
                  {field(
                    'Follow scene camera',
                    <input
                      type="checkbox"
                      checked={runtime.animation.followCamera}
                      onChange={(e) =>
                        setRuntime(
                          'animation',
                          'followCamera',
                          e.currentTarget.checked
                        )
                      }
                    />
                  )}
                </Show>
                {field(
                  'Loop',
                  <input
                    type="checkbox"
                    checked={runtime.animation.loop}
                    onChange={(e) =>
                      setRuntime('animation', 'loop', e.currentTarget.checked)
                    }
                  />
                )}
                {field(
                  'Speed',
                  <input
                    type="number"
                    min="0.1"
                    max="4"
                    step="0.1"
                    value={runtime.animation.speed}
                    onChange={(e) => {
                      if (e.currentTarget.validity.valid)
                        setRuntime(
                          'animation',
                          'speed',
                          e.currentTarget.valueAsNumber
                        );
                    }}
                  />
                )}
                {field(
                  'Time (s)',
                  <input
                    type="range"
                    min="0"
                    max={runtime.clips[runtime.animation.clip]?.duration ?? 0}
                    step="0.01"
                    value={runtime.animation.time}
                    onInput={(e) =>
                      setRuntime(
                        'animation',
                        'time',
                        e.currentTarget.valueAsNumber
                      )
                    }
                  />
                )}
                <output>{runtime.animation.time.toFixed(2)} s</output>
              </Show>,
              true
            )}
          </section>
          <section
            id="panel-Camera"
            role="tabpanel"
            aria-labelledby="tab-Camera"
            hidden={tab() !== 'Camera'}
          >
            {group(
              'Projection',
              <>
                {select('Projection', 'camera.projectionType', ProjectionType)}
                {select(
                  'Field-of-view axis',
                  'camera.fovOrientation',
                  FovOrientation
                )}
                <Show
                  when={
                    store.camera.projectionType !== ProjectionType.Orthographic
                  }
                  fallback={number(
                    'Orthographic span',
                    'camera.orthographicSize',
                    0.001,
                    10000
                  )}
                >
                  {number(
                    'Field of view (°)',
                    'camera.fov',
                    1,
                    178,
                    1,
                    180 / Math.PI
                  )}
                </Show>
                {number('Near clip', 'camera.near', 0.0001)}
                {number('Far clip', 'camera.far', 0.001)}
                <Show
                  when={store.camera.projectionType === ProjectionType.Panini}
                >
                  {number('Panini distance', 'camera.paniniDistance', 0, 10)}
                  {number(
                    'Vertical compression',
                    'camera.verticalCompression',
                    0,
                    1,
                    0.05
                  )}
                </Show>
              </>,
              false,
              [
                'camera.projectionType',
                'camera.fov',
                'camera.fovOrientation',
                'camera.orthographicSize',
                'camera.near',
                'camera.far',
                'camera.paniniDistance',
                'camera.verticalCompression',
              ]
            )}
            {group(
              'Lens and focus',
              <>
                {number('Aperture radius', 'camera.circleOfConfusion', 0, 100)}
                {select('Lens shape', 'camera.lensShape', LensShape)}
                <Show when={store.camera.lensShape === LensShape.Texture}>
                  {field(
                    'Aperture texture',
                    <input
                      type="file"
                      accept="image/*"
                      onChange={(event) => {
                        const file = event.currentTarget.files?.[0];
                        if (!file) return;
                        const reader = new FileReader();
                        reader.onload = () =>
                          change({
                            camera: { apertureTexture: String(reader.result) },
                          });
                        reader.readAsDataURL(file);
                      }}
                    />
                  )}
                  <p class="hint">
                    White opens the aperture; black and transparent pixels close
                    it. The same texture shapes depth of field and bloom.
                  </p>
                </Show>
                <Show when={store.camera.circleOfConfusion > 0}>
                  {number('Focus distance', 'camera.focusDistance', 0.001)}
                </Show>
              </>,
              false,
              [
                'camera.circleOfConfusion',
                'camera.focusDistance',
                'camera.lensShape',
                'camera.apertureTexture',
              ]
            )}
            {group(
              'Movement',
              <>
                {number('Movement speed', 'camera.speed', 0.001)}
                {number('Run multiplier', 'camera.runSpeed', 1, 100)}
                {number(
                  'Mouse sensitivity',
                  'camera.sensitivity',
                  0.0001,
                  0.1,
                  0.0001
                )}
              </>,
              false,
              ['camera.speed', 'camera.runSpeed', 'camera.sensitivity']
            )}
            {group(
              'Stochastic bloom',
              <>
                {check('Enable bloom', 'bloom.enabled')}
                <Show when={store.bloom.enabled}>
                  {select('Bloom estimator', 'bloom.estimator', BloomEstimator)}
                  {number('Bloom strength', 'bloom.strength', 0, 5)}
                  {number('Diffraction scale (pixels)', 'bloom.radius', 1, 256)}
                  {number('HDR threshold', 'bloom.threshold', 0, 10000)}
                  {number(
                    'Bloom candidates per pixel',
                    'bloom.samples',
                    1,
                    64,
                    1
                  )}
                  {number(
                    'Bloom history frames',
                    'bloom.historyFrames',
                    1,
                    256,
                    1
                  )}
                  <Show
                    when={store.bloom.estimator === BloomEstimator.ReservoirPSF}
                  >
                    {check('Spatial reservoir reuse', 'bloom.spatialReuse')}
                    {check('Temporal reservoir reuse', 'bloom.temporalReuse')}
                    <Show when={store.bloom.temporalReuse}>
                      {number(
                        'Reservoir history frames',
                        'bloom.reservoirHistoryFrames',
                        1,
                        32,
                        1
                      )}
                    </Show>
                  </Show>
                  <Show
                    when={store.bloom.estimator === BloomEstimator.AperturePair}
                  >
                    {check(
                      'Reduce aperture-pair variance',
                      'bloom.apertureVarianceReduction'
                    )}
                  </Show>
                  <p class="hint">
                    Diffraction uses the camera aperture texture before exposure
                    and tone mapping. Variance reduction stabilizes aperture
                    pairs; disable it to inspect the raw signed estimator.
                    Reservoirs reproject with camera movement and refresh source
                    colors each frame.
                  </p>
                </Show>
              </>,
              false,
              ['bloom']
            )}
            {group(
              'Motion blur',
              <>
                {check('Enable motion blur', 'motionBlur.enabled')}
                <Show when={store.motionBlur.enabled}>
                  {check('Sample true motion blur', 'motionBlur.sampleTrue')}
                  <Show when={store.motionBlur.sampleTrue}>
                    {number(
                      'True shutter samples',
                      'motionBlur.trueSamples',
                      1,
                      16,
                      1
                    )}
                    {number(
                      'Control variate strength',
                      'motionBlur.controlVariate',
                      0,
                      1
                    )}
                  </Show>
                  {number(
                    'Shutter frame rate (fps)',
                    'motionBlur.frameRate',
                    1,
                    240
                  )}
                  {number(
                    'Shutter angle (°)',
                    'motionBlur.shutterAngle',
                    0,
                    360
                  )}
                  {number(
                    'Maximum blur radius (pixels)',
                    'motionBlur.maxRadius',
                    0,
                    256
                  )}
                  {number(
                    'Control variate taps',
                    'motionBlur.samples',
                    2,
                    64,
                    1
                  )}
                  {number(
                    'Depth rejection threshold',
                    'motionBlur.depthThreshold',
                    0,
                    1
                  )}
                  <p class="hint">
                    True samples use independent shutter times per pixel for
                    camera motion. Animated geometry uses a per-pixel choice of
                    four poses per shutter interval. Strength 0 uses those
                    traces alone. Disabling true sampling uses only the
                    motion-vector approximation.
                    With automatic budgeting, image residuals and strength 1,
                    a stationary shutter reuses the center image.
                  </p>
                </Show>
              </>,
              false,
              ['motionBlur']
            )}
          </section>
          <section
            id="panel-Render"
            role="tabpanel"
            aria-labelledby="tab-Render"
            hidden={tab() !== 'Render'}
          >
            {group(
              'Quality',
              <>
                {number('Resolution scale', 'resolutionScale', 0.1, 2, 0.05)}
                {number('Pixel jitter', 'camera.jitterStrength', 0, 1, 0.1)}
                {check(
                  'Stochastic presentation gather',
                  'reconstructionOptions.stochasticGather'
                )}
                <Show when={store.reconstructionOptions.stochasticGather}>
                  {number(
                    'Gather stop probability',
                    'reconstructionOptions.gatherStopProbability',
                    0,
                    1,
                    'any'
                  )}
                  <p class="hint">
                    For ray-budget cache presentation. Always collects at least
                    one available sample. Stop probability 0 collects all; 1
                    collects one. Randomly collecting fewer samples can add
                    noise.
                  </p>
                </Show>
              </>,
              false,
              [
                'resolutionScale',
                'camera.jitterStrength',
                'reconstructionOptions.stochasticGather',
                'reconstructionOptions.gatherStopProbability',
              ]
            )}
            {group(
              'Sampling',
              <>
                <Show when={usesAdaptiveCache(store)}>
                  <p class="hint">
                    Gaussian patches store RGB radiance, position, both ray
                    directions and scene time with a shared covariance.
                  </p>
                </Show>
                {select('Mesh light sampling', 'meshLightSampling', {
                  'Area only': MeshLightSampling.Area,
                  'Resampled area + continuation MIS':
                    MeshLightSampling.Resampled,
                  'Area + BRDF mixture': MeshLightSampling.AreaBRDFMixture,
                })}
                {field(
                  'Visibility RR (experimental)',
                  <input
                    type="checkbox"
                    checked={
                      store.sampling.visibilityMode ===
                      VisibilityMode.AssumeVisible
                    }
                    onChange={(e) =>
                      change({
                        sampling: {
                          visibilityMode: e.currentTarget.checked
                            ? VisibilityMode.AssumeVisible
                            : VisibilityMode.Off,
                        },
                      })
                    }
                  />
                )}
                <Show
                  when={
                    store.sampling.visibilityMode ===
                    VisibilityMode.AssumeVisible
                  }
                >
                  {number(
                    'Visibility check probability',
                    'sampling.visibilityCheckProbability',
                    0.01,
                    1,
                    0.01
                  )}
                  <p class="hint">
                    Skips some mesh-light shadow checks and adds signed error
                    corrections.
                  </p>
                </Show>
                {select('Sampling pattern', 'sampling.method', SamplingMethod)}
                <details>
                  <summary>Sampling sources and licenses</summary>
                  <ul>
                    <For each={samplingNotices}>
                      {(notice) => (
                        <li>
                          <a
                            href={notice.source}
                            target="_blank"
                            rel="noreferrer"
                          >
                            {notice.name}
                          </a>{' '}
                          ·{' '}
                          <a
                            href={notice.license}
                            target="_blank"
                            rel="noreferrer"
                          >
                            License
                          </a>
                        </li>
                      )}
                    </For>
                  </ul>
                </details>
                <Show when={props.actions.restartSampling}>
                  <button
                    onClick={() => void props.actions.restartSampling?.()}
                  >
                    Restart sampling sequence
                  </button>
                </Show>
                <p class="hint">
                  {runtime.sampling.active === SamplingMethod.FAST ||
                  runtime.sampling.active === SamplingMethod.STBN
                    ? `${runtime.sampling.profile || 'Loading prepared masks'} · 8-bit source data`
                    : 'Indexed samples with separate dimensions for camera and lighting.'}
                  {runtime.sampling.fallback && ` ${runtime.sampling.fallback}`}
                </p>
              </>,
              false,
              [
                'reconstructionOptions.storeJacobian',
                'reconstructionOptions.storeHessian',
                'sampling.method',
                'meshLightSampling',
                'sampling.visibilityMode',
                'sampling.visibilityCheckProbability',
              ]
            )}
            {group(
              'Performance budget',
              <>
                {check(
                  'Balance work automatically',
                  'performanceBudget.enabled'
                )}
                {number('Target FPS', 'performanceBudget.targetFPS', 1, 240, 1)}
                {number(
                  'Tracked memory target (MiB)',
                  'performanceBudget.memoryMiB',
                  64,
                  65536,
                  64
                )}
                <p class="hint">
                  Automatic budgeting limits cache growth against total tracked
                  allocations. Lowering this target below current usage can
                  restart the cache. Scene and image allocations set a minimum.
                </p>
                <p class="hint">
                  Automatic balancing treats the job and probe settings below as
                  upper limits. Set a rate to zero to disable that work.
                </p>
                <Show when={!usesAdaptiveCache(store)}>
                  <p class="hint">Requires the adaptive camera cache.</p>
                </Show>
                {group(
                  'Ray jobs',
                  <>
                    {check('Adaptive ray scheduling', 'rayBudget.enabled')}
                    <Show
                      when={raySchedulerActive(store)}
                      fallback={
                        <>
                          {number(
                            'Pixel rendering probability',
                            'pixelRenderProbability',
                            0,
                            1
                          )}
                          <p class="hint">
                            Skipped pixels retain reprojected samples. 0 runs
                            reprojection only; 1 samples every pixel.
                          </p>
                          <p class="hint">
                            {raySchedulerInactiveReason(store)}
                          </p>
                        </>
                      }
                    >
                      {select('Budget scaling', 'rayBudget.scaling', {
                        'Per render pixel': 'per-pixel',
                        'Fixed per frame': 'fixed',
                      })}
                      <Show
                        when={store.rayBudget.scaling === 'per-pixel'}
                        fallback={number(
                          'Sampling/GI jobs per frame',
                          'rayBudget.fixed',
                          0,
                          16777216,
                          1
                        )}
                      >
                        {number(
                          'Sampling/GI jobs per pixel',
                          'rayBudget.perPixel',
                          0,
                          64
                        )}
                      </Show>
                    </Show>
                    <Show when={raySchedulerActive(store)}>
                      {check(
                        'Accumulate camera footprints',
                        'rayBudget.integrateFilm'
                      )}
                      <p class="hint">
                        After initial coverage, use up to half the remaining ray
                        jobs for stratified camera samples. Each still updates
                        the cache. These camera trials trace independently of
                        cached lighting. The pixel average resets on motion and
                        costs 16 bytes per pixel.
                      </p>
                    </Show>
                    <Show when={raySchedulerActive(store)}>
                      {number(
                        'Path job share (%)',
                        'pathCache.percent',
                        0,
                        90,
                        1
                      )}
                      <p class="hint">
                        Reserve part of the sampling budget to connect pairs of
                        samples or cached paths. Set the share to zero to
                        disable connections.
                      </p>
                    </Show>
                  </>,
                  false,
                  [],
                  false
                )}
                {group(
                  'Storage limits',
                  <>
                    {number(
                      'Stable point pool limit (MiB)',
                      'reprojection.pointPoolMiB',
                      64,
                      65536,
                      64
                    )}
                    <p class="hint">
                      The pool limit covers point records and allocator
                      metadata. Other buffers and textures count toward the
                      overall memory target.
                    </p>
                    <Show when={raySchedulerActive(store)}>
                      {number(
                        'Path connection limit',
                        'pathCache.capacity',
                        0,
                        65536,
                        1
                      )}
                      <Show when={store.pathCache.clustering}>
                        {number(
                          'Cluster storage limit',
                          'pathCache.clusterCapacity',
                          0,
                          65536,
                          1
                        )}
                      </Show>
                    </Show>
                  </>,
                  false,
                  [],
                  false
                )}
                {group(
                  'Residual sampling',
                  <>
                    <p class="hint">
                      Independent reference paths add work beyond the main ray
                      budget. Set a rate to zero to disable that correction.
                    </p>
                    <Show
                      when={usesAdaptiveCache(store)}
                      fallback={
                        <p class="hint">Requires the adaptive camera cache.</p>
                      }
                    >
                      {number(
                        'Patch probes (%)',
                        'residuals.graphPercent',
                        0,
                        100,
                        1
                      )}
                      {number(
                        'Image probes (%)',
                        'residuals.imagePercent',
                        0,
                        100,
                        1
                      )}
                      {number(
                        'Reference bounces',
                        'residuals.bounces',
                        1,
                        32,
                        1
                      )}
                      {number(
                        'Direction guiding (%)',
                        'residuals.guidePercent',
                        0,
                        80,
                        1
                      )}
                      {check(
                        'Reuse residual proposals across pixels and frames',
                        'residuals.reuse'
                      )}
                      <p class="hint">
                        Image probes trace independent camera paths up to the
                        reference bounce limit. Set the rate to zero to disable
                        image correction. Sampling favors uncertain patches and
                        pixels. Path and cluster corrections share patch probes.
                        Direction guiding mixes cached directions into
                        continuous scattering.
                      </p>
                    </Show>
                  </>,
                  false,
                  [],
                  false
                )}
                <Show
                  when={
                    store.performanceBudget.enabled &&
                    usesAdaptiveCache(store) &&
                    runtime.rays.budget
                  }
                >
                  {(report) => (
                    <>
                      <dl>
                        <dt>{report().gpu ? 'GPU frame' : 'Frame latency'}</dt>
                        <dd>
                          {report().ms.toFixed(2)} /{' '}
                          {(1000 / store.performanceBudget.targetFPS).toFixed(
                            2
                          )}{' '}
                          ms
                        </dd>
                        <Show
                          when={report().gpu}
                          fallback={
                            <p class="hint">
                              GPU timestamps unavailable. Using submission
                              latency.
                            </p>
                          }
                        >
                          <For each={stages}>
                            {(s) => (
                              <>
                                <dt>{stageLabels[s]}</dt>
                                <dd>{report().times[s].toFixed(2)} ms</dd>
                              </>
                            )}
                          </For>
                        </Show>
                        <dt>Migration period</dt>
                        <dd>{report().work.migrationPeriod ?? 1} frames</dd>
                        <Show when={report().history}>
                          {(history) => (
                            <>
                              <dt>Mean patch age</dt>
                              <dd>{history().age.toFixed(1)} frames</dd>
                              <dt>New patches</dt>
                              <dd>
                                {(100 * history().newFraction).toFixed(1)}%
                              </dd>
                            </>
                          )}
                        </Show>
                        <dt>Trace / connection jobs</dt>
                        <dd>
                          {(
                            report().work.jobs - report().work.connections
                          ).toLocaleString()}{' '}
                          / {report().work.connections.toLocaleString()}
                        </dd>
                        <dt>Patch / image ceilings</dt>
                        <dd>
                          {(100 * report().work.patches).toFixed(3)}% /{' '}
                          {(100 * report().work.image).toFixed(3)}%
                        </dd>
                        <dt>Live / allocated points</dt>
                        <dd>
                          {report().points.toLocaleString()} /{' '}
                          {report().capacity.toLocaleString()}
                        </dd>
                        <dt>Connection slots</dt>
                        <dd>{report().paths.toLocaleString()}</dd>
                        <dt>Tracked / target MiB</dt>
                        <dd>
                          {(report().bytes / 1048576).toFixed(0)} /{' '}
                          {store.performanceBudget.memoryMiB}
                        </dd>
                        <Show when={report().graph.observations}>
                          <dt>Patch error / noise</dt>
                          <dd>
                            {report().graph.bias.toFixed(2)} /{' '}
                            {report().graph.noise.toFixed(2)}
                          </dd>
                        </Show>
                        <Show when={report().image.observations}>
                          <dt>Image error / noise</dt>
                          <dd>
                            {report().image.bias.toFixed(2)} /{' '}
                            {report().image.noise.toFixed(2)}
                          </dd>
                        </Show>
                        <Show when={report().lastProbe?.value}>
                          {(error) => (
                            <>
                              <dt title="Two independent reference paths per location. A signed estimate near zero can be negative.">
                                Linear RGB MSE (frame{' '}
                                {report().lastProbe?.frame})
                              </dt>
                              <dd>
                                {error().mse.toExponential(2)} ±{' '}
                                {error().standardError.toExponential(1)}
                              </dd>
                              <dt>Before image correction</dt>
                              <dd>{error().control.toExponential(2)}</dd>
                            </>
                          )}
                        </Show>
                        <For
                          each={
                            ['jobs', 'propagation', 'patches', 'image'] as const
                          }
                        >
                          {(task) => (
                            <Show when={report().returns?.[task]}>
                              {(r) => (
                                <>
                                  <dt>{stageLabels[task]} ΔMSE/ms</dt>
                                  <dd>
                                    {r().perMs.toExponential(2)} ±{' '}
                                    {r().error.toExponential(1)}
                                  </dd>
                                </>
                              )}
                            </Show>
                          )}
                        </For>
                        <Show when={report().resets}>
                          <dt>Pressure resets</dt>
                          <dd>{report().resets}</dd>
                        </Show>
                      </dl>
                      <Show when={report().growthPaused}>
                        <p class="hint">
                          Point growth paused while migration and presentation
                          are expensive.
                        </p>
                      </Show>
                      <Show when={report().limited}>
                        <p class="hint">
                          Fixed work or memory exceeds the available budget.
                          Reduce resolution or layer count.
                        </p>
                      </Show>
                    </>
                  )}
                </Show>
              </>,
              false,
              [
                'performanceBudget',
                'pixelRenderProbability',
                'rayBudget',
                'reprojection.pointPoolMiB',
                'pathCache.percent',
                'pathCache.capacity',
                'pathCache.clusterCapacity',
                'residuals',
              ]
            )}
            {group(
              'Path connections',
              <>
                <Show when={!raySchedulerActive(store)}>
                  <p class="hint">
                    Path jobs are inactive. {raySchedulerInactiveReason(store)}
                  </p>
                </Show>
                {select('Path retention', 'pathCache.retention', {
                  'Log throughput per node': 'throughput',
                  'Material-balanced throughput': 'material-balanced',
                })}
                <p class="hint">
                  Each slot allows one job per frame. Paths in use by a parent
                  stay cached. Higher average log throughput wins among the
                  rest.
                </p>
                <Show when={store.pathCache.retention === 'material-balanced'}>
                  <p class="hint">
                    Favor strong reflection and transmission links in up to one
                    eighth of the slots. At least 16 slots are needed. With at
                    least three lighting vertices, a second mirror or glass hit
                    uses one lighting vertex.
                  </p>
                </Show>
                {number(
                  'Max connection size',
                  'pathCache.maxConnectionSize',
                  2,
                  8,
                  1
                )}
                <p class="hint">
                  Each sample or nested path takes one slot in the chain. Choose
                  2 for pairs.
                </p>
                {check('Cluster fully connected paths', 'pathCache.clustering')}
                <Show when={store.pathCache.clustering}>
                  {check(
                    'Allow partially connected clusters',
                    'pathCache.adaptiveClusters'
                  )}
                  <Show when={store.pathCache.adaptiveClusters}>
                    <p class="hint">
                      Solve groups of up to eight patches. Only verified links
                      transport light.
                    </p>
                  </Show>
                  {select('Cluster retention', 'pathCache.clusterRetention', {
                    'Mutual log throughput': 'mutual-throughput',
                  })}
                  <p class="hint">
                    Each solved cluster uses one slot, including its nested
                    groups. Stronger two-way connections take priority. Zero
                    disables the cluster cache.
                  </p>
                  {number(
                    'Max cluster size',
                    'pathCache.maxClusterSize',
                    2,
                    256,
                    1
                  )}
                  <p class="hint">
                    Counts direct children only. A child cluster takes one slot,
                    regardless of how many samples it contains.
                  </p>
                </Show>
              </>,
              false,
              [
                'pathCache.maxConnectionSize',
                'pathCache.clustering',
                'pathCache.adaptiveClusters',
                'pathCache.clusterRetention',
                'pathCache.maxClusterSize',
                'pathCache.retention',
              ]
            )}
            {group(
              'Reconstruction',
              <>
                {select(
                  'Reconstruction',
                  'reconstruction',
                  ReconstructionFilter
                )}
                <Show
                  when={
                    store.reconstruction === ReconstructionFilter.GradientDomain
                  }
                >
                  <p class="hint">
                    Reconstructs RGB from differences between neighboring
                    pixels. Gaussian patches guide the differences where
                    available. Higher original color weight keeps more of the
                    unfiltered image.
                  </p>
                </Show>
                {check('Pixel color EMA', 'reconstructionOptions.emaEnabled')}
                <Show when={store.reconstructionOptions.emaEnabled}>
                  {check(
                    'Reproject EMA history',
                    'reconstructionOptions.emaReprojection'
                  )}
                  {field(
                    'EMA samples',
                    <input
                      type="number"
                      min="1"
                      step="any"
                      placeholder="∞"
                      value={emaSamples()}
                      onChange={(e) => {
                        if (
                          e.currentTarget.value !== '' &&
                          e.currentTarget.validity.valid &&
                          set(
                            'reconstructionOptions.emaRate',
                            2 / (e.currentTarget.valueAsNumber + 1)
                          )
                        )
                          return;
                        e.currentTarget.value = String(emaSamples());
                      }}
                    />
                  )}
                  {select(
                    'EMA during movement',
                    'reconstructionOptions.emaMotionMode',
                    {
                      [store.reconstructionOptions.emaReprojection
                        ? 'Use base rate'
                        : 'Discard history']: EMAMotionMode['Discard history'],
                      'Scale rate': EMAMotionMode['Scale rate'],
                    }
                  )}
                  <Show
                    when={
                      store.reconstructionOptions.emaMotionMode ===
                      EMAMotionMode['Scale rate']
                    }
                  >
                    {number(
                      'Movement for full replacement (px)',
                      'reconstructionOptions.emaMotionPixels',
                      0.1,
                      1024,
                      0.1
                    )}
                  </Show>
                  <p class="hint">
                    Applied before hole filling. Rate = 2 / (samples + 1),
                    multiplied by pixel render probability. More samples retain
                    more history; 1 sample uses only the current color at full
                    render probability. Reprojection follows surfaces and
                    rejects mismatches. Scale rate increases the rate with pixel
                    displacement, with or without reprojection. Otherwise,
                    movement uses the base rate with reprojection or discards
                    history without it. Stationary pixels use the
                    probability-scaled base rate.
                  </p>
                </Show>
                {check(
                  'Fill empty cache cells after reprojection',
                  'reconstructionOptions.cacheFill'
                )}
                <Show when={store.reconstructionOptions.cacheFill}>
                  <p class="hint">
                    Fill empty cache cells from compatible neighboring estimates
                    after reprojection. Generated samples start with an
                    accumulation count of zero; the first real update
                    initializes them in place. Normal retention applies.
                    Display-time gap reconstruction is suspended while this mode
                    is on.
                  </p>
                </Show>
                {check(
                  'Gaussian patch gap reconstruction',
                  'reconstructionOptions.uvGradientFill',
                  () => store.reconstructionOptions.cacheFill
                )}
                <Show
                  when={
                    store.reconstructionOptions.uvGradientFill &&
                    !store.reconstructionOptions.cacheFill
                  }
                >
                  <p class="hint">
                    Reconstruct empty pixels from nearby cached samples on the
                    same surface. Real observations keep their original color;
                    reconstructed pixels do not add samples or lighting work.
                  </p>
                </Show>
                <Show
                  when={
                    (store.reconstructionOptions.uvGradientFill ||
                      store.reconstructionOptions.cacheFill) &&
                    !usesAdaptiveCache(store)
                  }
                >
                  <p class="hint">
                    Requires a perspective camera, adaptive ray sampling and
                    cache reprojection.
                  </p>
                </Show>
                {check(
                  'Fill unsampled pixels',
                  'reconstructionOptions.fillHoles'
                )}
                <Show
                  when={
                    store.reconstructionOptions.fillHoles ||
                    emaNeedsGeometry(store.reconstructionOptions)
                  }
                >
                  {check(
                    'Infer geometry from immediate neighbors',
                    'reconstructionOptions.neighborAnchors'
                  )}
                  <Show when={store.reconstructionOptions.neighborAnchors}>
                    {number(
                      'Minimum agreeing neighbors',
                      'reconstructionOptions.neighborMinimum',
                      3,
                      8,
                      1
                    )}
                    {number(
                      'Neighbor normal agreement',
                      'reconstructionOptions.neighborNormal',
                      0,
                      1
                    )}
                    {number(
                      'Neighbor plane tolerance',
                      'reconstructionOptions.neighborDepth',
                      0.01,
                      4
                    )}
                  </Show>
                </Show>
                <Show when={store.reconstructionOptions.fillHoles}>
                  {number(
                    'Hole-filling passes',
                    'reconstructionOptions.holeIterations',
                    1,
                    8,
                    1
                  )}
                  {number(
                    'First hole-filling step (px)',
                    'reconstructionOptions.holeFirstStep',
                    1,
                    8,
                    1
                  )}
                  {number(
                    'Hole-filling step multiplier',
                    'reconstructionOptions.holeStepScale',
                    1,
                    4,
                    1
                  )}
                  {number(
                    'Hole-filling kernel radius (px)',
                    'reconstructionOptions.holeRadius',
                    1,
                    4,
                    1
                  )}
                </Show>
                <For
                  each={reconstructionParameters.filter((p) =>
                    p.methods.includes(store.reconstruction)
                  )}
                >
                  {(p) =>
                    typeof store.reconstructionOptions[p.key] === 'boolean'
                      ? check(p.label, 'reconstructionOptions.' + p.key)
                      : number(
                          p.label,
                          'reconstructionOptions.' + p.key,
                          p.min,
                          p.max,
                          p.step === 1 ? 1 : 'any'
                        )
                  }
                </For>
                <Show when={store.reconstruction === ReconstructionFilter.None}>
                  <p class="hint">
                    Denoising is off. EMA, hole filling and Gaussian patch gap
                    reconstruction can be enabled independently.
                  </p>
                </Show>
              </>,
              false,
              [
                'reconstruction',
                ...Object.keys(defaultReconstructionOptions)
                  .filter(
                    (key) =>
                      ![
                        'stochasticGather',
                        'gatherStopProbability',
                        'storeJacobian',
                        'storeHessian',
                      ].includes(key)
                  )
                  .map((key) => 'reconstructionOptions.' + key),
              ]
            )}
            {group(
              'Display',
              <>
                {number('Exposure multiplier', 'exposure', 0.00001)}
                {select('Tone mapping', 'tonemapping', Tonemapping)}
              </>,
              false,
              ['exposure', 'tonemapping']
            )}

            {group(
              'GI accumulation',
              <>
                <Show when={!usesAdaptiveCache(store)}>
                  <p class="hint">
                    Shared GI requires adaptive scheduling, perspective
                    projection and cache reprojection.
                  </p>
                </Show>
                {number('Bounces', 'gi.bouncesDepth', 1, 16, 1)}
                <Show when={usesAdaptiveCache(store)}>
                  <p class="hint">
                    After the first hit, perfect mirrors and glass can pass
                    light to the next surface without spending a lighting
                    bounce. Emitting surfaces still use a bounce.
                  </p>
                </Show>
                <Show when={usesAdaptiveCache(store)}>
                  {check('Pause GI updates', 'gi.paused')}
                  <>
                    {check('Coherent GI rays', 'gi.coherentSampling')}
                    <p class="hint">
                      Correlates nearby directions to speed traversal. Disable
                      to compare independent ray noise.
                    </p>
                  </>
                  {number(
                    'Residual error EMA rate',
                    'gi.errorRate',
                    0.001,
                    1,
                    0.001
                  )}
                  <p class="hint">
                    Cached patches supply indirect light after reflections and
                    refractions. When no compatible patch is available, tracing
                    continues up to the bounce limit.
                  </p>
                  <button onClick={() => appState.resetCounter()}>
                    Restart GI and samples
                  </button>
                </Show>
                <p class="hint">
                  Accumulates reflected radiance between surface samples,
                  independently of sample movement. Depth layers and retained
                  capacity control coverage.
                </p>
              </>,
              false,
              [
                'gi.coherentSampling',
                'gi.paused',
                'gi.errorRate',
                'gi.bouncesDepth',
              ]
            )}
            {group(
              'Reprojection',
              <>
                {group(
                  'Viewport observations and sample retention',
                  <>
                    {number(
                      'Camera-ray depth peels',
                      'gBuffer.layers',
                      1,
                      16,
                      1
                    )}
                    {number(
                      'Base retained samples per cell (N)',
                      'gBuffer.samples',
                      1,
                      64,
                      1
                    )}
                    <Show when={!raySchedulerActive(store)}>
                      {select(
                        'Retention policy',
                        'gBuffer.policy',
                        SampleRetention
                      )}
                    </Show>
                    <Show
                      when={
                        usesAdaptiveCache(store) ||
                        store.reprojection.secondaryPlanes ||
                        store.reprojection.secondaryViews
                      }
                      fallback={number(
                        'Reprojection capacity multiplier',
                        'multiview.reprojectionCapacityScale',
                        1,
                        64,
                        1
                      )}
                    >
                      {number(
                        'Neighbor samples per cell (N_neighbors)',
                        'gBuffer.neighborSamples',
                        0,
                        64,
                        1
                      )}
                      {number(
                        'Reprojection-only grace samples (N_grace)',
                        'gBuffer.graceSamples',
                        0,
                        64,
                        1
                      )}
                    </Show>
                    {number(
                      'Linear depth range b (world units)',
                      'multiview.linearRange',
                      0,
                      1e12,
                      0.1
                    )}
                    <p class="hint">
                      Rescue cells keep separate own, neighbor and grace groups.
                      Fresh observations fill own and neighbor quotas; only
                      inherited samples can overflow into grace. Linear depth
                      range controls the near-linear part of auxiliary log-depth
                      mapping.
                    </p>
                    <p class="hint">
                      Primary history allocation:{' '}
                      {historyMemoryMiB().toFixed(0)} MiB. Per-buffer limit:{' '}
                      {runtime.historyBufferLimitBytes
                        ? (runtime.historyBufferLimitBytes / 1048576).toFixed(
                            0
                          ) + ' MiB'
                        : '—'}
                      . See the Memory tab for auxiliary allocations and the
                      full breakdown.
                    </p>
                    <p class="hint">
                      <Show
                        when={raySchedulerActive(store)}
                        fallback="The retention policy chooses which samples to keep when a list is full."
                      >
                        Each cell fills its available slots, then refines
                        compatible Gaussian patches with new observations.
                        Camera movement can free slots for newly visible
                        surfaces.
                      </Show>
                    </p>
                  </>,
                  false,
                  [
                    'gBuffer.layers',
                    'gBuffer.samples',
                    'gBuffer.policy',
                    'multiview.reprojectionCapacityScale',
                    'multiview.linearRange',
                  ],
                  false
                )}
                {check('Reproject retained samples', 'reprojection.enabled')}
                <fieldset disabled={!usesAdaptiveCache(store)}>
                  <Show
                    when={!runtime.multiview.active}
                    fallback={
                      <p class="hint">
                        Multiview projects exact points and always checks their
                        visibility.
                      </p>
                    }
                  >
                    {number(
                      'Gather radius (pixels)',
                      'reprojection.searchRadius',
                      0,
                      4
                    )}
                    <Show
                      when={!secondaryCacheActive(store)}
                      fallback={
                        <p class="hint">
                          The cache checks camera-layer ownership during
                          movement.
                        </p>
                      }
                    >
                      {check(
                        'Check cached sample visibility',
                        'reprojection.visibilityCheck'
                      )}
                    </Show>
                  </Show>
                  {number(
                    'Surface matching tolerance',
                    'reprojection.pointAccuracy',
                    1e-8,
                    1
                  )}
                  {check(
                    'Secondary rescue planes',
                    'reprojection.secondaryPlanes'
                  )}
                  {check('Secondary views', 'reprojection.secondaryViews')}
                  {number(
                    'Cache layer resolution scale',
                    'reprojection.layerResolutionScale',
                    0.01,
                    1,
                    0.01
                  )}
                  <p class="hint">
                    Each deeper cache layer reduces both resolution axes by this
                    factor. Layer zero keeps its full resolution.
                  </p>
                  <Show when={store.reprojection.secondaryViews}>
                    <p class="hint">
                      Retain observations in Back, Right, Left, Up and Down
                      views. Back uses half the forward resolution; side views
                      use a quarter of the shorter viewport dimension. Each uses
                      at least two layers. Secondary rescue planes independently
                      add their auxiliary planes.
                    </p>
                  </Show>
                  <Show
                    when={
                      usesAdaptiveCache(store) ||
                      store.reprojection.secondaryPlanes ||
                      store.reprojection.secondaryViews
                    }
                  >
                    {number(
                      'Migration period (frames)',
                      'reprojection.migrationFrames',
                      1,
                      16,
                      1
                    )}
                    <p class="hint">
                      {store.performanceBudget.enabled
                        ? 'Performance budgeting currently chooses the period automatically.'
                        : 'Spread displaced patches across frames. Pending patches remain available while waiting for their new cells.'}
                    </p>
                    {number(
                      'Cell footprint (pixels)',
                      'reprojection.cellFootprint',
                      1,
                      2,
                      0.1
                    )}
                  </Show>
                  <Show
                    when={
                      store.reprojection.secondaryPlanes ||
                      store.reprojection.secondaryViews
                    }
                  >
                    {number(
                      'Secondary depth resolution',
                      'reprojection.secondaryDepthResolution',
                      4,
                      4096,
                      1
                    )}
                    <p class="hint">
                      Four auxiliary planes preserve samples crowded out during
                      movement. Uses the camera peel count and samples per cell.
                      Overlapping cells can store different surfaces; display
                      reuse still checks the exact pixel and visibility.
                    </p>
                    <Show when={!secondaryCacheActive(store)}>
                      <p class="hint">
                        Requires perspective projection, reprojection and the
                        ray budget.
                      </p>
                    </Show>
                  </Show>
                </fieldset>
                <p class="hint">
                  The primary camera plane can store and update samples on its
                  own. Secondary planes and views add storage for hidden and
                  offscreen surfaces. Cell footprint controls overlap between
                  neighboring cells.
                </p>
              </>,
              false,
              [
                'reprojection.enabled',

                'reprojection.searchRadius',
                'reprojection.visibilityCheck',
                'reprojection.pointAccuracy',
                'reprojection.secondaryPlanes',
                'reprojection.secondaryViews',
                'reprojection.secondaryDepthResolution',
                'reprojection.layerResolutionScale',
                'reprojection.migrationFrames',
                'reprojection.cellFootprint',
                'multiview',
              ]
            )}
          </section>
          <section
            id="panel-Memory"
            role="tabpanel"
            aria-labelledby="tab-Memory"
            hidden={tab() !== 'Memory'}
          >
            <MemoryReport report={runtime.memory} />
          </section>
          <section
            id="panel-Debug"
            role="tabpanel"
            aria-labelledby="tab-Debug"
            hidden={tab() !== 'Debug'}
          >
            <MultiviewPreview snapshot={props.actions.cacheSnapshot} />
            <CacheLayerStatistics state={appState} />
            {group(
              'Diagnostic views',
              <>
                {select(
                  'View',
                  'blitView',
                  Object.fromEntries(
                    Object.entries(BlitView).filter(
                      ([key, value]) =>
                        Number.isNaN(Number(key)) &&
                        (Number(value) === BlitView.CacheLayer
                          ? usesAdaptiveCache(store)
                          : true)
                    )
                  )
                )}
                {number(
                  'Depth layer',
                  'depthLayer',
                  0,
                  store.gBuffer.layers - 1,
                  1
                )}
                <Show when={usesAdaptiveCache(store)}>
                  <p class="hint">
                    CacheLayer shows the mean stored color in each primary cell,
                    including layer zero. Image and PrevImage show stored cells
                    when you select a deeper layer. HistorySamples shows cell
                    occupancy.
                  </p>
                </Show>
                {check('Show instance BVH', 'debugBVH')}
                {check('Detailed cache statistics', 'debugCacheStatistics')}
                {check('Visibility boundaries (diagnostic)', 'debugVisibility')}
                <Show when={store.debugVisibility}>
                  {check('Direct local cell models', 'debugVisibilityLocal')}
                  <p class="hint">
                    Cyan: one boundary. Orange: complex or uncertain. Query
                    segments are yellow; endpoint gradients are green and
                    magenta.
                  </p>
                  <p class="hint">
                    {appState.runtime.visibility.available
                      ? `${appState.runtime.visibility.boundaryCells < 0 ? 'Counts available via snapshot' : `${appState.runtime.visibility.boundaryCells.toLocaleString()} boundary cells · ${appState.runtime.visibility.complexCells.toLocaleString()} uncertain`} · ${(appState.runtime.visibility.bytes / 1048576).toFixed(1)} MiB · ${store.debugVisibilityLocal ? 'built in G-buffer raster' : `build ${appState.runtime.visibility.buildMs.toFixed(1)} ms`}`
                      : appState.runtime.visibility.reason}
                  </p>
                </Show>
                {check('Retained samples only', 'reprojection.debug')}
              </>,
              false,
              [
                'blitView',
                'depthLayer',
                'debugBVH',
                'debugCacheStatistics',
                'debugVisibility',
                'debugVisibilityLocal',
                'reprojection.debug',
              ]
            )}
            {group(
              'Acceleration structure',
              <>
                {field(
                  'Maximum depth',
                  <input
                    type="number"
                    min="2"
                    max="32"
                    step="1"
                    value={bvh().maxDepth}
                    onChange={(e) =>
                      setBvh({
                        ...bvh(),
                        maxDepth: e.currentTarget.valueAsNumber,
                      })
                    }
                  />
                )}
                {field(
                  'Triangles per leaf',
                  <input
                    type="number"
                    min="1"
                    max="64"
                    step="1"
                    value={bvh().leafSoftMaxSize}
                    onChange={(e) =>
                      setBvh({
                        ...bvh(),
                        leafSoftMaxSize: e.currentTarget.valueAsNumber,
                      })
                    }
                  />
                )}
                <button onClick={() => change({ bvh: bvh() })}>
                  Apply and rebuild BVH
                </button>
              </>
            )}
            {group(
              'Measurements',
              <>
                <dl>
                  <dt>Renderer execution</dt>
                  <dd>
                    {runtime.renderThread === 'worker'
                      ? 'Background worker'
                      : 'Main thread'}
                  </dd>
                  <dt>Frame submission and GPU wait</dt>
                  <dd>{runtime.timings.render.js.toFixed(2)} ms</dd>
                  <dt>GPU passes</dt>
                  <dd>
                    {runtime.timestampSupported
                      ? (runtime.timings.render.gpu / 1e6).toFixed(2) + ' ms'
                      : 'Unavailable'}
                  </dd>
                  <dt>GPU adapter</dt>
                  <dd class="gpu-description">
                    {runtime.gpuDescription || '—'}
                  </dd>
                  <dt>Tracked GPU memory</dt>
                  <dd>{(runtime.memoryBytes / 1048576).toFixed(1)} MiB</dd>
                  <dt>Scene load</dt>
                  <dd>{runtime.loadMs.toFixed(0)} ms</dd>
                </dl>
                {number(
                  'Random seed (0 = random)',
                  'randomSeed',
                  0,
                  0xffffffff,
                  1
                )}
              </>
            )}
          </section>
          {group(
            'Help',
            <p>
              Click the canvas to capture the mouse. Escape or right click
              releases it. Move with WASD or arrow keys, Space and Ctrl; hold
              Shift to move faster. Pause animation to let the image converge.
            </p>
          )}
        </div>
      </div>
    </aside>
  );
}
