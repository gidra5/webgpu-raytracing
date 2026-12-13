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
  ShadingModel,
  TransportMethod,
  TransportCorrectness,
  usesTransportHistory,
  usesLegacyGI,
  usesAdaptiveCache,
  supportsCacheShading,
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
import { secondaryCacheActive } from './secondaryCache';
import { sampleHistoryLayout, guideTileCount } from './shaders/sampleHistory';
export type UIActions = {
  renderPaused?: () => boolean;
  toggleRendering?: () => void;
  cacheSnapshot?: () => Promise<CacheSnapshot | undefined>;
  restartSampling?: () => Promise<void>;
  inspectTransport?: () => Promise<unknown>;
  inspectGI?: () => Promise<unknown>;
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
          usesTransportHistory(store),
          guideTileCount(
            runtime.view[0],
            runtime.view[1],
            store.gBuffer.layers
          ),
          usesLegacyGI(store) ? store.gi : undefined,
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
                <button onClick={props.actions.resetCamera}>
                  Reset camera
                </button>
                <button onClick={props.actions.resetSettings}>
                  Restore scene defaults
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
              <>
                {select('Shading model', 'shadingModel', ShadingModel)}
                {select('Surface normals', 'normalsType', NormalsType)}
              </>,
              false,
              ['shadingModel', 'normalsType']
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
                    Samples actual animated geometry, visibility, lighting and
                    camera poses over the shutter. Motion-vector blur reduces
                    variance; its radius, taps and depth rejection change the
                    approximation only. Strength 0 gives ordinary shutter
                    sampling. Disable true sampling for an approximate preview.
                    A 180° shutter at 60 fps spans 1/120 second. More true
                    samples cost additional path traces and animation updates.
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
                {check('Directional samples', 'directionalSamples')}
                <Show when={store.directionalSamples}>
                  <p class="hint">
                    Stores incoming lighting by position and direction. GI
                    propagation is disabled. UV derivatives also include two
                    direction coordinates. Mirror and glass observations are
                    tied to their outgoing view; Replace oldest refreshes them
                    as the camera moves.
                  </p>
                </Show>
                {check(
                  'Store UV Jacobian',
                  'reconstructionOptions.storeJacobian'
                )}
                {check(
                  'Store UV Hessian',
                  'reconstructionOptions.storeHessian'
                )}
                <p class="hint">
                  The Jacobian adds {store.directionalSamples ? 48 : 24} bytes
                  per sample; the Hessian adds{' '}
                  {store.directionalSamples ? 192 : 48}.
                  <Show when={store.directionalSamples}>
                    {' '}
                    Directional records use object UV plus two hemisphere
                    coordinates, including spatial/angular cross derivatives.
                  </Show>
                  Enabled terms are used for GI reuse, warm starts and gap
                  reconstruction. With both off, reuse uses constant radiance.
                </p>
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
                      <p class="hint">{raySchedulerInactiveReason(store)}</p>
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
                  <p class="hint">
                    The budget sets sampling/GI jobs per frame. Zero pauses
                    lighting.
                  </p>
                </Show>
                {select('Mesh light sampling', 'meshLightSampling', {
                  'Area only': MeshLightSampling.Area,
                  'Area + BRDF mixture': MeshLightSampling.AreaBRDFMixture,
                  'Analytic diffuse + ratio shadows':
                    MeshLightSampling.AnalyticDiffuse,
                })}
                <Show when={store.transport.method !== TransportMethod.Off}>
                  <p>Sample transport uses area-light sampling.</p>
                </Show>
                <fieldset disabled={usesTransportHistory(store)}>
                  <For
                    each={
                      [
                        [
                          'Visibility RR (experimental)',
                          VisibilityMode.AssumeVisible,
                        ],
                        [
                          'Ratio visibility RR (experimental)',
                          VisibilityMode.RatioRR,
                        ],
                        [
                          'Direct visibility ratio (approximate)',
                          VisibilityMode.RatioScale,
                        ],
                      ] as const
                    }
                  >
                    {([label, mode]) =>
                      field(
                        label,
                        <input
                          type="checkbox"
                          checked={store.sampling.visibilityMode === mode}
                          onChange={(e) =>
                            change({
                              sampling: {
                                visibilityMode: e.currentTarget.checked
                                  ? mode
                                  : VisibilityMode.Off,
                              },
                            })
                          }
                        />
                      )
                    }
                  </For>
                  <Show
                    when={store.sampling.visibilityMode !== VisibilityMode.Off}
                  >
                    {number(
                      'Visibility check probability',
                      'sampling.visibilityCheckProbability',
                      0.01,
                      1,
                      0.01
                    )}
                  </Show>
                  <Show
                    when={
                      store.sampling.visibilityMode >= VisibilityMode.RatioRR ||
                      (store.meshLightSampling ===
                        MeshLightSampling.AnalyticDiffuse &&
                        store.sampling.visibilityMode === VisibilityMode.Off)
                    }
                  >
                    {number(
                      'Ratio cell size (world units)',
                      'sampling.visibilityCellSize',
                      0.001,
                      1000
                    )}
                    {number(
                      'Ratio warm-up checks',
                      'sampling.visibilityWarmup',
                      1,
                      64,
                      1
                    )}
                    <p class="hint">
                      Paired visibility samples learn RGB shadowed / unoccluded
                      energy. Ratio RR uses full traced lighting while cold or
                      at check probability 1. Otherwise it uses analytic
                      triangle lighting and the previous frame's ratio. Analytic
                      cost grows with emitting triangle count.
                    </p>
                  </Show>
                </fieldset>
                <p class="hint">
                  Assume-visible RR skips some mesh-light shadow checks and adds
                  signed error corrections. Ratio modes use paired area-light
                  samples, overriding the mesh sampler. Choose one visibility
                  mode. Direct ratio scaling uses analytic lighting and is a
                  finite-sample approximation; ratio RR keeps the residual
                  correction.
                </p>
                <Show when={usesTransportHistory(store)}>
                  <p class="hint">
                    Visibility RR is inactive during sample transport.
                  </p>
                </Show>
                <Show
                  when={
                    store.shadingModel !== ShadingModel.Diffuse &&
                    (store.sampling.visibilityMode >= VisibilityMode.RatioRR ||
                      store.meshLightSampling ===
                        MeshLightSampling.AnalyticDiffuse)
                  }
                >
                  <p class="hint">
                    Analytic diffuse lighting and ratio modes are inactive for
                    PBR shading. Full traced lighting is used.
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
                'pixelRenderProbability',
                'directionalSamples',
                'reconstructionOptions.storeJacobian',
                'reconstructionOptions.storeHessian',
                'rayBudget.unit',
                'rayBudget.enabled',
                'rayBudget.scaling',
                'rayBudget.perPixel',
                'rayBudget.fixed',
                'sampling.method',
                'meshLightSampling',
                'sampling.visibilityMode',
                'sampling.visibilityCheckProbability',
                'sampling.visibilityCellSize',
                'sampling.visibilityWarmup',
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
                  'UV-gradient gap reconstruction',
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
                    Requires adaptive ray sampling with a perspective camera and
                    secondary cache planes or views.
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
                  each={reconstructionParameters.filter(
                    (p) =>
                      p.methods.includes(store.reconstruction) &&
                      (![
                        'diffuseLighting',
                        'indirectIterations',
                        'indirectFirstStep',
                        'indirectStepScale',
                        'indirectRadius',
                      ].includes(p.key) ||
                        (store.shadingModel === ShadingModel.Diffuse &&
                          (p.key === 'diffuseLighting' ||
                            store.reconstructionOptions.diffuseLighting)))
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
                    Denoising is off. EMA, hole filling and UV-gradient gap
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
              'Sample transport (experimental)',
              <>
                {select('Movement method', 'transport.method', TransportMethod)}
                <p class="hint">
                  Transport records use more memory. Start at half resolution;
                  per-buffer GPU limits still apply.
                </p>
                <Show when={store.transport.method !== TransportMethod.Off}>
                  {select(
                    'Correctness',
                    'transport.correctness',
                    TransportCorrectness
                  )}
                  {check('Move within pixels', 'transport.spatial')}
                  {check('Pause refinement', 'transport.paused')}
                  <fieldset>
                    {number(
                      'Refinements per frame',
                      'transport.refinements',
                      1,
                      64,
                      1
                    )}
                  </fieldset>
                  <Show
                    when={
                      store.transport.method !== TransportMethod.Deterministic
                    }
                  >
                    {number(
                      'Movement step',
                      'transport.step',
                      0.000001,
                      1 / 32,
                      0.000001
                    )}
                  </Show>
                  {number(
                    'Verification probability',
                    'transport.verification',
                    0,
                    1,
                    0.01
                  )}
                  {number(
                    'Guide update fraction',
                    'transport.guideBlend',
                    0,
                    1,
                    0.05
                  )}
                  <Show when={store.transport.verification > 0}>
                    {check(
                      'Verify uncertain predictions',
                      'transport.adaptiveVerification'
                    )}
                    <p class="hint">
                      The verification probability is a minimum when this is
                      enabled; missing or incompatible predictions are verified
                      fully.
                    </p>
                  </Show>
                  <p class="hint">
                    {runtime.transportTarget}. Lighting predictions travel with
                    samples; independent rays correct their errors. Requires
                    diffuse shading and a pinhole camera.
                  </p>

                  <Show
                    when={
                      store.transport.correctness ===
                      TransportCorrectness.Consistency
                    }
                  >
                    <p class="hint">
                      Guide changes can cause mixing bias. Without verification,
                      cache approximation error remains; extra frames alone do
                      not guarantee physical convergence.
                    </p>
                  </Show>
                </Show>
              </>,
              false,
              [
                'transport.method',
                'transport.correctness',
                'transport.spatial',
                'transport.paused',
                'transport.refinements',
                'transport.step',
                'transport.verification',
                'transport.guideBlend',
                'transport.adaptiveVerification',
              ]
            )}
            {group(
              'GI accumulation',
              <>
                {check(
                  'Shared indirect lighting',
                  'gi.enabled',
                  () => store.directionalSamples
                )}
                {number('Bounces', 'gi.bouncesDepth', 1, 16, 1)}
                <Show when={!raySchedulerActive(store)}>
                  {number('Samples per frame', 'gi.samplesPerBounce', 1, 16, 1)}
                </Show>
                <Show when={store.gi.enabled}>
                  <Show when={store.transport.method === TransportMethod.Off}>
                    {check('Pause GI updates', 'gi.paused')}
                    <>
                      <Show when={secondaryCacheActive(store)}>
                        {check('Warm start new GI points', 'gi.warmStart')}
                        <p class="hint">
                          Starts new points from nearby retained lighting on the
                          same triangle and side, then refines normally. This is
                          an approximate initial estimate.
                        </p>
                      </Show>
                      {check('Coherent GI rays', 'gi.coherentSampling')}
                      <Show when={raySchedulerActive(store)}>
                        {check(
                          'Layer-pair propagation (experimental)',
                          'gi.layerPairPropagation'
                        )}
                        <p class="hint">
                          Transfers GI corrections to facing layer neighbors.
                          Exact connections are checked once and reused.
                        </p>
                      </Show>
                      <p class="hint">
                        Correlates nearby directions to speed traversal. Disable
                        to compare independent ray noise.
                      </p>
                    </>
                    {group(
                      'GI step schedule',
                      <>
                        {number('Step gain', 'gi.gain', 0.001, 1, 0.001)}
                        {number('Step offset', 'gi.offset', 1, 1000, 1)}
                        {number('Step exponent', 'gi.exponent', 0.51, 1, 0.01)}
                        {number(
                          'Residual error EMA rate',
                          'gi.errorRate',
                          0.001,
                          1,
                          0.01
                        )}
                      </>,
                      false,
                      ['gi.gain', 'gi.offset', 'gi.exponent', 'gi.errorRate']
                    )}
                    <p class="hint">
                      Cached BRDF endpoints propagate indirect lighting across
                      frames. Bounces limits fresh tracing per update; uncached
                      endpoints receive fresh direct lighting.
                    </p>
                  </Show>
                  <button onClick={() => appState.resetCounter()}>
                    Restart GI and samples
                  </button>
                </Show>
                <p class="hint">
                  Accumulates reflected radiance between surface samples,
                  independently of sample movement. Depth layers and retained
                  capacity control coverage.
                </p>
                <Show
                  when={
                    store.transport.method !== TransportMethod.Off &&
                    !store.gi.enabled
                  }
                >
                  <p class="hint">
                    Direct lighting only; indirect propagation is disabled.
                  </p>
                </Show>
              </>,
              false,
              [
                'gi.enabled',
                'gi.warmStart',
                'gi.coherentSampling',
                'gi.layerPairPropagation',
                'gi.paused',
                'gi.gain',
                'gi.offset',
                'gi.exponent',
                'gi.errorRate',
                'gi.bouncesDepth',
                'gi.samplesPerBounce',
              ]
            )}
            {group(
              'Reprojection',
              <>
                <Show
                  when={
                    store.directionalSamples &&
                    store.shadingModel === ShadingModel.MetallicRoughness
                  }
                >
                  {check('Path reprojection', 'reprojection.pathReprojection')}
                  <p class="hint">
                    Reprojects planar reflections and refractions during camera
                    movement; other paths use local optical derivatives. Traced
                    paths also reconnect to compatible cached prefixes. Uses 348
                    bytes per cached point. Disabling releases this storage.
                  </p>
                </Show>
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
                    {select(
                      'Retention policy',
                      'gBuffer.policy',
                      SampleRetention
                    )}
                    <Show
                      when={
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
                      Each retained record keeps its own position and
                      contribution. Replace oldest keeps tracing; uniform
                      reservoir retains random-priority samples; keep first
                      stops inserting into full lists. GI lighting updates
                      continue, including during camera movement, until paused.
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
                <fieldset
                  disabled={
                    !store.reprojection.enabled ||
                    !supportsCacheShading(store) ||
                    usesTransportHistory(store)
                  }
                >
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
                          Rescue mode checks exact camera-layer ownership once
                          per point during movement.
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
                      two layers. Secondary rescue planes independently add
                      their auxiliary planes.
                    </p>
                  </Show>
                  <Show
                    when={
                      store.reprojection.secondaryPlanes ||
                      store.reprojection.secondaryViews
                    }
                  >
                    {number(
                      'Cell footprint (pixels)',
                      'reprojection.cellFootprint',
                      1,
                      2,
                      0.1
                    )}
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
                        Inactive with these settings. Use diffuse or directional
                        PBR perspective rendering without lens blur or sample
                        transport.
                      </p>
                    </Show>
                  </Show>
                </fieldset>
                <p class="hint">
                  Movement searches neighboring cells around current surface
                  anchors. With rescue planes enabled, all planes and layers
                  participate, and cell footprint controls storage overlap.
                  Exact projected pixels determine display ownership. Without
                  rescue planes, the optional visibility check validates every
                  candidate; empty buckets also retry exact visibility.
                  Experimental sample transport uses its separate path.
                </p>
              </>,
              false,
              [
                'reprojection.enabled',
                'reprojection.pathReprojection',
                'reprojection.searchRadius',
                'reprojection.visibilityCheck',
                'reprojection.pointAccuracy',
                'reprojection.secondaryPlanes',
                'reprojection.secondaryViews',
                'reprojection.secondaryDepthResolution',
                'reprojection.layerResolutionScale',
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
            {group(
              'Memory limits',
              <>
                {number(
                  'Stable point pool limit (MiB)',
                  'reprojection.pointPoolMiB',
                  64,
                  65536,
                  64
                )}
                <p class="hint">
                  Limits point records and their allocator metadata. Full pools
                  use the selected retention policy. Other renderer buffers and
                  textures are additional allocations.
                </p>
              </>,
              true,
              ['reprojection.pointPoolMiB'],
              false
            )}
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
                        (usesTransportHistory(store) ||
                          Number(value) < BlitView.TransportWeight)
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
