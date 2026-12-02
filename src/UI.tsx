import { createSignal, createEffect, For, Show, type JSX } from 'solid-js';
import {
  appState,
  ProjectionType,
  FovOrientation,
  LensShape,
  NormalsType,
  Tonemapping,
  SkyboxType,
  BlitView,
  SampleRetention,
  ShadingModel,
  type SettingsPatch,
  type RendererSettings,
} from './store';
import type { SceneCamera } from './scene/gltf';
import './ui.css';
import { sampleHistoryLayout } from './shaders/sampleHistory';

export type UIActions = {
  selectScene: (id: string, profile?: 'full' | 'preview') => Promise<void>;
  quality?: () => 'full' | 'preview';
  setQuality?: (quality: 'full' | 'preview') => Promise<void>;
  scenes: () => { id: string; name: string; available: boolean }[];
  resetCamera: () => void;
  resetSettings: () => void;
  defaults: () => RendererSettings;
  cameras: () => SceneCamera[];
};
const tabs = ['Scene', 'Camera', 'Render', 'Debug'];
export default function UI(props: { actions: UIActions }) {
  const { store, runtime, setRuntime, setSettings } = appState;
  const historyMemoryMiB = () => {
    const pixels = runtime.view[0] * runtime.view[1] * store.gBuffer.layers;
    return (
      (2 *
        (sampleHistoryLayout(pixels, store.gBuffer.samples).bytes +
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
  const [textures, setTextures] = createSignal({
    textureMaxSize: store.textureMaxSize,
    textureBudgetMiB: store.textureBudgetMiB,
  });
  createEffect(() =>
    setTextures({
      textureMaxSize: store.textureMaxSize,
      textureBudgetMiB: store.textureBudgetMiB,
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
  const check = (label: string, path: string) =>
    field(
      label,
      <input
        type="checkbox"
        checked={get(path)}
        onChange={(e) => set(path, e.currentTarget.checked)}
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
        value={get(path)}
        onChange={(e) => set(path, Number(e.currentTarget.value))}
      >
        <For
          each={Object.entries(values).filter(([k]) => Number.isNaN(Number(k)))}
        >
          {([k, v]) => (
            <option value={v}>
              {k === 'Exr'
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
    keys: string[] = []
  ) => (
    <details open={open}>
      <summary>{title}</summary>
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
    </details>
  );
  return (
    <aside class="settings-panel" aria-label="Renderer settings">
      <header>
        <div>
          <strong>{runtime.sceneTitle}</strong>
          <small>
            {runtime.loadingTitle ??
              `${runtime.timings.dt ? (1 / runtime.timings.dt).toFixed(1) : '—'} fps · ${runtime.timings.render.js.toFixed(1)} ms · ${runtime.counter} frames`}
          </small>
        </div>
        <button
          aria-label={collapsed() ? 'Expand settings' : 'Collapse settings'}
          aria-expanded={!collapsed()}
          onClick={() => setCollapsed(!collapsed())}
        >
          {collapsed() ? '+' : '−'}
        </button>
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
              when={/device.*lost|context.*configured/i.test(runtime.error)}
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
                    value={runtime.sceneId}
                    disabled={!!runtime.loadingTitle}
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
                      disabled={!!runtime.loadingTitle}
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
                    . Texture limits are in Render.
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
              true,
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
              true,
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
                <Show when={store.camera.circleOfConfusion > 0}>
                  {number('Focus distance', 'camera.focusDistance', 0.001)}
                  {select('Lens shape', 'camera.lensShape', LensShape)}
                </Show>
              </>,
              false,
              [
                'camera.circleOfConfusion',
                'camera.focusDistance',
                'camera.lensShape',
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
          </section>
          <section
            id="panel-Render"
            role="tabpanel"
            aria-labelledby="tab-Render"
            hidden={tab() !== 'Render'}
          >
            {group(
              'Quality and sampling',
              <>
                {number('Resolution scale', 'resolutionScale', 0.1, 2, 0.1)}
                {number('Bounces', 'bouncesDepth', 1, 16, 1)}
                {number('Samples per frame', 'samplesPerBounce', 1, 16, 1)}
                {number('Pixel jitter', 'camera.jitterStrength', 0, 1, 0.1)}
                {select('Shading model', 'shadingModel', ShadingModel)}
                {select('Surface normals', 'normalsType', NormalsType)}
              </>,
              true,
              [
                'resolutionScale',
                'bouncesDepth',
                'samplesPerBounce',
                'camera.jitterStrength',
                'shadingModel',
                'normalsType',
              ]
            )}
            {group(
              'Texture quality',
              <>
                {field(
                  'Texture limit (px)',
                  <select
                    value={textures().textureMaxSize}
                    onChange={(e) =>
                      setTextures({
                        ...textures(),
                        textureMaxSize: Number(e.currentTarget.value),
                      })
                    }
                  >
                    <For each={[256, 512, 1024, 2048, 4096]}>
                      {(size) => <option value={size}>{size}</option>}
                    </For>
                  </select>
                )}
                {field(
                  'Texture budget (MiB)',
                  <input
                    type="number"
                    min="64"
                    max="4096"
                    step="64"
                    value={textures().textureBudgetMiB}
                    onChange={(e) => {
                      if (e.currentTarget.validity.valid)
                        setTextures({
                          ...textures(),
                          textureBudgetMiB: e.currentTarget.valueAsNumber,
                        });
                    }}
                  />
                )}
                <button
                  disabled={!!runtime.loadingTitle}
                  onClick={() => change(textures())}
                >
                  Apply texture quality
                </button>
                <p class="hint">
                  Uploaded texture array: {runtime.textureResolution || '—'} px.
                  The memory budget can lower the selected limit.
                </p>
              </>,
              false,
              ['textureMaxSize', 'textureBudgetMiB']
            )}
            {group(
              'Display',
              <>
                {number('Exposure multiplier', 'exposure', 0.00001)}
                {select('Tone mapping', 'tonemapping', Tonemapping)}
              </>,
              true,
              ['exposure', 'tonemapping']
            )}
            {group(
              'Sample history',
              <>
                {number(
                  'Retained samples per pixel / layer (N)',
                  'gBuffer.samples',
                  1,
                  64,
                  1
                )}
                {select('Retention policy', 'gBuffer.policy', SampleRetention)}
                {number(
                  'History budget (MiB)',
                  'historyBudgetMiB',
                  64,
                  65536,
                  64
                )}
                <p class="hint">
                  History allocation: {historyMemoryMiB().toFixed(0)} MiB.
                  Per-buffer limit:{' '}
                  {runtime.historyBufferLimitBytes
                    ? (runtime.historyBufferLimitBytes / 1048576).toFixed(0) +
                      ' MiB'
                    : '—'}
                  . Textures, geometry, and the browser use additional GPU
                  memory. Raising this budget permits larger histories; it does
                  not allocate that amount immediately.
                </p>
                <p class="hint">
                  Each retained record keeps its own position and contribution.
                  Replace oldest keeps tracing; uniform reservoir retains
                  random-priority samples; keep first stops tracing full lists.
                </p>
              </>,
              true,
              ['gBuffer.samples', 'gBuffer.policy', 'historyBudgetMiB']
            )}
            {group(
              'Reprojection',
              <>
                {check('Reproject retained samples', 'reprojection.enabled')}
                <fieldset
                  disabled={
                    !store.reprojection.enabled ||
                    store.shadingModel !== ShadingModel.Diffuse ||
                    store.camera.circleOfConfusion > 0 ||
                    ![
                      ProjectionType.Perspective,
                      ProjectionType.Orthographic,
                    ].includes(store.camera.projectionType)
                  }
                >
                  {number(
                    'Visibility tolerance',
                    'reprojection.pointAccuracy',
                    1e-8,
                    1
                  )}
                  {check(
                    'Split-float projection',
                    'reprojection.doubleAccuracy'
                  )}
                </fieldset>
                <p class="hint">
                  Positions are projected individually and visibility is checked
                  after movement. Cross-view reuse currently requires diffuse
                  shading, perspective or orthographic projection, and a pinhole
                  lens. Other modes accumulate while stationary and reset on
                  movement.
                </p>
              </>,
              false,
              [
                'reprojection.enabled',
                'reprojection.pointAccuracy',
                'reprojection.doubleAccuracy',
              ]
            )}
          </section>
          <section
            id="panel-Debug"
            role="tabpanel"
            aria-labelledby="tab-Debug"
            hidden={tab() !== 'Debug'}
          >
            {group(
              'Diagnostic views',
              <>
                {select('View', 'blitView', BlitView)}
                {number(
                  'Depth layer',
                  'depthLayer',
                  0,
                  store.gBuffer.layers - 1,
                  1
                )}
                {check('Show instance BVH', 'debugBVH')}
                {check('Retained samples only', 'reprojection.debug')}
              </>,
              true,
              ['blitView', 'depthLayer', 'debugBVH', 'reprojection.debug']
            )}
            {group(
              'History buffers',
              <>
                {number('Depth layers', 'gBuffer.layers', 1, 4, 1)}
                <p class="hint">
                  Two GPU buffers alternate ownership. Capacity and depth layers
                  determine sample memory; large configurations may require
                  reduced resolution.
                </p>
              </>,
              false,
              ['gBuffer.layers']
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
