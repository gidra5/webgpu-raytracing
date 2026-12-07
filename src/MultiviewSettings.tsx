import { createSignal, createEffect, For, Show, type JSX } from 'solid-js';
import { supportsSixViewRescue, type AppState } from './store';
import {
  CacheResolution,
  viewNames,
  planeNames,
  validateMultiview,
  type MultiviewSettings,
} from './multiview/types';
import type { CacheSnapshot } from './multiview/inspection';
const clone = <T,>(v: T): T => JSON.parse(JSON.stringify(v));
/** Layout edits are staged until Apply. Shared retention controls stay immediate. */
export function SecondaryViewSettingsPanel(props: {
  state: AppState;
  defaults: () => MultiviewSettings;
}) {
  const [draft, setDraft] = createSignal(clone(props.state.store.multiview));
  const [error, setError] = createSignal('');
  let previous = clone(props.state.store.multiview);
  const layoutOnly = (s: MultiviewSettings) => {
    const {
      linearRange: _linear,
      reprojectionCapacityScale: _grace,
      ...layout
    } = s;
    return JSON.stringify(layout);
  };
  createEffect(() => {
    const next = clone(props.state.store.multiview);
    if (layoutOnly(next) === layoutOnly(previous))
      setDraft((current) => ({
        ...current,
        linearRange: next.linearRange,
        reprojectionCapacityScale: next.reprojectionCapacityScale,
      }));
    else setDraft(next);
    previous = next;
  });
  const edit = (change: (s: MultiviewSettings) => void) => {
    const next = clone(draft());
    change(next);
    setDraft(next);
    setError('');
  };
  const field = (label: string, input: JSX.Element) => (
    <label class="field">
      <span>{label}</span>
      {input}
    </label>
  );
  const numeric = (
    label: string,
    value: () => number,
    set: (n: number) => void,
    min: number,
    max: number,
    step: number | string = 1
  ) =>
    field(
      label,
      <input
        type="number"
        value={value()}
        min={min}
        max={max}
        step={step}
        onChange={(e) => {
          if (e.currentTarget.validity.valid)
            set(e.currentTarget.valueAsNumber);
          else {
            e.currentTarget.reportValidity();
            e.currentTarget.value = String(value());
            setError('Invalid ' + label);
          }
        }}
      />
    );
  const apply = () => {
    try {
      const next = {
        ...clone(draft()),
        linearRange: props.state.store.multiview.linearRange,
        reprojectionCapacityScale:
          props.state.store.multiview.reprojectionCapacityScale,
      };
      validateMultiview(next);
      props.state.setSettings({ multiview: next });
      setError('');
    } catch (e) {
      setError(String(e));
    }
  };
  return (
    <details class="settings-group">
      <summary>Secondary view layout</summary>
      <div class="group-body">
        <p class="hint">
          Enable Secondary views above. Raster passes provide geometry; camera
          paths and enabled GI updates provide lighting. Secondary rescue planes
          independently add four auxiliary planes per view.
        </p>
        {numeric(
          'Depth axis D',
          () => draft().depthResolution,
          (n) => edit((s) => (s.depthResolution = n)),
          1,
          16384
        )}
        {field(
          'Limit D to viewport dimensions',
          <input
            type="checkbox"
            checked={draft().limitDepthResolution}
            onChange={(e) =>
              edit((s) => (s.limitDepthResolution = e.currentTarget.checked))
            }
          />
        )}
        <p class="hint">
          All views share the own, neighbor and grace quotas under Reprojection.
          Each additional view uses a base grid and one layer count for every
          enabled plane.
        </p>
        <For each={viewNames}>
          {(name, i) => {
            const v = () => draft().views[i()];
            const change = (
              fn: (v: MultiviewSettings['views'][number]) => void
            ) => edit((s) => fn(s.views[i()]));
            return (
              <details open={i() === 0}>
                <summary>{name}</summary>
                <div class="group-body">
                  <Show
                    when={i() > 0}
                    fallback={
                      <p class="hint">
                        Forward uses the viewport resolution, camera-ray peels,
                        secondary depth resolution and retention quotas under
                        Reprojection.
                      </p>
                    }
                  >
                    {field(
                      'Enabled',
                      <input
                        type="checkbox"
                        checked={v().enabled}
                        onChange={(e) =>
                          change((v) => (v.enabled = e.currentTarget.checked))
                        }
                      />
                    )}
                    {field(
                      'Axis resolution',
                      <select
                        value={v().resolutionMode}
                        onChange={(e) =>
                          change(
                            (v) => (v.resolutionMode = +e.currentTarget.value)
                          )
                        }
                      >
                        <option value={CacheResolution.Relative}>
                          Relative to primary axes
                        </option>
                        <option value={CacheResolution.Absolute}>
                          Absolute cells
                        </option>
                      </select>
                    )}
                    <For
                      each={
                        i() < 2
                          ? (['u', 'v', 'w'] as const)
                          : (['u', 'w'] as const)
                      }
                    >
                      {(axis) =>
                        numeric(
                          i() >= 2 && axis === 'u'
                            ? 'Nu = Nv (square XY)'
                            : 'N' + axis,
                          () => v().resolution[axis],
                          (n) =>
                            change((v) => {
                              v.resolution[axis] = n;
                              if (i() >= 2 && axis === 'u') v.resolution.v = n;
                            }),
                          v().resolutionMode === CacheResolution.Absolute
                            ? 1
                            : 1 / 16384,
                          16384,
                          v().resolutionMode === CacheResolution.Absolute
                            ? 1
                            : 'any'
                        )
                      }
                    </For>
                    <p class="hint">
                      Side U/V factors use the shorter viewport dimension. W
                      factors use D. Back factors use the primary axes.
                    </p>
                    {numeric(
                      'Layers per view',
                      () => v().layers,
                      (n) => change((v) => (v.layers = n)),
                      1,
                      16
                    )}
                  </Show>
                </div>
              </details>
            );
          }}
        </For>
        <div class="settings-actions">
          <button type="button" onClick={apply}>
            Apply cache layout
          </button>
          <button
            type="button"
            onClick={() => setDraft(clone(props.defaults()))}
          >
            Reset draft
          </button>
          <button
            type="button"
            onClick={() => setDraft(clone(props.state.store.multiview))}
          >
            Discard draft
          </button>
        </div>
        <Show when={error()}>
          <p role="alert">{error()}</p>
        </Show>
        <Show when={!props.state.store.reprojection.secondaryViews}>
          <p class="hint">Secondary views are disabled under Reprojection.</p>
        </Show>
        <Show when={!supportsSixViewRescue(props.state.store)}>
          <p class="hint">
            Secondary views require diffuse perspective rendering without sample
            transport or lens blur.
          </p>
        </Show>
        <p class="hint">
          Refresh the Debug cache preview to inspect retained samples and
          per-layer occupancy. GPU allocations are shown in Memory.
        </p>
      </div>
    </details>
  );
}
export function CacheLayerStatistics(props: { state: AppState }) {
  return (
    <Show when={props.state.store.debugCacheStatistics}>
      <details>
        <summary>Occupancy and memory by layer</summary>
        <div class="group-body">
          <For each={props.state.runtime.multiview.layers}>
            {(d) => (
              <p class="hint">
                {viewNames[d.view]} / {planeNames[d.plane]} / {d.layer}:{' '}
                {d.width}×{d.height} ·{' '}
                {((100 * d.geometry) / (d.width * d.height)).toFixed(1)}%
                occupied · {d.samples} samples · {d.capacity}/cell ·{' '}
                {(d.bytes / 1048576).toFixed(2)} MiB
              </p>
            )}
          </For>
        </div>
      </details>
    </Show>
  );
}
export function MultiviewPreview(props: {
  snapshot?: () => Promise<CacheSnapshot | undefined>;
}) {
  const [view, setView] = createSignal(0),
    [plane, setPlane] = createSignal(0),
    [layer, setLayer] = createSignal(0),
    [mode, setMode] = createSignal('radiance'),
    [message, setMessage] = createSignal('Refresh to inspect a cache plane.');
  let canvas!: HTMLCanvasElement;
  const draw = async () => {
    const s = await props.snapshot?.();
    const d = s?.layout.layers.find(
      (d) => d.view === view() && d.plane === plane() && d.layer === layer()
    );
    if (!s || !d) {
      setMessage('Selected cache plane is unavailable.');
      return;
    }
    canvas.width = d.width;
    canvas.height = d.height;
    const ctx = canvas.getContext('2d')!;
    const image = ctx.createImageData(d.width, d.height);
    let occupied = 0,
      retained = 0;
    for (const f of s.fragments) {
      if (f.dataset !== d.index) continue;
      occupied++;
      retained += f.samples.length;
      const at = (f.x + f.y * d.width) * 4;
      let color = [0.08, 0.08, 0.08];
      if (mode() === 'depth')
        color = Array(3).fill(
          Math.min(
            1,
            f.min /
              (d.plane === 0
                ? 1
                : s.layout.views[d.view][d.plane < 3 ? 'halfV' : 'halfU'])
          )
        );
      else if (f.samples.length) {
        color = [0, 0, 0];
        for (const i of f.samples)
          for (let c = 0; c < 3; c++)
            color[c] +=
              Math.max(0, s.records[i].radiance[c]) / f.samples.length;
        color = color.map((v) => Math.pow(v / (1 + v), 1 / 2.2));
      }
      image.data.set([...color.map((c) => Math.round(255 * c)), 255], at);
    }
    ctx.putImageData(image, 0, 0);
    setMessage(
      `${d.width} × ${d.height} · ${occupied} geometry cells · ${retained} retained · ${d.capacity} samples/cell · ${((occupied / (d.width * d.height)) * 100).toFixed(1)}% occupancy`
    );
  };
  return (
    <details class="settings-group">
      <summary>Multiview cache preview</summary>
      <div class="group-body">
        <label>
          View
          <select
            value={view()}
            onChange={(e) => setView(+e.currentTarget.value)}
          >
            <For each={viewNames}>
              {(n, i) => <option value={i()}>{n}</option>}
            </For>
          </select>
        </label>
        <label>
          Plane
          <select
            value={plane()}
            onChange={(e) => setPlane(+e.currentTarget.value)}
          >
            <For each={planeNames}>
              {(n, i) => <option value={i()}>{n}</option>}
            </For>
          </select>
        </label>
        <label>
          Layer
          <input
            type="number"
            min="0"
            max="15"
            value={layer()}
            onChange={(e) => {
              if (e.currentTarget.validity.valid)
                setLayer(e.currentTarget.valueAsNumber);
            }}
          />
        </label>
        <label>
          Preview
          <select
            value={mode()}
            onChange={(e) => setMode(e.currentTarget.value)}
          >
            <option value="radiance">Retained radiance</option>
            <option value="depth">Fragment depth</option>
          </select>
        </label>
        <button
          type="button"
          onClick={() => void draw().catch((e) => setMessage(String(e)))}
        >
          Refresh preview
        </button>
        <p class="hint">{message()}</p>
        <canvas
          class="cache-preview"
          ref={canvas}
          aria-label="Selected cache plane preview"
        />
      </div>
    </details>
  );
}
