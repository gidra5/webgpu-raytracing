import { createSignal, createEffect, For, Show, type JSX } from 'solid-js';
import { supportsSixViewRescue, type AppState } from './store';
import {
  CacheResolution,
  PlaneSelection,
  viewNames,
  planeNames,
  validateMultiview,
  type MultiviewSettings,
} from './multiview/types';
import type { CacheSnapshot } from './multiview/cache';
const clone = <T,>(v: T): T => JSON.parse(JSON.stringify(v));

/** Layout edits stay local until Apply; disclosure elements remain mounted. */
export function MultiviewSettingsPanel(props: {
  state: AppState;
  defaults: () => MultiviewSettings;
}) {
  const native = () => supportsSixViewRescue(props.state.store);
  const [draft, setDraft] = createSignal(clone(props.state.store.multiview));
  const [error, setError] = createSignal('');
  let previous = clone(props.state.store.multiview);
  const layoutOnly = (settings: MultiviewSettings) => {
    const {
      linearRange: _linear,
      reprojectionCapacityScale: _grace,
      ...layout
    } = settings;
    return JSON.stringify(layout);
  };
  createEffect(() => {
    const next = clone(props.state.store.multiview);
    if (layoutOnly(next) === layoutOnly(previous)) {
      // Shared reprojection controls are immediate; keep unapplied view edits.
      setDraft((current) => ({
        ...current,
        linearRange: next.linearRange,
        reprojectionCapacityScale: next.reprojectionCapacityScale,
      }));
    } else setDraft(next);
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
      if (
        props.state.runtime.error.startsWith(
          'Multiview layout could not be applied'
        )
      )
        props.state.setRuntime('error', '');
      props.state.setSettings({ multiview: next });
      setError('');
    } catch (e) {
      setError(String(e));
    }
  };
  return (
    <details class="settings-group">
      <summary>Multiview cache</summary>
      <div class="group-body">
        <Show when={!native()}>
          {field(
            'Enable six-view cache',
            <input
              type="checkbox"
              checked={draft().enabled}
              onChange={(e) =>
                edit((s) => (s.enabled = e.currentTarget.checked))
              }
            />
          )}
        </Show>
        <p class="hint">
          Only viewport rays and GI walks trace lighting. Other views retain
          observations outside the viewport. Empty pixels refill at the selected
          rendering probability.
        </p>
        <Show when={!native()}>
          {field(
            'Plane selection',
            <select
              value={draft().selection}
              onChange={(e) =>
                edit((s) => (s.selection = +e.currentTarget.value))
              }
            >
              <option value={PlaneSelection.TransformedCell}>
                Transformed cell metric
              </option>
              <option value={PlaneSelection.WorldRay}>
                World-ray alignment
              </option>
            </select>
          )}
        </Show>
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
        <Show when={!native() && draft().selection === PlaneSelection.WorldRay}>
          {numeric(
            'World alignment p',
            () => draft().worldThreshold,
            (n) => edit((s) => (s.worldThreshold = n)),
            0,
            1,
            0.01
          )}
        </Show>
        <Show
          when={
            !native() && draft().selection === PlaneSelection.TransformedCell
          }
        >
          {numeric(
            'Cell alignment τ',
            () => draft().cellThreshold,
            (n) => edit((s) => (s.cellThreshold = n)),
            0,
            1,
            0.01
          )}
        </Show>
        <Show when={native()}>
          <p class="hint">
            GPU rescue views share the primary own/neighbor/grace quotas and
            owner ranking. Enable Secondary views under Reprojection. Each
            additional view has a base grid and one peel count. Secondary rescue
            planes independently adds its four auxiliary planes. Per-plane
            settings and deep-layer scaling are inactive on this path.
          </p>
        </Show>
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
                    when={!native() || i() > 0}
                    fallback={
                      <p class="hint">
                        Forward uses the current viewport resolution, camera-ray
                        peels, secondary depth resolution, and
                        own/neighbor/grace settings under Reprojection.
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
                    <Show when={!native()}>
                      {numeric(
                        'Samples per cell (0 = base N)',
                        () => v().capacity,
                        (n) => change((v) => (v.capacity = n)),
                        0,
                        64
                      )}
                      {field(
                        'Deep resolution factor',
                        <select
                          value={v().resolutionScale}
                          onChange={(e) =>
                            change(
                              (v) =>
                                (v.resolutionScale = +e.currentTarget.value)
                            )
                          }
                        >
                          <For each={[1, 0.5, 0.25, 0.125, 0.0625]}>
                            {(n) => <option value={n}>{n}</option>}
                          </For>
                        </select>
                      )}
                      {numeric(
                        'Deep capacity factor',
                        () => v().capacityScale,
                        (n) => change((v) => (v.capacityScale = n)),
                        0,
                        1,
                        0.05
                      )}
                      {numeric(
                        'Deep occupancy reservation factor',
                        () => v().occupancyScale,
                        (n) => change((v) => (v.occupancyScale = n)),
                        0,
                        1,
                        0.05
                      )}
                      <p class="hint">
                        Factors apply once per layer. Occupancy reserves space
                        and grows automatically.
                      </p>
                    </Show>
                    <Show
                      when={!native()}
                      fallback={numeric(
                        'Layers per view',
                        () => Math.max(...v().planes.map((p) => p.layers)),
                        (n) =>
                          change((v) =>
                            v.planes.forEach((p) => (p.layers = n))
                          ),
                        1,
                        16
                      )}
                    >
                      <For each={planeNames}>
                        {(name, j) => (
                          <div class="cache-plane-row">
                            <label>
                              <input
                                type="checkbox"
                                checked={v().planes[j()].enabled}
                                onChange={(e) =>
                                  change(
                                    (v) =>
                                      (v.planes[j()].enabled =
                                        e.currentTarget.checked)
                                  )
                                }
                              />
                              {name}
                            </label>
                            {numeric(
                              'Cache layers',
                              () => v().planes[j()].layers,
                              (n) => change((v) => (v.planes[j()].layers = n)),
                              1,
                              16
                            )}
                          </div>
                        )}
                      </For>{' '}
                    </Show>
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
        <Show when={!props.state.runtime.multiview.active}>
          <p class="hint">
            {props.state.runtime.multiview.reason ||
              'Cache activates after the next diffuse frame.'}
          </p>
        </Show>
        <p class="hint">
          {props.state.runtime.multiview.retained} retained /{' '}
          {props.state.runtime.multiview.allocatedSamples} allocated sample
          slots · {(props.state.runtime.multiview.bytes / 1048576).toFixed(1)}{' '}
          MiB · capacity drops {props.state.runtime.multiview.capacityDropped} ·
          separation drops {props.state.runtime.multiview.separationDropped} ·
          outside volume {props.state.runtime.multiview.outside} · invalid{' '}
          {props.state.runtime.multiview.invalid}
        </p>
        <p class="hint">
          Geometry update {props.state.runtime.multiview.geometryMs.toFixed(1)}{' '}
          ms · sparse migration{' '}
          {props.state.runtime.multiview.migrationMs.toFixed(1)} ms
        </p>
        <Show
          when={props.state.store.debugCacheStatistics}
          fallback={
            <p class="hint">
              Enable Detailed cache statistics in Debug for per-layer occupancy
              and memory. Collecting them adds CPU work.
            </p>
          }
        >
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
      </div>
    </details>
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
