import { createSignal, For, Show } from 'solid-js';
import type { AppState } from './store';
import { viewNames, planeNames } from './multiview/types';
import type { CacheSnapshot } from './multiview/inspection';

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
