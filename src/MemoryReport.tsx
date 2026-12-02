import { For, Show } from 'solid-js';
import type { GPUMemoryReport } from './gpuMemory';

export function memorySize(bytes: number) {
  if (bytes >= 1024 ** 3) return (bytes / 1024 ** 3).toFixed(2) + ' GiB';
  if (bytes >= 1024 ** 2) return (bytes / 1024 ** 2).toFixed(1) + ' MiB';
  if (bytes >= 1024) return (bytes / 1024).toFixed(1) + ' KiB';
  return bytes + ' B';
}

export default function MemoryReport(props: {
  report: GPUMemoryReport | null;
}) {
  const usage = (label: string, used: number, limit: number, bytes = true) => (
    <div class="memory-row">
      <span>{label}</span>
      <span>
        {bytes ? memorySize(used) : used.toLocaleString()} /{' '}
        {bytes ? memorySize(limit) : limit.toLocaleString()}
      </span>
      <meter
        aria-label={label + ' usage'}
        min={0}
        max={Math.max(1, limit)}
        value={used}
      />
    </div>
  );
  return (
    <Show
      when={props.report}
      fallback={
        <p class="hint">
          Memory information is available after GPU initialization.
        </p>
      }
    >
      {(report) => (
        <>
          <dl>
            <dt>Tracked allocations</dt>
            <dd>{memorySize(report().totalBytes)}</dd>
            <dt>Total available GPU memory</dt>
            <dd>Not reported by WebGPU</dd>
            <dt>Power preference</dt>
            <dd>High performance</dd>
            <dt>Requested limits</dt>
            <dd>Adapter maximums</dd>
          </dl>
          <p class="hint">Resource breakdown — share of tracked allocations.</p>
          <For each={report().categories}>
            {(row) => (
              <div class="memory-row">
                <span>{row.label}</span>
                <span>
                  {memorySize(row.bytes)} ·{' '}
                  {(
                    (100 * row.bytes) /
                    Math.max(1, report().totalBytes)
                  ).toFixed(1)}
                  %
                </span>
                <meter
                  aria-label={row.label + ' share of tracked memory'}
                  min={0}
                  max={Math.max(1, report().totalBytes)}
                  value={row.bytes}
                />
              </div>
            )}
          </For>
          <p class="hint">
            Usage against device limits (each resource is checked separately).
          </p>
          {usage(
            'Largest buffer',
            report().largestBufferBytes,
            report().limits.maxBufferSize
          )}
          {usage(
            'Largest storage buffer',
            report().largestStorageBufferBytes,
            report().limits.maxStorageBufferBindingSize
          )}
          {usage(
            'Largest 2D texture dimension',
            report().largestTextureDimension,
            report().limits.maxTextureDimension2D,
            false
          )}
          {usage(
            'Most texture array layers',
            report().largestTextureLayers,
            report().limits.maxTextureArrayLayers,
            false
          )}
          <p class="hint">
            Estimated resource payload, including mipmaps. Driver overhead,
            residency, canvas presentation and other browser allocations are
            unavailable. The per-resource limits cannot be added into a total
            memory budget.
          </p>
        </>
      )}
    </Show>
  );
}
