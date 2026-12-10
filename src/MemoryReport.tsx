import { For, Show } from 'solid-js';
import {
  memoryCategories,
  type GPUMemoryReport,
  type MemoryLayout,
} from './gpuMemory';

export function memorySize(bytes: number) {
  if (bytes >= 1024 ** 3) return (bytes / 1024 ** 3).toFixed(2) + ' GiB';
  if (bytes >= 1024 ** 2) return (bytes / 1024 ** 2).toFixed(1) + ' MiB';
  if (bytes >= 1024) return (bytes / 1024).toFixed(1) + ' KiB';
  return bytes + ' B';
}

const share = (bytes: number, total: number) =>
  ((100 * bytes) / Math.max(1, total)).toFixed(1) + '%';

function LayoutFields(props: { fields: MemoryLayout[]; bytes: number }) {
  return (
    <For each={props.fields}>
      {(field) => (
        <div class="memory-layout">
          <p>
            <strong>{field.name}</strong>
            {field.type ? ` · ${field.type}` : ''} · {memorySize(field.bytes)} ·{' '}
            {share(field.bytes, props.bytes)}
          </p>
          <p class="hint">
            Offset {field.offset.toLocaleString()} B
            {field.count !== undefined
              ? ` · ${field.count.toLocaleString()} records × ${field.stride} B`
              : ''}
          </p>
          <Show when={field.fields?.length}>
            <details>
              <summary>
                {field.count !== undefined ? 'Record structure' : 'Fields'}
              </summary>
              <p class="hint">
                Offsets are relative to this record. Percentages are shares of
                its {field.stride ?? field.bytes} B stride.
              </p>
              <LayoutFields
                fields={field.fields!}
                bytes={field.stride ?? field.bytes}
              />
            </details>
          </Show>
        </div>
      )}
    </For>
  );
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
          <h3>Allocations by size</h3>
          <p class="hint">
            Shares are of tracked GPU memory. Expand a resource for its layout.
            Record counts show allocated capacity. Growing a buffer temporarily
            requires both its current and replacement allocations.
          </p>
          <For each={report().resources}>
            {(resource) => (
              <details class="memory-allocation">
                <summary>
                  {resource.label} · {memorySize(resource.bytes)} ·{' '}
                  {share(resource.bytes, report().totalBytes)}
                </summary>
                <div class="group-body">
                  <p class="hint">
                    {resource.kind} · {memoryCategories[resource.category]}
                  </p>
                  <p class="hint">{resource.description}</p>
                  <Show
                    when={resource.layout?.length}
                    fallback={
                      <p class="hint">
                        {resource.kind === 'Buffer'
                          ? 'Record layout is unavailable for this buffer.'
                          : 'Logical payload, including all layers, mip levels and samples.'}
                      </p>
                    }
                  >
                    <p class="hint">
                      Buffer sections: byte offsets from the start; percentages
                      of this allocation.
                    </p>
                    <LayoutFields
                      fields={resource.layout!}
                      bytes={resource.bytes}
                    />
                    <Show
                      when={
                        resource.bytes >
                        resource.layout!.reduce(
                          (end, field) =>
                            Math.max(end, field.offset + field.bytes),
                          0
                        )
                      }
                    >
                      <p class="hint">
                        Unused allocation / trailing padding:{' '}
                        {memorySize(
                          resource.bytes -
                            resource.layout!.reduce(
                              (end, field) =>
                                Math.max(end, field.offset + field.bytes),
                              0
                            )
                        )}
                      </p>
                    </Show>
                  </Show>
                </div>
              </details>
            )}
          </For>
          <h3>Device limits</h3>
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
