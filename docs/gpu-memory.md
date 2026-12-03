# GPU selection, limits and allocation reporting

The renderer requests `powerPreference: 'high-performance'` and requests every
numeric limit advertised by the adapter, including its best alignment limits.
WebIDL properties live on the prototype, so the request enumerates them instead
of spreading the limits object. The previous application cap of approximately
2 GiB per buffer is removed. The browser's resulting device limits still apply.
Timestamp queries remain optional; requesting limits does not enable unrelated
features. Power preference is an adapter-selection hint, not a clock-speed
guarantee. See the [WebGPU adapter options and limits](https://gpuweb.github.io/gpuweb/#adapter-selection).

`textureMaxSize`, `textureBudgetMiB`, and `historyBudgetMiB` are retired. Old capture
settings containing them are accepted and those fields are discarded. There is
no replacement hidden byte budget. History is validated against the actual
texture-dimension, storage-binding and buffer limits before settings commit.

The **Memory** tab reports estimated live allocation payload for mesh and
instance data, acceleration structures, material/light buffers, material textures,
environment maps, sample history/GI, frame images, uniforms, and diagnostics or
readback buffers. Texture estimates include mipmaps, layers/depth and sample
count. Query entries count their logical 64-bit payload. The report is cached
until allocations, releases or categories change, rather than rescanning resources
on every frame. Coalesced allocation notifications refresh the panel between
frames too, including during loading, resize and disposal.

Individual allocations are listed by size with their share of the tracked total.
Expand buffers to inspect section offsets, record counts, record strides, field
sizes, and alignment padding. Geometry and history layouts are reflected from
the WGSL definitions used by the renderer, including the active history mode,
GI, reservoir, and lens options. Counts describe allocated capacity, not how many
records currently hold useful samples. Texture entries show dimensions, format,
mip levels, and sample count. The settings panel stays below viewport height and
scrolls its content while keeping the header and tabs visible.

Category bars show shares of the renderer's tracked total. Separate gauges compare
the largest buffer, largest storage buffer, 2D texture dimension and array-layer
count with the corresponding device limits. These limits are per resource; adding
them does not produce a total usable-memory budget. WebGPU exposes no total free
VRAM or residency measurement, so the total-available field explicitly says
**Not reported by WebGPU** and `memoryReport.totalAvailableBytes` is `null`.
Driver padding/overhead, canvas presentation and other browser or application
allocations are outside the report. [The supported-limits API](https://gpuweb.github.io/gpuweb/#limits)
defines what the browser exposes.

Material images retain prepared source detail up to the device's dimension limit.
They occupy power-of-two size buckets instead of expanding every image to the
largest scene texture. Buckets split at the real array-layer limit and the
smallest buckets merge upward only when necessary to fit sampled-texture binding
limits. A driver can still reject an individual large array; allocation failures
retry it in smaller chunks, keeping all source texels and the same total data.
The device's texture binding count bounds this retry. Materials encode array/layer addresses in their existing texture word;
sampling adjusts mip LOD for each array's resolution. Source images, UV transforms,
alpha cutouts, normal maps and texture color-space handling stay intact. Source
assets still have their offline preparation limits; this change does not restore
detail already discarded by preparation.

GPU allocation failures produce an actionable error and release the failed
scene's new resources while retaining the active renderer. Reduced preview,
resolution, retained sample count and depth layers remain useful workload controls.
Capture JSON includes `memory` and `requestedLimits`; benchmarks also include the
memory breakdown. These describe logical allocations, not physical VRAM residency.
