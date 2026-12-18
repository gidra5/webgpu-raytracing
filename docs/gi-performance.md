# GI accumulation performance

> See the [current renderer architecture](architecture.md) for active settings and frame order. This page includes earlier experiments and configuration names.

> Historical experiment. This implementation has been retired. For the current renderer see [Shared GI accumulation](gi-accumulation.md).

These are historical measurements of the pixel-scheduled renderer. For the current adaptive query budgets, occupied-sample allocation and dispatch-size comparisons, see [adaptive ray scheduling](ray-scheduling.md).

The target is roughly 1.5–2× continuous one-bounce tracing at matched resolution,
pixel probability, layers, retained capacity, and a one-observation update budget. The
earlier reference-room and Sponza runs reached that range with Keep-first. Source Bistro was closer
to the cost of an extra ordinary bounce. Continuous replacement additionally seeds
new paths and secondary records; it is more expensive. This is not a universal 2×
bound for arbitrary settings; canonical-node indexing adds work in the current implementation.

The historical measurements below precede the later fractional-radius,
destination-pixel ownership, layer-surface matching, and shared-node changes.
Their storage figures describe those earlier layouts.

## Shared diffuse nodes (2026-12-02)

Original-path GI now merges matching point references into one radiance estimate
and update counter. Observation IDs are removed from ordinary/GI storage.
Baseline records use 36 bytes, GI references 52; reservoir priorities add four
bytes and an open lens adds eight. Eight-byte visibility entries replace the
previous 16-byte identity-validated entries. Exact node lookup adds approximately
eight hash-table bytes per capacity slot. See [GI accumulation](gi-accumulation.md).

At 640×360, two layers, N=4, pinhole Keep-first history allocates 126.6 MiB
with GI off and 611.7 MiB with GI on and eight visibility neighbors, including
both ownership buffers. Those compare with 140.6 and 826.2 MiB in the preceding
column layout. Display and scene allocations are separate. These savings are
allocated capacity savings; merging references does not shrink buffers dynamically.

A moving-camera run at 640×360, two layers, N=4, radius 1, 32 warmup and
48 timed frames measured 18.7 ms for reference GI Keep-first versus 8.1 ms for
continuous one-bounce tracing; Sponza measured 110.0 versus 36.4 ms. Both runs
reported finite/nonnegative GI updates, preserved history revision, and no GPU
errors. Shared-node indexing/ownership/initialization adds metadata passes; this
change reduces storage and unifies learning rather than establishing a speedup.
The local report/captures are `.cache/shared-gi-motion*`. These timings precede
the subsequent empty-bucket reprojection retry and are not its performance measurement.

## Compact sample columns (2026-12-02)

The subsequent storage change splits ordinary history into keys, surface IDs,
packed three-float positions/radiance, and optional GI/lens columns. It removes
constant stored weights, packs surface side into the instance ID, derives debug
geometry on demand, and omits unused ordinary-path forward heads/links.
Positions and radiance remain full `f32`; birth and observation identity retain
their complete 32-bit ranges. See [sample history](sample-history.md).

The same moving-camera benchmark below was repeated with identical settings and
the same full scenes. At 640×360, two layers and N=4, measured history allocations
changed as follows (both ownership buffers included):

| Mode                              | Previous layout | Compact layout |
| --------------------------------- | --------------: | -------------: |
| GI off                            |       214.5 MiB |      140.6 MiB |
| GI on, eight visibility neighbors |       917.6 MiB |      826.2 MiB |

This is a 34.4% baseline history reduction. For 2560×1440, two layers and N=4,
baseline history scales from 3.35 GiB to 2.20 GiB. Frame images and scene resources
are separate categories.

Overall median frame times were essentially unchanged: reference Keep-first was
4.7 ms with GI off and 12.4 ms with GI on; Sponza was 25.0 ms and 66.9 ms.
The representative GI commit profile changed from 1.52 to 0.84 ms in the reference
room and from 1.47 to 0.96 ms in Sponza, but full-frame tracing still dominates.
These individual profiled frames are not a statistical stage-speedup estimate.

All six captured images matched the previous benchmark byte-for-byte. Both GI
runs reported zero invalid/negative updates and preserved history revision.
The local report/captures are `.cache/compact-history-motion*`; the comparison
uses `.cache/backward-gather-motion*`. Layout, full key ranges, HDR values, lens
coordinates, derived normal/current/previous-depth views, double-sided materials,
and transport resource switching are covered by the 101-test regression suite.

## Backward gathering during camera movement (2026-12-02)

The ordinary renderer now gathers nearby previous-frame samples from current
surface anchors instead of constructing forward lists and retracing visibility
for every retained candidate. Extra per-candidate visibility checks default off;
the current-surface anchor ray remains necessary. See [sample history](sample-history.md).

Measured on the available NVIDIA Ampere WebGPU adapter, Chrome 158, at 640×360,
two layers, N=4, full pixel probability, one bounce and sample per frame, and
scripted camera translation. Each variant used 32 warmup frames and 48 timed
frames. GI used a one-node update budget and the scene's coherent-sampling default.

| Mode                              | Reference median | Full Sponza median |
| --------------------------------- | ---------------: | -----------------: |
| GI off, continuous Replace-oldest |           8.3 ms |            36.1 ms |
| GI off, Keep-first                |           4.7 ms |            24.9 ms |
| GI on, Keep-first                 |          12.5 ms |            67.3 ms |

The profiled GI frames issued 841,399 and 1,282,924 closest-hit queries,
respectively. Both runs retained their history revision, created no pipelines
during timed frames, and reported zero invalid updates and negative records.
Captures were inspected for composition, materials, and missing-pixel artifacts;
Sponza remains noisy at this small retained capacity and short convergence time.
The local report and captures are `.cache/backward-gather-motion*`.
Older measurements below describe the previous forward-reprojection implementation.

Reproduce this run with `BENCH_MOTION=1`, `BENCH_VISIBILITY_CHECK=0`,
`BENCH_SEARCH_RADIUS=1`, `BENCH_WARMUP=32`, `BENCH_FRAMES=48`, and
`BENCH_VARIANTS=path-1,gi-1-keep,frozen-keep`, plus the dimensions below.

## Reproduce and inspect

```powershell
$env:BENCH_WIDTH='640'
$env:BENCH_HEIGHT='360'
$env:BENCH_WARMUP='24'
$env:BENCH_FRAMES='24'
$env:BENCH_OUTPUT='.cache/gi-performance.json'
npm run benchmark:gi -- reference sponza
```

The benchmark pins seed 20250802, full pixel coverage, Samples per frame 1,
two layers, N=4, walk length/reference budget 1, and eight visibility
neighbors. It compares continuous Replace-oldest path tracing at depths 1–3 with
GI at depth 1 under Keep-first and Replace-oldest. A separate frozen Keep-first
baseline makes its no-new-rays behavior explicit. Comparing GI updates only with
that frozen baseline would hide the cost of continued lighting observations.
Samples per frame is the allowed primary seed count per selected pixel/layer:
Keep-first GI stops admitting primaries when full and continues gathering at its
retained roots, whereas the continuous baseline keeps tracing fresh primary paths.

Unprofiled warm frames supply wall-time medians and queue-submission counts. A
separate frame records per-compute-pass GPU timestamps, so profiling does not add
query overhead to those medians. JSON includes all settings, GPU information,
loading time, geometry counts, tracked allocations, ray/cache counters, and a
finite linear-radiance check. Invalid/negative GI updates and unexpected history
resets fail the benchmark. GPU timestamps and wall time measure different
quantities; omitted presentation/copy time and CPU/GPU waits are not compute work.
`profilingComplete` reports query-capacity truncation.

Additional controls are `BENCH_CAPACITY`, `BENCH_LAYERS`, `BENCH_PROBABILITY`,
`BENCH_WALK`, `BENCH_MOTION=1`, and `BENCH_PROFILE`. `BENCH_VARIANTS` selects comma
separated variant names while retaining `path-1` first. `BENCH_REBUILD=1` explicitly
rebuilds acceleration before measuring, for investigating old prepared caches.
`BENCH_COHERENT=0` or `1` overrides the shared sampling preference.
`BENCH_CAPTURE=1` also saves the profiled frame as a PNG. The renderer starts
with independent directions and keeps all GI preferences across scene loads.
To reproduce older measurements on scenes above 100,000 instanced triangles,
set `BENCH_COHERENT=1` explicitly.
The profiler requires the optional WebGPU timestamp-query feature and reports
its absence explicitly. The application itself still works without timestamps.

## Recorded checkpoints

These measurements predate the removal of runtime texture/history caps and the
switch to source-sized texture arrays. Their JSON records describe the measured
settings and allocations. Re-run the benchmark for the current upload policy;
larger source textures change both image detail and memory/performance cost.

These observations use the validation machine described in [validation.md](validation.md).
They are short sequential runs, not guarantees for every GPU or scene. Capacities,
sampling probabilities, and observation budgets were not reduced to obtain them.

| Checkpoint                                      | Resolution | One-bounce tracing | GI, Keep-first | GI / tracing |
| ----------------------------------------------- | ---------- | ------------------ | -------------- | ------------ |
| Reference, before changes                       | 320×180    | 4.4 ms             | 38.4 ms        | 8.73×        |
| Reference, larger dispatches and queued batches | 320×180    | 4.6 ms             | 7.8 ms         | 1.70×        |
| Sponza, before acceleration changes             | 640×360    | 40.8 ms            | 124.3 ms       | 3.05×        |
| Sponza, SAH and packed geometry                 | 640×360    | 20.9 ms            | 52.0 ms        | 2.49×        |
| Reference, final independent rays               | 640×360    | 6.3 ms             | 9.4 ms         | 1.49×        |
| Sponza, final coherent rays                     | 640×360    | 21.3 ms            | 37.9 ms        | 1.78×        |
| Bistro exterior, bounded city batches           | 320×180    | 222.7 ms           | 561.4 ms       | 2.52×        |

The corresponding reports are `.cache/gi-performance-before.json`,
`gi-performance-queued.json`, `gi-performance-sponza.json`,
`gi-performance-sponza-packed.json`, `gi-performance-final-independent.json`,
`gi-performance-final-coherent.json`, and `gi-performance-bistro-grouped.json`.
Both GI and baseline acceleration improved, so compare each GI measurement with
the baseline from its own report.

The final 640×360 runs use 64 warmup and 64 timed frames. Coherent sampling costs
10.2 ms versus 6.4 ms in the room; disabling it reduces the room's structured noise
and also happens to be faster there. Sponza benefits from coherence: independent
directions cost 49.1 ms versus their matched 21.0 ms baseline. Review PNGs are saved
alongside both final reports. Coherence changes noise correlation, not the number
of lighting observations, BRDF PDFs, environment MIS, or per-point step schedule.

With continuous Replace-oldest retention and coherent directions, GI costs 12.4 ms
in the room (1.94× one bounce) and 59.3 ms in Sponza (2.78×). Their ordinary
two-bounce costs are 8.3 and 55.9 ms; three bounces cost 10.6 and 94.7 ms. Keep-first
GI still observes lighting every frame after filling its population.

Final scripted-motion checks use the scene defaults, 32 warmup and 48 timed
frames: room 13.8 → 18.0 ms (1.30×), Sponza 137.3 → 148.4 ms (1.08×), with zero
invalid or negative updates and unchanged history revisions
(`gi-performance-complete-motion.json`). Reprojection visibility checks dominate
both versions during motion. The room uses independent directions and Sponza
uses coherent directions.

At 640×360/two layers/N=4, tracked allocations are 230.5 → 933.7 MiB in the room
and 774.9 → 1478.1 MiB in Sponza. Bistro's 320×180/one-layer run uses
2731.8 → 2819.7 MiB. The preceding city-batching run loaded in 86.4 seconds,
including the legacy BVH upgrade (`gi-performance-bistro-final.json`).
The separate room/Sponza load times are 3.1–5.1 and 19.4–26.9 seconds. These count
renderer allocations rather than driver residency; GI's existing storage cost
remains even when one-point walks skip neighbor maintenance.

Bistro uses the full source profile (2,829,226 unique triangles, 1,591 instances),
one layer, eight warmup and twelve timed frames. It takes 572.9 ms at two ordinary
bounces, versus 561.4 ms for one-bounce progressive GI. The shared-pass change
reduces its GI root passes from 60 to 8 and commit passes from 60 to 2. GPU work in
the final root pass sequence still totals about 460 ms; remaining traversal and
uncached endpoint shading account for substantial cost. Its 2.52× one-bounce ratio
exceeds the desired 2× range even though it meets the extra-bounce comparison.

## Changes and remaining work

- Preparation initializes new secondary records directly, eliminating the separate
  N-slots-wide initialization pass. GI reconstruction happens in commit. Unchanged
  populations combine update and reconstruction in one scan.
- Ordinary scenes use larger tiles and 8×8 ray workgroups. Work-budget submissions
  remain ordered on the GPU without CPU waits between them. Large city jobs retain
  32-pixel tiles and a smaller 16,384-path-segment batch estimate, waiting once per
  batch rather than once per tile. Rich experimental transport keeps its prior
  city bound. These are workload heuristics, not execution-time guarantees.
- GI pipeline objects survive history ping-pong: only buffer bindings change.
  Cache keys include entry points and override constants. Warmed benchmark frames
  create zero compute pipelines.
- One-point walks skip visibility-neighbor copy/remapping. Returning to longer
  walks clears stale links and rediscovers them without resetting radiance.
- One-bounce gathers avoid backward path arrays. Longer walks allocate temporary
  arrays for their selected length rather than always allocating sixteen entries.
- Deterministic sun visibility is cached in existing state bits. Zero/constant
  emission avoids full surface reconstruction at cached endpoints. HDR importance
  sampling, MIS, and emissive sampling are retained.
- Traversal reuses ray reciprocals and box-entry distances, and stacks are sized
  from actual topology. GPU BVH nodes are 32 bytes instead of 48. Triangle records
  remain 96 bytes while caching their origin and eliminating the position buffer.
- Meshes use binned surface-area splits. Old caches remain validated/loadable and
  are rebuilt during loading. Re-preparing scenes tags and stores the new tree,
  avoiding that added startup work. Static geometry is not rebuilt each frame;
  animation refits the existing topology.
- Optional coherent sampling shares a uniform random translation of root BRDF and
  environment coordinates in moving 8×8 pixel tiles, with small per-pixel offsets.
  Independent directions remain available; primary tracing, physical seeding and
  fallback-depth estimates retain their original sampling.

Remaining full-coverage Sponza cost is concentrated in diffuse closest-hit and
visibility traversal. Continuous replacement additionally traces fresh primaries
and initializes admitted secondary nodes, while Keep-first continues refining its
existing population. Larger walks, deeper paths, more layers, and more observations
increase real ray work; their worst-case overhead is not bounded by the reference
room's ratio. Source cities remain expensive under software ray traversal even
when metadata and submission overhead are small.

Distributed diagnostic counters and a different HDR gather estimator were tested
and reverted: the former did not improve timings, and the latter saved too little
to justify changing variance around bright environment lights.
