# Renderer issues and implementation register

This is the canonical fix backlog. Evidence is in [profiling](profiling.md),
[validation](validation.md), and reproducible `.cache` artifacts. Historical
measurements are not claims about the latest implementation. Research notes are
inputs to triage, not automatically approved features.

Status: **confirmed**, **reported**, **investigating**, **implemented** (awaiting
acceptance), **closed**, or **deferred**. A report is not closed merely because a
different fixture passes. Each implementation entry records its validation.

| ID  | Priority | Status        | Problem / evidence                                                                               | Fix and acceptance                                                                                                                                                                          | Depends on  |
| --- | -------- | ------------- | ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------- |
| R01 | P0       | implemented   | A forced zero-angle rebuild previously lost 19/24,332 records, including 18 separation failures. | Canonical triangle clipping, stable interval ordering, independent geometry discoveries and key-based preferred planes preserve the zero-motion replay. Moving acceptance remains separate. | baseline    |
| R02 | P0       | investigating | Unbounded capacity still loses 575 records over the original eight-step turn.                    | Canonical triangle geometry, clipped footprints, deterministic separation and explicit rejected-alternative diagnostics; never merge distinct surfaces' colors.                             | R01         |
| R03 | P0       | confirmed     | CPU snapshots, sorting, packing and observation merging dominate frames.                         | GPU-resident pools and incremental migration/admission; no per-record CPU work in ordinary frames.                                                                                          | R01,R02     |
| R04 | P1       | confirmed     | Geometry and observation count/payload readbacks stall ordinary frames.                          | GPU worklists and indirect dispatch; asynchronous growth feedback, inspection readbacks only on demand.                                                                                     | R03         |
| R05 | P1       | confirmed     | Coarse cells concentrate samples; finite capacity causes irreversible loss.                      | Stable assignments and bounded grace with replacement but no fresh growth above N; report genuine representation limits separately.                                                         | R01,R02     |
| R06 | P1       | confirmed     | Compact indices require GI neighbor remapping.                                                   | Authoritative position/instance/triangle/side keys with verified disposable hints; preserve GI equations and counters.                                                                      | R03         |
| R07 | P1       | confirmed     | Geometry discovery repeats earlier peels and remains expensive at zero lighting probability.     | Batch jobs, remove duplicate traversal where valid, distinguish geometry/visibility from lighting rays.                                                                                     | R03         |
| R08 | P1       | investigating | Performance scales poorly with occupancy, N and walk length; probability scaling is unclear.     | Measure fixed cost and actual lighting work separately; remove unnecessary scans, allocations and empty dispatches.                                                                         | R03,R04,R07 |
| R09 | P0       | reported      | Source Bistro/Emerald loads may crash a page/device.                                             | Supervised preview then source reproduction; peak allocation preflight, staged uploads and previous-scene recovery. Stop source retries on device loss.                                     | baseline    |
| R10 | P1       | reported      | Parsing/preparation on the main thread blocks scene-loading UI.                                  | Worker preparation with transferable arrays, cancellation and stale-load protection; stage GPU uploads.                                                                                     | R09         |
| R11 | P1       | reported      | GI energy/propagation and occasional dead pixels need current reproductions.                     | Analytic fixtures and high-sample reference comparisons; audit initialization, field lookup, provenance and finite values.                                                                  | R02,R03,R06 |
| R12 | P1       | reported      | Layer contamination, false reprojection matches and temporal artifacts.                          | Extend current guards across multiview, camera models, lenses and reconstruction; preserve exact pixel ownership.                                                                           | R01,R02     |
| R13 | P2       | reported      | Jitter/antialiasing and temporal-filter behavior are unclear.                                    | Verify film locations and retained coverage independently of EMA/hole filling before changing filters.                                                                                      | R12         |
| R14 | P1       | confirmed     | Incomplete timers, last-rebuild counters and unmatched historical captures obscure causes.       | Matched baselines, complete rejection/ray accounting and separate raw/display quality measurements.                                                                                         | baseline    |
| R15 | P2       | confirmed     | Cache ownership and competing execution paths complicate maintenance.                            | Clear internal interfaces; move the CPU oracle to test support only after GPU parity.                                                                                                       | R03–R14     |

## Already implemented; preserve regression coverage

- Detailed cache statistics are opt-in; cheap status remains available.
- Grace defaults to 2N, accepts 1–64, and lets replacement policies refresh
  overfull cells without growing them.
- Resolved descriptors are reused; geometry discovery no longer performs a
  destructive pre-geometry sample rebuild/upload.
- Exact finite-point visibility is classified once and reused by gather/compose.
- Original single-view gathering rejects other output pixels before normal work.
- Sparse index allocations have growth headroom without exponential reallocation.
- High-performance adapter/highest exposed limits and truthful memory reporting
  are retained. Native f32 replaces the removed depth-bin/double-precision paths.

## Implementation sequence and contracts

1. Capture the current worktree baseline; diagnose rejected records; stabilize
   geometry, clipping, ordering and existing assignments (R01,R02,R05,R14).
2. Move allocation, indexing, retention, migration and field lookup onto the GPU
   (R03,R04,R06). Keep the six-view explicit geometry/depth-map model.
3. Batch GPU jobs and finish performance work (R07,R08). Keep the original
   single-view route available as a control.
4. Fix confirmed city loading/response failures, then current GI and temporal
   reproductions; simplify superseded code (R09–R13,R15).

GPU updates read an immutable previous population and publish a new index only
after successful processing. Allocation failure retains the previous usable
cache. Fresh visible observations can render even when retention rejects them.
No implicit lighting for skipped pixels, world-space radiance overflow archive,
new estimator, or Three.js dependency is introduced.

### Performance acceptance

Reference room, 160×90, FAST, fixed seed, N=1, grace=2, camera peels=2, path
bounces=2, GI off, rendering probability=0.25, EMA/hole filling on, bloom/motion
blur off. Forward view plus five planes must complete at **≤55 ms median** both
stationary and moving. Use 30 warmups and 128 measured frames, three fresh-browser
runs, and a repeated 0–0.08-radian yaw loop. Report each median/p95, initial work,
GPU passes, CPU maintenance and allocations. Cache CPU maintenance must be
≤2 ms median on ordinary non-growing frames, with zero routine payload readbacks.
Do not lower work budgets, weaken visibility or fabricate coverage to pass.

### Validation gates

- Stable zero-motion/repeated rebuilds, shuffled worklists, thin walls, grazing
  triangles, cutouts, sidedness, mixed resolutions, all retention policies.
- CPU/GPU parity, position-key collisions, shared counters and duplicate refs.
- Turns/translation/seams, different update counts at the same final pose,
  projection/lens coverage, exact destination ownership and probability zero.
- Pool growth/failure, Apply, resize, scene replacement, cancellation and disposal.
- Probability/N/layer/walk sweeps with ray accounting; raw and displayed images
  compared separately against fixed references.
- Focused checks per change; complete regression, formatting, type check and build
  before completion. Record evidence below each issue as it changes status.

## Deferred research and features

Native desktop/hardware RT, Three.js migration, wavefront rendering, sample/path
transport, motion-aware history, anisotropic reconstruction, new optical effects,
general directional-radiance GI and new sampling-budget controls remain separate
research/features. Existing assessments and experiments are preserved.

## Work log

- Implementation started from the existing uncommitted renderer/profiling work;
  unrelated `research/notes.md` edits are preserved.
- R01/R02: triangle geometry now comes from the uploaded mesh/instance data.
  Footprints clip the actual triangle against the cell, view and half-domain;
  they no longer extend the triangle's plane over empty parts of a cell.
  Geometry discoveries persist independently of the lighting retention policy.
  Compatible previous plane assignments are found by sample/surface key rather
  than by input-array order. Fragment ordering uses clipped interval bounds.
- R01 validation: the room zero-motion replay preserved **24,281/24,281** records
  (`.cache/renderer-issues/batched-geometry/results.json`). Unit fixtures cover
  sloping triangle clipping, repeated shuffled rebuilds, all three retention
  policies and unchanged shared GI counters. This does not close R02's moving
  separation problem or claim that finite capacity can preserve every sample.
- R02 follow-up: geometry anchors now distinguish their entire layer-cell path.
  Rounded grids need not nest: a 9-wide layer and its 5-wide child can split one
  parent cell. Interval memoization is shared, but all distinct anchors survive
  deferral. The failing two-surface fixture now retains both valid deep cells.
  The subsequent room control retained **24,283/24,283**, with no rejections
  (`.cache/renderer-issues/final-zero-motion/results.json`).
- R07: geometry jobs cover a flattened domain in bounded batches. Identical
  view/plane/grid rays share their depth-peel traversal; different grids keep
  their own rays. Queue order replaces intermediate completion waits. Batches
  are submitted in bounded groups. These are geometry-only jobs.
- R04 partial: diagnostic staging allocations are reused. With zero rendering
  probability and GI off, export dispatch and observation readback are skipped.
  Moving geometry and fresh-observation payloads still use the CPU path; this
  issue remains open until the resident GPU cache replaces that path.
- R08 partial: ordinary observations are exported by `mvFresh` only. The later
  viewport export is needed for GI updates and no longer duplicates ordinary
  observations or weights one repeated estimate twice during seed averaging.
- R09/R10 partial: superseded loads and fetches support cancellation; stale
  results cannot replace a newer scene. The old scene remains until the new
  pipeline and environment are ready. Lost devices are rejected before uploads
  and do not trigger a fallback load. Storage-buffer limits are checked before
  large packing allocations. Packing and mapped uploads yield between bounded
  chunks. Worker parsing and the source-city reproductions remain outstanding.
- R14: `npm run benchmark:renderer` implements three fresh-browser runs with
  30 warmups per stationary/moving phase, 128 completed frames, fixed settings,
  a repeated 0–0.08-radian yaw loop, separate GPU/CPU profiles, median/p95 and
  failing acceptance gates. A source fingerprint rejects runs changed midway.
- Preliminary measurements while developing triangle clipping were **811 ms
  stationary / 1,340 ms moving**, versus **7.67 / 2.75 ms** of profiled GPU
  passes. These are intermediate CPU-oracle measurements, not final acceptance
  results. Later code changes invalidated the unfinished three-run comparison;
  its partial artifacts remain in `.cache/renderer-acceptance`.
- R03/R06: the runtime is still the CPU-controlled cache. Resident GPU frame-loop
  integration, sparse index publication and authoritative GI neighbor keys remain
  unfinished. The CPU oracle has not been moved to test support.
- R03 prerequisites now implemented and GPU-tested: `gpuSlotPool` leases stable
  slots, reuses freed slots and supports rollback and bounded paged growth;
  `gpuWorklist` forms GPU count/scan/scatter ranges; `gpuOrder` builds stable
  lexicographic ranks and inverse ranks; `gpuSelection` selects bounded ranks
  independently of arrival order without reserving buckets × N payload slots.
  Their counts stay on the GPU, overflow is explicit, and inspection readbacks
  occur only in tests. These primitives are not yet connected to the production
  multiview controller. GPU triangle clipping also agrees with the CPU oracle
  across 600 cases covering every view/plane and unequal grid resolutions.
- R03 integration progress: GPU geometry discoveries and separated fragment maps
  now run together in a mixed-resolution fixture. The discovery registry retains
  known geometry after lighting records disappear. The new GPU population stage
  matches the CPU retention oracle for all three policies, inherited grace,
  replacement without fresh growth above N, and duplicate-reference radiance
  merging, while leaving the previous sample bank immutable. A scratch-size bug
  when cell count exceeded candidate count was fixed. Three focused GPU tests,
  type checking and production build pass. These stages are still standalone;
  this is not evidence of a live-renderer speedup or completed GPU reprojection.
- Validation: the full suite passed **177 tests in 47 files** before the later
  primitive additions and mixed-grid follow-up. Focused reruns cover the later
  changes. Type checking, the production build and repository formatting pass.
- R09 reproduction: supervised 160×90 checks passed for preview and full Bistro
  exterior, Emerald day and Emerald dusk, with no page/device loss. Full loads
  took 85.6 / 103.6 / 103.5 seconds and retained 5,346.7 / 6,873.5 / 6,911.1 MiB
  of logical GPU allocations. These are isolated loads, not evidence that two
  full city scenes can coexist, or that desktop-size histories fit. Source
  textures reached 2048 pixels; full instances represented 2.83 / 10.0 / 10.0
  million triangles. Artifacts: `.cache/city-validation/results.json`.
- R02 focused follow-up: ordinary primary history now has opt-in XZ±/YZ± rescue
  stores under Render → Reprojection. Auxiliary geometry uses native raster
  passes with depth/normal/triangle/instance outputs and approximate normal-based
  separation. Primary peels and backward gathering remain; only displaced finite
  observations migrate into auxiliary stores. GPU worklists support recovery,
  alternative-plane capacity retry and exact-pixel presentation without ordinary
  payload readbacks. This supports diffuse perspective, no GI or lens blur, with
  the separate CPU multiview cache disabled. It does not complete R03's six-view
  backend port. Four/eight-layer cube-in-a-corner tests retain 380/382 original
  cube observations through the orbit and back, versus 102/382 without rescue,
  with no reconstruction or new lighting after the initial frame. Stationary
  stability, color contribution, hidden-layer rejection, resize and allocation
  release pass. See `tests/secondaryCache.spec.ts` and `docs/sample-history.md`.
- R02/R12 round-trip follow-up: grace now applies to ordinary primary history as
  well as rescue cells. Fresh population growth remains N; overfull inherited
  populations can be refreshed without growth. Compatible primary grace changes
  copy columns on the GPU. Shared grace/linear-range controls and viewport
  retention settings moved under Reprojection, preserving multiview draft edits.
  Failed geometric/capacity assignments now use vacant resident slots instead of
  destroying records. A one-bit marker distinguishes unassigned records and
  on-demand metrics report actual pool exhaustion. Camera-layer classification
  prevents reference duplication across stochastic peels, including background.
  With N=2, grace=2, b=1, D=1024, scale=.4, FAST jitter and no reconstruction or
  new sampling, the full-turn regression preserves all 8,192 original records,
  their radiance and the final visible count, at both 11.25° and 1° per-frame
  increments. This is a bounded resident-pool
  preservation result, not a claim of unbounded cache capacity.
- R08/R12 resolution follow-up: the focused GPU rescue path is now measured
  through 512×512 and N=1/D128/b=.1, plus D32/D16 and grace=1 stress cases.
  At N2/D1024/G2, moving medians rise from 13.9 ms at 32² to 167.9 ms at 512²,
  and allocation from 229 to 3,885 MiB. Empty dense slot/worklist scans remain
  expensive even at p=0. D128/N1/b=.1 retains all original keys at 512² in
  23.5 ms / 449 MiB, but unique ownership still fails transiently (as it does
  in the base 256²/512² cases). N1 also leaves empty presentation locations
  after returning despite equal total contributions. D32/G1 at 512² genuinely
  exhausts its pool and retains only 27.96% of originals, including loss of
  finite surface records. These cases remain open; the earlier low-resolution
  success does not close R08/R12. Reproduce with `npm run benchmark:rescue`;
  protocol, memory formulas and results are in `docs/profiling.md`.
