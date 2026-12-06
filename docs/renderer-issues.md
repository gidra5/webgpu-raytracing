# Renderer issues and implementation register

The former CPU-managed multiview backend and experimental GPU cache builders have been removed. Entries and dated measurements describing them remain historical; the supported secondary-view path uses native raster geometry and GPU cache migration/retention. Its remaining sample-loss and performance issues still require validation.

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

- Reprojection/reconstruction band follow-up: reject canonical owners whose
  backward queries cannot discover the source. A no-fallback layered-cube
  translation previously lost an observation after a .029-unit backward move;
  the fixed path retains all 4,096 records through 64 moves/four cycles. Mixed
  storage geometry is also decoupled from display geometry: reconstruction reads
  the actual presented primary/auxiliary source and generates anchors for true
  display holes. Paired reference captures remove dark fill bands at identical
  raw coverage. Ten focused GPU checks and the 8,192-record full orbit pass.
  Capacity/domain limits and general placement completeness remain separate.

- Presentation follow-up: classify each retained current sample's exact display
  pixel and camera peel once, reuse scratch for integer occupancy/counts, and
  skip empty/exhausted output queries. The matched 512² moving benchmark improves
  from 85.75 to 42.25 ms with identical original records/radiance/final counts.
  Sampled classification + presentation GPU time drops from 40.14 to 1.88 ms.
  Gathering, owner selection and fallback maintenance now dominate. Fallback
  can be disabled under Reprojection; its full orbit takes 14.45 ms moving but
  eventually loses every observation at N1/G1/D128/b.1. This exposes incomplete
  assigned-cell retention, including finite surfaces, and is not a quality-
  equivalent speedup. Preserve the optional conservative mode while diagnosing
  domain exits and candidate discovery/assignment failures separately. See the
  presentation-classification section of `docs/profiling.md`.

- Shared backward gather follow-up: the focused rescue path now queries previous
  primary/XZ±/YZ± cells through one adapter, across all layers. Mixed surfaces and
  configurable overlapping footprints are allowed in storage. A deterministic
  distance/normal owner rule avoids atomic claim arbitration; current-frame
  visibility is checked during presentation. Unassigned observations remain in
  the bounded resident pool and alone receive a compact forward pixel index.
  This does not port the separate six-view backend or add deep-layer scaling.
  Current measurements and remaining coverage/performance limits are recorded
  in the shared-backward-gather section of `docs/profiling.md`.
  Pinned idle-GPU runs favor precomputed per-round winners over independent
  evaluation (13.65 vs 24.60 ms moving at 64²). At 512², all original records and
  initial per-pixel counts survive, but 41 initial holes remain and movement
  costs 91.70 ms. Presentation dominates; fallback-related GPU passes add about
  10.62 ms in the sampled moving poses. R08/R12 remain open; complete retention
  is not complete cell assignment or acceptable performance.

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
- R02/R05/R12 assignment-cause follow-up: opt-in GPU captures now separate
  forward-domain finite points from background/out-of-domain exclusions, primary
  free-space gather misses, auxiliary missed legal candidates, surface-only
  blockers and full candidate sets. The current first-matching-layer search
  fails to try later matching layers on the same plane. At 512²/N1/G1/D128/b.1,
  all 104,487 pending points at the checked 30° pose individually had a legal
  free auxiliary candidate. A mixed-surface, all-layer capacity replay leaves
  71,469 without a cell; 1.5× footprints in both primary/auxiliary grids reduce
  that to 40,961. These are frozen-frame placement bounds with existing primary
  owners pinned, not an implemented runtime fix. The corresponding neighborhood
  query still misses 100 assigned visible records, so reuse needs its own gate.
  Restore complete candidate search before claiming cell-assignment success;
  measure overlap, joint capacity and neighborhood reuse separately. Detailed
  protocol and exclusions are in the assignment-cause section of profiling.
- R02/R05/R08/R12 Keep-first follow-up: fitting old occupants are reserved first;
  movers use primary vacancies before auxiliary cells and bounded per-cell
  candidate offers. No active-cell list or unassigned payload is required for
  assignment. Count banks bound payload scans, and auxiliary payload access is
  non-atomic. Bank selection is uniform data; warmed frames do not recreate
  pipelines. Replacement policies retire rejected records instead of putting
  them into fallback. Aggregate counters distinguish domain exits, finite versus
  background assignment failures, local capacity and placement-round exhaustion.
  With fallback off, the 512²/N1/G2/D128/b.1 orbit attributes 86.9% of losses to
  domain exits, zero to discovery, and the rest to local capacity/round limits.
  At 128², domain exits account for 97.7%. The cube-only no-fallback test keeps
  every finite observation; the larger corner still has in-domain losses and
  remains open. Ordinary fallback-off timings are 8.7 ms stationary / 14.95 ms
  moving. The equal-population fallback comparison improves moving 39.6 →
  28.95 ms but slows stationary 13.45 → 15.6 ms and adds 32 MiB of metadata.
  See the count-based retention section of profiling for settings, artifacts,
  limits and separate coverage gates.
- R02/R05/R12 primary raster/disocclusion follow-up: primary geometry maps now
  share the native raster pipeline with auxiliary planes, include both triangle
  orientations and cutouts, and are reused while static. Primary anchors read
  these maps directly; the BVH anchor pass and 32-byte-per-cell copy are removed.
  Recorded render bundles avoid per-instance JavaScript draw submission during
  camera updates. Keep-first admission now distinguishes current-surface coverage
  from mixed storage occupancy. A selected pixel reserves fresh space when hidden
  records would otherwise block it, then surviving records may refill grace slots.
  The filter-free newly visible wall test improves from 100/1,024 persistent holes
  to zero at p=1; p=0 still traces no new observations. These fixes do not remove
  the previously recorded capacity/domain/finite-round limitations. See the primary
  raster/disocclusion section of sample history for supported paths and fallback.
- Peeled-lighting follow-up: single-sided diffuse peels now retain their outward
  shading/offset normals. Opaque backs occlude shadows, and a secondary path hitting
  a single-sided back terminates. A cube regression separates this lighting defect
  from fresh admission and sideways point coverage. Presentation diagnostics now
  distinguish accepted observations from accepted-but-undiscovered observations;
  the three-peel sideways cube/wall test finds no missing accepted observations or
  interior wall trail, while allowing true subpixel silhouette gaps. This does not
  establish that every reported reference-room trail has been eliminated.
- R02/R05/R12 depth-range follow-up: all five focused cache planes now enforce
  normal-derived cell depth intervals, allow mixed triangles inside those ranges,
  and restrict neighbor-owned observations to grace. Backward migration bounds
  come from projecting the whole bounded cell volume, including near clipping.
  Transient fresh-space reservations are replaced by own/neighbor counts and
  staged AA observations that can move between geometric peels. Fixed-seed edge
  and sideways tests check interval ownership, nominal capacity and presentation
  discovery with reconstruction/fallback off. The 32² cube orbit preserves every
  finite observation with 2× footprints; 1.5× retains 119/126, with six capacity
  losses and one missing range. This narrower case is explicitly bounded, not
  reported as lossless. Larger forward-only corner orbits still lose many records
  through domain exits and local capacity pressure.
- Layer-reach measurement: in eight-layer 64²/256² corner runs, the deepest
  currently visible observation at sampled checkpoints occupies storage layer 2.
  Four-layer lookup covers every surviving visible observation; eight adds none.
  Two-layer lookup misses 7/48 initial edge pixels. This is a useful common-case
  bound, not a guarantee for arbitrarily stacked geometry or a full-image coverage
  claim. Unrestricted neighbor admission gains little retention in these runs;
  grace-only neighbors remain the default without a separate pool. Timings are
  contended and unsuitable for speedup claims. Protocol, raw artifacts and
  remaining losses are in the depth-bounded section of profiling. Sample-based
  reconstruction remains deferred.
- Isolated depth profiling: the 512² moving sweep takes 10.92 / 35.56 / 85.68 ms
  of GPU pass time at 4 / 8 / 16 layers. Owner selection and retention account for
  about 69% at eight layers; native raster maps take only .34 ms. Retry rounds
  grow 4,4,8,16,16 for 1,2,4,8,16 layers, repeatedly scanning larger dense tables.
  Extra empty peels also add background-direction records after finite coverage
  saturates. Fixed-population presentation experiments separate lookup depth,
  output-peel assembly, classification and neighbor recovery. See the isolated
  depth-scaling section of profiling for timings, controls and next priorities.
- Fallback-index validation exposed a metadata reuse race: marking an old
  physical source accepted during preservation could overwrite another thread's
  fallback slot mapping in the same scratch array. Only fresh-source tail flags
  now need updating at that phase; they are disjoint from physical-slot mappings.
  The presentation regression checks the mapping is a bijection over physical
  unassigned records as well as comparing cached and inline output. The timing
  sweeps above disable fallback and are unaffected by this repair.
- Camera backface presentation repair: the final image's single-sided mask had
  returned opaque black, which still obscured surfaces behind it. Image selection
  now advances through culled geometric peels to the next facing surface or
  background. Raw/cache peels retain both orientations; double-sided surfaces
  remain opaque. Tests cover multiple foreground backs, camera movement and hole
  filling in both primary-only and rescue paths. A visible front surface is chosen
  by geometry even when it has no retained observations, preventing deeper-color
  leakage through an unsampled occluder.
