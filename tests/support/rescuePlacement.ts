import type { createRenderer } from '../../src/render';
import { sampleHistoryLayout } from '../../src/shaders/sampleHistory';

export type FailureSnapshot = NonNullable<
  Awaited<
    ReturnType<
      Awaited<ReturnType<typeof createRenderer>>['inspectSecondaryFailures']
    >
  >
>;

// Capture rows come from the GPU before overflow preservation:
// 0..5 exact position/face/oriented-instance/birth key; 6..7 display coordinates;
// 8 visibility peel; 9 exact-pixel primary lookup; 10 accepted auxiliary;
// 11 last attempted bucket; 12..14 auxiliary XZ/YZ/log-depth coordinates;
// 15 half-plane/normal eligibility bits; 16..17 raster-compatible layer masks;
// 18 primary occupancy; 19 source slot; 20..21 previous-frame camera anchor;
// 22..24 current auxiliary camera anchor; 25 anchor flags; 26 primary source;
// 27 old source cell; 28 previous anchor depth; 29..31 free legal, surface-blocked
// and full candidate counts. Typed integer keys avoid CPU projection differences.

/** Cell centers are i+.5. Enlarged half-open footprints create alternative
 * owners, not extra copies. Width=1 gives exactly floor(point). */
export function footprintCells(
  point: number,
  width: number,
  resolution: number
) {
  const cells: number[] = [];
  const lo = Math.max(0, Math.floor(point - 0.5 - width / 2) + 1);
  const hi = Math.min(resolution - 1, Math.floor(point - 0.5 + width / 2));
  for (let i = lo; i <= hi; i++) cells.push(i);
  return cells;
}

/** Maximum-cardinality one-owner placement. Slot -2 is pinned live primary
 * history; -1 is free. Layered augmenting paths avoid recursion and allow a
 * previously placed record to move to another eligible cell. */
export function matchCells(
  offsets: Uint32Array,
  edges: Uint32Array,
  cells: number,
  capacity: number,
  pinned: Uint32Array
) {
  const n = offsets.length - 1,
    slots = new Int32Array(cells * capacity).fill(-1),
    owners = new Int32Array(n).fill(-1),
    levels = new Int32Array(n),
    queue = new Int32Array(n),
    cursors = new Uint32Array(n);
  for (let cell = 0; cell < pinned.length; cell++)
    for (let k = 0; k < pinned[cell]; k++) slots[cell * capacity + k] = -2;
  let matched = 0,
    phases = 0;
  while (true) {
    levels.fill(-1);
    let head = 0,
      tail = 0,
      shortest = Infinity;
    for (let row = 0; row < n; row++)
      if (owners[row] < 0) {
        levels[row] = 0;
        queue[tail++] = row;
      }
    while (head < tail) {
      const row = queue[head++];
      if (levels[row] + 1 > shortest) continue;
      for (let e = offsets[row]; e < offsets[row + 1]; e++)
        for (let k = 0; k < capacity; k++) {
          const owner = slots[edges[e] * capacity + k];
          if (owner === -1) shortest = Math.min(shortest, levels[row] + 1);
          else if (
            owner >= 0 &&
            levels[owner] < 0 &&
            levels[row] + 1 < shortest
          ) {
            levels[owner] = levels[row] + 1;
            queue[tail++] = owner;
          }
        }
    }
    if (shortest === Infinity) break;
    const before = matched;
    phases++;
    for (let row = 0; row < n; row++) cursors[row] = offsets[row] * capacity;
    for (let start = 0; start < n; start++) {
      if (owners[start] >= 0 || levels[start] < 0) continue;
      const stack = [start],
        via: number[] = [];
      let found = false;
      while (stack.length) {
        const row = stack[stack.length - 1];
        let descended = false;
        while (cursors[row] < offsets[row + 1] * capacity) {
          const cursor = cursors[row]++,
            slot =
              edges[Math.floor(cursor / capacity)] * capacity +
              (cursor % capacity),
            owner = slots[slot];
          if (owner === -1 && levels[row] + 1 === shortest) {
            slots[slot] = row;
            owners[row] = slot;
            for (let j = stack.length - 2; j >= 0; j--) {
              slots[via[j]] = stack[j];
              owners[stack[j]] = via[j];
            }
            matched++;
            found = true;
            break;
          }
          if (owner >= 0 && levels[owner] === levels[row] + 1) {
            via.push(slot);
            stack.push(owner);
            descended = true;
            break;
          }
        }
        if (found) break;
        if (descended) continue;
        levels[row] = -1;
        stack.pop();
        if (via.length >= stack.length) via.pop();
      }
    }
    if (matched === before) throw Error('Placement matcher made no progress');
  }
  return { matched, owners, phases };
}

const key = (u: Uint32Array, at: number) =>
  [u[at], u[at + 1], u[at + 2], u[at + 3], u[at + 4], u[at + 5]].join(':');

/** Diagnose a frozen frame; no unassigned/overflow slots are eligible in these
 * replays. Current primary history stays pinned, including background. All
 * remaining in-domain finite points compete for real cell capacities together.
 * Other views and background retention are excluded from this experiment. */
export function analyseRescuePlacement(
  snapshot: FailureSnapshot,
  primary: ArrayBuffer
) {
  const { width: W, height: H, depth: D, layers: L, capacity: C } = snapshot,
    pixels = W * H,
    primaryCells = pixels * L,
    auxCells = snapshot.starts[3] + snapshot.planeWidths[3] * D * L;
  if (snapshot.counters[15])
    throw Error('Failure capture overflowed; increase diagnostic reservation');
  const layout = sampleHistoryLayout(primaryCells, C),
    p = new Uint32Array(primary),
    fields = Object.fromEntries(
      layout.sampleArrays.map((f) => [f.name, f.offset / 4])
    );
  const primaryKeys = new Map<string, number>();
  let primaryDuplicateReferences = 0;
  for (let slot = 0; slot < layout.slots; slot++) {
    if (!p[fields.births + slot]) continue;
    const surface = p[fields.surfaces + slot * 2 + 1];
    if (surface === 0xffffffff) continue;
    const id = [
      p[fields.positions + slot * 3],
      p[fields.positions + slot * 3 + 1],
      p[fields.positions + slot * 3 + 2],
      p[fields.surfaces + slot * 2],
      surface,
      p[fields.births + slot],
    ].join(':');
    if (primaryKeys.has(id)) primaryDuplicateReferences++;
    primaryKeys.set(id, Math.floor(slot / C));
  }
  const u = snapshot.records,
    f = new Float32Array(u.buffer, u.byteOffset, u.length),
    unique = new Map<string, number>();
  let duplicateSourceReferences = 0;
  for (let at = 0; at < u.length; at += snapshot.recordWords) {
    const id = key(u, at);
    if (unique.has(id)) {
      duplicateSourceReferences++;
      u[unique.get(id)! + 10] |= u[at + 10];
    } else unique.set(id, at);
  }
  const counts = {
    inDomain: unique.size,
    primary: 0,
    auxiliaryAssigned: 0,
    unassigned: 0,
    visibleMissingPrimaryWithSpace: 0,
    visibleMissingPrimaryFull: 0,
    notInVisiblePeels: 0,
    noNormalEligibleAuxiliary: 0,
    noMatchingRasterLayer: 0,
    eligibleButNotAssigned: 0,
    unassignedVisible: 0,
    unassignedHidden: 0,
    unassignedWithLegalFreeCell: 0,
    unassignedWithSurfaceBlockedFreeCell: 0,
    unassignedAllEligibleFull: 0,
    primarySourceOutsideSearch: 0,
    primarySourceInsideSearchButMissed: 0,
    secondaryProjectedGatherMiss: 0,
    primaryLookupFalseNegative: 0,
    primaryStoredInDifferentPixel: 0,
    primaryStoredInDifferentLayer: 0,
    duplicateSourceReferences,
    primaryDuplicateReferences,
  };
  const pending: number[] = [];
  for (const [id, at] of unique) {
    const cell = primaryKeys.get(id),
      visible = u[at + 8],
      pixel = Math.floor(f[at + 6]) + Math.floor(f[at + 7]) * W;
    if (cell !== undefined) {
      counts.primary++;
      if (!u[at + 9]) counts.primaryLookupFalseNegative++;
      if (cell % pixels !== pixel) counts.primaryStoredInDifferentPixel++;
      if (visible < L && Math.floor(cell / pixels) !== visible)
        counts.primaryStoredInDifferentLayer++;
      continue;
    }
    pending.push(at);
    if (visible >= L) counts.notInVisiblePeels++;
    else if (snapshot.occupancy[pixel + visible * pixels] < C) {
      counts.visibleMissingPrimaryWithSpace++;
      if (u[at + 26]) {
        const old = u[at + 27] % pixels,
          ox = old % W,
          oy = Math.floor(old / W),
          r = snapshot.searchRadius,
          previousX = f[at + 20],
          previousY = f[at + 21];
        const inSearch =
          f[at + 28] > 0 &&
          previousX >= -r &&
          previousY >= -r &&
          previousX < W + r &&
          previousY < H + r &&
          ox >= Math.floor(previousX - r) &&
          ox <= Math.floor(previousX + r) &&
          oy >= Math.floor(previousY - r) &&
          oy <= Math.floor(previousY + r);
        if (inSearch) counts.primarySourceInsideSearchButMissed++;
        else counts.primarySourceOutsideSearch++;
      } else counts.secondaryProjectedGatherMiss++;
    } else counts.visibleMissingPrimaryFull++;
    if (u[at + 10]) counts.auxiliaryAssigned++;
    else {
      counts.unassigned++;
      if (visible < L) counts.unassignedVisible++;
      else counts.unassignedHidden++;
      if (u[at + 29]) counts.unassignedWithLegalFreeCell++;
      else if (u[at + 30]) counts.unassignedWithSurfaceBlockedFreeCell++;
      else if (u[at + 31]) counts.unassignedAllEligibleFull++;
      const flags = u[at + 15],
        masks = (flags & 4 ? u[at + 16] : 0) | (flags & 8 ? u[at + 17] : 0);
      if (!(flags & 12)) counts.noNormalEligibleAuxiliary++;
      else if (!masks) counts.noMatchingRasterLayer++;
      else counts.eligibleButNotAssigned++;
    }
  }
  pending.sort((a, b) => {
    for (const k of [5, 4, 3, 0, 1, 2])
      if (u[a + k] !== u[b + k]) return u[a + k] - u[b + k];
    return 0;
  });
  const scenarios = [
    { name: 'mixed-center', primary: 1, auxiliary: 1, normalGate: true },
    {
      name: 'mixed-center-position-only',
      primary: 1,
      auxiliary: 1,
      normalGate: false,
    },
    {
      name: 'primary-overlap-1.5',
      primary: 1.5,
      auxiliary: 1,
      normalGate: true,
    },
    {
      name: 'auxiliary-overlap-1.5',
      primary: 1,
      auxiliary: 1.5,
      normalGate: true,
    },
    {
      name: 'both-overlap-1.5',
      primary: 1.5,
      auxiliary: 1.5,
      normalGate: true,
    },
    { name: 'both-overlap-2', primary: 2, auxiliary: 2, normalGate: true },
  ];
  const replays = scenarios.map((scenario) => {
    const started = performance.now();
    const candidates = (at: number, emit: (cell: number) => void) => {
      if (u[at + 8] < L) {
        for (const y of footprintCells(f[at + 7], scenario.primary, H))
          for (const x of footprintCells(f[at + 6], scenario.primary, W)) {
            const cell = x + y * W + u[at + 8] * pixels;
            if (snapshot.occupancy[cell] < C) emit(cell);
          }
      }
      const flags = u[at + 15];
      for (let side = 0; side < 2; side++) {
        if (scenario.normalGate && !(flags & (side ? 8 : 4))) continue;
        const plane = side ? 2 + ((flags >> 1) & 1) : flags & 1,
          pw = snapshot.planeWidths[plane];
        for (let layer = 0; layer < L; layer++)
          for (const y of footprintCells(f[at + 14], scenario.auxiliary, D))
            for (const x of footprintCells(
              f[at + 12 + side],
              scenario.auxiliary,
              pw
            ))
              emit(
                primaryCells +
                  snapshot.starts[plane] +
                  layer * pw * D +
                  y * pw +
                  x
              );
      }
    };
    const offsets = new Uint32Array(pending.length + 1);
    for (let row = 0; row < pending.length; row++) {
      let count = 0;
      candidates(pending[row], () => count++);
      offsets[row + 1] = offsets[row] + count;
    }
    const edges = new Uint32Array(offsets[pending.length]);
    for (let row = 0; row < pending.length; row++) {
      let at = offsets[row];
      candidates(pending[row], (cell) => {
        edges[at++] = cell;
      });
    }
    const result = matchCells(
      offsets,
      edges,
      primaryCells + auxCells,
      C,
      snapshot.occupancy
    );
    let extraPrimary = 0,
      auxiliary = 0,
      noEligibleCell = 0,
      remainingVisible = 0,
      remainingHidden = 0;
    for (let row = 0; row < pending.length; row++) {
      if (offsets[row] === offsets[row + 1]) noEligibleCell++;
      if (result.owners[row] >= 0) {
        if (result.owners[row] < primaryCells * C) extraPrimary++;
        else auxiliary++;
      } else {
        if (u[pending[row] + 8] < L) remainingVisible++;
        else remainingHidden++;
      }
    }
    // Probe realizable display queries, not an oracle using the retained point:
    // primary pixel neighborhoods and auxiliary neighborhoods around the actual
    // jittered camera-ray anchor, searching both halves and every cache layer.
    // Storage coverage and anchor-based discoverability are separate outcomes.
    let primaryQueryMisses = 0,
      auxiliaryAnchorMisses = 0,
      neighborOwners = 0,
      visibleQueryRecords = 0;
    for (let row = 0; row < pending.length; row++) {
      const slot = result.owners[row];
      if (slot < 0) continue;
      const bucket = Math.floor(slot / C),
        at = pending[row];
      let center = false;
      if (u[at + 8] < L) visibleQueryRecords++;
      if (bucket < primaryCells) {
        center =
          bucket ===
          Math.floor(f[at + 6]) +
            Math.floor(f[at + 7]) * W +
            u[at + 8] * pixels;
        // The destination pixel is known without knowing the retained sample.
        // Query neighboring owner cells, then filter each retrieved position.
        const local = bucket % pixels,
          x = local % W,
          y = Math.floor(local / W),
          radius = scenario.primary > 1 ? 1 : 0;
        if (
          Math.abs(x - Math.floor(f[at + 6])) > radius ||
          Math.abs(y - Math.floor(f[at + 7])) > radius
        )
          primaryQueryMisses++;
      } else {
        let local = bucket - primaryCells,
          plane = 3;
        while (local < snapshot.starts[plane]) plane--;
        local -= snapshot.starts[plane];
        const pw = snapshot.planeWidths[plane];
        center =
          local % pw === Math.floor(f[at + 12 + (plane >= 2 ? 1 : 0)]) &&
          Math.floor(local / pw) % D === Math.floor(f[at + 14]);
        if (u[at + 8] < L) {
          const x = local % pw,
            y = Math.floor(local / pw) % D,
            queryFlags = u[at + 25],
            qx = f[at + (plane >= 2 ? 23 : 22)],
            qy = f[at + 24],
            radius = scenario.auxiliary > 1 ? 1 : 0;
          if (
            !(queryFlags & 16) ||
            Math.abs(x - Math.floor(qx)) > radius ||
            Math.abs(y - Math.floor(qy)) > radius
          )
            auxiliaryAnchorMisses++;
        }
      }
      if (!center) neighborOwners++;
    }
    if (primaryQueryMisses)
      throw Error('Primary neighboring owner cells are outside query radius');
    return {
      ...scenario,
      totalAssigned: counts.primary + result.matched,
      remaining: pending.length - result.matched,
      noEligibleCell,
      capacityBlocked: pending.length - result.matched - noEligibleCell,
      remainingVisible,
      remainingHidden,
      extraPrimary,
      auxiliaryAssigned: auxiliary,
      neighborOwners,
      primaryQueryMisses,
      auxiliaryAnchorMisses,
      visibleQueryRecords,
      graphEdges: edges.length,
      matchingPhases: result.phases,
      replayMs: performance.now() - started,
    };
  });
  return {
    counts,
    excluded: {
      background: snapshot.counters[1],
      invalid: snapshot.counters[2],
      outOfDomain: snapshot.counters[3],
    },
    gpuPhysicalCounters: snapshot.counters,
    replays,
  };
}
