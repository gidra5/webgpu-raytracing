// Loaded in the benchmark browser only. Reuse the exact segment array and
// BVH answers across variants, including both directions of a disagreement.
const builds = {
  baseline: {},
  addressed: { addressed: true },
  fused: { fused: true },
  direct: { direct: true },
  shared: { shared: true },
  packed: { packed: true },
  multi: { multi: true },
  addressFused: { addressed: true, fused: true },
  addressDirect: { addressed: true, direct: true },
  sharedFused: { shared: true, fused: true },
  sharedDirect: { shared: true, direct: true },
  sharedPacked: { shared: true, direct: true, packed: true },
  sharedMulti: { shared: true, direct: true, multi: true },
  resident: { shared: true, fused: true, multi: true },
  tiledPacked: { multi: true, packed: true },
  combined: { shared: true, direct: true, packed: true, multi: true },
};
export async function sweep({
  renderer,
  prof,
  queries,
  groups,
  count,
  choices,
  repeats,
  runs,
}) {
  const control = (
    await renderer.queryVisibilityMips(queries, { reference: true })
  ).results;
  const variants = [];
  for (const name of choices ? choices.split(',') : Object.keys(builds)) {
    if (!Object.hasOwn(builds, name)) throw Error('Unknown mip build ' + name);
    const build = builds[name],
      timings = [];
    const options = { build, rebuild: true, profileRepeats: repeats };
    console.log('mips testing', name);
    const warm = await renderer.queryVisibilityMips(queries, options);
    for (let i = 0; i < runs; i++) {
      prof.begin();
      const run = await renderer.queryVisibilityMips(queries, options);
      const stages = await prof.end();
      const time = (s) => (stages['compute:vm' + s]?.gpuMs ?? 0) / repeats;
      const extract = time('Extract'),
        first = time('First'),
        rest = time('Reduce');
      timings.push({
        extract,
        first,
        rest,
        build: extract + first + rest,
        query: time('Query'),
        span: prof.spanGpuMs / repeats,
      });
      if (
        run.results.some(
          (r, j) =>
            r.visibility !== warm.results[j].visibility ||
            r.conflict !== warm.results[j].conflict
        )
      )
        throw Error('Unstable decisions ' + name);
    }
    const rates = groups.map((group, i) => {
      const start = i * count,
        subset = warm.results.slice(start, start + count);
      const stat = {
        group,
        changed: 0,
        decided: 0,
        falseVisible: 0,
        falseBlocked: 0,
        conflicts: 0,
      };
      subset.forEach(({ visibility: v, conflict }, j) => {
        const c = control[start + j];
        stat.changed += Number(c.visibility !== v || conflict !== c.conflict);
        stat.decided += Number(v !== null);
        stat.falseVisible += Number(v === 1 && c.referenceVisibility === 0);
        stat.falseBlocked += Number(v === 0 && c.referenceVisibility === 1);
        stat.conflicts += Number(conflict);
      });
      return stat;
    });
    const median = Object.fromEntries(
      Object.keys(timings[0]).map((k) => [
        k,
        timings.map((t) => t[k]).sort((a, b) => a - b)[Math.floor(runs / 2)],
      ])
    );
    console.log(
      'mips result',
      name,
      JSON.stringify(median),
      rates.reduce((v, s) => v + s.changed, 0)
    );
    variants.push({ name, bytes: warm.bytes, median, timings, rates });
  }
  return { variants, runs, repeats };
}

async function evaluate({
  renderer,
  prof,
  queries,
  groups,
  count,
  choices,
  repeats,
  runs,
  alignEndpoints = false,
  original,
}) {
  const build = builds[choices || 'sharedMulti'];
  if (!build) throw Error('Unknown build ' + choices);
  const control = (
    await renderer.queryVisibilityMips(queries, {
      reference: true,
      alignEndpoints,
    })
  ).results;
  const map = await renderer.queryVisibilityMips(queries, {
    build,
    inspect: true,
    alignEndpoints,
  });
  const cases = [],
    policies = [];
  const details = map.results.map((v, i) => {
    const c = control[i];
    if (v.visibility !== c.visibility || v.conflict !== c.conflict)
      throw Error('Build or inspection changed vote ' + i);
    const d = v.details;
    if (Number(!d.closest) !== c.referenceVisibility)
      throw Error('Closest and any-hit disagree ' + i);
    return d;
  });
  const decisions = {};
  for (const policy of ['votes', 'witness', 'camera', 'agreement', 'probe']) {
    console.log('mips accuracy', policy);
    const options = {
      build,
      policy,
      profileRepeats: repeats,
      alignEndpoints,
      rebuild: true,
    };
    const r = await renderer.queryVisibilityMips(queries, options);
    const times = [];
    for (let i = 0; i < runs; i++) {
      prof.begin();
      const run = await renderer.queryVisibilityMips(queries, options);
      const stages = await prof.end();
      if (run.results.some((x, j) => x.visibility !== r.results[j].visibility))
        throw Error('Unstable policy ' + policy);
      times.push(stages['compute:vmQuery'].gpuMs / repeats);
    }
    decisions[policy] = r.results.map((v) => v.visibility);
    const rates = groups.map((group, i) => {
      const stat = {
        group,
        visible: 0,
        blocked: 0,
        falseVisible: 0,
        falseBlocked: 0,
        conflicts: 0,
      };
      r.results
        .slice(i * count, i * count + count)
        .forEach(({ visibility: v, conflict }, j) => {
          const c = control[i * count + j];
          stat.visible += Number(v === 1);
          stat.blocked += Number(v === 0);
          stat.falseVisible += Number(v === 1 && c.referenceVisibility === 0);
          stat.falseBlocked += Number(v === 0 && c.referenceVisibility === 1);
          stat.conflicts += Number(conflict);
        });
      return stat;
    });
    policies.push({ policy, rates, times });
  }
  // Capture the union of errors for replay. Keep all conflict totals above.
  control.forEach((r, i) => {
    const answers = Object.fromEntries(
      Object.entries(decisions).map(([k, v]) => [k, v[i]])
    );
    if (
      Object.values(answers).some(
        (v) => v !== null && v !== r.referenceVisibility
      )
    )
      cases.push({
        index: i,
        group: groups[Math.floor(i / count)],
        segment: queries[i],
        answers,
        reference: r.referenceVisibility,
        ...details[i],
      });
  });
  return {
    policies,
    cases,
    build,
    repeats,
    runs,
    bytes: map.bytes,
    referenceChanges: original
      ? control.filter((v, i) => v.referenceVisibility !== original[i]).length
      : 0,
    references: control.map((v) => v.referenceVisibility),
  };
}
export async function study(options) {
  const { references, ...legacy } = await evaluate(options);
  const { references: next, ...aligned } = await evaluate({
    ...options,
    alignEndpoints: true,
    original: references,
  });
  const changedErrors = legacy.cases.filter(
    (c) => c.reference !== next[c.index]
  ).length;
  return { legacy, aligned, changedErrors };
}

export async function lab(options) {
  const perf = await sweep({
    ...options,
    choices:
      options.choices || 'baseline,sharedMulti,combined,resident,tiledPacked',
  });
  const quality = await study({ ...options, choices: 'sharedMulti' });
  return { perf, ...quality };
}
// The standalone comparison uses the original endpoint convention.
export async function accuracy(options) {
  const { references, ...report } = await evaluate(options);
  return report;
}
export async function replay(renderer, fixtures) {
  const results = [];
  for (const mode of ['legacy', 'aligned']) {
    const cases = fixtures.filter((f) => f[mode]);
    if (!cases.length) continue;
    const segments = cases.map((f) => f.segment);
    for (const policy of ['votes', 'witness', 'probe', 'camera', 'agreement']) {
      const { results: answers } = await renderer.queryVisibilityMips(
        segments,
        {
          build: builds.sharedMulti,
          alignEndpoints: mode === 'aligned',
          reference: true,
          policy,
        }
      );
      const stat = {
        mode,
        policy,
        total: answers.length,
        reproduced: [],
        newErrors: [],
        changedReference: [],
        unknown: 0,
      };
      answers.forEach((r, i) => {
        const c = cases[i];
        if (r.referenceVisibility !== c[mode].reference)
          stat.changedReference.push(c.index);
        else if (r.visibility === null) stat.unknown++;
        else if (r.visibility !== r.referenceVisibility)
          (c[mode].failed.includes(policy)
            ? stat.reproduced
            : stat.newErrors
          ).push(c.index);
      });
      results.push(stat);
      console.log(
        'mips replay',
        mode,
        policy,
        stat.reproduced.length,
        stat.newErrors.length,
        stat.changedReference.length
      );
    }
  }
  return { results };
}

// Compare layouts with the same workload in every submission. The reference
// pass runs after the query and is timed separately, never as a fallback.
export async function scaling({
  renderer,
  prof,
  queries,
  groups,
  count,
  runs,
  repeats,
}) {
  const measurements = [];
  const controls = new Map();
  for (const [name, policy] of [
    ['baseline', 'votes'],
    ['resident', 'votes'],
    ['sharedMulti', 'votes'],
    ['combined', 'votes'],
    ['combined', 'probe'],
    ['resident', 'probe'],
  ]) {
    const options = {
      build: builds[name],
      policy,
      reference: true,
      rebuild: true,
      profileRepeats: repeats,
    };
    const warm = await renderer.queryVisibilityMips(queries, options);
    if (!controls.has(policy)) controls.set(policy, warm.results);
    const base = controls.get(policy);
    const timings = [];
    for (let i = 0; i < runs; i++) {
      prof.begin();
      const run = await renderer.queryVisibilityMips(queries, options);
      const stages = await prof.end();
      const ms = (s) => (stages['compute:vm' + s]?.gpuMs ?? 0) / repeats;
      timings.push({
        build: ms('Extract') + ms('First') + ms('Reduce'),
        query: ms('Query'),
        bvh: ms('Reference'),
      });
      if (
        run.results.some(
          (v, j) =>
            v.visibility !== warm.results[j].visibility ||
            v.conflict !== warm.results[j].conflict
        )
      )
        throw Error('Unstable query results');
    }
    const rates = groups.map((group, i) => {
      const values = warm.results.slice(i * count, (i + 1) * count);
      return {
        group,
        decided: values.filter((v) => v.visibility !== null).length,
        changed: values.filter(
          (v, j) =>
            v.visibility !== base[i * count + j].visibility ||
            v.conflict !== base[i * count + j].conflict
        ).length,
        errors: values.filter(
          (v) => v.visibility !== null && v.visibility !== v.referenceVisibility
        ).length,
        visited: values.reduce((a, v) => a + v.layers, 0) / count,
        skipped: values.reduce((a, v) => a + v.skipped, 0) / count,
      };
    });
    const median = Object.fromEntries(
      ['build', 'query', 'bvh'].map((k) => [
        k,
        timings.map((t) => t[k]).sort((a, b) => a - b)[Math.floor(runs / 2)],
      ])
    );
    console.log('mips scaling', name, policy, JSON.stringify(median));
    measurements.push({
      name,
      policy,
      bytes: warm.bytes,
      median,
      timings,
      rates,
    });
  }
  return { measurements, runs, repeats };
}

// Include GPU gaps and the original-index scatter in each hybrid span.
// Keep the full any-hit control OUTSIDE that interval.
function visibilitySpans(timeline, repeats) {
  let build,
    query,
    hot = 0,
    cold = 0,
    n = 0;
  for (const { name, begin, end } of timeline) {
    build ??= begin;
    if (name === 'compute:vmQuery') query = begin;
    if (name === 'compute:vmFallback') {
      hot += Number(end - query) / 1e6;
      cold += Number(end - build) / 1e6;
      n++;
    }
    if (name === 'compute:vmReference') build = undefined;
  }
  if (n !== repeats) throw Error('Incomplete visibility timing sequence');
  return { reuse: hot / n, rebuild: cold / n };
}

export async function e2e({
  routesOnly = false,
  renderer,
  prof,
  queries,
  groups,
  count,
  runs,
  repeats,
  choices,
}) {
  const fast = { earlyContinuity: true, reuseLeaf: true };
  const direct = builds.combined;
  const resident = { ...builds.resident, packed: true };
  const variants = {
    direct: { build: direct },
    early: { build: direct, earlyContinuity: true },
    reuse: { build: direct, reuseLeaf: true },
    both: { build: direct, ...fast },
    depth: { build: { ...direct, source: 'depth' }, ...fast },
    triangle: { build: { ...direct, source: 'triangle' }, ...fast },
    resident: { build: resident, ...fast },
    compact: { build: { ...resident, source: 'compact' }, ...fast },
    exact: {
      build: resident,
      ...fast,
      policy: 'witness',
      fallback: 'blockers',
    },
    agreement: { build: resident, ...fast, policy: 'agreement' },
    ...(routesOnly
      ? {
          front: { frontOnly: 'triangle', fallback: 'blockers' },
          chord: { frontOnly: 'chord' },
          guard: { build: resident, ...fast, guardClear: true },
          bypass: { build: resident, ...fast, bypassLong: true },
          routed: {
            build: resident,
            ...fast,
            guardClear: true,
            bypassLong: true,
          },
        }
      : {}),
  };
  const measurements = [];
  const controls = new Map();
  const measure = async (name, group, inputs) => {
    const options = {
      policy: 'probe',
      fallback: 'unknown',
      ...variants[name],
      reference: true,
      rebuild: true,
      profileRepeats: repeats,
    };
    console.log('mips measuring', name, group);
    const warm = await renderer.queryVisibilityMips(inputs, options);
    const ref = controls.get(group) ?? warm.results;
    controls.set(group, ref);
    const timings = [];
    for (let i = 0; i < runs; i++) {
      prof.begin();
      const run = await renderer.queryVisibilityMips(inputs, options);
      const timeline = [];
      const stages = await prof.end(timeline);
      const ms = (s) => (stages['compute:vm' + s]?.gpuMs ?? 0) / repeats;
      timings.push({
        triangles: ms('Triangles'),
        build: ms('Triangles') + ms('First') + ms('Reduce') + ms('Extract'),
        classify: ms('Query'),
        compact: ms('Reset') + ms('Compact') + ms('Prepare'),
        fallback: ms('Fallback'),
        ...visibilitySpans(timeline, repeats),
        bvh: ms('Reference'),
      });
      if (
        run.results.some(
          (v, j) =>
            v.visibility !== warm.results[j].visibility ||
            v.traced !== warm.results[j].traced
        )
      )
        throw Error('Unstable hybrid results');
    }

    const rates = (group === 'mixed' ? groups : [group]).map((label, g) => {
      const r = {
        label,
        count,
        traced: 0,
        changed: 0,
        falseClear: 0,
        falseBlock: 0,
        confirmedBlocked: 0,
      };
      for (let i = g * count; i < (g + 1) * count; i++) {
        const v = warm.results[i];
        if (
          v.visibility === null ||
          v.referenceVisibility !== ref[i].referenceVisibility ||
          ((v.traced || options.fallback === 'blockers') &&
            v.visibility !== v.referenceVisibility)
        )
          throw Error('Incorrect fallback ' + name + ' ' + i);
        r.traced += Number(v.traced);
        r.confirmedBlocked += Number(!v.traced && v.visibility === 0);
        r.changed += Number(
          v.visibility !== ref[i].visibility || v.traced !== ref[i].traced
        );
        r.falseClear += Number(v.visibility > v.referenceVisibility);
        r.falseBlock += Number(v.visibility < v.referenceVisibility);
      }
      return r;
    });
    const median = Object.fromEntries(
      Object.keys(timings[0]).map((k) => [
        k,
        timings.map((t) => t[k]).sort((a, b) => a - b)[Math.floor(runs / 2)],
      ])
    );
    const errors = rates.reduce((s, v) => s + v.falseClear + v.falseBlock, 0);
    console.log('mips e2e', name, group, JSON.stringify(median), errors);
    measurements.push({
      name,
      group,
      bytes: warm.bytes,
      scratch: warm.scratchBytes,
      triangles: warm.triangles,
      median,
      rates,
      timings,
    });
  };
  const list = choices ? choices.split(',') : Object.keys(variants);
  for (const name of list) {
    if (!Object.hasOwn(variants, name)) throw Error('Unknown layout ' + name);
    await measure(name, 'mixed', queries);
    if (['resident', 'exact', 'front', 'chord', 'routed'].includes(name)) {
      for (const [i, group] of groups.entries())
        await measure(name, group, queries.slice(i * count, (i + 1) * count));
    }
  }
  return { measurements, runs, repeats };
}

export async function routes(args) {
  const { renderer, prof, queries, points, count, runs, repeats } = args;
  const seeds = queries.slice(0, count);
  const pairs = [];
  const median = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
  for (const selectPairs of ['facing', 'concave', 'horizon', 'interval']) {
    console.log('mips proposing', selectPairs);
    const options = {
      build: { ...builds.resident, packed: true },
      selectPairs,
      profileRepeats: repeats,
    };
    const warm = await renderer.queryVisibilityMips(seeds, options);
    const timings = [];
    for (let r = 0; r < runs; r++) {
      prof.begin();
      const got = await renderer.queryVisibilityMips(seeds, options);
      const stages = await prof.end();
      if (
        got.rebuilt ||
        got.results.some((v, i) => v.pair?.to !== warm.results[i].pair?.to)
      )
        throw Error('Unstable selection');
      timings.push(stages['compute:vmPairs'].gpuMs / repeats);
    }
    const selected = [],
      indices = [],
      distances = [];
    for (const [i, v] of warm.results.entries()) {
      if (!v.pair) continue;
      const { from, to, distance } = v.pair;
      const a = points[from],
        b = points[to];
      if (!a || !b || from === to || distance > 32)
        throw Error('Invalid proposed pair');
      selected.push({ a: a.p, b: b.p, normalA: a.n, normalB: b.n });
      indices.push(i);
      distances.push(distance);
    }
    // Separate pass. The proposal shader never has access to the BVH answers.
    const visible = new Set(),
      bad = [];
    let traversal = 0;
    const diagnostics = {
      alignedBlocked: 0,
      originalHitsNearEnd: 0,
      originalHitsNearStart: 0,
      originalHitsInterior: 0,
      missingClosest: 0,
    };
    if (selected.length) {
      const control = {
        ...options,
        selectPairs: undefined,
        reference: true,
        policy: 'witness',
        earlyContinuity: true,
        reuseLeaf: true,
      };
      const ref = await renderer.queryVisibilityMips(selected, control);
      const costs = [];
      for (let r = 0; r < runs; r++) {
        prof.begin();
        await renderer.queryVisibilityMips(selected, control);
        costs.push((await prof.end())['compute:vmReference'].gpuMs / repeats);
      }
      traversal = median(costs);
      const aligned = await renderer.queryVisibilityMips(selected, {
        ...control,
        profileRepeats: 1,
        alignEndpoints: true,
      });
      diagnostics.alignedBlocked = aligned.results.filter(
        (v) => !v.referenceVisibility
      ).length;
      const missed = selected.filter(
        (_, i) => !ref.results[i].referenceVisibility
      );
      if (missed.length) {
        const closest = await renderer.queryVisibilityMips(missed, {
          build: options.build,
          inspect: true,
        });
        for (const v of closest.results) {
          const hit = v.details.closest;
          if (!hit) diagnostics.missingClosest++;
          else if (hit.fraction >= 0.99) diagnostics.originalHitsNearEnd++;
          else if (hit.fraction <= 0.01) diagnostics.originalHitsNearStart++;
          else diagnostics.originalHitsInterior++;
        }
      }
      ref.results.forEach((v, i) => {
        if (v.referenceVisibility) visible.add(indices[i]);
        else if (bad.length < 3) bad.push(selected[i]);
      });
    }
    const stat = {
      selectPairs,
      count,
      proposed: selected.length,
      visible: visible.size,
      blocked: selected.length - visible.size,
      distance: distances.length ? median(distances) : null,
      ms: median(timings),
      traversal,
      timings,
      bad,
      diagnostics,
    };
    pairs.push(stat);
    console.log(
      'mips pairs',
      selectPairs,
      stat.proposed,
      stat.blocked,
      stat.ms
    );
  }
  const result = await e2e({
    ...args,
    routesOnly: true,
    choices: args.choices ?? 'resident,guard,bypass,routed,front,chord',
  });
  return { ...result, pairs };
}

export {
  regions,
  alignment,
  alignment as conservative,
  alignment as footprints,
} from './mip-region-experiment.mjs';
