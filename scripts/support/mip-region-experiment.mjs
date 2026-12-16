// Benchmark-only diagnostics. Every selector sees the same front maps.
// BVH validation and metric readback are outside the selection timings.
const dot = (a, b) => a.reduce((v, x, i) => v + x * b[i], 0);
function unit(a) {
  const len = Math.hypot(...a);
  return a.map((x) => x / len);
}
function quantile(values, f = 0.5) {
  if (!values.length) return null;
  return [...values].sort((x, y) => x - y)[Math.floor((values.length - 1) * f)];
}
function metrics(pairs, points, scale, visible) {
  const keys = new Set(),
    starts = new Set(),
    pixels = new Set(),
    scores = [],
    transfer = [],
    spans = [],
    opposition = [];
  let strong = 0;
  for (const [i, { from, to }] of pairs.entries()) {
    if (!visible[i]) continue;
    const a = points[from],
      b = points[to],
      ab = b.p.map((v, k) => v - a.p[k]);
    const n = unit(a.n),
      m = unit(b.n),
      d = unit(ab);
    const ca = dot(n, d),
      cb = -dot(m, d);
    if (!Number.isFinite(ca * cb) || Math.min(ca, cb) < 0.048)
      throw Error('Non-facing selection ' + i + ' ' + ca + ' ' + cb);
    if (Math.min(ca, cb) >= 0.5) strong++;
    keys.add(Math.min(from, to) * points.length + Math.max(from, to));
    starts.add(from);
    pixels.add(from);
    pixels.add(to);
    scores.push(ca * cb);
    opposition.push(-dot(n, m));
    spans.push(Math.hypot(a.x - b.x, a.y - b.y) / scale);
    // Plane equation n.p = -1 in camera coordinates. Its unnormalized
    // normal has length 1 / distance from the camera to the plane.
    const area = scale * scale * b.z ** 3 * Math.hypot(...b.n);
    transfer.push((ca * cb * area) / (Math.PI * dot(ab, ab)));
  }
  return {
    visible: scores.length,
    unique: keys.size,
    starts: starts.size,
    pixels: pixels.size,
    strong,
    cosine: quantile(scores),
    opposition: quantile(opposition),
    px: quantile(spans),
    transfer: quantile(transfer),
    p90: quantile(transfer, 0.9),
  };
}
function readLevels(words, width, height) {
  let k = 0;
  const levels = [];
  for (
    let l = 1;
    l <= Math.min(5, Math.ceil(Math.log2(Math.max(width, height))));
    l++
  ) {
    const w = Math.ceil(width / 2 ** l),
      h = Math.ceil(height / 2 ** l);
    let active = 0;
    for (let j = 0; j < w * h; j++, k++)
      if ((words[2 * (k >>> 5)] >>> k % 32) & 1) active++;
    levels.push({ size: 2 ** l, total: w * h, active });
  }
  if (levels.reduce((n, r) => n + r.active, 0) !== words[words.length - 1])
    throw Error('Incorrect region prefix');
  return levels;
}
// Attribute mask failures on the interval selector's BVH-visible pairs.
// Use the original full tile (even above the region sampler's size cap).
async function diagnose(renderer, width, height, pairs, visible) {
  const rows = new Uint32Array(
    await renderer.readBuffer('Visibility mip addressing')
  );
  let grids = 1;
  while (grids * 4 < rows.length && rows[grids * 4] !== 0) grids++;
  if (grids * 4 >= rows.length) throw Error('Missing first reduction');
  const ids = new Uint32Array(
    await renderer.readBuffer(
      'Visibility plane equations',
      0,
      width * height * 16
    )
  );
  const bits = [];
  for (
    let level = 1;
    level <= Math.ceil(Math.log2(Math.max(width, height)));
    level++
  ) {
    const [offset, w, h] = rows.slice(4 * grids * level, 4 * grids * level + 3);
    if (
      w !== Math.ceil(width / 2 ** level) ||
      h !== Math.ceil(height / 2 ** level)
    )
      throw Error('Unexpected grid addressing');
    const raw = new Uint32Array(
      await renderer.readBuffer(
        'Visibility mip bounds and masks',
        24 * offset,
        24 * w * h
      )
    );
    bits.push({ w, raw });
  }
  const counts = {
    differentObject: 0,
    sameObjectDiscontinuous: 0,
    wrongDirection: 0,
    pass: 0,
    over32: 0,
  };
  pairs.forEach(({ from, to }, i) => {
    if (!visible[i]) return;
    const x = from % width,
      y = Math.floor(from / width),
      u = to % width,
      v = Math.floor(to / width);
    const level = 32 - Math.clz32((x ^ u) | (y ^ v));
    const { w, raw } = bits[level - 1];
    const mask = raw[6 * ((x >> level) + (y >> level) * w) + 4];
    if (level > 5) counts.over32++;
    if (ids[from * 4 + 3] !== ids[to * 4 + 3]) counts.differentObject++;
    else if (!(mask & 1)) counts.sameObjectDiscontinuous++;
    else if (!(mask & (x === u ? 64 : 32))) counts.wrongDirection++;
    else counts.pass++;
  });
  return counts;
}
export async function regions({
  renderer,
  prof,
  queries,
  points,
  width,
  height,
  scale,
  count,
  repeats,
  runs,
}) {
  const seeds = queries.slice(0, count);
  const build = { shared: true, multi: true, fused: true, packed: true };
  const variants = {
    interval: { selectPairs: 'interval' },
    concave: { selectPairs: 'concave' },
    fixed: { regions: { fixed: true, tries: 128 } },
    all: { regions: {} },
    bend: { regions: { strict: true } },
    retry: { regions: { strict: true, tries: 64 } },
    best: { regions: { strict: true, tries: 64, best: true } },
  };
  const results = [];
  for (const [name, variant] of Object.entries(variants)) {
    console.log('mips selecting', name);
    const options = { build, ...variant, profileRepeats: repeats };
    const warm = await renderer.queryVisibilityMips(seeds, options);
    let levels, indexTime;
    if (name === 'all' || name === 'bend') {
      const words = new Uint32Array(
        await renderer.readBuffer(
          'Visibility region index',
          0,
          warm.regionWords * 8
        )
      );
      levels = readLevels(words, width, height);
      const rebuild = {
        ...options,
        regions: { ...options.regions, reindex: true },
      };
      const timing = [];
      for (let i = 0; i < runs; i++) {
        prof.begin();
        await renderer.queryVisibilityMips(seeds, rebuild);
        const t = await prof.end();
        timing.push(
          (t['compute:vmRegionMask'].gpuMs +
            t['compute:vmRegionPrefix'].gpuMs) /
            repeats
        );
      }
      indexTime = quantile(timing);
    }
    const times = [];
    for (let i = 0; i < runs; i++) {
      prof.begin();
      const got = await renderer.queryVisibilityMips(seeds, options);
      const t = await prof.end();
      if (
        got.rebuilt ||
        got.results.some(
          (r, k) =>
            r.pair?.from !== warm.results[k].pair?.from ||
            r.pair?.to !== warm.results[k].pair?.to
        )
      )
        throw Error('Unstable pair generation');
      times.push(
        t[variant.regions ? 'compute:vmRegionPairs' : 'compute:vmPairs'].gpuMs /
          repeats
      );
    }
    const pairs = warm.results.flatMap((v) => (v.pair ? [v.pair] : []));
    const inputs = pairs.map(({ from, to }) => {
      const a = points[from],
        b = points[to];
      if (!a || !b || from === to) throw Error('Invalid endpoint');
      return { a: a.p, b: b.p, normalA: a.n, normalB: b.n };
    });
    const visible = inputs.length
      ? (
          await renderer.queryVisibilityMips(inputs, {
            build,
            alignEndpoints: true,
            reference: true,
            policy: 'witness',
            earlyContinuity: true,
            reuseLeaf: true,
          })
        ).results.map((v) => !!v.referenceVisibility)
      : [];
    const stat = {
      name,
      attempts: count,
      proposed: pairs.length,
      rejected:
        name === 'interval'
          ? await diagnose(renderer, width, height, pairs, visible)
          : undefined,
      ...metrics(pairs, points, scale, visible),
      ms: quantile(times),
      times,
      levels,
      indexTime,
    };
    console.log(
      'mips regions',
      name,
      stat.proposed,
      stat.visible,
      stat.unique,
      stat.cosine,
      stat.ms
    );
    results.push(stat);
  }
  return {
    results,
    indexBytes:
      Math.ceil(
        results.find((r) => r.levels).levels.reduce((s, r) => s + r.total, 0) /
          32
      ) * 8,
    runs,
    repeats,
  };
}

export async function alignment({
  experiment,
  listCapacity = 64,
  choices,
  width,
  height,
  renderer,
  queries,
  groups,
  points,
  count,
  scale,
  prof,
  runs,
  repeats,
}) {
  const results = [],
    checks = [];
  const seeds = queries.slice(0, count);
  const call = (inputs, opts) => renderer.queryVisibilityMips(inputs, opts);
  async function measure(inputs, opts, stages) {
    const timings = [];
    for (let i = 0; i < runs; i++) {
      prof.begin();
      await call(inputs, { ...opts, profileRepeats: repeats });
      const t = await prof.end();
      timings.push(
        stages.reduce((s, k) => s + t['compute:vm' + k].gpuMs, 0) / repeats
      );
    }
    return { median: quantile(timings), timings };
  }
  let control;
  const footprints = experiment === 'footprints';
  const coverage = experiment === 'conservative' || footprints;
  let originalLinks;
  for (const [
    name,
    geometricSeams,
    splitIntervals,
    guard,
    conservative,
  ] of footprints
    ? [
        ['combined', true, true, false],
        ['footprints', true, true, false],
      ]
    : coverage
      ? choices === 'tiles'
        ? [
            ['combined', true, true, false],
            ['clipped', true, true, true, 'clipped'],
          ]
        : [
            ['combined', true, true, false],
            ['chord', true, true, true],
            ['depth', true, true, true, 'depth'],
            ['relative', true, true, true, 'relative'],
            ...(choices !== 'plain'
              ? [['clipped', true, true, true, 'clipped']]
              : []),
          ]
      : [
          ['original', false, false],
          ['split', false, true],
          ['geometry', true, false],
          ['combined', true, true],
        ]) {
    const build = {
      shared: true,
      multi: true,
      fused: true,
      packed: true,
      geometricSeams,
      footprints: name === 'footprints',
      listCapacity: name === 'footprints' ? listCapacity : undefined,
      conservative,
    };
    const config = { build, splitIntervals, guardClear: guard };
    const options = {
      ...config,
      policy: 'probe',
      reference: true,
      earlyContinuity: true,
      reuseLeaf: true,
    };
    const {
      results: r,
      coverageBytes,
      footprintBytes,
      footprintStats,
      bytes,
      triangles,
    } = await call(queries, options);
    const construction = [];
    if (coverage) {
      for (let i = 0; i < runs; i++) {
        prof.begin();
        await call(seeds, { ...options, rebuild: true });
        const t = await prof.end();
        const gpu = (k) => t['compute:vm' + k]?.gpuMs ?? 0;
        construction.push({
          mips: gpu('First') + gpu('Reduce'),
          raster: gpu('Conservative') + gpu('CoverTiles'),
          tiles: gpu('CoverTiles'),
          ...(footprints
            ? {
                collection: t['compute:vfCollect']?.gpuMs ?? 0,
                large: t['compute:vfTiles']?.gpuMs ?? 0,
                resolve: t['compute:vfResolve']?.gpuMs ?? 0,
              }
            : {}),
        });
      }
      console.log('mips raster', name, triangles, JSON.stringify(construction));
    }
    control ??= r;
    const rates = groups.map((label, j) => {
      const group = r.slice(j * count, (j + 1) * count);
      let clear = 0,
        blocked = 0,
        falseClear = 0,
        falseBlock = 0,
        gained = 0,
        gainedWrong = 0,
        lost = 0;
      group.forEach((v, i) => {
        const prev = control[j * count + i];
        if (v.referenceVisibility !== prev.referenceVisibility)
          throw Error('Changed BVH control');
        clear += +(v.visibility === 1);
        blocked += +(v.visibility === 0);
        falseClear += +(v.visibility === 1 && !v.referenceVisibility);
        falseBlock += +(v.visibility === 0 && v.referenceVisibility);
        if (v.visibility === 1 && prev.visibility !== 1) {
          gained++;
          gainedWrong += +!v.referenceVisibility;
        }
        lost += +(prev.visibility === 1 && v.visibility !== 1);
      });
      return {
        label,
        clear,
        blocked,
        falseClear,
        falseBlock,
        gained,
        gainedWrong,
        lost,
      };
    });
    const classify = await measure(queries, options, ['Query']);
    checks.push({
      name,
      classify,
      rates,
      ...(coverage
        ? {
            construction,
            coverageBytes,
            triangles,
            footprintBytes,
            footprintStats,
            listCapacity: build.listCapacity,
            bytes,
          }
        : {}),
    });
    console.log('mips classifier', name, JSON.stringify(rates[0]));
    for (const mode of coverage
      ? ['squared']
      : name === 'combined'
        ? ['uniform', 'cosine', 'squared']
        : ['uniform', 'cosine']) {
      const params = { ...config, regions: { alignment: mode } };
      const warm = await call(seeds, params);
      const index = await measure(
        seeds,
        { ...config, regions: { alignment: mode, reindex: true } },
        ['AlignmentMap', 'RegionPrefix']
      );
      const timing = await measure(seeds, params, ['LinkPairs']);
      const map = new Uint8Array(
        await renderer.readBuffer(
          'Visibility alignment map',
          0,
          warm.regionTiles * 4
        )
      );
      let links = 0,
        total = 0,
        mass2 = 0;
      for (const w of map) {
        links += +(w > 0);
        total += w;
        mass2 += w * w;
      }
      let uniqueLinks;
      if (coverage) {
        const all = [];
        let k = 0;
        for (let side = 2; side <= 32; side *= 2) {
          const half = side / 2;
          const center = (x, w) =>
            x + Math.floor((Math.min(w - x, half) - 1) / 2);
          for (let y = 0; y < height; y += side)
            for (let x = 0; x < width; x += side)
              for (let j = 0; j < 4; j++, k++) {
                if (!map[k]) continue;
                const u = x + (j == 3 ? half : 0),
                  v = y + (j == 1 ? half : 0);
                const index = (a, b) =>
                  center(a, width) + width * center(b, height);
                const from = index(u, v),
                  to = index(u + (j < 2 ? half : 0), v + (j >= 2 ? half : 0));
                all.push({ from, to, k }, { from: to, to: from, k });
              }
        }
        if (k !== map.length || all.length !== 2 * links)
          throw Error('Unexpected link layout');
        const truth = [];
        for (let start = 0; start < all.length; start += 32768) {
          const inputs = all
            .slice(start, start + 32768)
            .map(({ from, to }) => ({
              a: points[from].p,
              b: points[to].p,
              normalA: points[from].n,
              normalB: points[to].n,
            }));
          const result = await call(inputs, {
            ...options,
            alignEndpoints: true,
          });
          truth.push(...result.results.map((v) => !!v.referenceVisibility));
        }
        originalLinks ??= new Map(
          all.map(({ k }, i) => [2 * k + (i % 2), truth[i]])
        );
        if (
          all.some(
            ({ k }, i) =>
              (!footprints || originalLinks.has(2 * k + (i % 2))) &&
              originalLinks.get(2 * k + (i % 2)) !== truth[i]
          )
        )
          throw Error('Link outside control or changed truth');
        uniqueLinks = {
          directed: all.length,
          ...(footprints
            ? {
                sharedVisible: all.filter(
                  ({ k }, i) => truth[i] && originalLinks.has(2 * k + (i % 2))
                ).length,
                added: all.filter(
                  ({ k }, i) => !originalLinks.has(2 * k + (i % 2))
                ).length,
              }
            : {}),
          blocked: truth.filter((v) => !v).length,
          ...metrics(all, points, scale, truth),
        };
        console.log('mips full links', name, JSON.stringify(uniqueLinks));
      }
      const pairs = warm.results.flatMap((v) => (v.pair ? [v.pair] : []));
      if (total !== warm.totalWeight || pairs.length !== (total ? count : 0))
        throw Error('Bad weight prefix');
      const inputs = pairs.map(({ from, to, probability }) => {
        if (!(probability > 0 && probability <= 0.5) || from === to)
          throw Error('Invalid proposal');
        const a = points[from],
          b = points[to];
        return { a: a.p, b: b.p, normalA: a.n, normalB: b.n };
      });
      const visible = inputs.length
        ? (
            await call(inputs, { ...options, alignEndpoints: true })
          ).results.map((v) => !!v.referenceVisibility)
        : [];
      const stat = {
        name,
        mode,
        links,
        total,
        uniqueLinks,
        effective: mass2 ? (total * total) / mass2 : 0,
        proposed: pairs.length,
        ...metrics(pairs, points, scale, visible),
        index,
        timing,
        bytes: warm.regionTiles * 4 + warm.regionWords * 8,
      };
      console.log(
        'mips aligned',
        name,
        mode,
        stat.links,
        stat.visible,
        stat.strong,
        stat.cosine,
        index.median,
        timing.median
      );
      results.push(stat);
    }
  }
  return { results, checks, runs, repeats };
}
