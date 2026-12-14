import {
  copyFile,
  readdir,
  readFile,
  writeFile,
  mkdir,
} from 'node:fs/promises';
import { join } from 'node:path';
import { createGzip } from 'node:zlib';
import { createWriteStream } from 'node:fs';
import { pipeline } from 'node:stream/promises';
import { once } from 'node:events';
const root = process.env.STACK_ROOT ?? '.cache/pass2';
const out = process.env.STACK_REPORT ?? 'docs/stack-lab';
const pattern = new RegExp(
  process.argv[2] ??
    '^(?:base|ties-.+|reuse-.+|screen[123]|packing-.|replay1|screen-.|chunks-.+|history-.+|matrix-.+|motion-.+|profile-.+|replay-.+|verify-.+)$'
);
await mkdir(out, { recursive: true });
function quantile(values, q = 0.5) {
  if (!values.length) return null;
  const sorted = values.slice().sort((a, b) => a - b);
  const pos = q * (sorted.length - 1),
    i = Math.floor(pos);
  return sorted[i] + (sorted[Math.ceil(pos)] - sorted[i]) * (pos - i);
}
const mean = (a) => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : null);
const skipped = [],
  residency = [],
  stageRows = [],
  spans = [],
  ranges = [],
  inputOptions = [],
  samples = [],
  regions = [],
  groups = [],
  audits = [],
  gzip = createGzip(),
  images = [];

const output = pipeline(
  gzip,
  createWriteStream(join(out, 'measurements.jsonl.gz'))
);
async function raw(row) {
  if (!gzip.write(JSON.stringify(row) + '\n')) await once(gzip, 'drain');
}
for (const run of (await readdir(root)).sort()) {
  if (!pattern.test(run)) continue;
  const result = await readFile(join(root, run, 'results.json'), 'utf8').then(
    JSON.parse,
    () => null
  );
  if (!result || result.errors?.length) continue;
  const config = await readFile(join(root, run, 'config.json'), 'utf8').then(
    JSON.parse,
    () => null
  );
  if (config) inputOptions.push({ run, ...config });
  const memory = await readFile(join(root, run, 'adapter.jsonl'), 'utf8').then(
    (t) => t.trim().split('\n').filter(Boolean).map(JSON.parse),
    () => []
  );
  for (const adapter of new Set(memory.map((m) => m.adapter))) {
    const records = memory.filter((m) => m.adapter === adapter);
    residency.push({
      run,
      adapter,
      samples: records.length,
      peakDedicatedMiB: Math.max(...records.map((m) => m.dedicated)) / 1048576,
      peakSharedMiB: Math.max(...records.map((m) => m.shared)) / 1048576,
    });
    await raw({ run, adapter, records });
  }
  const lines = (await readFile(join(root, run, 'progress.jsonl'), 'utf8'))
    .trim()
    .split('\n')
    .map(JSON.parse);
  for (const r of lines) {
    if (
      !r.timings &&
      !r.skipped &&
      !['trajectory', 'paired', 'timing', 'ready', 'loaded'].includes(r.phase)
    )
      continue;
    await raw({ run, browser: result.browser, ...r });
    const {
      sceneId,
      width,
      layers,
      local,
      chunkSize,
      variant,
      shade,
      policy,
      scale,
    } = r;
    const key = {
      run,
      sceneId,
      width,
      layers,
      local,
      chunkSize,
      variant,
      poolMiB: r.poolMiB,
    };
    if (r.skipped) {
      skipped.push({ run, ...r });
      continue;
    }
    if (r.phase === 'paired') {
      const { breakdown, ...row } = r;
      audits.push({ run, ...row });
      continue;
    }
    if (r.phase === 'trajectory' || r.phase === 'timing') {
      const frames = r.frames;
      const rmse = (k, x) =>
        quantile(frames.map((f) => f[k]?.[x]).filter((v) => v != null));
      const baseline = frames[0];
      for (const region of ['metal', 'glass', 'transition', 'silhouette']) {
        const observations = frames
          .map((f) => f.regions?.[region])
          .filter((f) => f?.count);
        if (!observations.length) continue;
        const scores = observations.map((f) => f.rmse).filter(Number.isFinite);
        regions.push({
          ...key,
          shade,
          policy,
          scale,
          region,
          steps: r.steps,
          frames: observations.length,
          pixels: observations.reduce((n, f) => n + f.count, 0),
          missing: observations.reduce((n, f) => n + f.missing, 0),
          median: quantile(scores),
          p95: quantile(scores, 0.95),
          temporal: quantile(
            observations.map((f) => f.temporal).filter(Number.isFinite)
          ),
        });
      }
      const wall = frames.map((f) => f.wallMs).filter(Number.isFinite);
      const time = frames.map((f) => f.gpuMs).filter(Number.isFinite);
      if (time.length) {
        const modes =
          frames[0].moving == null ? ['mixed'] : ['moving', 'still'];
        for (const mode of modes) {
          const block = frames.filter(
            (f) => mode === 'mixed' || f.moving === (mode === 'moving')
          );
          const measured = block
            .map((f) => f.spanGpuMs)
            .filter(Number.isFinite);
          const stage = (regex) =>
            mean(
              block.map((f) =>
                Object.entries(f.stages).reduce(
                  (acc, [n, s]) => acc + (regex.test(n) ? s.gpuMs : 0),
                  0
                )
              )
            );
          spans.push({
            ...key,
            shade,
            policy,
            scale,
            mode,
            warm: r.warm,
            n: block.length,
            passSum: mean(block.map((f) => f.gpuMs)),
            gpuSpan: mean(measured),
            spanMedian: quantile(measured),
            spanP95: quantile(measured, 0.95),
            spanMax: quantile(measured, 1),
            wall: mean(block.map((f) => f.wallMs)),
            geometry: stage(
              /chunk |Geometry fragment|Geometry stack|Stack reprojection|Geometry resolve/i
            ),
            classification: stage(
              /rescue(ClassifyCoverage|CompactCoverage|TraceCoverage)/
            ),
            trace: stage(/jobRun/),
            cull: stage(/chunk /i),
            raster: stage(/Geometry fragment/),
            resolve: stage(/Geometry stack|Geometry resolve/),
            msPerFrame: r.throughput?.find(
              (t) => mode === (t.motion ? 'moving' : 'still')
            )?.ms,
            peakMiB: Math.max(...block.map((f) => f.bytes)) / 1048576,
          });
        }
      }
      const sum = (k) => frames.reduce((n, f) => n + (f[k] ?? 0), 0);
      for (const stage of new Set(
        frames.flatMap((f) => Object.keys(f.stages ?? {}))
      )) {
        const times = frames
          .map((f) => f.stages?.[stage]?.gpuMs)
          .filter(Number.isFinite);
        stageRows.push({
          ...key,
          shade,
          policy,
          scale,
          stage,
          frames: times.length,
          median: quantile(times),
          p95: quantile(times, 0.95),
          worst: quantile(times, 1),
        });
      }
      images.push({
        admitted: sum('admitted'),
        lost: sum('lost'),
        updatesLost: sum('updates'),
        weightLost: sum('mass'),
        lostPaths: sum('lostPaths'),
        expiredAge: sum('expired') ? sum('ageSum') / sum('expired') : null,
        frozenAdmissions: frames
          .filter((f) => f.noAdmissions)
          .reduce((n, f) => n + (f.admitted ?? 0), 0),
        minCohort:
          frames[0].cohort != null
            ? Math.min(...frames.map((f) => f.cohort))
            : null,
        peakBytes: Math.max(...frames.map((f) => f.bytes)),
        worst: quantile(time, 1),
        ...key,
        shade,
        policy,
        scale,
        steps: r.steps,
        warm: r.warm,
        previewExposure: r.previewExposure ?? 1,
        initial: baseline.occupancy,
        last: frames.at(-1).occupancy,
        cohort: frames.at(-1).cohort,
        initialBytes: baseline.bytes,
        finalBytes: frames.at(-1).bytes,
        stackRMSE: rmse('stack', 'rmse'),
        stackTemporal: rmse('stack', 'temporal'),
        holes: rmse('stack', 'holes'),
        highContrast: rmse('stack', 'highContrastRMSE'),
        peelRMSE: rmse('sequential', 'rmse'),
        peelTemporal: rmse('sequential', 'temporal'),
        gpuMedian: quantile(time),
        p95: quantile(time, 0.95),
        wallMedian: quantile(wall),
        recovery: r.recovery,
        sustainedStillMs: r.throughput?.find((t) => !t.motion)?.ms,
        sustainedMotionMs: r.throughput?.find((t) => t.motion)?.ms,
        coverage: rmse('stack', 'coverage'),
        missingCoverage: rmse('stack', 'uncovered'),
        consecutive: rmse('stack', 'consecutive'),
        fps: wall.length ? 1000 / mean(wall) : null,
      });
      continue;
    }
    if (!r.timings) continue;
    const { timings, inspection, stages } = r;
    const counts = Object.keys(timings)
      .filter((k) => /^\d+-1$/.test(k))
      .map((k) => k.split('-')[0]);
    for (const steps of counts.length ? counts : ['motion']) {
      const metrics = Object.entries(timings)
        .filter(([k]) =>
          steps === 'motion'
            ? !/cold|stationary/.test(k)
            : k.startsWith(steps + '-')
        )
        .flatMap(([, a]) => a);
      const phases = Object.keys(inspection).filter(
        (p) => steps === 'motion' || p.startsWith(steps + '-')
      );
      const matches = phases.flatMap((p) => inspection[p]);
      const sum = (k) => matches.reduce((s, r) => s + (r[k] ?? 0), 0);
      const ratio = (a, b) => (b ? (100 * a) / b : null);
      const end = steps === 'motion' ? 'disocclusion' : steps + '-' + steps;
      const data = r.draws?.[end],
        stage = stages[end];
      const row = {
        ...key,
        steps,
        n: metrics.length,
        cold: quantile(timings.cold),
        median: quantile(metrics),
        p95: quantile(metrics, 0.95),
        worst: quantile(metrics, 1),
        MiB: (r.bytes - (r.validationBytes ?? 0)) / 1048576,
        scratch: r.increment / 1048576,
        persistent:
          (r.bytes - r.increment - (r.validationBytes ?? 0)) / 1048576,
        captured: phases.length,
        bandMiB: r.bandMiB,
        streamVisibility: r.streamVisibility,
        front: sum('front'),
        ...(matches[0]?.frontTies != null
          ? {
              frontTies: sum('frontTies'),
              frontCoverage: sum('frontCoverage'),
              frontDepth: sum('frontDepth'),
              maxDepthULP: Math.max(...matches.map((m) => m.maxDepthULP)),
            }
          : {}),
        gaps: sum('gaps'),
        confidenceOnly:
          matches[0]?.confidenceOnly != null ? sum('confidenceOnly') : null,
        frontPayload:
          matches[0]?.frontPayload != null ? sum('frontPayload') : null,
        deeperPayload:
          matches[0]?.deeperPayload != null ? sum('deeperPayload') : null,
        validationMiB: r.validationBytes ? r.validationBytes / 1048576 : null,
        truncatedPeak: Math.max(
          0,
          ...Object.values(r.draws ?? {}).map((d) => d.rounds?.[0]?.[3] ?? 0)
        ),
        poolLoss: Math.max(
          0,
          ...Object.values(r.draws ?? {}).map(
            (d) => d.atlasStats?.reduce((n, a) => n + (a.failed ?? 0), 0) ?? 0
          )
        ),
        scale: variant.includes('scale50')
          ? 0.5
          : variant.includes('scale875')
            ? 0.875
            : variant.includes('scale100')
              ? 1
              : 0.75,
        allRecall: ratio(sum('deeper') - sum('missing'), sum('deeper')),
        requestedRecall: ratio(sum('requestedMatches'), sum('requested')),
        missing: sum('missing'),
        redundant: sum('redundant'),
        submittedSlots: data?.triangles,
        overflow: data?.rounds?.[0]?.[2],
        truncated: data?.rounds?.[0]?.[3],
        cull: stage?.cull,
        collect: stage?.raster,
        resolve: stage?.resolve,
        init: stage?.init,
        worklist: stage?.worklist,
        setup: r.setupMs,
        firstSubmission: r.firstSubmissionMs,
        prep: r.cluster?.cpuMs,
        refit: r.cluster?.refitMs,
      };
      samples.push(row);
      for (const [i, a] of (data?.atlasStats ?? []).entries()) {
        const {
          rankError,
          hist,
          bins,
          occupancy,
          percentiles,
          byMaterial,
          tiles,
          ...rest
        } = a;
        const block = Number(variant.match(/(?:page|block)([248])/)?.[1] ?? 1);
        const inline = Math.max(0, a.fragments - a.rejected - a.extra);
        groups.push({
          culledChunks: a.inputChunks - a.submittedChunks,
          culledTriangles: a.inputTriangles - a.submittedTriangles,
          maxChainPagesLower: Math.ceil(a.maxExtras / block),
          occupancy2: hist[2] ?? 0,
          occupancy34: (hist[3] ?? 0) + (hist[4] ?? 0),
          occupancy58: hist.slice(5, 9).reduce((n, v) => n + v, 0),
          occupancy9Plus: hist.slice(9).reduce((n, v) => n + v, 0),
          writeMiB:
            ((inline + a.storedOverflow) * (8 + 64 * Number(local)) +
              4 * a.allocations) /
            1048576,
          unusedOverflow: a.poolPages * block - a.storedOverflow,
          fillPct: ratio(a.storedOverflow, a.allocations * block),
          ratioBoundsToHits: a.fragments
            ? a.projectedBounds / a.fragments
            : null,
          ...key,
          steps,
          atlas: ['main', 'auxiliary', 'secondary'][i],
          ...rest,
          rankExact: rankError?.[0],
          rankOffOne: rankError?.[1],
          p50: percentiles[0],
          p95: percentiles[1],
          p99: percentiles[2],
          opaque: byMaterial?.[0],
          constant: byMaterial?.[1],
          textured: byMaterial?.[2],
          simpleTiles: tiles?.[0],
          complexTiles: tiles?.[1],
        });
      }
    }
  }
}
async function save(name, rows) {
  if (!rows.length) return;
  const keys = [...new Set(rows.flatMap((r) => Object.keys(r)))];
  const format = (v) =>
    v == null
      ? ''
      : typeof v === 'number'
        ? Math.abs(v) < 1e-5
          ? v
          : +v.toFixed(7)
        : JSON.stringify(v);
  await writeFile(
    join(out, name + '.csv'),
    [
      keys.join(','),
      ...rows.map((r) => keys.map((k) => format(r[k])).join(',')),
    ].join('\n') + '\n'
  );
}
await writeFile(
  join(out, 'options.json'),
  JSON.stringify(inputOptions, null, 2) + '\n'
);
const attempts = await readFile(join(root, 'runs.jsonl'), 'utf8').then(
  (t) =>
    t
      .trim()
      .split('\n')
      .filter(Boolean)
      .map(JSON.parse)
      .filter((r) => pattern.test(r.name)),
  () => []
);
await save('attempts', attempts);
await save('skipped', skipped);
await save('adapters', residency);
await save('stages', stageRows);
await save('spans', spans);
await save('regions', regions);
await save('geometry', samples);
await save('atlas', groups);
await save('paired', audits);
await save('frames', images);
gzip.end();
await output;
for (const [name, src, tag] of [
  ['diffuse', 'verify-diffuse', 'lab-r3-thin-wide-short-split-block2'],
  ['preset', 'replay1', 'lab-wide-short'],
  [
    'return',
    'verify-cohort-ReplaceOldest-32',
    'lab-r3-thin-wide-short-split-sparse-scale50',
  ],
]) {
  const prefix =
      name === 'return'
        ? '512-8-0-preset-ReplaceOldest-'
        : '512-8-0-' + name + '-preset-',
    f = name === 'return' ? 39 : name === 'diffuse' ? 15 : 11;
  for (const id of ['stack', 'repeat', tag]) {
    for (const suffix of id === 'stack' ? [''] : ['', '-error']) {
      const path = join(root, src, prefix + id + '-' + f + suffix + '.png');
      if ((await readdir(root)).includes(src))
        await copyFile(
          path,
          join(
            out,
            name + '-' + (id === tag ? 'variant' : id) + suffix + '.png'
          )
        );
    }
  }
}
const visualRows = [];
for (const scene of ['emerald-day', 'bistro-exterior']) {
  for (const half of [false, true]) {
    const src =
      (scene === 'emerald-day' ? 'verify-exposure-' : 'verify-catalog-') +
      (half ? 'half-' : '') +
      scene;
    if (!images.some((r) => r.run === src && r.variant === 'repeat')) continue;
    const folder = join(root, src);
    const tag =
      'lab-r3-thin-wide-short-split-sparse' + (half ? '-scale50' : '');
    const row = [scene, half ? '0.5' : '0.75'];
    for (const [key, label] of [
      ['stack', 'Stack'],
      [tag, 'Sparse'],
      [tag + '-error', 'Sparse error'],
      ['repeat-error', 'Repeat error'],
    ]) {
      const name =
        scene +
        '-' +
        (half ? 50 : 75) +
        '-' +
        label.replaceAll(' ', '-') +
        '.png';
      await copyFile(
        join(
          folder,
          '512-8-0-preset-preset-' +
            key.replace(/-error$/, '') +
            (key.endsWith('-error') ? '-39-error.png' : '-39.png')
        ),
        join(out, name)
      );
      row.push('![' + label + '](' + name + ')');
    }
    visualRows.push(row);
  }
}
const eligible = samples.filter(
  (r) =>
    r.sceneId === 'emerald-day' &&
    r.width === 2560 &&
    r.layers === 8 &&
    !r.local &&
    r.captured &&
    !r.front &&
    !r.gaps &&
    r.steps === '8' &&
    r.n >= 24 &&
    !['screen3', 'verify-sparse-emerald'].includes(r.run) &&
    !r.truncatedPeak &&
    !r.poolLoss &&
    !r.frontPayload &&
    !r.deeperPayload
);
for (const key of ['allRecall', 'requestedRecall'])
  for (const level of [99.8, 99, 98, 97]) {
    const shortlist = eligible.filter(
      (r) => r.variant !== 'sequential' && r[key] >= level
    );
    const best = shortlist.sort((a, b) => a.median - b.median)[0],
      small = shortlist.sort((a, b) => a.MiB - b.MiB)[0];
    if (best)
      ranges.push({
        metric: key,
        threshold: level,
        variant: best.variant,
        run: best.run,
        median: best.median,
        p95: best.p95,
        MiB: best.MiB,
        recall: best[key],
        lowestMemory: small.variant,
        smallRun: small.run,
        smallMiB: small.MiB,
        smallMedian: small.median,
      });
    if (best)
      console.log(
        key,
        level,
        best.variant,
        best.median.toFixed(2),
        small.variant,
        small.MiB.toFixed(1)
      );
  }
console.log({
  geometry: samples.length,
  atlas: groups.length,
  paired: audits.length,
  profiles: images.length,
});

await save('tiers', ranges);

const fmt = (n, p = 2) => (Number.isFinite(n) ? n.toFixed(p) : '–');
const pct = (n, p = 2) => (n == null ? '–' : fmt(n * 100, p) + '%');
function table(headers, rows) {
  if (!rows.length) return '';
  return (
    [headers, headers.map(() => '---'), ...rows]
      .map((cols) => '| ' + cols.join(' | ') + ' |')
      .join('\n') + '\n'
  );
}
const rows = [];
for (const r of samples.filter(
  (s) => s.run.startsWith('matrix-') || s.run.startsWith('motion-')
)) {
  if (r.variant !== 'compactStack1') continue;
  const group = samples.filter(
    (s) => s.run === r.run && s.width === r.width && s.layers === r.layers
  );
  const candidates = group.filter(
    (s) =>
      s.variant !== 'sequential' &&
      s.captured &&
      s.requestedRecall >= 97 &&
      !s.front &&
      !s.gaps &&
      !s.truncatedPeak &&
      !s.poolLoss &&
      !s.deeperPayload &&
      !s.frontPayload
  );
  const best = candidates.sort((a, b) => a.median - b.median)[0];
  const low = candidates.sort((a, b) => a.MiB - b.MiB)[0];
  rows.push([
    r.run,
    r.width,
    r.layers,
    fmt(r.median),
    best?.variant ?? '–',
    fmt(best?.median),
    fmt(best?.p95),
    fmt(best?.requestedRecall, 3),
    low?.variant ?? '–',
    fmt(low?.MiB, 0),
  ]);
}
const trajectories = [];
for (const r of images.filter(
  (r) => r.variant.startsWith('lab') && r.initial
)) {
  const same = (a) =>
    ['run', 'width', 'layers', 'local', 'policy', 'shade', 'scale'].every(
      (k) => a[k] === r[k]
    );
  const pair = audits.find((a) => same(a) && a.variant === r.variant);
  const repeat = images.find((a) => same(a) && a.variant === 'repeat');
  const stack = images.find((a) => same(a) && a.variant === 'stack');
  trajectories.push([
    r.run,
    r.width,
    r.layers,
    r.shade,
    r.policy,
    r.variant,
    pct(pair?.success, 3),
    pair?.evicted ?? '–',
    pair?.recovered ?? '–',
    pct(stack?.cohort / stack?.initial),
    pct(r.cohort / r.initial),
    pct(repeat?.stackRMSE),
    pct(r.stackRMSE),
    pct(r.stackTemporal),
    r.recovery ?? '–',
  ]);
}
const timing = images
  .filter((r) => r.gpuMedian != null)
  .map((r) => [
    r.run,
    r.width,
    r.layers,
    r.shade,
    r.variant,
    fmt(r.gpuMedian),
    fmt(r.p95),
    fmt(r.worst),
    fmt(r.sustainedStillMs),
    fmt(r.sustainedMotionMs),
    fmt(r.initialBytes / 1048576, 1),
    fmt(r.peakBytes / 1048576, 1),
  ]);
const section = (title, body) =>
  body ? '## ' + title + '\n\n' + body + '\n' : '';
const cohortWinners = [];
for (const r of audits.filter((r) => r.variant === 'repeat')) {
  const group = audits.filter(
    (a) =>
      a.run === r.run &&
      a.width === r.width &&
      a.layers === r.layers &&
      a.shade === r.shade &&
      a.policy === r.policy &&
      a.scale === r.scale &&
      a.variant.startsWith('lab')
  );
  if (!group.length) continue;
  const best = group.reduce((a, b) => (b.retained > a.retained ? b : a));
  const worst = group.reduce((a, b) => (b.evicted > a.evicted ? b : a));
  cohortWinners.push([
    r.run,
    r.width,
    r.layers,
    r.shade,
    r.policy,
    group.length,
    best.variant,
    group.filter((g) => g.retained === best.retained).length,
    best.retained - r.retained,
    best.evicted,
    best.recovered,
    worst.variant,
    worst.evicted,
  ]);
}
const hdrRows = [];
const pairedPreviews = [];
for (const r of audits.filter(
  (a) => a.stackRMSE != null && a.variant.startsWith('lab')
)) {
  const repeat = audits.find(
    (a) => a.run === r.run && a.shade === r.shade && a.variant === 'repeat'
  );
  hdrRows.push([
    r.run,
    r.shade,
    r.variant,
    pct(r.success, 3),
    r.evicted,
    r.recovered,
    r.uncovered,
    pct(repeat?.stackRMSE, 4),
    pct(r.stackRMSE, 4),
    pct(r.peelRMSE, 4),
  ]);
  if (
    !r.run.startsWith('verify-hdr-') ||
    r.shade !== 'preset' ||
    r.sceneId !== 'emerald-day' ||
    r.scale !== 0.75 ||
    !(r.variant === 'lab+double' || r.variant.endsWith('+sparse'))
  )
    continue;
  const names = [];
  for (const key of [
    'stack',
    r.variant,
    r.variant + '-error',
    'repeat-error',
  ]) {
    const file =
      'paired-512-8-0-preset-preset-' + key.replaceAll('+', '-') + '.png';
    await copyFile(join(root, r.run, file), join(out, file));
    names.push('![' + key + '](' + file + ')');
  }
  pairedPreviews.push([r.variant, ...names]);
}
const summary = [
  '# Benchmark results\n',
  samples.length +
    ' geometry rows, ' +
    audits.length +
    ' paired migrations, ' +
    (images.length - timing.length) +
    ' trajectories, ' +
    timing.length +
    ' timing profiles and ' +
    skipped.length +
    ' memory skips. Only runs with successful completion are included.\n',
  section(
    'Scaled Stack with relaxed depth ties at 1440p and eight layers',
    table(
      [
        'Scene',
        'Writer',
        'Median ms',
        'P95 ms',
        'Deeper recall %',
        'Front coverage changes',
        'Equal-depth ties',
        'Depth changes',
        'Max float32 steps',
      ],
      samples
        .filter(
          (r) => r.run.startsWith('reuse-direct-') && r.variant !== 'sequential'
        )
        .map((r) => [
          r.sceneId,
          r.variant.includes('+slack50')
            ? 'Clustered + 1.50× overflow cutoff'
            : r.variant.includes('+spillonly')
              ? 'Clustered + 1.08× overflow cutoff'
              : r.variant.includes('+split')
                ? 'Clustered, split, reduced rescans'
                : 'Previous scaled Stack',
          fmt(r.median),
          fmt(r.p95),
          fmt(r.requestedRecall, 3),
          r.frontCoverage,
          r.frontTies,
          r.frontDepth,
          r.maxDepthULP,
        ])
    )
  ),
  section(
    'Emerald 1440p at eight layers with exact front matches',
    table(
      [
        'Scope',
        'Minimum recall %',
        'Fastest',
        'Median ms',
        'P95 ms',
        'Lowest measured memory',
        'MiB',
      ],
      ranges.map((r) => [
        r.metric,
        r.threshold,
        r.variant,
        fmt(r.median),
        fmt(r.p95),
        r.lowestMemory,
        fmt(r.smallMiB, 1),
      ])
    )
  ),
  section(
    'Single migration with the same cached radiance',
    table(
      [
        'Run',
        'Shading',
        'Variant',
        'Survival',
        'Extra losses',
        'Recovered',
        'New holes',
        'Repeat vs Stack',
        'vs Stack',
        'vs peel',
      ],
      hdrRows
    )
  ),
  section(
    'Emerald after one migration with no new samples',
    table(
      ['Variant', 'Stack', 'Candidate', 'Absolute error', 'Repeat error'],
      pairedPreviews
    )
  ),
  section(
    'Paired migration and return trajectories',
    table(
      [
        'Run',
        'Width',
        'K',
        'Shading',
        'Policy',
        'Variant',
        'Survival',
        'Extra losses',
        'Recovered',
        'Stack cohort left',
        'Variant cohort left',
        'Repeat RMSE',
        'Variant RMSE',
        'Temporal RMSE',
        'Frames to coverage recovery',
      ],
      trajectories
    )
  ),
  section(
    'Migration-only comparison from identical inputs',
    table(
      [
        'Run',
        'Width',
        'K',
        'Shading',
        'Policy',
        'Candidates',
        'Highest survival (first equal)',
        'Tied',
        'Net vs repeat',
        'Lost vs Stack',
        'Recovered vs Stack',
        'Most evictions',
        'Lost vs Stack',
      ],
      cohortWinners
    )
  ),
  section(
    'After returning to the original view with the scene preset',
    table(
      ['Scene', 'Scale', 'Stack', 'Sparse', 'Absolute error', 'Repeat error'],
      visualRows
    )
  ),
  section(
    'Integrated timing after warm-up',
    table(
      [
        'Run',
        'Width',
        'K',
        'Shading',
        'Variant',
        'GPU median ms',
        'P95',
        'Max',
        'Still ms/frame',
        'Moving ms/frame',
        'Initial MiB',
        'Peak MiB',
      ],
      timing
    )
  ),
  section(
    'Camera sweeps at 97% requested recall or higher',
    table(
      [
        'Run',
        'Width',
        'K',
        'Stack ms',
        'Fastest',
        'Median ms',
        'P95',
        'Requested %',
        'Lowest memory',
        'MiB',
      ],
      rows
    )
  ),
  'Each cohort is the set present on the first frame of a separate live trajectory. Survival and additional losses use the common checkpoint instead. Error values are medians over frames against Stack. A dash means a value was unavailable or coverage had not recovered by the final capture. Review the full CSV files for stage, coverage and recall details.\n',
];
await writeFile(join(out, 'results.md'), summary.join('\n'));
