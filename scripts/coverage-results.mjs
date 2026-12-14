import { readFileSync, writeFileSync } from 'node:fs';
if (process.argv.includes('--native')) {
  const rows = [
    'mode,frame,moving,packMs,traceMs,classifyMs,frameGpuSpanMs,wallMs,trackedBytes',
  ];
  const runs = ['inline', 'native'].map((mode) => {
    const {
      results: [run],
      errors,
    } = JSON.parse(
      readFileSync('.cache/coverage-' + mode + '/results.json', 'utf8')
    );
    if (errors.length || run.frames.length !== 32 || run.warm !== 72)
      throw Error('Incomplete ' + mode + ' run');
    const avg = (a) => +(a.reduce((s, n) => s + n, 0) / a.length).toFixed(3);
    const frames = run.frames.map((f) => {
      const ms = (k) => f.stages['compute:rescue' + k]?.gpuMs;
      const pack = ms('CompactCoverage') ?? 0;
      const trace =
        mode === 'inline' ? ms('ClassifyCoverage') : ms('TraceCoverage');
      if (!(trace > 0) || (mode === 'native') !== pack > 0)
        throw Error('Unexpected classifier for ' + mode);
      rows.push(
        [
          mode,
          f.f,
          f.moving,
          pack,
          trace,
          pack + trace,
          f.spanGpuMs,
          f.wallMs,
          f.bytes,
        ].join(',')
      );
      return { ...f, classify: pack + trace };
    });
    for (const { motion, ms, bytes } of run.throughput) {
      const set = frames.filter((f) => f.moving === motion);
      console.log(mode, motion ? 'moving' : 'still', {
        classifier: avg(set.map((f) => f.classify)),
        gpuSpan: avg(set.map((f) => f.spanGpuMs)),
        throughputMs: ms,
        bytes,
      });
    }
    return frames.map(({ f, moving, seed, frame }) => [f, moving, seed, frame]);
  });
  if (JSON.stringify(runs[0]) !== JSON.stringify(runs[1]))
    throw Error('Frame sequences differ');
  writeFileSync('.cache/coverage-native/frames.csv', rows.join('\n') + '\n');
  process.exit(0);
}
const production = process.argv.includes('--production');
const guards = process.argv.includes('--guards');
const dir = production
  ? '.cache/coverage-production/'
  : guards
    ? '.cache/coverage-guards/'
    : '.cache/coverage-sweep/';
const {
  results: [{ frames }],
  errors,
} = JSON.parse(readFileSync(dir + 'results.json', 'utf8'));
if (errors.length || frames.length !== 32) throw Error('Incomplete run');
const names = Object.keys(frames[0].matrices);

const csv = [
  'mode,variant,accuracyFrames,queries,frontFalsePositive,frontFalseNegative,frontFPRpct,frontFNRpct,wrongAmongFrontPct,exactLayerRecallPct,wrongRank,allLayersFalsePositive,allLayersFalseNegative,classifierMeanMs,medianMs,meanPairedSavingsPct,queuePct,fallbackMeanMs,timingFrames',
];
const timing = ['frame,motion,baselineMs,' + names.join(',')];
const pct = (a, b) => +((100 * a) / b).toFixed(5);
const sum = (a) => a.reduce((s, n) => s + n, 0);
const key = (a) =>
  Array.from({ length: 9 }, (_, i) => sum(a.slice(9 * i, 9 * i + 9))).join(',');
const ms = (f, k) => f.stages['compute:' + k]?.gpuMs;
function cost(f, n) {
  const base =
      n === 'Production' ? ms(f, 'rescueCompactCoverage') : ms(f, 'cov' + n),
    tail =
      n === 'Production'
        ? ms(f, 'rescueTraceCoverage')
        : n.startsWith('Queue')
          ? ms(f, 'trace' + n)
          : 0;
  if (!(base > 0 && tail >= 0))
    throw Error(
      'Missing ' +
        n +
        ' ' +
        JSON.stringify(
          Object.keys(f.stages).filter((k) => /cov|trace|Classify/.test(k))
        )
    );
  return base + tail;
}
const ref = (f) => ms(f, 'rescueClassifyCoverage');
for (const f of frames) {
  if (!ref(f) || !sum(f.matrices[names[0]])) throw Error('No baseline');
  const truth = key(f.matrices[names[0]]);
  for (const name of names) {
    if (
      name === 'Production' &&
      f.matrices[name].some((v, i) => v > 0 && i % 10 !== 0)
    )
      throw Error(
        'Compacted coverage changed layer assignments at frame ' + f.f
      );
    if (key(f.matrices[name]) !== truth)
      throw Error('reference set mismatch ' + name);
    if (
      ['QueueAll', 'Reuse'].includes(name) &&
      f.matrices[name].some((v, i) => v > 0 && i % 10 !== 0)
    )
      console.warn('Unexpected nonzero error', name, f.f);
  }
  if (guards && f.queues.QueueAll !== sum(f.matrices.QueueAll))
    throw Error('Missing fallback queries');
  for (const [a, b] of [
    ['Hybrid', 'Queue'],
    ['HybridRank', 'QueueRank'],
  ])
    if (f.matrices[a] && f.matrices[a].some((v, i) => f.matrices[b][i] !== v))
      throw Error('Queue and inline matrices differ on ' + a + ' frame ' + f.f);
  if (!Object.keys(f.hdr).length)
    timing.push(
      [f.f, f.moving, ref(f), ...names.map((n) => cost(f, n))].join(',')
    );
}
for (const mode of ['all', 'moving', 'still']) {
  const set = frames.filter(
    (f) => mode === 'all' || f.moving === (mode === 'moving')
  );
  const timed = set.filter((f) => !Object.keys(f.hdr).length);
  const avg = (a) => +(sum(a) / a.length).toFixed(4);
  console.log(mode, 'BVH', avg(timed.map(ref)));
  for (const name of names) {
    const a = Array.from({ length: 81 }, (_, i) =>
      sum(set.map((f) => f.matrices[name][i]))
    );
    const count = (pred) =>
      sum(a.filter((_, i) => pred(Math.floor(i / 9), i % 9)));
    const total = sum(a),
      front = count((x, y) => x === 0),
      pos = count((x, y) => y === 0),
      fp = count((x, y) => x !== 0 && y === 0),
      fn = count((x, y) => x === 0 && y !== 0);
    const rank = count((x, y) => x < 8 && y < 8 && x !== y),
      miss = count((x, y) => x < 8 && y === 8),
      extra = count((x, y) => x === 8 && y < 8);
    const recall = pct(
      count((x, y) => x < 8 && y === x),
      count((x) => x < 8)
    );
    const queue =
      name === 'Production' ? total : sum(set.map((f) => f.queues[name] || 0));
    const times = timed.map((f) => cost(f, name)).sort((a, b) => a - b);
    const median = avg(times.slice(timed.length / 2 - 1, timed.length / 2 + 1));
    const row = [
      mode,
      name,
      set.length,
      total,
      fp,
      fn,
      pct(fp, total - front),
      pct(fn, front),
      pct(fp, pos),
      recall,
      rank,
      extra,
      miss,
      avg(times),
      median,
      pct(sum(timed.map(ref)) - sum(times), sum(timed.map(ref))),
      pct(queue, total),
      avg(
        timed.map(
          (f) =>
            ms(
              f,
              name === 'Production' ? 'rescueTraceCoverage' : 'trace' + name
            ) || 0
        )
      ),
      timed.length,
    ];
    csv.push(row.join(','));
    console.log(name, ...row.slice(6, 10), ...row.slice(13));
  }
}
writeFileSync(dir + 'rates.csv', csv.join('\n'));
writeFileSync(dir + 'times.csv', timing.join('\n'));
const images = frames.filter((f) => Object.keys(f.hdr).length);
if (images.length !== 4) throw Error('Missing capture');
const data = [
  'frame,moving,variant,normalizedRmsePct,edgeRmsePct,uncovered,holes,coveragePct',
];
for (const f of images)
  for (const [name, h] of Object.entries(f.hdr)) {
    data.push(
      [
        f.f,
        f.moving,
        name,
        100 * h.rmse,
        100 * h.highContrastRMSE,
        h.uncovered,
        h.holes,
        100 * h.coverage,
      ].join(',')
    );
  }
writeFileSync(dir + 'images.csv', data.join('\n'));
for (const n of Object.keys(images[0].hdr)) {
  const scores = images.map((f) => f.hdr[n]);
  console.log(
    n,
    'mean HDR %, max %, uncovered, holes',
    ...['rmse', 'max', 'uncovered', 'holes'].map((k) =>
      k === 'max'
        ? Math.max(...scores.map((s) => s.rmse)) * 100
        : (sum(scores.map((s) => s[k])) / scores.length) *
          (k === 'rmse' ? 100 : 1)
    )
  );
}

const descriptions = {
  Production: 'Production compacted BVH',
  QueueAll: 'Queue every query for full BVH classification',
  QueueId: 'Accept center ID matches',
  QueueCross: 'Uniform cross + target verification',
  QueueVote: 'Triangle majority + target and blocker tests',
  QueuePlane: 'Plane majority + target and blocker tests',
  QueueCenter: 'Center ID + target and blocker tests',
  QueueWide: 'Any matching ID or plane majority, verify target and blockers',
  QueueLookup: 'First matching ID among eight layers, BVH if absent',
  QueueNoPlane: 'Rank9 + compacted fallback, no plane prefilter',
  Id: 'Same triangle and instance at pixel center',
  Coplanar: 'Id + same instance on a coplanar triangle',
  Across: 'Coplanar + compatible depth and normal on another instance',
  Neighbors: 'Across + any neighbor with matching face and instance',
  Cross: 'Center and four axial neighbors match',
  Vote: 'Five of nine match the triangle and instance',
  Object: 'Five of nine match only the instance',
  Plane: 'Five of nine match the instance and plane',
  Target: 'Vote + verify target intersection, side and alpha',
  Block: 'Target + test competing front triangles',
  Prefilter: 'Block + skip candidates whose plane is behind the point',
  CheckedNeighbors: 'Neighbors + target and blocker tests',
  CenterBlock: 'Id + target and blocker tests',
  Lookup: 'First matching ID down the eight scaled layers',
  Rank: 'Count distinct nearer hits along the eight layers',
  Rank9: 'Rank using a 3×3 neighborhood per layer',
  Rank9Plane: 'Rank9 + plane-depth prefilter',
  Hybrid:
    'Any matching ID or plane majority, verify target and blockers, BVH on uncertainty',
  HybridPlane: 'Hybrid + plane-depth prefilter',
  HybridRank: 'Rank9Plane + BVH on uncertainty',
  Queue: 'Hybrid with compacted BVH fallback',
  QueueRank: 'HybridRank with compacted BVH fallback',
  Reuse:
    'Reuse previous classification on static frames, trace new samples and changes',
};
const rows = csv.slice(1).map((r) => r.split(','));
const summary = [
  '| Variant | Change | Moving ms | Still ms | Front FP % | Front FN % | Correct layer % | HDR error % |',
  '|---|---|---:|---:|---:|---:|---:|---:|',
];
const fmt = (x) =>
  Number(x) > 0 && Number(x) < 0.0005 ? '<0.001' : Number(x).toFixed(3);
const get = (n, m) => rows.find((r) => r[0] === m && r[1] === n);
const refMean = (m) => {
  const v = frames
    .filter((f) => f.moving === m && !Object.keys(f.hdr).length)
    .map(ref);
  return fmt(sum(v) / v.length);
};
summary.push(
  [
    '',
    'BVH',
    'Full classification',
    refMean(true),
    refMean(false),
    0,
    0,
    100,
    0,
    '',
  ].join('|')
);
for (const n of names) {
  const row = get(n, 'all');
  const hdr = images[0].hdr[n]
    ? fmt(sum(images.map((f) => 100 * f.hdr[n].rmse)) / images.length)
    : '—';
  summary.push(
    [
      '',
      n,
      descriptions[n],
      ...[
        get(n, 'moving')[13],
        get(n, 'still')[13],
        row[6],
        row[7],
        row[9],
      ].map(fmt),
      hdr,
      '',
    ].join('|')
  );
}
writeFileSync(dir + 'table.md', summary.join('\n') + '\n');
