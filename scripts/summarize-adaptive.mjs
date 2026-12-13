// Usage: node scripts/summarize-adaptive.mjs .cache/run-a .cache/run-b > results.csv
// Later inputs replace the same scene, resolution, layer count and method.
import { readFile } from 'node:fs/promises';
if (process.argv[2] === '--frames') {
  console.log(
    'scene,width,height,layers,visibility,mode,run,phase,sampleIndex,seed,gpuMs,relativeRMSE,temporalRMSE,channelsOverPointOne,finalRecords,finalSurvivors'
  );
  const poses = [
    'initial',
    'translation',
    'rotation',
    'rapid',
    'disocclusion',
    'stationary',
  ];
  for (const path of process.argv.slice(3)) {
    const { results } = JSON.parse(
      await readFile(path + '/results.json', 'utf8')
    );
    for (const [run, r] of results.entries())
      for (const f of r.frames)
        console.log(
          [
            r.sceneId,
            r.width,
            r.height,
            r.layers,
            +r.local,
            r.mode,
            run,
            poses[f.f],
            f.sampleIndex,
            f.seed,
            f.gpuMs,
            f.relativeRMSE,
            f.temporalRMSE,
            f.channelsOverPointOne,
            r.retained,
            r.survivors,
          ].join(',')
        );
  }
  process.exitCode = 0;
} else {
  const results = new Map();
  for (const path of process.argv.slice(2)) {
    const { results: rows } = JSON.parse(
      await readFile(path + '/results.json', 'utf8')
    );
    for (const r of rows) {
      const key = [
        r.sceneId,
        r.width,
        r.height,
        r.layers,
        +r.local,
        r.mode,
        r.rows ?? 1,
        r.chunkSize ?? 64,
        r.variant ??
          (r.mode === 'baseline'
            ? 'sequential'
            : r.mode.endsWith('2')
              ? 'localExact'
              : 'local2'),
        Object.keys(r.timings ?? {})
          .filter((phase) => /^\d+-1$/.test(phase))
          .map((phase) => phase.split('-')[0])
          .join('|'),
      ];
      results.set(key.join(','), r);
    }
  }
  const median = (a) => {
    const s = [...a].sort((a, b) => a - b);
    return (s[Math.floor(s.length / 2)] + s[Math.ceil(s.length / 2) - 1]) / 2;
  };
  const stages = [
    'init',
    'cull',
    'raster',
    'compaction',
    'materialize',
    'capture',
    'refinement',
    'fallback',
    'resolve',
  ];
  const columns = [
    'scene',
    'width',
    'height',
    'layers',
    'visibility',
    'mode',
    'atlasRows',
    'chunkSize',
    'variant',
    'sweepSteps',
    'phase',
    'status',
    'estimatedMiB',
    'buildMiB',
    'adaptiveMiB',
    'samples',
    'medianMs',
    'minMs',
    'maxMs',
    ...stages.map((s) => s + 'Ms'),
    'submittedTriangleSlots',
    'materializedTriangleSlots',
    'streamOverflows',
    'differencesFromFull',
    'visitedPerRound',
    'unresolvedPerRound',
    'fallbackPerRound',
    'spillExhaustedBinsPerRound',
    'stackOccupiedPixels',
    'stackLinkedPixels',
    'stackExtraFragments',
    'stackTruncatedPixels',
    'frontErrors',
    'indexErrors',
    'orderErrors',
    'deeper',
    'missing',
    'redundant',
    'recall',
    'requested',
    'requestedMatches',
    'requestedRecall',
  ];
  console.log(columns.join(','));
  for (const [key, r] of results) {
    if (r.skipped) {
      console.log(
        [
          key,
          '',
          r.skipped,
          r.estimatedMiB.toFixed(1),
          ...Array(columns.length - columns.indexOf('buildMiB')).fill(''),
        ].join(',')
      );
      continue;
    }
    for (const [phase, samples] of Object.entries(r.timings)) {
      const inspection = r.inspection[phase];
      const sums = [
        'front',
        'different',
        'gaps',
        'deeper',
        'missing',
        'redundant',
      ].map((field) => inspection?.reduce((s, v) => s + v[field], 0));
      const requested = inspection?.reduce((s, v) => s + (v.requested ?? 0), 0);
      const matches = inspection?.reduce(
        (s, v) => s + (v.requestedMatches ?? 0),
        0
      );
      const stack = /^compact(?:Stack|Wide)1$/.test(r.variant);
      const rounds = stack ? undefined : r.draws[phase]?.rounds;
      const row = [
        key,
        phase,
        r.fallback?.length ? 'renderer fallback' : 'ran',
        '',
        r.bytes / 1048576,
        r.increment / 1048576,
        samples.length,
        median(samples),
        Math.min(...samples),
        Math.max(...samples),
        ...stages.map((s) => r.stages[phase]?.[s]),
        r.draws[phase]?.triangles,
        r.draws[phase]?.byPass?.['Adaptive initial materialize round 0'],
        r.draws[phase]?.streamOverflows,
        r.controlDifferences?.[phase],
        ...[0, 1, 2].map((i) => rounds?.map((v) => v[i]).join('|')),
        rounds?.[0]?.length > 3 ? rounds.map((v) => v[3]).join('|') : '',
        ...[0, 1, 2, 3].map((i) =>
          stack ? r.draws[phase]?.rounds?.[0]?.[i] : undefined
        ),
        ...sums,
        sums[3] ? 1 - sums[4] / sums[3] : undefined,
        requested || undefined,
        requested ? matches : undefined,
        requested ? matches / requested : undefined,
      ];
      console.log(
        row
          .map((x) => (typeof x === 'number' ? Math.round(x * 1e6) / 1e6 : x))
          .join(',')
      );
    }
  }
}
