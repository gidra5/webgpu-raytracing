// Reproduce the performance-governed captures one workload at a time.
// Run the offline reference seeds separately, see docs/convergence/README.md.
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import {
  convergenceSeries,
  referenceCheckpoints,
} from './support/convergence-series.mjs';

const [which = 'dusk'] = process.argv.slice(2);
if (!['dusk', 'large', 'room'].includes(which))
  throw Error('Expected dusk, room or large');
const large = which === 'large',
  room = which === 'room';
const scene = large || room ? 'reference' : 'emerald-dusk';
const frames = large ? 96 : 128;
const width = large ? 2560 : 320,
  height = large ? 1440 : 180;
const opts = {
  gi: { enabled: true, bouncesDepth: 8 },
  meshLightSampling: 3,
  sampling: { method: 3 },
  performanceBudget: { enabled: true, targetFPS: 30, memoryMiB: 7680 },
  residuals: {
    imagePercent: 25,
    graphPercent: 1,
    bounces: 8,
    guidePercent: 25,
    reuse: true,
  },
  rayBudget: {
    unit: 'samples',
    scaling: 'fixed',
    fixed: 16384,
    integrateFilm: true,
  },
  pathCache: {
    percent: 10,
    adaptiveClusters: true,
    clustering: true,
    capacity: 4096,
    retention: 'material-balanced',
  },
};
if (large) {
  opts.residuals.imagePercent = 1;
  opts.performanceBudget.memoryMiB = 5200;
  opts.rayBudget.fixed = 65536;
}
const extra = large
  ? []
  : [
      { mode: 'shared-return', motion: true, settings: opts, seed: 42, frames },
      {
        mode: 'shared-control',
        settings: {
          ...opts,
          pathCache: { percent: 0 },
          residuals: { ...opts.residuals, graphPercent: 0 },
        },
        seed: 42,
        frames,
      },
    ];
const mode = large ? 'shared-stress' : 'shared-final';
const pose = process.env.CAMERA_FRAME ?? 'overview';
const series = convergenceSeries(scene, 'full', width, height, pose);
const directory = '.cache/convergence/' + series;
const references = referenceCheckpoints(pose).map(({ id }) => id);
if (!large) {
  for (const id of references)
    for (const extension of ['json', 'f32']) {
      const file = directory + '/' + id + '.' + extension;
      if (!existsSync(file)) throw Error('Missing reference input ' + file);
    }
}
const out =
  process.env.OUT ??
  '.cache/transport/' + which + (pose === 'overview' ? '' : '-' + pose);
function run(script, args, env, save = false) {
  const x = spawnSync(
    process.execPath,
    ['scripts/' + script + '.mjs', ...args],
    {
      stdio: ['ignore', save ? 'pipe' : 'inherit', 'inherit'],
      encoding: 'utf8',
      env: { ...process.env, ...env },
    }
  );
  if (x.error) throw x.error;
  if (x.status !== 0) throw Error(script + ' exited with status ' + x.status);
  return x.stdout;
}
// Start the no-graph control in its own browser so a shader/layout change
// cannot inherit driver allocations or feedback from the previous run.
function capture({ mode, settings, motion }, otherRuns) {
  run('measure-convergence', [scene, mode, '42', String(frames)], {
    SYNC: '1',
    WIDTH: String(width),
    HEIGHT: String(height),
    PROFILE: 'full',
    MOTION: motion ? '1' : '0',
    INTERVAL: large ? '0' : '4',
    SETTINGS: JSON.stringify(settings),
    EXTRA_RUNS: JSON.stringify(otherRuns),
    PATCH_PROBES: room ? '1' : '0',
  });
}
if (process.env.REPORT_ONLY !== '1') {
  if (process.env.CONTROL_ONLY !== '1')
    capture({ mode, settings: opts, motion: large }, extra.slice(0, 1));
  if (!large) capture(extra[1], []);
}
mkdirSync(out, { recursive: true });
const ids = [mode, ...extra.map((x) => x.mode)].map((x) => x + '-42-' + frames);
writeFileSync(
  out + '/timings.json',
  run(
    'transport-report',
    [directory, ...ids],
    { TRACE: out + '/frames.csv' },
    true
  )
);
if (!large) {
  const matched = run(
    'match-transport-time',
    [directory, ids[0], ids[2]],
    {},
    true
  );
  writeFileSync(out + '/matches.jsonl', matched);
  const captures = new Set();
  for (const group of matched
    .trim()
    .split('\n')
    .map((x) => JSON.parse(x))) {
    for (const p of group.points) captures.add(p.name);
  }
  for (const key of ids) {
    captures.add(key);
    captures.add(key.replace('-42-', '-raw-42-'));
  }
  run(
    'compare-convergence',
    [series, ...references, ...captures],
    { OUT: out },
    true
  );
}
