// Paired offline trials. Keep linear checkpoints local and publish no new PNGs.
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import {
  convergenceSeries,
  referenceCheckpoints,
} from './support/convergence-series.mjs';

const scene = process.argv[2] ?? 'reference';
if (!['reference', 'emerald-dusk'].includes(scene))
  throw Error('Unknown scene');
const pose = process.env.CAMERA_FRAME ?? 'overview';
const series = convergenceSeries(scene, 'full', 320, 180, pose);
const output =
  '.cache/transport/' +
  scene +
  '-area' +
  (pose === 'overview' ? '' : '-' + pose);
const seeds = [137, 719];
const frames = 64;
const modes = ['area-sobol', 'area-control', 'ris-verify'];
function run(script, args, env) {
  const r = spawnSync(
    process.execPath,
    ['scripts/' + script + '.mjs', ...args],
    {
      stdio: 'inherit',
      env: { ...process.env, ...env },
    }
  );
  if (r.error) throw r.error;
  if (r.status !== 0) throw Error(script + ' failed');
}
const references = referenceCheckpoints(pose).map(({ id }) => id);
for (const id of references) {
  for (const ext of ['json', 'f32']) {
    const file = '.cache/convergence/' + series + '/' + id + '.' + ext;
    if (!existsSync(file))
      throw Error(
        'Missing ' +
          file +
          '. Generate both offline seeds as described in docs/convergence/README.md.'
      );
  }
}
const ids = [];
for (const mode of modes) {
  if (process.env.REPORT_ONLY !== '1')
    run('measure-convergence', [scene, mode, seeds[0], frames], {
      WIDTH: '320',
      HEIGHT: '180',
      PROFILE: 'full',
      MOTION: '0',
      SETTINGS: '{}',
      EXTRA_RUNS: JSON.stringify([
        { mode, seed: seeds[1], frames, settings: {} },
      ]),
    });
  for (const seed of seeds)
    for (const n of [8, 16, 32, frames]) ids.push([mode, seed, n].join('-'));
}
run('compare-convergence', [series, ...references, ...ids], {
  OUT: output,
});
const { checkpoints } = JSON.parse(
  readFileSync(output + '/metrics.json', 'utf8')
);
for (const mode of modes) {
  for (const seed of seeds) {
    const at = (n) => checkpoints[[mode, seed, n].join('-')];
    const x = at(frames);
    console.log(mode, seed, {
      warmMsPerSample: (x.ms - at(8).ms) / (frames - 8),
      linear: x.linearRelativeRMSE,
      display: x.displayRMSE,
      visibleExcess: x.visibleExcess,
    });
  }
}
