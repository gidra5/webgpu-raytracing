import { spawn } from 'node:child_process';
import { mkdir, readFile, writeFile, readdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import { createHash } from 'node:crypto';

async function sourceSignature() {
  const hash = createHash('sha256');
  async function directory(path) {
    for (const entry of (await readdir(path, { withFileTypes: true })).sort(
      (a, b) => a.name.localeCompare(b.name)
    )) {
      const target = `${path}/${entry.name}`;
      if (entry.isDirectory()) await directory(target);
      else {
        hash.update(target);
        hash.update(await readFile(target));
      }
    }
  }
  await directory('src');
  await directory('scripts');
  for (const path of [
    'package.json',
    'vite.config.ts',
    'assets/catalog.json',
  ]) {
    hash.update(path);
    hash.update(await readFile(path));
  }
  return hash.digest('hex');
}

// Acceptance runs deliberately use fresh browsers. Pass-level timestamps and CPU
// sampling are gathered separately from the 128 completed throughput frames.
const output = resolve(
  process.env.BENCHMARK_OUTPUT ?? '.cache/renderer-acceptance'
);
await mkdir(output, { recursive: true });
const runs = [];
const source = await sourceSignature();
const median = (values) => {
  const xs = [...values].sort((a, b) => a - b);
  return (
    (xs[Math.floor((xs.length - 1) / 2)] + xs[Math.floor(xs.length / 2)]) / 2
  );
};
for (let repetition = 1; repetition <= 3; repetition++) {
  const directory = `${output}/run-${repetition}`;
  await new Promise((done, reject) => {
    const child = spawn(process.execPath, ['scripts/profile-renderer.mjs'], {
      stdio: 'inherit',
      env: {
        ...process.env,
        PROFILE_OUTPUT: directory,
        PROFILE_CASES: 'forward-five',
        PROFILE_ACCEPTANCE: '1',
        PROFILE_WIDTH: '160',
        PROFILE_HEIGHT: '90',
        PROFILE_WARMUP: '30',
        PROFILE_FRAMES: '128',
        PROFILE_CPU_FRAMES: '6',
        PROFILE_GPU_FRAMES: '6',
        PROFILE_PROBABILITY: '.25',
        PROFILE_SAMPLES: '1',
        PROFILE_GRACE: '2',
        PROFILE_SAMPLER: '0',
        PROFILE_SCOPES: '1',
        PROFILE_STATISTICS: '0',
      },
    });
    child.once('error', reject);
    child.once('exit', (code) =>
      code === 0
        ? done()
        : reject(Error(`Profiling run ${repetition} exited ${code}`))
    );
  });
  const data = JSON.parse(await readFile(`${directory}/summary.json`, 'utf8'));
  const raw = JSON.parse(await readFile(`${directory}/results.json`, 'utf8'));
  if ((await sourceSignature()) !== source)
    throw Error(
      'Renderer sources changed during the benchmark. Partial artifacts are preserved; rerun against unchanged sources.'
    );
  for (const result of data.summary) {
    const n = result.normal;
    const frames = raw.results.find((r) => r.phase === result.phase).frames;
    const payloadBytes =
      frames.reduce(
        (sum, f) => sum + (f.cpu.counters['cache.payloadReadbackBytes'] ?? 0),
        0
      ) / frames.length;
    // These are explicitly synchronous CPU scopes; async map waits are excluded.
    const cpuMs = median(
      frames.map((f) =>
        f.cpu.spans
          .filter(
            (v) =>
              v.name.startsWith('cache.') &&
              !v.name.startsWith('cache.readback.')
          )
          .reduce((s, v) => s + v.selfMs, 0)
      )
    );
    runs.push({
      repetition,
      phase: result.phase,
      medianMs: n.medianWallMs,
      p95Ms: n.p95WallMs,
      cpuMaintenanceMedianMs: cpuMs,
      payloadReadbackMeanBytes: payloadBytes,
      passes: result.gpu.stages,
      cache: n.lastCache,
      gates: {
        completedFrame: n.medianWallMs <= 55,
        cpuMaintenance: cpuMs <= 2,
        noRoutineReadbacks: frames.every(
          (f) => (f.cpu.counters['cache.payloadReadbackBytes'] ?? 0) === 0
        ),
      },
    });
  }
  await writeFile(
    `${output}/acceptance.json`,
    JSON.stringify(
      {
        protocol: 'forward-five-160x90-v1',
        source,
        complete: repetition === 3,
        runs,
      },
      null,
      2
    )
  );
}
console.table(
  runs.map(({ passes, cache, ...r }) => ({
    ...r,
    gates: Object.values(r.gates).every(Boolean) ? 'pass' : 'FAIL',
  }))
);
if (runs.some((r) => Object.values(r.gates).some((v) => !v)))
  process.exitCode = 1;
