import { spawn } from 'node:child_process';
import { mkdir, readFile, writeFile } from 'node:fs/promises';

const output = process.env.RAY_OUTPUT ?? '.cache/ray-batches';
const batches = (process.env.RAY_BATCHES ?? '262144,524288,1048576,2097152')
  .split(',')
  .map(Number);
await mkdir(output, { recursive: true });
const results = [];
for (const batch of batches) {
  const directory = `${output}/${batch}`;
  const exitCode = await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, ['scripts/verify-ray-renderer.mjs'], {
      stdio: 'inherit',
      env: {
        ...process.env,
        RAY_SCENES: 'reference',
        RAY_WIDTH: process.env.RAY_WIDTH ?? '2048',
        RAY_HEIGHT: process.env.RAY_HEIGHT ?? '1024',
        RAY_FRAMES: process.env.RAY_FRAMES ?? '8',
        RAY_PROFILE_BUDGETS: process.env.RAY_PROFILE_BUDGETS ?? '0.25,1,4',
        RAY_RESIZE: '0',
        RAY_PROFILES: '1',
        RAY_BATCH: String(batch),
        RAY_OUTPUT: directory,
      },
    });
    child.on('error', reject);
    child.on('exit', (code) => resolve(code ?? -1));
  });
  if (exitCode !== 0) {
    const failure = JSON.parse(
      await readFile(directory + '/failure.json', 'utf8')
    );
    results.push({ batch, error: failure.error });
    await writeFile(output + '/summary.json', JSON.stringify(results, null, 2));
    continue;
  }
  const report = JSON.parse(
    await readFile(directory + '/results.json', 'utf8')
  );
  const result = report.results[0];
  const profiles = result.profiles;
  const median = (values) => {
    const sorted = values.slice(2).sort((a, b) => a - b);
    return sorted[Math.floor(sorted.length / 2)];
  };
  results.push({
    batch,
    batchCapacity: result.batchCapacity,
    stationaryMedianMs: median(result.stationary),
    movingMedianMs: median(result.moving),
    maxPending: result.maxPending,
    profiles: profiles.map((p) => {
      const duration = (key) =>
        Object.entries(p.stages)
          .filter(([name]) => name.includes(key))
          .reduce((sum, [, value]) => sum + value.gpuMs, 0);
      return {
        perPixel: p.perPixel,
        submitMs: p.submitMs,
        gpuMs: Object.values(p.stages).reduce((sum, v) => sum + v.gpuMs, 0),
        jobsMs: duration('jobSelect') + duration('jobRun'),
        selectionMs: duration('jobSelect'),
        priorityMs: duration('priority reduction'),
        rays: p.rays,
      };
    }),
    memoryBytes: result.memory.totalBytes,
  });
  await writeFile(output + '/summary.json', JSON.stringify(results, null, 2));
}
console.table(
  results
    .filter((r) => r.profiles)
    .flatMap((r) =>
      [...new Set(r.profiles.map((p) => p.perPixel))].map((queries) => {
        const rows = r.profiles.filter((p) => p.perPixel === queries),
          mean = (key) => rows.reduce((s, r) => s + r[key], 0) / rows.length;
        return {
          batch: r.batch,
          queries,
          gpuMs: mean('gpuMs'),
          jobsMs: mean('jobsMs'),
          jobBudget: rows[0].rays.allowance,
          submitMs: mean('submitMs'),
        };
      })
    )
);
