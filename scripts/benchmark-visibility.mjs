import { chromium } from 'playwright';
import { createServer } from 'vite';
import { mkdir, writeFile } from 'node:fs/promises';

const median = (values) =>
  [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
function summarize(results) {
  return results
    .filter((r) => r.round === 0)
    .map((r) => {
      const group = results.filter(
        (x) => x.name === r.name && x.method === r.method && x.p === r.p
      );
      const baseline = results.filter(
        (x) => x.name === r.name && x.method === r.method && x.p === 1
      );
      const gpuMs = median(group.map((x) => x.gpuMs)),
        baseMs = median(baseline.map((x) => x.gpuMs));
      const varianceRatio =
        baseline[0].variance > 0 ? r.variance / baseline[0].variance : null;
      return {
        ...r,
        gpuMs,
        roundGpuMs: group.map((x) => x.gpuMs),
        speedup: baseMs / gpuMs,
        varianceRatio,
        equalTimeVarianceRatio:
          varianceRatio === null ? null : (varianceRatio * gpuMs) / baseMs,
      };
    });
}
function validate(results) {
  for (const r of results) {
    if (!(r.gpuMs > 0) || !Number.isFinite(r.mean))
      throw Error('Invalid GPU measurement');
    const queries = r.shadowQueriesPerSample * r.samples;
    const actual = r.shadowChecksPerSample * r.samples;
    if (
      Math.abs(actual - queries * r.p) >
      6 * Math.sqrt(queries * r.p * (1 - r.p)) + 2
    )
      throw Error('Visibility check frequency disagrees with probability');
    if (r.name === 'near-clear' || r.name === 'distant-clear') {
      const baseline = results.find(
        (x) => x.name === r.name && x.method === r.method && x.p === 1
      );
      if (!(baseline.mean > 0))
        throw Error('Clear-scene reference must be lit');
      if (r.mean !== baseline.mean || r.variance !== baseline.variance)
        throw Error('Clear-scene correction must be exactly zero');
    }
    if (
      r.name === 'near-shadow' &&
      Math.abs(r.mean) > 6 * r.meanStandardError + 1e-8
    )
      throw Error('Shadowed estimate disagrees with zero');
  }
}

const directory = process.env.VISIBILITY_OUTPUT ?? '.cache/visibility';
await mkdir(directory, { recursive: true });
const server = await createServer({
  server: { host: '127.0.0.1', port: 3111, strictPort: true, hmr: false },
});
let browser;
try {
  await server.listen();
  browser = await chromium.launch({
    channel: 'chrome',
    headless: true,
    args: ['--enable-unsafe-webgpu', '--disable-vulkan-surface'],
  });
  const page = await browser.newPage();
  await page.route('**/visibility-workbench', (route) =>
    route.fulfill({
      contentType: 'text/html',
      body: '<!doctype html><title>Visibility benchmark</title>',
    })
  );
  await page.goto('http://127.0.0.1:3111/visibility-workbench');
  await page.exposeFunction('benchmarkProgress', (value) =>
    console.log(JSON.stringify(value))
  );
  const result = await page.evaluate(
    async (options) => {
      const module = await import(
        '/webgpu-raytracing/scripts/visibility-workbench.ts'
      );
      return module.benchmarkVisibility({
        ...options,
        progress: window.benchmarkProgress,
      });
    },
    {
      samples: Number(process.env.VISIBILITY_SAMPLES ?? 262144),
      repetitions: Number(process.env.VISIBILITY_REPETITIONS ?? 15),
      rounds: Number(process.env.VISIBILITY_ROUNDS ?? 3),
      cases: (
        process.env.VISIBILITY_CASES ??
        'near-clear,near-half-shadow,near-shadow,distant-clear,foliage,reference-room'
      ).split(','),
    }
  );
  validate(result.results);
  result.date = new Date().toISOString();
  result.browser = browser.version();
  result.summary = summarize(result.results);
  await writeFile(`${directory}/results.json`, JSON.stringify(result, null, 2));
  await writeFile(
    `${directory}/summary.json`,
    JSON.stringify(result.summary, null, 2)
  );
  console.log(`Saved ${directory}/results.json`);
} finally {
  await browser?.close();
  await server.close();
}
