import { createServer } from 'vite';
import { chromium } from 'playwright';
import { mkdir, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
// Validation averages live here, outside the renderer's finite retained history.
const scenes = process.argv.slice(2).filter((x) => !x.startsWith('--'));
if (!scenes.length) scenes.push('reference');
const options = {
  width: Number(process.env.BENCH_WIDTH ?? 64),
  height: Number(process.env.BENCH_HEIGHT ?? 36),
  referenceFrames: Number(process.env.BENCH_REFERENCE_FRAMES ?? 64),
  wallMs: Number(process.env.BENCH_WALL_MS ?? 500),
  rays: Number(process.env.BENCH_RAYS ?? 250000),
  seeds: Number(process.env.BENCH_SEEDS ?? 3),
  profile: process.env.BENCH_PROFILE ?? 'full',
};
const directory = resolve(
  process.env.BENCH_OUTPUT ?? '.cache/captures/transport-benchmark'
);
await mkdir(directory, { recursive: true });
const server = await createServer({
  server: { host: '127.0.0.1', port: 3107, strictPort: true, hmr: false },
});
await server.listen();
const browser = await chromium.launch({
  channel: process.env.CHROME_CHANNEL ?? 'chrome',
  headless: true,
  args: ['--enable-unsafe-webgpu'],
});
const variants = [
  {
    name: 'uniform-reference',
    method: 1,
    correctness: 0,
    verification: 1,
    guideBlend: 0,
  },
  {
    name: 'score-finite',
    method: 1,
    correctness: 0,
    verification: 0.25,
    guideBlend: 0.25,
  },
  {
    name: 'flow-finite',
    method: 2,
    correctness: 0,
    verification: 0.25,
    guideBlend: 0.25,
  },
  {
    name: 'metropolis-finite',
    method: 3,
    correctness: 0,
    verification: 0.25,
    guideBlend: 0.25,
  },
  {
    name: 'metropolis-consistency',
    method: 3,
    correctness: 1,
    verification: 0.25,
    guideBlend: 0.25,
  },
  {
    name: 'flow-consistency',
    method: 2,
    correctness: 1,
    verification: 0,
    guideBlend: 0.25,
  },
];
const results = [];
try {
  const page = await browser.newPage({
    viewport: { width: options.width, height: options.height },
  });
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => {
    if (message.type() === 'error' || message.text().startsWith('[benchmark]'))
      console.log(message.text());
  });
  await page.goto('http://127.0.0.1:3107/webgpu-raytracing/?capture&manual=1');
  await page.waitForFunction(() => window.rendererTest, undefined, {
    timeout: 60000,
  });
  for (const scene of scenes) {
    console.log('[benchmark] Loading ' + scene);
    await page.evaluate(
      async ({ scene, profile }) => {
        const t = window.rendererTest;
        if (scene !== 'reference') await t.load(scene, profile);
        if (t.state.runtime.error) throw new Error(t.state.runtime.error);
      },
      { scene, profile: options.profile }
    );
    const reference = await page.evaluate(async ({ referenceFrames }) => {
      const t = window.rendererTest;
      t.state.setSettings({
        rayBudget: { enabled: false },
        resolutionScale: 1,
        gBuffer: { layers: 1, samples: 16 },
        gi: {
          enabled: true,

          bouncesDepth: 4,
          samplesPerBounce: 16,
        },
        transport: {
          method: 1,
          correctness: 0,
          verification: 1,
          guideBlend: 0,
          spatial: true,
          paused: false,
        },
      });
      const mean = new Float64Array(
        t.state.runtime.view[0] * t.state.runtime.view[1] * 3
      );
      for (let frame = 0; frame < referenceFrames; frame++) {
        t.state.setSettings({ randomSeed: 0x73049 + frame * 7919 });
        t.state.resetCounter();
        await t.renderer.renderFrame(performance.now());
        const image = await t.renderer.captureLinear();
        for (let i = 0; i < mean.length; i++)
          mean[i] +=
            image.pixels[Math.floor(i / 3) * 4 + (i % 3)] / referenceFrames;
      }
      return {
        rgb: Array.from(mean),
        width: t.state.runtime.view[0],
        height: t.state.runtime.view[1],
        gpu: t.renderer.debugGPU.info,
      };
    }, options);
    await writeFile(
      resolve(directory, scene + '-reference.json'),
      JSON.stringify(reference)
    );
    const sceneResults = {
      scene,
      options,
      gpu: reference.gpu,
      referenceSamples: options.referenceFrames * 16,
      variants: [],
    };
    for (const variant of variants)
      for (const budget of ['wall', 'rays']) {
        const runs = [];
        for (let seed = 0; seed < options.seeds; seed++) {
          console.log(
            `[benchmark] ${scene} ${variant.name} ${budget} seed ${seed + 1}/${options.seeds}`
          );
          const run = await page.evaluate(
            async ({ variant, budget, seed, options }) => {
              const t = window.rendererTest;
              const { method, correctness, verification, guideBlend } = variant;
              t.state.setSettings({
                gBuffer: { samples: 8 },
                randomSeed: 20250802 + seed * 1151,
                gi: { enabled: true, samplesPerBounce: 1 },
                transport: {
                  method,
                  correctness,
                  verification,
                  guideBlend,
                  spatial: true,
                  paused: false,
                },
              });
              // Trigger compilation before timing, then restart the sampled history/guide.
              await t.renderer.renderFrame(performance.now());
              t.state.resetCounter();
              let wall = 0,
                rays = 0,
                frames = 0;
              const frameMs = [];
              const totals = {};
              while (
                (budget === 'wall'
                  ? wall < options.wallMs
                  : rays < options.rays) &&
                frames < 2048
              ) {
                const start = performance.now();
                await t.renderer.renderFrame(start);
                const elapsed = performance.now() - start;
                wall += elapsed;
                frameMs.push(elapsed);
                frames++;
                const metrics = await t.renderer.inspectTransport();
                for (const [k, v] of Object.entries(metrics))
                  totals[k] = (totals[k] ?? 0) + v;
                rays += metrics.closestQueries + metrics.shadowQueries;
                if (t.state.runtime.error)
                  throw new Error(t.state.runtime.error);
              }
              const image = await t.renderer.captureLinear();
              if (!image.pixels.every(Number.isFinite))
                throw new Error('Non-finite linear radiance in benchmark');
              return {
                wallMs: wall,
                rays,
                frames,
                frameMs,
                metrics: totals,
                memoryBytes: t.renderer.memoryBytes,
                rgb: Array.from(image.pixels).filter((_, i) => i % 4 !== 3),
                probe: await t.renderer.inspectSamples(
                  Math.floor(image.width / 2),
                  Math.floor(image.height / 2)
                ),
              };
            },
            { variant, budget, seed, options }
          );
          run.mse =
            run.rgb.reduce(
              (sum, x, i) => sum + (x - reference.rgb[i]) ** 2,
              0
            ) / run.rgb.length;
          run.meanSignedError =
            run.rgb.reduce((sum, x, i) => sum + x - reference.rgb[i], 0) /
            run.rgb.length;
          runs.push(run);
        }
        const mean = reference.rgb.map(
          (_, i) => runs.reduce((sum, r) => sum + r.rgb[i], 0) / runs.length
        );
        const variance =
          runs.reduce(
            (sum, r) =>
              sum + r.rgb.reduce((v, x, i) => v + (x - mean[i]) ** 2, 0),
            0
          ) / Math.max(1, (runs.length - 1) * mean.length);
        const entry = {
          ...variant,
          budget,
          meanMSE: runs.reduce((s, r) => s + r.mse, 0) / runs.length,
          seedVariance: variance,
          runs: runs.map(({ rgb, ...rest }) => rest),
        };
        sceneResults.variants.push(entry);
        await page.addStyleTag({
          content: '.settings-panel{visibility:hidden}',
        });
        await page.screenshot({
          path: resolve(directory, `${scene}-${variant.name}-${budget}.png`),
        });
        await writeFile(
          resolve(directory, scene + '-results.json'),
          JSON.stringify(sceneResults, null, 2)
        );
      }
    results.push(sceneResults);
    await writeFile(
      resolve(directory, 'results.json'),
      JSON.stringify({ options, results, errors }, null, 2)
    );
  }
  if (errors.length) throw new Error(errors.join('\n'));
} finally {
  await browser.close();
  await server.close();
}
