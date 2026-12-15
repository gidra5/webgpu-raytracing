import { injectMigration, injectAtlas } from './support/stack-inject.mjs';
import { chromium } from 'playwright';
import { createServer } from 'vite';
import { mkdir, writeFile, appendFile } from 'node:fs/promises';
const sceneId = process.env.RASTER_SCENE ?? 'reference';
const output = process.env.RASTER_OUTPUT ?? '.cache/raster-batches';
const replay = process.env.STACK_REPLAY === '1';
const frames = replay || process.env.BIN_FRAMES === '1';
const port = Number(process.env.RASTER_PORT ?? (frames ? 3184 : 3182));
const options = {
  replay: replay
    ? {
        application: process.env.STACK_APPLICATION === '1',
        originalOrder: process.env.STACK_ORIGINAL_ORDER === '1',
        noHistory: process.env.STACK_NO_HISTORY === '1',
        poolMiB: Number(process.env.STACK_POOL_MIB ?? 0),
        cycle: process.env.STACK_CYCLE === '1',
        scale: Number(process.env.STACK_SCALE ?? 0.75),
        capture: process.env.STACK_CAPTURE ?? 'all',
        packed: process.env.STACK_PACKED === '1',
        warm: Number(process.env.STACK_WARM ?? 6),
        steps: Number(process.env.STACK_STEPS ?? 8),
        shade: process.env.STACK_SHADE ?? 'preset',
        policy: process.env.STACK_POLICY ?? 'preset',
        paired: process.env.STACK_PAIRED !== '0',
        warmPair: process.env.STACK_WARM_PAIR === '1',
        pairedHDR: process.env.STACK_PAIRED_HDR === '1',
        pairedOnly: process.env.STACK_PAIRED_ONLY === '1',
        timing: process.env.STACK_TIMING === '1',
      }
    : undefined,
  adaptive: process.env.BIN_MODES
    ? {
        gpuCompare: process.env.BIN_GPU_COMPARE,
        streamVisibility: process.env.BIN_STREAM_VISIBILITY === '1',
        bandMiB: Number(process.env.BIN_BAND_MIB ?? 0),
        rows: Number(process.env.BIN_ROWS ?? 1),
        modes: process.env.BIN_MODES.split(','),
        repeat: Number(process.env.BIN_REPEAT ?? 3),
        metrics: process.env.BIN_METRICS === '1',
        passDetails: process.env.BIN_PASS_DETAILS === '1',
        maxMiB: Number(process.env.BIN_MAX_MIB ?? 4900),
        steps: (process.env.BIN_STEPS ?? '')
          .split(',')
          .filter(Boolean)
          .map(Number),
        variants: (process.env.BIN_VARIANTS ?? 'neighbors2').split(','),
      }
    : undefined,
  widths: (process.env.RASTER_WIDTHS ?? '')
    .split(',')
    .filter(Boolean)
    .map(Number),
  local:
    process.env.RASTER_LOCAL === undefined
      ? undefined
      : [process.env.RASTER_LOCAL === '1'],
};
const peelLayers = (process.env.PEEL_LAYERS ?? '')
  .split(',')
  .filter(Boolean)
  .map(Number);
if (frames && !options.adaptive)
  throw Error('Set BIN_MODES for full frame comparisons');
if (options.adaptive) {
  const { rows, modes, repeat, maxMiB, metrics, steps, variants } =
    options.adaptive;
  if (
    new Set(steps).size !== steps.length ||
    steps.some((n) => !Number.isInteger(n) || n < 2 || n > 256) ||
    variants.some(
      (v) =>
        !/^lab(?:\+[a-zA-Z0-9]+)*$/.test(v) &&
        !/^(?:compact(?:Stack|Wide)1|(?:local|neighbors|upper|compactScaled|compactGuard|compactUpper|anchored|anchoredUpper|(?:full|chunks|triangles|compact)(?:Fast|Stats|Gather|Planes|Cull|Focus|Fine)?|hybrid)[1-8])$/.test(
          v
        )
    )
  )
    throw Error(
      'Expected distinct BIN_STEPS in 2–256 and e.g. BIN_VARIANTS=local2,neighbors2,neighbors3'
    );
  if (
    variants.some(
      (v) =>
        !/^compact(?:Wide|Stack)1$/.test(v) &&
        /^(compact|anchored|full|chunks|triangles|hybrid)/.test(v)
    ) &&
    (options.local?.[0] !== false ||
      modes.some((m) => m !== 'baseline' && m !== 'A1'))
  )
    throw Error(
      'Depth-only variants require BIN_MODES=baseline,A1 and RASTER_LOCAL=0'
    );
  if (frames && !replay && (steps.length || process.env.BIN_VARIANTS))
    throw Error('BIN_STEPS and BIN_VARIANTS are geometry benchmark options');
  if (
    !Number.isInteger(rows) ||
    rows < 1 ||
    rows > 8 ||
    !Number.isInteger(repeat) ||
    repeat < 1 ||
    !(maxMiB > 0) ||
    !(options.adaptive.bandMiB >= 0)
  )
    throw Error('Invalid adaptive benchmark settings');
  if (
    modes.some(
      (m) =>
        ![
          'baseline',
          'A1',
          'A2',
          'B1',
          'B2',
          ...(frames ? ['stack'] : []),
        ].includes(m)
    )
  )
    throw Error('Unknown BIN_MODES entry');
  if ((frames || metrics) && modes[0] !== 'baseline')
    throw Error('Put baseline first for image and recall comparisons');
  if (peelLayers.some((k) => !Number.isInteger(k) || k < 1 || k > 16))
    throw Error('Expected 1 through 16 layers');
  if (options.widths.some((w) => ![512, 1920, 2560].includes(w)))
    throw Error('Expected benchmark widths 512, 1920 or 2560');
}
await mkdir(output, { recursive: true });
// Restrict chunk size changes to this benchmark process. The mesh-bound
// reduction has 64 lanes and zero-pads shorter chunks.
const chunkSize = Number(process.env.RASTER_CHUNK_SIZE ?? 64);
if (![16, 32, 64].includes(chunkSize))
  throw Error('Expected RASTER_CHUNK_SIZE=16,32,64');
const server = await createServer({
  // Only this isolated Vite process injects the alternate map encoder.
  plugins: [
    process.env.REUSE_LAB === '1' &&
      (await import('./support/reuse-lab.mjs')).default,
    process.env.COVERAGE_SWEEP === '1' &&
      (await import('./support/coverage-sweep.mjs')).default,
    (!options.replay?.application || options.replay.originalOrder) && {
      name: 'benchmark-original-order',
      enforce: 'pre',
      transform(code, id) {
        if (!id.endsWith('/src/render.ts')) return;
        if (!code.includes('true // spatial raster order'))
          throw Error('Missing raster order control');
        return code.replace(
          'true // spatial raster order',
          'false // spatial raster order'
        );
      },
    },
    options.replay?.noHistory && {
      name: 'benchmark-disable-history',
      enforce: 'pre',
      transform(code, id) {
        if (!id.endsWith('/src/render.ts')) return;
        const result = code.replace(
          'const geometryRaster = createStackRaster();',
          'const geometryRaster = createStackRaster("Stack", undefined, Infinity, 0);'
        );
        if (result === code) throw Error('Missing geometry history control');
        return result;
      },
    },
    { name: 'benchmark-compact-maps', enforce: 'pre', transform: injectAtlas },
    replay && {
      name: 'migration-replay',
      enforce: 'pre',
      transform: injectMigration,
    },
    chunkSize !== 64 && {
      name: 'benchmark-chunk-size',
      enforce: 'pre',
      transform(code, id) {
        if (!id.endsWith('/src/rasterChunks.ts')) return;
        const replaced = code.replace(
          'RASTER_CHUNK_TRIANGLES = 64;',
          `RASTER_CHUNK_TRIANGLES = ${chunkSize};`
        );
        if (replaced === code)
          throw Error('Missing raster chunk size declaration');
        return replaced;
      },
    },
    frames && !options.replay?.application
      ? [
          {
            name: 'benchmark-only-geometry',
            enforce: 'pre',
            transform(code, id) {
              if (!/\/src\/(geometryMaps|additionalViewMaps)\.ts$/.test(id))
                return;
              const transformed = code.replace(
                /experiment\?\s*:\s*RasterExperiment/,
                'experiment: RasterExperiment | undefined = (globalThis as any).benchmarkGeometry'
              );
              if (transformed === code)
                throw Error('Benchmark injection failed for ' + id);
              return transformed;
            },
          },
        ]
      : [],
  ],
  server: { host: '127.0.0.1', port, strictPort: true, hmr: false },
});
let browser;
let watchdog;
// page.evaluate has no timeout. Bound a stalled timed renderer without
// interrupting shader setup or submitting work to probe the graphics queue.
const stallMs = Number(process.env.STACK_STALL_MS ?? 300000);
function watchTiming(v) {
  if (!options.replay?.timing || !(stallMs > 0)) return;
  clearTimeout(watchdog);
  if (!['loaded', 'warmup', 'throughput', 'frames', 'frame'].includes(v.phase))
    return;
  watchdog = setTimeout(() => {
    console.error(
      'Timed renderer stalled for ' + stallMs + ' ms after',
      v.phase,
      v.index
    );
    void browser.close().catch((error) => console.error(error));
  }, stallMs);
}
try {
  await server.listen();
  browser = await chromium.launch({
    channel: 'chrome',
    headless: true,
    args: [
      '--enable-unsafe-webgpu',
      '--disable-vulkan-surface',
      '--js-flags=--max-old-space-size=8192',
    ],
  });
  const page = await browser.newPage();
  page.setDefaultTimeout(600000);
  if (options.adaptive)
    page.on('console', (msg) => {
      if (msg.type() === 'error') console.error(msg.text().slice(0, 1200));
    });
  page.on('pageerror', (e) => console.error(e.message));
  await page.route('**/raster-workbench*', (route) =>
    route.fulfill({
      contentType: 'text/html',
      body: '<!doctype html><title>Raster batches</title>',
    })
  );
  await page.exposeFunction('rasterProgress', (v) => {
    watchTiming(v);
    return Promise.all([
      appendFile(`${output}/progress.jsonl`, JSON.stringify(v) + '\n'),
      Promise.resolve(console.log(JSON.stringify(v))),
    ]);
  });
  if (frames)
    await page.exposeFunction('saveAdaptiveFrame', async (name, data) => {
      if (!/^[a-z0-9-]+$/i.test(name)) throw Error('Invalid frame name');
      await writeFile(
        output + '/' + name + '.png',
        Buffer.from(data, 'base64')
      );
    });
  // Classifier probes need the old compacted list and pre-gather counts.
  const classifier =
    process.env.COVERAGE_SWEEP === '1' || process.env.REUSE_LAB === '1';
  await page.goto(
    'http://127.0.0.1:' +
      port +
      '/raster-workbench' +
      (classifier ? '?rescuePresentation=classified' : '')
  );
  const result = await page.evaluate(
    async ({ peelLayers, sceneId, options, frames }) => {
      if (options.replay) {
        const { replayFrames } = await import(
          '/webgpu-raytracing/scripts/support/stack-frames.ts'
        );
        return replayFrames(
          window.rasterProgress,
          sceneId,
          peelLayers,
          options
        );
      }
      if (frames) {
        const { compareFrames } = await import(
          '/webgpu-raytracing/scripts/support/adaptive-frames.ts'
        );
        return compareFrames(
          window.rasterProgress,
          sceneId,
          peelLayers,
          options
        );
      }
      const { benchmarkRasterBatches } = await import(
        '/webgpu-raytracing/scripts/support/raster-batches.ts'
      );
      const { createGpuPassProfiler } = await import(
        '/webgpu-raytracing/scripts/support/gpu-pass-profiler.mjs'
      );
      return benchmarkRasterBatches(
        window.rasterProgress,
        createGpuPassProfiler,
        peelLayers,
        sceneId,
        options
      );
    },
    { peelLayers, sceneId, options, frames }
  );
  await writeFile(
    `${output}/results.json`,
    JSON.stringify({ browser: browser.version(), ...result }, null, 2)
  );
  console.log(JSON.stringify({ complete: true, errors: result.errors }));
  if (result.errors?.length) process.exitCode = 1;
} finally {
  clearTimeout(watchdog);
  await browser?.close();
  await server.close();
}
