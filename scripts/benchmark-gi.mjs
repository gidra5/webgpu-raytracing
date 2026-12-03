import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { resolve, basename } from 'node:path';
import { PNG } from 'pngjs';
import { chromium } from 'playwright';
import { createServer } from 'vite';

const options = {
  width: Number(process.env.BENCH_WIDTH ?? 320),
  height: Number(process.env.BENCH_HEIGHT ?? 180),
  warmup: Number(process.env.BENCH_WARMUP ?? 24),
  frames: Number(process.env.BENCH_FRAMES ?? 12),
  capacity: Number(process.env.BENCH_CAPACITY ?? 4),
  layers: Number(process.env.BENCH_LAYERS ?? 2),
  probability: Number(process.env.BENCH_PROBABILITY ?? 1),
  walkDepth: Number(process.env.BENCH_WALK ?? 1),
  motion: process.env.BENCH_MOTION === '1',
  multiview: process.env.BENCH_MULTIVIEW === '1',
  visibilityCheck: process.env.BENCH_VISIBILITY_CHECK === '1',
  searchRadius: Number(process.env.BENCH_SEARCH_RADIUS ?? 1),
  rebuild: process.env.BENCH_REBUILD === '1',
  coherentSampling:
    process.env.BENCH_COHERENT === undefined
      ? null
      : process.env.BENCH_COHERENT !== '0',
  capture: process.env.BENCH_CAPTURE === '1',
  profile: process.env.BENCH_PROFILE ?? 'full',
  samplers: process.env.BENCH_SAMPLERS === '1',
  wallMs: Number(process.env.BENCH_WALL_MS ?? 1000),
};
const scenes = process.argv.slice(2);
if (!scenes.length) scenes.push('reference');
const selectedVariants = (process.env.BENCH_VARIANTS ?? '')
  .split(',')
  .filter(Boolean);
const giVariants = [
  { name: 'path-1', enabled: false, bouncesDepth: 1, policy: 0 },
  { name: 'path-2', enabled: false, bouncesDepth: 2, policy: 0 },
  { name: 'path-3', enabled: false, bouncesDepth: 3, policy: 0 },
  { name: 'gi-1-keep', enabled: true, bouncesDepth: 1, policy: 2 },
  { name: 'gi-1-replace', enabled: true, bouncesDepth: 1, policy: 0 },
  { name: 'frozen-keep', enabled: false, bouncesDepth: 1, policy: 2 },
];
const samplerNames = [
  'FAST',
  'STBN',
  'Stratified',
  'Sobol',
  'WhiteNoise',
  'RSequence',
];
const samplerVariants = [
  { name: 'path-1', enabled: false, bouncesDepth: 1, policy: 0, method: 4 },
  ...samplerNames.flatMap((name, method) => [
    {
      name: name + '-path',
      enabled: false,
      bouncesDepth: 2,
      policy: 0,
      method,
      coherent: false,
    },
    ...[false, true].map((coherent) => ({
      name: name + '-gi-' + (coherent ? 'coherent' : 'independent'),
      enabled: true,
      bouncesDepth: 1,
      policy: 0,
      method,
      coherent,
    })),
  ]),
  {
    name: 'FAST-gi-blue-base',
    enabled: true,
    bouncesDepth: 1,
    policy: 0,
    method: 0,
    coherent: true,
    blueBase: true,
  },
];
const variants = (options.samplers ? samplerVariants : giVariants).filter(
  (variant) =>
    !selectedVariants.length || selectedVariants.includes(variant.name)
);
assert.equal(variants[0]?.name, 'path-1', 'Keep path-1 as the timing baseline');
const output = resolve(
  process.env.BENCH_OUTPUT ?? '.cache/gi-performance.json'
);
const server = await createServer({
  server: { host: '127.0.0.1', port: 3119, strictPort: true, hmr: false },
});
await server.listen();
console.log('[benchmark] Launching browser');
const browser = await chromium.launch({
  channel: process.env.CHROME_CHANNEL ?? 'chrome',
  headless: true,
  args: ['--enable-unsafe-webgpu'],
});
console.log('[benchmark] Browser launched');
const results = [];
try {
  const page = await browser.newPage({
    viewport: { width: options.width, height: options.height },
  });
  console.log('[benchmark] Opening renderer');
  page.on('crash', () => console.error('[benchmark] Browser page crashed'));
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => {
    if (
      message.text().startsWith('[benchmark]') ||
      message.text().startsWith('[capture]') ||
      message.type() === 'error'
    )
      console.log(message.text());
  });
  await page.goto('http://127.0.0.1:3119/webgpu-raytracing/?capture&manual=1');
  await page.waitForFunction(() => window.rendererTest, undefined, {
    timeout: 60000,
  });
  console.log('[benchmark] Renderer ready');
  for (const scene of scenes) {
    console.log('[benchmark] Loading ' + scene);
    const result = await page.evaluate(
      async ({ options, variants, scene }) => {
        const t = window.rendererTest;
        const loadStart = performance.now();
        if (scene !== 'reference') await t.load(scene, options.profile);
        if (t.state.runtime.error) throw new Error(t.state.runtime.error);
        const loadMs =
          scene === 'reference'
            ? t.state.runtime.loadMs
            : performance.now() - loadStart;
        if (options.rebuild) {
          t.state.setRuntime(
            'accelerationRevision',
            t.state.runtime.accelerationRevision + 1
          );
          await t.renderer.renderFrame(performance.now());
        }
        const device = t.renderer.debugGPU.device;
        const sceneCoherence = t.state.store.gi.coherentSampling;
        if (!device.features.has('timestamp-query'))
          throw new Error(
            'GI profiling requires the timestamp-query WebGPU feature.'
          );
        const validation = [];
        device.addEventListener('uncapturederror', (event) =>
          validation.push(event.error.message)
        );
        const pipelineNames = new WeakMap();
        let pipelineCreations = 0;
        const makePipeline = device.createComputePipeline.bind(device);
        device.createComputePipeline = (descriptor) => {
          if (measure) pipelineCreations++;
          const pipeline = makePipeline(descriptor);
          pipelineNames.set(pipeline, descriptor.compute.entryPoint ?? 'main');
          return pipeline;
        };
        const makeEncoder = device.createCommandEncoder.bind(device);
        const submit = device.queue.submit.bind(device.queue);
        const queries = device.createQuerySet({
          type: 'timestamp',
          count: 4096,
        });
        const resolved = device.createBuffer({
          size: 4096 * 8,
          usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
        });
        const readback = device.createBuffer({
          size: resolved.size,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        let measure = false,
          profile = false,
          submissions = 0,
          records = [],
          queryIndex = 0,
          profileOverflow = false;
        device.queue.submit = (buffers) => {
          if (measure) submissions++;
          return submit(buffers);
        };
        device.createCommandEncoder = (descriptor) => {
          const encoder = makeEncoder(descriptor);
          const begin = encoder.beginComputePass.bind(encoder);
          encoder.beginComputePass = (descriptor) => {
            let record;
            if (profile && queryIndex + 2 <= 4096) {
              record = { index: queryIndex, name: 'unknown' };
              queryIndex += 2;
              records.push(record);
              descriptor = {
                ...descriptor,
                timestampWrites: {
                  querySet: queries,
                  beginningOfPassWriteIndex: record.index,
                  endOfPassWriteIndex: record.index + 1,
                },
              };
            } else if (profile) profileOverflow = true;
            const pass = begin(descriptor);
            const set = pass.setPipeline.bind(pass);
            pass.setPipeline = (pipeline) => {
              if (record)
                record.name = pipelineNames.get(pipeline) ?? 'forward';
              set(pipeline);
            };
            return pass;
          };
          return encoder;
        };
        const median = (values) =>
          [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
        const runs = [];
        const camera = {
          position: [...t.state.runtime.position],
          orientation: [...t.state.runtime.orientation],
        };
        const render = async (frame, capture = false) => {
          if (options.motion) {
            t.state.setRuntime('position', [
              camera.position[0] + 0.05 * Math.sin(frame * 0.1),
              camera.position[1],
              camera.position[2],
            ]);
            t.state.cameraMoved();
          }
          return await t.renderer.renderFrame(performance.now(), capture);
        };
        try {
          for (const variant of variants) {
            console.log('[benchmark] ' + scene + ' ' + variant.name);
            t.state.setSettings({
              randomSeed: 20250802,
              multiview: { enabled: options.multiview },
              pixelRenderProbability: options.probability,
              resolutionScale: 1,
              reprojection: {
                visibilityCheck: options.visibilityCheck,
                searchRadius: options.searchRadius,
              },
              gBuffer: {
                layers: options.layers,
                samples: options.capacity,
                policy: variant.policy,
              },
              gi: {
                enabled: variant.enabled,
                progressive: true,
                coherentSampling: options.samplers
                  ? (variant.coherent ?? false)
                  : (options.coherentSampling ?? sceneCoherence),
                bouncesDepth: variant.bouncesDepth,
                samplesPerBounce: 1,
                walkDepth: options.walkDepth,
                referencesPerPath: 1,
                cacheSize: 8,
                layerProbability: 1,
                gain: 1,
                offset: 1,
                exponent: 0.51,
                paused: false,
              },
              transport: { method: 0 },
              ...(options.samplers
                ? {
                    sampling: {
                      method: variant.method,
                      giBlueNoiseBase: variant.blueBase ?? false,
                    },
                  }
                : {}),
            });
            t.state.setCamera(camera.position, camera.orientation);
            const warmupStart = performance.now();
            for (let i = 0; i < options.warmup; i++) await render(i);
            const warmupMs = performance.now() - warmupStart;
            if (options.samplers) await t.renderer.restartSampling();
            const historyRevision = t.state.runtime.historyRevision;
            const frameMs = [];
            submissions = 0;
            pipelineCreations = 0;
            measure = true;
            for (let i = 0; i < options.frames; i++) {
              const start = performance.now();
              await render(options.warmup + i);
              frameMs.push(performance.now() - start);
            }
            measure = false;
            profile = true;
            records = [];
            queryIndex = 0;
            profileOverflow = false;
            const snapshot = await render(
              options.warmup + options.frames,
              options.capture
            );
            profile = false;
            const encoder = makeEncoder();
            encoder.resolveQuerySet(queries, 0, queryIndex, resolved, 0);
            encoder.copyBufferToBuffer(resolved, readback);
            submit([encoder.finish()]);
            await readback.mapAsync(GPUMapMode.READ);
            const timestamps = new BigUint64Array(readback.getMappedRange());
            const stages = {};
            for (const record of records) {
              const stage = (stages[record.name] ??= { passes: 0, gpuMs: 0 });
              stage.passes++;
              stage.gpuMs +=
                Number(
                  timestamps[record.index + 1] - timestamps[record.index]
                ) / 1e6;
            }
            readback.unmap();
            const image = await t.renderer.captureLinear();
            if (!image.pixels.every(Number.isFinite))
              throw new Error('Nonfinite benchmark radiance');
            if (t.state.runtime.error || validation.length)
              throw new Error(validation.join('\n') || t.state.runtime.error);
            const metrics = variant.enabled
              ? await t.renderer.inspectGI()
              : null;
            if (metrics && (metrics.invalidUpdates || metrics.negativeRadiance))
              throw new Error(
                'Invalid GI updates or negative retained radiance'
              );
            if (t.state.runtime.historyRevision !== historyRevision)
              throw new Error('Benchmark unexpectedly reset lighting history');
            const sampling = JSON.parse(
              JSON.stringify(t.state.runtime.sampling)
            );
            let wallTime;
            if (options.samplers) {
              await t.renderer.restartSampling();
              const start = performance.now();
              let frames = 0;
              while (performance.now() - start < options.wallMs) {
                await render(frames);
                frames++;
              }
              const elapsedMs = performance.now() - start;
              const linear = await t.renderer.captureLinear();
              if (
                !linear.pixels.every(Number.isFinite) ||
                validation.length ||
                t.state.runtime.error
              )
                throw Error(
                  'Invalid wall-time benchmark: ' +
                    (validation.join('\n') ||
                      t.state.runtime.error ||
                      'nonfinite radiance')
                );
              wallTime = {
                frames,
                elapsedMs,
                width: linear.width,
                height: linear.height,
                pixels: options.capture ? Array.from(linear.pixels) : undefined,
                meanRadiance:
                  linear.pixels.reduce(
                    (s, v, i) => s + (i % 4 === 3 ? 0 : v),
                    0
                  ) /
                  (linear.width * linear.height * 3),
                sampling: JSON.parse(JSON.stringify(t.state.runtime.sampling)),
              };
            }
            runs.push({
              ...variant,
              settings: JSON.parse(JSON.stringify(t.state.store)),
              warmupMs,
              fixedFrameCount: options.samplers
                ? options.frames + 1
                : options.warmup + options.frames + 1,
              sampling,
              wallTime,
              medianMs: median(frameMs),
              frameMs,
              submissionsPerFrame: submissions / options.frames,
              pipelineCreationsPerFrame: pipelineCreations / options.frames,
              stages,
              profilingComplete: !profileOverflow,
              memoryBytes: t.renderer.memoryBytes,
              memory: t.renderer.memoryReport,
              metrics,
              historyRevision,
              finalHistoryRevision: t.state.runtime.historyRevision,
              meanRadiance:
                image.pixels.reduce(
                  (sum, value, i) => sum + (i % 4 === 3 ? 0 : value),
                  0
                ) /
                (image.width * image.height * 3),
              snapshot: snapshot
                ? {
                    width: snapshot.width,
                    height: snapshot.height,
                    pixels: Array.from(snapshot.pixels),
                  }
                : undefined,
            });
          }
        } finally {
          device.createComputePipeline = makePipeline;

          device.createCommandEncoder = makeEncoder;
          device.queue.submit = submit;
          queries.destroy();
          resolved.destroy();
          readback.destroy();
        }
        const baseline = runs[0].medianMs;
        runs.forEach((run) => (run.ratioToPath1 = run.medianMs / baseline));
        const meshes = [
          ...new Set(t.scene().models.map((model) => model.source ?? model)),
        ];
        return {
          scene,
          loadMs,
          gpu: t.renderer.debugGPU.info,
          gpuDescription: t.state.runtime.gpuDescription,
          requestedLimits: t.renderer.debugGPU.requestedLimits,
          geometry: {
            instances: t.scene().models.length,
            uniqueTriangles: meshes.reduce(
              (sum, mesh) => sum + mesh.faces.length,
              0
            ),
          },
          options,
          runs,
        };
      },
      { options, variants, scene }
    );
    result.browserVersion = await browser.version();
    await mkdir(resolve(output, '..'), { recursive: true });
    for (const run of result.runs) {
      if (run.wallTime?.pixels) {
        const path = resolve(
          output,
          '..',
          basename(output, '.json') +
            '-' +
            scene +
            '-' +
            run.name +
            '-wall.rgba32f'
        );
        await writeFile(
          path,
          Buffer.from(new Float32Array(run.wallTime.pixels).buffer)
        );
        delete run.wallTime.pixels;
        run.wallTime.linearPath = path;
      }
      if (!run.snapshot) continue;
      const png = new PNG({
        width: run.snapshot.width,
        height: run.snapshot.height,
      });
      png.data = Buffer.from(run.snapshot.pixels);
      const path = resolve(
        output,
        '..',
        basename(output, '.json') + '-' + scene + '-' + run.name + '.png'
      );
      await writeFile(path, PNG.sync.write(png));
      delete run.snapshot;
      run.capturePath = path;
    }
    results.push(result);
    await writeFile(output, JSON.stringify(results, null, 2) + '\n');
    console.log(
      JSON.stringify(
        result.runs.map(({ name, medianMs, ratioToPath1, stages }) => ({
          name,
          medianMs,
          ratioToPath1,
          stages,
        }))
      )
    );
  }
  assert.deepEqual(errors, []);
} finally {
  await mkdir(resolve(output, '..'), { recursive: true });
  await writeFile(output, JSON.stringify(results, null, 2) + '\n');
  await browser.close();
  await server.close();
}
