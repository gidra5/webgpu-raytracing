import { mkdir, writeFile } from 'node:fs/promises';
import { chromium } from 'playwright';
import { createServer } from 'vite';

const sizes = (process.env.RESCUE_SIZES ?? '32,64,128,256,512')
  .split(',')
  .map(Number);
const steps = Number(process.env.RESCUE_STEPS ?? 360);
const stationary = Number(process.env.RESCUE_STATIONARY ?? 64);
const depth = Number(process.env.RESCUE_DEPTH ?? 1024);
const samples = Number(process.env.RESCUE_SAMPLES ?? 2);
const grace = Number(process.env.RESCUE_GRACE ?? 2);
const linearRange = Number(process.env.RESCUE_LINEAR ?? 1);
const cellFootprint = Number(process.env.RESCUE_FOOTPRINT ?? 1.5);
if (!Number.isFinite(cellFootprint) || cellFootprint < 1 || cellFootprint > 2)
  throw Error('Cell footprint must be between 1 and 2');
const diagnostics = process.env.RESCUE_DIAGNOSTICS === '1';
const retentionDiagnostics = process.env.RESCUE_RETENTION_DIAGNOSTICS === '1';
const owners = process.env.RESCUE_OWNERS ?? 'precomputed';
const fallback = process.env.RESCUE_FALLBACK !== '0';
const neighbors = process.env.RESCUE_NEIGHBORS ?? 'grace';
if (!['grace', 'shared'].includes(neighbors))
  throw Error('RESCUE_NEIGHBORS must be grace or shared');
const presentation = process.env.RESCUE_PRESENTATION ?? 'cached';
if (!['cached', 'inline'].includes(presentation))
  throw Error('RESCUE_PRESENTATION must be cached or inline');
const profileFrames = Number(process.env.RESCUE_PROFILE_FRAMES ?? 0);
const layerCoverage = process.env.RESCUE_LAYER_COVERAGE === '1';
if (layerCoverage && presentation === 'inline')
  throw Error('Layer coverage requires cached visibility classification');
if (layerCoverage && fallback)
  throw Error(
    'Layer coverage requires RESCUE_FALLBACK=0 (assigned cells only)'
  );
const layers = Number(process.env.RESCUE_LAYERS ?? 4);
if (!Number.isInteger(layers) || layers < 1 || layers > 16)
  throw Error('RESCUE_LAYERS must be an integer from 1 to 16');
if (!['precomputed', 'independent', 'backward'].includes(owners))
  throw Error('RESCUE_OWNERS must be precomputed, backward or independent');
if (!Number.isInteger(profileFrames) || profileFrames < 0)
  throw Error('RESCUE_PROFILE_FRAMES must be a nonnegative integer');
const directory = process.env.RESCUE_OUTPUT ?? '.cache/rescue-resolution';
for (const n of [...sizes, steps, stationary, depth, samples, grace])
  if (!Number.isInteger(n) || n < 1)
    throw Error('Resolution/frame counts must be positive integers');
if (!Number.isFinite(linearRange) || linearRange <= 0)
  throw Error('Linear depth range must be positive');
if (samples > 64 || grace > 64 || depth < 4 || depth > 4096)
  throw Error(
    'Samples/grace must be <=64 and depth resolution must be 4..4096'
  );
await mkdir(directory, { recursive: true });
const server = await createServer({
  server: { host: '127.0.0.1', port: 3112, strictPort: true, hmr: false },
  plugins: [
    {
      name: 'rescue-benchmark-page',
      configureServer(server) {
        server.middlewares.use((req, res, next) => {
          if (
            req.url?.split('?')[0] !== '/webgpu-raytracing/__rescue-benchmark'
          )
            return next();
          res.setHeader('Content-Type', 'text/html');
          res.end('<!doctype html><html><body style="margin:0"></body></html>');
        });
      },
    },
  ],
});
const results = [];
let browser;
try {
  await server.listen();
  browser = await chromium.launch({
    channel: process.env.CHROME_CHANNEL ?? 'chrome',
    headless: true,
    args: ['--enable-unsafe-webgpu', '--disable-vulkan-surface'],
  });
  for (const size of sizes) {
    console.log('Starting rescue orbit ' + size + 'x' + size);
    // Fresh context and device per resolution avoid cumulative allocations.
    const context = await browser.newContext({
      viewport: { width: Math.max(size, 80), height: Math.max(size, 80) },
    });
    const page = await context.newPage();
    page.on('console', (m) => {
      if (m.type() === 'log') console.log(m.text());
    });
    page.on('pageerror', (e) => console.error(e.message));
    const query = new URLSearchParams({
      rescueOwners: owners,
      rescueNeighbors: neighbors,
      rescuePresentation: presentation,
    });
    if (diagnostics) query.set('rescueDiagnostics', '');
    if (retentionDiagnostics) query.set('rescueRetentionDiagnostics', '');
    await page.goto(
      'http://127.0.0.1:3112/webgpu-raytracing/__rescue-benchmark' + '?' + query
    );
    const run = await page.evaluate(
      async ({
        size,
        steps,
        stationary,
        depth,
        samples,
        grace,
        linearRange,
        cellFootprint,
        layers,
        layerCoverage,
        diagnostics,
        retentionDiagnostics,
        owners,
        fallback,
        presentation,
        profileFrames,
      }) => {
        const root = '/webgpu-raytracing/';
        const analysePlacement = diagnostics
          ? (await import(root + 'tests/support/rescuePlacement.ts'))
              .analyseRescuePlacement
          : undefined;
        const [
          { createRenderer },
          { createTestState },
          { cube, wall },
          { createRescueValidator },
          { sampleHistoryLayout },
          {
            SamplingMethod,
            SampleRetention,
            ProjectionType,
            ReconstructionFilter,
            viewportSampleCapacity,
          },
          { mat4, quat, vec3 },
        ] = await Promise.all([
          import(root + 'src/render.ts'),
          import(root + 'tests/support/appState.ts'),
          import(root + 'tests/support/secondaryScene.ts'),
          import(root + 'tests/support/rescueValidation.ts'),
          import(root + 'src/shaders/sampleHistory.ts'),
          import(root + 'src/store.ts'),
          import(root + 'node_modules/gl-matrix/esm/index.js'),
        ]);
        const canvas = document.createElement('canvas');
        canvas.style.cssText = `width:${size}px;height:${size}px`;
        document.body.append(canvas);
        const state = createTestState();
        state.setSettings({
          resolutionScale: 1,
          randomSeed: 42,
          sampling: { method: SamplingMethod.FAST },
          multiview: {
            enabled: false,
            reprojectionCapacityScale: grace,
            linearRange,
          },
          reprojection: {
            secondaryPlanes: true,
            secondaryDepthResolution: depth,
            cellFootprint,
            preserveUnassigned: fallback,
          },
          camera: {
            projectionType: ProjectionType.Perspective,
            fov: Math.PI / 3,
            jitterStrength: 1,
            near: 0.01,
            far: 1000,
          },
          gBuffer: { layers, samples, policy: SampleRetention.KeepFirst },
          gi: { enabled: false, bouncesDepth: 1, samplesPerBounce: samples },
          reconstruction: ReconstructionFilter.None,
          reconstructionOptions: { emaEnabled: false, fillHoles: false },
          bloom: { enabled: false },
          motionBlur: { enabled: false },
          debugCacheStatistics: false,
        });
        let renderer, validator, profiler;
        const validationErrors = [];
        let frames = 0;
        const pose = (angle, initial = false) => {
          const position = vec3.fromValues(
              5 * Math.sin(angle),
              1.4,
              5 * Math.cos(angle)
            ),
            world = mat4.targetTo(
              mat4.create(),
              position,
              [0, 0, 0],
              [0, 1, 0]
            ),
            q = mat4.getRotation(quat.create(), world);
          if (initial) state.setCamera(Array.from(position), Array.from(q));
          else {
            state.setRuntime('position', position);
            state.setRuntime('orientation', q);
            state.cameraMoved();
          }
        };
        const frame = async () => {
          const start = performance.now();
          await renderer.renderFrame(start);
          frames++;
          const ms = performance.now() - start;
          if (state.runtime.error) throw Error(state.runtime.error);
          if (renderer.deviceLostReason) throw Error(renderer.deviceLostReason);
          return ms;
        };
        const summarize = (values) => {
          const sorted = [...values].sort((a, b) => a - b);
          return {
            frames: values.length,
            medianMs:
              (sorted[Math.floor((sorted.length - 1) / 2)] +
                sorted[Math.floor(sorted.length / 2)]) /
              2,
            p95Ms: sorted[Math.ceil(sorted.length * 0.95) - 1],
            meanMs: values.reduce((a, b) => a + b, 0) / values.length,
          };
        };
        let initialPixelCounts;
        const visible = async (baseline = false) => {
          let count = 0,
            holes = 0,
            pixels = 0;
          const layers = [],
            pixelCounts = [];
          for (let layer = 0; layer < state.store.gBuffer.layers; layer++) {
            const image = await renderer.captureLinear(layer);
            let observations = 0,
              empty = 0,
              underfilled = 0,
              overfilled = 0;
            for (let i = 3; i < image.pixels.length; i += 4) {
              pixelCounts.push(image.pixels[i]);
              count += image.pixels[i];
              holes += image.pixels[i] === 0 ? 1 : 0;
              pixels++;
              observations += image.pixels[i];
              empty += image.pixels[i] === 0 ? 1 : 0;
              underfilled += image.pixels[i] < samples ? 1 : 0;
              overfilled += image.pixels[i] > samples ? 1 : 0;
            }
            layers.push({
              layer,
              observations,
              empty,
              underfilled,
              overfilled,
            });
          }
          if (baseline) initialPixelCounts = pixelCounts;
          return {
            observations: count,
            emptyLayerPixels: holes,
            layerPixels: pixels,
            layers,
            changedLayerPixels: pixelCounts.reduce(
              (n, v, i) => n + (v !== initialPixelCounts[i] ? 1 : 0),
              0
            ),
          };
        };
        try {
          renderer = await createRenderer(canvas, state);
          if (profileFrames) {
            const { createGpuPassProfiler } = await import(
              root + 'scripts/support/gpu-pass-profiler.mjs'
            );
            profiler = createGpuPassProfiler(renderer.debugGPU.device);
          }
          renderer.debugGPU.device.addEventListener('uncapturederror', (e) =>
            validationErrors.push(e.error.message)
          );
          const loadStart = performance.now();
          await renderer.loadScene({
            name: 'Orbit cube in a corner',
            models: [
              cube(),
              wall([
                [-4, -1.2, -4],
                [4, -1.2, -4],
                [4, -1.2, 4],
                [-4, -1.2, 4],
              ]),
              wall([
                [-4, -1.2, -2],
                [-4, 4, -2],
                [4, 4, -2],
                [4, -1.2, -2],
              ]),
              wall([
                [-2, -1.2, -4],
                [-2, -1.2, 4],
                [-2, 4, 4],
                [-2, 4, -4],
              ]),
            ],
            materials: [
              {
                name: 'Green cube',
                color: vec3.create(),
                emission: vec3.fromValues(0, 1, 0),
                doubleSided: true,
              },
              {
                name: 'Red walls',
                color: vec3.create(),
                emission: vec3.fromValues(1, 0, 0),
                doubleSided: true,
              },
            ],
          });
          pose(0.5, true);
          await frame();
          const loadMs = performance.now() - loadStart;
          console.log(
            `${size}x${size}: populated N=${samples}, grace=${grace}, D=${depth}, b=${linearRange}`
          );
          const memory = renderer.memoryReport;
          const initialVisible = await visible(true);
          state.setSettings({ pixelRenderProbability: 0 });
          validator = await createRescueValidator(
            renderer,
            sampleHistoryLayout(
              size * size * layers,
              viewportSampleCapacity(state.store)
            ),
            frames
          );
          const layerSurvey = layerCoverage
            ? (await import(root + 'tests/support/rescueLayerCoverage.ts'))
                .rescueLayerCoverage
            : undefined;
          const survey = async () =>
            layerSurvey?.(
              renderer,
              frames,
              size,
              size,
              layers,
              viewportSampleCapacity(state.store),
              depth
            );
          const checkpoints = [
            {
              step: 0,
              ...(await validator.check(frames)),
              layerCoverage: await survey(),
            },
          ];
          // Warm up the p=0 branch and stationary maps before collecting timings.
          for (let i = 0; i < 12; i++) await frame();
          const still = [];
          for (let i = 0; i < stationary; i++) still.push(await frame());
          const moving = [];
          const retentionEvents = {
            inDomain: 0,
            outOfDomain: 0,
            retiredByPolicy: 0,
            inDomainFinite: 0,
            inDomainBackground: 0,
            noCapacity: 0,
            unreachable: 0,
            competition: 0,
            noDepthRange: 0,
          };
          for (let i = 0; i < steps; i++) {
            pose(i === steps - 1 ? 0.5 : 0.5 + ((i + 1) * 2 * Math.PI) / steps);
            moving.push(await frame());
            if (retentionDiagnostics) {
              const metrics = await renderer.inspectSecondaryMetrics();
              for (const key of Object.keys(retentionEvents))
                retentionEvents[key] +=
                  metrics.unmatched[key] ?? metrics.placement[key];
            }
            if ((i + 1) % 30 === 0 || i === steps - 1) {
              const failures = diagnostics
                ? await renderer.inspectSecondaryFailures()
                : null;
              const placement = failures
                ? analysePlacement(
                    failures,
                    await renderer.readBuffer(
                      'Sample history ' + ((frames - 1) % 2)
                    )
                  )
                : undefined;
              checkpoints.push({
                step: i + 1,
                ...(await validator.check(frames)),
                pool: await renderer.inspectSecondaryMetrics(),
                placement,
                layerCoverage: await survey(),
              });
              if (placement)
                console.log(
                  'Placement ' +
                    size +
                    ' at ' +
                    (i + 1) +
                    ' ' +
                    JSON.stringify(placement.counts)
                );
            }
            if ((i + 1) % 90 === 0)
              console.log(`${size}x${size}: ${i + 1}/${steps} orbit moves`);
          }
          const recoveredVisible = await visible();
          const profiles = [];
          for (const moving of [false, true]) {
            for (let i = 0; i < profileFrames; i++) {
              if (moving) pose(0.5 + ((i + 1) * 2 * Math.PI) / steps);
              profiler.begin();
              const wallMs = await frame();
              profiles.push({ moving, wallMs, stages: await profiler.end() });
            }
          }
          const coveragePass = recoveredVisible.layers.every(
            (l) => l.underfilled === 0 && l.overfilled === 0
          );
          const failed = checkpoints.filter(
            (c) =>
              c.unknown ||
              c.duplicates ||
              c.changedRadiance ||
              c.missing ||
              c.total !== checkpoints[0].total ||
              c.pool?.dropped
          );
          return {
            size,
            depth,
            samples,
            layers,
            grace,
            linearRange,
            cellFootprint,
            owners,
            fallback,
            presentation,
            steps,
            degreesPerStep: 360 / steps,
            gpu: renderer.debugGPU.info,
            limits: memory.limits,
            loadMs,
            memory,
            validationBytes: validator.bytes,
            initialVisible,
            recoveredVisible,
            checkpoints,
            stationary: summarize(still),
            moving: summarize(moving),
            timings: { stationary: still, moving },
            profiles,
            validationErrors,
            timingIncludesDiagnostics: diagnostics || retentionDiagnostics,
            retentionEvents: retentionDiagnostics ? retentionEvents : undefined,
            retentionPass: checkpoints.every(
              (c) => !c.missing && !c.unknown && !c.changedRadiance
            ),
            ownershipPass: checkpoints.every((c) => !c.duplicates),
            coveragePass,
            // Keep the strict N-per-pixel gate separate from recovery of the
            // actual initial distribution (which may have f32 boundary holes).
            roundTripPass:
              failed.length === 0 &&
              validationErrors.length === 0 &&
              recoveredVisible.changedLayerPixels === 0,
            pass:
              failed.length === 0 &&
              coveragePass &&
              validationErrors.length === 0 &&
              initialVisible.observations === recoveredVisible.observations,
          };
        } catch (error) {
          return {
            size,
            depth,
            samples,
            grace,
            linearRange,
            steps,
            error: String(error),
            validationErrors,
            memory: renderer?.memoryReport,
          };
        } finally {
          validator?.dispose();
          profiler?.dispose();
          await renderer?.dispose();
          state.disposeState();
          canvas.remove();
        }
      },
      {
        size,
        steps,
        stationary,
        depth,
        samples,
        grace,
        linearRange,
        cellFootprint,
        layers,
        layerCoverage,
        diagnostics,
        retentionDiagnostics,
        owners,
        fallback,
        presentation,
        profileFrames,
      }
    );
    results.push(run);
    await writeFile(
      `${directory}/results.json`,
      JSON.stringify(
        {
          protocol: diagnostics
            ? 'rescue-placement-v1'
            : 'rescue-resolution-v2',
          browser: browser.version(),
          steps,
          depth,
          samples,
          grace,
          linearRange,
          cellFootprint,
          layers,
          layerCoverage,
          timingContext:
            process.env.RESCUE_CONTENDED === '1'
              ? 'GPU contended'
              : 'unspecified',
          diagnostics,
          retentionDiagnostics,
          owners,
          neighbors,
          fallback,
          presentation,
          profileFrames,
          results,
        },
        null,
        2
      )
    );
    console.log(
      JSON.stringify({
        size,
        pass: run.pass,
        error: run.error,
        initial: run.checkpoints?.[0],
        final: run.checkpoints?.at(-1),
        memoryMiB: run.memory?.totalBytes / 2 ** 20,
        stationary: run.stationary,
        moving: run.moving,
      })
    );
    await context.close();
  }
} finally {
  await browser?.close();
  await server.close();
}
if (results.some((r) => !r.pass)) process.exitCode = 1;
