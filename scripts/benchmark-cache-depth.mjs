import { mkdir, writeFile } from 'node:fs/promises';
import { chromium } from 'playwright';
import { createServer } from 'vite';

const neighborSamples = Number(process.env.DEPTH_NEIGHBORS ?? 1);
const graceSamples = Number(process.env.DEPTH_GRACE ?? 1);
if (
  ![neighborSamples, graceSamples].every(
    (n) => Number.isInteger(n) && n >= 0 && n <= 64
  )
)
  throw Error('Invalid cell capacities');
const sizes = (process.env.DEPTH_SIZES ?? '256,512').split(',').map(Number);
const counts = (process.env.DEPTH_LAYERS ?? '1,2,4,8,16')
  .split(',')
  .map(Number);
const frames = Number(process.env.DEPTH_FRAMES ?? 24);
const lookupLayers = Number(process.env.DEPTH_LOOKUP_LAYERS ?? 8);
const warmMs = Number(process.env.DEPTH_WARM_MS ?? 0);
const mode = process.env.DEPTH_MODE ?? 'both';
const output = process.env.DEPTH_OUTPUT ?? '.cache/cache-depth-profile';
if (
  !sizes.every((n) => Number.isInteger(n) && n > 0) ||
  !counts.every((n) => Number.isInteger(n) && n >= 1 && n <= 16) ||
  !Number.isInteger(frames) ||
  frames < 4 ||
  !Number.isInteger(lookupLayers) ||
  lookupLayers > 16 ||
  lookupLayers < 1 ||
  !Number.isFinite(warmMs) ||
  warmMs < 0 ||
  (mode !== 'configured' && !counts.some((n) => n <= lookupLayers)) ||
  !['lookup', 'configured', 'both'].includes(mode)
)
  throw Error('Invalid depth benchmark settings');
await mkdir(output, { recursive: true });
const server = await createServer({
  server: { host: '127.0.0.1', port: 3113, strictPort: true, hmr: false },
  plugins: [
    {
      name: 'cache-depth-page',
      configureServer(server) {
        server.middlewares.use((req, res, next) => {
          if (req.url?.split('?')[0] !== '/webgpu-raytracing/__cache-depth')
            return next();
          res.setHeader('Content-Type', 'text/html');
          res.end('<!doctype html><body style="margin:0"></body>');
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
  const cases = sizes.flatMap((size) => [
    ...(mode !== 'configured'
      ? [{ kind: 'lookup', size, layers: lookupLayers }]
      : []),
    ...(mode !== 'lookup'
      ? counts.map((layers) => ({ kind: 'configured', size, layers }))
      : []),
  ]);
  for (const fixture of cases) {
    console.log('Starting ' + JSON.stringify(fixture));
    const context = await browser.newContext({
      viewport: { width: fixture.size, height: fixture.size },
    });
    const page = await context.newPage();
    page.on('pageerror', (e) => console.error(e.message));
    await page.goto('http://127.0.0.1:3113/webgpu-raytracing/__cache-depth');
    const result = await page.evaluate(
      async ({
        fixture,
        counts,
        frames,
        warmMs,
        neighborSamples,
        graceSamples,
      }) => {
        const root = '/webgpu-raytracing/';
        const [
          { createRenderer },
          { createTestState },
          { cube, wall },
          { createRescueValidator },
          { sampleHistoryLayout },
          settings,
          { mat4, quat, vec3 },
          { createGpuPassProfiler },
        ] = await Promise.all([
          import(root + 'src/render.ts'),
          import(root + 'tests/support/appState.ts'),
          import(root + 'tests/support/secondaryScene.ts'),
          import(root + 'tests/support/rescueValidation.ts'),
          import(root + 'src/shaders/sampleHistory.ts'),
          import(root + 'src/store.ts'),
          import(root + 'node_modules/gl-matrix/esm/index.js'),
          import(root + 'scripts/support/gpu-pass-profiler.mjs'),
        ]);
        const { size, layers, kind } = fixture;
        const canvas = document.createElement('canvas');
        canvas.style.cssText = `width:${size}px;height:${size}px`;
        document.body.append(canvas);
        const state = createTestState();
        state.setSettings({
          resolutionScale: 1,
          randomSeed: 42,
          sampling: { method: settings.SamplingMethod.FAST },
          multiview: {
            enabled: false,
            reprojectionCapacityScale: 2,
            linearRange: 1,
          },
          reprojection: {
            secondaryPlanes: true,
            secondaryDepthResolution: 128,
            cellFootprint: 1.5,
          },
          camera: {
            projectionType: settings.ProjectionType.Perspective,
            fov: Math.PI / 3,
            jitterStrength: 1,
            near: 0.01,
            far: 1000,
          },
          gBuffer: {
            layers,
            samples: 1,
            neighborSamples,
            graceSamples,
            policy: settings.SampleRetention.KeepFirst,
          },
          gi: { enabled: false, bouncesDepth: 1, samplesPerBounce: 1 },
          reconstruction: settings.ReconstructionFilter.None,
          reconstructionOptions: { emaEnabled: false, fillHoles: false },
          bloom: { enabled: false },
          motionBlur: { enabled: false },
          debugCacheStatistics: false,
        });
        let renderer,
          profiler,
          validator,
          device,
          originalCreate,
          originalEncoder,
          warmBuffer,
          warmPipeline,
          warmBindings;
        const errors = [],
          variants = new Map();
        let compose,
          descriptor,
          limit = `${layers}:${layers}:true`,
          counter = 0;
        const pose = (angle, first = false) => {
          const p = vec3.fromValues(
            5 * Math.sin(angle),
            1.4,
            5 * Math.cos(angle)
          );
          const q = mat4.getRotation(
            quat.create(),
            mat4.targetTo(mat4.create(), p, [0, 0, 0], [0, 1, 0])
          );
          if (first) state.setCamera(Array.from(p), Array.from(q));
          else {
            state.setRuntime('position', p);
            state.setRuntime('orientation', q);
            state.cameraMoved();
          }
        };
        const frame = async (profile = false) => {
          if (profile) profiler.begin();
          const t = performance.now();
          await renderer.renderFrame(t);
          counter++;
          const wallMs = performance.now() - t;
          if (state.runtime.error || renderer.deviceLostReason)
            throw Error(state.runtime.error || renderer.deviceLostReason);
          return profile
            ? { wallMs, stages: await profiler.end() }
            : { wallMs };
        };
        // Optional clock conditioning. Complete every synthetic dispatch before
        // starting a measured frame, so it never overlaps measured rendering.
        const warmGPU = async () => {
          if (!warmMs) return;
          if (!warmBuffer) {
            warmBuffer = device.createBuffer({
              size: 262144 * 4,
              usage: GPUBufferUsage.STORAGE,
            });
            warmPipeline = device.createComputePipeline({
              layout: 'auto',
              compute: {
                entryPoint: 'clockWarmup',
                module: device.createShaderModule({
                  code: `
              @group(0) @binding(0) var<storage,read_write> output:array<f32>;
              @compute @workgroup_size(64) fn clockWarmup(@builtin(global_invocation_id) id:vec3u){
                var v=f32(id.x)*.000001+output[id.x];
                for(var k=0u;k<8192u;k++){v=fract(v*1.001+.131);}
                output[id.x]=v;
              }`,
                }),
              },
            });
            warmBindings = device.createBindGroup({
              layout: warmPipeline.getBindGroupLayout(0),
              entries: [{ binding: 0, resource: { buffer: warmBuffer } }],
            });
          }
          const until = performance.now() + warmMs;
          do {
            const encoder = device.createCommandEncoder(),
              pass = encoder.beginComputePass();
            pass.setPipeline(warmPipeline);
            pass.setBindGroup(0, warmBindings);
            pass.dispatchWorkgroups(4096);
            pass.end();
            device.queue.submit([encoder.finish()]);
            await device.queue.onSubmittedWorkDone();
          } while (performance.now() < until);
        };
        const summary = (rows) => {
          const stats = (values) => {
            const v = values.toSorted((a, b) => a - b);
            return {
              median:
                (v[Math.floor((v.length - 1) / 2)] +
                  v[Math.floor(v.length / 2)]) /
                2,
              p95: v[Math.ceil(v.length * 0.95) - 1],
              mean: v.reduce((a, b) => a + b, 0) / v.length,
            };
          };
          const names = [
            ...new Set(rows.flatMap((r) => Object.keys(r.stages))),
          ];
          return {
            frames: rows.length,
            wallMs: stats(rows.map((r) => r.wallMs)),
            gpuPassMs: stats(
              rows.map((r) =>
                Object.values(r.stages).reduce((a, b) => a + b.gpuMs, 0)
              )
            ),
            stages: Object.fromEntries(
              names.map((name) => [
                name,
                {
                  gpuMs: stats(rows.map((r) => r.stages[name]?.gpuMs ?? 0)),
                  passes: stats(rows.map((r) => r.stages[name]?.passes ?? 0)),
                },
              ])
            ),
          };
        };
        const coverage = async () => {
          const image = await renderer.captureLinear(0);
          let pixels = 0,
            observations = 0;
          for (let i = 3; i < image.pixels.length; i += 4) {
            pixels += Number(image.pixels[i] > 0);
            observations += image.pixels[i];
          }
          return { pixels, observations };
        };
        try {
          renderer = await createRenderer(canvas, state);
          device = renderer.debugGPU.device;
          device.addEventListener('uncapturederror', (e) =>
            errors.push(e.error.message)
          );
          profiler = createGpuPassProfiler(device);
          if (kind === 'lookup') {
            originalCreate = device.createComputePipeline;
            originalEncoder = device.createCommandEncoder;
            device.createComputePipeline = function (d) {
              const p = originalCreate.call(this, d);
              if (d.compute.entryPoint === 'rescueCompose') {
                compose = p;
                descriptor = d;
              }
              return p;
            };
            device.createCommandEncoder = function (d) {
              const encoder = originalEncoder.call(this, d),
                begin = encoder.beginComputePass.bind(encoder);
              encoder.beginComputePass = function (d) {
                const pass = begin(d),
                  set = pass.setPipeline.bind(pass);
                pass.setPipeline = (p) =>
                  set(p === compose ? (variants.get(limit) ?? p) : p);
                return pass;
              };
              return encoder;
            };
          }
          await renderer.loadScene({
            name: 'Depth scaling: cube in a corner',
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
                name: 'Cube',
                color: vec3.create(),
                emission: vec3.fromValues(0, 1, 0),
                doubleSided: true,
              },
              {
                name: 'Walls',
                color: vec3.create(),
                emission: vec3.fromValues(1, 0, 0),
                doubleSided: true,
              },
            ],
          });
          pose(0.5, true);
          await frame();
          state.setSettings({ pixelRenderProbability: 0 });
          // Force the p=0 pipelines before freezing the descriptor and population.
          for (let i = 0; i < 4; i++) await frame();
          const memory = renderer.memoryReport;
          validator = await createRescueValidator(
            renderer,
            sampleHistoryLayout(
              size * size * layers,
              settings.viewportSampleCapacity(state.store)
            ),
            counter
          );
          const initial = await validator.check(counter);
          if (
            initial.missing ||
            initial.unknown ||
            initial.duplicates ||
            initial.changedRadiance
          )
            throw Error('Invalid initial population');
          if (kind === 'lookup') {
            if (!descriptor || descriptor.layout === 'auto')
              throw Error('Explicit compose pipeline layout required');
            const cases = [
              { outputLayers: layers, recovery: true },
              { outputLayers: 1, recovery: true },
              { outputLayers: 1, recovery: false },
            ].flatMap(({ outputLayers, recovery }) =>
              counts
                .filter((n) => n <= layers)
                .map((lookupLayers) => ({
                  outputLayers,
                  lookupLayers,
                  recovery,
                  key: `${outputLayers}:${lookupLayers}:${recovery}`,
                }))
            );
            for (const c of cases)
              variants.set(
                c.key,
                originalCreate.call(device, {
                  ...descriptor,
                  compute: {
                    ...descriptor.compute,
                    constants: {
                      ...descriptor.compute.constants,
                      cachePresentationLayers: c.lookupLayers,
                      cachePresentationOutputs: c.outputLayers,
                      cachePresentationRecovery: Number(c.recovery),
                    },
                  },
                })
              );
            const samples = Object.fromEntries(cases.map((c) => [c.key, []])),
              quality = {};
            for (let i = 0; i < 48; i++) await frame();
            // Alternate order across rounds to reduce clock/thermal/order bias.
            for (let round = 0; round < 3; round++)
              for (const c of round % 2 ? [...cases].reverse() : cases) {
                limit = c.key;
                for (let i = 0; i < 4; i++) await frame();
                await warmGPU();
                for (let i = 0; i < Math.ceil(frames / 3); i++)
                  samples[c.key].push(await frame(true));
                if (round === 0) quality[c.key] = await coverage();
              }
            const final = await validator.check(counter);
            if (
              final.total !== initial.total ||
              final.missing ||
              final.unknown ||
              final.duplicates ||
              final.changedRadiance
            )
              throw Error('Lookup comparison changed the retained population');
            return {
              ...fixture,
              gpu: renderer.debugGPU.info,
              initial,
              final,
              memoryBytes: memory.totalBytes,
              memoryResources: memory.resources.map(
                ({ label, bytes, category }) => ({ label, bytes, category })
              ),
              errors,
              measurements: cases.map((c) => ({
                lookupLayers: c.lookupLayers,
                outputLayers: c.outputLayers,
                recovery: c.recovery,
                coverage: quality[c.key],
                ...summary(samples[c.key]),
                raw: samples[c.key],
              })),
            };
          }
          for (let i = 0; i < 32; i++) await frame();
          await warmGPU();
          const still = [];
          for (let i = 0; i < frames; i++) still.push(await frame(true));
          const beforeMoving = await validator.check(counter),
            moving = [];
          // Small reversible steps: max ~.045 degrees/frame, not a depleted orbit.
          for (let i = 0; i < frames + 12; i++) {
            if (i === 12) await warmGPU();
            pose(0.5 + 0.003 * Math.sin(((i + 1) * Math.PI) / 12));
            const row = await frame(i >= 12);
            if (i >= 12) moving.push(row);
          }
          return {
            ...fixture,
            gpu: renderer.debugGPU.info,
            initial,
            beforeMoving,
            final: await validator.check(counter),
            memoryBytes: memory.totalBytes,
            memoryResources: memory.resources.map(
              ({ label, bytes, category }) => ({ label, bytes, category })
            ),
            coverage: await coverage(),
            errors,
            stationary: summary(still),
            moving: summary(moving),
            raw: { stationary: still, moving },
          };
        } catch (error) {
          return { ...fixture, error: String(error), errors };
        } finally {
          validator?.dispose();
          warmBuffer?.destroy();
          if (device && originalCreate)
            device.createComputePipeline = originalCreate;
          if (device && originalEncoder)
            device.createCommandEncoder = originalEncoder;
          profiler?.dispose();
          await renderer?.dispose();
          state.disposeState();
          canvas.remove();
        }
      },
      { fixture, counts, frames, warmMs, neighborSamples, graceSamples }
    );
    results.push(result);
    await writeFile(
      `${output}/results.json`,
      JSON.stringify(
        {
          protocol: 'cache-depth-v2',
          cellCapacities: {
            own: 1,
            neighbors: neighborSamples,
            grace: graceSamples,
          },
          browser: browser.version(),
          sizes,
          counts,
          frames,
          warmMs,
          results,
        },
        null,
        2
      )
    );
    console.log(
      JSON.stringify({
        ...fixture,
        error: result.error,
        initial: result.initial,
        final: result.final,
        memoryMiB: result.memoryBytes / 1048576,
        measurements: result.measurements?.map(
          ({
            lookupLayers,
            outputLayers,
            recovery,
            coverage,
            wallMs,
            gpuPassMs,
            stages,
          }) => ({
            lookupLayers,
            outputLayers,
            recovery,
            coverage,
            wallMs,
            gpuPassMs,
            compose: stages['compute:rescueCompose'],
          })
        ),
        stationary: result.stationary?.wallMs,
        moving: result.moving?.wallMs,
        errors: result.errors,
      })
    );
    await context.close();
    if (result.error || result.errors.length) process.exitCode = 1;
  }
} finally {
  await browser?.close();
  await server.close();
}
