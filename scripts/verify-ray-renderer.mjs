import { createServer } from 'vite';
import { chromium } from 'playwright';
import { mkdir, writeFile } from 'node:fs/promises';

const options = {
  scenes: (
    process.env.RAY_SCENES ?? 'reference,bistro-exterior,emerald-day'
  ).split(','),
  width: Number(process.env.RAY_WIDTH ?? 320),
  height: Number(process.env.RAY_HEIGHT ?? 180),
  frames: Number(process.env.RAY_FRAMES ?? 64),
  depth: Number(process.env.RAY_DEPTH ?? 64),
  batch: Number(process.env.RAY_BATCH ?? 65536),
  gi: process.env.RAY_GI !== '0',
  resize: process.env.RAY_RESIZE !== '0',
  profiles: process.env.RAY_PROFILES !== '0',
  budgets: (process.env.RAY_PROFILE_BUDGETS ?? '0,0.25,1,4')
    .split(',')
    .map(Number),
  profileFrames: Number(process.env.RAY_PROFILE_FRAMES ?? 3),
};
const output = process.env.RAY_OUTPUT ?? '.cache/ray-acceptance';
const server = await createServer({
  server: { host: '127.0.0.1', port: 3118, strictPort: true, hmr: false },
  plugins: [
    {
      name: 'ray-check-page',
      configureServer(s) {
        s.middlewares.use('/ray-check', (_, r) => {
          r.setHeader('Content-Type', 'text/html');
          r.end('<html><body></body></html>');
        });
      },
    },
  ],
});
let browser;
let watchdog;
let lastHeartbeat = Date.now();
const checkpoints = [];
try {
  await mkdir(output, { recursive: true });
  await server.listen();
  browser = await chromium.launch({
    channel: process.env.CHROME_CHANNEL ?? 'chrome',
    headless: true,
    args: ['--enable-unsafe-webgpu'],
  });
  const page = await browser.newPage({
    viewport: { width: options.width, height: options.height },
  });
  const browserEvents = await browser.newBrowserCDPSession();
  await browserEvents.send('Target.setDiscoverTargets', { discover: true });
  const pageFailure = new Promise((_, reject) => {
    page.once('crash', () =>
      reject(Error('Renderer page crashed during acceptance'))
    );
    browserEvents.on('Target.targetCrashed', (event) =>
      reject(Error('Browser target crashed: ' + JSON.stringify(event)))
    );
    watchdog = setInterval(() => {
      if (Date.now() - lastHeartbeat > 180000)
        reject(Error('Renderer page stopped responding for three minutes'));
    }, 1000);
  });
  await page.exposeFunction('rayAcceptanceCheckpoint', async (entry) => {
    checkpoints.push(entry);
    await writeFile(
      output + '/results.json',
      JSON.stringify(
        {
          date: new Date().toISOString(),
          browser: browser.version(),
          options,
          results: checkpoints,
        },
        null,
        2
      )
    );
    await page.screenshot({ path: output + '/' + entry.id + '.png' });
  });
  page.on('console', (m) => {
    lastHeartbeat = Date.now();
    if (m.text().startsWith('[rays]') || m.type() === 'error')
      console.log(m.text());
  });
  page.on('pageerror', (e) => console.error(e.message));
  page.on('framenavigated', (frame) => {
    if (frame === page.mainFrame())
      console.log('[rays] Navigation ' + frame.url());
  });
  await page.goto(
    'http://127.0.0.1:3118/ray-check?profile&ray-batch=' + options.batch
  );
  const evaluation = page.evaluate(async (options) => {
    const { createRenderer } = await import('/webgpu-raytracing/src/render.ts');
    const { createAppState } = await import('/webgpu-raytracing/src/store.ts');
    const { loadCatalogScene, resetScene } = await import(
      '/webgpu-raytracing/src/scene/catalog.ts'
    );
    const dispatchState = (words) => ({
      remaining: words[14],
      batchJobs: words[16],
      failed: words[26],
    });
    const { setRayCacheAdmissionFrozen, rayBatchCapacity } = await import(
      '/webgpu-raytracing/src/rays/settings.ts'
    );
    const { createGpuPassProfiler } = await import(
      '/webgpu-raytracing/scripts/support/gpu-pass-profiler.mjs'
    );
    const state = createAppState(),
      canvas = document.createElement('canvas');
    canvas.style.cssText = `width:${options.width}px;height:${options.height}px`;
    document.body.append(canvas);
    const renderer = await createRenderer(canvas, state),
      device = renderer.debugGPU.device,
      errors = [];
    device.addEventListener('uncapturederror', (e) =>
      errors.push(e.error.message)
    );
    const profiler = createGpuPassProfiler(device),
      results = [];
    const status = setInterval(
      () => console.log('[rays] ' + state.runtime.loadingTitle),
      15000
    );
    try {
      for (const id of options.scenes) {
        setRayCacheAdmissionFrozen(false);
        console.log('[rays] Loading ' + id);
        await renderer.unloadScene();
        console.log('[rays] Previous scene released; fetching ' + id);
        let asset = await loadCatalogScene(
          id,
          'full',
          (message) => console.log('[rays] ' + id + ': ' + message),
          undefined,
          renderer.textureCompressionSupported
        );
        resetScene(state, asset, id);
        state.setSettings({
          resolutionScale: 1,
          gi: { enabled: options.gi },
          reprojection: { secondaryDepthResolution: options.depth },
          bloom: { enabled: false },
          motionBlur: { enabled: false },
          reconstructionOptions: { emaEnabled: false, fillHoles: false },
          rayBudget: {
            enabled: true,
            unit: 'samples',
            scaling: 'per-pixel',
            perPixel: 1,
          },
        });
        await renderer.loadScene(asset);
        // Do not keep the previous iteration's multi-gigabyte CPU scene in an
        // async-function register while awaiting the next scene's parsing.
        // The renderer owns the live scene until unloadScene releases it.
        asset = undefined;
        const startupRevision = state.runtime.historyRevision;
        // Imported animation/environment state can settle on its first frame.
        // Start motion assertions after that real scene initialization.
        await renderer.renderFrame(performance.now());
        await renderer.readBuffer('Ray job dispatch state', 0, 128);
        const position = Array.from(state.runtime.position),
          orientation = Array.from(state.runtime.orientation);
        const entry = {
          id,
          startupInvalidations: state.runtime.historyRevision - startupRevision,
          gpu: renderer.debugGPU.info,
          errors: [],
          stationary: [],
          moving: [],
          profiles: [],
          maxPending: 0,
          settings: JSON.parse(JSON.stringify(state.store)),
          batchCapacity: rayBatchCapacity(
            state.runtime.view[0] * state.runtime.view[1],
            state.store,
            device.limits
          ),
        };
        const revision = state.runtime.historyRevision;
        for (const moving of [false, true]) {
          for (let i = 0; i < options.frames; i++) {
            if (moving) {
              const angle = 0.08 * Math.sin((i / options.frames) * Math.PI * 2),
                s = Math.sin(angle / 2),
                c = Math.cos(angle / 2),
                q = orientation;
              state.setRuntime(
                'orientation',
                new Float32Array([
                  q[0] * c - q[2] * s,
                  q[1] * c + q[3] * s,
                  q[2] * c + q[0] * s,
                  q[3] * c - q[1] * s,
                ])
              );
              state.cameraMoved();
            }
            const start = performance.now();
            await renderer.renderFrame(start);
            entry[moving ? 'moving' : 'stationary'].push(
              performance.now() - start
            );
            // Explicit acceptance readback, outside ordinary renderer scheduling.
            if (i % 8 === 7 || i === options.frames - 1) {
              const r = dispatchState(
                new Uint32Array(
                  await renderer.readBuffer('Ray job dispatch state', 0, 128)
                )
              );
              if (r.failed)
                throw Error('Lighting job exceeded its execution bound');
            }
            if (state.runtime.error) throw Error(state.runtime.error);
          }
          if (state.runtime.historyRevision !== revision)
            throw Error(
              `${moving ? 'Camera movement' : 'Stationary rendering'} invalidated GI history: ${revision} → ${state.runtime.historyRevision}`
            );
          console.log(
            '[rays] ' +
              id +
              ' ' +
              (moving ? 'moving' : 'stationary') +
              ' completed'
          );
        }
        state.setRuntime('orientation', new Float32Array(orientation));
        state.cameraMoved();
        setRayCacheAdmissionFrozen(true);
        for (const perPixel of options.profiles ? options.budgets : []) {
          state.setSettings({ rayBudget: { perPixel } });
          for (let warm = 0; warm < 2; warm++) {
            await renderer.renderFrame(performance.now());
            await device.queue.onSubmittedWorkDone();
          }
          for (let i = 0; i < options.profileFrames; i++) {
            profiler.begin();
            const start = performance.now();
            await renderer.renderFrame(start);
            const submitMs = performance.now() - start,
              stages = await profiler.end();
            const counters = dispatchState(
              new Uint32Array(
                await renderer.readBuffer('Ray job dispatch state', 0, 128)
              )
            );
            const allowance = Math.floor(
              perPixel * state.runtime.view[0] * state.runtime.view[1]
            );
            if (counters.failed)
              throw Error(
                `Invalid complete-job profile: ${JSON.stringify(counters)}, allowance ${allowance}`
              );
            entry.profiles.push({
              perPixel,
              submitMs,
              stages,
              rays: {
                ...state.runtime.rays,
                ...counters,
                allowance,
              },
              cpu: renderer.debugGPU.profiling.lastFrame,
            });
          }
        }
        setRayCacheAdmissionFrozen(false);
        for (const scale of options.resize ? [0.5, 1] : []) {
          state.setSettings({
            resolutionScale: scale,
            rayBudget: { perPixel: 1 },
          });
          await renderer.resize();
          for (let i = 0; i < 8; i++)
            await renderer.renderFrame(performance.now());
          await device.queue.onSubmittedWorkDone();
        }
        entry.memory = renderer.memoryReport;
        entry.rays = { ...state.runtime.rays };
        entry.lost = renderer.debugGPU.lostReason;
        entry.errors = errors.splice(0);
        if (entry.lost || entry.errors.length)
          throw Error(
            JSON.stringify({ lost: entry.lost, errors: entry.errors })
          );
        results.push(entry);
        await window.rayAcceptanceCheckpoint(entry);
        console.log(
          '[rays] ' +
            id +
            ' passed; ' +
            (entry.memory.totalBytes / 1048576).toFixed(1) +
            ' MiB'
        );
      }
    } finally {
      clearInterval(status);
      profiler.dispose();
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
    return results;
  }, options);
  const results = await Promise.race([evaluation, pageFailure]);
  await mkdir(output, { recursive: true });
  await writeFile(
    output + '/results.json',
    JSON.stringify(
      {
        date: new Date().toISOString(),
        browser: browser.version(),
        options,
        results,
      },
      null,
      2
    )
  );
  console.log(
    results.map((r) => ({
      scene: r.id,
      memoryMiB: r.memory.totalBytes / 1048576,
      maxPending: r.maxPending,
      errors: r.errors,
    }))
  );
} catch (error) {
  await writeFile(
    output + '/failure.json',
    JSON.stringify(
      {
        error: String(error),
        options,
        completed: checkpoints.map((c) => c.id),
      },
      null,
      2
    )
  );
  throw error;
} finally {
  clearInterval(watchdog);
  await browser?.close();
  await server.close();
}
