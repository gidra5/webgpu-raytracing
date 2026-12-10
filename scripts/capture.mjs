import { chromium } from 'playwright';
import { createServer } from 'vite';
import { mkdir, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
const scene = process.argv[2] ?? 'reference',
  frames = Number(process.env.CAPTURE_FRAMES ?? 64);
const directory = resolve(process.env.CAPTURE_OUTPUT ?? '.cache/captures');
await mkdir(directory, { recursive: true });
const server = process.env.RENDERER_URL
  ? undefined
  : await createServer({
      server: { host: '127.0.0.1', port: 3105, strictPort: true, hmr: false },
    });
await server?.listen();
const browser = await chromium.launch({
  channel: process.env.CHROME_CHANNEL ?? 'chrome',
  headless: true,
  args: ['--enable-unsafe-webgpu'],
});
try {
  const page = await browser.newPage({
    viewport: {
      width: Number(process.env.CAPTURE_WIDTH ?? 1280),
      height: Number(process.env.CAPTURE_HEIGHT ?? 652),
    },
  });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (message) => {
    if (message.type() === 'error' || message.text().startsWith('[capture]'))
      console.log(message.text());
  });
  await page.goto(
    (process.env.RENDERER_URL ?? 'http://127.0.0.1:3105/webgpu-raytracing/') +
      '?capture&manual=1' +
      (process.env.CAPTURE_GPU_STAGES ? '&gpu-stages' : '')
  );
  await page.waitForFunction(() => window.rendererTest, undefined, {
    timeout: Number(process.env.CAPTURE_STARTUP_TIMEOUT_MS ?? 60000),
  });
  const measurements = await page.evaluate(
    async ({ scene, frames, profile, settings }) => {
      const { state, renderer, load } = window.rendererTest;
      const start = performance.now();
      // Existing capture controls describe pixel sampling. Opt into adaptive
      // budgets explicitly through CAPTURE_SETTINGS.rayBudget.enabled.
      const adaptive =
        settings.rayBudget?.enabled ?? settings.directionalSamples === true;
      settings = {
        ...settings,
        directionalSamples:
          settings.directionalSamples ??
          (adaptive ? state.store.directionalSamples : false),
        rayBudget: { enabled: adaptive, ...settings.rayBudget },
      };
      state.setSettings(settings);
      if (scene !== 'reference') await load(scene, profile);
      state.setSettings(settings);
      if (state.runtime.error || state.runtime.sceneId !== scene)
        throw new Error(state.runtime.error || 'Scene selection failed');
      console.log(
        '[capture] Loaded ' +
          scene +
          ' · ' +
          (renderer.memoryBytes / 1048576).toFixed(0) +
          ' MiB GPU allocations'
      );
      state.setSettings({
        randomSeed: 20250802,
        pixelRenderProbability: settings.pixelRenderProbability ?? 1,
      });
      const frameMs = [];
      for (let i = 0; i < frames; i++) {
        const now = performance.now();
        state.setTime(now);
        await renderer.renderFrame(now);
        frameMs.push(performance.now() - now);
        if (i % 4 === 0)
          console.log('[capture] Frame ' + (i + 1) + '/' + frames);
      }
      const data = window.rendererTest.scene();
      return {
        scene,
        gpu: renderer.debugGPU?.info,
        settings: JSON.parse(JSON.stringify(state.store)),
        width: document.querySelector('canvas').width,
        height: document.querySelector('canvas').height,
        gpuFrameMs: state.runtime.timings.render.gpu / 1e6,
        loadMs: state.runtime.loadMs,
        totalMs: performance.now() - start,
        memoryBytes: renderer.memoryBytes,
        memory: renderer.memoryReport,
        requestedLimits: renderer.debugGPU?.requestedLimits,
        sampling: JSON.parse(JSON.stringify(state.runtime.sampling)),
        frameMs,
        medianFrameMs: frameMs.slice(2).sort((a, b) => a - b)[
          Math.floor((frames - 2) / 2)
        ],
        framesRendered: state.runtime.counter,
        samplesPerFrame: state.store.gi.samplesPerBounce,
        retainedCapacity: state.store.gBuffer.samples,
        transportMetrics: await renderer.inspectTransport(),
        giMetrics: await renderer.inspectGI(),
        retainedSampleProbe: await renderer.inspectSamples(
          Math.floor(state.runtime.view[0] / 2),
          Math.floor(state.runtime.view[1] / 2),
          0
        ),
        error: state.runtime.error,
        camera: {
          position: [...state.runtime.position],
          orientation: [...state.runtime.orientation],
        },
        assetProfile: data.profile ?? 'full',
        textureResolution: state.runtime.textureResolution,
        meshes: data.models.length,
        triangles: data.models.reduce((sum, m) => sum + m.faces.length, 0),
      };
    },
    {
      scene,
      frames,
      profile: process.env.CAPTURE_PROFILE ?? 'full',
      settings: JSON.parse(process.env.CAPTURE_SETTINGS ?? '{}'),
    }
  );
  await page.addStyleTag({ content: '.settings-panel{visibility:hidden}' });
  await page.screenshot({ path: directory + '/' + scene + '.png' });
  await writeFile(
    directory + '/' + scene + '.json',
    JSON.stringify({ ...measurements, errors }, null, 2)
  );
  if (process.argv.includes('--motion')) {
    const movement = [];
    for (let frame = 0; frame < 36; frame++) {
      const sample = await page.evaluate(
        async ({ frame, camera }) => {
          const t = window.rendererTest;
          const phase = (frame / 35) * Math.PI * 2;
          t.state.setRuntime('position', [
            camera.position[0] + 0.25 * Math.sin(phase),
            camera.position[1] + 0.05 * Math.sin(phase * 0.5),
            camera.position[2],
          ]);
          t.state.cameraMoved();
          const now = performance.now();
          await t.renderer.renderFrame(now);
          return {
            frame,
            frameMs: performance.now() - now,
            counter: t.state.runtime.counter,
            historyRevision: t.state.runtime.historyRevision,
            error: t.state.runtime.error,
          };
        },
        { frame, camera: measurements.camera }
      );
      movement.push(sample);
      if ([0, 17, 35].includes(frame))
        await page.screenshot({
          path:
            directory +
            '/' +
            scene +
            '-motion-' +
            String(frame).padStart(3, '0') +
            '.png',
        });
    }
    await writeFile(
      directory + '/' + scene + '-motion.json',
      JSON.stringify(movement, null, 2)
    );
    if (movement.some((m) => m.error))
      throw new Error('Camera movement produced a renderer error');
  }
  if (measurements.error || errors.length)
    throw new Error(measurements.error || errors.join('\n'));
  console.log(JSON.stringify(measurements));
} finally {
  await browser.close();
  await server?.close();
}
