import { mkdir, writeFile } from 'node:fs/promises';
import { chromium } from 'playwright';
import { createServer } from 'vite';
import { PNG } from 'pngjs';

const policy = Number(process.env.BENCH_POLICY ?? 0);
const directory = process.env.BENCH_OUTPUT ?? '.cache/multiview';
const frames = Number(process.env.BENCH_FRAMES ?? 8),
  moving = Number(process.env.BENCH_MOVING ?? 4),
  wallMs = Number(process.env.BENCH_WALL_MS ?? 500);
await mkdir(directory, { recursive: true });
const server = await createServer({
  server: { host: '127.0.0.1', port: 3108, strictPort: true, hmr: false },
});
await server.listen();
const browser = await chromium.launch({
  channel: process.env.CHROME_CHANNEL ?? 'chrome',
  headless: true,
  args: ['--enable-unsafe-webgpu'],
});
try {
  const page = await browser.newPage({ viewport: { width: 320, height: 180 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => {
    if (m.type() === 'error' || m.text().startsWith('[multiview]'))
      console.log(m.text());
  });
  await page.goto('http://127.0.0.1:3108/webgpu-raytracing/?capture&manual=1');
  await page.waitForFunction(() => window.rendererTest, undefined, {
    timeout: 90000,
  });
  const results = [];
  for (const [name, secondaryViews, secondaryPlanes] of [
    ['single-view', false, false],
    ['forward-rescue', false, true],
    ['secondary-views', true, true],
  ]) {
    console.log('Measuring ' + name);
    const result = await page.evaluate(
      async ({
        name,
        secondaryViews,
        secondaryPlanes,
        frames,
        moving,
        wallMs,
        policy,
      }) => {
        const { state, renderer } = window.rendererTest;
        state.setSettings({
          rayBudget: { enabled: false },
          resolutionScale: 0.5,
          randomSeed: 20250802,
          pixelRenderProbability: 0.125,
          sampling: { method: 4 },
          gBuffer: { samples: 1, layers: 2, policy },
          gi: { enabled: false, bouncesDepth: 2, samplesPerBounce: 1 },
          reprojection: { secondaryViews, secondaryPlanes },
        });
        const pose = {
          p: Array.from(state.runtime.position),
          q: Array.from(state.runtime.orientation),
        };
        await renderer.restartSampling();
        const start = performance.now();
        await renderer.renderFrame(start);
        const firstFrameMs = performance.now() - start;
        const observations = [];
        let capture;
        const measure = async (phase, index) => {
          const now = performance.now();
          state.setTime(now);
          await renderer.renderFrame(now);
          if (state.runtime.error) throw Error(state.runtime.error);
          observations.push({
            phase,
            index,
            ms: performance.now() - now,
            gpuMs: state.runtime.timings.render.gpu / 1e6,
            cache: JSON.parse(JSON.stringify(state.runtime.multiview)),
          });
        };
        for (let i = 0; i < frames; i++) await measure('stationary', i);
        capture = await renderer.renderFrame(performance.now(), true);
        const stationary = { ...capture, pixels: Array.from(capture.pixels) };
        for (let i = 0; i < moving; i++) {
          const a = ((i + 1) * Math.PI) / 24,
            s = Math.sin(a / 2),
            c = Math.cos(a / 2),
            q = pose.q;
          state.setCamera(
            [pose.p[0] + 0.03 * i, pose.p[1], pose.p[2]],
            [
              q[0] * c - q[2] * s,
              q[1] * c + q[3] * s,
              q[2] * c + q[0] * s,
              q[3] * c - q[1] * s,
            ]
          );
          await measure('moving', i);
        }
        capture = await renderer.renderFrame(performance.now(), true);
        const moved = { ...capture, pixels: Array.from(capture.pixels) };
        state.setCamera(pose.p, pose.q);
        await renderer.restartSampling();
        await renderer.renderFrame(performance.now());
        const timedStart = performance.now();
        let timedFrames = 0;
        do {
          await measure('wall-budget', timedFrames++);
        } while (performance.now() - timedStart < wallMs);
        const timedWallMs = performance.now() - timedStart;
        const linear = await renderer.captureLinear();
        let empty = 0;
        for (let i = 3; i < linear.pixels.length; i += 4) {
          if (!linear.pixels[i]) empty++;
          if (
            !Number.isFinite(linear.pixels[i - 3]) ||
            !Number.isFinite(linear.pixels[i - 2]) ||
            !Number.isFinite(linear.pixels[i - 1])
          )
            throw Error('Nonfinite display radiance');
        }
        const cache = await renderer.cacheSnapshot();
        const memory = renderer.memoryReport;
        state.setCamera(pose.p, pose.q);
        return {
          name,
          cache: cache
            ? { retained: cache.records.length, layers: cache.layout.layers }
            : null,
          firstFrameMs,
          observations,
          emptyPixels: empty,
          pixels: linear.width * linear.height,
          memory,
          gpu: renderer.debugGPU.info,
          settings: JSON.parse(JSON.stringify(state.store)),
          stationary,
          moved,
          timedFrames,
          timedWallMs,
        };
      },
      { name, secondaryViews, secondaryPlanes, frames, moving, wallMs, policy }
    );
    for (const phase of ['stationary', 'moved']) {
      const frame = result[phase],
        png = new PNG({ width: frame.width, height: frame.height });
      png.data = Buffer.from(frame.pixels);
      await writeFile(`${directory}/${name}-${phase}.png`, PNG.sync.write(png));
      delete result[phase];
    }
    results.push(result);
    await writeFile(
      `${directory}/results.json`,
      JSON.stringify(
        {
          date: new Date().toISOString(),
          frames,
          moving,
          wallMs,
          results,
          errors,
        },
        null,
        2
      )
    );
    console.log(
      `${name}: first ${result.firstFrameMs.toFixed(0)} ms; ${result.timedFrames} frames / ${result.timedWallMs.toFixed(0)} ms; ${(result.memory.totalBytes / 1048576).toFixed(1)} MiB; ${result.emptyPixels}/${result.pixels} empty`
    );
  }
  if (errors.length) throw Error(errors.join('\n'));
} finally {
  await browser.close();
  await server.close();
}
