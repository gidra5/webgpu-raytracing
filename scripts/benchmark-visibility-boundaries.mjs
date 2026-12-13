import { chromium } from 'playwright';
import { createServer } from 'vite';
import { mkdir, writeFile } from 'node:fs/promises';
import { cpus, platform, release } from 'node:os';

const directory = process.env.BOUNDARY_OUTPUT ?? '.cache/visibility-boundaries';
await mkdir(directory, { recursive: true });
const server = await createServer({
  server: { host: '127.0.0.1', port: 3181, strictPort: true, hmr: false },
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
  page.setDefaultTimeout(900000);
  page.on('pageerror', (e) => console.error(e.message));
  await page.route('**/boundary-workbench', (route) =>
    route.fulfill({
      contentType: 'text/html',
      body: '<!doctype html><title>Visibility boundaries</title>',
    })
  );
  await page.exposeFunction('boundaryProgress', (value) =>
    console.log(JSON.stringify(value))
  );
  await page.goto('http://127.0.0.1:3181/boundary-workbench');
  const result = await page.evaluate(
    async ({ width, height, scaling, sceneScaling }) => {
      const module = await import(
        '/webgpu-raytracing/scripts/support/visibility-boundaries.ts'
      );
      const factory = (
        await import('/webgpu-raytracing/scripts/support/gpu-pass-profiler.mjs')
      ).createGpuPassProfiler;
      if (scaling) {
        const results = [];
        for (const size of [128, 256, 512])
          results.push(
            await module.benchmarkVisibilityBoundaries(
              size,
              (size * 3) / 4,
              window.boundaryProgress,
              factory,
              undefined,
              false
            )
          );
        return { scaling: results.map(({ queryResults, ...r }) => r) };
      }
      if (sceneScaling) {
        const results = [];
        for (const synthetic of [
          { instances: 64, subdivisions: 1 },
          { instances: 64, subdivisions: 16 },
          { instances: 512, subdivisions: 16 },
        ]) {
          const { queryResults, ...result } =
            await module.benchmarkVisibilityBoundaries(
              128,
              96,
              window.boundaryProgress,
              factory,
              synthetic,
              false
            );
          results.push(result);
        }
        return { sceneScaling: results };
      }
      return module.benchmarkVisibilityBoundaries(
        width,
        height,
        window.boundaryProgress,
        factory
      );
    },
    {
      width: Number(process.env.BOUNDARY_WIDTH ?? 128),
      height: Number(process.env.BOUNDARY_HEIGHT ?? 96),
      scaling: process.env.BOUNDARY_SCALING === '1',
      sceneScaling: process.env.BOUNDARY_SCENE_SCALING === '1',
    }
  );
  const report = {
    machine: {
      cpu: cpus()[0]?.model,
      logicalCores: cpus().length,
      platform: platform(),
      release: release(),
      browser: browser.version(),
    },
    ...result,
  };
  await writeFile(`${directory}/results.json`, JSON.stringify(report, null, 2));
  console.log(JSON.stringify({ ...report, queryResults: undefined }, null, 2));
} finally {
  await browser?.close();
  await server.close();
}
