import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { createServer } from 'vite';
import { chromium } from 'playwright';

// Exercise the real startup route, including the compositor. GPU-test flags and
// tiny manual captures can conceal cold native pipeline compilation failures.
const output = process.env.WORKER_OUTPUT ?? '.cache/worker-startup';
const width = Number(process.env.WORKER_WIDTH ?? 1920),
  height = Number(process.env.WORKER_HEIGHT ?? 1080);
const targetFrames = Number(process.env.WORKER_FRAMES ?? 10),
  timeout = Number(process.env.WORKER_TIMEOUT ?? 180000);
await mkdir(output, { recursive: true });
const server = await createServer({
  server: { host: '127.0.0.1', port: 3138, strictPort: true, hmr: false },
});
let browser;
const report = { errors: [], phases: [] };
try {
  await server.listen();
  browser = await chromium.launch({
    channel: process.env.CHROME_CHANNEL ?? 'chrome',
    headless: process.env.WORKER_HEADLESS === '1',
  });
  const page = await browser.newPage({
    viewport: { width, height },
  });
  page.on('pageerror', (error) => report.errors.push(error.message));
  await page.addInitScript(() => {
    window.startupProbe = { ticks: 0, maxGap: 0, messages: 0, runtime: {} };
    let previous = performance.now();
    setInterval(() => {
      const now = performance.now();
      window.startupProbe.ticks++;
      window.startupProbe.maxGap = Math.max(
        window.startupProbe.maxGap,
        now - previous
      );
      previous = now;
    }, 10);
    const NativeWorker = Worker;
    window.Worker = class extends NativeWorker {
      constructor(...args) {
        super(...args);
        this.addEventListener('message', ({ data }) => {
          window.startupProbe.messages++;
          if (data.kind !== 'runtime') return;
          for (const key of [
            'counter',
            'error',
            'loadingTitle',
            'memoryBytes',
            'view',
          ])
            if (key in data.patch)
              window.startupProbe.runtime[key] = data.patch[key];
        });
      }
    };
  });
  await page.goto('http://127.0.0.1:3138/webgpu-raytracing/');
  const start = performance.now();
  let previousTitle,
    clicked = false;
  while (performance.now() - start < timeout) {
    await page.waitForTimeout(500);
    const status = await page.evaluate(() => ({
      timeMs: performance.now(),
      ...window.startupProbe,
      alert: document.querySelector('[role="alert"]')?.textContent,
    }));
    report.final = status;
    assert(!status.alert, status.alert);
    assert(!status.runtime.error, status.runtime.error);
    if (status.runtime.loadingTitle !== previousTitle) {
      report.phases.push(status);
      previousTitle = status.runtime.loadingTitle;
      console.log(status.runtime.loadingTitle ?? 'Rendering');
    }
    if (!clicked && status.runtime.loadingTitle) {
      const before = performance.now();
      await page
        .getByRole('tab', { name: 'Camera', exact: true })
        .click({ timeout: 5000 });
      report.tabClickMs = performance.now() - before;
      clicked = true;
    }
    if (status.runtime.counter >= targetFrames) break;
  }
  assert(
    report.final.runtime.counter >= targetFrames,
    'Desktop startup did not finish'
  );
  assert(report.final.messages > 0, 'Renderer worker did not publish status');
  assert(report.final.maxGap < 2000, 'UI event loop stalled for two seconds');
  assert(clicked, 'UI interaction was not exercised during loading');
  assert.deepEqual(report.errors, []);
  await page.screenshot({ path: `${output}/desktop.png` });
  // A resolution edit used to compile the main tracing kernel synchronously,
  // despite cache kernels already using asynchronous preparation.
  report.startup = report.final;
  await page.getByRole('tab', { name: 'Render', exact: true }).click();
  await page
    .locator('summary')
    .filter({ hasText: /^Quality$/ })
    .click();
  const scale = page.getByRole('spinbutton', {
    name: 'Resolution scale',
    exact: true,
  });
  await scale.fill('1');
  await scale.press('Tab');
  await page.waitForFunction(
    (width) => window.startupProbe.runtime.view?.[0] === width,
    width,
    { timeout }
  );
  const interact = performance.now();
  await page
    .getByRole('tab', { name: 'Camera', exact: true })
    .click({ timeout: 5000 });
  report.resizeTabClickMs = performance.now() - interact;
  const paint = performance.now();
  await page.screenshot({ path: `${output}/during-resize.png`, timeout: 5000 });
  report.resizePaintMs = performance.now() - paint;
  await page.waitForFunction(
    ({ width, targetFrames }) => {
      const r = window.startupProbe.runtime;
      return (
        r.error ||
        (r.view?.[0] === width && !r.loadingTitle && r.counter >= targetFrames)
      );
    },
    { width, targetFrames },
    { timeout }
  );
  report.resized = await page.evaluate(() => ({ ...window.startupProbe }));
  assert(!report.resized.runtime.error, report.resized.runtime.error);
  assert(report.resized.maxGap < 2000, 'UI event loop stalled during resize');
  assert.deepEqual(report.errors, []);
  await page.screenshot({ path: `${output}/full-resolution.png` });
  console.log(
    JSON.stringify({
      ...report.resized,
      tabClickMs: report.tabClickMs,
      resizeTabClickMs: report.resizeTabClickMs,
      resizePaintMs: report.resizePaintMs,
    })
  );
} catch (error) {
  report.failure = String(error);
  throw error;
} finally {
  await writeFile(`${output}/results.json`, JSON.stringify(report, null, 2));
  await browser?.close();
  await server.close();
}
