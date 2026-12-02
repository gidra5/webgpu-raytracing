import assert from 'node:assert/strict';
import { createServer } from 'vite';
import { chromium } from 'playwright';
import { mkdir, writeFile } from 'node:fs/promises';
const server = await createServer({
  server: { host: '127.0.0.1', port: 3103, strictPort: true, hmr: false },
});
await server.listen();
const browser = await chromium.launch({
  channel: process.env.CHROME_CHANNEL ?? 'chrome',
  headless: true,
  args: ['--enable-unsafe-webgpu'],
});
const results = [];
await mkdir('.cache/captures', { recursive: true });
try {
  const page = await browser.newPage({
    viewport: { width: 1280, height: 720 },
  });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto('http://127.0.0.1:3103/webgpu-raytracing/?capture&manual=1');
  await page.waitForFunction(() => window.rendererTest, undefined, {
    timeout: 60000,
  });
  await page.getByRole('tab', { name: 'Scene', exact: true }).focus();
  await page.keyboard.press('ArrowRight');
  assert.equal(
    await page
      .getByRole('tab', { name: 'Camera', exact: true })
      .getAttribute('aria-selected'),
    'true'
  );
  await page.getByLabel('Field of view (°)', { exact: true }).fill('75');
  await page.keyboard.press('Tab');
  const editing = await page.evaluate(() => ({
    position: [...window.rendererTest.state.runtime.position],
    locked: !!document.pointerLockElement,
    camera: { fov: window.rendererTest.state.store.camera.fov },
  }));
  assert.ok(Math.abs(editing.fov - (75 * Math.PI) / 180) < 1e-6);
  assert.equal(editing.locked, false);
  assert.deepEqual(editing.position, [0, 0, 2]);
  await page.locator('#canvas').click({ position: { x: 700, y: 300 } });
  await page.waitForFunction(
    () => document.pointerLockElement === document.getElementById('canvas')
  );
  await page.keyboard.down('w');
  const moved = await page.evaluate(() => {
    const t = window.rendererTest;
    t.state.setTime(1000);
    t.state.setTime(1100);
    t.controls.update();
    return {
      z: t.state.runtime.position[2],
      focused: document.activeElement === document.getElementById('canvas'),
    };
  });
  await page.keyboard.up('w');
  const beforeTap = await page.evaluate(
    () => window.rendererTest.state.runtime.position[2]
  );
  await page.keyboard.down('w');
  await page.waitForTimeout(80);
  await page.keyboard.up('w');
  assert.equal(
    await page.evaluate(() => window.rendererTest.state.runtime.position[2]),
    beforeTap
  );
  const afterTap = await page.evaluate(() => {
    window.rendererTest.controls.update();
    return window.rendererTest.state.runtime.position[2];
  });
  assert.ok(
    afterTap < beforeTap,
    'A tap between rendered frames must still move the camera'
  );
  await page.keyboard.down('w');
  await page.waitForTimeout(40);
  await page.keyboard.up('w');
  const resetAfterTap = await page.evaluate(() => {
    const t = window.rendererTest;
    t.state.setCamera([0, 0, 2]);
    t.controls.update();
    return [...t.state.runtime.position];
  });
  assert.deepEqual(
    resetAfterTap,
    [0, 0, 2],
    'An explicit camera reset must discard older pending input'
  );
  await page.evaluate(() => document.exitPointerLock());
  assert.equal(moved.focused, true);
  assert.ok(moved.z < editing.position[2]);
  for (const viewport of [
    { width: 1280, height: 720 },
    { width: 375, height: 667 },
  ]) {
    await page.setViewportSize(viewport);
    await page.evaluate(async () => {
      const t = window.rendererTest;
      t.renderer.resize();
      await t.renderer.renderFrame(performance.now());
    });
    for (const tab of ['Scene', 'Camera', 'Render', 'Debug']) {
      await page.getByRole('tab', { name: tab, exact: true }).click();
      const size = await page.locator('.settings-panel').evaluate((e) => {
        const r = e.getBoundingClientRect();
        return {
          right: r.right,
          bottom: r.bottom,
          width: document.documentElement.scrollWidth,
          viewport: innerWidth,
        };
      });
      assert.ok(
        size.right <= viewport.width &&
          size.bottom <= viewport.height &&
          size.width <= size.viewport,
        JSON.stringify(size)
      );
    }
    await page.getByRole('tab', { name: 'Render', exact: true }).click();
    const memorySection = page
      .locator('details')
      .filter({ has: page.locator('summary', { hasText: /^GPU memory$/ }) });
    if (!(await memorySection.evaluate((e) => e.open)))
      await memorySection.locator(':scope > summary').click();
    const memory = await page.evaluate(() => ({
      report: window.rendererTest.renderer.memoryReport,
      displayed: window.rendererTest.state.runtime.memory.totalBytes,
    }));
    assert.equal(memory.report.totalBytes, memory.displayed);
    assert.equal(memory.report.totalAvailableBytes, null);
    assert.equal(
      memory.report.categories.reduce((sum, row) => sum + row.bytes, 0),
      memory.report.totalBytes
    );
    await page.screenshot({
      path: '.cache/captures/ui-' + viewport.width + '.png',
    });
    results.push({
      viewport,
      settingsPanel: 'fits',
      tabs: 'keyboard and mouse',
    });
  }
  await page.setViewportSize({ width: 640, height: 360 });
  for (const id of [
    'animated-cube',
    'fox',
    'morph-cube',
    ...(process.argv.includes('--bistro') ? ['bistro-exterior'] : []),
  ]) {
    const result = await page.evaluate(async (id) => {
      const t = window.rendererTest;
      await t.load(id);
      if (t.state.runtime.sceneId !== id)
        throw new Error(t.state.runtime.error);
      t.state.setSettings({ randomSeed: 20250802, resolutionScale: 0.5 });
      const geometry = () =>
        JSON.stringify(
          t.scene().models.map((m) => ({
            matrix: Array.from(m.matrix ?? []),
            vertices: (m.source ?? m).vertices.map((v) => Array.from(v)),
          }))
        );
      t.state.setRuntime('animation', { time: 0, playing: false, loop: false });
      await t.renderer.renderFrame(performance.now());
      const first = geometry();
      t.state.setRuntime(
        'animation',
        'time',
        Math.min(0.7, t.state.runtime.clips[0].duration * 0.45)
      );
      await t.renderer.renderFrame(performance.now());
      const changed = geometry() !== first;
      const reset = t.state.runtime.counter;
      await t.renderer.renderFrame(performance.now());
      await t.renderer.renderFrame(performance.now());
      const paused = t.state.runtime.counter;
      t.state.setTime(1000);
      t.state.setTime(1250);
      t.state.setRuntime('animation', 'playing', true);
      const before = t.state.runtime.animation.time;
      await t.renderer.renderFrame(performance.now());
      const played = t.state.runtime.animation.time > before;
      return {
        id,
        camera: [...t.state.runtime.position],
        changed,
        reset,
        paused,
        played,
        error: t.state.runtime.error,
      };
    }, id);
    if (id === 'bistro-exterior') {
      assert.ok(
        result.camera[1] > 1 && result.camera[1] < 20,
        'Bistro camera must start above ground'
      );
      const tour = await page.evaluate(async () => {
        const t = window.rendererTest,
          index = t.state.runtime.clips.findIndex((c) => c.camera);
        if (index < 0) throw new Error('Missing camera tour');
        t.state.setRuntime('animation', {
          clip: index,
          time: 0,
          playing: false,
          followCamera: true,
        });
        await t.renderer.renderFrame(performance.now());
        const start = [...t.state.runtime.position];
        t.state.setRuntime('animation', 'time', 5);
        await t.renderer.renderFrame(performance.now());
        return {
          start,
          end: [...t.state.runtime.position],
          error: t.state.runtime.error,
        };
      });
      assert.notDeepEqual(tour.start, tour.end);
      assert.equal(tour.error, '');
      result.cameraTour = tour;
    }
    assert.equal(result.changed, true);
    assert.equal(result.reset, 1);
    assert.equal(result.paused, 3);
    assert.equal(result.played, true);
    assert.equal(result.error, '');
    results.push(result);
  }
  assert.deepEqual(errors, []);
  console.log(JSON.stringify(results, null, 2));
} finally {
  await writeFile(
    '.cache/captures/app-results.json',
    JSON.stringify(results, null, 2)
  );
  await browser.close();
  await server.close();
}
