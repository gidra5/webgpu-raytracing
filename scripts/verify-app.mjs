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
  page.on('console', (message) => {
    if (message.text().startsWith('[WebGPU validation]'))
      errors.push(message.text());
  });
  if (process.env.VERIFY_GPU_STAGES)
    page.on('console', (message) => {
      if (message.text().startsWith('[capture]')) console.log(message.text());
    });
  await page.goto(
    'http://127.0.0.1:3103/webgpu-raytracing/?capture&manual=1' +
      (process.env.VERIFY_GPU_STAGES ? '&gpu-stages=1' : '')
  );
  await page.waitForFunction(() => window.rendererTest, undefined, {
    timeout: 60000,
  });
  await page.evaluate(() => {
    window.rendererTest.renderer.debugGPU.device.addEventListener(
      'uncapturederror',
      (event) => console.error('[WebGPU validation] ' + event.error.message)
    );
    window.rendererTest.state.setSettings({
      randomSeed: 20250802,
      pixelRenderProbability: 1,
    });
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
    fov: window.rendererTest.state.store.camera.fov,
    position: [...window.rendererTest.state.runtime.position],
    locked: !!document.pointerLockElement,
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
    const transportSection = page.locator('details').filter({
      has: page.locator('summary', {
        hasText: 'Sample transport (experimental)',
      }),
    });
    if (!(await transportSection.evaluate((e) => e.open))) {
      await transportSection.locator(':scope > summary').focus();
      await page.keyboard.press('Enter');
    }
    await page.getByLabel('Resolution scale', { exact: true }).fill('0.25');
    await page.keyboard.press('Tab');
    assert.equal(
      await page.evaluate(
        () => window.rendererTest.state.store.resolutionScale
      ),
      0.25
    );
    const giSection = page.locator('details').filter({
      has: page.locator('summary', { hasText: /^GI accumulation$/ }),
    });
    if (!(await giSection.evaluate((e) => e.open))) {
      await giSection.locator(':scope > summary').focus();
      await page.keyboard.press('Enter');
    }
    await page.getByLabel('Shared indirect lighting', { exact: true }).check();
    assert.equal(
      await page
        .getByLabel('Progressive cached bounces (experimental)', {
          exact: true,
        })
        .isChecked(),
      true
    );
    await page.getByLabel('Bounces', { exact: true }).fill('1');
    await page.keyboard.press('Tab');
    const samplesControl = page.getByLabel('Samples per frame', {
      exact: true,
    });
    await samplesControl.fill('2');
    await page.keyboard.press('Tab');
    assert.equal(
      await page.evaluate(
        () => window.rendererTest.state.store.gi.samplesPerBounce
      ),
      2
    );
    // Keep the two-sample workload by default; allow isolation at other counts.
    await samplesControl.fill(process.env.VERIFY_SAMPLES_PER_FRAME ?? '2');
    await page.keyboard.press('Tab');
    for (const label of [
      'Depth layers',
      'Retained samples per pixel / layer (N)',
      'Retention policy',
    ]) {
      assert.equal(
        await page
          .getByLabel(label, { exact: true })
          .evaluate((e) => e.closest('[role="tabpanel"]').id),
        'panel-Render'
      );
    }
    const memorySection = page
      .locator('details')
      .filter({ has: page.locator('summary', { hasText: /^GPU memory$/ }) });
    if (!(await memorySection.evaluate((e) => e.open)))
      await memorySection.locator(':scope > summary').click();
    await page
      .getByRole('meter', { name: 'Largest buffer usage', exact: true })
      .waitFor();
    assert.equal(
      await page.getByLabel('History budget (MiB)', { exact: true }).count(),
      0
    );
    assert.equal(
      await page.getByLabel('Texture budget (MiB)', { exact: true }).count(),
      0
    );
    assert.equal(
      await page.getByLabel('Texture limit (px)', { exact: true }).count(),
      0
    );
    const memory = await page.evaluate(() => {
      const renderer = window.rendererTest.renderer;
      return {
        report: renderer.memoryReport,
        displayedBytes: window.rendererTest.state.runtime.memory.totalBytes,
        requestedLimits: renderer.debugGPU.requestedLimits,
      };
    });
    assert.equal(memory.report.totalAvailableBytes, null);
    assert.equal(memory.displayedBytes, memory.report.totalBytes);
    assert.ok(memory.report.totalBytes > 0);
    assert.equal(
      memory.report.categories.reduce((sum, row) => sum + row.bytes, 0),
      memory.report.totalBytes
    );
    assert.equal(
      memory.report.limits.maxBufferSize,
      memory.requestedLimits.maxBufferSize
    );
    const memoryBox = await memorySection.boundingBox();
    assert.ok(memoryBox.width <= viewport.width);
    await memorySection.locator(':scope > summary').scrollIntoViewIfNeeded();
    await page.screenshot({
      path: '.cache/captures/ui-memory-' + viewport.width + '.png',
    });
    await page
      .getByRole('meter', {
        name: 'Most texture array layers usage',
        exact: true,
      })
      .scrollIntoViewIfNeeded();
    await page.screenshot({
      path: '.cache/captures/ui-memory-limits-' + viewport.width + '.png',
    });
    assert.equal(
      await page.getByLabel('Movement method', { exact: true }).inputValue(),
      '0'
    );
    const giMetrics = await page.evaluate(async () => {
      const t = window.rendererTest;
      await t.renderer.renderFrame(performance.now());
      return await t.renderer.inspectGI();
    });
    assert.ok(giMetrics.closestQueries > 0, JSON.stringify(giMetrics));
    assert.ok(giMetrics.referencePaths > 0);
    assert.ok(giMetrics.radianceCacheHits > 0);
    assert.equal(giMetrics.invalidUpdates, 0);
    assert.equal(giMetrics.negativeRadiance, 0);
    const coherenceBefore = await page.evaluate(() => ({
      value: window.rendererTest.state.store.gi.coherentSampling,
      revision: window.rendererTest.state.runtime.historyRevision,
    }));
    await page
      .getByLabel('Coherent GI rays', { exact: true })
      .setChecked(!coherenceBefore.value);
    const coherenceAfter = await page.evaluate(async () => {
      const t = window.rendererTest;
      await t.renderer.renderFrame(performance.now());
      return {
        value: t.state.store.gi.coherentSampling,
        revision: t.state.runtime.historyRevision,
        metrics: await t.renderer.inspectGI(),
      };
    });
    assert.equal(coherenceAfter.value, !coherenceBefore.value);
    assert.equal(coherenceAfter.revision, coherenceBefore.revision);
    assert.ok(coherenceAfter.metrics.referencePaths > 0);
    assert.equal(coherenceAfter.metrics.invalidUpdates, 0);
    assert.equal(coherenceAfter.metrics.negativeRadiance, 0);
    assert.ok(giMetrics.inViewCacheMisses >= 0);
    assert.ok(giMetrics.historyRetained >= 0);
    const probabilityControl = page.getByLabel('Pixel rendering probability', {
      exact: true,
    });
    await probabilityControl.fill('0');
    await page.keyboard.press('Tab');
    const reprojectionOnly = await page.evaluate(async () => {
      const t = window.rendererTest,
        revision = t.state.runtime.historyRevision;
      const before = await t.renderer.inspectSamples(20, 20);
      await t.renderer.renderFrame(performance.now());
      return {
        before,
        after: await t.renderer.inspectSamples(20, 20),
        metrics: await t.renderer.inspectGI(),
        revision,
        afterRevision: t.state.runtime.historyRevision,
      };
    });
    assert.deepEqual(reprojectionOnly.after, reprojectionOnly.before);
    assert.equal(reprojectionOnly.metrics.referencePaths, 0);
    assert.equal(reprojectionOnly.metrics.historyFreshPrimary, 0);
    assert.equal(reprojectionOnly.afterRevision, reprojectionOnly.revision);
    await probabilityControl.fill('1');
    await page.keyboard.press('Tab');
    await page
      .getByLabel('Layer connection probability', { exact: true })
      .fill('0.75');
    await page.keyboard.press('Tab');
    assert.equal(
      await page.evaluate(
        () => window.rendererTest.state.store.gi.layerProbability
      ),
      0.75
    );
    await page
      .getByRole('button', { name: 'Read GI statistics', exact: true })
      .click();
    await page.waitForFunction(() =>
      document
        .querySelector('.settings-panel')
        ?.textContent?.includes('radiance-cache hits')
    );
    await page.screenshot({
      path: '.cache/captures/ui-gi-' + viewport.width + '.png',
    });
    await page.getByLabel('Movement method', { exact: true }).selectOption('2');
    const selectedMethod = await page.evaluate(() => ({
      method: window.rendererTest.state.store.transport.method,
      error: window.rendererTest.state.runtime.error,
    }));
    assert.equal(selectedMethod.method, 2, JSON.stringify(selectedMethod));
    assert.equal(
      await page
        .getByLabel('Shared indirect lighting', { exact: true })
        .isChecked(),
      true
    );
    assert.equal(
      await page.getByLabel('Indirect coverage', { exact: true }).inputValue(),
      '0'
    );
    await page.evaluate(async () => {
      await window.rendererTest.renderer.renderFrame(performance.now());
    });
    assert.equal(
      await page.getByLabel('Movement method', { exact: true }).inputValue(),
      '2'
    );
    assert.equal(
      await page
        .getByLabel('Verification probability', { exact: true })
        .inputValue(),
      '0.25'
    );
    await page
      .getByRole('button', { name: 'Read transport statistics', exact: true })
      .click();
    await page.waitForFunction(() =>
      document
        .querySelector('.settings-panel')
        ?.textContent?.includes('intersection queries')
    );
    const transportSize = await page
      .locator('.settings-panel')
      .evaluate((e) => ({
        right: e.getBoundingClientRect().right,
        bottom: e.getBoundingClientRect().bottom,
        scroll: document.documentElement.scrollWidth,
      }));
    assert.ok(
      transportSize.right <= viewport.width &&
        transportSize.bottom <= viewport.height &&
        transportSize.scroll <= viewport.width
    );
    assert.equal(
      await page.evaluate(() => !!document.pointerLockElement),
      false
    );
    await page.screenshot({
      path: '.cache/captures/ui-transport-' + viewport.width + '.png',
    });
    await page.getByLabel('Movement method', { exact: true }).selectOption('0');
    assert.equal(
      await page
        .getByLabel('Shared indirect lighting', { exact: true })
        .isChecked(),
      true
    );
    await page
      .getByLabel('Shared indirect lighting', { exact: true })
      .uncheck();
    await page.getByLabel('Resolution scale', { exact: true }).fill('1');
    await page.keyboard.press('Tab');
    await page.screenshot({
      path: '.cache/captures/ui-' + viewport.width + '.png',
    });
    results.push({
      viewport,
      memory,
      settingsPanel: 'fits',
      tabs: 'keyboard and mouse',
      transport: 'keyboard disclosure, settings, statistics, viewport fit',
    });
  }
  await page.setViewportSize({ width: 640, height: 360 });
  const lensReuse = await page.evaluate(async () => {
    const t = window.rendererTest;
    t.state.setSettings({
      resolutionScale: 0.25,
      camera: { projectionType: 1, circleOfConfusion: 0.08 },
      gi: { enabled: false, samplesPerBounce: 2 },
      gBuffer: { layers: 1, samples: 16, policy: 2 },
      pixelRenderProbability: 1,
    });
    t.renderer.resize();
    await t.renderer.renderFrame(performance.now());
    const x = Math.floor(t.state.runtime.view[0] / 2),
      y = Math.floor(t.state.runtime.view[1] / 2);
    const before = (await t.renderer.inspectSamples(x, y)).samples;
    const revision = t.state.runtime.historyRevision;
    t.state.setSettings({ pixelRenderProbability: 0 });
    t.state.setRuntime('position', [
      t.state.runtime.position[0] + 0.01,
      t.state.runtime.position[1],
      t.state.runtime.position[2],
    ]);
    t.state.cameraMoved();
    await t.renderer.renderFrame(performance.now());
    const after = [];
    for (let py = y - 1; py <= y + 1; py++)
      for (let px = x - 1; px <= x + 1; px++)
        after.push(...(await t.renderer.inspectSamples(px, py)).samples);
    return {
      before,
      retained: before.map((s) =>
        after.find((v) => v.birth === s.birth && v.identity === s.identity)
      ),
      revision,
      afterRevision: t.state.runtime.historyRevision,
    };
  });
  assert.equal(lensReuse.before.length, 2);
  assert.ok(lensReuse.before.every((s) => s.lens.length === 2 && !s.gi));
  assert.deepEqual(lensReuse.retained, lensReuse.before);
  assert.equal(lensReuse.afterRevision, lensReuse.revision);
  results.push({
    baselineLensReprojection:
      'Panini with GI disabled preserves complete lens records during motion',
  });
  await page.evaluate(() =>
    window.rendererTest.state.setSettings({
      camera: { projectionType: 2, circleOfConfusion: 0 },
      pixelRenderProbability: 1,
    })
  );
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
