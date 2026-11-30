import { PNG } from 'pngjs';
import { createServer } from 'vite';
import { chromium } from 'playwright';
import { readFile, writeFile, mkdir } from 'node:fs/promises';
const catalog = JSON.parse(await readFile('assets/catalog.json', 'utf8'));
const scenes =
  process.argv.length > 2
    ? catalog.filter((s) => process.argv.slice(2).includes(s.id))
    : catalog;
await mkdir('.cache/captures', { recursive: true });
const server = await createServer({
  server: { host: '127.0.0.1', port: 3100, strictPort: true, hmr: false },
});
await server.listen();
const browser = await chromium.launch({
  channel: process.env.CHROME_CHANNEL ?? 'chrome',
  headless: true,
  args: ['--enable-unsafe-webgpu'],
});
const results = [];
const prefix = process.env.CAPTURE_PREFIX ?? 'catalog';
const frames = Number(process.env.CAPTURE_FRAMES ?? 32);
const profile = process.env.CAPTURE_PROFILE ?? 'full';
try {
  const page = await browser.newPage({
    viewport: {
      width: Number(process.env.CAPTURE_WIDTH ?? 640),
      height: Number(process.env.CAPTURE_HEIGHT ?? 360),
    },
  });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto('http://127.0.0.1:3100/webgpu-raytracing/?capture&manual=1');
  await page.waitForFunction(() => window.rendererTest, undefined, {
    timeout: 60000,
  });
  for (const scene of scenes) {
    console.log('Checking', scene.id);
    const result = await page.evaluate(
      async ({ id, frames, profile }) => {
        const t = window.rendererTest;
        await t.load(id, profile);
        t.state.setSettings({ randomSeed: 20250802 });
        const times = [];
        for (let i = 0; i < frames; i++) {
          const time = performance.now();
          t.state.setTime(time);
          await t.renderer.renderFrame(time);
          times.push(performance.now() - time);
        }
        return {
          id,
          frames,
          profile,
          triangles: t.scene().models.reduce((n, m) => n + m.faces.length, 0),
          textureResolution: t.state.runtime.textureResolution,
          gpu: t.renderer.debugGPU.info,
          gpuFrameMs: t.state.runtime.timings.render.gpu / 1e6,
          actual: t.state.runtime.sceneId,
          loadMs: t.state.runtime.loadMs,
          memoryBytes: t.renderer.memoryBytes,
          frameMs: times,
          error: t.state.runtime.error,
        };
      },
      { id: scene.id, frames, profile }
    );
    await page.addStyleTag({ content: '.settings-panel{visibility:hidden}' });
    const bytes = await page.screenshot({
      path: '.cache/captures/' + prefix + '-' + scene.id + '.png',
    });
    const { data } = PNG.sync.read(bytes);
    let lit = 0,
      midtone = 0,
      chromatic = 0;
    for (let i = 0; i < data.length; i += 4) {
      const rgb = [data[i], data[i + 1], data[i + 2]],
        luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
      if (rgb[0] + rgb[1] + rgb[2] > 12) lit++;
      if (luma > 20 && luma < 235) midtone++;
      if (Math.max(...rgb) - Math.min(...rgb) > 20) chromatic++;
    }
    result.history = await page.evaluate(async () => {
      const t = window.rendererTest;
      t.state.setSettings({ blitView: 6 });
      const frame = await t.renderer.renderFrame(performance.now(), true);
      let accumulated = 0,
        max = 0;
      for (let i = 0; i < frame.pixels.length; i += 4) {
        const value = frame.pixels[i];
        if (value > 45) accumulated++;
        max = Math.max(max, value);
      }
      t.state.setSettings({ blitView: 0 });
      return {
        retainedFraction: accumulated / (frame.width * frame.height),
        maxHistoryFrames: 2 ** ((max / 255) * 8) - 1,
      };
    });
    result.litPixels = lit;
    result.midtoneFraction = midtone / (data.length / 4);
    result.chromaticFraction = chromatic / (data.length / 4);
    result.medianFrameMs = result.frameMs.slice(2).sort((a, b) => a - b)[
      Math.floor((result.frameMs.length - 2) / 2)
    ];
    results.push(result);
    console.log(JSON.stringify(result));
    if (result.actual !== scene.id || result.error || !result.litPixels)
      throw new Error('Scene validation failed: ' + scene.id);
  }
  if (errors.length) throw new Error(errors.join('\n'));
} finally {
  await writeFile(
    '.cache/captures/' + prefix + '-results.json',
    JSON.stringify(results, null, 2)
  );
  await browser.close();
  await server.close();
}
