import { PNG } from 'pngjs';
import { createServer } from 'vite';
import { chromium } from 'playwright';
import { readFile, writeFile, mkdir } from 'node:fs/promises';
const catalog = JSON.parse(await readFile('assets/catalog.json', 'utf8'));
const animate = process.argv.includes('--animate');
const ids = process.argv.slice(2).filter((arg) => arg !== '--animate');
const scenes = ids.length ? catalog.filter((s) => ids.includes(s.id)) : catalog;
if (ids.some((id) => !catalog.some((s) => s.id === id)))
  throw Error('Unknown scene ID');
if (animate && !ids.length)
  throw Error('Specify animated scene IDs with --animate.');
const frames =
  process.env.CAPTURE_FRAMES === undefined
    ? undefined
    : Number(process.env.CAPTURE_FRAMES);
if (
  animate &&
  frames !== undefined &&
  (!Number.isInteger(frames) || frames < 3)
)
  throw Error('Animation verification needs at least three frames.');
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
const profile = process.env.CAPTURE_PROFILE ?? 'full';
const prefix =
  process.env.CAPTURE_PREFIX ?? (animate ? 'animation-' + profile : 'catalog');
try {
  const page = await browser.newPage({
    viewport: {
      width: Number(process.env.CAPTURE_WIDTH ?? 640),
      height: Number(process.env.CAPTURE_HEIGHT ?? 360),
    },
  });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(
    'http://127.0.0.1:3100/webgpu-raytracing/?capture&manual=1&deferScene'
  );
  await page.waitForFunction(() => window.rendererTest, undefined, {
    timeout: 60000,
  });
  for (const scene of scenes) {
    console.log('Checking', scene.id);
    const result = await page.evaluate(
      async ({ id, frames, profile, animate }) => {
        const t = window.rendererTest;
        await t.load(id, profile);
        if (t.state.runtime.error || t.state.runtime.sceneId !== id)
          throw Error(t.state.runtime.error || 'Scene selection failed');
        t.state.setSettings({ randomSeed: 20250802 });
        const clip = t.state.runtime.clips[0];
        if (animate && !clip?.duration)
          throw Error('Missing animation for ' + id);
        frames ??= animate ? Math.max(3, Math.round(clip.duration * 60)) : 32;
        if (animate)
          t.state.setRuntime('animation', {
            clip: 0,
            playing: false,
            loop: false,
            followCamera: !!clip.camera,
          });
        let firstCamera,
          cameraMoved = false;
        const times = [];
        for (let i = 0; i < frames; i++) {
          // Sample the whole clip, independent of the host frame rate. Exclude
          // the loop endpoint so a 6 s clip takes 360 distinct steps at 60 Hz.
          if (animate)
            t.state.setRuntime(
              'animation',
              'time',
              (i * clip.duration) / frames
            );
          const time = performance.now();
          t.state.setTime(time);
          await t.renderer.renderFrame(time);
          times.push(performance.now() - time);
          if (animate && clip.camera) {
            const pose = [
              ...t.state.runtime.position,
              ...t.state.runtime.orientation,
            ];
            if (!pose.every(Number.isFinite))
              throw Error('Invalid camera pose');
            firstCamera ??= pose;
            cameraMoved ||= pose.some(
              (v, k) => Math.abs(v - firstCamera[k]) > 1e-6
            );
          }
        }
        if (animate && clip.camera && !cameraMoved)
          throw Error('Animated camera stayed still');
        return {
          id,
          frames,
          profile,
          animation: animate
            ? {
                name: clip.name,
                duration: clip.duration,
                stepSeconds: clip.duration / frames,
                cameraMoved,
              }
            : undefined,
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
      { id: scene.id, frames, profile, animate }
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
