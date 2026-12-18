// Keep linear data local. Publish only the offline reference for each scene and camera frame.
import { chromium } from 'playwright';
import { createServer } from 'vite';
import { mkdir, writeFile } from 'node:fs/promises';
import { convergenceSeries } from './support/convergence-series.mjs';
import referenceViews from '../src/scene/referenceViews.json' with { type: 'json' };
const [
  scene = 'emerald-dusk',
  mode = 'reference',
  seedText = '42',
  framesText = '1024',
] = process.argv.slice(2);
const offlineModes = [
  'reference',
  'area-sobol',
  'area-control',
  'ris-white',
  'ris',
  'ris-verify',
  'ris-lighting',
];
const adaptive = !offlineModes.includes(mode);
const width = Number(process.env.WIDTH ?? 320),
  height = Number(process.env.HEIGHT ?? 180);
const frames = Number(framesText),
  seed = Number(seedText),
  profile = process.env.PROFILE ?? 'full';
if (
  ![width, height, frames, seed].every(
    (x) => Number.isSafeInteger(x) && x > 0
  ) ||
  !/^[a-z0-9-]+$/.test(mode)
)
  throw Error('invalid run');
const runs = [
  {
    mode,
    frames,
    seed,
    settings: JSON.parse(process.env.SETTINGS ?? '{}'),
    motion: process.env.MOTION === '1',
  },
  ...JSON.parse(process.env.EXTRA_RUNS ?? '[]'),
];
for (const run of runs)
  if (
    ![run.frames, run.seed].every((x) => Number.isSafeInteger(x) && x > 0) ||
    !/^[a-z0-9-]+$/.test(run.mode)
  )
    throw Error('invalid run');
if (runs.some((r) => offlineModes.includes(r.mode) === adaptive))
  throw Error('Use separate processes for offline and adaptive rendering');
if (runs.some((r) => (r.mode === 'area-control') !== (mode === 'area-control')))
  throw Error('Run the analytic control in its own browser');
// Keep the new calibration separate from the archived diffuse HDR runs.
if (process.env.LEGACY_DUSK === '1')
  throw Error('Legacy diffuse captures are no longer supported.');
const cameraFrame = process.env.CAMERA_FRAME ?? 'overview';
const dir =
  '.cache/convergence/' +
  convergenceSeries(scene, profile, width, height, cameraFrame);
await mkdir(dir, { recursive: true });
const server = await createServer({
  server: { host: '127.0.0.1', port: 3189, hmr: false },
});
await server.listen();
const browser = await chromium.launch({
  channel: 'chrome',
  args: ['--enable-unsafe-webgpu'],
});
try {
  const page = await browser.newPage({ viewport: { width, height } });
  page.on('console', (m) => {
    if (
      m.type() === 'error' ||
      m.text().startsWith('[quality]') ||
      m.text().startsWith('[capture]')
    )
      console.log(m.text());
  });
  page.on('pageerror', (e) => console.error(e));
  await page.exposeFunction('snapshot', async (n, encoded, settings) => {
    const prefix = dir + '/' + settings.mode + '-' + settings.seed + '-' + n;
    await writeFile(prefix + '.f32', Buffer.from(encoded, 'base64'));
    await writeFile(prefix + '.json', JSON.stringify(settings, null, 2) + '\n');
    console.log(prefix, settings.ms.toFixed(1) + ' ms');
  });
  await page.exposeFunction('saveProbes', async (id, encoded) =>
    writeFile(dir + '/' + id + '.patches', Buffer.from(encoded, 'base64'))
  );
  await page.goto(
    server.resolvedUrls.local[0] +
      '?capture&manual=1&deferScene' +
      (process.env.STAGES === '1' ? '&gpu-stages' : '') +
      (!adaptive ? '&offline-reference' : '') +
      (mode === 'area-control' ? '&area-control' : '')
  );
  await page.waitForFunction(() => window.rendererTest, undefined, {
    timeout: 60000,
  });
  await page.evaluate(
    async ({
      scene,
      cameraFrame,
      view,
      profile,
      width,
      height,
      runs,
      adaptive,
      probes,
      interval,
      sync,
    }) => {
      const { renderer, state, load } = window.rendererTest;
      state.setSettings({
        ...runs[0].settings,
        ...(!adaptive && { motionBlur: { enabled: false } }),
        rayBudget: { ...runs[0].settings?.rayBudget, enabled: adaptive },
        gi: {
          enabled: false,
          bouncesDepth: 8,
          ...(adaptive ? runs[0].settings?.gi : {}),
        },
      });
      await load(scene, profile);
      if (state.runtime.error || state.runtime.sceneId !== scene)
        throw Error(state.runtime.error || 'load failed');
      if (view) {
        state.setRuntime('animation', 'followCamera', false);
        state.setCamera(view.position, view.orientation);
      }
      const check = () => {
        if (state.runtime.error || renderer.deviceLostReason)
          throw Error(state.runtime.error || renderer.deviceLostReason);
      };
      const initial = JSON.parse(JSON.stringify(state.store));
      const pose = () =>
        JSON.stringify([
          Array.from(state.runtime.position),
          Array.from(state.runtime.orientation),
        ]);
      // The scene evaluates its camera track at t=0 inside renderFrame.
      state.setRuntime('animation', 'playing', false);
      let cameraPose;

      for (const {
        mode,
        seed,
        frames,
        settings: overrides = {},
        motion = false,
      } of runs) {
        if (adaptive)
          state.setSettings({
            ...initial,
            rayBudget: { ...initial.rayBudget, enabled: true },
          });
        const options = {
          randomSeed: seed,
          resolutionScale: 1,
          gi: {
            enabled: false,
            bouncesDepth: 8,
            ...(!adaptive && { coherentSampling: false }),
          },
          rayBudget: { enabled: adaptive },
          performanceBudget: { enabled: false },
          ...(adaptive
            ? overrides
            : {
                // Permit controlled lighting comparisons without altering the
                // preset or the standard paired reference runs.
                environmentIntensity:
                  mode === 'ris-lighting'
                    ? (overrides.environmentIntensity ??
                      initial.environmentIntensity)
                    : initial.environmentIntensity,
                sampling: {
                  method:
                    mode === 'ris' ||
                    mode === 'ris-lighting' ||
                    mode === 'ris-verify' ||
                    mode === 'area-sobol' ||
                    mode === 'area-control'
                      ? 3
                      : 4,
                },
                meshLightSampling: mode.startsWith('ris') ? 3 : 0,
                reprojection: {
                  enabled: false,
                  secondaryPlanes: false,
                  secondaryViews: false,
                },
                gBuffer: { samples: 1, policy: 0, layers: 1 },
              }),
        };
        state.setSettings(options);
        await renderer.restartSampling();
        console.log(
          '[quality] ' +
            scene +
            ' loaded ' +
            JSON.stringify({
              camera: state.store.camera,
              shading: 'metallic-roughness',
              gi: state.store.gi,
            })
        );
        const output = new Float64Array(width * height * 3);
        const start = performance.now();
        const feedback = [];
        let home;
        if (motion && cameraPose)
          state.setRuntime('animation', 'followCamera', false);
        if (cameraPose && motion)
          state.setRuntime('position', JSON.parse(cameraPose)[0]);
        for (let n = 1; n <= frames; n++) {
          const previous = state.runtime.rays.budget?.frame;
          const now = performance.now();
          state.setTime(now);
          if (motion && home) {
            // Return to exactly the original pose for the final quarter.
            const phase = n / frames;
            const dx =
              phase > 0.25 && phase < 0.75
                ? Math.sin((phase - 0.25) * Math.PI * 4) * 0.35
                : 0;
            const position = home.slice();
            position[0] += dx;
            state.setRuntime('position', position);
            state.cameraMoved();
          }
          if (n < 4) console.log('[quality] starting ' + mode + ' frame ' + n);
          await renderer.renderFrame(now);
          if (adaptive && sync && state.store.performanceBudget.enabled) {
            await renderer.debugGPU.device.queue.onSubmittedWorkDone();
            const end = performance.now() + 500;
            while (
              state.runtime.rays.budget?.frame === previous &&
              performance.now() < end
            )
              await new Promise((r) => setTimeout(r, 0));
          }
          check();
          const renderedPose = pose();
          if (cameraPose === undefined) {
            cameraPose = renderedPose;
            console.log('[quality] pose ' + cameraPose);
          }
          if (!home) {
            home = Array.from(state.runtime.position);
            if (motion) state.setRuntime('animation', 'followCamera', false);
          }
          if (
            motion &&
            n === Math.round(frames * 0.375) &&
            renderedPose === cameraPose
          )
            throw Error('The camera track overrode the requested motion');
          const report = state.runtime.rays.budget;
          if (report && feedback.at(-1)?.frame !== report.frame)
            feedback.push({
              captureFrame: n,
              ...JSON.parse(JSON.stringify(report)),
            });
          if ((!motion || n === frames) && renderedPose !== cameraPose)
            throw Error(
              'camera moved during capture ' +
                cameraPose +
                ' to ' +
                renderedPose
            );
          const checkpoint =
            n === frames ||
            (interval && n % interval === 0) ||
            (n >= 4 && (n & (n - 1)) === 0);
          if (adaptive && !checkpoint) continue;
          let connections;
          if (adaptive && probes && checkpoint) {
            const { capturePatchProbes, captureConnectionStats } = await import(
              new URL('scripts/capture-patch-probes.mjs', document.baseURI).href
            );
            connections = await captureConnectionStats(renderer);
            const data = await capturePatchProbes(renderer, width * height);
            let binary = '';
            for (let k = 0; k < data.length; k += 16384)
              binary += String.fromCharCode(...data.subarray(k, k + 16384));
            await window.saveProbes(mode + '-' + seed + '-' + n, btoa(binary));
          }
          const corrected = adaptive && state.store.residuals.imagePercent > 0;
          for (const correction of corrected ? [false, true] : [false]) {
            const image = await renderer.captureLinear(0, correction);
            if (image.width !== width || image.height !== height)
              throw Error('size mismatch');
            let holes = 0;
            for (let j = 0; j < width * height; j++) {
              const count = image.pixels[4 * j + 3];
              if (!adaptive && count !== 1)
                throw Error(
                  'expected one reference trial per pixel, got ' + count
                );
              if (!count) holes++;
              for (let c = 0; c < 3; c++) {
                const x = image.pixels[4 * j + c];
                if (!Number.isFinite(x)) throw Error('nonfinite radiance');
                const i = j * 3 + c;
                output[i] = adaptive ? x : output[i] + (x - output[i]) / n;
              }
            }
            if (checkpoint) {
              const data = new Uint8Array(new Float32Array(output).buffer);
              let binary = '';
              for (let k = 0; k < data.length; k += 16384)
                binary += String.fromCharCode(...data.subarray(k, k + 16384));
              await window.snapshot(n, btoa(binary), {
                scene,
                profile,
                cameraFrame,
                width,
                height,
                cameraPose: renderedPose,
                feedback: n === frames ? feedback : undefined,
                motion,
                memory:
                  n === frames && adaptive
                    ? renderer.debugGPU.memoryReport.categories
                    : undefined,
                connections,
                mode: corrected && !correction ? mode + '-raw' : mode,
                adaptive,
                seed,
                frames: n,
                holes,
                ms: performance.now() - start,
                settings: JSON.parse(JSON.stringify(state.store)),
              });
            }
          }
        }
      }
    },
    {
      scene,
      cameraFrame,
      view: scene === 'reference' ? referenceViews[cameraFrame] : undefined,
      profile,
      width,
      height,
      runs,
      adaptive,
      interval: Number(process.env.INTERVAL ?? 0),
      sync: process.env.SYNC === '1',
      probes: process.env.PATCH_PROBES === '1',
    }
  );
} finally {
  await browser.close();
  await server.close();
}
