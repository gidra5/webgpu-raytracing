// Faithful reference-preset latency profile. Run GPU comparisons in isolation.
// PROFILE_OPTICAL_WIDTH=640 PROFILE_OPTICAL_HEIGHT=360 node scripts/profile-optical-cache.mjs
import { createServer } from 'vite';
import { chromium } from 'playwright';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { resolve, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';
import {
  convergenceSeries,
  referenceCheckpoints,
} from './support/convergence-series.mjs';
import referenceViews from '../src/scene/referenceViews.json' with { type: 'json' };

// Read historical renderer modules without replacing any shared working files.
// The new profiling harness and assets always remain in the working tree.
const workspaceRoot = fileURLToPath(new URL('..', import.meta.url));
const sourceRef = process.env.PROFILE_OPTICAL_SOURCE_REF || null;
const sourceCommit = sourceRef
  ? execFileSync(
      'git',
      ['rev-parse', '--verify', '--end-of-options', sourceRef + '^{commit}'],
      { cwd: workspaceRoot, encoding: 'utf8' }
    ).trim()
  : null;
const sourceCache = new Map();
const historicalSource = sourceCommit && {
  name: 'optical-profile-historical-source',
  enforce: 'pre',
  load(id) {
    const clean = id.split(/[?#]/, 1)[0].replace(/^\/@fs\//, '');
    if (clean.startsWith('\0')) return null;
    const path = relative(workspaceRoot, resolve(clean)).replaceAll('\\', '/');
    if (!/^src\/.*\.(?:ts|tsx)$/.test(path)) return null;
    if (!sourceCache.has(path))
      sourceCache.set(
        path,
        execFileSync('git', ['show', sourceCommit + ':' + path], {
          cwd: workspaceRoot,
          encoding: 'utf8',
          maxBuffer: 64 * 1024 * 1024,
          stdio: ['ignore', 'pipe', 'pipe'],
        })
      );
    return sourceCache.get(path);
  },
};

const integer = (name, fallback, minimum = 1) => {
  const value = Number(process.env['PROFILE_OPTICAL_' + name] ?? fallback);
  if (!Number.isSafeInteger(value) || value < minimum)
    throw Error('Invalid PROFILE_OPTICAL_' + name);
  return value;
};
const optionalInteger = (name, minimum = 1) =>
  process.env['PROFILE_OPTICAL_' + name] === undefined
    ? null
    : integer(name, undefined, minimum);
const optionalBoolean = (name) => {
  const value = process.env['PROFILE_OPTICAL_' + name];
  if (value === undefined) return null;
  if (value !== '0' && value !== '1')
    throw Error('Invalid PROFILE_OPTICAL_' + name);
  return value === '1';
};
const ephemeral = process.env.PROFILE_OPTICAL_EPHEMERAL === '1';
const scene = process.env.PROFILE_OPTICAL_SCENE ?? 'reference';
const options = {
  scene,
  autoBudget: optionalBoolean('AUTO_BUDGET'),
  width: integer('WIDTH', 640),
  height: integer('HEIGHT', 360),
  warmup: integer('WARMUP', 24, 0),
  frames: integer('FRAMES', 6),
  moveFrames: integer('MOVE_FRAMES', integer('FRAMES', 6), 0),
  throughputFrames: integer('THROUGHPUT_FRAMES', 0, 0),
  budget: integer('BUDGET', 65536),
  pose:
    process.env.PROFILE_OPTICAL_POSE ??
    (scene === 'reference' ? 'reflective' : 'overview'),
  stages: process.env.PROFILE_OPTICAL_STAGES === '1',
  warmupTimestamps: process.env.PROFILE_OPTICAL_WARMUP_TIMESTAMPS === '1',
  poolMiB: optionalInteger('POOL_MIB', 64),
  pageMiB: optionalInteger('PAGE_MIB'),
  splitOptical: optionalBoolean('SPLIT'),
  usage: process.env.PROFILE_OPTICAL_USAGE === '1',
  quality: process.env.PROFILE_OPTICAL_QUALITY === '1',
  patchTiles: optionalBoolean('PATCH_TILES') ?? false,
  compactProbes: process.env.PROFILE_OPTICAL_COMPACT_PROBES ?? 'auto',
  jobSweep: optionalBoolean('JOB_SWEEP') ?? false,
  jobSpread: optionalBoolean('JOB_SPREAD') ?? true,
  gatherTrial: process.env.PROFILE_OPTICAL_GATHER_TRIAL ?? 'auto',
  composeSweep: optionalBoolean('COMPOSE_SWEEP') ?? false,
  mirrorTrial: process.env.PROFILE_OPTICAL_MIRROR_TRIAL ?? 'auto',
  composeControl: optionalBoolean('COMPOSE_CONTROL') ?? false,
  nativeMarkers: optionalBoolean('NATIVE_MARKERS') ?? false,
  motionBlur: optionalBoolean('MOTION_BLUR'),
  linkCacheControl: optionalBoolean('LINK_CACHE_CONTROL') ?? false,
  reusePresentation: optionalBoolean('REUSE_PRESENTATION') ?? true,
  ephemeral,
  browserProfile: ephemeral ? null : resolve('.cache/profile-optical-browser'),
};
if (
  ![
    'auto',
    'original',
    'checked',
    'split',
    'split4',
    'split16',
    'sweep',
    'tiled',
    'tiledSplit',
    'spatial',
  ].includes(options.gatherTrial)
)
  throw Error('Unknown PROFILE_OPTICAL_GATHER_TRIAL');
if (
  !['auto', 'rows', '8x8', '16x4', 'queue', 'sweep'].includes(
    options.mirrorTrial
  )
)
  throw Error('Unknown PROFILE_OPTICAL_MIRROR_TRIAL');
if (
  ['queue', 'sweep'].includes(options.mirrorTrial) &&
  (options.patchTiles || options.composeSweep)
)
  throw Error('Mirror queue requires untiled, fixed patch composition');
if (!['auto', '0', '1', 'alternate', 'sweep'].includes(options.compactProbes))
  throw Error(
    'PROFILE_OPTICAL_COMPACT_PROBES must be auto, 0, 1, alternate or sweep'
  );
const referenceSeries = convergenceSeries(
  scene,
  'full',
  320,
  180,
  options.pose
);
async function loadReference() {
  if (
    !['reference', 'emerald-dusk'].includes(scene) ||
    options.width % 320 ||
    options.width / 320 !== options.height / 180
  )
    throw Error(
      'Quality measurement requires a room or dusk reference at an integer multiple of 320x180'
    );
  const base = resolve('.cache/convergence', referenceSeries);
  const rgb = new Float32Array(320 * 180 * 3);
  let metadata;
  for (const { seed, frames, id } of referenceCheckpoints(options.pose)) {
    const file = join(base, id);
    const m = JSON.parse(await readFile(file + '.json', 'utf8'));
    // Only the original overview predates explicit pose metadata.
    const view = referenceViews[options.pose];
    const expectedPose = [view.position, view.orientation];
    const camera = m.cameraPose
      ? JSON.parse(m.cameraPose)
      : scene === 'reference' && options.pose === 'overview'
        ? expectedPose
        : null;
    const {
      camera: lens,
      exposure,
      skybox,
      sunIntensity,
      sunDirection,
      environmentIntensity,
      gi,
    } = m.settings;
    const signature = {
      camera,
      lens,
      exposure,
      skybox,
      sunIntensity,
      sunDirection,
      environmentIntensity,
      depth: gi.bouncesDepth,
    };
    if (
      !camera ||
      (m.cameraFrame ?? 'overview') !== options.pose ||
      (scene === 'reference' &&
        JSON.stringify(camera) !== JSON.stringify(expectedPose)) ||
      m.seed !== seed ||
      m.adaptive ||
      m.frames !== frames ||
      m.scene !== scene ||
      m.profile !== 'full' ||
      m.width !== 320 ||
      m.height !== 180 ||
      (m.settings.shadingModel ?? 1) !== 1 ||
      (metadata && JSON.stringify(signature) !== JSON.stringify(metadata))
    )
      throw Error('Incompatible offline capture ' + file);
    metadata = signature;
    const bytes = await readFile(file + '.f32');
    if (bytes.length !== rgb.byteLength)
      throw Error('Incomplete offline capture ' + file);
    for (let i = 0; i < rgb.length; i++)
      rgb[i] += bytes.readFloatLE(4 * i) * 0.5;
  }
  if (!rgb.every(Number.isFinite)) throw Error('Nonfinite offline capture');
  return { ...metadata, rgb: Array.from(rgb) };
}
const reference = options.quality ? await loadReference() : undefined;
const directory = resolve(
  process.env.PROFILE_OPTICAL_OUTPUT ?? '.cache/profile-optical-cache'
);
await mkdir(directory, { recursive: true });
const report = {
  started: new Date().toISOString(),
  sourceRef,
  sourceCommit,
  options,
  method:
    'Latency phases wait for GPU completion per frame and exclude timestamp readback and checkpoint IO. Optional throughput phases allow two frames in flight and include the final drain.',
  events: [],
  consoleErrors: [],
};
let writes = Promise.resolve();
const save = () => {
  const json = JSON.stringify(report, null, 2);
  writes = writes.then(() => writeFile(join(directory, 'results.json'), json));
  return writes;
};
await save();
const port = integer('PORT', 3140);
const server = await createServer({
  define: {
    'import.meta.env.VITE_GATHER_TRIAL': JSON.stringify(options.gatherTrial),
    'import.meta.env.VITE_LINK_CACHE_CONTROL': JSON.stringify(
      options.linkCacheControl ? '1' : '0'
    ),
    'import.meta.env.VITE_COMPOSE_SWEEP': JSON.stringify(
      options.composeSweep ? '1' : '0'
    ),
    'import.meta.env.VITE_MIRROR_TRIAL': JSON.stringify(options.mirrorTrial),
    'import.meta.env.VITE_COMPOSE_CONTROL': JSON.stringify(
      options.composeControl ? '1' : '0'
    ),
    'import.meta.env.VITE_JOB_SPREAD': JSON.stringify(
      options.jobSpread ? '1' : '0'
    ),
    'import.meta.env.VITE_JOB_SWEEP': JSON.stringify(
      options.jobSweep ? '1' : '0'
    ),
    'import.meta.env.VITE_COMPACT_PROBES': JSON.stringify(
      options.compactProbes
    ),
    'import.meta.env.VITE_REUSE_PRESENTATION': JSON.stringify(
      options.reusePresentation ? '1' : '0'
    ),
    'import.meta.env.VITE_PATCH_TILES': JSON.stringify(
      options.patchTiles ? '1' : '0'
    ),
  },
  server: { host: '127.0.0.1', port, strictPort: true, hmr: false },
  plugins: [
    ...(historicalSource ? [historicalSource] : []),
    {
      name: 'optical-profile',
      configureServer(s) {
        s.middlewares.use('/optical-profile', (_, response) => {
          response.setHeader('Content-Type', 'text/html');
          response.end('<body style="margin:0;background:black"></body>');
        });
      },
    },
  ],
});
let browser, context, watchdog;
let lastProgress = Date.now();
try {
  await server.listen();
  const launch = {
    channel: process.env.CHROME_CHANNEL ?? 'chrome',
    headless: true,
    args: ['--enable-unsafe-webgpu'],
  };
  const viewport = {
    viewport: { width: options.width, height: options.height },
    deviceScaleFactor: 1,
  };
  if (process.env.PROFILE_OPTICAL_CAPTURE_DIR) {
    const [port, path] = (
      await readFile(
        join(process.env.PROFILE_OPTICAL_CAPTURE_DIR, 'DevToolsActivePort'),
        'utf8'
      )
    )
      .trim()
      .split(/\r?\n/);
    browser = await chromium.connectOverCDP(
      `ws://127.0.0.1:${Number(port)}${path}`
    );
    context = await browser.newContext(viewport);
  } else if (ephemeral) {
    browser = await chromium.launch(launch);
    context = await browser.newContext(viewport);
  } else {
    context = await chromium.launchPersistentContext(options.browserProfile, {
      ...launch,
      ...viewport,
    });
  }
  const page = context.pages()[0] ?? (await context.newPage());
  if (reference) await page.exposeFunction('opticalReference', () => reference);
  for (const extra of context.pages()) if (extra !== page) await extra.close();
  await page.exposeFunction('opticalProfileCheckpoint', async (event) => {
    lastProgress = Date.now();
    report.events.push(event);
    if (event.type === 'setup') report.setup = event;
    if (event.type === 'frame') {
      const top = Object.entries(event.stages ?? {})
        .sort((a, b) => b[1].gpuMs - a[1].gpuMs)
        .slice(0, 3)
        .map(([name, value]) => name + '=' + value.gpuMs.toFixed(2))
        .join(', ');
      console.log(
        `optical-profile ${event.phase} ${event.frame}: wall=${event.wallMs.toFixed(2)} gpu=${event.gpuMs.toFixed(2)} ms; ${top}`
      );
    } else if (event.type === 'throughput') {
      console.log(
        'optical-profile throughput',
        event.phase,
        event.fps.toFixed(2),
        'fps',
        event.frames,
        'frames'
      );
    } else console.log('optical-profile', JSON.stringify(event));
    if (event.type === 'capture-ready')
      await page
        .locator('canvas')
        .screenshot({ path: join(directory, 'final.png') });
    await save();
  });
  page.on('console', (message) => {
    const text = message.text();
    if (text.startsWith('[capture]')) {
      console.log(text);
      lastProgress = Date.now();
    }
    if (text.startsWith('optical-profile')) {
      console.log(text);
      // Heartbeats prove JS is alive, not that a GPU fence made progress.
      if (!text.startsWith('optical-profile heartbeat'))
        lastProgress = Date.now();
    } else if (message.type() === 'error') report.consoleErrors.push(text);
  });
  page.on('pageerror', (error) => {
    report.consoleErrors.push(error.message);
    void save();
  });
  page.on('crash', () => {
    report.consoleErrors.push('Browser page crashed');
    void save();
  });
  await page.goto(
    `http://127.0.0.1:${port}/optical-profile?capture&manual=1&profile${options.stages ? '&gpu-stages' : ''}`
  );
  const timeoutMs = integer('TIMEOUT_MS', 600000);
  const stallMs = integer('STALL_MS', 180000);
  const started = Date.now();
  const timeout = new Promise((_, reject) => {
    watchdog = setInterval(() => {
      if (Date.now() - lastProgress > stallMs)
        reject(Error(`No optical-profile progress for ${stallMs} ms`));
      else if (Date.now() - started > timeoutMs)
        reject(Error(`Optical profile exceeded ${timeoutMs} ms`));
    }, 1000);
  });
  const result = await Promise.race([
    page.evaluate(async (options) => {
      const { profileOpticalCache } = await import(
        '/webgpu-raytracing/scripts/support/profile-optical-cache.ts'
      );
      return profileOpticalCache(options);
    }, options),
    timeout,
  ]);
  report.result = result;
  report.finished = new Date().toISOString();
  await save();
  console.log('optical-profile result', JSON.stringify(result));
  console.log('optical-profile saved', directory);
  if (!result.passed) process.exitCode = 1;
} catch (error) {
  // Nsight ends the target at capture completion. The parent must verify the
  // export before declaring success. This is never a completed timing run.
  if (
    process.env.PROFILE_OPTICAL_NSIGHT === '1' &&
    process.env.PROFILE_OPTICAL_CAPTURE_DIR &&
    report.consoleErrors.every((message) =>
      message.startsWith(
        'Failed to load resource: the server responded with a status of 404'
      )
    ) &&
    String(error).includes('Target page, context or browser has been closed')
  ) {
    report.incomplete = 'Profiler closed the target during measurement';
    console.log('optical-profile', report.incomplete);
  } else {
    report.error = String(error);
    console.error('optical-profile failed', String(error));
    process.exitCode = 1;
  }
  report.finished = new Date().toISOString();
  await save();
} finally {
  clearInterval(watchdog);
  await context?.close();
  await browser?.close();
  await server.close();
  await writes;
}
