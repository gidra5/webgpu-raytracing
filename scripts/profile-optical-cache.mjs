// Faithful reference-preset latency profile. Run GPU comparisons in isolation.
// PROFILE_OPTICAL_WIDTH=640 PROFILE_OPTICAL_HEIGHT=360 node scripts/profile-optical-cache.mjs
import { createServer } from 'vite';
import { chromium } from 'playwright';
import { mkdir, writeFile } from 'node:fs/promises';
import { resolve, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';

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
const options = {
  width: integer('WIDTH', 640),
  height: integer('HEIGHT', 360),
  warmup: integer('WARMUP', 24, 0),
  frames: integer('FRAMES', 6),
  moveFrames: integer('MOVE_FRAMES', integer('FRAMES', 6), 0),
  budget: integer('BUDGET', 65536),
  pose: process.env.PROFILE_OPTICAL_POSE ?? 'reflective',
  stages: process.env.PROFILE_OPTICAL_STAGES === '1',
  warmupTimestamps: process.env.PROFILE_OPTICAL_WARMUP_TIMESTAMPS === '1',
  poolMiB: optionalInteger('POOL_MIB', 64),
  pageMiB: optionalInteger('PAGE_MIB'),
  splitOptical: optionalBoolean('SPLIT'),
  usage: process.env.PROFILE_OPTICAL_USAGE === '1',
  ephemeral,
  browserProfile: ephemeral ? null : resolve('.cache/profile-optical-browser'),
};
if (!['reflective', 'overview'].includes(options.pose))
  throw Error('PROFILE_OPTICAL_POSE must be reflective or overview');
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
    'Per-frame GPU fence; timestamp resolve/readback and checkpoint IO excluded from frame latency. This measures latency, not unfenced throughput.',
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
  if (ephemeral) {
    browser = await chromium.launch(launch);
    context = await browser.newContext(viewport);
  } else {
    context = await chromium.launchPersistentContext(options.browserProfile, {
      ...launch,
      ...viewport,
    });
  }
  const page = context.pages()[0] ?? (await context.newPage());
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
  report.error = String(error);
  report.finished = new Date().toISOString();
  await save();
  console.error('optical-profile failed', String(error));
  process.exitCode = 1;
} finally {
  clearInterval(watchdog);
  await context?.close();
  await browser?.close();
  await server.close();
  await writes;
}
