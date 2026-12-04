import { spawn } from 'node:child_process';
import { mkdir, readFile, writeFile, stat } from 'node:fs/promises';
import { resolve } from 'node:path';

const catalog = JSON.parse(await readFile('assets/catalog.json', 'utf8'));
const ids = process.argv.slice(2);
const selected = ids.length
  ? ids
  : ['bistro-exterior', 'emerald-day', 'emerald-dusk'];
if (selected.some((id) => !catalog.some((scene) => scene.id === id)))
  throw Error('Unknown scene ID');
const directory = resolve(process.env.CITY_OUTPUT ?? '.cache/city-validation');
await mkdir(directory, { recursive: true });
const timeoutMs = Number(process.env.CITY_TIMEOUT_MS ?? 300000);
if (!Number.isFinite(timeoutMs) || timeoutMs < 1000)
  throw Error('Invalid city validation timeout');
const results = [];
let stopReason = null;
const save = () =>
  writeFile(
    `${directory}/results.json`,
    JSON.stringify(
      {
        results,
        stoppedAfterDeviceLoss: stopReason === 'device loss',
        stopReason,
      },
      null,
      2
    )
  );
async function run(id, profile) {
  const prepared = resolve(
    '.cache/prepared/scenes',
    id,
    profile === 'preview' ? 'preview' : '',
    'scene.glb'
  );
  try {
    await stat(prepared);
  } catch {
    return {
      id,
      profile,
      status: 'unavailable',
      message: 'Prepare this asset profile before validation.',
    };
  }
  const prefix = `city-${id}-${profile}`;
  let stdout = '',
    stderr = '',
    timedOut = false;
  const started = performance.now();
  const child = spawn(process.execPath, ['scripts/verify-scenes.mjs', id], {
    windowsHide: true,
    stdio: ['ignore', 'pipe', 'pipe'],
    env: {
      ...process.env,
      CAPTURE_PROFILE: profile,
      CAPTURE_PREFIX: prefix,
      CAPTURE_WIDTH: '160',
      CAPTURE_HEIGHT: '90',
      CAPTURE_FRAMES: '4',
    },
  });
  const terminate = () => {
    if (process.platform === 'win32')
      spawn('taskkill', ['/PID', String(child.pid), '/T', '/F'], {
        windowsHide: true,
        stdio: 'ignore',
      });
    else child.kill('SIGTERM');
  };
  child.stdout.on('data', (chunk) => {
    stdout += chunk;
  });
  child.stderr.on('data', (chunk) => {
    stderr += chunk;
  });
  const timer = setTimeout(() => {
    timedOut = true;
    terminate();
  }, timeoutMs);
  let code;
  try {
    code = await new Promise((done, reject) => {
      child.once('error', reject);
      child.once('close', done);
    });
  } finally {
    clearTimeout(timer);
  }
  const log = `${id}-${profile}.log`;
  await writeFile(`${directory}/${log}`, stdout + '\n' + stderr);
  const deviceLost =
    /GPU device lost|DXGI_ERROR_DEVICE|DeviceRemoved|DeviceReset/i.test(
      stdout + '\n' + stderr
    );
  const crashed =
    /Page crashed|Target crashed|Target page, context or browser has been closed/i.test(
      stdout + '\n' + stderr
    );
  let captures;
  try {
    captures = JSON.parse(
      await readFile(`.cache/captures/${prefix}-results.json`, 'utf8')
    );
  } catch {}
  const result = {
    id,
    profile,
    status: timedOut ? 'timeout' : code === 0 ? 'passed' : 'failed',
    code,
    deviceLost,
    crashed,
    durationMs: performance.now() - started,
    log,
    captures,
  };
  console.log(
    `${id} ${profile}: ${result.status}${deviceLost ? ' (device lost; stopping source runs)' : ''}`
  );
  return result;
}
// Each case starts a fresh browser. A failed preview blocks its source case;
// source device loss stops the sequence instead of repeatedly crashing a GPU.
for (const profile of ['preview', 'full']) {
  for (const id of selected) {
    if (stopReason) break;
    if (
      profile === 'full' &&
      !results.some(
        (r) => r.id === id && r.profile === 'preview' && r.status === 'passed'
      )
    )
      continue;
    const result = await run(id, profile);
    results.push(result);
    if (result.deviceLost) stopReason = 'device loss';
    else if (result.crashed) stopReason = 'browser/page crash';
    await save();
  }
  if (stopReason) break;
}
if (results.some((r) => r.status !== 'passed') || stopReason)
  process.exitCode = 1;
