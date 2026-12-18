// Windows-only. Run in the project root so the benchmark can serve its local page.
// Chrome's Dawn RenderDoc integration may capture EVERY presented WebGPU frame.
import { spawn } from 'node:child_process';
import { mkdtemp, readFile, mkdir, readdir, statfs } from 'node:fs/promises';
import { resolve, join } from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';
import { chromium } from 'playwright';

const tool = process.argv[2];
if (!['renderdoc', 'nsight'].includes(tool) || process.platform !== 'win32')
  throw Error(
    'Expected node scripts/capture-d3d12.mjs renderdoc|nsight on Windows'
  );
const ns = tool === 'nsight';
const env = process.env;
const cli = ns ? env.NGFX : env.RENDERDOCCMD;
if (!cli)
  throw Error(
    'Set ' + (ns ? 'NGFX to ngfx.exe' : 'RENDERDOCCMD to renderdoccmd.exe')
  );
const chrome =
  env.PROFILE_CHROME ??
  join(
    env['ProgramFiles(x86)'],
    'Google',
    'Chrome',
    'Application',
    'chrome.exe'
  );
await mkdir('.cache', { recursive: true });
const disk = await statfs('.cache');
if (!ns && disk.bavail * disk.bsize < 4 * 1024 ** 3)
  throw Error('Less than 4 GiB available for captures');
const root = await mkdtemp(resolve('.cache', 'capture-'));
const profile = join(root, 'browser');
console.log('Capture folder', root);
const launch = [
  '--user-data-dir=' + profile,
  '--headless=new',
  '--remote-debugging-port=0',
  '--enable-unsafe-webgpu',
  '--no-first-run',
  '--no-default-browser-check',
  '--disable-background-networking',
  '--disable-extensions',
  '--disable-direct-composition',
  '--in-process-gpu',
  '--enable-dawn-features=use_user_defined_labels_in_backend' +
    (ns ? '' : ',enable_renderdoc_process_injection'),
  'about:blank',
];
const args = ns
  ? [
      '--activity',
      'GPU Trace Profiler',
      // Large transport pipelines compile before the first frame submission.
      '--no-timeout',
      '--exe',
      chrome,
      '--args',
      launch.map((a) => (a.includes(' ') ? '"' + a + '"' : a)).join(' '),
      '--start-after-submits',
      env.NGFX_START_SUBMIT ?? '30',
      '--max-duration-ms',
      env.NGFX_DURATION_MS ?? '100',
      '--collect-screenshot',
      '0',
      '--trace-timeout',
      '480',
      '--auto-export',
      ...(env.NGFX_DETAILED === '1'
        ? ['--time-every-action']
        : ['--disable-collect-shader-pipelines']),
      '--set-gpu-clocks',
      'unaltered',
      '--output-dir',
      root,
    ]
  : ['capture', '-c', join(root, 'renderer'), chrome, ...launch];
const profiler = spawn(cli, args, {
  windowsHide: true,
  stdio: 'inherit',
  env: { ...env, RENDERDOC_HOOK_EGL: '0' },
});
let failed = false;
profiler.on('exit', (code) => {
  // RenderDoc returns its target ID, not a conventional success code.
  failed = ns ? code !== 0 : !code || code < 0;
  if (failed) process.exitCode = 1;
});
let url;
for (let i = 0; i < 300 && !url && !failed; i++) {
  await wait(100);
  const [port, path] = (
    await readFile(join(profile, 'DevToolsActivePort'), 'utf8').catch(() => '')
  )
    .trim()
    .split(/\r?\n/);
  if (path) url = 'ws://127.0.0.1:' + Number(port) + path;
}
if (!url) throw Error('Profiler could not launch the test browser');
const browser = await chromium.connectOverCDP(url);
try {
  const cdp = await browser.newBrowserCDPSession();
  console.log(
    (await cdp.send('SystemInfo.getInfo')).gpu.devices.map(
      (d) => d.deviceString
    )
  );
  const benchmark = spawn(
    process.execPath,
    ['scripts/profile-optical-cache.mjs'],
    {
      windowsHide: true,
      stdio: 'inherit',
      env: {
        PROFILE_OPTICAL_WIDTH: '2560',
        PROFILE_OPTICAL_HEIGHT: '1440',
        PROFILE_OPTICAL_POOL_MIB: '96',
        PROFILE_OPTICAL_AUTO_BUDGET: '1',
        ...env,
        PROFILE_OPTICAL_WARMUP: ns ? '12' : '0',
        PROFILE_OPTICAL_FRAMES: ns ? '6' : '1',
        PROFILE_OPTICAL_MOVE_FRAMES: ns ? '6' : '1',
        PROFILE_OPTICAL_THROUGHPUT_FRAMES: '0',
        PROFILE_OPTICAL_OUTPUT: join(root, 'result'),
        PROFILE_OPTICAL_CAPTURE_DIR: profile,
        PROFILE_OPTICAL_NSIGHT: ns ? '1' : '0',
        PROFILE_OPTICAL_NATIVE_MARKERS: '1',
      },
    }
  );
  const result = await new Promise((res, rej) => {
    benchmark.on('error', rej);
    benchmark.on('exit', res);
  });
  if (ns) {
    // The CLI terminates its target after exporting. Accept only a verified
    // trace and complete counter export, even if the benchmark finished early.
    const trace = (await readdir(root)).find(f=>f.endsWith('.ngfx-gputrace'));
    const counters = await readFile(join(root,'BASE_UNLOCKED','GPUTRACE_FRAME.xls'),'utf8').catch(()=> '');
    if (!trace || !counters.includes('sm__throughput'))
      throw Error('Nsight did not export a trace with SM counters');
    console.log('Nsight GPU Trace',join(root,trace));
  }
  if (result !== 0) process.exitCode = 1;
  await wait(2000);
} finally {
  if (browser.isConnected()) {
    const cdp = await browser.newBrowserCDPSession();
    await cdp.send('Browser.close').catch(() => {});
  }
  await browser.close();
}
if (!ns && !process.exitCode) {
  const captures = (await readdir(root)).filter((name) =>
    name.endsWith('.rdc')
  );
  if (!captures.length) throw Error('No D3D12 capture written by RenderDoc');
  for (const name of captures)
    console.log('RenderDoc capture', join(root, name));
}
