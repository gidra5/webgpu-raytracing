// Read-only source snapshot of the pre-change renderer. It never checks out or resets the workspace.
import { execFileSync } from 'node:child_process';
import { mkdir, writeFile, symlink } from 'node:fs/promises';
import { resolve, dirname } from 'node:path';
import { createServer } from 'vite';
import solid from 'vite-plugin-solid';
import { chromium } from 'playwright';
const root = resolve('.cache/baseline'),
  revision = process.argv[2] ?? 'b4b94de';
await mkdir(root, { recursive: true });
const paths = execFileSync(
  'git',
  ['ls-tree', '-r', '--name-only', revision, 'src', 'index.html'],
  { encoding: 'utf8' }
)
  .trim()
  .split(/\r?\n/);
for (const path of paths) {
  await mkdir(dirname(resolve(root, path)), { recursive: true });
  await writeFile(
    resolve(root, path),
    execFileSync('git', ['show', revision + ':' + path], {
      maxBuffer: 16 * 1024 ** 2,
    })
  );
}
try {
  await symlink(
    resolve('node_modules'),
    resolve(root, 'node_modules'),
    'junction'
  );
} catch (e) {
  if (e.code !== 'EEXIST') throw e;
}
await writeFile(resolve(root, 'package.json'), ' {"type":"module"}');
await writeFile(
  resolve(root, 'src/index.tsx'),
  `
import {glMatrix} from 'gl-matrix';glMatrix.setMatrixArrayType(Array);
const started=performance.now();
const {renderFrame}=await import('./render');const {store,setStore,setTime}=await import('./store');
setStore('position',[0,0,-2]);
window.baseline={loadMs:performance.now()-started,store,setTime,renderFrame};`
);
const server = await createServer({
  root,
  configFile: false,
  base: '/webgpu-raytracing/',
  plugins: [solid()],
  resolve: { alias: { '@assets': resolve('assets') } },
  server: {
    host: '127.0.0.1',
    port: 3104,
    strictPort: true,
    hmr: false,
    fs: { allow: [resolve('.')] },
  },
});
await server.listen();
const browser = await chromium.launch({
  channel: process.env.CHROME_CHANNEL ?? 'chrome',
  headless: true,
  args: ['--enable-unsafe-webgpu'],
});
try {
  const page = await browser.newPage({ viewport: { width: 640, height: 360 } });
  await page.addInitScript(() => {
    window.liveGPU = new Set();
    const request = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (d) {
      const device = await request.call(this, d);
      for (const name of ['createBuffer', 'createTexture']) {
        const original = device[name].bind(device);
        device[name] = (...args) => {
          const r = original(...args);
          window.liveGPU.add(r);
          const destroy = r.destroy.bind(r);
          r.destroy = () => {
            window.liveGPU.delete(r);
            destroy();
          };
          return r;
        };
      }
      return device;
    };
  });
  await page.goto('http://127.0.0.1:3104/webgpu-raytracing/');
  await page.waitForFunction(() => window.baseline, undefined, {
    timeout: 120000,
  });
  const result = await page.evaluate(async () => {
    const t = window.baseline,
      times = [];
    for (let i = 0; i < 32; i++) {
      const now = performance.now();
      t.setTime(now);
      await t.renderFrame(now);
      times.push(performance.now() - now);
    }
    let memoryBytes = 0;
    for (const r of window.liveGPU) {
      if ('size' in r) memoryBytes += r.size;
      else {
        const channels =
            r.format.startsWith('rgba') || r.format.startsWith('bgra')
              ? 4
              : r.format.startsWith('rg')
                ? 2
                : 1,
          bits = Number(r.format.match(/(8|16|32)/)?.[0] ?? 32);
        for (let m = 0; m < r.mipLevelCount; m++)
          memoryBytes +=
            (Math.max(1, r.width >> m) *
              Math.max(1, r.height >> m) *
              r.depthOrArrayLayers *
              channels *
              bits) /
            8;
      }
    }
    return {
      loadMs: t.loadMs,
      frameMs: times,
      memoryBytes,
      position: [...t.store.position],
      normals: t.store.normalsType,
      exposure: t.store.exposure,
    };
  });
  await page.screenshot({ path: '.cache/captures/baseline.png' });
  await writeFile(
    '.cache/captures/baseline.json',
    JSON.stringify({ revision, ...result }, null, 2)
  );
  console.log(JSON.stringify(result));
} finally {
  await browser.close();
  await server.close();
}
