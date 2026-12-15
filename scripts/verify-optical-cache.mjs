// Full run intentionally allocates several GiB; --smoke only checks the runner.
// The default verifies 100 stationary 1440p reference frames and pool paging.
import { createServer } from 'vite';
import { chromium } from 'playwright';
import { mkdir, writeFile } from 'node:fs/promises';

const smoke = process.argv.includes('--smoke');
const move = process.argv.includes('--move');
const options = {
  width: Number(process.env.OPTICAL_WIDTH ?? (smoke ? 32 : 2560)),
  height: Number(process.env.OPTICAL_HEIGHT ?? (smoke ? 32 : 1440)),
  frames: Number(process.env.OPTICAL_FRAMES ?? (smoke ? 4 : move ? 160 : 100)),
  budget: Number(process.env.OPTICAL_BUDGET ?? (smoke ? 64 : 65536)),
  layers: Number(process.env.OPTICAL_LAYERS ?? 1),
  smoke,
  move,
  compileAudit: process.env.OPTICAL_COMPILE_AUDIT === '1',
};
if (options.layers > 16)
  throw Error('Optical check supports at most 16 layers');
for (const key of ['width', 'height', 'frames', 'budget', 'layers'])
  if (!Number.isSafeInteger(options[key]) || options[key] < 1)
    throw Error('Invalid optical check ' + key);
const server = await createServer({
  server: { host: '127.0.0.1', port: 3139, strictPort: true, hmr: false },
  plugins: [
    {
      name: 'optical-regression',
      configureServer(s) {
        s.middlewares.use('/optical-check', (_, response) => {
          response.setHeader('Content-Type', 'text/html');
          response.end('<body style="margin:0"></body>');
        });
      },
    },
  ],
});
await server.listen();
let browser;
try {
  browser = await chromium.launch({
    channel: process.env.CHROME_CHANNEL ?? 'chrome',
    headless: true,
    args: ['--enable-unsafe-webgpu'],
  });
  const page = await browser.newPage({
    viewport: { width: options.width, height: options.height },
  });
  page.on('console', (message) => {
    if (message.text().startsWith('optical-check')) console.log(message.text());
  });
  page.on('pageerror', (error) => console.error(error.message));
  await page.goto('http://127.0.0.1:3139/optical-check?capture&manual=1');
  const result = await page.evaluate(async (options) => {
    const { checkOpticalCache } = await import(
      '/webgpu-raytracing/scripts/support/optical-check.ts'
    );
    return checkOpticalCache(options);
  }, options);
  await mkdir('.cache', { recursive: true });
  await writeFile(
    '.cache/optical-cache-check.json',
    JSON.stringify({ options, ...result }, null, 2)
  );
  console.log(JSON.stringify({ ...result, times: undefined }));
  if (!result.passed) process.exitCode = 1;
} finally {
  await browser?.close();
  await server.close();
}
