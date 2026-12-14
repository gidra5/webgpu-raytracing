import { mkdir, writeFile, open } from 'node:fs/promises';
import { chromium } from 'playwright';
import { createServer } from 'vite';

// Export the exact geometry and cameras used for WebGPU to the offline GL run.
const scene = process.argv[2] ?? 'bistro-exterior';
const textured = process.argv.includes('--textured');
const expanded = process.argv.includes('--expanded');
if (textured && expanded) throw Error('Choose one Stack control');
if (!/^[a-z0-9-]+$/.test(scene)) throw Error('Invalid scene id');
const port = textured ? 3188 : 3187;
const dir = '.cache/dirt/' + scene;
await mkdir(dir, { recursive: true });
const server = await createServer({
  // The opaque stress case can exhaust the production pool on foliage.
  // Increase only spill capacity in this isolated benchmark server.
  plugins: [
    expanded && {
      name: 'dirt-expanded-spill',
      enforce: 'pre',
      transform(code, id) {
        if (!id.endsWith('/src/shaders/fragmentStack.ts')) return;
        const updated = code.replace(
          "extra: variant === 'Wide' ? 5 : 7",
          "extra: variant === 'Wide' ? 10 : 7"
        );
        if (updated === code) throw Error('Missing Stack pool control');
        return updated;
      },
    },
  ],
  server: { host: '127.0.0.1', port, strictPort: true, hmr: false },
});
let browser;
const mesh =
  textured || expanded ? undefined : await open(dir + '/positions.bin', 'w');
try {
  await server.listen();
  browser = await chromium.launch({
    channel: 'chrome',
    headless: true,
    args: [
      '--enable-unsafe-webgpu',
      '--disable-vulkan-surface',
      '--js-flags=--max-old-space-size=8192',
    ],
  });
  const page = await browser.newPage();
  page.on('console', (msg) => console.log(msg.text().slice(0, 500)));
  page.on('pageerror', console.error);
  await page.route('**/dirt-bench', (r) =>
    r.fulfill({ contentType: 'text/html', body: '<title>DIRT</title>' })
  );
  if (mesh)
    await page.route('**/dirt-mesh', async (r) => {
      await mesh.writeFile(r.request().postDataBuffer());
      await r.fulfill({ status: 204 });
    });
  await page.goto('http://127.0.0.1:' + port + '/dirt-bench');
  const data = await page.evaluate(
    async ([id, textured, exportMesh]) => {
      const { run } = await import(
        '/webgpu-raytracing/scripts/support/dirt-stack.mjs'
      );
      return run(id, textured, exportMesh);
    },
    [scene, textured, !!mesh]
  );
  if (mesh && (await mesh.stat()).size !== data.triangles * 36)
    throw Error('Incomplete scene export');
  await writeFile(
    dir +
      (textured
        ? '/textured.json'
        : expanded
          ? '/expanded.json'
          : '/stack.json'),
    JSON.stringify({ ...data, browser: browser.version() }, null, 2)
  );
} finally {
  await mesh?.close();
  await browser?.close();
  await server.close();
}
