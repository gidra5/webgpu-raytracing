import { chromium } from 'playwright';
import { createServer } from 'vite';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
const width = Number(process.env.MIP_WIDTH ?? 512),
  height = Number(process.env.MIP_HEIGHT ?? 384),
  layers = Number(process.env.MIP_LAYERS ?? 8),
  count = Number(process.env.MIP_COUNT ?? 16384);
const experiment = process.env.MIP_EXPERIMENT ?? '';
const experimentOptions = {
  experiment,
  choices: process.env.MIP_VARIANTS,
  listCapacity: Number(process.env.MIP_LIST_CAPACITY ?? 64),
  runs: Number(process.env.MIP_RUNS ?? 5),
  repeats: Number(process.env.MIP_REPEATS ?? 16),
};
const port = Number(process.env.MIP_PORT ?? 3187);
const dir = '.cache/visibility-mips';
await mkdir(dir, { recursive: true });
const server = await createServer({
  server: { host: '127.0.0.1', port, strictPort: true, hmr: false },
});
let browser;
try {
  await server.listen();
  browser = await chromium.launchPersistentContext(
    dir + (port === 3187 ? '/browser' : '/browser-' + port),
    {
      channel: 'chrome',
      headless: true,
      args: ['--enable-unsafe-webgpu', '--js-flags=--max-old-space-size=8192'],
    }
  );
  for (const id of process.argv.length > 2
    ? process.argv.slice(2)
    : ['reference']) {
    const fixtures =
      experiment === 'replay'
        ? (
            await readFile(
              'docs/visibility-mip-results/' +
                id +
                '-' +
                width +
                '-' +
                layers +
                '.jsonl',
              'utf8'
            )
          )
            .trim()
            .split('\n')
            .map((line) => JSON.parse(line))
        : undefined;
    const page = await browser.newPage();
    page.on('pageerror', (e) => console.error(e.message));
    page.on('console', (m) => {
      if (m.type() === 'error' || m.text().startsWith('mips'))
        console.log(m.text().slice(0, 1200));
    });
    await page.route('**/mip-lab', (route) =>
      route.fulfill({
        contentType: 'text/html',
        body: '<body style="margin:0"></body>',
      })
    );
    await page.goto('http://127.0.0.1:' + port + '/mip-lab');
    const report = await page.evaluate(
      async ({
        id,
        width,
        height,
        layers,
        count,
        experimentOptions,
        fixtures,
      }) => {
        const root = '/webgpu-raytracing/';
        const { createRenderer } = await import(root + 'src/render.ts'),
          { createAppState, ShadingModel, FovOrientation } = await import(
            root + 'src/store.ts'
          ),
          { loadCatalogScene, resetScene } = await import(
            root + 'src/scene/catalog.ts'
          ),
          { createGpuPassProfiler } = await import(
            root + 'scripts/support/gpu-pass-profiler.mjs'
          );
        const st = createAppState(),
          canvas = document.createElement('canvas');
        canvas.style.cssText =
          'width:' + width + 'px;height:' + height + 'px;display:block';
        document.body.append(canvas);
        console.log('mips load', id);
        const scene = await loadCatalogScene(
          id,
          'full',
          () => {},
          undefined,
          true
        );
        resetScene(st, scene, id);
        st.setSettings({
          resolutionScale: 1,
          randomSeed: 42,
          shadingModel: ShadingModel.Diffuse,
          gi: { enabled: false, bouncesDepth: 2 },
          rayBudget: { enabled: true, scaling: 'fixed', fixed: 128 },
          gBuffer: { layers },
          reprojection: {
            // This experiment only queries geometry. Leave VRAM for the
            // largest map layout on the 8 GiB card.
            ...([
              'scaling',
              'e2e',
              'routes',
              'regions',
              'alignment',
              'conservative',
              'footprints',
            ].includes(experimentOptions.experiment)
              ? { pointPoolMiB: 64 }
              : {}),
            secondaryViews: true,
            secondaryPlanes: true,
            secondaryDepthResolution: 128,
            layerResolutionScale: 0.75,
            pathReprojection: false,
          },
          reconstructionOptions: {
            storeJacobian: false,
            storeHessian: false,
            cacheFill: false,
            uvGradientFill: false,
          },
        });
        const renderer = await createRenderer(canvas, st),
          dev = renderer.debugGPU.device,
          prof = createGpuPassProfiler(dev),
          errors = [];
        dev.addEventListener('uncapturederror', (e) =>
          errors.push(e.error.message)
        );
        try {
          await renderer.loadScene(scene);
          st.setRuntime('animation', 'followCamera', false);
          st.setRuntime('animation', 'playing', false);
          await renderer.renderFrame(0);
          console.log('mips build', id);
          if (fixtures) {
            const lab = await import(
              root + 'scripts/support/mip-experiments.mjs'
            );
            const result = await lab.replay(renderer, fixtures);
            if (errors.length || renderer.debugGPU.lostReason)
              throw Error(errors.join(' ') || renderer.debugGPU.lostReason);
            return { id, width, height, layers, ...result };
          }
          const { bytes, cells, nodes, projections } =
            await renderer.queryVisibilityMips(
              [{ a: [0, 0, 0], b: [1, 1, 1] }],
              { reference: true }
            );
          const buf = await renderer.readBuffer(
            'Visibility plane equations',
            0,
            width * height * 16
          );
          const f = new Float32Array(buf),
            u = new Uint32Array(buf);
          const view = st.viewMatrix(),
            { fov, fovOrientation } = st.store.camera;
          const size =
            fovOrientation === FovOrientation.Vertical
              ? height
              : fovOrientation === FovOrientation.Diagonal
                ? Math.hypot(width, height)
                : width;
          const scale = (2 * Math.tan(fov / 2)) / size;
          function world(x, y, z, w) {
            return [0, 1, 2].map(
              (k) =>
                view[k] * x +
                view[k + 4] * y +
                view[k + 8] * z +
                view[k + 12] * w
            );
          }
          const points = new Array(width * height);
          for (let i = 0; i < points.length; i++) {
            if (u[4 * i + 3] >= 0xfffffffe) continue;
            const ax = f[4 * i],
              ay = f[4 * i + 1],
              c = f[4 * i + 2],
              x = ((i % width) + 0.5 - width * 0.5) * scale,
              y = (Math.floor(i / width) + 0.5 - height * 0.5) * scale;
            const z = -1 / (ax * x + ay * y + c);
            if (!(z > 0 && Number.isFinite(z))) continue;
            points[i] = {
              p: world(x * z, y * z, -z, 1),
              n: world(ax, ay, -c, 0),
              x,
              y,
              z,
            };
          }
          let seed = 42;
          const rand = () =>
            (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
          const groups = ['local', 'broad', 'crossing', 'free'];
          const queries = [];
          const valid = points.filter(Boolean);
          if (!valid.length) throw Error('No surface samples');
          for (const group of groups) {
            for (let i = 0; i < count; i++) {
              const a = valid[Math.floor(rand() * valid.length)];
              const along = (t) =>
                world(a.x * a.z * t, a.y * a.z * t, -a.z * t, 1);
              if (group === 'crossing')
                queries.push({ a: along(0.9), b: along(1.1) });
              else if (group === 'free')
                queries.push({ a: along(0.4), b: along(0.8) });
              else {
                let b;
                if (group === 'local') {
                  const x = Math.round(a.x / scale + width / 2 - 0.5),
                    y = Math.round(a.y / scale + height / 2 - 0.5);
                  for (let j = 0; j < 32; j++) {
                    const xx = x + Math.floor(rand() * 33) - 16,
                      yy = y + Math.floor(rand() * 33) - 16;
                    if (xx >= 0 && xx < width && yy >= 0 && yy < height) {
                      b = points[yy * width + xx];
                      if (b && b !== a) break;
                    }
                  }
                }
                if (!b || b === a) b = valid[Math.floor(rand() * valid.length)];
                queries.push({ a: a.p, b: b.p, normalA: a.n, normalB: b.n });
              }
            }
          }
          if (experimentOptions.experiment) {
            const lab = await import(
              root + 'scripts/support/mip-experiments.mjs'
            );
            const result = await lab[experimentOptions.experiment]({
              renderer,
              prof,
              queries,
              groups,
              points,
              width,
              height,
              scale,
              count,
              ...experimentOptions,
            });
            if (errors.length || renderer.debugGPU.lostReason)
              throw Error(errors.join(' ') || renderer.debugGPU.lostReason);
            return { id, width, height, layers, count, projections, ...result };
          }
          const timings = [],
            repeats = 16;
          const warm = await renderer.queryVisibilityMips(queries, {
            reference: true,
          });
          if (warm.rebuilt) throw Error('Unexpected rebuild');
          const results = warm.results;
          for (let i = 0; i < 12; i++) {
            const prune = i % 2 === 0;
            prof.begin();
            const run = await renderer.queryVisibilityMips(queries, {
              prune,
              reference: true,
              rebuild: true,
              profileRepeats: repeats,
            });
            const stages = await prof.end();
            for (const stage of Object.values(stages)) {
              stage.gpuMs /= repeats;
              stage.passes /= repeats;
            }
            if (
              results &&
              results.some(
                (r, j) =>
                  r.visibility !== run.results[j].visibility ||
                  r.conflict !== run.results[j].conflict ||
                  r.referenceVisibility !== run.results[j].referenceVisibility
              )
            )
              throw Error('Different decisions after pruning or reuse');
            if (i >= 2) timings.push({ prune, stages });
          }
          const rates = groups.map((group, i) => {
            const r = results.slice(i * count, (i + 1) * count);
            return {
              group,
              count,
              visible: r.filter((x) => x.visibility === 1).length,
              blocked: r.filter((x) => x.visibility === 0).length,
              falseVisible: r.filter(
                (x) => x.visibility === 1 && x.referenceVisibility === 0
              ).length,
              falseBlocked: r.filter(
                (x) => x.visibility === 0 && x.referenceVisibility === 1
              ).length,
              unknown: r.filter((x) => x.visibility === null).length,
              conflicts: r.filter((x) => x.conflict).length,
              bvhVisible: r.filter((x) => x.referenceVisibility === 1).length,
              skipped: r.reduce((s, x) => s + x.skipped, 0),
              layers: r.reduce((s, x) => s + x.layers, 0),
            };
          });
          if (errors.length || renderer.debugGPU.lostReason)
            throw Error(errors.join(' ') || renderer.debugGPU.lostReason);
          return {
            id,
            width,
            height,
            layers,
            count,
            bytes,
            cells,
            nodes,
            projections,
            repeats,
            rates,
            timings,
          };
        } finally {
          prof.dispose();
          await renderer.dispose();
          st.disposeState();
        }
      },
      { id, width, height, layers, count, experimentOptions, fixtures }
    );
    await writeFile(
      dir +
        '/' +
        id +
        '-' +
        width +
        '-' +
        layers +
        (experiment ? '-' + experiment : '') +
        (experiment === 'conservative' && experimentOptions.choices === 'tiles'
          ? '-tiles'
          : '') +
        '.json',
      JSON.stringify(report, null, 2)
    );
    console.log(
      experiment
        ? 'mips completed ' + id
        : JSON.stringify({ ...report, timings: report.timings.slice(0, 2) })
    );
    await page.close();
  }
} finally {
  await browser?.close();
  await server.close();
}
