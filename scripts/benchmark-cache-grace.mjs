import { mkdir, writeFile } from 'node:fs/promises';
import { chromium } from 'playwright';
import { createServer } from 'vite';

const mode = process.env.GRACE_MODE ?? 'capacity';
if (!['capacity', 'angles'].includes(mode))
  throw Error('GRACE_MODE must be capacity or angles');
const directory =
  process.env.GRACE_OUTPUT ??
  (mode === 'angles' ? '.cache/cache-angle-sweep' : '.cache/cache-grace-sweep');
await mkdir(directory, { recursive: true });
const server = await createServer({
  server: { host: '127.0.0.1', port: 3110, strictPort: true, hmr: false },
});
let browser;
try {
  await server.listen();
  browser = await chromium.launch({
    channel: process.env.CHROME_CHANNEL ?? 'chrome',
    headless: true,
    args: ['--enable-unsafe-webgpu'],
  });
  const page = await browser.newPage({ viewport: { width: 160, height: 90 } });
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('http://127.0.0.1:3110/webgpu-raytracing/?capture&manual=1');
  await page.waitForFunction(() => window.rendererTest, undefined, {
    timeout: 120000,
  });
  const result = await page.evaluate(
    async ({ mode, diagnose }) => {
      const { buildSnapshot } = await import(
        '/webgpu-raytracing/src/multiview/cache.ts'
      );
      const { state, renderer } = window.rendererTest;
      renderer.debugGPU.device.addEventListener('uncapturederror', (event) => {
        throw Error(event.error.message);
      });
      state.setSettings({
        resolutionScale: 1,
        randomSeed: 20250802,
        pixelRenderProbability: 0.25,
        debugCacheStatistics: false,
        sampling: { method: 0 },
        gBuffer: { samples: 1, layers: 2, policy: 0 },
        gi: { enabled: false, bouncesDepth: 2, samplesPerBounce: 1 },
        multiview: { enabled: true, reprojectionCapacityScale: 1 },
      });
      await renderer.restartSampling();
      for (let i = 0; i < 12; i++)
        await renderer.renderFrame(performance.now());
      state.setSettings({ pixelRenderProbability: 0 });
      await renderer.renderFrame(performance.now());
      const initial = await renderer.cacheSnapshot();
      const initialTriangles = new Map(
        initial.surfaceTriangles.map((t) => [
          t.object + ':' + t.face,
          t.vertices,
        ])
      );
      if (diagnose) {
        const m = Array.from(state.viewInvMatrix());
        const transform = (p, direction = false) => [
          m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + (direction ? 0 : m[12]),
          m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + (direction ? 0 : m[13]),
          -(m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + (direction ? 0 : m[14])),
        ];
        const triangles = new Map(
          initial.surfaceTriangles.map((t) => [
            t.object + ':' + t.face,
            t.vertices,
          ])
        );
        const diagnostics = [];
        const next = buildSnapshot(
          initial.layout,
          initial.records,
          initial.geometrySources,
          transform,
          0,
          false,
          false,
          state.store.reprojection.pointAccuracy,
          undefined,
          0,
          0,
          initial.records.length,
          (o, f) => triangles.get(o + ':' + f),
          initial,
          diagnostics
        );
        return {
          initial: initial.records.length,
          retained: next.records.length,
          diagnostics: diagnostics.map((d) => ({
            ...d,
            record: initial.records[d.source],
            old: initial.fragments
              .filter((f) => f.samples.includes(d.source))
              .map(({ samples, ...f }) => f),
          })),
        };
      }
      const labels = [
        ...Array.from({ length: 32 }, (_, i) => i + 1),
        64,
        'unbounded',
      ];
      const runs = labels.map((scale) => ({
        scale,
        records: initial.records,
        snapshot: initial,
        frames: [],
      }));
      const pose = {
        p: [...state.runtime.position],
        q: [...state.runtime.orientation],
      };
      const transformFor =
        (m) =>
        (p, direction = false) => [
          m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + (direction ? 0 : m[12]),
          m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + (direction ? 0 : m[13]),
          -(m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + (direction ? 0 : m[14])),
        ];
      const probe = async (a, translate = false) => {
        const s = Math.sin(a / 2),
          c = Math.cos(a / 2),
          q = pose.q;
        state.setCamera(
          [
            pose.p[0] + (translate ? 0.01 * Math.sin(a) : 0),
            pose.p[1],
            pose.p[2],
          ],
          [
            q[0] * c - q[2] * s,
            q[1] * c + q[3] * s,
            q[2] * c + q[0] * s,
            q[3] * c - q[1] * s,
          ]
        );
        await renderer.renderFrame(performance.now());
        if (state.runtime.error) throw Error(state.runtime.error);
        const live = await renderer.cacheSnapshot(),
          m = Array.from(state.viewInvMatrix());
        if (!live.geometrySources)
          throw Error('Geometry replay data is unavailable');
        return {
          live,
          transform: transformFor(m),
          triangles: new Map(
            live.surfaceTriangles.map((t) => [
              t.object + ':' + t.face,
              t.vertices,
            ])
          ),
        };
      };
      const replay = (records, data, scale, previous) => {
        const { live, transform } = data;
        const layout = {
          ...live.layout,
          settings: {
            ...live.layout.settings,
            reprojectionCapacityScale: scale === 'unbounded' ? Infinity : scale,
          },
        };
        return buildSnapshot(
          layout,
          records,
          live.geometrySources,
          transform,
          0,
          false,
          false,
          state.store.reprojection.pointAccuracy,
          undefined,
          0,
          0,
          records.length,
          (object, face) =>
            (data.triangles ?? initialTriangles).get(object + ':' + face),
          previous
        );
      };
      const peakLoad = (next) =>
        Math.max(
          0,
          ...next.fragments.map(
            (f) => f.samples.length / next.layout.layers[f.dataset].capacity
          ),
          ...next.backgroundGroups.map(
            (b) =>
              b.samples.length /
              (next.layout.settings.views[b.view].capacity || 1)
          )
        );
      if (mode === 'angles') {
        const grace = [1, 2, 4, 8, 16, 32, 64, 'unbounded'];
        const cases = [
          0,
          0.001,
          0.01,
          0.05,
          0.1,
          0.25,
          0.5,
          1,
          2,
          (0.08 * 180) / Math.PI,
        ].map((degrees) => ({
          name: `direct-${degrees}`,
          angleRadians: (degrees * Math.PI) / 180,
          steps: 1,
        }));
        for (const steps of [2, 8, 32])
          cases.push({
            name: `4.58-deg-${steps}-steps`,
            angleRadians: 0.08,
            steps,
          });
        const maps = new Map([
          [
            Number(0).toPrecision(15),
            {
              live: initial,
              transform: transformFor(Array.from(state.viewInvMatrix())),
            },
          ],
        ]);
        const output = [];
        for (const test of cases) {
          const runs = grace.map((scale) => ({
            scale,
            records: initial.records,
            snapshot: initial,
            frames: [],
            peak: 0,
            totals: { capacity: 0, separation: 0, outside: 0, invalid: 0 },
          }));
          for (let step = 1; step <= test.steps; step++) {
            const angle = (test.angleRadians * step) / test.steps,
              key = angle.toPrecision(15);
            if (!maps.has(key)) maps.set(key, await probe(angle));
            for (const run of runs) {
              const next = replay(
                run.records,
                maps.get(key),
                run.scale,
                run.snapshot
              );
              run.records = next.records;
              run.snapshot = next;
              run.peak = Math.max(run.peak, peakLoad(next));
              for (const key of [
                'capacity',
                'separation',
                'outside',
                'invalid',
              ])
                run.totals[key] +=
                  next[
                    key === 'capacity'
                      ? 'capacityDropped'
                      : key === 'separation'
                        ? 'separationDropped'
                        : key
                  ];
              run.frames.push({
                step,
                retained: next.records.length,
                capacity: next.capacityDropped,
                separation: next.separationDropped,
              });
            }
          }
          output.push({
            ...test,
            angleDegrees: (test.angleRadians * 180) / Math.PI,
            runs: runs.map(({ records, snapshot: _snapshot, ...run }) => ({
              ...run,
              retained: records.length,
            })),
          });
          console.log(`[angles] ${test.name} complete`);
        }
        return {
          mode,
          initial: initial.records.length,
          gpu: renderer.debugGPU.info,
          settings: JSON.parse(JSON.stringify(state.store)),
          pureRotation: true,
          cases: output,
        };
      }
      for (let step = 0; step < 8; step++) {
        const { live, transform } = await probe((step + 1) * 0.01, true);
        const surfaceTriangles = new Map(
          live.surfaceTriangles.map((t) => [
            t.object + ':' + t.face,
            t.vertices,
          ])
        );
        for (const run of runs) {
          // Offline routing uses identical initial records and raw geometry maps.
          // Larger/unbounded diagnostic limits do not alter renderer allocation.
          const scale = run.scale === 'unbounded' ? Infinity : run.scale;
          const layout = {
            ...live.layout,
            settings: {
              ...live.layout.settings,
              reprojectionCapacityScale: scale,
            },
          };
          const next = buildSnapshot(
            layout,
            run.records,
            live.geometrySources,
            transform,
            0,
            false,
            false,
            state.store.reprojection.pointAccuracy,
            undefined,
            0,
            0,
            run.records.length,
            (object, face) => surfaceTriangles.get(object + ':' + face),
            run.snapshot
          );
          run.records = next.records;
          run.snapshot = next;
          run.frames.push({
            step: step + 1,
            retained: next.records.length,
            capacity: next.capacityDropped,
            separation: next.separationDropped,
            outside: next.outside,
            invalid: next.invalid,
          });
          if (run.scale === 1 && next.records.length !== live.records.length)
            throw Error('Replay differs from live strict-cap routing');
        }
      }
      return {
        gpu: renderer.debugGPU.info,
        initial: initial.records.length,
        angleRadians: 0.08,
        settings: JSON.parse(JSON.stringify(state.store)),
        runs: runs.map(({ scale, records, frames }) => ({
          scale,
          retained: records.length,
          frames,
          totals: frames.reduce(
            (sum, f) => {
              for (const key of [
                'capacity',
                'separation',
                'outside',
                'invalid',
              ])
                sum[key] += f[key];
              return sum;
            },
            { capacity: 0, separation: 0, outside: 0, invalid: 0 }
          ),
        })),
      };
    },
    { mode, diagnose: process.env.GRACE_DIAGNOSTICS === '1' }
  );
  await writeFile(
    `${directory}/results.json`,
    JSON.stringify(
      { date: new Date().toISOString(), ...result, errors },
      null,
      2
    )
  );
  if (errors.length) throw Error(errors.join('\n'));
  if (process.env.GRACE_DIAGNOSTICS === '1')
    console.log(`Zero-motion replay: ${result.retained}/${result.initial}`);
  else if (mode === 'angles') {
    console.log(
      `Initial ${result.initial}; pure rotation; identical initial records for each case`
    );
    for (const test of result.cases) {
      const two = test.runs.find((r) => r.scale === 2),
        free = test.runs.find((r) => r.scale === 'unbounded');
      console.log(
        `${test.angleDegrees.toFixed(4)} deg / ${test.steps} step(s): 2N ${((100 * two.retained) / result.initial).toFixed(2)}%; uncapped ${((100 * free.retained) / result.initial).toFixed(2)}%; uncapped peak ${free.peak}N`
      );
    }
  } else {
    console.log(
      `Initial ${result.initial} records, turn ${((result.angleRadians * 180) / Math.PI).toFixed(2)} degrees`
    );
    for (const run of result.runs)
      console.log(
        `${run.scale}N: ${run.retained} (${((100 * run.retained) / result.initial).toFixed(2)}%); ${JSON.stringify(run.totals)}`
      );
  }
} finally {
  await browser?.close();
  await server.close();
}
