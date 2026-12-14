import { readFileSync } from 'node:fs';
import { deepStrictEqual as equal, ok } from 'node:assert';

const median = (a) => {
  const sorted = [...a].sort((a, b) => a - b);
  return (sorted[(a.length >> 1) - 1] + sorted[a.length >> 1]) / 2;
};
const scenes = process.argv.slice(2);
const cube = scenes[0] === '--cube';
if (cube) scenes.shift();
console.log(
  cube
    ? 'scene,triangles,method,side,buckets,n,medianMs,p95Ms,depthMs,mipMs,fillMs,peakAllocations,capacity'
    : 'scene,triangles,method,projections,tile,n,medianMs,p95Ms,collectMs,resolveMs,depthMs,mipMs,fillMs,peakAllocations,capacity,coldTruncated,peakMovingTruncated'
);
for (const scene of scenes) {
  function read(name) {
    try {
      return JSON.parse(
        readFileSync('.cache/dirt/' + scene + '/' + name + '.json', 'utf8')
      );
    } catch (e) {
      if (e.code !== 'ENOENT') throw e;
    }
  }
  const stack = read('stack');
  function row(method, dimension, subdivision, run, ...metrics) {
    const ms = run.samples.map((s) => s.ms).sort((a, b) => a - b);
    equal(
      run.samples.map((s) => s.step),
      Array.from({ length: 24 }, (_, i) => (i % 8) + 1)
    );
    ok(ms.every((t) => Number.isFinite(t) && t > 0));
    console.log(
      [
        scene,
        stack.triangles,
        method,
        dimension,
        subdivision,
        ms.length,
        median(ms),
        ms[Math.ceil(ms.length * 0.95) - 1],
        ...metrics,
      ]
        .map((v) => (typeof v === 'number' ? +v.toFixed(6) : v))
        .join(',')
    );
  }
  if (!cube)
    for (const method of ['stack', 'expanded', 'textured']) {
      const data = read(method);
      if (!data) continue;
      for (const key of ['triangles', 'views', 'poses'])
        equal(data[key], stack[key]);
      for (const run of data.runs) {
        const pass = (key) =>
          median(run.samples.map((s) => s.passes[key].gpuMs));
        row(
          method,
          run.projections,
          '',
          run,
          pass('render:Geometry fragment collection'),
          pass('compute:Geometry stack resolve'),
          '',
          '',
          '',
          '',
          '',
          run.validation[0].truncated,
          Math.max(...run.validation.slice(1).map((v) => v.truncated))
        );
      }
    }
  const layouts = cube
    ? [256, 512].flatMap((side) =>
        [8, 12, 16].map((buckets) => ({ side, buckets, tile: 1 }))
      )
    : [1, 2, 4, 8].map((tile) => ({ side: null, buckets: 8, tile }));
  const occupancy = new Map();
  for (const { side, buckets, tile } of layouts) {
    const suffix = cube ? 'cube' + side + '-b' + buckets : tile;
    const original = read('dirt-' + suffix),
      reuse = read('reuse-' + suffix);
    if (cube) {
      ok(original, 'Missing DIRT control for ' + suffix);
      if (occupancy.has(side)) equal(original.occupied, occupancy.get(side));
      else occupancy.set(side, original.occupied);
    }
    if (original && reuse) {
      equal(original.occupied, reuse.occupied);
      equal(
        original.samples.map((s) => s.issued),
        reuse.samples.map((s) => s.issued)
      );
    }
    for (const [method, run] of [
      ['dirt', original],
      ['reuse', reuse],
    ]) {
      if (!run) continue;
      const peak = Math.max(...run.samples.map((s) => s.issued));
      ok(
        peak < run.capacity &&
          run.tile === tile &&
          (run.cube ?? null) === side &&
          run.buckets === buckets &&
          run.levels === 4
      );
      row(
        method,
        cube ? side : 6,
        cube ? buckets : tile,
        run,
        ...(cube ? [] : ['', '']),
        ...['depth', 'mip', 'fill'].map((k) =>
          median(run.samples.map((s) => s[k]))
        ),
        peak,
        run.capacity,
        ...(cube ? [] : ['', ''])
      );
    }
  }
}
