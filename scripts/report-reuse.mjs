import { readFileSync, writeFileSync } from 'node:fs';
const modes = [
  'stationary',
  'frontRotation',
  'allRotation',
  'clearance',
  'tiles',
  'combined',
  'bounds',
  'depthBounds',
  'newOnly',
  'blind',
  'idOnly',
  'nearCube',
];
const avg = (a, k) => a.reduce((n, r) => n + r[k], 0) / a.length;
const sum = (a, k) => a.reduce((n, r) => n + r[k], 0);
const report = [];
for (const scene of process.argv.includes('--small')
  ? ['reference']
  : ['reference', 'emerald-day']) {
  const dir = '.cache/reuse-' + scene;
  const {
    results: [{ frames }],
    errors,
  } = JSON.parse(readFileSync(dir + '/results.json'));
  if (errors.length || frames.length !== 45)
    throw Error('Incomplete run for ' + scene);
  const ms = (f, name) => {
    let n = f.stages['compute:' + name]?.gpuMs;
    if (n === undefined) throw Error('Missing ' + name);
    return n;
  };
  const rows = [];
  for (const f of frames) {
    for (const [id, s] of Object.entries(f.stats)) {
      const mode = +id,
        queries = f.n - s.outside;
      if (
        s.traceErrors ||
        s.oracleErrors ||
        queries !== s.fallback + s.reused.reduce((a, b) => a + b)
      )
        throw Error(
          'Oracle mismatch ' + JSON.stringify({ scene, f: f.f, id, s })
        );
      const tiles = [4, 5].includes(mode) ? ms(f, 'vrBuild') : 0;
      const clearance = [3, 5].includes(mode)
        ? ms(frames[f.f - 1], 'vrClearance')
        : 0;
      const setup = ms(f, 'vrSetup'),
        save = ms(f, 'vrSave'),
        filter = ms(f, 'filter' + id),
        trace = ms(f, 'fallback' + id);
      rows.push({
        scene,
        f: f.f,
        kind: f.kind,
        rule: modes[mode],
        queries,
        front: s.reused[0],
        deeper: s.reused.slice(1, 8).reduce((a, b) => a + b),
        hidden: s.reused[8],
        fallback: s.fallback,
        errors: s.errors,
        fp: s.fp,
        fn: s.fn,
        oracle: ms(f, 'vrOracle'),
        setup,
        tiles,
        clearance,
        save,
        filter,
        trace,
        total: setup + tiles + clearance + save + filter + trace,
      });
    }
  }
  function csv(a) {
    return (
      [
        Object.keys(a[0]).join(','),
        ...a.map((r) => Object.values(r).join(',')),
      ].join('\n') + '\n'
    );
  }
  writeFileSync(dir + '/detail.csv', csv(rows));
  for (const key of new Set(rows.map((r) => r.kind + '/' + r.rule))) {
    const [kind, rule] = key.split('/'),
      a = rows.filter((r) => r.kind === kind && r.rule === rule);
    const q = sum(a, 'queries'),
      reusePct = 100 * (1 - sum(a, 'fallback') / q);
    const result = {
      scene,
      kind,
      rule,
      frames: a.length,
      queries: q,
      reusePct: +reusePct.toFixed(3),
      errors: sum(a, 'errors'),
      fp: sum(a, 'fp'),
      fn: sum(a, 'fn'),
    };
    for (const k of [
      'oracle',
      'setup',
      'tiles',
      'clearance',
      'save',
      'filter',
      'trace',
      'total',
    ])
      result[k] = +avg(a, k).toFixed(4);
    report.push(result);
    console.log(
      scene,
      kind,
      rule,
      result.reusePct,
      result.errors,
      result.oracle,
      result.total
    );
  }
  writeFileSync(
    dir + '/summary.csv',
    csv(report.filter((r) => r.scene === scene))
  );
}
