import { readFileSync, writeFileSync } from 'node:fs';
const dest = 'docs/stack-lab/visibility-checks/';
function frames(run, n) {
  const { results, errors } = JSON.parse(
    readFileSync('.cache/' + run + '/results.json')
  );
  if (errors.length || results[0].frames.length !== n)
    throw Error('Incomplete ' + run);
  return results[0].frames;
}
function output(name, rows) {
  const data = [Object.keys(rows[0]), ...rows.map(Object.values)];
  writeFileSync(
    dest + name + '.csv',
    data.map((row) => row.join(',')).join('\n') + '\n'
  );
}
const time = (r, id) => r.stages['compute:' + id].gpuMs;
const avg = (rows, k) => rows.reduce((s, r) => s + r[k], 0) / rows.length;
const sum = (rows, k) => rows.reduce((s, r) => s + r[k], 0);
const round = (n) => Number(n.toFixed(3));
const rows = [];
for (const r of frames('fallback-emerald-day', 9)) {
  for (const [id, stats] of Object.entries(r.stats)) {
    if (stats.errors || stats.oracleErrors || !stats.casts)
      throw Error('Invalid fallback replay');
    rows.push({
      frame: r.f,
      kind: r.kind,
      method: { 0: 'all', 3: 'clearance', 4: 'tile' }[id],
      queries: r.n,
      fallback: stats.fallback,
      casts: stats.casts,
      nodes: stats.nodes,
      triangles: stats.triangles,
      packedMax32: stats.waveMax,
      originalMax32: stats.fullMax,
      oracle: time(r, 'vrOracle'),
      indexed: time(r, 'fallback' + id),
      direct: time(r, 'direct' + id),
      masked: time(r, 'masked' + id),
      group: time(r, 'group' + id),
      filter: time(r, 'filter' + id),
      groupFilter: time(r, 'pack' + id),
      errors: stats.errors,
    });
  }
}
output('fallback', rows);
for (const method of ['all', 'clearance', 'tile']) {
  const relevant = rows.filter(
    (r) => r.kind === 'translate' && r.method === method
  );
  console.log(
    method,
    Object.fromEntries(
      Object.keys(rows[0])
        .slice(3)
        .map((k) => [k, round(avg(relevant, k))])
    )
  );
}
const parity = frames('coverage-reuse', 32).map((r) => {
  const m = r.matrices.Production;
  const t = (k) => time(r, k);
  const errors = m.reduce((s, n, i) => s + (i % 10 ? n : 0), 0);
  if (errors) throw Error('Coverage disagreement at ' + r.f);
  return {
    frame: r.f,
    counter: r.frame,
    kind:
      r.f < 8
        ? 'still'
        : r.f < 16
          ? 'rotate'
          : r.f === 16 || r.f === 20
            ? 'zoom'
            : r.f < 24
              ? 'stillZoom'
              : 'translate',
    queries: m.reduce((x, y) => x + y),
    fallback: r.queues.Production,
    errors,
    controlPack: t('covControlPack'),
    controlTrace: t('covControlTrace'),
    pack: t('rescueCompactCoverage'),
    trace: t('rescueTraceCoverage'),
    passes: r.stages['compute:rescueCompactCoverage'].passes,
    rmse: r.hdr?.Production?.rmse ?? '',
    holes: r.hdr?.Production?.holes ?? '',
    controlRMSE: r.hdr?.Restore?.rmse ?? '',
  };
});
output('integrated-reuse', parity);
console.log('Queries', sum(parity, 'queries'));
for (const name of ['still', 'rotate', 'zoom', 'stillZoom', 'translate']) {
  const values = parity.filter((r) => r.kind === name && r.passes === 1);
  console.log(
    name,
    values.length,
    sum(values, 'queries'),
    sum(values, 'fallback'),
    ...['controlPack', 'controlTrace', 'pack', 'trace'].map((k) =>
      round(avg(values, k))
    )
  );
}
