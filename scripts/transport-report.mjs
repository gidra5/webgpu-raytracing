// Summarize asynchronous budget samples. Use a frame's own stage timings
// rather than attributing them to the time the feedback reached the CPU.
import { readFileSync, writeFileSync } from 'node:fs';
const [directory, ...captures] = process.argv.slice(2);
const load = (id) =>
  JSON.parse(readFileSync(directory + '/' + id + '.json', 'utf8'));
const result = {};
const traces = [];
for (const id of captures) {
  const meta = load(id);
  if (!meta.feedback?.length)
    throw Error('No performance measurements for ' + id);
  for (const row of meta.feedback) {
    traces.push({
      capture: id,
      frame: row.captureFrame,
      serial: row.frame,
      gpuMs: row.ms,
      ...row.times,
      trackedMiB: row.bytes / 1048576,
      livePoints: row.points,
      capacity: row.capacity,
      pathLimit: row.paths,
      tracingJobs: row.work.jobs - row.work.connections,
      proposals: row.work.connections,
      patchRate: row.work.patches,
      imageRate: row.work.image,
      migrationPeriod: row.work.migrationPeriod,
      resets: row.resets,
      probeCount: row.error?.count,
      mse: row.error?.mse,
      beforeCorrection: row.error?.control,
      standardError: row.error?.standardError,
      referenceEnergy: row.error?.energy,
      meanAge: row.history?.age,
      newFraction: row.history?.newFraction,
      trial: row.work.trial?.task,
      reduced: row.work.trial?.reduced,
    });
  }
  const all = meta.feedback.filter((f) => f.captureFrame > 3);
  if (!all.length || !all.every((f) => f.gpu))
    throw Error('Expected timestamped GPU frames');
  const phases = meta.motion
    ? {
        early: all.filter((x) => x.captureFrame <= meta.frames * 0.25),
        moving: all.filter(
          (x) =>
            x.captureFrame > meta.frames * 0.25 + 1 &&
            x.captureFrame < meta.frames * 0.75
        ),
        recovery: all.filter((x) => x.captureFrame >= meta.frames * 0.75 + 2),
      }
    : { still: all };
  const data = {};
  for (const [label, rows] of Object.entries(phases)) {
    if (!rows.length) continue;
    const median = (f, q = 0.5) =>
      rows.map(f).sort((x, y) => x - y)[Math.floor(q * rows.length)];
    const mean = (f) => rows.reduce((s, x) => s + f(x), 0) / rows.length;
    const probes = rows.filter((x) => x.error);
    const estimated = (f) =>
      probes.length
        ? probes.reduce((s, x) => s + f(x), 0) / probes.length
        : undefined;
    const mse = estimated((x) => x.error.mse);
    data[label] = {
      frames: rows.length,
      gpu: median((x) => x.ms),
      mean: mean((x) => x.ms),
      worst: Math.max(...rows.map((x) => x.ms)),
      over33ms: rows.filter((x) => x.ms > 1000 / 30).length,
      p95: median((x) => x.ms, 0.95),
      total: rows.reduce((t, x) => t + x.ms, 0),
      stages: Object.fromEntries(
        Object.keys(rows[0].times).map((k) => [k, median((x) => x.times[k])])
      ),
      mib: Math.max(...rows.map((x) => x.bytes / 1048576)),
      resets: rows.at(-1).resets,
      samples: median((x) => x.points),
      jobs: mean((x) => x.work.jobs),
      connections: mean((x) => x.work.connections),
      period: median((x) => x.work.migrationPeriod),
      measuredFrames: probes.length,
      meanProbeCost: mean((x) => x.times.quality),
      mse,
      control: estimated((x) => x.error.control),
      energy: estimated((x) => x.error.energy),
      probeSE: probes.length
        ? Math.sqrt(
            estimated((x) => x.error.standardError ** 2) / probes.length
          )
        : undefined,
    };
  }
  result[id] = {
    width: meta.width,
    height: meta.height,
    scene: meta.scene,
    finalConnections: meta.connections,
    phases: data,
  };
}
if (process.env.TRACE && traces.length) {
  const fields = Object.keys(traces[0]);
  writeFileSync(
    process.env.TRACE,
    [
      fields.join(','),
      ...traces.map((row) =>
        fields
          .map((key) =>
            typeof row[key] === 'number'
              ? Number(row[key].toPrecision(7))
              : row[key]
          )
          .join(',')
      ),
    ].join('\n') + '\n'
  );
}
console.log(
  JSON.stringify(
    result,
    (k, v) => (typeof v === 'number' ? Number(v.toPrecision(6)) : v),
    2
  )
);
