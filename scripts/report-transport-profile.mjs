// Summarize the interactive preset harness, keeping cold, stationary and
// translating frames separate. Growth can require both history banks to rebind.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const directories = process.argv.slice(2);
if (!directories.length)
  throw Error('Specify profile directories containing results.json');
function median(xs) {
  const sorted = [...xs].sort((a, b) => a - b);
  return (
    (sorted[Math.floor((sorted.length - 1) / 2)] +
      sorted[Math.floor(sorted.length / 2)]) /
    2
  );
}
for (const dir of directories) {
  const { result, events, options, error } = JSON.parse(
    readFileSync(join(dir, 'results.json'), 'utf8')
  );
  if (!result?.passed)
    throw Error(error || 'Incomplete or failed profile in ' + dir);
  let previous,
    grew = false;
  const frames = events
    .filter((e) => e.type === 'frame')
    .map((e) => {
      const bytes = e.pages.reduce((total, p) => total + p.size, 0);
      const growth = previous !== undefined && bytes > previous;
      const nearGrowth = growth || grew;
      previous = bytes;
      grew = growth;
      return { ...e, growth, nearGrowth };
    });
  const rows = [];
  for (const phase of ['warmup', 'stationary', 'moving']) {
    const group = frames.filter((e) => e.phase === phase);
    if (!group.length) continue;
    const row = {
      phase,
      frames: group.length,
      growthFrames: group.filter((e) => e.growth).length,
      medianWallMs: median(group.map((e) => e.wallMs)),
      meanWallMs: group.reduce((t, e) => t + e.wallMs, 0) / group.length,
      worstWallMs: Math.max(...group.map((e) => e.wallMs)),
    };
    if (options.autoBudget || group.some((e) => e.budget)) {
      if (
        !group.every(
          (e) => e.budget?.gpu && e.budget.frame === e.totalFrame + 1
        )
      )
        throw Error('Missing or misaligned GPU budget feedback in ' + dir);
      row.meanPanelMs = Object.fromEntries(
        Object.keys(group[0].budget.times).map((key) => [
          key,
          group.reduce((sum, e) => sum + e.budget.times[key], 0) / group.length,
        ])
      );
      row.zeroJobFrames = group.filter((e) => !e.budget.work.jobs).length;
      row.rebinds = group
        .filter((e) => e.nearGrowth && e.cpu)
        .map((e) => {
          const span = (name) => e.cpu.spans.find((s) => s.name === name);
          const linker = span('shader.link');
          return {
            frame: e.totalFrame,
            growth: e.growth,
            gapMs: e.wallMs - e.budget.ms,
            rayPrepareMs: span('rays.prepare')?.wallMs ?? 0,
            ...(options.linkCacheControl !== undefined
              ? {
                  linkMs: linker?.wallMs ?? 0,
                  links: linker?.calls ?? 0,
                  requests: e.cpu.counters['shader.requests'] ?? 0,
                  missesAt96: e.cpu.counters['shader.missesAt96'] ?? 0,
                }
              : {}),
          };
        });
      const reused = group.filter(
        (e) =>
          e.budget.work.reusedPresentation ||
          e.stages?.['compute:rescueKeepVisibility']
      );
      row.reusedFrames = reused.length;
      if (reused.length) {
        if (
          phase === 'moving' ||
          reused.some((e) => e.budget.work.jobs || e.budget.work.connections)
        )
          throw Error('Unexpected presentation reuse in ' + dir);
        // The panel includes the texture copy, which has no compute timestamp.
        const cost = (group) =>
          group.reduce(
            (sum, e) =>
              sum + e.budget.times.presentation + e.budget.times.composition,
            0
          ) / group.length;
        row.reusedPresentationMs = cost(reused);
        const full = group.filter((e) => !reused.includes(e));
        if (full.length) row.fullPresentationMs = cost(full);
      }
      if (phase === 'stationary') {
        // Upper bound only. Even a frame without jobs can have graph edits,
        // fresh-only pixels from the prior batch or stochastic presentation.
        const quiet = (e) => {
          const { jobs, patches, connections } = e.budget.work;
          return jobs === 0 && patches === 0 && connections === 0;
        };
        const repeated = group.filter(
          (e, i) => i > 0 && quiet(e) && quiet(group[i - 1])
        );
        row.consecutiveQuietFrames = repeated.length;
        row.quietPresentationMsPerFrame =
          repeated.reduce(
            (sum, { budget: { times } }) =>
              sum + times.presentation + times.composition,
            0
          ) / group.length;
      }
      row.totalJobs = group.reduce((sum, e) => sum + e.budget.work.jobs, 0);
      row.pointsAtEnd = group.at(-1).budget.points;
      if (['sweep', 'spatial'].includes(options.gatherTrial)) {
        const trials = new Map();
        for (const frame of group) {
          const stages = frame.stages;
          if (!stages || frame.budget.work.reusedPresentation) continue;
          const filter = Object.keys(stages).find((k) =>
            k.startsWith('compute:rescueFilterPixel x')
          );
          const checked = stages['compute:rescueGatherChecked'];
          const gather = stages['compute:rescueGatherVisible'];
          const original = stages['compute:rescueGatherPixel'];
          if (
            !!filter !== !!gather ||
            [checked, gather, original].filter(Boolean).length !== 1
          )
            throw Error('Missing or mixed gather stages in ' + dir);
          const tiled = stages['compute:rescueIndexTile'];
          const index =
            (tiled ?? stages['compute:rescueIndexPixels'])?.gpuMs ?? 0;
          const name =
            (tiled ? 'tiled-' : '') +
            (filter ? filter.split(':')[1] : checked ? 'checked' : 'original');
          const visibility = filter ? stages[filter].gpuMs : 0;
          const accumulation = (gather ?? checked ?? original).gpuMs;
          if (!trials.has(name)) trials.set(name, []);
          trials.get(name).push({
            visibility,
            accumulation,
            index,
            total:
              visibility +
              accumulation +
              (options.gatherTrial === 'spatial' ? index : 0),
            presentation: frame.budget.times.presentation,
            points: frame.budget.points,
          });
        }
        row.gatherComparison = Object.fromEntries(
          Array.from(trials, ([name, set]) => {
            const sorted = set.map((s) => s.total).sort((a, b) => a - b);
            return [
              name,
              {
                frames: set.length,
                medianPoints: median(set.map((s) => s.points)),
                medianFilterMs: median(set.map((s) => s.visibility)),
                medianGatherMs: median(set.map((s) => s.accumulation)),
                medianTotalMs: median(sorted),
                p95TotalMs: sorted[Math.ceil(0.95 * set.length) - 1],
                medianPresentationMs: median(set.map((s) => s.presentation)),
                medianIndexMs: median(set.map((s) => s.index)),
              },
            ];
          })
        );
      }
      if (options.mirrorTrial && options.mirrorTrial !== 'auto') {
        const trials = new Map();
        for (const frame of group) {
          if (!frame.stages || frame.budget.work.reusedPresentation) continue;
          const passes = Object.entries(frame.stages);
          const mirror = passes.filter(([k]) =>
            k.startsWith('compute:rayComposeMirror')
          );
          const fresh = passes.filter(([k]) =>
            k.startsWith('compute:rayComposeFresh')
          );
          if (!mirror.length && !fresh.length) continue;
          if (
            mirror.length !== 1 ||
            fresh.length !== 1 ||
            mirror[0][0].endsWith('Queue') !== fresh[0][0].endsWith('Queue')
          )
            throw Error('Missing or mixed mirror stages in ' + dir);
          const [name, pass] = mirror[0];
          if (!trials.has(name)) trials.set(name, []);
          trials.get(name).push({
            mirror: pass.gpuMs,
            fresh: fresh[0][1].gpuMs,
            composition: frame.budget.times.composition,
            points: frame.budget.points,
          });
        }
        row.mirrorComparison = Object.fromEntries(
          Array.from(trials, ([name, values]) => {
            const times = values
              .map((x) => x.composition)
              .sort((a, b) => a - b);
            return [
              name,
              {
                frames: values.length,
                medianPoints: median(values.map((x) => x.points)),
                medianMirrorMs: median(values.map((x) => x.mirror)),
                medianFreshMs: median(values.map((x) => x.fresh)),
                medianCompositionMs: median(times),
                p95CompositionMs: times[Math.ceil(0.95 * times.length) - 1],
              },
            ];
          })
        );
      }
      if (options.composeSweep) {
        const trials = new Map();
        for (const frame of group) {
          if (!frame.stages || frame.budget.work.reusedPresentation) continue;
          const passes = Object.entries(frame.stages).filter(([k]) =>
            k.startsWith('compute:rayComposeFresh')
          );
          if (passes.length !== 1)
            throw Error('Missing or mixed composition stages in ' + dir);
          const [name, pass] = passes[0];
          if (!trials.has(name)) trials.set(name, []);
          trials.get(name).push({
            ms: pass.gpuMs,
            total: frame.budget.times.composition,
            points: frame.budget.points,
          });
        }
        row.composeComparison = Object.fromEntries(
          Array.from(trials, ([name, values]) => {
            const sorted = values.map((x) => x.ms).sort((a, b) => a - b);
            return [
              name,
              {
                frames: values.length,
                medianPoints: median(values.map((x) => x.points)),
                medianMs: median(sorted),
                p95Ms: sorted[Math.ceil(0.95 * sorted.length) - 1],
                medianCompositionMs: median(values.map((x) => x.total)),
              },
            ];
          })
        );
      }
      if (options.jobSweep) {
        const batches = new Map();
        for (const e of group) {
          const count = e.budget.work.jobs;
          if (!count || count > 2048 || !e.stages) continue;
          const traces = Object.entries(e.stages).filter(([name]) =>
            name.startsWith('compute:jobRun x')
          );
          if (traces.length !== 1) throw Error('Missing job trial in ' + dir);
          const [name, trace] = traces[0];
          const spread = Number(name.split(' x')[1]);
          const key = count + '/' + spread;
          if (!batches.has(key))
            batches.set(key, { count, spread, traces: [], totals: [] });
          batches.get(key).traces.push(trace.gpuMs);
          batches.get(key).totals.push(e.budget.times.jobs);
        }
        row.jobComparison = Array.from(
          batches.values(),
          ({ count, spread, traces, totals }) => ({
            jobs: count,
            jobsPerGroup: 64 / spread,
            frames: traces.length,
            medianTraceMs: median(traces),
            medianJobsMs: median(totals),
            maxJobsMs: Math.max(...totals),
          })
        );
      }
      // Attribute the whole interval including worklist clears and copies.
      // Match the rate because the controller may change it after any frame.
      if (['alternate', 'sweep'].includes(options.compactProbes)) {
        const direct = 'compute:Image residuals';
        const select = 'compute:Select image probes';
        const trace = 'compute:Trace image probes';
        const samples = new Map();
        for (const e of group) {
          if (!e.budget.work.image || !e.stages) continue;
          const compact = !!e.stages[select];
          const traces = Object.keys(e.stages).filter((k) =>
            k.startsWith(trace)
          );
          if (
            traces.length !== Number(compact) ||
            !!e.stages[direct] === compact
          )
            throw Error('Missing or mixed probe dispatches in ' + dir);
          const rate = e.budget.work.image;
          if (!samples.has(rate)) samples.set(rate, {});
          const variant = compact
            ? traces[0].replace(trace, 'compact').replace(' ', '')
            : 'direct';
          (samples.get(rate)[variant] ??= []).push(e);
        }
        const summary = (frames) => {
          if (!frames.length) return null;
          const ms = frames
            .map((e) => e.budget.times.image)
            .sort((a, b) => a - b);
          return {
            frames: ms.length,
            medianMs: median(ms),
            p95Ms: ms[Math.ceil(ms.length * 0.95) - 1],
            meanMs: ms.reduce((a, b) => a + b, 0) / ms.length,
          };
        };
        row.imageProbeComparison = Array.from(samples, ([rate, sets]) => ({
          rate,
          ...Object.fromEntries(
            Object.entries(sets).map(([k, frames]) => [k, summary(frames)])
          ),
        }));
      }
    }
    if (group.every((e) => e.gpuMs > 0)) {
      row.meanPassMs = group.reduce((t, e) => t + e.gpuMs, 0) / group.length;
      const totals = new Map();
      for (const frame of group)
        for (const [name, stage] of Object.entries(frame.stages))
          totals.set(name, (totals.get(name) ?? 0) + stage.gpuMs);
      row.stagesMs = Object.fromEntries(
        [...totals]
          .sort((a, b) => b[1] - a[1])
          .map(([k, total]) => [k, total / group.length])
      );
      // Keep the amortized cost above. A conditional pass can be expensive
      // when dispatched even if the controller rarely schedules it.
      row.activeStageMs = Object.fromEntries(
        Object.keys(row.stagesMs).map((name) => {
          const active = group.filter((e) => e.stages[name]);
          const cost = (e) => e.stages[name].gpuMs;
          const sorted = active.sort((a, b) => cost(a) - cost(b));
          const worst = sorted.at(-1);
          return [
            name,
            {
              frames: sorted.length,
              median: median(sorted.map(cost)),
              p95: cost(sorted[Math.ceil(sorted.length * 0.95) - 1]),
              max: cost(worst),
              maxAtFrame: worst.totalFrame,
              passesAtMax: worst.stages[name].passes,
              jobsAtMax: worst.budget?.work.jobs,
              nearGrowthAtMax: worst.nearGrowth,
            },
          ];
        })
      );
      for (const near of [true, false]) {
        // Includes CPU work, transfers, queue gaps and any unmeasured work.
        const gaps = group
          .filter((e) => e.nearGrowth === near)
          .map((e) => e.wallMs - e.gpuMs);
        if (gaps.length)
          row[near ? 'growthOrNextGapMs' : 'otherGapMs'] = median(gaps);
      }
    }
    rows.push(row);
  }
  const patches = events.filter((e) => e.type === 'patches');
  const throughput = events
    .filter((e) => e.type === 'throughput')
    .map(({ completions, budgetSamples = [], ...entry }) => {
      const summary = { ...entry };
      if (budgetSamples.length) {
        const average = (values) =>
          values.reduce((s, x) => s + x, 0) / values.length;
        const percentile95 = (values) =>
          values.sort((a, b) => a - b)[Math.ceil(0.95 * values.length) - 1];
        const tracing = budgetSamples.filter((b) => b.jobs > 0);
        const idle = budgetSamples.filter((b) => !b.jobs);
        summary.feedback = {
          samples: budgetSamples.length,
          missing: summary.frames - budgetSamples.length,
          meanGpuMs: average(budgetSamples.map((b) => b.ms)),
          p95GpuMs: percentile95(budgetSamples.map((b) => b.ms)),
          medianWithJobsMs: tracing.length
            ? median(tracing.map((b) => b.ms))
            : null,
          medianWithoutJobsMs: idle.length
            ? median(idle.map((b) => b.ms))
            : null,
          medianPoints: median(budgetSamples.map((b) => b.points)),
          p95PanelMs: Object.fromEntries(
            Object.keys(budgetSamples[0].times).map((k) => [
              k,
              percentile95(budgetSamples.map((b) => b.times[k])),
            ])
          ),
          meanPanelMs: Object.fromEntries(
            Object.keys(budgetSamples[0].times).map((k) => [
              k,
              average(budgetSamples.map((b) => b.times[k])),
            ])
          ),
        };
      }
      // Each burst starts at the preceding census, including when the
      // translation reverses immediately after stationary throughput.
      const index = patches.findIndex(
        (e) => e.phase === 'throughput-' + summary.phase
      );
      if (index <= 0) return summary;
      const before = patches[index - 1];
      const after = patches[index];
      const netEvidence = after.evidence - before.evidence;
      return {
        ...summary,
        netLive: after.live - before.live,
        netRefined: after.refined - before.refined,
        netEvidence,
        netEvidencePerSecond: (netEvidence * 1000) / summary.elapsedMs,
        netEvidencePerJob: summary.scheduledJobs
          ? netEvidence / summary.scheduledJobs
          : null,
      };
    });
  console.log(
    JSON.stringify(
      {
        dir,
        options,
        peakMiB: result.peakBytes / 1048576,
        rows,
        patches,
        quality: events
          .filter((e) => e.type === 'quality')
          .map((e) => {
            const r = e.raster;
            if (!r) return e;
            const ratio = (a, b) => (b ? a / b : null);
            return {
              ...e,
              emptyFractions: {
                surface: ratio(r.emptyHits, r.hits),
                edge: ratio(r.emptyEdges, r.edges),
                interior: ratio(r.emptyHits - r.emptyEdges, r.hits - r.edges),
                sky: ratio(r.emptySky, r.misses),
              },
            };
          }),
        throughput,
      },
      null,
      2
    )
  );
}
