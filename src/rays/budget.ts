import { ReturnMeter, type Trial, type ErrorEstimate } from './onlineError';
// Inputs to the controller are completed frames. Keep the decision with its
// feedback slot so a late readback never trains against a newer allocation.
export const stages = [
  'updates',
  'geometry',
  'migration',
  'jobs',
  'patches',
  'propagation',
  'presentation',
  'composition',
  'reconstruction',
  'image',
  'quality',
  'effects',
] as const;
export type Stage = (typeof stages)[number];
export type Times = Record<Stage, number>;
export const zeroTimes = (): Times =>
  Object.fromEntries(stages.map((s) => [s, 0])) as Times;
export type Rates = {
  jobs: number;
  patches: number;
  image: number;
  propagation: number;
};
export type Work = Rates & {
  connections: number;
  migrationPeriod?: number;
  trial?: Trial;
  measure?: boolean;
  reusedPresentation?: boolean;
};
export interface Quality {
  bias: number;
  noise: number;
  observations: number;
  // Average relative standard error of the accumulated control correction.
  uncertainty?: number;
}
export interface BudgetReport {
  frame: number;
  times: Times;
  ms: number;
  gpu: boolean;
  fixed: number;
  bytes: number;
  points: number;
  capacity: number;
  pointLimit: number;
  paths: number;
  growthPaused: boolean;
  work: Work;
  graph: Quality;
  image: Quality;
  error?: ErrorEstimate;
  lastProbe?: { frame: number; value: ErrorEstimate };
  history?: { reuse: number; age: number; newFraction: number; count: number };
  returns?: Partial<Record<keyof Rates, ReturnType<ReturnMeter['result']>>>;
  limited: boolean;
  resets: number;
}
export type Demand = {
  jobs: number;
  connectionPercent: number;
  paths: number;
  patches: number;
  image: number;
};
export const MiB = 1048576;

// Preserve owners on ordinary growth. Include marks, free handles, optional
// per-point destination metadata and the separately allocated residual record.
export function poolBudget(
  memory: number,
  used: number,
  capacity: number,
  words: number,
  graph: boolean,
  metadata: boolean,
  extraFixed: number
) {
  const stride = 4 * (words + 2 + Number(metadata) * 2) + (graph ? 64 : 0);
  const headroom = memory - used - extraFixed;
  const limit = Math.max(
    4096,
    capacity +
      Math.floor((headroom - Math.min(32 * MiB, memory * 0.02)) / stride)
  );
  return {
    limit,
    shrink: headroom < 0 && limit < capacity * 0.97 && capacity > 4096,
  };
}
// Use coarse tiers and hysteresis. A change of tier rebuilds the connection
// table, so small fluctuations in free space should not change the tier.
export function pathTier(
  maximum: number,
  current: number,
  available: number,
  size: (n: number) => number
) {
  const minimum = Math.min(32, maximum);
  let n = Math.min(current, maximum);
  if (n < minimum) n = maximum;
  if (size(n) > available) {
    while (n > minimum && size(n) > available)
      n = Math.max(minimum, Math.floor(n / 2));
  } else if (n < maximum && size(maximum) * 1.25 <= available) n = maximum;
  return n;
}
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
const tasks = ['jobs', 'patches', 'image', 'propagation'] as const;
export function qualityWeights(
  graph: Quality,
  image: Quality,
  life: number
): Rates {
  // Persistent image error suggests improving the control. Scatter around a
  // small mean favors direct image samples. Short reuse lifetimes discount
  // the future value of connections and graph probes.
  const durable = 0.4 + 0.6 * life;
  // For equal one-trial variance, additional rays are most useful in the
  // less converged population. Keep a floor for rare paths and moving views.
  const urgency = (q: Quality) =>
    q.observations < 8 || q.uncertainty === undefined
      ? 1
      : 0.5 + (1.5 * q.uncertainty) / (0.1 + q.uncertainty);
  return {
    jobs: 1 + durable * (image.bias + 0.5 * graph.bias),
    patches: durable * (0.6 + graph.bias + graph.noise * 0.5) * urgency(graph),
    image: (0.8 + image.noise + image.bias * (1 - life)) * urgency(image),
    propagation: durable * (0.5 + graph.bias * 0.6),
  };
}
export class FrameBudget {
  private demand: Demand = {
    jobs: 0,
    paths: 0,
    connectionPercent: 0,
    patches: 0,
    image: 0,
  };
  private key = '';
  private fraction: Rates = { jobs: 1, patches: 1, image: 1, propagation: 1 };
  private costs: Rates = { jobs: 0, patches: 0, image: 0, propagation: 0 };
  private meters = [
    new Map<keyof Rates, ReturnMeter>(),
    new Map<keyof Rates, ReturnMeter>(),
  ];
  private lastMode = -1;
  private previousError: number | undefined;
  private explore = false;
  private probeCost = 0;
  private probePeriod = 2;
  private probePhase = 0;
  private ticks = 0;
  private random = 0x37caa137;
  private duty = 0;
  private accumulatedJobs = 0;
  private batchFloor = 0;
  private imageFloor = 0;
  private batchSize = 4096;
  private slowBatches = 0;
  private fastBatches = 0;
  private life = 1;
  private fixed = [-1, -1];
  private maintenance = 0;
  private period = 1;
  private slowMoves = 0;
  private fastMoves = 0;
  private held = false;
  get growthPaused() {
    return this.held;
  }
  private serial = 0;
  private version = 0;
  private target = 0;
  private memory = 0;
  get epoch() {
    return this.version;
  }
  configure(
    d: Demand,
    fps: number,
    memory: number,
    pixels: number,
    points: number
  ) {
    const key = JSON.stringify([d, fps, memory, pixels]);
    if (this.key === key) return;
    this.version++;
    this.key = key;
    this.target = 1000 / fps;
    this.memory = memory;
    this.demand = d;
    this.meters.forEach((m) => m.clear());
    this.lastMode = -1;
    this.previousError = undefined;
    this.explore = false;
    this.probeCost = this.probePhase = this.ticks = 0;
    this.probePeriod = 2;
    this.fixed = [-1, -1];
    this.maintenance = 0;
    this.period = 1;
    this.slowMoves = this.fastMoves = 0;
    this.held = false;
    this.duty = 0;
    this.accumulatedJobs = 0;
    this.batchFloor = 0;
    this.batchSize = 4096;
    this.slowBatches = this.fastBatches = 0;
    // Keep rare reciprocal weights bounded after a transient stall. Never
    // reserve more than 2048 image paths or the requested maximum.
    this.imageFloor = Math.min(d.image, 1 / 32, 2048 / Math.max(1, pixels));
    this.life = 1;
    this.costs = { jobs: 0, patches: 0, image: 0, propagation: 0 };
    // Keep a cold start on an unfamiliar device bounded even at 100% probes.
    this.fraction = {
      jobs: Math.min(1, 65536 / Math.max(1, d.jobs)),
      patches: Math.min(1, 8192 / Math.max(1, points * d.patches)),
      image: Math.min(1, 8192 / Math.max(1, pixels * d.image)),
      propagation: 1,
    };
  }
  plan(): Work {
    const d = this.demand;
    let jobs = Math.min(d.jobs, Math.ceil(d.jobs * this.fraction.jobs));
    // Even one active job triggers the full priority and admission passes.
    // Amortize that overhead under overload, keeping the original ceiling
    // and refreshing at least once every eight frames. Probes remain live.
    if (jobs > 0 && jobs < this.batchFloor) {
      this.accumulatedJobs += Math.max(jobs, this.batchFloor / 8);
      jobs = this.accumulatedJobs >= this.batchFloor ? this.batchFloor : 0;
      this.accumulatedJobs -= jobs;
    } else this.accumulatedJobs = 0;
    this.duty = Math.min(2, this.duty + this.fraction.propagation);
    const due = jobs > 0 && this.duty >= 1;
    if (due) this.duty--;
    const connections = due
      ? Math.min(d.paths, Math.floor((jobs * d.connectionPercent) / 100))
      : 0;
    const work: Work = {
      jobs,
      connections,
      migrationPeriod: this.period,
      propagation: this.fraction.propagation,
      patches: d.patches * this.fraction.patches,
      image: d.image * this.fraction.image,
    };
    // Pair adjacent measurements for the randomized contrasts. Decimate
    // only when reference paths themselves would dominate the budget.
    if (this.ticks++ >= 12) {
      work.measure = this.probePhase < 2;
      this.probePhase = (this.probePhase + 1) % this.probePeriod;
    }
    if (this.explore && work.measure !== false) {
      // Randomize before submission. For a graph experiment hold tracing
      // constant, and for a trace experiment hold the graph share in jobs.
      let r = this.random;
      r ^= r << 13;
      r ^= r >>> 17;
      r ^= r << 5;
      this.random = r >>> 0;
      const task = tasks[(r >>> 16) & 3];
      const reduced = (r & 1) !== 0;
      const available =
        task === 'propagation'
          ? connections > 0
          : task === 'jobs'
            ? jobs - connections > 4
            : work[task] > 0;
      if (available) {
        work.trial = { task, reduced };
        if (reduced) {
          if (task === 'propagation') {
            work.jobs -= connections;
            work.connections = 0;
          } else if (task === 'jobs')
            work.jobs -= Math.floor((jobs - connections) / 4);
          else work[task] *= 0.75;
        }
      }
    }
    work.image = Math.max(work.image, this.imageFloor);
    return work;
  }
  observe(
    epoch: number,
    frame: number,
    work: Work,
    times: Times,
    wallMs: number,
    moving: boolean,
    bytes: number,
    graph: Quality,
    image: Quality,
    error?: ErrorEstimate,
    reuse?: number
  ) {
    if (epoch !== this.version || frame <= this.serial) return;
    this.serial = frame;
    const ms = stages.reduce((a, s) => a + times[s], 0);
    const gpu = ms > 0;
    const elapsed = gpu ? ms : Math.max(0.01, wallMs);
    const m = Number(moving);
    const meters = this.meters[m];
    if (error && gpu) {
      const ms = Math.min(times.quality, this.target);
      this.probeCost = this.probeCost ? 0.8 * this.probeCost + 0.2 * ms : ms;
      // Limit the average probe budget to roughly 8%, with at least one
      // pair every twelve frames. The first twelve frames run at full rate.
      if (this.probePhase <= 2 || this.ticks <= 12)
        this.probePeriod = clamp(
          Math.ceil((2 * this.probeCost) / (0.08 * this.target)),
          2,
          12
        );
    }
    this.explore = !!error && gpu && elapsed > this.target * 0.85;
    if (
      error &&
      gpu &&
      this.lastMode === m &&
      this.previousError !== undefined &&
      work.trial
    ) {
      const { task, reduced } = work.trial;
      if (!meters.has(task)) meters.set(task, new ReturnMeter());
      meters
        .get(task)!
        .observe(reduced, error.mse - this.previousError, times[task]);
    }
    this.previousError = error?.mse;
    this.lastMode = m;
    const variable = tasks.reduce((a, s) => a + times[s], 0);
    // Timestamps include transient stalls. Report their full duration but
    // bound the leverage of a single outlier on future allocations.
    const fixed = Math.min(
      2 * this.target,
      Math.max(
        0,
        ms - variable - times.quality + (2 * this.probeCost) / this.probePeriod
      )
    );
    this.fixed[m] =
      this.fixed[m] < 0 ? fixed : this.fixed[m] * 0.7 + fixed * 0.3;
    this.life = 0.9 * this.life + 0.1 * (reuse ?? (moving ? 0.25 : 1));
    const pressure = clamp((bytes / this.memory - 0.9) * 10, 0, 1);
    const target = this.target * 0.94;
    if (gpu) {
      // Do not charge the drain to stationary performance. Require several
      // moving measurements at the current period before changing it again.
      if (pressure >= 0.8) {
        this.period = 1;
        this.slowMoves = this.fastMoves = 0;
      } else if (moving && work.migrationPeriod === this.period) {
        this.slowMoves =
          elapsed > this.target && times.migration > 0.25 * target
            ? this.slowMoves + 1
            : 0;
        this.fastMoves =
          elapsed < target * 0.85 || times.migration < 0.09 * target
            ? this.fastMoves + 1
            : 0;
        if (this.slowMoves >= 4 || this.fastMoves >= 8) {
          this.period = clamp(
            this.period * (this.slowMoves >= 4 ? 2 : 0.5),
            1,
            4
          );
          this.slowMoves = this.fastMoves = 0;
        }
      }
      // A copied image buys tracing time but says nothing about the cost
      // of visiting the pool on the next full gather or camera move.
      if (!work.reusedPresentation) {
        this.maintenance =
          0.8 * this.maintenance +
          0.2 * (times.migration + times.presentation + times.composition);
        if (this.maintenance > 0.6 * target) this.held = true;
        else if (this.maintenance < 0.4 * target) this.held = false;
      }
    }
    if (!gpu) {
      const ratio = clamp(target / elapsed, 0.5, 1.2);
      for (const k of tasks)
        this.fraction[k] = clamp(this.fraction[k] * Math.sqrt(ratio), 0.001, 1);
    } else {
      const d = this.demand;
      // Count active observations only. A single slow priority reduction
      // otherwise halves the trace batch long after the stall has passed.
      if (work.jobs > 0) {
        this.slowBatches =
          work.jobs <= this.batchSize && times.jobs > target
            ? this.slowBatches + 1
            : 0;
        this.fastBatches =
          work.jobs === this.batchSize && times.jobs < 0.8 * target
            ? this.fastBatches + 1
            : 0;
      }
      if (
        work.jobs > 0 &&
        work.jobs <= 4096 &&
        times.jobs > target * 0.2 &&
        elapsed > target
      ) {
        // Small batches still pay for the full priority, admission and trace
        // setup. Thin them in time before shrinking below 1,024 jobs, unless
        // the jobs stage alone exceeds the entire frame budget.
        const shrink =
          this.batchSize <= 1024
            ? this.slowBatches >= 2
            : times.jobs > 0.8 * target;
        const grow =
          this.batchSize < 1024
            ? this.fastBatches >= 4
            : times.jobs < 0.35 * target;
        if (shrink && work.jobs <= this.batchSize) {
          this.batchSize = Math.max(256, this.batchSize / 2);
          this.slowBatches = this.fastBatches = 0;
        } else if (grow && work.jobs === this.batchSize) {
          this.batchSize = Math.min(4096, this.batchSize * 2);
          this.slowBatches = this.fastBatches = 0;
        }
        this.batchFloor = Math.min(d.jobs, this.batchSize);
      } else if (work.jobs > 0 && times.jobs < target * 0.08)
        this.batchFloor = 0;
      const actual = {
        jobs: work.jobs / Math.max(1, d.jobs),
        patches: d.patches ? work.patches / d.patches : 0,
        image: d.image ? work.image / d.image : 0,
        propagation: Number(work.connections > 0),
      };
      const weight = qualityWeights(graph, image, this.life);
      // Keep the prior allocation for noisy or unmeasurable contrasts.
      // Damp instead of starving a task whose immediate return is negative.
      for (const task of tasks) {
        const effect = meters.get(task)?.result();
        if (effect && Math.abs(effect.perMs) > 2 * effect.error)
          weight[task] *=
            1 + 0.4 * Math.tanh(effect.perMs / (effect.error + 1e-9));
      }
      weight.jobs *= 1 - 0.45 * pressure;
      weight.image *= 1 + 0.4 * pressure;
      const active = tasks.filter((k) =>
        k === 'propagation'
          ? d.connectionPercent > 0 && d.paths > 0 && d.jobs > 0
          : d[k] > 0
      );
      for (const k of active) {
        if (actual[k] <= 0) continue;
        const rawCost = Math.max(0.01, times[k]) / actual[k];
        const cost = this.costs[k]
          ? Math.min(rawCost, 4 * this.costs[k])
          : rawCost;
        this.costs[k] =
          this.costs[k] === 0 ? cost : this.costs[k] * 0.72 + cost * 0.28;
      }
      // Minimize sum(error_i / work_i) under a linear local time model.
      // Saturated tasks return excess time to the remaining tasks.
      let left = Math.max(0, target - this.fixed[m]);
      const pending = new Set(active);
      const desired = { ...this.fraction };
      for (const k of active) if (!this.costs[k]) pending.delete(k);
      while (pending.size) {
        let sum = 0;
        for (const k of pending) sum += Math.sqrt(weight[k] * this.costs[k]);
        let saturated = false;
        for (const k of pending) {
          const share = (left * Math.sqrt(weight[k] * this.costs[k])) / sum;
          if (share >= this.costs[k]) {
            desired[k] = 1;
            pending.delete(k);
            left -= this.costs[k];
            saturated = true;
            break;
          }
          desired[k] = share / this.costs[k];
        }
        if (!saturated) break;
      }
      for (const k of active) {
        const current = this.fraction[k];
        const wanted = desired[k];
        // A cost increase is more urgent than spending newly available time.
        const next =
          current + (wanted - current) * (wanted < current ? 0.65 : 0.25);
        this.fraction[k] = clamp(
          next,
          k === 'image' && d.image
            ? this.imageFloor / d.image
            : Math.min(0.001, current),
          Math.min(1, current * 1.35 + 0.0001)
        );
      }
    }
    return {
      returns: Object.fromEntries(
        [...meters].map(([k, meter]) => [k, meter.result()])
      ),
      ms: elapsed,
      gpu,
      fixed: this.fixed[m],
      limited:
        this.fixed[m] >= target ||
        bytes > this.memory ||
        (this.imageFloor > 0 &&
          work.image <= this.imageFloor &&
          elapsed > this.target) ||
        (this.batchFloor > 0 &&
          this.fraction.jobs <= 0.001 &&
          elapsed > this.target),
    };
  }
}
