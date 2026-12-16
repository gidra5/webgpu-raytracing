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
  'reconstruction',
  'image',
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
export type Work = Rates & { connections: number };
export interface Quality {
  bias: number;
  noise: number;
  observations: number;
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
  return {
    jobs: 1 + durable * (image.bias + 0.5 * graph.bias),
    patches: durable * (0.6 + graph.bias + graph.noise * 0.5),
    image: 0.8 + image.noise + image.bias * (1 - life),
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
  private duty = 0;
  private accumulatedJobs = 0;
  private batchFloor = 0;
  private life = 1;
  private fixed = [-1, -1];
  private maintenance = 0;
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
    this.fixed = [-1, -1];
    this.maintenance = 0;
    this.held = false;
    this.duty = 0;
    this.accumulatedJobs = 0;
    this.batchFloor = 0;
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
    return {
      jobs,
      connections,
      propagation: this.fraction.propagation,
      patches: d.patches * this.fraction.patches,
      image: d.image * this.fraction.image,
    };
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
    image: Quality
  ) {
    if (epoch !== this.version || frame <= this.serial) return;
    this.serial = frame;
    const ms = stages.reduce((a, s) => a + times[s], 0);
    const gpu = ms > 0;
    const elapsed = gpu ? ms : Math.max(0.01, wallMs);
    const m = Number(moving);
    const variable = tasks.reduce((a, s) => a + times[s], 0);
    const fixed = Math.max(0, ms - variable);
    this.fixed[m] =
      this.fixed[m] < 0 ? fixed : this.fixed[m] * 0.7 + fixed * 0.3;
    this.life = 0.9 * this.life + 0.1 * (moving ? 0.25 : 1);
    const pressure = clamp((bytes / this.memory - 0.9) * 10, 0, 1);
    const target = this.target * 0.94;
    if (gpu) {
      this.maintenance =
        0.8 * this.maintenance + 0.2 * (times.migration + times.presentation);
      if (this.maintenance > 0.6 * target) this.held = true;
      else if (this.maintenance < 0.4 * target) this.held = false;
    }
    if (!gpu) {
      const ratio = clamp(target / elapsed, 0.5, 1.2);
      for (const k of tasks)
        this.fraction[k] = clamp(this.fraction[k] * Math.sqrt(ratio), 0.001, 1);
    } else {
      const d = this.demand;
      if (
        work.jobs > 0 &&
        work.jobs <= 4096 &&
        times.jobs > target * 0.2 &&
        elapsed > target
      ) {
        this.batchFloor = Math.min(d.jobs, 4096);
      } else if (work.jobs > 0 && times.jobs < target * 0.08)
        this.batchFloor = 0;
      const actual = {
        jobs: work.jobs / Math.max(1, d.jobs),
        patches: d.patches ? work.patches / d.patches : 0,
        image: d.image ? work.image / d.image : 0,
        propagation: Number(work.connections > 0),
      };
      const weight = qualityWeights(graph, image, this.life);
      weight.jobs *= 1 - 0.45 * pressure;
      weight.image *= 1 + 0.4 * pressure;
      const active = tasks.filter((k) =>
        k === 'propagation'
          ? d.connectionPercent > 0 && d.paths > 0 && d.jobs > 0
          : d[k] > 0
      );
      for (const k of active) {
        if (actual[k] <= 0) continue;
        const cost = Math.max(0.01, times[k]) / actual[k];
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
          Math.min(0.001, current),
          Math.min(1, current * 1.35 + 0.0001)
        );
      }
    }
    return {
      ms: elapsed,
      gpu,
      fixed: this.fixed[m],
      limited:
        this.fixed[m] >= target ||
        bytes > this.memory ||
        (this.batchFloor > 0 &&
          this.fraction.jobs <= 0.001 &&
          elapsed > this.target),
    };
  }
}
