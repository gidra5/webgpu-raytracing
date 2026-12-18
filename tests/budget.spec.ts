import { expect, it } from 'vitest';
import {
  FrameBudget,
  zeroTimes,
  poolBudget,
  pathTier,
  MiB,
  qualityWeights,
} from '../src/rays/budget';
import {
  classifySettings,
  defaultSettings,
  normalizeSettings,
} from '../src/store';
const d = {
  jobs: 10000,
  paths: 2000,
  connectionPercent: 20,
  patches: 0.1,
  image: 0.2,
};
const clean = { bias: 0, noise: 0, observations: 50 };

it('preserves manual settings and rejects unusable budgets', () => {
  expect(defaultSettings.performanceBudget.enabled).toBe(false);
  const patch = {
    performanceBudget: { targetFPS: 500, memoryMiB: 0, enabled: true },
  };
  expect(normalizeSettings(defaultSettings, patch).performanceBudget).toEqual({
    enabled: true,
    targetFPS: 240,
    memoryMiB: 64,
  });
  expect(classifySettings(patch)).toBe('display');
  expect(() =>
    normalizeSettings(defaultSettings, {
      performanceBudget: { targetFPS: NaN },
    })
  ).toThrow();
});

it('converges on a moving frame budget, amortizes propagation and recovers under lighter load', () => {
  const c = new FrameBudget();
  c.configure(d, 50, 128 * MiB, 1024, 4096);
  let average = 0,
    propagated = 0;
  for (let i = 1; i <= 140; i++) {
    const w = c.plan();
    const times = {
      ...zeroTimes(),
      geometry: 2,
      migration: 2,
      jobs: (12 * w.jobs) / d.jobs,
      patches: (9 * w.patches) / d.patches,
      image: (13 * w.image) / d.image,
      propagation: w.connections ? 10 : 0,
    };
    const result = c.observe(
      c.epoch,
      i,
      w,
      times,
      1,
      true,
      50 * MiB,
      clean,
      clean
    )!;
    if (i > 40) {
      average += result.ms / 100;
      propagated += Number(w.connections > 0);
    }
    expect(w.image).toBeGreaterThan(0);
    expect(w.patches).toBeGreaterThan(0);
    expect(w.jobs).toBeLessThanOrEqual(d.jobs);
  }
  expect(average).toBeGreaterThan(17);
  expect(average).toBeLessThan(20);
  expect(propagated).toBeGreaterThan(0);
  expect(propagated).toBeLessThan(100);
  for (let i = 141; i <= 200; i++) {
    const w = c.plan();
    c.observe(
      c.epoch,
      i,
      w,
      {
        ...zeroTimes(),
        jobs: (2 * w.jobs) / d.jobs,
        patches: w.patches / d.patches,
        image: w.image / d.image,
        propagation: w.connections ? 1 : 0,
      },
      1,
      false,
      50 * MiB,
      clean,
      clean
    );
  }
  expect(c.plan().jobs).toBe(10000);
  expect(c.plan().image).toBeCloseTo(0.2, 3);
});

it('prioritizes noisy pixels, persistent patch error and long-lived graph work differently', () => {
  const base = qualityWeights(clean, clean, 1);
  expect(
    qualityWeights(clean, { ...clean, noise: 2 }, 1).image
  ).toBeGreaterThan(base.image);
  expect(
    qualityWeights({ ...clean, bias: 2 }, clean, 1).propagation
  ).toBeGreaterThan(base.propagation);
  expect(qualityWeights(clean, clean, 0).propagation).toBeLessThan(
    base.propagation
  );
});
it('measures fixed costs, ignores stale feedback, preserves opt-outs and falls back to wall time', () => {
  const c = new FrameBudget();
  c.configure(
    { ...d, patches: 0, image: 0, paths: 0 },
    60,
    128 * MiB,
    1024,
    4096
  );
  const old = c.epoch;
  const w = c.plan();
  expect(w).toMatchObject({ connections: 0, image: 0, patches: 0 });
  const r = c.observe(
    old,
    1,
    w,
    zeroTimes(),
    45,
    false,
    50 * MiB,
    clean,
    clean
  )!;
  expect(r.gpu).toBe(false);
  expect(c.plan().jobs).toBeLessThan(w.jobs);
  c.configure(d, 30, 128 * MiB, 1024, 4096);
  expect(
    c.observe(old, 2, w, zeroTimes(), 1, false, 0, clean, clean)
  ).toBeUndefined();
  const status = c.observe(
    c.epoch,
    3,
    c.plan(),
    { ...zeroTimes(), migration: 50 },
    1,
    true,
    0,
    clean,
    clean
  )!;
  expect(status.fixed).toBe(50);
  expect(status.limited).toBe(true);
  expect(
    c.observe(c.epoch, 2, w, zeroTimes(), 1, false, 0, clean, clean)
  ).toBeUndefined();
});
it('accounts for residual and metadata storage before growing, with a pressure restart only for excess usage', () => {
  const cap = 100000;
  const plan = (used: number, graph: boolean) =>
    poolBudget(256 * MiB, used, cap, 114, graph, true, MiB);
  expect(plan(220 * MiB, true).limit).toBeLessThan(
    plan(220 * MiB, false).limit
  );
  expect(plan(254 * MiB, true).shrink).toBe(false);
  expect(plan(268 * MiB, true).shrink).toBe(true);
  expect(plan(500 * MiB, true).limit).toBe(4096);
});
it('reserves fewer path slots under pressure and holds the new tier until recovery', () => {
  const size = (n: number) => n * 1200;
  expect(pathTier(1024, 1024, size(550), size)).toBe(512);
  expect(pathTier(1024, 512, size(1080), size)).toBe(512);
  expect(pathTier(1024, 512, size(1300), size)).toBe(1024);
  expect(pathTier(0, 0, -1, size)).toBe(0);
});
it('only stalls point growth under sustained maintenance pressure', () => {
  const c = new FrameBudget();
  c.configure(d, 50, 128 * MiB, 1024, 4096);
  const observe = (i: number, migration: number, copied = false) =>
    c.observe(
      c.epoch,
      i,
      copied
        ? { ...c.plan(), jobs: 0, connections: 0, reusedPresentation: true }
        : c.plan(),
      { ...zeroTimes(), migration, jobs: copied ? 0 : 3 },
      1,
      !copied,
      0,
      clean,
      clean
    );
  observe(1, 17);
  expect(c.growthPaused).toBe(false);
  for (let i = 2; i < 16; i++) observe(i, 17);
  expect(c.growthPaused).toBe(true);
  for (let i = 16; i <= 30; i++) observe(i, 1, true);
  expect(c.growthPaused).toBe(true);
  for (let i = 31; i <= 45; i++) observe(i, 1);
  expect(c.growthPaused).toBe(false);
});

it('amortizes expensive small dispatches without starving the graph or disabling image correction', () => {
  const c = new FrameBudget();
  c.configure(d, 50, 128 * MiB, 1024, 4096);
  const jobs: number[] = [];
  for (let i = 1; i <= 40; i++) {
    const w = c.plan();
    c.observe(
      c.epoch,
      i,
      w,
      { ...zeroTimes(), migration: 20, jobs: w.jobs ? 10 : 0 },
      1,
      true,
      0,
      clean,
      clean
    );
    expect(w.image).toBeGreaterThan(0);
    if (i > 16) jobs.push(w.jobs);
  }
  expect(jobs).toContain(0);
  expect(jobs.filter((x) => x > 0).length).toBeGreaterThanOrEqual(3);
  expect(jobs.every((x) => x === 0 || x === 4096)).toBe(true);
});

it('spends more per unit time on the less converged estimate for equal trial variance', () => {
  const a = { ...clean, noise: 1, uncertainty: 0.6 };
  const b = { ...a, uncertainty: 0.01 };
  const x = qualityWeights(a, b, 1),
    y = qualityWeights(b, a, 1);
  expect(x.patches).toBeGreaterThan(y.patches);
  expect(x.image).toBeLessThan(y.image);
  expect(qualityWeights({ ...b, observations: 1 }, clean, 1).patches).toBe(
    qualityWeights({ ...clean, noise: 1 }, clean, 1).patches
  );
});

it('amortizes expensive camera moves and drains promptly under memory pressure', () => {
  const c = new FrameBudget();
  c.configure(d, 50, 128 * MiB, 1024, 4096);
  const tick = (i: number, moving: boolean, bytes = 32 * MiB) =>
    c.observe(
      c.epoch,
      i,
      c.plan(),
      { ...zeroTimes(), migration: 12, jobs: 12 },
      1,
      moving,
      bytes,
      clean,
      clean
    );
  for (let i = 1; i < 7; i++) tick(i, false);
  expect(c.plan().migrationPeriod).toBe(1);
  for (let i = 7; i < 15; i++) tick(i, true);
  expect(c.plan().migrationPeriod).toBe(4);
  tick(15, true, 128 * MiB);
  expect(c.plan().migrationPeriod).toBe(1);
});

it('keeps cheap quality probes live and spaces expensive ones in adjacent pairs', () => {
  function schedule(cost: number) {
    const c = new FrameBudget();
    c.configure(d, 50, 128 * MiB, 1024, 4096);
    const draws = [];
    for (let i = 1; i <= 36; i++) {
      const plan = c.plan(),
        measure = plan.measure !== false;
      draws.push(measure);
      c.observe(
        c.epoch,
        i,
        plan,
        { ...zeroTimes(), jobs: 10, quality: measure ? cost : 0 },
        0,
        false,
        0,
        clean,
        clean,
        measure
          ? {
              mse: 1,
              standardError: 0,
              control: 2,
              variance: 1,
              energy: 2,
              count: 256,
            }
          : undefined
      );
    }
    return draws.slice(12);
  }
  expect(schedule(0.1).every(Boolean)).toBe(true);
  const draws = schedule(12);
  expect(draws.map((x, i) => (x ? i : -1)).filter((x) => x >= 0)).toEqual([
    0, 1, 12, 13,
  ]);
});

it('ignores an isolated stall and restores small batches after sustained recovery', () => {
  const c = new FrameBudget();
  c.configure(d, 30, 128 * MiB, 2560 * 1440, 102400);
  let frame = 0;
  function active(jobMs: number) {
    for (let i = 0; i < 8; i++) {
      const w = c.plan();
      c.observe(
        c.epoch,
        ++frame,
        w,
        {
          ...zeroTimes(),
          migration: 32,
          jobs: w.jobs ? jobMs : 0,
        },
        1,
        true,
        0,
        clean,
        clean
      );
      if (w.jobs) return w.jobs;
    }
    throw Error('No active batch within eight frames');
  }
  for (let i = 0; i < 12; i++) active(28);
  expect(active(100)).toBe(1024);
  expect(active(23)).toBe(1024);
  expect(active(42)).toBe(1024);
  expect(active(42)).toBe(1024);
  for (let i = 0; i < 4; i++) expect(active(23)).toBe(512);
  expect(active(23)).toBe(1024);
});

it.each([
  { jobMs: 28, expected: 1024 },
  { jobMs: 42, expected: 256 },
])(
  'bounds correction weights and amortizes $jobMs ms job batches',
  ({ jobMs, expected }) => {
    const c = new FrameBudget();
    c.configure(d, 30, 128 * MiB, 57600, 4096);
    const counts: number[] = [];
    for (let i = 1; i <= 70; i++) {
      const w = c.plan();
      c.observe(
        c.epoch,
        i,
        w,
        {
          ...zeroTimes(),
          migration: i === 5 ? 1100 : 15,
          jobs: w.jobs ? jobMs : 0,
          image: w.image * 200,
        },
        1,
        true,
        0,
        clean,
        clean
      );
      expect(w.image).toBeGreaterThanOrEqual(1 / 32);
      if (i >= 30 && w.jobs) counts.push(w.jobs);
    }
    expect(counts.length).toBeGreaterThan(1);
    expect(counts.at(-1)).toBe(expected);
  }
);
