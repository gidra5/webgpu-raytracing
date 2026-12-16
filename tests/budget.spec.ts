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
  const observe = (i: number, migration: number) =>
    c.observe(
      c.epoch,
      i,
      c.plan(),
      { ...zeroTimes(), migration, jobs: 3 },
      1,
      true,
      0,
      clean,
      clean
    );
  observe(1, 17);
  expect(c.growthPaused).toBe(false);
  for (let i = 2; i < 16; i++) observe(i, 17);
  expect(c.growthPaused).toBe(true);
  for (let i = 16; i <= 30; i++) observe(i, 1);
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
