import { expect, it } from 'vitest';
import { ReturnMeter, summarizeError } from '../src/rays/onlineError';

it('recovers MSE under independent noise without a static reference', () => {
  const pairs = [];
  for (const a of [1, 5])
    for (const b of [1, 5])
      pairs.push(
        (2 - a) * (2 - b),
        (3 - a) * (3 - b),
        a * b,
        0.5 * (a - b) ** 2
      );
  const q = summarizeError(new Float32Array(pairs))!;
  expect(q.control).toBeCloseTo(1);
  expect(q.mse).toBeCloseTo(0);
  expect(q.variance).toBeCloseTo(4);
  expect(q.energy).toBeCloseTo(9);
  expect(q.standardError).toBeGreaterThan(0);
  expect(
    summarizeError(new Float32Array([1, NaN, 2, 3, 1, 2, 3, 4]))
  ).toBeUndefined();
});
it('only uses measurable marginal error benefits from both work levels', () => {
  const m = new ReturnMeter();
  for (let i = 0; i < 16; i++) m.observe(false, -0.03, 3);
  expect(m.result()).toBeUndefined();
  for (let i = 0; i < 16; i++) m.observe(true, -0.01, 2);
  expect(m.result()!.perMs).toBeCloseTo(0.02);
  expect(m.result()!.error).toBeCloseTo(0);
  for (let i = 0; i < 128; i++) m.observe(true, 0, 5);
  expect(m.result()).toBeUndefined();
});
