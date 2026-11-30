import { expect, it } from 'vitest';
import { preprocess } from '../src/skybox';
import {
  prepareEnvironment,
  environmentWithPDF,
} from '../src/scene/environmentData';

it('places the EXR sky above the horizon and averages radiance before sampling', () => {
  const pixels = {
    width: 2,
    height: 2,
    data: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 8, 4, 2, 1, 8, 4, 2, 1]),
  };
  const oriented = prepareEnvironment(pixels, true);
  expect(Array.from(oriented.data).slice(0, 4)).toEqual([8, 4, 2, 1]);
  expect(Array.from(oriented.data).slice(8, 12)).toEqual([0, 0, 0, 1]);
  expect(Array.from(prepareEnvironment(pixels, true, 1).data)).toEqual([
    4, 2, 1, 1,
  ]);
});

it('samples linear HDR energy without changing its distribution with exposure', async () => {
  const data = new Float32Array(4 * 2 * 4);
  data.set([30, 20, 10, 1], 2 * 4);
  const a = await preprocess({ width: 4, height: 2, data } as any);
  const scaled = data.map((v, i) => (i % 4 === 3 ? v : v * 1000));
  const b = await preprocess({ width: 4, height: 2, data: scaled } as any);
  const pdf = environmentWithPDF({ width: 4, height: 2, data });
  expect(a[2 * 4 + 2]).toBeCloseTo(pdf[2 * 4 + 3], 6);
  for (let i = 0; i < a.length; i++) expect(a[i]).toBeCloseTo(b[i], 6);
  for (let i = 0; i < a.length; i += 4) {
    expect(a[i]).toBeGreaterThanOrEqual(0);
    expect(a[i]).toBeLessThanOrEqual(1);
    expect(a[i + 1]).toBe(1);
    expect(a[i + 2]).toBeGreaterThanOrEqual(0);
  }
  expect(a[0]).toBe(0);
  expect(a[2 * 4]).toBe(1);
  expect(a[2 * 4 + 2]).toBeGreaterThan(0);
  expect(
    Array.from(
      await preprocess({
        width: 4,
        height: 2,
        data: new Float32Array(data.length),
      } as any)
    ).every(Number.isFinite)
  ).toBe(true);
});
