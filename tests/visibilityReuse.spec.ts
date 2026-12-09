import { afterEach, expect, it } from 'vitest';
import { mat4 } from 'gl-matrix';
import {
  canReuseRotationVisibility,
  setRotationVisibilityReuse,
  type RotationVisibilityFrame,
} from '../src/visibilityReuse';

const frame = (patch: Partial<RotationVisibilityFrame> = {}) => ({
  view: mat4.fromTranslation(mat4.create(), [10, 2, -4]),
  counter: 100,
  historyRevision: 7,
  near: 0.01,
  far: 1000,
  perspective: true,
  lensRadius: 0,
  primaryGeometry: true,
  ...patch,
});

afterEach(() => setRotationVisibilityReuse(true));

it('reuses only adjacent immutable-origin perspective visibility frames', () => {
  const previous = frame();
  const view = mat4.clone(previous.view as mat4);
  mat4.rotateY(view, view, 0.2);
  const current = frame({ view, counter: 101 });
  expect(canReuseRotationVisibility(previous, current)).toBe(true);
  for (const change of [
    { counter: 100 },
    { counter: 102 },
    { counter: 0 },
    { historyRevision: 8 },
    { near: 0.02 },
    { far: 500 },
    { perspective: false },
    { lensRadius: 0.01 },
    { primaryGeometry: false },
  ])
    expect(
      canReuseRotationVisibility(previous, { ...current, ...change })
    ).toBe(false);
  expect(canReuseRotationVisibility(undefined, current)).toBe(false);
  expect(
    canReuseRotationVisibility({ ...previous, perspective: false }, current)
  ).toBe(false);
  expect(
    canReuseRotationVisibility({ ...previous, lensRadius: 1 }, current)
  ).toBe(false);
});

it('compares submitted f32 origins bit-for-bit rather than approximately', () => {
  const previous = frame(),
    view = Float32Array.from(previous.view);
  const bits = new Uint32Array(view.buffer);
  bits[12]++;
  expect(
    canReuseRotationVisibility(previous, frame({ view, counter: 101 }))
  ).toBe(false);
  const previousZero = frame({ view: mat4.create() });
  const negativeZero = Float32Array.from(previousZero.view);
  negativeZero[12] = -0;
  expect(
    canReuseRotationVisibility(
      previousZero,
      frame({ view: negativeZero, counter: 101 })
    )
  ).toBe(false);
  // Doubles that produce the same uploaded f32 origin describe the same ray.
  const doubles = Array.from(previous.view);
  doubles[12] += Number.EPSILON;
  expect(
    canReuseRotationVisibility(previous, frame({ view: doubles, counter: 101 }))
  ).toBe(true);
  doubles[0] = NaN;
  expect(
    canReuseRotationVisibility(previous, frame({ view: doubles, counter: 101 }))
  ).toBe(false);
});

it('uses full CPU frame adjacency through the packed GPU stamp wrap', () => {
  expect(
    canReuseRotationVisibility(
      frame({ counter: 0x7fffff }),
      frame({ counter: 0x800000 })
    )
  ).toBe(true);
  expect(
    canReuseRotationVisibility(
      frame({ counter: 0 }),
      frame({ counter: 0x800001 })
    )
  ).toBe(false);
  setRotationVisibilityReuse(false);
  expect(canReuseRotationVisibility(frame(), frame({ counter: 101 }))).toBe(
    false
  );
});
