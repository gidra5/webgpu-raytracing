import { expect, it } from 'vitest';
import { preflightBuffers } from '../src/scene/preflight';

it('checks individual limits before allocation and reports the old-plus-new peak truthfully', () => {
  const limits = { maxBufferSize: 1024, maxStorageBufferBindingSize: 512 };
  expect(
    preflightBuffers(
      [
        { label: 'a', bytes: 256 },
        { label: 'b', bytes: 0 },
      ],
      limits,
      100
    )
  ).toEqual({ bytes: 272, logicalPeakBytes: 372 });
  expect(() =>
    preflightBuffers([{ label: 'mesh', bytes: 516 }], limits)
  ).toThrow('per storage buffer');
  expect(() =>
    preflightBuffers([{ label: 'mesh', bytes: NaN }], limits)
  ).toThrow('Invalid allocation');
  // A sum above one-buffer limits is legal. Do not invent a total VRAM budget.
  expect(
    preflightBuffers(
      [
        { label: 'a', bytes: 512 },
        { label: 'b', bytes: 512 },
      ],
      limits
    ).bytes
  ).toBe(1024);
});
