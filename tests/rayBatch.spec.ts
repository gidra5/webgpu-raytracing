import { expect, it } from 'vitest';
import { resolveRayBatchCapacity } from '../src/rays/settings';

it('bounds the initial observation reservation by the actual frame allowance', () => {
  expect(resolveRayBatchCapacity(2097152, 1048576, 140, undefined, 2048)).toBe(
    2048
  );
  expect(resolveRayBatchCapacity(2097152, 1048576, 140, undefined, 0)).toBe(64);
  expect(
    resolveRayBatchCapacity(2097152, 1048576, 140, undefined, 100000)
  ).toBe(100000);
  expect(
    resolveRayBatchCapacity(2097152, 1048576, 140, undefined, 4000000)
  ).toBe(1048576);
});

it('sizes batches from the job budget, including budgets larger than the viewport', () => {
  expect(resolveRayBatchCapacity(57600, 2097152, 140, undefined, 2097152)).toBe(
    2097152
  );
  expect(resolveRayBatchCapacity(2097152, 2097152, 140)).toBe(2097152);
  expect(resolveRayBatchCapacity(57600, 2097152, 140)).toBe(57600);
  expect(resolveRayBatchCapacity(1, 2097152, 140)).toBe(64);
});

it('reduces the batch to actual storage and dispatch limits for the selected payload', () => {
  const limits = {
    maxBufferSize: 256 * 1024 ** 2,
    maxStorageBufferBindingSize: 128 * 1024 ** 2,
    maxComputeWorkgroupsPerDimension: 65535,
  };
  const capacity = resolveRayBatchCapacity(2097152, 2097152, 140, limits);
  expect(capacity).toBeGreaterThan(65536);
  expect(capacity % 64).toBe(0);
  expect(capacity * 140 * 4).toBeLessThanOrEqual(
    limits.maxStorageBufferBindingSize
  );
  expect((capacity + 64) * 140 * 4).toBeGreaterThan(
    limits.maxStorageBufferBindingSize
  );
  expect(
    resolveRayBatchCapacity(2097152, 2097152, 140, {
      ...limits,
      maxComputeWorkgroupsPerDimension: 256,
    })
  ).toBe(16384);
  expect(resolveRayBatchCapacity(2097152, 2097152, 1380, limits)).toBeLessThan(
    capacity
  );
});
