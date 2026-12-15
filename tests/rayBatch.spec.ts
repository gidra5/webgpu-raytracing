import { expect, it } from 'vitest';
import {
  opticalStartupPoints,
  resolveRayBatchCapacity,
  rayBatchCapacity,
} from '../src/rays/settings';
import { defaultSettings, ShadingModel } from '../src/store';

it('reserves a large Windows optical pool only when the front grid could fill it', () => {
  const settings = structuredClone(defaultSettings);
  const pixels = 2560 * 1440;
  settings.shadingModel = ShadingModel.MetallicRoughness;
  settings.gi.enabled = false;
  settings.rayBudget.enabled = true;
  settings.gBuffer.layers = 8;
  settings.reprojection.pathReprojection = true;
  const reserve = opticalStartupPoints(settings, pixels, true);
  expect(reserve).toBeGreaterThan(pixels);
  expect(opticalStartupPoints(settings, 512 * 384, true)).toBe(0);
  expect(opticalStartupPoints(settings, pixels, false)).toBe(0);
  settings.reprojection.pointPoolMiB *= 2;
  expect(opticalStartupPoints(settings, pixels, true)).toBe(reserve);
  settings.reprojection.pointPoolMiB = 768;
  expect(opticalStartupPoints(settings, pixels, true)).toBeLessThan(reserve);
  settings.reprojection.pathReprojection = false;
  expect(opticalStartupPoints(settings, pixels, true)).toBe(0);
  settings.reprojection.pathReprojection = true;
  settings.shadingModel = ShadingModel.Diffuse;
  expect(opticalStartupPoints(settings, pixels, true)).toBe(0);
});

it('bounds optical dispatches and suffix storage without reducing the frame budget', () => {
  const settings = structuredClone(defaultSettings);
  settings.shadingModel = ShadingModel.MetallicRoughness;
  settings.rayBudget.enabled = true;
  settings.rayBudget.scaling = 'fixed';
  settings.rayBudget.fixed = 262144;
  settings.reprojection.pathReprojection = true;
  const capacity = rayBatchCapacity(2560 * 1440, settings);
  expect(capacity).toBe(65536);
  expect(Math.ceil(settings.rayBudget.fixed / capacity) * capacity).toBe(
    262144
  );
  settings.reprojection.pathReprojection = false;
  expect(rayBatchCapacity(2560 * 1440, settings)).toBe(262144);
  expect(rayBatchCapacity(100)).toBe(100);
});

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
