import { expect, it } from 'vitest';
import { textureAllocationBytes } from '../src/gpuMemory';
import { planTextureArrays } from '../src/scene/textures';

const limits = {
  maxTextureDimension2D: 16384,
  maxTextureArrayLayers: 256,
  maxSampledTexturesPerShaderStage: 16,
};
it('keeps small source textures small and splits arrays at actual layer limits', () => {
  const images = [
    { width: 1, height: 1 },
    { width: 16, height: 16 },
    { width: 64, height: 64 },
    ...Array.from({ length: 300 }, () => ({ width: 2048, height: 2048 })),
  ];
  const plan = planTextureArrays(images, limits);
  expect(
    plan.arrays.map((array) => [array.size, array.indices.length])
  ).toEqual([
    [1, 1],
    [16, 1],
    [64, 1],
    [2048, 256],
    [2048, 44],
  ]);
  plan.addresses.forEach((address, image) =>
    expect(plan.arrays[address >>> 16].indices[address & 65535]).toBe(image)
  );
  const constrained = planTextureArrays(images, {
    ...limits,
    maxSampledTexturesPerShaderStage: 6,
  });
  expect(constrained.arrays.length).toBe(2);
  expect(
    constrained.arrays.every(
      (array) => array.size === 2048 && array.indices.length <= 256
    )
  ).toBe(true);
  expect(() =>
    planTextureArrays(images, {
      ...limits,
      maxSampledTexturesPerShaderStage: 5,
    })
  ).toThrow('Reduced preview');
  expect(planTextureArrays([], limits).arrays).toEqual([
    { size: 1, indices: [] },
  ]);
});
it('prioritizes large cutouts without exceeding the array binding limit', () => {
  const images = [16, 16, 2048, 2048, 2048, 2048].map((width) => ({
    width,
    height: width,
    format: 'bc7-rgba-unorm' as const,
  }));
  const ids = new Set([1, 4]);
  const plan = planTextureArrays(
    images,
    { ...limits, maxSampledTexturesPerShaderStage: 7 },
    ids
  );
  expect(plan.arrays.map((a) => a.indices)).toEqual([[1, 0], [4], [2, 3, 5]]);
  expect(plan.arrays.every((a) => a.format === 'bc7-rgba-unorm')).toBe(true);
  plan.addresses.forEach((address, image) =>
    expect(plan.arrays[address >>> 16].indices[address & 65535]).toBe(image)
  );
});
it('keeps cutouts together across layer limits and packs shared tails without extra slots', () => {
  const images = Array.from({ length: 8 }, () => ({ width: 64, height: 64 }));
  const ids = new Set([0, 2, 4, 6]);
  const config = {
    ...limits,
    maxTextureArrayLayers: 3,
    maxSampledTexturesPerShaderStage: 7,
  };
  const plan = planTextureArrays(images, config, ids);
  expect(plan.arrays.map((a) => a.indices)).toEqual([
    [0, 2, 4],
    [6, 1, 3],
    [5, 7],
  ]);
  const split = planTextureArrays(
    images,
    { ...config, maxSampledTexturesPerShaderStage: 8 },
    ids
  );
  expect(split.arrays.map((a) => a.indices)).toEqual([
    [0, 2, 4],
    [6],
    [1, 3, 5],
    [7],
  ]);
});
it('counts array layers, 3D mip depth, packed formats and multisampling correctly', () => {
  const texture = {
    width: 8,
    height: 8,
    depthOrArrayLayers: 8,
    dimension: '3d' as const,
    format: 'rgba8unorm' as const,
    mipLevelCount: 4,
    sampleCount: 1,
  };
  expect(textureAllocationBytes(texture)).toBe((512 + 64 + 8 + 1) * 4);
  expect(textureAllocationBytes({ ...texture, dimension: '2d' })).toBe(
    (64 + 16 + 4 + 1) * 8 * 4
  );
  expect(
    textureAllocationBytes({
      ...texture,
      dimension: '2d',
      depthOrArrayLayers: 1,
      mipLevelCount: 1,
      sampleCount: 4,
      format: 'rgb10a2unorm',
    })
  ).toBe(64 * 4 * 4);
});

import { createMemoryTracker } from '../src/gpuMemory';
import { recordLayout } from '../src/memoryLayout';
import { defs } from '../src/shaders/structs';
import { sampleHistoryLayout } from '../src/shaders/sampleHistory';
import { sampleHistoryMemoryLayout } from '../src/shaders/sampleHistoryMemory';

it('reflects history sections and record strides for every active layout', () => {
  for (const transport of [false, true])
    for (const gi of [undefined, {}])
      for (const lens of [false, true])
        for (const reservoir of [false, true]) {
          const layout = sampleHistoryLayout(
            15,
            3,
            transport,
            2,
            gi,
            lens,
            reservoir
          );
          const sections = sampleHistoryMemoryLayout(
            15,
            3,
            transport,
            2,
            gi,
            lens,
            true,
            reservoir
          );
          const end = Math.max(...sections.map((s) => s.offset + s.bytes));
          expect(end).toBe(layout.bytes);
          expect(sections.reduce((sum, s) => sum + s.bytes, 0)).toBe(
            layout.bytes
          );
          for (const array of layout.sampleArrays) {
            const section = sections.find((s) => s.name === array.name)!;
            expect(section.offset).toBe(array.offset);
            expect(section.stride).toBe(array.stride);
            expect(section.count).toBe(layout.slots);
          }
          if (transport) {
            expect(sections.find((s) => s.name === 'samples')!.stride).toBe(
              layout.sampleBytes
            );
            expect(sections.find((s) => s.name === 'guides')!.offset).toBe(
              layout.guideOffset
            );
          }
          if (gi && !transport)
            expect(
              sections.find((s) => s.name === 'giCandidates')!.stride
            ).toBe(layout.giCandidateBytes);
        }
});

it('reports allocations in size order and updates when resources are retagged or released', () => {
  const triangle = {
    size: 192,
    usage: GPUBufferUsage.STORAGE,
    label: 'Triangle data',
  } as GPUBuffer;
  const history = {
    size: 1024,
    usage: GPUBufferUsage.STORAGE,
    label: 'Sample history 0',
  } as GPUBuffer;
  const resources = new Set([triangle, history]);
  const tracker = createMemoryTracker(resources, {
    ...limits,
    maxBufferSize: 65536,
    maxStorageBufferBindingSize: 32768,
  });
  tracker.tag(
    triangle,
    'geometry',
    recordLayout('Triangles', defs.structs.Face, 2)
  );
  tracker.tag(history, 'history');
  const first = tracker.report();
  expect(first.totalBytes).toBe(1216);
  expect(first.resources.map((r) => r.label)).toEqual([
    'Sample history 0',
    'Triangle data',
  ]);
  const record = first.resources[1].layout![0];
  expect(record.stride).toBe(96);
  expect(record.count).toBe(2);
  expect(record.fields!.reduce((sum, f) => sum + f.bytes, 0)).toBe(96);
  expect(tracker.report()).toBe(first);
  tracker.tag(history, 'other');
  expect(tracker.report().resources[0].category).toBe('other');
  resources.delete(history);
  tracker.invalidate();
  expect(tracker.report().totalBytes).toBe(192);
  expect(tracker.report().resources[0].id).toBe(first.resources[1].id);
});
