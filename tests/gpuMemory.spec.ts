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
    maxSampledTexturesPerShaderStage: 5,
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
      maxSampledTexturesPerShaderStage: 4,
    })
  ).toThrow('Reduced preview');
  expect(planTextureArrays([], limits).arrays).toEqual([
    { size: 1, indices: [] },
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
