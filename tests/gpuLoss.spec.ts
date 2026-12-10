import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';

it('stops treating a lost device as the current usable canvas device', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  try {
    expect(gpu.isCurrent).toBe(true);
    gpu.device.destroy();
    await gpu.device.lost;
    await Promise.resolve();
    expect(gpu.lostReason).toBeTruthy();
    expect(gpu.isCurrent).toBe(false);
  } finally {
    gpu.dispose();
  }
});
