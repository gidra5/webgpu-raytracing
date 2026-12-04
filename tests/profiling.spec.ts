import { describe, expect, it } from 'vitest';
import { createFrameProfiler } from '../src/profiling';

describe('frame profiling', () => {
  it('separates nested wall time from self time and resets each frame', async () => {
    let time = 0;
    const p = createFrameProfiler(true, () => time);
    await p.frame(async () => {
      await p.async('prepare', async () => {
        time += 2;
        p.sync('rebuild', () => {
          time += 3;
          p.count('bytes', 64);
        });
        time += 1;
      });
      time += 4;
    });
    expect(p.lastFrame).toEqual({
      wallMs: 10,
      unscopedMs: 4,
      spans: [
        { name: 'rebuild', calls: 1, wallMs: 3, selfMs: 3 },
        { name: 'prepare', calls: 1, wallMs: 6, selfMs: 3 },
      ],
      counters: { bytes: 64 },
    });
    await p.frame(async () => {
      time += 1;
    });
    expect(p.lastFrame).toEqual({
      wallMs: 1,
      unscopedMs: 1,
      spans: [],
      counters: {},
    });
  });

  it('closes scopes after failures', async () => {
    let time = 0;
    const p = createFrameProfiler(true, () => time);
    await expect(
      p.frame(() =>
        p.async('failed', async () => {
          time = 5;
          throw Error('fixture');
        })
      )
    ).rejects.toThrow('fixture');
    expect(p.lastFrame?.spans).toEqual([
      { name: 'failed', calls: 1, wallMs: 5, selfMs: 5 },
    ]);
    expect(p.lastFrame?.unscopedMs).toBe(0);
  });

  it('does no recording or clock reads when disabled', async () => {
    const p = createFrameProfiler(false, () => {
      throw Error('clock read');
    });
    const result = await p.frame(() =>
      p.async('unused', async () =>
        p.sync('unused', () => {
          p.count('bytes', 1);
          return 42;
        })
      )
    );
    expect(result).toBe(42);
    expect(p.lastFrame).toBeUndefined();
  });
});
