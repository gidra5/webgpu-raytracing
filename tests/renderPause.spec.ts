import { describe, expect, it } from 'vitest';
import { initialRenderPaused, persistRenderPaused } from '../src/renderPause';

function memoryStorage(initial: string | null = null) {
  let saved = initial;
  return {
    getItem: () => saved,
    setItem: (_key: string, value: string) => {
      saved = value;
    },
  };
}

describe('render pause persistence', () => {
  it.each([false, true])('uses startPaused=%s for a fresh tab', (paused) => {
    expect(initialRenderPaused(paused, undefined, () => memoryStorage())).toBe(
      paused
    );
  });
  it.each([false, true])(
    'honors an explicit HMR %s over storage and defaults',
    (paused) => {
      expect(
        initialRenderPaused(!paused, paused, () =>
          memoryStorage(String(!paused))
        )
      ).toBe(paused);
    }
  );
  it.each([false, true])(
    'restores a per-tab %s after a full reload',
    (paused) => {
      const storage = memoryStorage(),
        hotData: Record<string, unknown> = {};
      persistRenderPaused(paused, hotData, () => storage);
      expect(hotData.renderPaused).toBe(paused);
      expect(initialRenderPaused(!paused, undefined, () => storage)).toBe(
        paused
      );
      expect(
        initialRenderPaused(!paused, hotData.renderPaused, () => storage)
      ).toBe(paused);
    }
  );
  it.each(['', 'null', '1', 'invalid'])(
    'ignores malformed saved state %j',
    (value) => {
      expect(initialRenderPaused(true, null, () => memoryStorage(value))).toBe(
        true
      );
    }
  );
  it('keeps a resumed choice over a paused default and later scene defaults', () => {
    const storage = memoryStorage('true'),
      hotData: Record<string, unknown> = {};
    let paused = initialRenderPaused(true, undefined, () => storage);
    expect(paused).toBe(true);
    paused = !paused;
    persistRenderPaused(paused, hotData, () => storage);
    expect(initialRenderPaused(true, hotData.renderPaused, () => storage)).toBe(
      false
    );
    expect(initialRenderPaused(true, undefined, () => storage)).toBe(false);
  });
  it('tolerates unavailable storage and failed writes while retaining HMR state', () => {
    const blocked = () => {
      throw Error('Storage unavailable');
    };
    expect(initialRenderPaused(true, undefined, blocked)).toBe(true);
    const hotData: Record<string, unknown> = {};
    expect(() => persistRenderPaused(false, hotData, blocked)).not.toThrow();
    expect(initialRenderPaused(true, hotData.renderPaused, blocked)).toBe(
      false
    );
    expect(() =>
      persistRenderPaused(true, undefined, () => ({
        getItem: () => null,
        setItem: () => {
          throw Error('Quota exceeded');
        },
      }))
    ).not.toThrow();
  });
});
