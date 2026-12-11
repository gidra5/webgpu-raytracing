const storageKey = 'webgpu-raytracing.renderPaused';
type PauseStorage = Pick<Storage, 'getItem' | 'setItem'>;
const browserStorage = () => globalThis.sessionStorage;

/** The user's current tab choice wins over the fresh-session default. */
export function initialRenderPaused(
  startPaused: boolean,
  hotValue?: unknown,
  storage: () => PauseStorage | undefined = browserStorage
) {
  if (typeof hotValue === 'boolean') return hotValue;
  try {
    const saved = storage()?.getItem(storageKey);
    if (saved === 'true' || saved === 'false') return saved === 'true';
  } catch {
    // Storage may be unavailable in private or restricted browsing contexts.
  }
  return startPaused;
}

export function persistRenderPaused(
  paused: boolean,
  hotData?: Record<string, unknown>,
  storage: () => PauseStorage | undefined = browserStorage
) {
  if (hotData) hotData.renderPaused = paused;
  try {
    storage()?.setItem(storageKey, String(paused));
  } catch {
    // Rendering controls must remain usable when storage is blocked or full.
  }
}
