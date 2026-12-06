/** One request in flight, one replaceable pending input. Never queue stale poses. */
export function createLatestFrame<T>(
  send: (value: T) => Promise<unknown>,
  onError: (error: unknown) => void
) {
  let pending: T | undefined,
    busy = false,
    disposed = false;
  const drain = async () => {
    if (busy || disposed) return;
    busy = true;
    try {
      while (pending !== undefined && !disposed) {
        const value = pending;
        pending = undefined;
        try {
          await send(value);
        } catch (error) {
          if (!disposed) onError(error);
        }
      }
    } finally {
      busy = false;
    }
  };
  return {
    offer(value: T) {
      if (disposed) return;
      pending = value;
      void drain();
    },
    clear() {
      pending = undefined;
    },
    dispose() {
      disposed = true;
      pending = undefined;
    },
  };
}
