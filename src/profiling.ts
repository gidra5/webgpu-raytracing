export type ProfileSpan = {
  name: string;
  calls: number;
  wallMs: number;
  selfMs: number;
};
export type FrameProfile = {
  wallMs: number;
  unscopedMs: number;
  spans: ProfileSpan[];
  counters: Record<string, number>;
};

/** Opt-in wall-time scopes. Async scopes include waits, not just CPU execution.
 * Scopes must nest serially; browser CPU profiles supply actual sampled CPU time.
 */
export function createFrameProfiler(
  enabled: boolean,
  now = () => performance.now()
) {
  let active = false,
    started = 0,
    scoped = 0;
  let spans = new Map<string, ProfileSpan>();
  let counters: Record<string, number> = {};
  const stack: { started: number; children: number }[] = [];
  let lastFrame: FrameProfile | undefined;
  const noop = () => {};
  function scope(name: string) {
    if (!active) return noop;
    const entry = { started: now(), children: 0 };
    stack.push(entry);
    return () => {
      const elapsed = now() - entry.started;
      stack.pop();
      const parent = stack.at(-1);
      if (parent) parent.children += elapsed;
      else scoped += elapsed;
      const span = spans.get(name) ?? { name, calls: 0, wallMs: 0, selfMs: 0 };
      span.calls++;
      span.wallMs += elapsed;
      span.selfMs += elapsed - entry.children;
      spans.set(name, span);
    };
  }
  return {
    enabled,
    get lastFrame() {
      return lastFrame;
    },
    scope,
    count(name: string, value: number) {
      if (active) counters[name] = (counters[name] ?? 0) + value;
    },
    sync<T>(name: string, work: () => T): T {
      const end = scope(name);
      try {
        return work();
      } finally {
        end();
      }
    },
    async async<T>(name: string, work: () => Promise<T>): Promise<T> {
      const end = scope(name);
      try {
        return await work();
      } finally {
        end();
      }
    },
    async frame<T>(work: () => Promise<T>): Promise<T> {
      if (!enabled) return work();
      started = now();
      scoped = 0;
      spans = new Map();
      counters = {};
      stack.length = 0;
      active = true;
      try {
        return await work();
      } finally {
        const wallMs = now() - started;
        lastFrame = {
          wallMs,
          unscopedMs: wallMs - scoped,
          spans: [...spans.values()],
          counters,
        };
        active = false;
      }
    },
  };
}
