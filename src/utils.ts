export function assert(condition: any, message?: string): asserts condition {
  if (!condition) {
    throw new Error(message);
  }
}

export const wait = (ms: number) =>
  new Promise((resolve) => setTimeout(resolve, ms));

let yieldTime = 250;
let yieldTS = performance.now();
export const yieldEventLoop = async () => {
  let ts = performance.now();
  if (ts - yieldTS > yieldTime) {
    yieldTS = ts;
    await wait(0);
  }
};

export const omit = <T extends object, K extends keyof T>(
  obj: T,
  keys: K[]
): Omit<T, K> => {
  const result: any = {};
  for (const key in obj) {
    if (!keys.includes(key as unknown as K)) {
      result[key] = obj[key];
    }
  }
  return result;
};
