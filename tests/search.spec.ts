import { describe, expect, it } from 'vitest';
import { partitionPointWGSL } from '../src/shaders/search';

// Execute the generated straight-line/loop control flow on the CPU. The small
// translation preserves WGSL unsigned shifts and eager select arguments; every
// lookup checks its address. GPU shader compilation is covered separately.
function generatedSearch(count: number | string) {
  const shader = partitionPointWGSL(
    count,
    (index) => `lookup(${index})`,
    'found'
  );
  const javascript = shader
    .replace(/1u\s*<<\s*\(/g, '2 ** (')
    .replace(/>>=/g, '>>>=')
    .replace(/\b(\d+)u\b/g, '$1');
  const run = new Function(
    'lookup',
    'runtimeCount',
    'readCount',
    'min',
    'select',
    'countLeadingZeros',
    javascript + 'return found;'
  );
  return (size: number, predicate: (index: number) => boolean) => {
    const reads: number[] = [];
    let countReads = 0;
    const result = run(
      (index: number) => {
        if (!Number.isInteger(index) || index < 0 || index >= size)
          throw new Error(`Invalid search read ${index}/${size}`);
        reads.push(index);
        return predicate(index);
      },
      size,
      () => {
        countReads++;
        return size;
      },
      Math.min,
      (a: number, b: number, chooseB: boolean) => (chooseB ? b : a),
      (n: number) => {
        if (!n) throw new Error('Empty search evaluated countLeadingZeros');
        return Math.clz32(n);
      }
    ) as number;
    return { result, reads, countReads };
  };
}

function binaryPartition(count: number, before: (index: number) => boolean) {
  let low = 0,
    high = count;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (before(middle)) low = middle + 1;
    else high = middle;
  }
  return low;
}

describe('fixed-step shader partition search', () => {
  it('matches every partition boundary for arbitrary static and runtime lengths', () => {
    const runtime = generatedSearch('runtimeCount');
    for (let count = 0; count <= 257; count++) {
      const unrolled = generatedSearch(count),
        expectedReads = count ? Math.floor(Math.log2(count)) + 1 : 0;
      for (let prefix = 0; prefix <= count; prefix++) {
        for (const run of [unrolled, runtime]) {
          const actual = run(count, (index) => index < prefix);
          if (actual.result !== prefix || actual.reads.length !== expectedReads)
            throw new Error(
              `Wrong partition ${actual.result}/${prefix}/${count}`
            );
        }
      }
    }
  });

  it('handles u32 boundary sizes without overflowing probes or reading outside the range', () => {
    const runtime = generatedSearch('runtimeCount');
    for (const count of [
      1023,
      1024,
      1025,
      65535,
      65536,
      65537,
      2 ** 31 - 1,
      2 ** 31,
      0xfffffffe,
      0xffffffff,
    ]) {
      const unrolled = generatedSearch(count);
      for (const prefix of [0, 1, Math.floor(count / 2), count - 1, count]) {
        expect(unrolled(count, (index) => index < prefix).result).toBe(prefix);
        expect(runtime(count, (index) => index < prefix).result).toBe(prefix);
      }
    }
  });

  it('preserves repeated CDF values, zero-PDF bins, endpoints and saturated predecessors', () => {
    const runtime = generatedSearch('runtimeCount');
    const choices = [-1, -0, 0, 0.125, 0.25, 0.5, 0.75, 0.99999994, 1, 2, NaN];
    const visit = (values: number[], first: number) => {
      for (const choice of choices) {
        const upper = binaryPartition(
          values.length,
          (index) => values[index] <= choice
        );
        expect(
          runtime(values.length, (index) => values[index] <= choice).result
        ).toBe(upper);
        const saturatedCount = Math.max(0, values.length - 1);
        expect(
          runtime(saturatedCount, (index) => values[index] <= choice).result
        ).toBe(Math.min(upper, saturatedCount));
        expect(
          runtime(saturatedCount, (index) => values[index + 1] <= choice).result
        ).toBe(Math.max(0, upper - 1));
      }
      if (values.length === 7) return;
      const alphabet = [0, 0.25, 0.5, 0.75, 1];
      for (let i = first; i < alphabet.length; i++)
        visit([...values, alphabet[i]], i);
    };
    visit([], 0);
  });

  it('retains a strict tuple lower bound and the count sentinel for missing emitters', () => {
    const keys = [
      [0, 0],
      [0, 0],
      [0, 0xffffffff],
      [1, 0],
      [1, 9],
      [0xffffffff, 0xffffffff],
    ];
    const run = generatedSearch(keys.length);
    for (const [object, face] of [
      [0, 0],
      [0, 1],
      [0, 0xffffffff],
      [1, 0],
      [1, 9],
      [2, 0],
      [0xffffffff, 0xfffffffe],
      [0xffffffff, 0xffffffff],
    ]) {
      const before = (index: number) =>
        keys[index][0] < object ||
        (keys[index][0] === object && keys[index][1] < face);
      expect(run(keys.length, before).result).toBe(
        binaryPartition(keys.length, before)
      );
    }
  });

  it('evaluates runtime count once and generates no predicate for a static empty search', () => {
    let generatedPredicates = 0;
    partitionPointWGSL(0, () => {
      generatedPredicates++;
      return 'true';
    });
    expect(generatedPredicates).toBe(0);
    for (const count of [0, 1, 13, 256]) {
      const actual = generatedSearch('readCount()')(count, () => true);
      expect(actual.countReads).toBe(1);
      expect(actual.result).toBe(count);
    }
    expect(generatedSearch('runtimeCount')(0, () => true).reads).toEqual([]);
  });

  it('rejects invalid static sizes and empty runtime expressions', () => {
    for (const count of [-1, 0.5, NaN, Infinity, 2 ** 32])
      expect(() => partitionPointWGSL(count, () => 'true')).toThrow();
    expect(() => partitionPointWGSL('', () => 'true')).toThrow();
    expect(() =>
      partitionPointWGSL(1, () => 'true', 'invalid result')
    ).toThrow();
  });
});
