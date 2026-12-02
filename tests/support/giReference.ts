/** Independent scalar oracle. RGB solves are three independent copies. */
export type System = { source: number[]; transport: number[][] };
export function randomStream(seed = 13) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed + 0.5) / 4294967296;
  };
}
export function alpha(updates: number, gain = 1, offset = 4, exponent = 0.75) {
  return Math.min(1, gain / (updates + offset) ** exponent);
}
export function residual(system: System, b: number[], i: number) {
  return (
    system.source[i] +
    system.transport[i].reduce((s, t, j) => s + t * b[j], 0) -
    b[i]
  );
}
/** Select one source, correcting its PMF. Diagonal self-transport is zero. */
export function sampledResidual(
  system: System,
  b: number[],
  i: number,
  pmf: number[],
  u: number
) {
  let j = 0,
    cumulative = pmf[0];
  while (j + 1 < pmf.length && u >= cumulative) cumulative += pmf[++j];
  return system.source[i] + (system.transport[i][j] * b[j]) / pmf[j] - b[i];
}
export function pairCorrection(a: number, c: number, ri: number, rj: number) {
  const product = a * c;
  if (
    ![a, c, ri, rj].every(Number.isFinite) ||
    a < 0 ||
    c < 0 ||
    product >= 0.95
  )
    return { i: ri, j: rj, accelerated: false };
  return {
    i: (ri + a * rj) / (1 - product),
    j: (c * ri + rj) / (1 - product),
    accelerated: true,
  };
}
export function backwardSweep(
  system: System,
  snapshot: number[],
  path: number[],
  counts: number[],
  gather: (values: number[], i: number) => number = (values, i) =>
    residual(system, values, i),
  step: (count: number) => number = alpha
) {
  const local = [...snapshot];
  const touched = new Set<number>();
  for (let edge = path.length - 2; edge >= 0; edge--) {
    const i = path[edge],
      j = path[edge + 1];
    if (i === j) continue;
    // Both residuals use the same state; subsequent pairs see the resulting state.
    const correction = pairCorrection(
      system.transport[i][j],
      system.transport[j][i],
      gather(local, i),
      gather(local, j)
    );
    local[i] += step(counts[i]) * correction.i;
    local[j] += step(counts[j]) * correction.j;
    touched.add(i);
    touched.add(j);
  }
  return [...touched].map((i) => ({ node: i, delta: local[i] - snapshot[i] }));
}

/** Physical-reference mode: matrix entries only precondition pointwise MC errors. */
export function physicalSweep(
  preconditioner: number[][],
  snapshot: number[],
  path: number[],
  counts: number[],
  observations: Map<number, number>,
  probability = 1
) {
  const local = [...snapshot],
    target = [...snapshot];
  for (const [i, value] of observations)
    target[i] += (value - snapshot[i]) / probability;
  const touched = new Set(path);
  if (touched.size === 1) {
    const i = path[0];
    local[i] += alpha(counts[i]) * (target[i] - local[i]);
  } else
    for (let edge = path.length - 2; edge >= 0; edge--) {
      const i = path[edge],
        j = path[edge + 1];
      if (i === j) continue;
      const a = preconditioner[i][j],
        c = preconditioner[j][i];
      const correction = pairCorrection(
        a,
        c,
        target[i] - local[i],
        target[j] - local[j]
      );
      const safety = correction.accelerated ? 1 - Math.sqrt(a * c) : 1;
      local[i] += alpha(counts[i]) * safety * correction.i;
      local[j] += alpha(counts[j]) * safety * correction.j;
    }
  return [...touched].map((node) => ({
    node,
    delta: local[node] - snapshot[node],
  }));
}
/** Progressive GI: observation thinning changes the learning clock, not its step. */
export function progressiveSweep(
  snapshot: number[],
  path: number[],
  counts: number[],
  observations: Map<number, number>
) {
  return [...new Set(path)].flatMap((node) => {
    const value = observations.get(node);
    return value === undefined || !Number.isFinite(value)
      ? []
      : [
          {
            node,
            delta: alpha(counts[node], 1, 1, 0.51) * (value - snapshot[node]),
          },
        ];
  });
}

export function commit(
  snapshot: number[],
  counts: number[],
  paths: { node: number; delta: number }[][]
) {
  const sums = snapshot.map(() => 0),
    contributors = [...sums];
  for (const path of paths) {
    const unique = new Set<number>();
    for (const { node, delta } of path) {
      if (unique.has(node)) throw new Error('One final delta per path/node');
      unique.add(node);
      sums[node] += delta;
      contributors[node]++;
    }
  }
  return {
    values: snapshot.map(
      (b, i) => b + (contributors[i] ? sums[i] / contributors[i] : 0)
    ),
    counts: counts.map((k, i) => k + Number(contributors[i] > 0)),
  };
}
/** Independent dense elimination for the steady solution (I-T)b=source. */
export function solve(system: System) {
  const n = system.source.length;
  const rows = system.transport.map((row, i) => [
    ...row.map((t, j) => Number(i === j) - t),
    system.source[i],
  ]);
  for (let column = 0; column < n; column++) {
    let pivot = column;
    for (let i = column + 1; i < n; i++)
      if (Math.abs(rows[i][column]) > Math.abs(rows[pivot][column])) pivot = i;
    [rows[column], rows[pivot]] = [rows[pivot], rows[column]];
    const diagonal = rows[column][column];
    if (Math.abs(diagonal) < 1e-12) throw new Error('Singular GI system');
    for (let j = column; j <= n; j++) rows[column][j] /= diagonal;
    for (let i = 0; i < n; i++)
      if (i !== column) {
        const scale = rows[i][column];
        for (let j = column; j <= n; j++) rows[i][j] -= scale * rows[column][j];
      }
  }
  return rows.map((row) => row[n]);
}
