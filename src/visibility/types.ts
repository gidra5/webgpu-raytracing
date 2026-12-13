export type VisibilityPoint = readonly [number, number, number];
export type VisibilityQuery = {
  a: VisibilityPoint;
  b: VisibilityPoint;
  radius: number;
  normalA?: VisibilityPoint;
  normalB?: VisibilityPoint;
  /** Required by the direct local path. Supplied by the caller, not discovered. */
  cell?: { plane: number; layer: number; x: number; y: number };
};
export const VisibilityFlag = {
  Incomplete: 1,
  Complex: 2,
  Degenerate: 4,
  Cutout: 8,
  Ambiguous: 16,
  FilteredUnavailable: 32,
  Local: 64,
  Unknown: 128,
} as const;
export type VisibilityResult = {
  visibility: number;
  filteredVisibility: number | null;
  boundaryDistance: number | null;
  signedDistance: number | null;
  gradientA: number[] | null;
  gradientB: number[] | null;
  boundary: {
    cell: number;
    plane: number;
    layer: number;
    x: number;
    y: number;
    a: number[];
    b: number[];
  } | null;
  flags: number;
  referenceVisibility?: number;
};
export type VisibilityDiagnosticsReport = {
  available: boolean;
  reason: string;
  cells: number;
  boundaryCells: number;
  complexCells: number;
  bytes: number;
  buildMs: number;
  queryMs: number;
};
export const emptyVisibilityDiagnostics = (): VisibilityDiagnosticsReport => ({
  available: false,
  reason: 'Disabled',
  cells: 0,
  boundaryCells: 0,
  complexCells: 0,
  bytes: 0,
  buildMs: 0,
  queryMs: 0,
});
export type VisibilityGrid = {
  plane: number;
  layer: number;
  width: number;
  height: number;
  first: number;
};

export function visibilityLayout(grids: VisibilityGrid[]) {
  let nodes = 0,
    tiles = 0,
    cells = 0;
  const levels: {
    grid: number;
    width: number;
    height: number;
    offset: number;
    previous: number;
  }[] = [];
  const indexed = grids.map((grid, index) => {
    let width = Math.ceil(grid.width / 8),
      height = Math.ceil(grid.height / 8);
    if (
      ![grid.width, grid.height, grid.first].every(Number.isSafeInteger) ||
      grid.width < 1 ||
      grid.height < 1 ||
      grid.first !== cells
    )
      throw Error('Visibility grids must be positive, contiguous cell ranges.');
    cells += grid.width * grid.height;
    const base = nodes,
      tile = tiles;
    tiles += width * height;
    let previous = 0;
    for (;;) {
      const offset = nodes;
      levels.push({ grid: index, width, height, offset, previous });
      nodes += width * height;
      previous = offset;
      if (width === 1 && height === 1) break;
      width = Math.ceil(width / 2);
      height = Math.ceil(height / 2);
    }
    return { ...grid, base, tile, root: nodes - 1 };
  });
  return { grids: indexed, levels, cells, nodes, tiles };
}
