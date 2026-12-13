import type { GPUContext, PipelineBuilder } from '../gpu';
import { visibilityShader } from './shader';
import { localVisibilityShader } from './localShader';
import { createVisibilityOverlay } from './overlay';
import {
  rasterVisibilityBytes,
  snapshotRasterVisibility,
  type VisibilityRasterProvider,
} from './rasterMaps';
import {
  emptyVisibilityDiagnostics,
  visibilityLayout,
  type VisibilityGrid,
  type VisibilityQuery,
  type VisibilityResult,
} from './types';

/** Optional diagnostics. Hierarchy builds read back populations; local models
 * are raster attachments and need no post-raster construction or build sync. */
export function createVisibilityDiagnostics(
  gpu: GPUContext,
  geometry: (x: PipelineBuilder) => string,
  mode: 'hierarchy' | 'local' = 'hierarchy',
  raster?: VisibilityRasterProvider
) {
  const device = gpu.device;
  let resources: ReturnType<typeof allocate> | undefined;
  let stamp = '',
    disposed = false,
    generation = 0;
  let report = emptyVisibilityDiagnostics();
  const overlay = createVisibilityOverlay(gpu, mode === 'local');
  function buffer(bytes: number, label: string, usage = 0) {
    if (
      !Number.isSafeInteger(bytes) ||
      bytes < 0 ||
      bytes >
        Math.min(
          device.limits.maxBufferSize,
          device.limits.maxStorageBufferBindingSize
        )
    )
      throw Error(`${label} exceeds the device buffer limit.`);
    return gpu.tagResource(
      device.createBuffer({
        label,
        size: Math.max(16, bytes),
        usage:
          GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_SRC |
          GPUBufferUsage.COPY_DST |
          usage,
      }),
      'diagnostics'
    );
  }
  function allocate(grids: VisibilityGrid[]) {
    const layout = visibilityLayout(grids),
      owned: GPUBuffer[] = [];
    const make = (bytes: number, label: string, usage = 0) => {
      const b = buffer(bytes, label, usage);
      owned.push(b);
      return b;
    };
    try {
      const cells = make(
        mode === 'local' ? 16 : layout.cells * 4,
        'Visibility cell states and boundary indices'
      );
      const nodes = make(
        mode === 'local' ? 16 : layout.nodes * 64,
        'Visibility surface and boundary hierarchy'
      );
      const header = make(16, 'Visibility boundary population');
      const configs = make(
        mode === 'local' ? 256 : (layout.levels.length + 2) * 256,
        'Visibility build parameters',
        GPUBufferUsage.UNIFORM
      );
      const values = new Uint32Array(configs.size / 4);
      if (mode !== 'local')
        layout.levels.forEach((l, i) => values.set([0, i, l.grid, 0], i * 64));
      device.queue.writeBuffer(configs, 0, values);
      const edges = make(64, 'Visibility boundary binding placeholder');
      return {
        layout,
        cells,
        nodes,
        header,
        configs,
        edges,
        owned,
        inputs: edges,
        output: edges,
        count: 0,
        abort: new AbortController(),
        buildPipelines: new Map<
          string,
          Awaited<ReturnType<GPUContext['computePipelineAsync']>>
        >(),
      };
    } catch (error) {
      owned.forEach((b) => b.destroy());
      throw error;
    }
  }
  async function read(buffer: GPUBuffer, bytes: number) {
    const staging = device.createBuffer({
      size: Math.max(4, bytes),
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
      const e = device.createCommandEncoder();
      e.copyBufferToBuffer(buffer, 0, staging, 0, bytes);
      device.queue.submit([e.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      return staging.getMappedRange().slice(0, bytes);
    } finally {
      staging.destroy();
    }
  }
  function program(r: NonNullable<typeof resources>) {
    return (
      x: PipelineBuilder
    ) => `${geometry(x)}${visibilityShader(r.layout)}${mode === 'local' ? localVisibilityShader(r.layout) : ''}
      ${x.bindVarBuffer('storage', 'vdCells:array<u32>', r.cells)}
      ${x.bindVarBuffer('storage', 'vdEdges:array<VDBoundary>', r.edges)}
      ${x.bindVarBuffer('storage', 'vdNodes:array<VDNode>', r.nodes)}
      ${x.bindVarBuffer('storage', 'vdHeader:VDHeader', r.header)}
      ${x.bindVarBuffer('uniform', 'vdConfig:VDConfig', r.configs, { size: 16, dynamic: true })}
      ${x.bindVarBuffer('read-only-storage', 'vdQueries:array<VDQuery>', r.inputs)}
      ${x.bindVarBuffer('storage', 'vdResults:array<VDResult>', r.output)}
      `;
  }
  async function dispatch(
    r: NonNullable<typeof resources>,
    encoder: GPUCommandEncoder,
    entry: string,
    count: number,
    offset = 0
  ) {
    if (!count) return;
    // Reuse both native pipelines and bind groups across the many mip passes.
    // Query bindings are rebuilt because their batch buffers change per call.
    const reusable = ['vdBuildBase', 'vdReduce'].includes(entry);
    let pipeline = reusable ? r.buildPipelines.get(entry) : undefined;
    if (!pipeline) {
      pipeline = await gpu.computePipelineAsync(
        { shader: program(r), entryPoint: entry },
        undefined,
        undefined,
        r.abort.signal
      );
      if (reusable) r.buildPipelines.set(entry, pipeline);
    }
    const groups = Math.ceil(count / 64),
      pass = encoder.beginComputePass({ label: entry });
    pass.setPipeline(pipeline.pipeline);
    pipeline.bindGroups.forEach((g, i) =>
      pass.setBindGroup(
        i,
        g,
        // The binding builder retains dynamic bindings even when a kernel
        // does not read their uniforms. Every entry must supply this offset.
        i === pipeline!.bindGroups.length - 1 ? [offset] : []
      )
    );
    pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535));
    pass.end();
  }
  function clear(releaseOverlay = true) {
    generation++;
    resources?.abort.abort();
    resources?.owned.forEach((b) => b.destroy());
    resources = undefined;
    if (releaseOverlay) overlay.dispose();
    stamp = '';
    report = emptyVisibilityDiagnostics();
  }
  async function update(grids: VisibilityGrid[], key: string) {
    if (disposed) throw Error('Visibility diagnostics disposed.');
    if (stamp === key && resources && report.available) return { ...report };
    if (
      mode !== 'local' ||
      !resources ||
      JSON.stringify(
        resources.layout.grids.map(
          ({ plane, layer, width, height, first }) => ({
            plane,
            layer,
            width,
            height,
            first,
          })
        )
      ) !== JSON.stringify(grids)
    )
      clear(false);
    else {
      stamp = '';
      report.available = false;
      resources.count = 0;
    }
    const epoch = generation;
    let start = 0;
    let scopesOpen = false;
    const finishScopes = async () => {
      scopesOpen = false;
      const errors = await Promise.all([
        device.popErrorScope(),
        device.popErrorScope(),
      ]);
      const error = errors.find((e) => e !== null);
      if (error) throw Error(error.message);
    };
    try {
      if (!grids.length)
        throw Error(
          'Visibility diagnostics require the adaptive perspective geometry maps.'
        );
      // Exclude previously submitted rendering from diagnostic build latency.
      if (mode !== 'local') await device.queue.onSubmittedWorkDone();
      start = performance.now();
      if (disposed || epoch !== generation)
        throw new DOMException('Visibility rebuild superseded.', 'AbortError');
      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('validation');
      scopesOpen = true;
      const r = mode === 'local' && resources ? resources : allocate(grids);
      resources = r;
      if (mode === 'local') {
        if (!raster?.supported())
          throw Error(
            'Raster local visibility requires subgroups, six color targets, and 88 color bytes per sample.'
          );
        r.abort.signal.throwIfAborted();
        if (disposed || epoch !== generation)
          throw new DOMException(
            'Visibility rebuild superseded.',
            'AbortError'
          );
        await finishScopes();
        stamp = key;
        report = {
          available: true,
          reason:
            'Built in G-buffer rasterization; counts are collected only by explicit snapshots.',
          cells: r.layout.cells,
          boundaryCells: -1,
          complexCells: -1,
          bytes:
            [
              ...new Set([
                r.cells,
                r.nodes,
                r.header,
                r.configs,
                r.edges,
                r.inputs,
                r.output,
              ]),
            ].reduce((n, b) => n + b.size, 0) +
            rasterVisibilityBytes(raster.sources()),
          buildMs: performance.now() - start,
          queryMs: 0,
        };
        return { ...report };
      }
      let encoder = device.createCommandEncoder();
      await dispatch(r, encoder, 'vdClassify', r.layout.cells);
      r.abort.signal.throwIfAborted();
      device.queue.submit([encoder.finish()]);
      const population = new Uint32Array(await read(r.header, 16));
      if (disposed || epoch !== generation)
        throw new DOMException('Visibility rebuild superseded.', 'AbortError');
      await finishScopes();
      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('validation');
      scopesOpen = true;
      r.edges = buffer(
        Math.max(64, population[0] * 64),
        'Visibility boundary records'
      );
      r.owned.push(r.edges);
      device.queue.writeBuffer(r.header, 0, new Uint32Array(4));
      encoder = device.createCommandEncoder();
      await dispatch(r, encoder, 'vdScatter', r.layout.cells);
      for (let i = 0; i < r.layout.levels.length; i++) {
        const l = r.layout.levels[i];
        await dispatch(
          r,
          encoder,
          l.offset === r.layout.grids[l.grid].base ? 'vdBuildBase' : 'vdReduce',
          l.width * l.height,
          i * 256
        );
      }
      r.abort.signal.throwIfAborted();
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      if (disposed || epoch !== generation)
        throw new DOMException('Visibility rebuild superseded.', 'AbortError');
      await finishScopes();
      stamp = key;
      report = {
        available: true,
        reason: '',
        cells: r.layout.cells,
        boundaryCells: population[0],
        complexCells: population[1],
        bytes: r.owned.reduce((n, b) => n + b.size, 0),
        buildMs: performance.now() - start,
        queryMs: 0,
      };
      return { ...report };
    } catch (error) {
      if (scopesOpen) {
        try {
          await finishScopes();
        } catch (allocationError) {
          error = allocationError;
        }
      }
      if (epoch === generation) {
        clear();
        report.reason = String(error);
      }
      return { ...report };
    }
  }
  async function query(
    queries: readonly VisibilityQuery[],
    reference = false
  ): Promise<VisibilityResult[]> {
    const r = resources,
      epoch = generation;
    if (!r || !report.available)
      throw Error(report.reason || 'Visibility diagnostics unavailable.');
    for (const q of queries) {
      if (mode === 'local') {
        const c = q.cell;
        const grid =
          c &&
          r.layout.grids.find(
            (g) => g.plane === c.plane && g.layer === c.layer
          );
        if (
          !c ||
          !grid ||
          !Number.isInteger(c.x) ||
          !Number.isInteger(c.y) ||
          c.x < 0 ||
          c.y < 0 ||
          c.x >= grid.width ||
          c.y >= grid.height
        )
          throw Error(
            'Direct visibility query requires a valid plane/layer/cell address.'
          );
      }
      if (
        !Number.isFinite(Math.fround(q.radius)) ||
        q.radius < 0 ||
        [
          q.a,
          q.b,
          ...(q.normalA ? [q.normalA] : []),
          ...(q.normalB ? [q.normalB] : []),
        ].some((p) => p.length !== 3) ||
        [...q.a, ...q.b, ...(q.normalA ?? []), ...(q.normalB ?? [])].some(
          (v) => !Number.isFinite(Math.fround(v))
        )
      )
        throw Error(
          'Visibility query requires finite endpoints/normals and a nonnegative radius.'
        );
    }
    if (!queries.length) return [];
    if (queries.length > 65535 * 64)
      throw Error('Visibility query batch exceeds dispatch limits.');
    for (const b of [r.inputs, r.output])
      if (b !== r.owned[4]) {
        b.destroy();
        const index = r.owned.indexOf(b);
        if (index >= 0) r.owned.splice(index, 1);
      }
    r.count = 0;
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let allocationFailure: unknown;
    try {
      r.inputs = buffer(queries.length * 64, 'Visibility query inputs');
      r.owned.push(r.inputs);
      r.output = buffer(queries.length * 128, 'Visibility query results');
      r.owned.push(r.output);
    } catch (error) {
      allocationFailure = error;
    }
    const allocationErrors = await Promise.all([
      device.popErrorScope(),
      device.popErrorScope(),
    ]);
    allocationFailure ??= allocationErrors.find((e) => e !== null);
    if (allocationFailure) {
      if (r.inputs !== r.owned[4]) r.inputs.destroy();
      if (r.output !== r.owned[4]) r.output.destroy();
      r.inputs = r.output = r.owned[4];
      throw Error(
        'Visibility query allocation failed: ' + String(allocationFailure)
      );
    }
    r.abort.signal.throwIfAborted();
    const input = new Float32Array(queries.length * 16);
    const inputU = new Uint32Array(input.buffer);
    const normal = (n: readonly number[] | undefined) => {
      const length = n ? Math.hypot(...n) : 0;
      return length ? n!.map((v) => v / length) : [0, 0, 0];
    };
    queries.forEach((q, i) => {
      input.set(
        [
          ...q.a,
          q.radius,
          ...q.b,
          0,
          ...normal(q.normalA),
          0,
          ...normal(q.normalB),
          0,
        ],
        i * 16
      );
      if (mode === 'local') {
        const c = q.cell!;
        const grid = r.layout.grids.find(
          (g) => g.plane === c.plane && g.layer === c.layer
        )!;
        inputU[i * 16 + 7] = grid.first + c.x + c.y * grid.width;
        inputU[i * 16 + 11] = c.x | (c.y << 16);
        inputU[i * 16 + 15] = c.plane | (c.layer << 16);
      }
    });
    device.queue.writeBuffer(r.inputs, 0, input);
    const offset = mode === 'local' ? 0 : r.layout.levels.length * 256;
    device.queue.writeBuffer(
      r.configs,
      offset,
      new Uint32Array([0, 0, 0, queries.length])
    );
    let encoder = device.createCommandEncoder();
    await dispatch(
      r,
      encoder,
      mode === 'local' ? 'vlQuery' : 'vdQuery',
      queries.length,
      offset
    );
    const start = performance.now();
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    report.queryMs = performance.now() - start;
    // Oracle timing/work is deliberately excluded from approximate query cost.
    if (reference) {
      encoder = device.createCommandEncoder();
      await dispatch(r, encoder, 'vdReference', queries.length, offset);
      device.queue.submit([encoder.finish()]);
    }
    const bytes = await read(r.output, queries.length * 128),
      f = new Float32Array(bytes),
      u = new Uint32Array(bytes);
    if (epoch !== generation)
      throw new DOMException('Visibility query superseded.', 'AbortError');
    r.count = queries.length;
    report.bytes =
      r.cells.size +
      r.nodes.size +
      r.header.size +
      r.configs.size +
      r.edges.size +
      r.owned[4].size +
      r.inputs.size +
      r.output.size;
    if (mode === 'local')
      report.bytes =
        [
          ...new Set([
            r.cells,
            r.nodes,
            r.header,
            r.configs,
            r.edges,
            r.inputs,
            r.output,
          ]),
        ].reduce((n, b) => n + b.size, 0) +
        rasterVisibilityBytes(raster?.sources() ?? []);
    return queries.map((_, i) => {
      const at = i * 32,
        flags = u[at + 3],
        cell = u[at + 20],
        grid = r.layout.grids.find(
          (g) => cell >= g.first && cell < g.first + g.width * g.height
        );
      return {
        visibility: f[at],
        filteredVisibility: flags & 32 ? null : f[at + 1],
        boundaryDistance: f[at + 2] < 3e38 ? f[at + 2] : null,
        signedDistance: grid && !(flags & 4) ? f[at + 24] : null,
        gradientA: flags & 32 ? null : Array.from(f.slice(at + 4, at + 7)),
        gradientB: flags & 32 ? null : Array.from(f.slice(at + 8, at + 11)),
        flags,
        boundary: grid
          ? {
              cell,
              plane: grid.plane,
              layer: grid.layer,
              x: (cell - grid.first) % grid.width,
              y: Math.floor((cell - grid.first) / grid.width),
              a: Array.from(f.slice(at + 12, at + 15)),
              b: Array.from(f.slice(at + 16, at + 19)),
            }
          : null,
        ...(reference ? { referenceVisibility: f[at + 27] } : {}),
      };
    });
  }
  async function snapshot() {
    const r = resources;
    if (!r || !report.available) throw Error(report.reason);
    if (mode === 'local') {
      const { states, models, boundaries } = await snapshotRasterVisibility(
        gpu,
        r.layout.grids,
        raster!.sources(),
        raster!.planes()
      );
      report.boundaryCells = boundaries.length / 16;
      report.complexCells = Array.from(states).filter((s) => s === 2).length;
      return {
        grids: r.layout.grids,
        states,
        boundaries,
        models,
        report: { ...report },
      };
    }
    return {
      grids: r.layout.grids,
      states: new Uint32Array(await read(r.cells, r.layout.cells * 4)),
      boundaries: new Float32Array(
        await read(r.edges, report.boundaryCells * 64)
      ),
      report: { ...report },
    };
  }
  return {
    update,
    query,
    snapshot,
    report: () => ({ ...report }),
    current: (key: string) => stamp === key && report.available,
    overlay(
      encoder: GPUCommandEncoder,
      texture: GPUTexture,
      layer: number,
      matrix: ArrayLike<number>
    ) {
      const r = resources;
      if (!r || !report.available) return;
      const grid = r.layout.grids.find(
        (g) => g.plane === 0 && g.layer === layer
      );
      if (grid)
        overlay.draw(
          encoder,
          texture,
          r.cells,
          r.inputs,
          r.output,
          grid,
          r.count,
          matrix,
          mode === 'local'
            ? {
                texture: raster!
                  .sources()
                  .find((s) => s.view === 0 && s.kind === 0)!.texture,
                layer,
              }
            : undefined
        );
    },
    clear,
    dispose() {
      disposed = true;
      clear();
    },
  };
}
