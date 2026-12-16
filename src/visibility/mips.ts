import type { GPUContext, PipelineBuilder } from '../gpu';
import {
  visibilityLayout,
  type VisibilityGrid,
  type VisibilityQuery,
} from './types';
import { visibilityMipWGSL, mipProgram, type MipBuild } from './mipShader';
import { footprintStackWGSL } from '../shaders/footprintStack';
import { footprintResolveWGSL } from './mipFootprints';
import { mipCoverageWGSL } from './mipCoverage';
import { mipAlignmentWGSL } from './mipAlignment';
import { mipRegionsWGSL } from './mipRegions';
import { mipPairsWGSL } from './mipPairs';
import { mipFallbackWGSL } from './mipFallback';
import { visibilityMipQueryWGSL } from './mipQuery';

export type MipSegment = Pick<
  VisibilityQuery,
  'a' | 'b' | 'normalA' | 'normalB'
>;
export type MipOptions = {
  build?: MipBuild;
  policy?: 'votes' | 'witness' | 'camera' | 'agreement' | 'probe';
  /** Test the front triangle alone, or add a bounded front clearance walk. */
  frontOnly?: 'triangle' | 'chord';
  /** Certify two adjacent child intervals separately at a seam. */
  splitIntervals?: boolean;
  guardClear?: boolean;
  bypassLong?: boolean;
  /** Pick A and B inside a random concave front tile, or keep input A. */
  regions?: {
    /** Draw one directed link from the front camera alignment map. */
    alignment?: 'uniform' | 'cosine' | 'squared';
    fixed?: boolean;
    strict?: boolean;
    best?: boolean;
    tries?: number;
    seed?: number;
    reindex?: boolean;
  };
  /** Propose a second front pixel for each world-space seed A. */
  selectPairs?: 'facing' | 'horizon' | 'interval' | 'concave';
  alignEndpoints?: boolean;
  earlyContinuity?: boolean;
  reuseLeaf?: boolean;
  /** Trace uncertain votes, or trace all except verified occlusions. */
  fallback?: 'unknown' | 'blockers';
  /** Collect per-plane votes and closest-hit diagnostics separately. */
  inspect?: boolean;
  reference?: boolean;
  prune?: boolean;
  rebuild?: boolean;
  /** Repeat the complete GPU sequence without CPU gaps in development benchmarks. */
  profileRepeats?: number;
};
export function mipLayout(grids: VisibilityGrid[], build: MipBuild = {}) {
  if (!grids.length)
    throw Error('Visibility mipmaps require multilayer raster geometry.');
  const { cells } = visibilityLayout(grids);
  const planes: { first: number; count: number }[] = [];
  grids.forEach(({ plane, layer }, i) => {
    if (plane === planes.length) planes.push({ first: i, count: 0 });
    if (plane !== planes.length - 1 || layer !== planes[plane].count)
      throw Error('Expected ordered layers for each projection.');
    planes[plane].count++;
  });
  const rows: number[] = [];
  const levels = [{ first: 0, count: cells }];
  let nodes = 0;
  for (const g of grids) rows.push(g.first, g.width, g.height, g.plane);
  // Pack by level so all projections share one dispatch. A grid past its
  // root contributes zero entries and shares the next grid's offset.
  const longest = Math.max(...grids.map((g) => Math.max(g.width, g.height)));
  for (let scale = 2; scale / 2 < longest; scale *= 2) {
    const first = nodes;
    for (const g of grids) {
      const w = Math.ceil(g.width / scale),
        h = Math.ceil(g.height / scale);
      rows.push(nodes, w, h, g.plane);
      if (Math.max(g.width, g.height) > scale / 2) nodes += w * h;
    }
    levels.push({ first, count: nodes - first });
  }

  // One persistent descriptor per dispatched 8x8 block, appended after
  // the grid descriptors. No per-frame CPU lists or additional bindings.
  const b = mipProgram(build);
  const tiles = levels.map((_, l) => {
    const first = rows.length / 4;
    if (b.addressed && (l === 0 ? !b.fused : !b.multi || (l - 1) % 3 === 0)) {
      grids.forEach((g, index) => {
        const scale = 2 ** l;
        if (l && Math.max(g.width, g.height) <= scale / 2) return;
        for (let y = 0; y * scale < g.height; y += 8)
          for (let x = 0; x * scale < g.width; x += 8)
            rows.push(index, x, y, 0);
      });
    }
    return { first, count: rows.length / 4 - first };
  });
  return {
    tiles,
    cells,
    nodes,
    planes,
    levels,
    rows: new Uint32Array(rows),
    grids: grids.length,
  };
}

export function createVisibilityMips(
  gpu: GPUContext,
  geometry: (x: PipelineBuilder) => string,
  instances: readonly { triangles: number }[]
) {
  const device = gpu.device;
  const tileCapacity = 131072;
  let current: ReturnType<typeof allocate> | undefined;
  function release() {
    current?.owned.forEach((b) => b.destroy());
    current = undefined;
  }
  function invalidate() {
    if (current) current.built = false;
  }
  function buffer(
    bytes: number,
    label: string,
    usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
  ) {
    const size = Math.max(32, bytes);
    if (
      size >
      Math.min(
        device.limits.maxBufferSize,
        device.limits.maxStorageBufferBindingSize
      )
    )
      throw Error(label + ' exceeds device limits.');
    return gpu.tagResource(
      device.createBuffer({ size, label, usage }),
      'diagnostics'
    );
  }
  function allocate(
    grids: VisibilityGrid[],
    key: string,
    b: ReturnType<typeof mipProgram>,
    noMaps: boolean
  ) {
    const layout = mipLayout(grids, b),
      owned: GPUBuffer[] = [];
    const offsets = layout.rows.length / 4;
    let triangles = 0;
    if (b.source === 'triangle' || b.conservative || b.footprints) {
      const rows = new Uint32Array(layout.rows.length + 4 * instances.length);
      rows.set(layout.rows);
      instances.forEach((instance, i) => {
        rows[4 * (offsets + i)] = triangles;
        triangles += instance.triangles;
      });
      layout.rows = rows;
    }
    const make = (...args: Parameters<typeof buffer>) => {
      const b = buffer(...args);
      owned.push(b);
      return b;
    };
    try {
      const leaves = make(
        b.source === 'triangle'
          ? triangles * 16
          : b.direct
            ? 32
            : layout.cells * (b.source === 'compact' ? 8 : 16),
        'Visibility plane equations',
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
      );
      const nodes = make(
        noMaps ? 32 : layout.nodes * (b.packed ? 24 : 32),
        'Visibility mip bounds and masks',
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
      );
      const rows = make(
        layout.rows.byteLength,
        'Visibility mip addressing',
        GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_DST |
          GPUBufferUsage.COPY_SRC
      );
      const batches = b.footprints
        ? layout.planes.map(({ first, count }, plane) => {
            const start = grids[first].first;
            return {
              plane,
              start,
              count: (grids[first + count]?.first ?? layout.cells) - start,
            };
          })
        : [];
      const params = make(
        (layout.levels.length + 1 + batches.length) * 256,
        'Visibility mip parameters',
        GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      );
      const entries = new Uint32Array(
        (layout.levels.length + (b.footprints ? 1 + batches.length : 0)) * 64
      );
      for (const { plane, start, count } of batches)
        entries.set(
          [plane, count, start, 0],
          (layout.levels.length + 1 + plane) * 64
        );
      const largest = Math.max(0, ...batches.map((p) => p.count));
      // Tile records are aligned to 8 bytes after the job and stripe counters.
      const listHeader = 8 + 256 * 4 + 65536 * 16;
      const usage =
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST;
      const patches = b.footprints
        ? {
            batches,
            listHeader,
            stats: {
              attempts: 0,
              dropped: 0,
              frontDropped: 0,
              peakPerStripe: 0,
            },
            list: make(
              listHeader + largest * 4,
              'Footprint list heads and tiles',
              usage
            ),
            fragments: make(
              Math.ceil((largest * b.listCapacity) / 256) * 256 * 8,
              'Footprint triangle links'
            ),
            alt: make(layout.cells * 16, 'Footprint joined planes', usage),
            gap: make(
              (layout.cells + layout.nodes) * 8,
              'Footprint depth windows',
              usage
            ),
          }
        : undefined;
      (b.addressed ? layout.tiles : layout.levels).forEach(
        ({ first, count }, l) => entries.set([first, count, l, 0], l * 64)
      );
      device.queue.writeBuffer(rows, 0, layout.rows);
      device.queue.writeBuffer(params, 0, entries);
      return {
        owned,
        key,
        patches,
        layout,
        leaves,
        coverage: b.conservative
          ? make(
              grids[0].width * grids[0].height * 4 +
                (b.conservative === 'clipped' ? 4 + tileCapacity * 8 : 0),
              'Visibility conservative coverage',
              GPUBufferUsage.STORAGE |
                GPUBufferUsage.COPY_DST |
                GPUBufferUsage.COPY_SRC
            )
          : undefined,
        nodes,
        rows,
        params,
        built: false,
        regions: undefined as GPUBuffer | undefined,
        indexed: undefined as string | undefined,
        links: undefined as GPUBuffer | undefined,
        triangles,
        offsets,
      };
    } catch (e) {
      owned.forEach((b) => b.destroy());
      throw e;
    }
  }
  async function query(
    grids: VisibilityGrid[],
    native: boolean,
    queries: readonly MipSegment[],
    options: MipOptions = {}
  ) {
    if (!queries.length) throw Error('Supply at least one visibility segment.');
    const policy = { votes: 0, witness: 1, camera: 2, agreement: 3, probe: 4 }[
      options.policy ?? 'votes'
    ];
    if (options.inspect && (options.reference || policy))
      throw Error(
        'Inspect raw votes separately from policy or any-hit queries.'
      );
    const regions = options.regions;
    const pair = options.selectPairs || regions;
    const alignment = regions?.alignment;
    const indexKey = alignment
      ? alignment + ':' + !!options.splitIntervals + ':' + !!options.guardClear
      : 'region:' + !!regions?.strict;
    if (
      alignment &&
      (regions?.fixed ||
        regions?.strict ||
        regions?.best ||
        regions?.tries !== undefined)
    )
      throw Error('Alignment selects a single weighted link.');
    const tries = regions?.tries ?? 1;
    if (
      regions &&
      (options.selectPairs ||
        !Number.isInteger(tries) ||
        tries < 1 ||
        tries > 128)
    )
      throw Error('Select one pair method and 1 to 128 attempts.');
    const front = grids[0];
    const levels = regions
      ? Math.min(5, Math.ceil(Math.log2(Math.max(front.width, front.height))))
      : 0;
    let regionTiles = 0;
    for (let l = 1; l <= levels; l++)
      regionTiles +=
        Math.ceil(front.width / 2 ** l) * Math.ceil(front.height / 2 ** l);
    if (alignment && regionTiles * 4 * 255 > 0xffffffff)
      throw Error('Alignment weights exceed the 32-bit sampling range.');
    const words = Math.max(1, Math.ceil(regionTiles / 32));
    if (
      pair &&
      (options.frontOnly ||
        options.fallback ||
        options.reference ||
        options.inspect)
    )
      throw Error('Validate constructed pairs in a separate segment query.');
    if (
      options.inspect &&
      (options.frontOnly || options.guardClear || options.bypassLong)
    )
      throw Error('Inspect raw votes separately from routing.');
    if (
      options.build?.conservative &&
      (options.frontOnly || options.selectPairs || (regions && !alignment))
    )
      throw Error(
        'Conservative coverage supports forward camera chords and alignment links.'
      );
    if (options.build?.footprints && (options.frontOnly || options.guardClear))
      throw Error(
        'Footprint maps use hierarchical queries without a front walk.'
      );
    const noMaps = !!options.frontOnly;
    const b = mipProgram(noMaps ? { direct: true } : (options.build ?? {}));
    if (!native && (b.source === 'depth' || b.source === 'triangle'))
      throw Error('Depth and triangle maps require multiview geometry.');
    if (
      options.fallback &&
      (options.inspect ||
        (options.fallback === 'blockers' && !policy && !noMaps))
    )
      throw Error(
        'Fallback requires query mode and verified crossings for blockers-only reuse.'
      );
    const key = JSON.stringify([native, grids, b, noMaps]);
    const scratch: GPUBuffer[] = [];
    const fresh = current?.key !== key;
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let inputs!: GPUBuffer, output!: GPUBuffer, read!: GPUBuffer;
    let queue: GPUBuffer | undefined, args: GPUBuffer | undefined;
    const statsOffset = queries.length * 16 + (alignment ? 4 : 0);
    let failure: unknown;
    try {
      if (fresh) {
        release();
        current = allocate(grids, key, b, noMaps);
      }
      if (regions && !current!.regions) {
        current!.regions = buffer(
          words * 8,
          'Visibility region index',
          GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
        );
        current!.owned.push(current!.regions);
      }
      if (alignment && !current!.links) {
        current!.links = buffer(
          regionTiles * 4,
          'Visibility alignment map',
          GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
        );
        current!.owned.push(current!.links);
      }
      inputs = buffer(queries.length * 64, 'Visibility segment inputs');
      scratch.push(inputs);
      output = buffer(
        queries.length * 16,
        'Visibility segment votes',
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
      );
      scratch.push(output);
      read = device.createBuffer({
        size:
          statsOffset +
          (current!.patches && (!current!.built || options.rebuild)
            ? current!.patches.batches.length * 1024
            : 0),
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      scratch.push(read);
      if (options.fallback) {
        queue = buffer(4 * (queries.length + 1), 'Mip fallback indices');
        scratch.push(queue);
        args = buffer(
          16,
          'Mip fallback dispatch',
          GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE
        );
        scratch.push(args);
      }
    } catch (e) {
      failure = e;
    }
    const errors = await Promise.all([
      device.popErrorScope(),
      device.popErrorScope(),
    ]);
    try {
      const issue = failure ?? errors.find(Boolean);
      if (issue) {
        if (fresh) release();
        throw Error('Visibility mip allocation failed. ' + String(issue));
      }
      const maps = current!;
      const { leaves, nodes, params, rows, layout, owned } = maps;
      const input = new Float32Array(queries.length * 16);
      queries.forEach((q, i) => {
        const vecs = [q.a, q.b, q.normalA, q.normalB];
        vecs.forEach((p, j) => {
          if (!p) return;
          const len = j < 2 ? 1 : Math.hypot(...p) || 1;
          input.set([p[0] / len, p[1] / len, p[2] / len], 16 * i + 4 * j);
        });
      });
      if (!input.every(Number.isFinite))
        throw Error('Nonfinite visibility coordinates.');
      device.queue.writeBuffer(inputs, 0, input);
      device.queue.writeBuffer(
        params,
        layout.levels.length * 256,
        new Uint32Array([
          policy,
          queries.length,
          Number(!!options.alignEndpoints),
          Number(options.prune !== false),
        ])
      );
      const patches = maps.patches;
      const shader = (x: PipelineBuilder) => `${geometry(x)}
    struct VDSurface{position:vec3f,face:u32,normal:vec3f,object:u32,valid:u32,cutout:u32}
    const VM_OFFSETS=${maps.offsets}u;
    const VM_OBJECTS=${instances.length}u;
    const VM_TRIANGLES=${maps.triangles}u;
    const VM_SPLIT=${!!options.splitIntervals};
    const VM_EARLY=${!!options.earlyContinuity};
    const VM_REUSE=${!!options.reuseLeaf};
    const VM_BLOCKERS_ONLY=${options.fallback === 'blockers'};
    const VM_FRONT=${options.frontOnly === 'triangle'};
    const VM_CHORD=${options.frontOnly === 'chord'};
    const VM_BYPASS=${!!options.bypassLong};
    const VM_GUARD=${!!options.guardClear};
    const VM_PAIR_MODE=${options.selectPairs ? { facing: 1, horizon: 2, interval: 3, concave: 4 }[options.selectPairs] : 0}u;
    const VM_VERIFY=${policy !== 0};
    const VM_GRIDS=${layout.grids}u;
    const vmPlanes=array<vec2u,${layout.planes.length}>(${layout.planes.map((p) => 'vec2u(' + p.first + 'u,' + p.count + 'u)').join(',')});
    fn vmViewRange(a:vec3f,b:vec3f)->vec2u{
      ${
        native
          ? `let view=cacheViewOwner(rescueLocal(a),rescueConfig.bounds.xy);
      if view!=cacheViewOwner(rescueLocal(b),rescueConfig.bounds.xy){return vec2u(0);}
      return cacheViewPlaneRanges[view];`
          : 'return vec2u(0,' + layout.planes.length + 'u);'
      }
    }
    const VF_ENABLED=${b.footprints};
    const VF_GEOMETRIC=${b.geometricSeams};
    const VM_CELLS=${layout.cells}u;
    ${visibilityMipWGSL(b, native)}
    ${
      patches
        ? footprintStackWGSL +
          footprintResolveWGSL +
          x.bindVarBuffer('storage', 'vfList:VFList', patches.list) +
          x.bindVarBuffer(
            'storage',
            'vfFragments:array<VFFragment>',
            patches.fragments
          ) +
          x.bindVarBuffer('storage', 'vfAlt:array<VFAlternate>', patches.alt) +
          x.bindVarBuffer('storage', 'vfGap:array<vec2f>', patches.gap) +
          'fn vfWindow(i:u32)->vec2f{return vfGap[i];}'
        : 'fn vfSecondary(cell:u32)->vec2u{return vec2u(MISS_OBJECT);} fn vfWindow(i:u32)->vec2f{return vec2f(-VM_INF,VM_INF);} fn vfPiece(s:VMLeaf,i:u32,xy:vec2f)->VMLeaf{return s;}'
    }
    const VM_CONSERVATIVE=${!!b.conservative};
    const VM_RELATIVE=${b.conservative === 'relative' || b.conservative === 'clipped'};
    const VM_PIXELS=${front.width * front.height}u;
    const VM_CAPACITY=${tileCapacity}u;
    const VM_TIGHT=${b.conservative === 'clipped'};
    const VM_TILED=VM_TIGHT;
    ${maps.coverage ? mipCoverageWGSL + x.bindVarBuffer('storage', 'vmCover:array<atomic<u32>>', maps.coverage) + 'fn vmExtra(cell:u32)->f32{return bitcast<f32>(atomicLoad(&vmCover[cell]));}' : 'fn vmExtra(cell:u32)->f32{return 0.;}'}
    ${visibilityMipQueryWGSL}
    ${options.selectPairs ? mipPairsWGSL : ''}
    ${
      regions
        ? `
      const VM_REGION_LEVELS=${levels}u;
      const VM_REGION_TILES=${regionTiles}u;
      const VM_REGION_WORDS=${words}u;
      const VM_ALIGNMENT=${!!alignment};
      const VM_UNIFORM_LINKS=${alignment === 'uniform'};
      const VM_SQUARED=${alignment === 'squared'};
      const VM_STRICT=${!!regions.strict};
      const VM_FIXED=${!!regions.fixed};
      const VM_BEST=${!!regions.best};
      const VM_REGION_SEED=${(regions.seed ?? 42) >>> 0}u;
      const VM_REGION_TRIES=${tries}u;
      ${mipRegionsWGSL}
      ${alignment ? mipAlignmentWGSL + x.bindVarBuffer('storage', 'vmLinks:array<u32>', maps.links!) : ''}
      ${x.bindVarBuffer('storage', 'vmRegions:array<VMRegionWord>', maps.regions!)}
    `
        : ''
    }
    ${queue && args ? mipFallbackWGSL + x.bindVarBuffer('storage', 'vmQueue:VMQueue', queue) + x.bindVarBuffer('storage', 'vmArgs:vec3u', args) : ''}
    ${x.bindVarBuffer('storage', b.source === 'triangle' ? 'vmLeaves:array<vec4f>' : b.source === 'compact' ? 'vmLeaves:array<vec2u>' : 'vmLeaves:array<VMLeaf>', leaves)}
    ${x.bindVarBuffer('storage', b.packed ? 'vmNodes:array<VMStored>' : 'vmNodes:array<VMNode>', nodes)}
    ${x.bindVarBuffer('read-only-storage', 'vmLayout:array<vec4u>', rows)}
    ${x.bindVarBuffer('uniform', 'vmConfig:VMConfig', params, { size: 16, dynamic: true })}
    ${x.bindVarBuffer('read-only-storage', 'vmInputs:array<VMSegment>', inputs)}
    ${x.bindVarBuffer('storage', 'vmResults:array<vec4u>', output)}`;
      const rebuilt = !noMaps && (!maps.built || !!options.rebuild);
      const encoder = device.createCommandEncoder();
      const passes: Array<() => void> = [];
      const pipelines = new Map<
        string,
        Awaited<ReturnType<typeof gpu.computePipelineAsync>>
      >();
      const dispatch = async (
        entryPoint: string,
        levels: number[],
        customGroups?: number
      ) => {
        if (!levels.length) return;
        const pipeline =
          pipelines.get(entryPoint) ??
          (await gpu.computePipelineAsync({ shader, entryPoint }));
        pipelines.set(entryPoint, pipeline);
        for (const level of levels)
          passes.push(() => {
            const groups =
              customGroups ??
              (entryPoint === 'vmRegionMask' || entryPoint === 'vmAlignmentMap'
                ? words
                : entryPoint === 'vmRegionPrefix'
                  ? 1
                  : entryPoint === 'vmCoverTiles'
                    ? 2048
                    : entryPoint === 'vmTriangles' ||
                        entryPoint === 'vmConservative'
                      ? Math.ceil(maps.triangles / 64)
                      : entryPoint === 'vmReset' || entryPoint === 'vmPrepare'
                        ? 1
                        : b.addressed && level < layout.levels.length
                          ? layout.tiles[level].count
                          : Math.ceil(
                              (layout.levels[level]?.count ?? queries.length) /
                                64
                            ));
            const pass = encoder.beginComputePass({
              label:
                level === 1 && entryPoint === 'vmReduce'
                  ? 'vmFirst'
                  : entryPoint,
            });
            pass.setPipeline(pipeline.pipeline);
            pipeline.bindGroups.forEach((g, i) =>
              pass.setBindGroup(
                i,
                g,
                i === pipeline.bindGroups.length - 1 ? [level * 256] : []
              )
            );
            if (entryPoint === 'vmFallback')
              pass.dispatchWorkgroupsIndirect(args!, 0);
            else
              pass.dispatchWorkgroups(
                Math.min(groups, 65535),
                Math.ceil(groups / 65535)
              );
            pass.end();
          });
      };
      if (rebuilt) {
        if (b.source === 'triangle' && maps.triangles)
          await dispatch('vmTriangles', [0]);
        if (patches) {
          for (const { plane, count } of patches.batches) {
            const config = [layout.levels.length + 1 + plane];
            passes.push(() =>
              encoder.clearBuffer(
                patches.list,
                0,
                patches.listHeader + count * 4
              )
            );
            if (maps.triangles) {
              await dispatch(
                'vfCollect',
                config,
                Math.ceil(maps.triangles / 64)
              );
              await dispatch('vfTiles', config, 2048);
            }
            await dispatch('vfResolve', config, Math.ceil(count / 64));
            // Save reservation counts before the next plane reuses the list.
            // Read them with the ordinary diagnostic results, without a wait.
            passes.push(() =>
              encoder.copyBufferToBuffer(
                patches.list,
                4,
                read,
                statsOffset + plane * 1024,
                1024
              )
            );
          }
        } else if (!b.fused) await dispatch('vmExtract', [0]);
        await dispatch(
          'vmReduce',
          layout.levels
            .map((_, i) => i)
            .slice(1)
            .filter((l) => !b.multi || (l - 1) % 3 === 0)
        );
        if (maps.coverage) {
          passes.push(() => encoder.clearBuffer(maps.coverage!));
          if (maps.triangles) await dispatch('vmConservative', [0]);
          if (b.conservative === 'clipped') await dispatch('vmCoverTiles', [0]);
        }
      }
      const reindex =
        regions && (rebuilt || regions.reindex || maps.indexed !== indexKey);
      if (reindex) {
        await dispatch(alignment ? 'vmAlignmentMap' : 'vmRegionMask', [
          layout.levels.length,
        ]);
        await dispatch('vmRegionPrefix', [layout.levels.length]);
      }
      await dispatch(
        regions
          ? alignment
            ? 'vmLinkPairs'
            : 'vmRegionPairs'
          : pair
            ? 'vmPairs'
            : options.inspect
              ? 'vmInspect'
              : 'vmQuery',
        [layout.levels.length]
      );
      if (options.fallback)
        for (const entry of ['vmReset', 'vmCompact', 'vmPrepare', 'vmFallback'])
          await dispatch(entry, [layout.levels.length]);
      if (options.reference)
        await dispatch('vmReference', [layout.levels.length]);
      const repeats = import.meta.env.DEV ? (options.profileRepeats ?? 1) : 1;
      if (!Number.isInteger(repeats) || repeats < 1 || repeats > 16)
        throw Error('Invalid GPU profiling repeat count.');
      for (let n = 0; n < repeats; n++) for (const pass of passes) pass();
      encoder.copyBufferToBuffer(output, 0, read, 0, queries.length * 16);
      if (alignment)
        encoder.copyBufferToBuffer(
          maps.regions!,
          words * 8 - 4,
          read,
          queries.length * 16,
          4
        );
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      if (gpu.lostReason) throw Error(gpu.lostReason);
      const raw = new Uint32Array(read.getMappedRange());
      const totalWeight = alignment ? raw[queries.length * 4] : 0;
      const results = queries.map((_, i) => {
        const original = raw[4 * i] & 3;
        const traced = options.fallback ? (raw[4 * i] >> 2) & 3 : 0;
        const vote = traced || original;
        const hit = raw[4 * i + 3];
        return {
          details: options.inspect
            ? {
                votes: raw[4 * i] >>> 2,
                closest:
                  hit & 32
                    ? {
                        face: raw[4 * i + 2],
                        object: hit >>> 6,
                        fraction: new Float32Array(
                          raw.buffer,
                          16 * i + 4,
                          1
                        )[0],
                        represented: hit & 31,
                      }
                    : null,
              }
            : undefined,
          pair:
            pair && original
              ? {
                  from: raw[4 * i + 1],
                  to: raw[4 * i + 2],
                  distance: hit,
                  probability: alignment
                    ? (raw[4 * i] >>> 2) / (2 * totalWeight)
                    : undefined,
                }
              : undefined,
          visibility: pair ? null : vote === 1 ? 1 : vote === 2 ? 0 : null,
          traced: !!traced,
          conflict: original === 3,
          skipped: pair ? 0 : raw[4 * i + 1],
          layers: pair ? 0 : raw[4 * i + 2],
          referenceVisibility: options.reference ? raw[4 * i + 3] : undefined,
        };
      });
      if (rebuilt && patches) {
        const capacity = patches.fragments.size / (8 * 256);
        let attempts = 0,
          dropped = 0,
          frontDropped = 0,
          peakPerStripe = 0;
        raw.subarray(statsOffset / 4).forEach((count, i) => {
          attempts += count;
          peakPerStripe = Math.max(peakPerStripe, count);
          const excess = Math.max(0, count - capacity);
          dropped += excess;
          if (i < 256) frontDropped += excess;
        });
        patches.stats = { attempts, dropped, frontDropped, peakPerStripe };
      }
      read.unmap();
      maps.built = true;
      if (rebuilt) maps.indexed = undefined;
      if (regions) maps.indexed = indexKey;
      return {
        results,
        rebuilt,
        totalWeight,
        regionTiles,
        regionWords: regions ? words : 0,
        triangles: maps.triangles,
        coverageBytes: maps.coverage?.size ?? 0,
        footprintStats: patches?.stats,
        footprintBytes: patches
          ? patches.list.size +
            patches.fragments.size +
            patches.alt.size +
            patches.gap.size
          : 0,
        scratchBytes: (queue?.size ?? 0) + (args?.size ?? 0),
        bytes: owned.reduce((s, b) => s + b.size, 0),
        cells: layout.cells,
        nodes: noMaps ? 0 : layout.nodes,
        projections: layout.planes.length,
      };
    } finally {
      scratch.forEach((b) => b.destroy());
    }
  }
  return { query, release, invalidate };
}
