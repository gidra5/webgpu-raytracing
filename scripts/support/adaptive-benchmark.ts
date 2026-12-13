import { GeometryOracle } from './stack-compare';
import { coldBuilds } from './stack-raster';
import { unpackAtlas, compactSlices } from './stack-atlas';
import { clusterScene } from './stack-chunks';
import { labOptions, labSizes, statWords } from './stack-lab';
import { sequentialReference } from './sequential-reference';
import { RASTER_CHUNK_TRIANGLES } from '../../src/rasterChunks';
import { markMode, markLayout } from './adaptive-marks';
import { packRasterAtlas } from '../../src/rasterAtlas';
import { createRoot } from 'solid-js';
import { vec3, quat } from 'gl-matrix';
import {
  adaptiveExperiment,
  depthTuning,
  type AdaptiveMode,
  requirements,
} from './adaptive';
import {
  createAppState,
  ShadingModel,
  type RendererSettings,
} from '../../src/store';
import {
  createGeometryMaps,
  type GeometryMapScene,
} from '../../src/geometryMaps';
import { createAdditionalViewMaps } from '../../src/additionalViewMaps';
import type { GPUContext } from '../../src/gpu';

export type Options = {
  rows: number;
  modes: ('baseline' | AdaptiveMode)[];
  repeat: number;
  metrics: boolean;
  maxMiB: number;
  steps?: number[];
  variants?: string[];
  passDetails?: boolean;
  gpuCompare?: string;
  bandMiB?: number;
  streamVisibility?: boolean;
};

export function cameraPath(steps: number[]) {
  const path = [{ phase: 'cold', x: 0, yaw: 0, inspect: true }];
  if (steps.length) {
    for (const count of steps) {
      if (path.length > 1)
        path.push({ phase: 'cold-' + count, x: 0, yaw: 0, inspect: false });
      for (let i = 1; i <= count; i++) {
        const t = i / count;
        path.push({
          phase: count + '-' + i,
          x: 0.2 * t,
          yaw: 0.04 * t,
          inspect: (i & (i - 1)) === 0 || i === count,
        });
      }
    }
  } else {
    path.push(
      { phase: 'translation', x: 0.025, yaw: 0, inspect: true },
      { phase: 'rotation', x: 0.025, yaw: 0.07, inspect: true },
      { phase: 'rapid', x: 1, yaw: 0.42, inspect: true },
      { phase: 'disocclusion', x: -0.65, yaw: -0.15, inspect: true }
    );
  }
  path.push({ phase: 'stationary', x: 0, yaw: 0, inspect: false });
  return path;
}
type Inputs = {
  gpu: GPUContext;
  errors: string[];
  settings: Partial<RendererSettings>;
  source: Pick<
    import('../../src/scene/gltf').SceneAsset,
    'models' | 'materials'
  >;
  scene: GeometryMapScene;
  camera: { position: number[]; orientation?: number[] };
  inverse: GPUBuffer;
  profiler: any;
  progress: (v: unknown) => Promise<void>;
  sceneId: string;
};

// Collect actual indirect draw arguments outside the timing loop, including
// padded triangle slots in the last chunk of each mesh.
function captureDraws(
  gpu: GPUContext,
  e: GPUCommandEncoder,
  counters: GPUBuffer[]
) {
  const read = gpu.device.createBuffer({
    size: 1024 * 1024,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const start = e.beginRenderPass.bind(e);
  let cursor = 0;
  const spans: { name: string; begin: number; end: number }[] = [];
  e.beginRenderPass = (d) => {
    const pass = start(d),
      draw = pass.drawIndirect.bind(pass),
      end = pass.end.bind(pass);
    const copies: [GPUBuffer, number, number][] = [];
    pass.drawIndirect = (a, i) => {
      copies.push([a, i, 16]);
      draw(a, i);
    };
    pass.end = () => {
      end();
      const begin = cursor;
      for (const [a, i, len] of copies) {
        e.copyBufferToBuffer(a, i, read, cursor, len);
        cursor += len;
      }
      if (cursor > begin)
        spans.push({ name: d.label ?? 'unlabelled', begin, end: cursor });
    };
    return pass;
  };
  return async () => {
    for (const c of counters) {
      e.copyBufferToBuffer(c, 0, read, cursor, c.size);
      cursor += c.size;
    }
    gpu.device.queue.submit([e.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = new Uint32Array(read.getMappedRange());
    let triangles = 0,
      streamOverflows = 0;
    const byPass: Record<string, number> = {};
    for (const { name, begin, end } of spans) {
      let slots = 0;
      for (let i = begin / 4; i < end / 4; i += 4) {
        slots += (data[i] / 3) * data[i + 1];
        if (name.includes('materialize') && data[i + 3] === 0x80000000)
          streamOverflows++;
      }
      triangles += slots;
      byPass[name] = (byPass[name] ?? 0) + slots;
    }
    const rounds: number[][] = [];
    const atlasStats: any[] = [];
    for (const c of counters) {
      const base = cursor - c.size;
      cursor = base;
      if (c.size === statWords * 4) {
        const w = data.slice(base / 4, base / 4 + statWords);
        const hist = Array.from(w.slice(80, 1104));
        while (!hist.at(-1) && hist.length) hist.pop();
        const pct = (p: number) => {
          let sum = 0;
          return hist.findIndex((n) => (sum += n) >= w[0] * p);
        };
        atlasStats.unshift({
          rankError: Array.from(w.slice(1121, 1127)),
          inputChunks: w[1104],
          inputTriangles: w[1105],
          submittedChunks: w[1106],
          submittedTriangles: w[1107],
          projectedBounds: w[1108] + 4294967296 * w[1109],
          degenerate: w[1110],
          emptyBounds: w[1111],
          byMaterial: Array.from(w.slice(1112, 1115)),
          partialPageAttempts: w[1115],
          contended: w[1115] - w[1116],
          maxExtras: w[1117],
          poolPages: w[1118],
          tiles: Array.from(w.slice(1119, 1121)),
          storedOverflow: w[12],
          rejected: w[4] - w[13],
          allocations: w[47],
          failed: w[2] - w[12],
          occupied: w[0],
          linked: w[1],
          extra: w[2],
          truncated: w[3],
          fragments: w[4],
          collisions: w[5],
          pagesRead: w[6],
          comparisons: w[7],
          rescans: w[8],
          separation: w[9],
          max: w[10],
          useful: w[11],
          occupancy: Array.from(w.slice(14, 47)),
          bins: Array.from(w.slice(48, 80)),
          hist,
          percentiles: [0.5, 0.95, 0.99].map(pct),
        });
      }
      for (let i = 0; i < (c.size === statWords * 4 ? 1 : c.size / 16); i++) {
        rounds[i] ??= [0, 0, 0, 0];
        for (let j = 0; j < 4; j++) rounds[i][j] += data[base / 4 + i * 4 + j];
      }
    }
    read.destroy();
    return { triangles, rounds, byPass, streamOverflows, atlasStats };
  };
}

export async function snapshotGeometry(
  device: GPUDevice,
  textures: GPUTexture[]
) {
  const result: Uint32Array[] = [];
  for (const g of textures) {
    if (g.label.startsWith('Visibility') || g.format === 'rg32uint') continue;
    const ids =
      g.format === 'rgba32float'
        ? textures[textures.indexOf(g) + 1]
        : undefined;
    const row = Math.ceil(g.width / 16) * 256,
      size = row * g.height;
    const data = new Uint32Array(g.width * g.height * g.depthOrArrayLayers * 3);
    const read = device.createBuffer({
      size: size * (ids ? 2 : 1),
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    for (let l = 0; l < g.depthOrArrayLayers; l++) {
      const e = device.createCommandEncoder();
      for (const [i, tex] of (ids ? [g, ids] : [g]).entries())
        e.copyTextureToBuffer(
          { texture: tex, origin: [0, 0, l] },
          { buffer: read, offset: size * i, bytesPerRow: row },
          [g.width, g.height]
        );
      device.queue.submit([e.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const words = new Uint32Array(read.getMappedRange());
      for (let y = 0; y < g.height; y++)
        for (let x = 0; x < g.width; x++) {
          const dst = ((y * g.width + x) * g.depthOrArrayLayers + l) * 3;
          const off = (y * row) / 4,
            src = off + x * 4,
            key = ids ? size / 4 + off + x * 2 : src + 1;
          data[dst] = words[src + (ids ? 3 : 0)];
          data[dst + 1] = words[key];
          data[dst + 2] = words[key + 1];
        }
      read.unmap();
    }
    read.destroy();
    result.push(unpackAtlas(g, data));
  }
  return result;
}
export function compareGeometry(
  reference: Uint32Array[],
  actual: Uint32Array[],
  k: number,
  requests?: Uint16Array[],
  sparse = false
) {
  return reference.map((r, i) => {
    const a = actual[i];
    let front = 0,
      different = 0,
      deeper = 0,
      missing = 0,
      redundant = 0,
      gaps = 0,
      requested = 0,
      requestedMatches = 0;
    const stride = k * 3,
      empty = 0xffffffff;
    function matches(x: number, y: number) {
      return r[x] === a[y] && r[x + 1] === a[y + 1] && r[x + 2] === a[y + 2];
    }
    for (let p = 0; p < r.length; p += stride) {
      if (!matches(p, p)) front++;
      let used = 0;
      const mask = requests?.[i]?.[p / stride] ?? 0;
      let prior = p;
      if (sparse)
        for (let x = p + 3; x < p + stride; x += 3)
          if (!(mask & (1 << ((x - p) / 3)))) {
            a[x] = 0;
            a[x + 1] = a[x + 2] = empty;
          }
      for (let x = p + 3; x < p + stride; x += 3) {
        if (!matches(x, x)) different++;
        if (a[x + 2] !== empty) {
          if (a[prior + 2] === empty || a[x] <= a[prior]) gaps++;
          redundant++;
        }
        if (!sparse || mask & (1 << ((x - p) / 3))) prior = x;
        if (r[x + 2] === empty) continue;
        deeper++;
        const wanted = !!(
          (requests?.[i]?.[p / stride] ?? 0) &
          (1 << ((x - p) / 3))
        );
        if (wanted) requested++;
        missing++;
        for (let y = p + 3; y < p + stride; y += 3) {
          const bit = 1 << ((y - p) / 3);
          if (!(used & bit) && matches(x, y)) {
            used |= bit;
            missing--;
            if (wanted) requestedMatches++;
            redundant--;
            break;
          }
        }
      }
    }
    return {
      front,
      different,
      deeper,
      missing,
      redundant,
      gaps,
      ...(requests ? { requested, requestedMatches } : {}),
      recall: deeper ? 1 - missing / deeper : null,
    };
  });
}
function groupTimes(stages: Record<string, { gpuMs: number }>) {
  const times: Record<string, number> = {};
  for (const [name, { gpuMs }] of Object.entries(stages)) {
    const label = /worklist/i.test(name)
      ? 'worklist'
      : /Marks/.test(name)
        ? 'compaction'
        : /materialize/.test(name)
          ? 'materialize'
          : /initialize|reprojection/.test(name)
            ? 'init'
            : /chunk|intervals|reduce|bound|occupied-depth/i.test(name)
              ? 'cull'
              : /resolve/i.test(name)
                ? 'resolve'
                : /fallback/.test(name)
                  ? 'fallback'
                  : /refine/.test(name)
                    ? 'refinement'
                    : /capture/.test(name)
                      ? 'capture'
                      : 'raster';
    times[label] = (times[label] ?? 0) + gpuMs;
  }
  return times;
}
export async function compareBins(
  input: Inputs,
  layersList: number[],
  widths: number[] | undefined,
  visibility: boolean[] | undefined,
  options: Options
) {
  const {
    gpu,
    scene,
    sceneId,
    inverse,
    settings,
    camera,
    progress,
    profiler,
    errors,
  } = input;
  const { device } = gpu;
  const results = [];
  const check = () => {
    if (errors.length || gpu.lostReason)
      throw Error(gpu.lostReason ?? errors.slice(0, 2).join('\n'));
  };
  const stamps = device.createQuerySet({ type: 'timestamp', count: 2 });
  const resolve = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
  });
  const read = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  for (const width of widths?.length ? widths : [512, 1920, 2560])
    for (const k of layersList.length ? layersList : [2, 4, 8, 16])
      for (const local of visibility ?? [false, true]) {
        const height = width === 512 ? 384 : (width * 9) / 16,
          depth = width === 512 ? 64 : 128;
        const reference = new Map<string, Uint32Array[]>();
        const oracle = options.gpuCompare
          ? new GeometryOracle(device)
          : undefined;
        const dimensions = {
          sceneId,
          width,
          height,
          layers: k,
          local,
          chunkSize: RASTER_CHUNK_TRIANGLES,
          ...(options.bandMiB ? { bandMiB: options.bandMiB } : {}),
        };
        const area = (rects: { width: number; height: number }[]) => {
          const t = packRasterAtlas(rects, device.limits.maxTextureDimension2D);
          return t.width * t.height;
        };
        const pixels =
          width * height +
          area(
            [width, width, height, height].map((width) => ({
              width,
              height: depth,
            }))
          );
        const other = area([
          { width: width / 2, height: height / 2 + depth * 2 },
          ...Array(4).fill({ width: height / 4, height: height / 4 + depth }),
        ]);
        const base = gpu.memoryBytes;
        const expected =
          base +
          pixels * ((24 + Number(local) * 64) * k + 4) +
          other * (4 + k * (16 + Number(local) * 64));
        const path = cameraPath(options.steps ?? []);
        const controls = new Map<string, Uint32Array[]>();
        let referenceSkipped = false;
        const variants = options.variants ?? ['neighbors2'];
        const runs = options.modes.flatMap((mode) => {
          const names =
            mode === 'baseline'
              ? ['sequential']
              : mode.endsWith('2')
                ? [...new Set(variants.map((v) => v.slice(0, -1) + 'Exact'))]
                : variants;
          return names.map((variant) => ({ mode, variant }));
        });
        try {
          for (const { mode, variant } of runs) {
            const lab = variant.startsWith('lab') ? variant : undefined;
            const marking = markMode(variant);
            const policy = variant.startsWith('anchored')
              ? 'anchored'
              : marking || variant.startsWith('compact')
                ? 'compact'
                : undefined;
            const adaptive =
              mode !== 'baseline'
                ? adaptiveExperiment(
                    mode,
                    options.metrics,
                    options.rows,
                    !variant.startsWith('local'),
                    mode.endsWith('2') ? k : Number(variant.slice(-1)),
                    policy,
                    /upper/i.test(variant),
                    marking,
                    depthTuning(variant),
                    lab,
                    options.bandMiB ? options.bandMiB * 1048576 : Infinity
                  )
                : undefined;
            const marks = markLayout(
              marking,
              scene.rasterChunks?.instanceCount ?? 0,
              25,
              Math.max(pixels, other),
              0
            );
            const extra = lab
              ? labSizes(
                  labOptions(lab, k),
                  Math.max(width * height, other),
                  local
                ).reduce((a, b) => a + b, 0)
              : adaptive
                ? Object.values(
                    requirements(
                      k,
                      Math.max(width * height, other),
                      local,
                      mode.startsWith('A'),
                      !!policy,
                      marking === 'hybrid',
                      depthTuning(variant)
                    )
                  ).reduce((a, v) => a + v, 0) +
                  Object.values(marks.storage).reduce((a, b) => a + b, 0) +
                  (mode.startsWith('B')
                    ? (pixels + other) *
                      (40 + 64 * Number(local)) *
                      Math.min(
                        Math.ceil(k / 2),
                        mode === 'B2' ? 1 : options.rows
                      )
                    : 0)
                : 0;
            let estimated = expected + extra;
            // The optional strip sweep keeps the full viewport. Only the stack
            // scratch covers fewer rows. Include two leases in case the second
            // atlas needs wider strips, and charge packed maps by slice count.
            if (
              options.bandMiB &&
              (lab || /^compact(Stack|Wide)1$/.test(variant))
            ) {
              const spec = labOptions(
                lab ?? (variant === 'compactStack1' ? 'lab' : 'lab+wide'),
                k
              );
              if (!local)
                throw Error('Band estimate requires visibility payloads');
              const cap = options.bandMiB * 1048576;
              const slices = spec.pack
                ? Math.min(
                    k,
                    compactSlices(spec, [{ width, height }], width, height) + 1
                  )
                : k;
              const maps = (pixels * (24 + 64) + other * (16 + 64)) * slices;
              // With a visibility payload, depth/IDs and links are bounded
              // by 12 bytes per 64-byte payload plus per-pixel headers.
              const strip =
                2 * cap * (1 + 12 / 64) +
                (pixels + other) * (spec.header + (spec.scaling ? 24 : 0));
              estimated = base + (pixels + other) * 4 + maps + strip;
            }
            const streamVisibility = !!(
              options.streamVisibility &&
              local &&
              oracle &&
              mode === 'baseline' &&
              k > 1
            );
            if (streamVisibility)
              estimated -= (pixels + other) * (64 * (k - 1) - 4 * k);
            if (
              estimated > options.maxMiB * 1048576 ||
              (referenceSkipped && oracle && options.metrics)
            ) {
              if (mode === 'baseline') referenceSkipped = true;
              const skip = {
                ...dimensions,
                mode,
                variant,
                skipped:
                  estimated > options.maxMiB * 1048576
                    ? 'memory'
                    : 'reference memory',
                estimatedMiB: estimated / 1048576,
              };
              results.push(skip);
              await progress(skip);
              continue;
            }
            const startSetup = performance.now();
            const optionsLab = lab ? labOptions(lab, k) : undefined;
            const cluster = optionsLab?.order
              ? await clusterScene(
                  gpu,
                  scene,
                  input.source.models,
                  input.source.materials,
                  optionsLab
                )
              : undefined;
            const state = createAppState();
            state.setRuntime('view', [width, height]);
            state.setSettings({
              ...structuredClone(settings),
              shadingModel: ShadingModel.Diffuse,
              gi: { enabled: false },
              gBuffer: { layers: k },
              debugVisibility: local,
              debugVisibilityLocal: local,
              reprojection: {
                secondaryPlanes: true,
                secondaryViews: true,
                secondaryDepthResolution: depth,
              },
            });
            state.setCamera(camera.position, camera.orientation);
            let dispose = () => {};
            try {
              const scope = globalThis as typeof globalThis & {
                streamVisibility?: boolean;
                compactSlices?: (
                  planes: { width: number; height: number }[],
                  w: number,
                  h: number
                ) => number;
              };
              if (optionsLab?.pack)
                scope.compactSlices = (p, w, h) =>
                  compactSlices(optionsLab, p, w, h);
              scope.streamVisibility = streamVisibility;
              const maps = createRoot((d) => {
                dispose = d;
                return [
                  createGeometryMaps(
                    gpu,
                    state,
                    cluster?.scene ?? scene,
                    inverse,
                    () => true,
                    adaptive?.attach ?? sequentialReference
                  ),
                  createAdditionalViewMaps(
                    gpu,
                    state,
                    cluster?.scene ?? scene,
                    inverse,
                    adaptive?.attach ?? sequentialReference
                  ),
                ];
              });
              delete scope.streamVisibility;
              delete scope.compactSlices;
              const textures = maps
                .flatMap((m) => m.bindingResources())
                .filter(
                  (x): x is GPUTexture =>
                    x instanceof GPUTexture &&
                    x.label !== 'Scaled geometry addresses'
                );
              if (
                local &&
                !textures.some((t) => t.label.startsWith('Visibility'))
              )
                throw Error('Missing visibility attachments');
              const phases = path.map((p) => p.phase);
              const move = (i: number) => {
                if (phases[i] === 'stationary') return;
                if (phases[i].startsWith('cold'))
                  state.setRuntime('historyRevision', (v) => v + 1);
                const rotation = quat.clone(
                  (camera.orientation ?? [0, 0, 0, 1]) as quat
                );
                quat.rotateY(rotation, rotation, path[i].yaw);
                state.setRuntime('orientation', rotation);
                state.setRuntime(
                  'position',
                  vec3.fromValues(
                    camera.position[0] + path[i].x,
                    camera.position[1],
                    camera.position[2]
                  )
                );
                device.queue.writeBuffer(
                  inverse,
                  0,
                  new Float32Array(state.viewInvMatrix())
                );
              };
              const build = (e: GPUCommandEncoder, i: number) => {
                if (phases[i].startsWith('cold')) coldBuilds.add(e);
                for (const m of maps)
                  if (m.encode(e) === (phases[i] === 'stationary'))
                    throw Error('Unexpected stationary reuse');
              };
              let requests: Uint16Array[] | undefined;
              const controlDifferences: Record<string, number> = {};
              const timings: Record<string, number[]> = {},
                passes: Record<string, unknown> = {},
                stages: Record<string, any> = {},
                inspection: Record<string, unknown> = {};
              const setupMs = performance.now() - startSetup;
              let firstSubmissionMs = 0;
              for (let trial = -2; trial < options.repeat; trial++) {
                for (const [i, phase] of phases.entries()) {
                  // Compile and warm the cold and reprojected passes without
                  // paying for two additional full camera sweeps.
                  if (trial < 0 && options.steps?.length && i > 3) break;
                  move(i);
                  const e = device.createCommandEncoder();
                  e.beginComputePass({
                    timestampWrites: {
                      querySet: stamps,
                      beginningOfPassWriteIndex: 0,
                    },
                  }).end();
                  build(e, i);
                  e.beginComputePass({
                    timestampWrites: {
                      querySet: stamps,
                      endOfPassWriteIndex: 1,
                    },
                  }).end();
                  e.resolveQuerySet(stamps, 0, 2, resolve, 0);
                  e.copyBufferToBuffer(resolve, 0, read, 0, 16);
                  device.queue.submit([e.finish()]);
                  await read.mapAsync(GPUMapMode.READ);
                  const t = new BigUint64Array(read.getMappedRange());
                  if (trial >= 0)
                    (timings[phase] ??= []).push(Number(t[1] - t[0]) / 1e6);
                  read.unmap();
                  if (trial === -2 && i === 0)
                    firstSubmissionMs =
                      performance.now() - startSetup - setupMs;
                  check();
                }
              }
              for (const [i, phase] of phases.slice(0, -1).entries()) {
                move(i);
                if (!path[i].inspect) {
                  const e = device.createCommandEncoder();
                  build(e, i);
                  device.queue.submit([e.finish()]);
                  continue;
                }
                profiler.begin();
                const e = device.createCommandEncoder();
                build(e, i);
                device.queue.submit([e.finish()]);
                const profile = await profiler.end();
                stages[phase] = groupTimes(profile);
                if (options.passDetails) passes[phase] = profile;
                check();
                // Share sequential readbacks by physical pose across sweeps.
                // Keep only the common endpoint for large atlases.
                const endpoint = options.steps?.length
                  ? path[i].x === 0.2
                  : phase === 'disocclusion';
                if (options.metrics && (width === 512 || endpoint)) {
                  const pose = path[i].x + ',' + path[i].yaw;
                  if (oracle) {
                    if (adaptive && !requests)
                      requests = textures
                        .filter((t) => adaptive.requested.has(t))
                        .map((t) => adaptive.requested.get(t)!());
                    inspection[phase] = await oracle.compare(
                      pose,
                      textures,
                      !adaptive,
                      requests,
                      !!optionsLab?.scaling
                    );
                    check();
                    if (options.gpuCompare !== 'check') continue;
                  }
                  const snapshot = await snapshotGeometry(device, textures);
                  if (!adaptive) reference.set(pose, snapshot);
                  const key = variant.slice(-1) + '/' + phase;
                  if (marking === 'full') controls.set(key, snapshot);
                  else if (marking && controls.has(key))
                    controlDifferences[phase] = compareGeometry(
                      controls.get(key)!,
                      snapshot,
                      k
                    ).reduce((sum, t) => sum + t.front + t.different, 0);
                  if (
                    adaptive &&
                    !requests &&
                    adaptive.requested.size === snapshot.length
                  )
                    requests = textures
                      .filter((t) => adaptive.requested.has(t))
                      .map((t) => adaptive.requested.get(t)!());
                  if (reference.has(pose)) {
                    const cpu = compareGeometry(
                      reference.get(pose)!,
                      snapshot,
                      k,
                      requests,
                      !!optionsLab?.scaling
                    );
                    if (!oracle) inspection[phase] = cpu;
                    else
                      cpu.forEach((atlas, index) => {
                        const actual = (
                          inspection[phase] as Record<string, number>[]
                        )[index];
                        for (const [name, value] of Object.entries(atlas))
                          if (value !== actual[name])
                            throw Error(
                              'GPU comparison mismatch ' +
                                phase +
                                '/' +
                                index +
                                '/' +
                                name +
                                ': ' +
                                value +
                                ' vs ' +
                                actual[name]
                            );
                      });
                  }
                }
              }
              const draws: Record<string, unknown> = {};
              if (
                options.metrics &&
                (!options.steps?.length || options.passDetails)
              )
                for (const [i, phase] of phases.slice(0, -1).entries()) {
                  move(i);
                  const e = device.createCommandEncoder();
                  if (!path[i].inspect) {
                    build(e, i);
                    device.queue.submit([e.finish()]);
                    continue;
                  }
                  adaptive?.inspections.add(e);
                  const end = captureDraws(gpu, e, adaptive?.counters ?? []);
                  build(e, i);
                  draws[phase] = await end();
                  check();
                }
              const result = {
                ...dimensions,
                mode,
                variant,
                ...(streamVisibility ? { streamVisibility } : {}),
                validationBytes: oracle?.bytes,
                cluster: cluster?.info,
                setupMs,
                firstSubmissionMs,
                rows: options.rows,
                fallback: adaptive?.fallback,
                bytes: gpu.memoryBytes - base,
                increment:
                  gpu.memoryReport.categories.find((c) => c.id === 'adaptive')
                    ?.bytes ?? 0,
                timings,
                passes: options.passDetails ? passes : undefined,
                stages,
                inspection,
                controlDifferences,
                draws,
              };
              results.push(result);
              await progress(result);
            } finally {
              cluster?.dispose();
              dispose();
              state.disposeState();
              await device.queue.onSubmittedWorkDone();
            }
          }
        } finally {
          oracle?.dispose();
        }
      }
  read.destroy();
  resolve.destroy();
  stamps.destroy();
  return results;
}
