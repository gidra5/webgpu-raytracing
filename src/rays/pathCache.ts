import type { GPUContext, PipelineBuilder } from '../gpu';
import { pathShader, PATH_HEIGHT } from './pathShader';

import {
  inverseLayout,
  inverseShader,
  inverseStages,
  packObstacles,
} from './inverseBVH';
import { PATH_GAUSSIAN_BYTES } from './pathGaussian';
import { CHAIN_BYTES } from './pathChains';
import {
  RESIDENT_CLUSTER_BYTES,
  CLUSTER_BYTES,
  CLUSTER_ROUNDS,
  clusterStages,
} from './pathClusters';
export const PATH_BYTES = 272 + PATH_GAUSSIAN_BYTES;
const SCRATCH_BYTES = PATH_BYTES + 96;

// Variable allocations only. Uniforms and allocator headers are already
// included in the renderer's tracked usage once the cache exists.
export function pathStorageBytes(capacity: number, clusterLimit: number) {
  if (!capacity) return 0;
  const roots = Math.min(clusterLimit, Math.floor(capacity / 2));
  return (
    inverseLayout(capacity).size +
    capacity *
      (PATH_BYTES +
        SCRATCH_BYTES +
        CHAIN_BYTES +
        (roots ? 2 * CLUSTER_BYTES : 0)) +
    roots * RESIDENT_CLUSTER_BYTES +
    (roots ? 12 : 0)
  );
}

export type GraphStage = { label: string; buffer: GPUCommandBuffer };

// Keep the surrounding sampling work separate. Cold pipelines and graph
// replay need stricter isolation than a steady single solve.
export function graphFence(index: number, count: number, isolate: boolean) {
  return isolate || index % 3 === 0 || index === count - 1;
}

// Both trees and proposals are GPU resident. Each pass sees the entire
// preceding level, including writes from other workgroups.
export function createPathJobs(
  gpu: GPUContext,
  capacity: number,
  shader: (x: PipelineBuilder) => string,
  words: number,
  clustering = true,
  clusterCapacity = 1024,
  residuals = false,
  tracedBatch?: () =>
    | { capacity: number; vertices: number; balanced: boolean }
    | undefined
) {
  if (!Number.isInteger(capacity) || capacity < 1 || capacity > 65536)
    throw Error('Invalid path cache capacity');
  const layout = inverseLayout(capacity);
  const inverse = gpu.createStorageBuffer(
    layout.size,
    'Inverse connection BVH',
    GPUBufferUsage.COPY_DST
  );
  gpu.tagResource(inverse, 'history');
  const records = gpu.createStorageBuffer(
    capacity * PATH_BYTES,
    'Path connections',
    GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  );
  const scratch = gpu.createStorageBuffer(
    16 + capacity * SCRATCH_BYTES,
    'Path connection scratch',
    GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
  );
  const chains = gpu.createStorageBuffer(
    capacity * CHAIN_BYTES,
    'Path chains',
    GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
  );
  gpu.tagResource(chains, 'history');
  let regroup: GPUBuffer | undefined;
  let adaptive = false;
  let clusterArity = 0,
    groupAge = 0;
  let clusters: GPUBuffer | undefined, residentClusters: GPUBuffer | undefined;
  // Disjoint solved roots need at least two reciprocal links each.
  const rootLimit = Math.floor(capacity / 2);
  const extraRows =
    3 * PATH_HEIGHT +
    2 +
    CLUSTER_ROUNDS +
    6 +
    16 +
    4 * CLUSTER_ROUNDS +
    Math.ceil(Math.log2(capacity));
  const stride = Math.max(
    256,
    gpu.device.limits.minUniformBufferOffsetAlignment
  );
  const rows = new Uint32Array(
    ((extraRows + 3 * PATH_HEIGHT + Math.ceil(Math.log2(capacity)) + 4) *
      stride) /
      4
  );
  const params = gpu.createUniformBuffer(
    rows.byteLength,
    'Path connection stages'
  );
  gpu.tagResource(records, 'history');
  gpu.tagResource(scratch, 'history');
  gpu.tagResource(params, 'uniforms');
  const source = (x: PipelineBuilder) => `
    ${shader(x)}
    ${x.bindGroup()}
    struct PathStage{params:vec4u,dt:f32,moved:u32,adaptive:u32}
    ${x.bindVarBuffer('uniform', 'pathStage:PathStage', params, { size: 32, dynamic: true })}
    ${x.bindVarBuffer('storage', 'pathNodes:array<PathNode>', records)}
    ${x.bindVarBuffer('storage', 'pathScratch:PathScratch', scratch)}
    ${x.bindVarBuffer('storage', 'chains:array<PathChain>', chains)}
    ${clusters ? x.bindVarBuffer('storage', 'clusters:array<PathCluster>', clusters) : ''}
    ${residentClusters ? x.bindVarBuffer('storage', 'residentClusters:array<ResidentCluster>', residentClusters) : ''}
    ${pathShader(words, !!clusters, residuals, tracedBatch?.())}
  `;
  const inverseSource = (x: PipelineBuilder) =>
    source(x) +
    x.bindVarBuffer('storage', 'inverseTree:SegmentBVH', inverse) +
    inverseShader(capacity);
  type Pipeline = Awaited<ReturnType<GPUContext['computePipelineAsync']>>;
  // A migrated graph may already contain every level. After a reset, each
  // proposal batch can add at most one level, since all proposals read the
  // graph before admission. Edits and motion only refresh existing paths.
  let heightBound = PATH_HEIGHT;
  let consecutiveEdit = false;
  let editArity = 0;
  let pipelines = new Map<string, Pipeline>();
  const variants = new Map<string, typeof pipelines>();
  function setClusterCapacity(requested: number) {
    if (!Number.isInteger(requested) || requested < 0 || requested > 65536)
      throw Error('Invalid cluster storage limit');
    const limit = Math.min(requested, rootLimit);
    const bytes = limit * RESIDENT_CLUSTER_BYTES;
    if ((residentClusters?.size ?? 0) === bytes) return;
    const usage = GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    if (limit) {
      const next = gpu.createStorageBuffer(bytes, 'Path clusters', usage);
      gpu.tagResource(next, 'history');
      if (residentClusters) {
        // Records are strongest first. Preserve the best prefix on resize.
        const copy = gpu.device.createCommandEncoder();
        copy.copyBufferToBuffer(
          residentClusters,
          0,
          next,
          0,
          Math.min(bytes, residentClusters.size)
        );
        gpu.device.queue.submit([copy.finish()]);
        residentClusters.destroy();
      } else {
        regroup = gpu.tagResource(
          gpu.device.createBuffer({
            label: 'Cluster regroup dispatch',
            size: 12,
            usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
          }),
          'history'
        );
        clusterArity = 0;
        clusters = gpu.createStorageBuffer(
          2 * capacity * CLUSTER_BYTES,
          'Path cluster workspace',
          usage
        );
        gpu.tagResource(clusters, 'history');
        pipelines.clear();
      }
      residentClusters = next;
    } else {
      clusters?.destroy();
      residentClusters?.destroy();
      regroup?.destroy();
      regroup = undefined;
      clusters = residentClusters = undefined;
      pipelines.clear();
    }
    consecutiveEdit = false;
    variants.clear();
  }
  setClusterCapacity(clustering ? clusterCapacity : 0);
  return {
    records,
    chains,
    get clusters() {
      return clusters;
    },
    get residentClusters() {
      return residentClusters;
    },
    get clustering() {
      return !!clusters;
    },
    setClusterCapacity,
    setAdaptiveClusters(value: boolean) {
      if (value !== adaptive) {
        adaptive = value;
        clusterArity = 0;
        consecutiveEdit = false;
      }
    },
    residuals,
    capacity,
    words,
    async prepare(
      key: string,
      onCompile?: (entry: string) => void,
      signal?: AbortSignal
    ) {
      signal?.throwIfAborted();
      if (variants.has(key)) {
        pipelines = variants.get(key)!;
        return;
      }
      const next = new Map<string, Pipeline>();
      for (const entryPoint of [
        ...inverseStages,
        'pathRefresh',
        'pathReceivers',
        'pathPropose',
        'pathSort',
        'pathAdmit',
        ...(clusters ? [] : ['chainIndex']),
        'chainBuild',
        'pathDown',
        'pathApply',
        ...(clusters ? clusterStages : []),
      ]) {
        next.set(
          entryPoint,
          await gpu.computePipelineAsync(
            {
              shader: inverseStages.includes(entryPoint)
                ? inverseSource
                : source,
              entryPoint,
            },
            pipelines.get(entryPoint)?.pipeline,
            () => onCompile?.(entryPoint),
            signal
          )
        );
      }
      pipelines = next;
      variants.set(key, next);
      if (variants.size > 4) variants.delete(variants.keys().next().value!);
    },
    encode(
      encoder: GPUCommandEncoder,
      jobs: number,
      reset: boolean,
      maxClusterSize = 4,
      maxConnectionSize = 4,
      applyLighting?: (encoder: GPUCommandEncoder) => void,
      sampled = false,
      animation?: { dt: number; moved: boolean; bounds?: Float32Array },
      stages?: GraphStage[]
    ) {
      // Direct callers can seed records externally between encodes.
      if (!stages) heightBound = PATH_HEIGHT;
      else if (reset) heightBound = 0;
      if (reset) {
        clusterArity = 0;
        encoder.clearBuffer(records);
        encoder.clearBuffer(chains);
        if (clusters) encoder.clearBuffer(clusters);
        if (residentClusters) encoder.clearBuffer(residentClusters);
      }
      if (applyLighting && (jobs || reset))
        throw Error('Lighting replay requires a frozen graph');
      const arity = maxClusterSize * 16 + maxConnectionSize;
      if (reset || jobs || sampled || animation || arity !== editArity)
        consecutiveEdit = false;
      if (!jobs && !applyLighting && !animation) return encoder;
      const boxes = animation?.moved
        ? packObstacles(animation.bounds)
        : undefined;
      let phase = animation ? 0xfffffffe : jobs;
      const floats = new Float32Array(rows.buffer);
      if (jobs > capacity) throw Error('Too many path jobs');
      // Consecutive edits without sampling share the same external inputs.
      // Otherwise an earlier propagated change could feed itself back through
      // a different root. The first refresh clears all transient edit state.
      if (!consecutiveEdit) encoder.clearBuffer(scratch);
      if (!reset && !consecutiveEdit) encoder.clearBuffer(chains);
      let row = 0;
      let stage = 'graph input';
      // The dynamic uniform upload must precede every part of this solve.
      // Keep levels of a single kernel together and isolate expensive phases.
      const split = (label: string) => {
        if (!stages) return;
        stages.push({ label: stage, buffer: encoder.finish() });
        encoder = gpu.device.createCommandEncoder();
        stage = label;
      };
      const dispatch = (
        entry: string,
        level = 0,
        bank = 0,
        size = capacity
      ) => {
        const p = pipelines.get(entry)!;
        const at = (row * stride) / 4;
        rows.set(
          [
            level,
            bank,
            phase,
            capacity,
            0,
            animation?.moved ? (boxes ? 1 : 2) : 0,
            Number(adaptive),
          ],
          at
        );
        floats[at + 4] = animation?.dt ?? 0;
        const pass = encoder.beginComputePass({ label: entry });
        pass.setPipeline(p.pipeline);
        p.bindGroups.forEach((group, i) =>
          pass.setBindGroup(
            i,
            group,
            i === p.bindGroups.length - 1 ? [row * stride] : []
          )
        );
        if (
          regroup &&
          (entry === 'clusterIndex' ||
            entry === 'clusterVote' ||
            entry === 'clusterResetVotes' ||
            entry === 'clusterMerge')
        )
          pass.dispatchWorkgroupsIndirect(regroup, 0);
        else pass.dispatchWorkgroups(Math.ceil(size / 64));
        pass.end();
        row++;
      };
      const apply = () => {
        split('pathApply');
        dispatch('pathApply');
        if (clusters) dispatch('clusterApply', 0, 0, 2 * capacity);
      };
      const refreshPaths = () => {
        if (!heightBound) return;
        split('pathRefresh');
        for (let h = 1; h <= heightBound; h++) dispatch('pathRefresh', h);
      };
      const solvePaths = () => {
        if (!heightBound) return;
        split('chainBuild');
        for (let h = 1; h <= heightBound; h++)
          dispatch('chainBuild', h, maxConnectionSize);
        split('pathDown');
        for (let h = heightBound; h >= 1; h--) dispatch('pathDown', h);
        apply();
      };
      const solveClusters = () => {
        split('clusterSeed');
        dispatch('clusterSeed', 0, 0, 2 * capacity);
        dispatch('clusterEliminate', 0, 0, 2 * capacity);
        for (let level = 1; level <= CLUSTER_ROUNDS; level++)
          dispatch('clusterReduce', level, 0, 2 * capacity);
        dispatch('clusterSolve', 0, 0, 2 * capacity);
      };
      if (consecutiveEdit) {
        // Existing outputs are the exact before-state. Preserve edge handles,
        // ownership and tree topology as well as the incident boundary.
        apply();
      } else {
        if (boxes) {
          gpu.device.queue.writeBuffer(inverse, 0, boxes);
          encoder.clearBuffer(inverse, boxes.byteLength);
          dispatch('segmentBounds');
          dispatch('segmentInsert');
          dispatch(
            'segmentQuery',
            boxes.length / 8,
            0,
            (layout.frontier * boxes.length) / 8
          );
        }
        refreshPaths();
        if (!applyLighting && !animation) {
          split('pathPropose');
          dispatch('pathPropose', maxConnectionSize, 0, jobs);
          // Merge-sort roots weakest first, candidates strongest first. Each rank
          // then makes an independent admission decision, including on partial runs.
          let bank = 0;
          for (let span = 1; span < capacity; span *= 2) {
            dispatch('pathSort', span, bank);
            bank ^= 1;
          }
          dispatch('pathAdmit', 0, bank);
          heightBound = Math.min(PATH_HEIGHT, heightBound + 1);
        }
        // Reconsider grouping periodically for changed material scores.
        // Admission and invalidation still trigger immediate GPU rebuilds.
        const refresh = clusterArity !== maxClusterSize || groupAge >= 7;
        split('pathReceivers');
        dispatch('pathReceivers', Number(refresh));
        if (clusters) {
          clusterArity = maxClusterSize;
          groupAge = refresh ? 0 : groupAge + 1;
          encoder.copyBufferToBuffer(scratch, 4, regroup!, 0, 12);
          const vertices = (entry: string) =>
            dispatch(entry, 0, 0, 2 * capacity);
          dispatch('clusterClear', Number(refresh), 0, 2 * capacity);
          dispatch('clusterIndex');
          dispatch('clusterLink');
          vertices('clusterQuality');
          dispatch(
            'clusterRemember',
            0,
            0,
            residentClusters!.size / RESIDENT_CLUSTER_BYTES
          );
          for (let r = 0; r < CLUSTER_ROUNDS; r++) {
            if (r) vertices('clusterResetVotes');
            dispatch('clusterVote');
            dispatch('clusterMerge', maxClusterSize, 0, 2 * capacity);
          }
          solveClusters();
          let layer = 0;
          for (let span = 1; span < rootLimit; span *= 2) {
            dispatch('clusterRank', span, layer, rootLimit);
            layer ^= 1;
          }
          dispatch('clusterRetain', 0, layer, rootLimit);
        }
        if (!clusters) dispatch('chainIndex');
        solvePaths();
      }
      if (applyLighting) {
        // Replay exactly the same seams, tree and selected writers. No new
        // proposals, observations, or visibility tests for the graph.
        split('lighting edit');
        applyLighting(encoder);
        phase = 0xffffffff;
        consecutiveEdit = true;
        editArity = arity;
        refreshPaths();
        if (clusters) {
          dispatch('clusterQuality', 0, 0, 2 * capacity);
          solveClusters();
        }
        solvePaths();
      }
      gpu.device.queue.writeBuffer(params, 0, rows, 0, (row * stride) / 4);
      return encoder;
    },
    dispose(keepRecords = false) {
      variants.clear();
      pipelines.clear();
      clusters?.destroy();
      residentClusters?.destroy();
      regroup?.destroy();
      chains.destroy();
      if (!keepRecords) records.destroy();
      inverse.destroy();
      scratch.destroy();
      params.destroy();
    },
  };
}
