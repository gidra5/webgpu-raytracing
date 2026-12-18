import { expect, it } from 'vitest';
import { createGPU, type PipelineBuilder } from '../src/gpu';
import { patchMembers, patchCodec, patchLayout } from '../src/gaussian';
import { gaussianPatchShader } from '../src/shaders/gaussianPatch';
import { CHAIN_BYTES } from '../src/rays/pathChains';
import {
  CLUSTER_BYTES,
  RESIDENT_CLUSTER_BYTES,
} from '../src/rays/pathClusters';
import {
  residualMomentsWGSL,
  readResidual,
  RESIDUAL_BYTES,
} from '../src/rays/residuals';
import { packObstacles } from '../src/rays/inverseBVH';
import {
  createPathJobs,
  graphFence,
  PATH_BYTES,
  type GraphStage,
} from '../src/rays/pathCache';

it('bounds the inverse queries without dropping late movers', () => {
  expect(packObstacles(new Float32Array([1, 2, 3]))).toBeUndefined();
  expect(packObstacles(new Float32Array([0, 0, 1, 0, 0, 0]))).toBeUndefined();
  expect(packObstacles(new Float32Array([NaN, 0, 0, 0, 0, 0]))).toBeUndefined();
  const rows = Array.from({ length: 257 }, (_, i) => [
    i,
    i,
    i,
    i + 1,
    i + 1,
    i + 1,
  ]);
  const packed = packObstacles(new Float32Array(rows.flat()))!;
  expect(packed.length).toBe(256 * 8);
  expect(Array.from(packed.slice(0, 8))).toEqual([
    0, 0, 0, 0, 257, 257, 257, 0,
  ]);
});

it('joins visible pairs, refreshes ancestors, propagates once and retires recycled links', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const device = gpu.device;
  const words = 115,
    f = patchLayout(words);
  const patches = new Float32Array(4 + words * 4);
  const raw = new Uint32Array(patches.buffer);
  raw[0] = 4;
  // Four aligned transmitting patches. Only adjacent endpoints are visible.
  for (let i = 0; i < 4; i++) {
    const p = 4 + words * i,
      d = p + f.direction;
    patches[p + 2] = i;
    raw[p + 3] = i;
    raw[p + 8] = 1;
    patches[p + 4] = i === 0 ? 8 : 0;
    patches[d + 2] = -1;
    patches[d + 3] = -2;
    patches[d + 4] = 1;
    raw[d + 7] = 1;
    patches[d + 10] = 1;
    raw[d + 14] = 1;
    patches[p + f.evidence] = 1;
    patches[p + f.mass] = 0.5;
    patches[p + f.mass2] = 0.25;
    patches.fill(0.5, p + f.gain, p + f.gain + 3);
    patches[p + f.mean + 2] = patches[p + f.mean + 3] = 1;
  }
  const pool = gpu.createStorageBuffer(
    patches.byteLength,
    'Test samples',
    GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
  );
  const g = gaussianPatchShader(false);
  const shader =
    g.slice(
      g.indexOf('fn directionalPack'),
      g.indexOf('fn directionalNormal')
    ) +
    g.slice(g.indexOf('fn patchMerge'), g.indexOf('// Conditional incident'));
  const source = (x: PipelineBuilder) => `
   struct HistorySample{position:vec3f,faceIdx:u32,contribution:vec3f,objectIdx:u32,birth:u32,priority:u32,weight:f32,frontFace:u32,direction:vec3f,directionPDF:f32,directionDirect:vec3f,directionUpdates:u32,${patchMembers}}
   struct Frame{sceneTime:f32,counter:u32}
   struct Ray{origin:vec3f,dir:vec3f}
   struct Model{world:mat4x4f}
   struct Face{e1:vec3f,e2:vec3f}
   struct Surface{normal:vec3f,transmission:f32,eta:f32,metallic:f32,roughness:f32}
   fn directionalSurface(s:HistorySample)->Surface{return Surface(directionalNormal(s),1.,.66667,select(0.,1.,pointPool.pad==1u&&s.faceIdx==1u),.2);}
   fn bsdfPDF(s:Surface,wo:vec3f,wi:vec3f)->f32{return 1.;}
   fn brdf(s:Surface,wo:vec3f,wi:vec3f)->vec3f{return vec3f(1);}
   var<private> faces:array<Face,8>;var<private> models:array<Model,1>;
   struct TestPool{capacity:u32,clock:u32,blocked:u32,pad:u32,samples:array<array<u32,${words}>>}
   ${x.bindVarBuffer('storage', 'pointPool:TestPool', pool)}
   var<private> frame:Frame;
   const seed=42u;
   fn pointPoolHighWater()->u32{return pointPool.capacity;}
   fn pointPoolReferenced(i:u32)->bool{return true;}
   fn pointPoolReconstructed(i:u32)->bool{return false;}
   fn pointPoolReadRecord(i:u32,n:u32)->array<u32,${words}>{return pointPool.samples[i];}
   fn pointPoolWrite(i:u32,r:array<u32,${words}>){pointPool.samples[i]=r;}
   fn directionalNormal(s:HistorySample)->vec3f{return vec3f(0,0,select(1.,-1.,s.faceIdx==1u&&s.directionPDF==1.));}
   fn patchUV(p:vec3f,i:u32,j:u32)->vec2f{return vec2f(0);}
   fn offsetRay(p:vec3f,n:vec3f)->vec3f{return p;}
   fn sceneAnyHit(r:Ray,d:f32)->bool{return d>1.1||pointPool.blocked!=0u;}
   ${patchCodec('auxSparse', words)}
   ${shader}
 `;
  let jobs = createPathJobs(gpu, 17, source, words);
  const read = device.createBuffer({
    size:
      jobs.records.size +
      pool.size +
      jobs.clusters!.size +
      jobs.chains.size +
      jobs.residentClusters!.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const step = async (
    reset = false,
    maxClusterSize = 4,
    maxConnectionSize = 4,
    edit?: [number, number][],
    dt = 0,
    bounds?: Float32Array
  ) => {
    const enc = device.createCommandEncoder();
    const changes =
      edit &&
      gpu.createStorageBuffer(
        edit.length * 4,
        'Test lighting changes',
        GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      );
    if (changes)
      device.queue.writeBuffer(
        changes,
        0,
        new Float32Array(edit!.map(([, v]) => v))
      );
    jobs.encode(
      enc,
      edit || dt ? 0 : jobs.capacity,
      reset,
      maxClusterSize,
      maxConnectionSize,
      edit
        ? () =>
            edit.forEach(([idx], i) =>
              enc.copyBufferToBuffer(changes!, 4 * i, pool, idx * 4, 4)
            )
        : undefined,
      false,
      dt ? { dt, moved: !!bounds, bounds } : undefined
    );
    enc.copyBufferToBuffer(jobs.records, 0, read, 0, jobs.records.size);
    enc.copyBufferToBuffer(pool, 0, read, jobs.records.size, pool.size);
    const offset = jobs.records.size + pool.size;
    if (jobs.clusters)
      enc.copyBufferToBuffer(
        jobs.clusters,
        0,
        read,
        offset,
        jobs.clusters.size
      );
    const base = offset + (jobs.clusters?.size ?? 0);
    enc.copyBufferToBuffer(jobs.chains, 0, read, base, jobs.chains.size);
    const residentOffset = base + jobs.chains.size;
    if (jobs.residentClusters)
      enc.copyBufferToBuffer(
        jobs.residentClusters,
        0,
        read,
        residentOffset,
        jobs.residentClusters.size
      );
    device.queue.submit([enc.finish()]);
    changes?.destroy();
    try {
      await read.mapAsync(GPUMapMode.READ);
    } catch (error) {
      throw Error((await device.lost).message, { cause: error });
    }
    const bytes = read.getMappedRange().slice(0);
    read.unmap();
    const nodes = Array.from(
      { length: jobs.capacity },
      (_, i) => new Uint32Array(bytes, i * PATH_BYTES, PATH_BYTES / 4)
    ).filter((n) => n[7]);
    const clusters = jobs.clusters
      ? Array.from({ length: 2 * jobs.capacity }, (_, i) => {
          const pos = offset + CLUSTER_BYTES * i,
            u = new Uint32Array(bytes, pos, CLUSTER_BYTES / 4),
            v = new Float32Array(bytes, pos, CLUSTER_BYTES / 4);
          return {
            index: i,
            point: u[0] - 1,
            root: u[2],
            size: u[4],
            degree: u[7],
            total: v.slice(16, 19),
            stamp: u[19],
            response: v.slice(20, 23),
            tree: u[23],
            arity: u[28],
            level: u[29],
          };
        }).filter((v) => v.point >= 0)
      : [];
    return {
      nodes,
      retained: jobs.residentClusters
        ? Array.from(
            { length: jobs.residentClusters.size / RESIDENT_CLUSTER_BYTES },
            (_, i) => {
              const pos = residentOffset + i * RESIDENT_CLUSTER_BYTES;
              const u = new Uint32Array(bytes, pos, 12);
              return {
                trend: new Float32Array(bytes, pos + 48, 16),
                stamp: u[3],
                quality: new Float32Array(bytes, pos, 12)[7],
                anchor: u[8],
                size: u[10],
                age: u[11],
              };
            }
          ).filter((r) => r.stamp)
        : [],
      chain: (n: Uint32Array) => {
        const at = base + (n.byteOffset / PATH_BYTES) * CHAIN_BYTES;
        const u = new Uint32Array(bytes, at, CHAIN_BYTES / 4),
          floats = new Float32Array(bytes, at, CHAIN_BYTES / 4);
        return Array.from({ length: u[3] }, (_, j) => ({
          child: u[7 + j * 8],
          gain: floats[4 + j * 8],
          direct: floats[8 + j * 8],
          reverse: !!(u[11 + j * 8] >>> 31),
        }));
      },
      data: new Uint32Array(bytes, jobs.records.size, pool.size / 4),
      clusters,
    };
  };
  try {
    await jobs.prepare('test');
    // A reset cannot have live parents. Proposals read only pre-admission
    // records, so the first solve needs one build and one downward level.
    const solve = async (
      mode: 'direct' | 'batch' | 'fenced' | 'full' | 'grouped',
      validate = false
    ) => {
      device.queue.writeBuffer(pool, 0, patches);
      const stages: GraphStage[] = [];
      const input = device.createCommandEncoder();
      // A direct reset models an externally supplied empty graph whose
      // height is unknown. This exercises all levels with the same fences.
      const full = mode === 'full' || mode === 'grouped';
      if (full) jobs.encode(input, 0, true);
      const tail = jobs.encode(
        input,
        jobs.capacity,
        !full,
        4,
        4,
        undefined,
        false,
        undefined,
        mode === 'direct' ? undefined : stages
      );
      if (validate) {
        expect(stages.map((x) => x.label)).not.toContain('pathRefresh');
        expect(stages.map((x) => x.label)).toContain('pathDown');
      }
      const commands = [...stages.map((x) => x.buffer), tail.finish()];
      if (mode === 'fenced' || full) {
        for (const [i, command] of commands.entries()) {
          device.queue.submit([command]);
          if (graphFence(i, commands.length, mode !== 'grouped'))
            await device.queue.onSubmittedWorkDone();
        }
      } else {
        device.queue.submit(commands);
        await device.queue.onSubmittedWorkDone();
      }
    };
    if (import.meta.env.VITE_GRAPH_BENCH === '1') {
      // The tiny fixture measures CPU submission and driver round trips.
      // Rotate the order to avoid assigning every cold start to one mode.
      const modes = ['direct', 'batch', 'fenced', 'full', 'grouped'] as const;
      const timings = {
        full: [] as number[],
        grouped: [] as number[],
        direct: [] as number[],
        batch: [] as number[],
        fenced: [] as number[],
      };
      for (let i = 0; i < 35; i++) {
        for (let j = 0; j < modes.length; j++) {
          const mode = modes[(i + j) % modes.length];
          const start = performance.now();
          await solve(mode);
          if (i >= 5) timings[mode].push(performance.now() - start);
        }
      }
      console.log('[graph timing]', JSON.stringify(timings));
    }
    await solve('fenced', true);
    const copy = device.createCommandEncoder();
    copy.copyBufferToBuffer(jobs.records, 0, read, 0, jobs.records.size);
    device.queue.submit([copy.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const snapshot = new Uint32Array(
      read.getMappedRange().slice(0, jobs.records.size)
    );
    read.unmap();
    const counts = Array.from(
      { length: jobs.capacity },
      (_, i) => snapshot[i * (PATH_BYTES / 4) + 7]
    ).filter(Boolean);
    expect(counts.length).toBeGreaterThan(1);
    expect(counts.every((n) => n === 2)).toBe(true);
    raw[2] = 1;
    device.queue.writeBuffer(pool, 0, patches);
    expect((await step(true)).nodes).toHaveLength(0);
    raw[2] = 0;
    device.queue.writeBuffer(pool, 0, patches);
    const leaves = await step();
    expect(leaves.nodes.length).toBeGreaterThan(1);
    expect(leaves.clusters.every((v) => v.size === 1 && v.stamp === 0)).toBe(
      true
    );
    for (const n of leaves.nodes) {
      expect(n[5]).toBe(n[4] + 1);
      expect(n[7]).toBe(2);
    }
    const result = await step();
    const root = result.nodes.find((n) => n[7] === 4)!;
    expect(root).toBeDefined();
    const floats = new Float32Array(root.buffer, root.byteOffset, root.length);
    expect(floats[8]).toBeCloseTo(0.5 ** 4);
    expect(floats[12]).toBeCloseTo(1.875);
    expect(floats[11] / 4).toBeCloseTo(Math.log(0.5));
    const third = 4 + 2 * words;
    expect(result.data[third + f.direction + 7]).toBeGreaterThan(1);
    expect(result.data[third + f.observations]).toBe(1);
    expect(result.chain(root).map((v) => v.child & 0x7fffffff)).toEqual([
      0, 1, 2, 3,
    ]);
    for (const limit of [2, 3, 4]) {
      const resized = await step(false, 4, limit);
      const chain = resized.chain(root);
      expect(chain.length).toBe(limit);
      const end = chain[chain.length - 1];
      expect(end.gain).toBeCloseTo(0.5 ** 4);
      expect(end.direct).toBeCloseTo(1.875);
      expect(resized.data).toEqual(result.data);
    }
    // A 2-unit increase in the first emission and a simultaneous halving
    // of the second gain. Input to the third changes from 3.5 to 2.75.
    const value = (data: Uint32Array, i: number) =>
      new Float32Array(data.buffer, data.byteOffset, data.length)[i];
    const edit = await step(false, 4, 2, [
      [4 + f.direction + 4, 3],
      [4 + words + f.gain, 0.25],
    ]);
    expect(
      value(edit.data, third + 4) - value(result.data, third + 4)
    ).toBeCloseTo(-0.75);
    expect(
      value(edit.data, third + words + 4) -
        value(result.data, third + words + 4)
    ).toBeCloseTo(-0.375);
    expect(edit.data[third + f.direction + 7]).toBe(
      result.data[third + f.direction + 7]
    );
    expect(edit.nodes.find((n) => n[7] === 4)![19]).toBe(root[19]);
    const reversed = await step(false, 4, 2, [
      [4 + f.direction + 4, 1],
      [4 + words + f.gain, 0.5],
    ]);
    expect(value(reversed.data, third + 4)).toBeCloseTo(
      value(result.data, third + 4)
    );
    expect((await step()).data).toEqual(reversed.data);
    device.queue.writeBuffer(pool, (4 + f.gain) * 4, new Float32Array([0.25]));
    device.queue.writeBuffer(
      pool,
      (4 + f.observations) * 4,
      new Uint32Array([2])
    );
    const next = await step();
    const updated = next.nodes.find((n) => n[7] === 4)!;
    expect(
      new Float32Array(updated.buffer, updated.byteOffset, updated.length)[8]
    ).toBeCloseTo(0.25 * 0.5 ** 3);
    expect(updated[19]).toBe(2);
    expect(next.data[third + f.direction + 7]).toBe(
      result.data[third + f.direction + 7] + 1
    );
    device.queue.writeBuffer(pool, 8, new Uint32Array([1]));
    device.queue.writeBuffer(pool, (4 + 8) * 4, new Uint32Array([3]));
    expect((await step()).nodes.every((n) => n[4] !== 0 && n[7] === 2)).toBe(
      true
    );

    // Seed a verified graph using the actual anchor stamps from the ordered
    // path fixture. Block new proposals so only the graph under test evolves.
    const stamps = new Map<number, number>();
    for (const n of result.nodes.filter((n) => n[6] === 1)) {
      stamps.set(n[0], n[2]);
      stamps.set(n[1], n[3]);
    }
    expect(stamps.size).toBe(4);
    const graph = new Uint32Array(jobs.records.size / 4);
    const stride = PATH_BYTES / 4;
    let edges = 0;
    for (let a = 0; a < 4; a++)
      for (let b = 0; b < 4; b++) {
        if (a === b) continue;
        graph.set(
          [a, b, stamps.get(a)!, stamps.get(b)!, a, b, 1, 2],
          edges * stride
        );
        graph[edges * stride + 15] = 1;
        edges++;
      }
    // The seam of (0 -> 1) + (2 -> 3) supplies 1 -> 2. It must never
    // produce a second vote when a leaf also stores the same connection.
    graph.set([0, 8, 1, 1, 0, 3, 2, 4], edges * stride);
    graph[edges * stride + 15] = 1;
    // The synthetic clique starts with fully visible edges.
    for (let k = 0; k <= edges; k++)
      new Float32Array(graph.buffer)[k * stride + 71] = 1;
    raw[2] = 1;
    device.queue.writeBuffer(pool, 0, patches);
    device.queue.writeBuffer(jobs.records, 0, graph);
    const complete = await step();
    const rootGroup = complete.clusters.find((v) => v.index === v.root)!;
    expect(rootGroup.size).toBe(4);
    const top = complete.clusters.find((v) => v.index === rootGroup.tree)!;
    expect(top.arity).toBe(4);
    expect(top.level).toBe(1);
    // Each patch has D=1, G=.5 in red, so its steady state is 2.
    expect(rootGroup.total[0]).toBeCloseTo(8);
    expect(rootGroup.total[1]).toBe(0);
    expect(rootGroup.response[0]).toBeCloseTo(7 / 3);
    for (const v of complete.clusters) {
      expect(v.degree).toBe(3);
      expect(complete.data[4 + v.point * words + f.direction + 7]).toBe(4);
      expect(complete.data[4 + v.point * words + f.observations]).toBe(1);
    }
    expect((await step()).data).toEqual(complete.data);
    // Reducing fan-out changes only the tree. Four samples still collapse
    // into one response even when each branch has only two direct children.
    for (const limit of [2, 3]) {
      const capped = await step(false, limit);
      expect(capped.retained).toHaveLength(1);
      expect(capped.retained[0].size).toBe(4);
      const root = capped.clusters.find((v) => v.size === 4)!;
      const top = capped.clusters.find((v) => v.index === root.tree)!;
      expect(top.level).toBeGreaterThanOrEqual(2);
      expect(capped.clusters.every((v) => v.arity <= limit)).toBe(true);
      expect(capped.clusters.filter((v) => v.arity > 0).length).toBeGreaterThan(
        1
      );
      expect(root.total[0]).toBeCloseTo(8);
      expect(root.response[0]).toBeCloseTo(7 / 3);
      expect(capped.data).toEqual(complete.data);
    }
    // Raising every direct term by one doubles this closed solution.
    const editedCluster = await step(
      false,
      2,
      4,
      [0, 1, 2, 3].map((i) => [4 + i * words + f.direction + 4, 2])
    );
    expect(
      editedCluster.clusters.find((v) => v.size === 4)!.total[0]
    ).toBeCloseTo(16);
    for (let i = 0; i < 4; i++) {
      const p = 4 + i * words;
      expect(
        value(editedCluster.data, p + 4) - value(complete.data, p + 4)
      ).toBeCloseTo(2);
      expect(editedCluster.data[p + f.direction + 7]).toBe(
        complete.data[p + f.direction + 7]
      );
    }
    const undo = await step(
      false,
      2,
      4,
      [0, 1, 2, 3].map((i) => [4 + i * words + f.direction + 4, 1])
    );
    expect((await step()).data).toEqual(undo.data);
    // Change the source with no new trace. At gain 1/2 the four-member
    // closed solution is eight times the uniform direct source.
    const animate = async (red: number) => {
      for (let i = 0; i < 4; i++)
        device.queue.writeBuffer(
          pool,
          4 * (4 + i * words + f.direction + 4),
          new Float32Array([red])
        );
      return step(false, 2, 4, undefined, 0.1);
    };
    const rising = await animate(1.1);
    const rate = rising.retained[0].trend;
    expect(rate[15]).toBe(1);
    expect(rate[3]).toBeCloseTo(8);
    expect(
      rising.nodes.some(
        (n) => new Float32Array(n.buffer, n.byteOffset + 96, 16)[3] > 0
      )
    ).toBe(true);
    const curved = await animate(1.22);
    const second = curved.retained[0].trend;
    expect(second[15]).toBe(2);
    expect(second[3]).toBeCloseTo(8.8);
    expect(second[9]).toBeCloseTo(0.64);
    const predicted = curved.clusters.find((v) => v.size === 4)!.total[0];
    expect(predicted).toBeGreaterThan(9.6);
    expect(predicted).toBeLessThan(9.76);
    await animate(1);
    // Remove the redundant leaf, then remove the composed seam itself.
    graph[4 * stride + 7] = 0;
    device.queue.writeBuffer(jobs.records, 0, graph);
    expect((await step()).clusters.some((v) => v.size === 4)).toBe(true);
    graph[edges * stride + 7] = 0;
    device.queue.writeBuffer(jobs.records, 0, graph);
    expect((await step()).clusters.some((v) => v.size === 4)).toBe(false);
    // The same incomplete graph still has a finite directional solve.
    // Missing 1 -> 2 means doubling D1 gives X0=X3=110/49,
    // X1=X0+6/7 and X2=1+X0/2. An invented edge would give sum 10.
    jobs.setAdaptiveClusters(true);
    const uneven = patches.slice();
    uneven[4 + words + f.direction + 4] = 2;
    device.queue.writeBuffer(pool, 0, uneven);
    device.queue.writeBuffer(jobs.records, 0, graph);
    const incomplete = await step();
    expect(incomplete.retained).toHaveLength(1);
    expect(incomplete.retained[0].size).toBe(4);
    expect(incomplete.clusters.find((v) => v.size === 4)?.total[0]).toBeCloseTo(
      68 / 7,
      4
    );
    jobs.setAdaptiveClusters(false);
    // Lossless closed transport is singular. Do not inject a clamped solution.
    graph[4 * stride + 7] = 2;
    device.queue.writeBuffer(jobs.records, 0, graph);
    for (let i = 0; i < 4; i++) patches[4 + words * i + f.gain] = 1;
    device.queue.writeBuffer(pool, 0, patches);
    const singular = await step();
    expect(singular.clusters.find((v) => v.size === 4)?.stamp).toBe(0);
    for (let i = 0; i < 4; i++) patches[4 + words * i + f.gain] = 0.5;

    // Two disjoint reciprocal pairs. A strong link with a weak return
    // loses to two balanced links, even with the same arithmetic mean.
    expect(singular.retained).toHaveLength(0);
    const pairs = graph.slice();
    for (let e = 0; e <= edges; e++)
      if (![0, 3, 8, 11].includes(e)) pairs[e * stride + 7] = 0;
    device.queue.writeBuffer(jobs.records, 0, pairs);
    const weighted = patches.slice();
    function weight(id: number, g: number) {
      const base = 4 + id * words;
      weighted[base + f.mass] = g;
      weighted[base + f.mass2] = g * g;
      weighted.fill(g, base + f.gain, base + f.gain + 3);
    }
    weight(0, 0.875);
    weight(1, 0.125);
    device.queue.writeBuffer(pool, 0, weighted);
    jobs.setClusterCapacity(2);
    await jobs.prepare('test');
    expect(jobs.residentClusters!.size).toBe(2 * RESIDENT_CLUSTER_BYTES);
    const both = await step();
    expect(both.retained.map((r) => r.anchor)).toEqual([2, 0]);
    expect(both.retained[0].quality).toBeCloseTo(Math.log(0.5));
    expect(both.retained[1].quality).toBeCloseTo(Math.log(0.875 * 0.125) / 2);
    jobs.setClusterCapacity(1);
    await jobs.prepare('test');
    const limited = await step();
    expect(limited.retained.map((r) => r.anchor)).toEqual([2]);
    expect(limited.retained[0].age).toBe(2);
    expect(limited.nodes).toHaveLength(4);
    expect(limited.clusters.filter((v) => v.stamp)).toHaveLength(1);
    // Equal scores preserve the incumbent even against a smaller anchor.
    weight(0, 0.5);
    weight(1, 0.5);
    device.queue.writeBuffer(pool, 0, weighted);
    expect((await step()).retained[0].anchor).toBe(2);
    weight(0, 0.75);
    weight(1, 0.75);
    device.queue.writeBuffer(pool, 0, weighted);
    expect((await step()).retained[0]).toMatchObject({ anchor: 0, age: 1 });
    // Losing a return invalidates even the strongest cached cluster.
    pairs[3 * stride + 7] = 0;
    device.queue.writeBuffer(jobs.records, 0, pairs);
    expect((await step()).retained[0]).toMatchObject({ anchor: 2, age: 1 });
    jobs.setClusterCapacity(0);
    expect(jobs.residentClusters).toBeUndefined();
    expect(jobs.clusters).toBeUndefined();
    await jobs.prepare('test');
    expect((await step()).nodes).toHaveLength(3);
    jobs.setClusterCapacity(1024);
    expect(jobs.residentClusters!.size).toBe(8 * RESIDENT_CLUSTER_BYTES);
    await jobs.prepare('test');

    // Exercise discovery too. The second patch now faces the first, with
    // compatible incident and outgoing directions at both ends.
    const facing = patches.slice();
    const ids = new Uint32Array(facing.buffer);
    ids[0] = 2;
    ids[2] = 0;
    for (let i = 0; i < 2; i++) {
      const p = 4 + i * words,
        d = p + f.direction;
      facing[d + 3] = 1;
      facing[d + 2] = facing[d + 10] = i === 0 ? 1 : -1;
      facing.fill(i, p + f.mean + 2, p + f.mean + 6);
    }
    // L0=1+.5*L1, L1=2+.25*L0.
    facing[4 + words + f.direction + 4] = 2;
    facing[4 + words + f.gain] = 0.25;
    device.queue.writeBuffer(pool, 0, facing);
    // Switch just the second material to the smooth metal at normal
    // incidence. Two directional exits solve L0=1+.5*L1 and L1=2+L0.
    device.queue.writeBuffer(pool, 12, new Uint32Array([1]));
    const metalPair = await step(true);
    expect(metalPair.clusters.find((v) => v.size === 2)?.total[0]).toBeCloseTo(
      10,
      3
    );
    // Force an independently known directional derivative. The ramp
    // between frames alone would give 4.0, the propagated rate gives 4.8.
    const ramp = facing.slice();
    new Uint32Array(ramp.buffer)[3] = 1;
    ramp[4 + f.direction + 4] = 1.1;
    ramp[4 + f.temporal + 3] = 1.2;
    ramp[4 + f.temporal + 15] = ramp[4 + words + f.temporal + 15] = 1;
    device.queue.writeBuffer(pool, 0, ramp);
    const movingMetal = await step(false, 4, 4, undefined, 0.1);
    expect(movingMetal.retained[0].trend[3]).toBeCloseTo(4.8, 3);
    device.queue.writeBuffer(pool, 0, facing);
    const pair = await step(true);
    expect(pair.nodes.length).toBe(2);
    expect(pair.clusters.find((v) => v.size === 2)?.total[0]).toBeCloseTo(
      34 / 7
    );
    const after = new Float32Array(
      pair.data.buffer,
      pair.data.byteOffset,
      pair.data.length
    );
    // Each original patch has one prior observation of equal weight.
    expect(after[4 + 4]).toBeCloseTo((8 + 18 / 7) / 2);
    expect(after[4 + words + 4]).toBeCloseTo(16 / 7 / 2);

    // The test any-hit predicate is globally blocked. Only inverse BVH
    // candidates should see that predicate change.
    const far = new Float32Array([3, 3, 3, 4, 4, 4]);
    const hit = new Float32Array([-0.1, -0.1, 0.4, 0.1, 0.1, 0.6]);
    const moved = (bounds: Float32Array) =>
      step(false, 4, 4, undefined, 0.02, bounds);
    device.queue.writeBuffer(pool, 8, new Uint32Array([1]));
    const miss = await moved(far);
    expect(miss.retained).toHaveLength(1);
    expect(miss.nodes.every((n) => n[51] === 0)).toBe(true);
    const blocked = await moved(new Float32Array([...far, ...hit]));
    expect(blocked.nodes).toHaveLength(2);
    expect(blocked.nodes.every((n) => (n[51] & 1) === 1)).toBe(true);
    expect(blocked.retained).toHaveLength(0);
    expect(value(blocked.data, 8)).toBeCloseTo(4);
    expect(value(blocked.data, 8 + words)).toBeCloseTo(0);
    const dormant = await moved(hit);
    expect(dormant.data).toEqual(blocked.data);
    device.queue.writeBuffer(pool, 8, new Uint32Array([0]));
    const open = await moved(new Float32Array([...hit, ...far]));
    expect(open.nodes.every((n) => (n[51] & 3) === 0)).toBe(true);
    expect(open.retained).toHaveLength(1);
    for (const i of [8, 8 + words])
      expect(value(open.data, i)).toBeCloseTo(after[i]);
    // With cluster solving disabled, verified back-links still provide
    // feedback. Y0=1+.25*(8+Y1), Y1=2+.25*Y0.
    jobs.dispose();
    jobs = createPathJobs(gpu, 17, source, words, false);
    await jobs.prepare('chain');
    device.queue.writeBuffer(pool, 0, facing);
    const loop = await step(true);
    const forward = loop.chain(loop.nodes.find((n) => n[4] === 0)!);
    expect(forward[0].reverse).toBe(true);
    const y0 = 3.5 / (1 - 0.25 * 0.25);
    expect(forward[0].direct + 8 * forward[0].gain).toBeCloseTo(y0);
    expect(forward[1].direct + 8 * forward[1].gain).toBeCloseTo(2 + 0.25 * y0);
    // A single directed edge. The donor stays unchanged while the
    // receiver moves onto the glossy lobe of the test BSDF. Its gain
    // rises from .25 to 1, with no change to incoming radiance.
    const single = new Uint32Array(jobs.records.size / 4);
    single.set(loop.nodes.find((n) => n[4] === 0)!);
    single[19] = single[23] = single[47] = 0;
    ids[2] = 1; // Reject new links.
    device.queue.writeBuffer(pool, 0, facing);
    device.queue.writeBuffer(jobs.records, 0, single);
    const baseLight = await step();
    const dst = 4 + words;
    const transport = dst + f.direction + 11;
    // This fixture has one traced and one path observation.
    expect(baseLight.data[dst + f.direction + 7]).toBe(2);
    expect(baseLight.data[dst + f.observations]).toBe(1);
    const fraction = 0.5;
    device.queue.writeBuffer(pool, 12, new Uint32Array([1]));
    const glossy = await moved(far);
    expect(value(glossy.data, dst + 4)).toBeCloseTo(
      value(baseLight.data, dst + 4)
    );
    expect(
      value(glossy.data, transport) - value(baseLight.data, transport)
    ).toBeCloseTo(0.75 * 5 * fraction);
    expect(value((await moved(far)).data, transport)).toBeCloseTo(
      value(glossy.data, transport)
    );
    device.queue.writeBuffer(pool, 12, new Uint32Array([0]));
    expect(value((await moved(far)).data, transport)).toBeCloseTo(
      value(baseLight.data, transport)
    );
    ids[2] = 0;
    // Compare the four-child tridiagonal solve with independent repeated
    // propagation. The test graph contains a verified reverse at each seam.
    graph[edges * stride + 7] = 4;
    device.queue.writeBuffer(jobs.records, 0, graph);
    device.queue.writeBuffer(pool, 0, patches);
    const repeated = await step();
    const chain = repeated.chain(repeated.nodes.find((n) => n[7] === 4)!);
    expect(chain.map((t) => t.reverse)).toEqual([true, true, true, false]);
    let reference = [0, 0, 0, 0];
    for (let k = 0; k < 60; k++) {
      const [a, b, c, d] = reference;
      reference = [
        1 + 0.25 * (8 + b),
        1 + 0.25 * (a + c),
        1 + 0.25 * (b + d),
        1 + 0.5 * c,
      ];
    }
    chain.forEach((t, j) =>
      expect(t.direct + 8 * t.gain).toBeCloseTo(reference[j], 5)
    );
    // A chain of two already solved paths can have its own back-link.
    const nested = await step(false, 4, 2);
    const pairOfPaths = nested.chain(nested.nodes.find((n) => n[7] === 4)!);
    expect(pairOfPaths.length).toBe(2);
    expect(pairOfPaths[0].reverse).toBe(true);
    // An occluded child shuts off the incoming transfer in its parent but
    // the three downstream direct terms remain. Reopening must reverse
    // the update without admission or any additional observation.
    const linear = new Uint32Array(graph.length);
    linear.set(graph.subarray(0, stride), 0);
    linear.set(graph.subarray(8 * stride, 9 * stride), stride);
    linear.set([0, 1, 1, 1, 0, 3, 2, 4], 2 * stride);
    linear[2 * stride + 15] = 1;
    new Float32Array(linear.buffer)[2 * stride + 71] = 1;
    for (let j = 0; j < 3; j++)
      new Float32Array(linear.buffer)[j * stride + 22] = -1;
    device.queue.writeBuffer(jobs.records, 0, linear);
    device.queue.writeBuffer(pool, 0, patches);
    const clear = await step();
    const shadow = await moved(hit);
    expect(shadow.nodes.map((n) => n[51] & 3)).toEqual([1, 0, 2]);
    expect(shadow.chain(shadow.nodes[2]).at(-1)?.gain).toBe(0);
    expect(shadow.chain(shadow.nodes[2]).at(-1)?.direct).toBeCloseTo(1.75);
    for (let j = 1; j <= 3; j++) {
      expect(value(shadow.data, 8 + j * words)).toBeCloseTo(
        [0, 0, 0.5, 0.75][j]
      );
      expect(shadow.data[4 + j * words + f.direction + 7]).toBe(
        clear.data[4 + j * words + f.direction + 7]
      );
    }
    device.queue.writeBuffer(pool, 8, new Uint32Array([0]));
    const recovered = await moved(hit);
    expect(recovered.nodes.map((n) => n[51] & 3)).toEqual([0, 0, 0]);
    for (let j = 1; j <= 3; j++)
      expect(value(recovered.data, 8 + j * words)).toBeCloseTo(
        value(clear.data, 8 + j * words)
      );
    // Missing bounds must revalidate every seam, not reuse blindly.
    device.queue.writeBuffer(pool, 8, new Uint32Array([1]));
    const allBlocked = await moved(new Float32Array(0));
    expect(allBlocked.nodes.map((n) => n[51] & 3)).toEqual([1, 1, 3]);
    // With seed 42 and two slots the only candidate is 0 -> 1. Exposing
    // point 2 then proposes 1 -> 2 against the same, full one-entry cache.
    jobs.dispose();
    jobs = createPathJobs(gpu, 1, source, words, false);
    expect(jobs.clusters).toBeUndefined();
    await jobs.prepare('one');
    raw[2] = 0;
    raw[0] = 2;
    device.queue.writeBuffer(pool, 0, patches);
    expect((await step(true)).nodes[0][4]).toBe(0);
    raw[0] = 3;
    patches[third + f.mass] = 0.125;
    device.queue.writeBuffer(pool, 0, patches);
    expect((await step()).nodes[0][4]).toBe(0);
    patches[third + f.mass] = 1;
    device.queue.writeBuffer(pool, 0, patches);
    const winner = (await step()).nodes[0];
    expect(winner[4]).toBe(1);
    expect(winner[5]).toBe(2);
    expect(winner[15]).toBe(2);

    // Two reciprocal pairs exchange ranks. The reference observations belong
    // to their anchors, independently of which resident slot won this frame.
    jobs.dispose();
    const stats = gpu.createStorageBuffer(
      RESIDUAL_BYTES * (4 + 17 + 4),
      'Test graph residuals',
      GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    );
    try {
      const input = new Float32Array(16 * 4);
      for (let j = 0; j < 4; j++) {
        new Uint32Array(input.buffer)[j * 16 + 7] = j + 1;
        input[j * 16 + 12] = j + 2;
        input[j * 16 + 15] = 1;
      }
      device.queue.writeBuffer(stats, 0, input);
      jobs = createPathJobs(
        gpu,
        17,
        (x) =>
          source(x) +
          residualMomentsWGSL +
          x.bindVarBuffer('storage', 'graphResidual:array<Residual>', stats) +
          'fn residualKey(p:u32)->u32{return p+1u;} fn residualPoint(p:u32,b:vec3f)->vec3f{return b;}',
        words,
        true,
        2,
        true
      );
      await jobs.prepare('residuals');
      const ordered = graph.slice();
      for (let e = 0; e <= edges; e++)
        if (![0, 3, 8, 11].includes(e)) ordered[e * stride + 7] = 0;
      device.queue.writeBuffer(jobs.records, 0, ordered);
      raw[0] = 4;
      raw[2] = 1;
      weighted.set(patches);
      weight(2, 0.5);
      weight(0, 0.25);
      device.queue.writeBuffer(pool, 0, weighted);
      expect((await step()).retained.map((r) => r.anchor)).toEqual([2, 0]);
      weight(0, 0.75);
      device.queue.writeBuffer(pool, 0, weighted);
      expect((await step()).retained.map((r) => r.anchor)).toEqual([0, 2]);
      const cmd = device.createCommandEncoder();
      cmd.copyBufferToBuffer(
        stats,
        21 * RESIDUAL_BYTES,
        read,
        0,
        2 * RESIDUAL_BYTES
      );
      device.queue.submit([cmd.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const bytes = read.getMappedRange().slice(0);
      read.unmap();
      const first = readResidual(bytes, 0),
        second = readResidual(bytes, 1);
      expect(first.count).toBe(2);
      expect(second.count).toBe(2);
      expect(first.probes).toBe(4);
      expect(first.corrected[0]).toBeCloseTo(5);
      expect(second.corrected[0]).toBeCloseTo(9);
    } finally {
      stats.destroy();
    }

    // Exercise internal traversal, including sparse subtrees, at the
    // renderer's default capacity. The tiny fixture has only one level.
    jobs.dispose();
    jobs = createPathJobs(gpu, 4096, source, words, false);
    await jobs.prepare('deep');
    raw[0] = 4;
    raw[2] = 1;
    device.queue.writeBuffer(pool, 0, patches);
    device.queue.writeBuffer(jobs.records, 0, linear);
    const deep = device.createCommandEncoder();
    jobs.encode(deep, 0, false, 4, 4, undefined, false, {
      dt: 0.02,
      moved: true,
      bounds: hit,
    });
    deep.copyBufferToBuffer(jobs.records, 0, read, 0, 3 * PATH_BYTES);
    device.queue.submit([deep.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const flags = new Uint32Array(read.getMappedRange().slice(0));
    read.unmap();
    expect([0, 1, 2].map((i) => flags[i * stride + 51] & 3)).toEqual([1, 0, 2]);
  } finally {
    read.destroy();
    jobs.dispose();
    pool.destroy();
    gpu.dispose();
  }
}, 120000);
