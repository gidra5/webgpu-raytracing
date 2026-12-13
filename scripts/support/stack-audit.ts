import type { GPUContext } from '../../src/gpu';
import type { PointPool } from '../../src/pointPool';
import {
  sparseRecordFields,
  type SparseHistoryLayout,
} from '../../src/sparseHistory';

export interface Checkpoint {
  gpu: GPUContext;
  pool: PointPool;
  primary: GPUBuffer[];
  index: number;
  bank: number;
  r: {
    primaryLayout: SparseHistoryLayout;
    sparseLayout: SparseHistoryLayout;
    input: GPUBuffer;
    auditWords?: number;
    histories: GPUBuffer[];
    width: number;
    height: number;
    metadataInPool: boolean;
    transientWord: number;
    countCells: number;
    countWord: number;
    rebuildCounts: boolean;
    rebuildIntervals: boolean;
    resetClassification: boolean;
    nativeLayout: { planes: { view: number; kind: number }[] };
  };
  migrate: (classify?: boolean) => Promise<void>;
  present: () => Promise<GPUTexture>;
}
async function read(d: GPUDevice, b: GPUBuffer, n: number, at = 0) {
  const stage = d.createBuffer({
    size: n,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const e = d.createCommandEncoder();
    e.copyBufferToBuffer(b, at, stage, 0, n);
    d.queue.submit([e.finish()]);
    await stage.mapAsync(GPUMapMode.READ);
    return new Uint32Array(stage.getMappedRange().slice(0));
  } finally {
    stage.destroy();
  }
}
// Inputs include the unmodified previous bank, projection uniforms, clock,
// allocation metadata and all live optical payloads. Save only the writable
// subset. Previous bank and camera state stay bound throughout the replay.
export async function checkpoint({
  gpu,
  pool,
  primary,
  index,
  r,
  bank,
}: Checkpoint) {
  const d = gpu.device;
  if (r.auditWords) {
    const e = d.createCommandEncoder();
    e.clearBuffer(r.input, r.input.size - r.auditWords * 4, r.auditWords * 4);
    d.queue.submit([e.finish()]);
  }
  const saved = [
    r.input,
    primary[index],
    r.histories[1 - bank],
    ...pool.buffers(),
  ];
  const flags = {
    rebuildCounts: r.rebuildCounts,
    rebuildIntervals: r.rebuildIntervals,
    resetClassification: r.resetClassification,
  };
  const total = saved.reduce((s, b) => s + b.size, 0);
  const chunks: { b: GPUBuffer; at: number; bytes: Uint32Array }[] = [];
  for (const b of saved) {
    if (
      !(b.usage & GPUBufferUsage.COPY_SRC) ||
      !(b.usage & GPUBufferUsage.COPY_DST)
    )
      throw Error('Replay needs a copyable ' + b.label);
    for (let at = 0; at < b.size; at += 32 << 20) {
      chunks.push({
        b,
        at,
        bytes: await read(d, b, Math.min(32 << 20, b.size - at), at),
      });
    }
  }
  return {
    total,
    async reasons() {
      const n = (r.auditWords ?? 0) * 4;
      return n ? read(d, r.input, n, r.input.size - n) : undefined;
    },
    async restore() {
      Object.assign(r, flags);
      for (const { b, at, bytes } of chunks) {
        d.queue.writeBuffer(b, at, bytes.buffer as ArrayBuffer);
        if (at % (128 << 20) === 0) await d.queue.onSubmittedWorkDone();
      }
    },
  };
}
// Compact one row per ownership reference. Assignment is derived from the
// live sparse directory and quota counts, never from allocator high water.
const stride = 6;
export async function census({
  gpu,
  pool,
  r,
  primary,
  index,
  bank,
}: Checkpoint) {
  const d = gpu.device,
    fields = sparseRecordFields(pool.words);
  const out = d.createBuffer({
    size: 4 + stride * 4 * pool.capacity,
    usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.STORAGE,
  });
  const tables: GPUBuffer[] = [];
  const labels: string[] = [];
  try {
    const encoder = d.createCommandEncoder();
    for (const aux of [false, true]) {
      const layout = aux ? r.sparseLayout : r.primaryLayout;
      if (!layout.shared) throw Error('Paired replay needs canonical samples');
      const table: number[] = [];
      layout.planes.forEach((p, i) => {
        const meta = aux ? r.nativeLayout.planes[i] : { view: 0, kind: 0 };
        p.levels.forEach((l, j) => {
          table.push(
            l.first,
            p.dense,
            layout.directory + l.first - p.dense - p.width * p.height,
            labels.length * 4 + Number(j > 0)
          );
          labels.push([meta.view, meta.kind, j].join('/'));
        });
      });
      const ranges = gpu.createStorageBuffer(
        table.length * 4,
        'Audit grid bounds',
        GPUBufferUsage.COPY_DST
      );
      tables.push(ranges);
      d.queue.writeBuffer(ranges, 0, new Uint32Array(table));
      const pipeline = gpu.computePipeline({
        entryPoint: 'auditOwners',
        shader: (b) => `
 ${pool.shader(b)}
 ${b.bindVarBuffer('read-only-storage', 'ranges:array<vec4u>', ranges)}
 ${b.bindVarBuffer('read-only-storage', 'arena:array<u32>', aux ? r.histories[bank] : primary[index])}
 ${b.bindVarBuffer('read-only-storage', 'counts:array<u32>', r.input)}
 struct AuditRows{count:atomic<u32>,words:array<u32>}
 ${b.bindVarBuffer('storage', 'audit:AuditRows', out)}
 @compute @workgroup_size(128)fn auditOwners(@builtin(global_invocation_id)t:vec3u){
 let cell=t.x+t.y*8388480u;
 if cell>=${layout.cells}u{return;}
 let c=counts[${r.countWord + bank * r.countCells + (aux ? r.primaryLayout.cells : 0)}u+cell];
 let own=c&255u;let near=own+((c>>8u)&255u);let n=near+((c>>16u)&255u);
 if n==0u{return;}
 var lo=0u;var hi=arrayLength(&ranges);
 while lo+1u<hi{let m=(lo+hi)/2u;if ranges[m].x>cell{hi=m;}else{lo=m;}}
 let level=ranges[lo];
 var rec=level.y+cell-level.x;
 if (level.w&1u)!=0u{
 let h=arena[level.z+cell-level.x];
 if h==0u||h==0xffffffffu{return;}
 rec=${layout.dense}u+h-1u;
 }
 for(var j=0u;j<min(n,${layout.capacity}u);j++){
 let p=arena[${layout.payload}u+rec*${layout.capacity}u+j]-1u;
 if p>=pointPool.capacity{continue;}
 let birth=pointPoolRecordWord(p,8u);if birth==0u{continue;}
 let base=atomicAdd(&audit.count,1u)*${stride}u;
 let dest=${r.metadataInPool ? 'pointPoolLoad(pointPool.capacity*' + (pool.words + 2) + 'u+p+1u)' : 'counts[' + (r.transientWord + 5) + 'u+p]'};
 audit.words[base]=p;audit.words[base+1u]=(birth&0x7fffffffu)|(u32(dest<${r.width * r.height}u)<<31u);
 audit.words[base+2u]=(level.w&~3u)+u32(j>=own)+u32(j>=near);
 audit.words[base+3u]=${fields.gi || fields.directional ? 'pointPoolRecordWord(p,' + (fields.directional ? fields.direction + 7 : fields.state) + 'u)' : '1u'};
 audit.words[base+4u]=${fields.physical ? 'pointPoolRecordWord(p,' + (fields.connection + 14) + 'u)' : '0u'};
 audit.words[base+5u]=${fields.physical ? 'pointPoolRecordWord(p,' + (fields.connection + 16) + 'u)&0x7fffffffu' : '1u'};
 }
 }`,
      });
      gpu.computePass(encoder, { label: 'Audit cache ownership' }, (pass) => {
        pass.setPipeline(pipeline.pipeline);
        pipeline.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
        pass.dispatchWorkgroups(
          Math.min(65535, Math.ceil(layout.cells / 128)),
          Math.ceil(layout.cells / 8388480)
        );
      });
    }
    d.queue.submit([encoder.finish()]);
    const n = (await read(d, out, 4))[0];
    if (n > pool.capacity) throw Error('Audit output capacity exceeded');
    return {
      labels,
      rows: n ? await read(d, out, n * stride * 4, 4) : new Uint32Array(),
    };
  } finally {
    out.destroy();
    for (const b of tables) b.destroy();
  }
}
export type Survey = Awaited<ReturnType<typeof census>>;

// Monotone IDs live outside the cache. Only use the allocator handle to
// carry the tag between banks. A release/reallocation starts a new lifetime.
// Use a flat row lookup for the monotone tags. A JS Map per census makes
// 1440p trajectories run out of heap before the GPU reaches its limit.
class OwnerIndex {
  ids: Uint32Array;
  rows: Uint32Array;
  size = 0;
  constructor(start: number, count: number) {
    this.ids = new Uint32Array(count);
    this.rows = new Uint32Array(start + count);
  }
  get(id: number) {
    const row = this.rows[id];
    return row ? row - 1 : undefined;
  }
  has(id: number) {
    return !!this.rows[id];
  }
  put(id: number, row: number) {
    if (!this.has(id)) this.ids[this.size++] = id;
    this.rows[id] = row + 1;
  }
  shared(other: OwnerIndex) {
    let n = 0;
    for (let i = 0; i < this.size; i++) if (other.has(this.ids[i])) n++;
    return n;
  }
}
export class Lineage {
  next = 1;
  frame = 0;
  firstSeen = new Uint32Array(0);
  last = new Uint32Array(0);
  identify(s: Survey, advance = true) {
    let length = 0;
    for (let i = 0; i < s.rows.length; i += stride)
      length = Math.max(length, s.rows[i] + 1);
    const count = s.rows.length / stride;
    const table = new Uint32Array(length * 2);
    const samples = new OwnerIndex(this.next, count);
    if (this.firstSeen.length < this.next + count) {
      const grown = new Uint32Array(
        Math.max(this.next + count, this.firstSeen.length * 2)
      );
      grown.set(this.firstSeen);
      this.firstSeen = grown;
    }
    for (let i = 0; i < s.rows.length; i += stride) {
      const at = s.rows[i] * 2,
        birth = s.rows[i + 1] & 0x7fffffff;
      let id = table[at];
      if (!id) {
        id = this.last[at + 1] === birth ? this.last[at] : this.next++;
        if (!id) throw Error('Missing sample birth');
        if (id >= samples.rows.length - count) this.firstSeen[id] = this.frame;
        table[at] = id;
        table[at + 1] = birth;
      }
      const other = samples.get(id);
      if (other === undefined || s.rows[i + 2] < s.rows[other + 2])
        samples.put(id, i);
    }
    if (advance) {
      this.last = table;
      this.frame++;
    }
    return { ...s, samples };
  }
}
export type Owners = ReturnType<Lineage['identify']>;
export function survival(
  before: Owners,
  after: Owners,
  base?: Owners,
  details = false,
  lineage?: Lineage,
  reasons?: Uint32Array
) {
  let visible = 0,
    visibleLoss = 0,
    visibleBefore = 0,
    stillVisible = 0,
    lost = 0,
    evicted = 0,
    recovered = 0,
    moved = 0,
    updates = 0,
    mass = 0,
    paths = 0,
    completed = 0,
    lostPaths = 0,
    depth = 0,
    frontOwners = 0,
    afterDepth = 0,
    finished = 0;
  const reasonsLost = {
    unclassified: 0,
    noInterval: 0,
    depthMismatch: 0,
    noAdmission: 0,
    unretainedOffer: 0,
  };
  const breakdown: Record<string, number[]> = {};
  let ageSum = 0;
  for (let k = 0; k < before.samples.size; k++) {
    const id = before.samples.ids[k],
      i = before.samples.get(id)!;
    const j = after.samples.get(id),
      state = before.rows[i + 4],
      where = before.rows[i + 2];
    const gone = j === undefined;
    const eligible = !!(before.rows[i + 1] >>> 31),
      usable = !gone && !!(after.rows[j + 1] >>> 31);
    if (eligible) visibleBefore++;
    if (usable) visible++;
    if (eligible && usable) stillVisible++;
    const bj = base?.samples.get(id);
    if (bj !== undefined && base!.rows[bj + 1] >>> 31 && !usable) visibleLoss++;
    if (state) {
      paths++;
      depth += state & 0xffffff;
      completed += Number(!!(state & 0xc0000000) && before.rows[i + 3] > 0);
      if (gone) lostPaths++;
      else {
        afterDepth += after.rows[j + 4] & 0xffffff;
        finished += Number(
          !!(after.rows[j + 4] & 0xc0000000) && after.rows[j + 3] > 0
        );
      }
    }
    const extra = !!base?.samples.has(id) && gone,
      back = !!base && !base.samples.has(id) && !gone;
    if (extra) evicted++;
    if (back) recovered++;
    if (gone) {
      lost++;
      if (reasons) {
        const p = before.rows[i];
        const flag = (reasons[p >>> 3] >>> ((p & 7) * 4)) & 15;
        if (flag & 8) reasonsLost.unretainedOffer++;
        else if (flag & 4) reasonsLost.noAdmission++;
        else if (flag & 2) reasonsLost.depthMismatch++;
        else if (flag & 1) reasonsLost.noInterval++;
        else reasonsLost.unclassified++;
      }
      if (lineage) ageSum += lineage.frame - 1 - lineage.firstSeen[id];
      updates += before.rows[i + 3];
      mass += before.rows[i + 5];
    } else {
      if (after.rows[j + 2] !== where) moved++;
      if (after.rows[j + 2] < 4) frontOwners++;
    }
    if (details) {
      const key =
        before.labels[where >>> 2] +
        '/' +
        ['own', 'neighbor', 'grace'][where & 3];
      const r = (breakdown[key] ??= [0, 0, 0, 0, 0]);
      r[0]++;
      r[1] += Number(gone);
      r[2] += Number(extra);
      r[3] += Number(back);
      r[4] += Number(!gone && after.rows[j! + 2] !== where);
    }
  }
  const previous = before.samples.size,
    retained = previous - lost;
  return {
    visible,
    visibleLoss,
    visibleBefore,
    stillVisible,
    previous,
    retained,
    success: previous ? retained / previous : null,
    occupancy: after.samples.size,
    admitted: after.samples.size - retained,
    frontOwners,
    lost,
    evicted,
    recovered,
    moved,
    updates,
    mass,
    paths,
    completed,
    lostPaths,
    depth,
    afterDepth,
    finished,
    ...(reasons ? reasonsLost : {}),
    ...(lineage ? { expired: lost, ageSum } : {}),
    ...(details ? { breakdown } : {}),
  };
}
