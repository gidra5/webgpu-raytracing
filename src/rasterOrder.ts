import type { Material, Model } from './scene/geometry';
import type { RasterExperiment } from './rasterWork';
import { RASTER_CHUNK_TRIANGLES as width } from './rasterChunks';

export function buildRasterOrder(
  models: Model[],
  materials: Material[],
  split: boolean,
  arrange: (m: Model, ids: number[]) => void,
  mixed = false
) {
  const meshes = [...new Set(models.map((m) => m.source ?? m))];
  const ids = new Uint32Array(meshes.reduce((n, m) => n + m.faces.length, 0));
  type Range = { first: number; triangles: number; category: number };
  const pieces = new Map<Model, Range[]>();
  let at = 0,
    degenerate = 0;
  for (const m of meshes) {
    const start = at,
      ranges: Range[] = [];
    pieces.set(m, ranges);
    const emit = (list: number[], category: number) => {
      if (!list.length) return;
      arrange(m, list);
      ranges.push({ first: at, triangles: list.length, category });
      for (const i of list) ids[at++] = start + i;
    };
    const byClass: number[][] = [[], [], []];
    for (let i = 0; i < m.faces.length; i++) {
      const f = m.faces[i],
        mat = materials[f.materialIdx];
      if (!f.area) degenerate++;
      const category =
        split && (mat?.alphaCutoff ?? -1) >= 0
          ? mat.baseColorTexture
            ? 2
            : 1
          : 0;
      byClass[category].push(i);
      if (mixed && (i + 1) % width === 0) {
        byClass.forEach(emit);
        for (const list of byClass) list.length = 0;
      }
    }
    byClass.forEach(emit);
  }
  const draws: { first: number; triangles: number; object: number }[] = [],
    ends: number[] = [];
  let count = 0;
  for (let category = 0; category < (split ? 3 : 1); category++) {
    models.forEach((m, object) => {
      for (const p of pieces.get(m.source ?? m)!)
        if (p.category === category) {
          draws.push({ ...p, object });
          count += Math.ceil(p.triangles / width);
        }
    });
    ends.push(count);
  }
  return { ids, draws, ends, degenerate };
}

// Compaction is stable. Locate material boundaries in the culled stream
// without scanning or copying it again.
export function splitDraws(
  { gpu, work, own }: Parameters<RasterExperiment>[0],
  ends: number[]
) {
  if (work.direct) throw Error('Split needs indirect draws');
  const buffer = gpu.tagResource(
    gpu.device.createBuffer({
      size: 48 * work.projections.length,
      label: 'Material draw ranges',
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.COPY_SRC,
    }),
    'acceleration'
  );
  own(buffer);
  const pipeline = gpu.computePipeline({
    entryPoint: 'splitRanges',
    shader: (b) => `
 ${b.bindVarBuffer('read-only-storage', 'args:array<vec4u>', work.arguments)}
 ${b.bindVarBuffer('read-only-storage', 'refs:array<u32>', work.candidates(0))}
 ${b.bindVarBuffer('storage', 'output:array<vec4u>', buffer)}
 fn bound(start:u32,count:u32,key:u32)->u32{
 var l=0u;var h=count;
 while l<h{let mid=(l+h)/2u;let before=refs[start+mid]<key;
 l=select(l,mid+1u,before);h=select(mid,h,before);}
 return l;
 }
 @compute @workgroup_size(32)fn splitRanges(@builtin(global_invocation_id)id:vec3u){
 if id.x>=${work.projections.length}u{return;}
 let a=args[id.x];let p=bound(a.w,a.y,${ends[0]}u);let q=bound(a.w,a.y,${ends[1]}u);
 let i=id.x*3u;
 output[i]=vec4u(a.x,p,0u,a.w);
 output[i+1u]=vec4u(a.x,q-p,0u,a.w+p);
 output[i+2u]=vec4u(a.x,a.y-q,0u,a.w+q);
 }`,
  });
  return {
    buffer,
    encode(e: GPUCommandEncoder) {
      gpu.computePass(e, { label: 'Material chunk ranges' }, (p) => {
        p.setPipeline(pipeline.pipeline);
        pipeline.bindGroups.forEach((g, i) => p.setBindGroup(i, g));
        p.dispatchWorkgroups(Math.ceil(work.projections.length / 32));
      });
    },
  };
}

// Split on centroid medians, keeping leaves aligned to whole chunks. Use
// selection for internal nodes and sort only the final leaves. A primitive
// ID tie-break gives the same order as fully sorting at every level.
export function orderLongestAxis(mesh: Model, ids: number[]) {
  if (ids.length <= width) return;
  const xyz = new Float32Array(mesh.faces.length * 3);
  for (const i of ids) {
    const f = mesh.faces[i],
      p = mesh.vertices[f.points[0].position];
    for (let j = 0; j < 3; j++) xyz[3 * i + j] = p[j] + (f.e1[j] + f.e2[j]) / 3;
  }
  function partition(first: number, last: number) {
    const lo = [Infinity, Infinity, Infinity],
      hi = [-Infinity, -Infinity, -Infinity];
    for (let t = first; t < last; t++) {
      const j = 3 * ids[t];
      for (let k = 0; k < 3; k++) {
        lo[k] = Math.min(lo[k], xyz[j + k]);
        hi[k] = Math.max(hi[k], xyz[j + k]);
      }
    }
    let axis = 0;
    for (let j = 1; j < 3; j++)
      if (hi[j] - lo[j] > hi[axis] - lo[axis]) axis = j;
    const compare = (a: number, b: number) =>
      xyz[3 * a + axis] - xyz[3 * b + axis] || a - b;
    const sort = (a: number, b: number) => {
      const sorted = ids.slice(a, b).sort(compare);
      for (let i = a; i < b; i++) ids[i] = sorted[i - a];
    };
    const mid =
      first + Math.floor((last - first + width - 1) / (2 * width)) * width;
    let left = first,
      right = last - 1;
    // Bound pathological inputs with a sort of just the remaining window.
    for (let remaining = 32; left < right; remaining--) {
      if (!remaining) {
        sort(left, right + 1);
        break;
      }
      const pivot = ids[(left + right) >>> 1];
      let i = left,
        j = right;
      while (i <= j) {
        while (compare(ids[i], pivot) < 0) i++;
        while (compare(ids[j], pivot) > 0) j--;
        if (i <= j) {
          const tmp = ids[i];
          ids[i++] = ids[j];
          ids[j--] = tmp;
        }
      }
      if (mid <= j) right = j;
      else if (mid >= i) left = i;
      else break;
    }
    if (mid - first <= width) sort(first, mid);
    else partition(first, mid);
    if (last - mid <= width) sort(mid, last);
    else partition(mid, last);
  }
  partition(0, ids.length);
}
