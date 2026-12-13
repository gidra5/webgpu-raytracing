import type { RasterExperiment } from '../../src/rasterWork';
import structs from '../../src/shaders/structs';

// Untimed masks are read independently of HDR intensity and cache coverage.
// Upper bits identify metal/glass. Low bits identify the visible instance.
export function regionReader({
  gpu,
  targets,
  scene,
}: Parameters<RasterExperiment>[0]) {
  const g = targets[0].identities!;
  const d = gpu.device;
  const size = g.width * g.height * 4;
  const pixels = d.createBuffer({
    size,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const read = d.createBuffer({
    size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const p = gpu.computePipeline({
    entryPoint: 'regions',
    shader: (b) => `
${structs}
${b.bindTexture('frontIds', 'uint', g, true)}
${b.bindVarBuffer('read-only-storage', 'faces:array<Face>', scene.facesBuffer)}
${b.bindVarBuffer('read-only-storage', 'materials:array<Material>', scene.materialsBuffer)}
${b.bindVarBuffer('storage', 'regionsOut:array<u32>', pixels)}
@compute @workgroup_size(8,8)fn regions(@builtin(global_invocation_id)id:vec3u){
let dims=textureDimensions(frontIds);
if any(id.xy>=dims){return;}
let a=textureLoad(frontIds,vec2i(id.xy),0,0).xy;
let i=id.x+id.y*dims.x;
var tag=0u;
if a.y!=0xffffffffu{
 let m=materials[faces[a.x].materialIdx];
 tag=(a.y+1u)|(u32(m.metallic>0.)<<30u)|(u32(m.transmission>0.)<<31u);
}
regionsOut[i]=tag;
}`,
  });
  return {
    async fetch() {
      const e = d.createCommandEncoder();
      const pass = e.beginComputePass();
      pass.setPipeline(p.pipeline);
      p.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
      pass.dispatchWorkgroups(Math.ceil(g.width / 8), Math.ceil(g.height / 8));
      pass.end();
      e.copyBufferToBuffer(pixels, 0, read, 0, size);
      d.queue.submit([e.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      try {
        return new Uint32Array(read.getMappedRange().slice(0));
      } finally {
        read.unmap();
      }
    },
    dispose() {
      read.destroy();
      pixels.destroy();
    },
  };
}
export function regionErrors(
  a: Float32Array,
  b: Float32Array,
  w: number,
  mask: Uint32Array,
  prior?: Uint32Array,
  prevA?: Float32Array,
  prevB?: Float32Array
) {
  const groups = Array.from({ length: 4 }, () => ({
    e: 0,
    energy: 0,
    change: 0,
    count: 0,
    missing: 0,
  }));
  for (let p = 0; p < mask.length; p++) {
    const v = mask[p];
    // Changed instances include both covering and uncovering motion.
    const transition = prior && v !== prior[p];
    const edge =
      (p % w && v !== mask[p - 1]) ||
      (p >= w && v !== mask[p - w]) ||
      (p % w !== w - 1 && v !== mask[p + 1]) ||
      (p + w < mask.length && v !== mask[p + w]);
    if (!transition && !edge && !(v >>> 30)) continue;
    let e = 0,
      change = 0,
      energy = 0;
    for (let i = 4 * p; i < 4 * p + 3; i++) {
      const d = b[i] - a[i];
      e += d * d;
      energy += a[i] * a[i];
      if (prevA && prevB) change += (d - prevB[i] + prevA[i]) ** 2;
    }
    const flags =
      Number(!!edge) | (Number(!!transition) << 1) | ((v >>> 30) << 2);
    for (let j = 0; j < 4; j++)
      if (flags & (1 << j)) {
        const r = groups[j];
        r.e += e;
        r.energy += energy;
        r.change += change;
        r.count++;
        r.missing += Number(a[4 * p + 3] > 0 && b[4 * p + 3] <= 0);
      }
  }
  return Object.fromEntries(
    groups.map((g, i) => [
      ['silhouette', 'transition', 'metal', 'glass'][i],
      {
        count: g.count,
        missing: g.missing,
        rmse: g.energy ? Math.sqrt(g.e / g.energy) : null,
        temporal:
          prevA && prevB && g.energy ? Math.sqrt(g.change / g.energy) : null,
      },
    ])
  );
}
