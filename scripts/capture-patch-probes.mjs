// Benchmark only. Read the representative actually selected by fused presentation,
// including its fractional evidence and the unconditioned product estimate.
import { patchLayout } from '/src/gaussian.ts';
import { PATH_BYTES } from '/src/rays/pathCache.ts';
export async function capturePatchProbes(renderer, n) {
  const pool = renderer.debugPointPool,
    gpu = renderer.debugGPU;
  const scratch = [...gpu.resources].find(
    (b) => b.label === 'Cell admission and presentation scratch'
  );
  if (!scratch || !pool || pool.splitOptical)
    throw Error('Expected the fused Gaussian cache');
  const f = patchLayout(pool.words),
    d = f.direction;
  return readObservations(
    renderer,
    scratch,
    n,
    `   let p=display[4u+i];let o=i*12u;out[o]=p;
   if p>=min(pool[2],pool[0]){return;}
   let a=4u+p*${pool.words}u;
   out[o+1u]=load(a+8u);
   out[o+2u]=load(a+${f.evidence}u);
   out[o+3u]=load(a+${d + 7}u);
   for(var c=0u;c<3u;c++){
     out[o+4u+c]=load(a+${d + 4}u+c);
     out[o+7u+c]=load(a+${d + 11}u+c);
   }
   out[o+10u]=load(a+3u);out[o+11u]=load(a+7u);
`
  );
}
async function readObservations(renderer, scratch, n, body) {
  const pool = renderer.debugPointPool,
    device = renderer.debugGPU.device;
  const buffers = pool.buffers();
  const size = n * 48;
  const output = device.createBuffer({
    size,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const read = device.createBuffer({
    size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    const code = `
 @group(0) @binding(0) var<storage,read> display:array<u32>;
 @group(0) @binding(1) var<storage,read_write> out:array<u32>;
 @group(0) @binding(2) var<storage,read> pool:array<u32>;
 ${buffers.length === 2 ? '@group(0) @binding(3) var<storage,read> page:array<u32>;' : ''}
 fn load(k:u32)->u32{
   ${buffers.length === 2 ? 'if k>=arrayLength(&pool){return page[k-arrayLength(&pool)];}' : ''}
   return pool[k];
 }
 @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid:vec3u){
   let i=gid.x+gid.y*65535u*64u;if i>=${n}u{return;}
   ${body}
 }`;
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code }),
        entryPoint: 'main',
      },
    });
    const enc = device.createCommandEncoder(),
      pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [scratch, output, ...buffers].map((buffer, binding) => ({
          binding,
          resource: { buffer },
        })),
      })
    );
    pass.dispatchWorkgroups(
      Math.min(Math.ceil(n / 64), 65535),
      Math.ceil(n / (65535 * 64))
    );
    pass.end();
    enc.copyBufferToBuffer(output, 0, read, 0, size);
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    return new Uint8Array(read.getMappedRange().slice(0));
  } finally {
    output.destroy();
    read.destroy();
  }
}

// Count actual retained seams. Each parent stores one new seam between
// children, not a duplicate of every segment inside them.
export async function captureConnectionStats(renderer) {
  const paths = [...renderer.debugGPU.resources].find(
    (b) => b.label === 'Path connections'
  );
  if (!paths) return;

  const pool = renderer.debugPointPool,
    n = paths.size / PATH_BYTES;
  if (!Number.isSafeInteger(n)) throw Error('Unexpected path layout');
  const d = patchLayout(pool.words).direction;
  const bytes = await readObservations(
    renderer,
    paths,
    n,
    `
   let k=i*${PATH_BYTES / 4}u;let o=12u*i;
   let count=display[k+7u];if count==0u{return;}
   let level=display[k+6u];
   var a=display[k];var b=display[k+1u];
   if level!=1u{
     if (a&0x80000000u)==0u{a=display[a*${PATH_BYTES / 4}u+5u];}
     if (b&0x80000000u)==0u{b=display[b*${PATH_BYTES / 4}u+4u];}
     a&=0x7fffffffu;b&=0x7fffffffu;
   }
   out[o]=count;out[o+1u]=display[k+51u];out[o+2u]=display[k+71u];
   out[o+3u]=load(4u+a*${pool.words}u+${d + 3}u);
   out[o+4u]=load(4u+b*${pool.words}u+${d + 3}u);
   out[o+5u]=display[k+19u];out[o+6u]=level;
 `
  );
  const words = new Uint32Array(bytes.buffer),
    values = new Float32Array(bytes.buffer);
  const stats = {
    live: 0,
    blocked: 0,
    partial: 0,
    composed: 0,
    maxLength: 0,
    observed: 0,
    deltaReflection: 0,
    deltaTransmission: 0,
    deltaEither: 0,
  };
  for (let i = 0; i < words.length; i += 12) {
    if (!words[i]) continue;
    stats.live++;
    stats.maxLength = Math.max(stats.maxLength, words[i]);
    if (words[i + 1] & 1) stats.blocked++;
    if (values[i + 2] > 0 && values[i + 2] < 1) stats.partial++;
    if (words[i + 6] > 1) stats.composed++;
    if (words[i + 5]) stats.observed++;
    const left = values[i + 3],
      right = values[i + 4];
    if (left === -1 || right === -1) stats.deltaReflection++;
    if (left === -2 || right === -2) stats.deltaTransmission++;
    if (left < 0 || right < 0) stats.deltaEither++;
  }
  return stats;
}
