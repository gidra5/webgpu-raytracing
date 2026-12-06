import type { createRenderer } from '../../src/render';
import { sampleHistoryLayout } from '../../src/shaders/sampleHistory';

/** Exact GPU-side comparison with the frozen initial population. This is a
 * benchmark diagnostic, kept outside measured renderer work. No payload readback.
 * Keys compare position bits, triangle, oriented instance and birth; radiance is
 * checked separately. Per-original counters detect both duplicates and losses.
 */
export async function createRescueValidator(
  renderer: Awaited<ReturnType<typeof createRenderer>>,
  layout: ReturnType<typeof sampleHistoryLayout>,
  initialFrame: number
) {
  const gpu = renderer.debugGPU!;
  const { device } = gpu;
  const find = (name: string) => {
    const b = [...gpu.resources].find((r) => r.label === name);
    if (!b || !('size' in b)) throw Error('Missing buffer: ' + name);
    return b;
  };
  const primary = [0, 1].map((i) => find('Sample history ' + i));
  const secondary = [0, 1].map((i) => find('Secondary samples ' + i));
  const slots = layout.slots;
  const rescueSlots = Math.floor(secondary[0].size / 40.125);
  // The payload is followed by ceil(slots/32) flag words. Recover exactly.
  let secondarySlots = rescueSlots;
  while (
    secondarySlots * 40 + Math.ceil(secondarySlots / 32) * 4 <
    secondary[0].size
  )
    secondarySlots++;
  if (
    secondarySlots * 40 + Math.ceil(secondarySlots / 32) * 4 !==
    secondary[0].size
  )
    throw Error('Unexpected rescue payload layout');
  const made: GPUBuffer[] = [];
  const buffer = (size: number, label: string, usage: number) => {
    const b = device.createBuffer({ size, label, usage });
    made.push(b);
    gpu.tagResource(b, 'diagnostics');
    return b;
  };
  const metrics = buffer(
    32,
    'Orbit validation counters',
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
  );
  const read = buffer(
    32,
    'Orbit validation readback',
    GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
  );
  const fields = Object.fromEntries(
    layout.sampleArrays.map((a) => [a.name, a.offset / 4])
  );
  const key = (name: string) => `return array<u32,9>(
    ${name}[${fields.positions}u+i*3u],${name}[${fields.positions}u+i*3u+1u],${name}[${fields.positions}u+i*3u+2u],
    ${name}[${fields.surfaces}u+i*2u],${name}[${fields.surfaces}u+i*2u+1u],${name}[${fields.births}u+i],
    ${name}[${fields.radiance}u+i*3u],${name}[${fields.radiance}u+i*3u+1u],${name}[${fields.radiance}u+i*3u+2u]);`;
  const width = device.limits.maxComputeWorkgroupsPerDimension;
  // Initial AA observations can already have moved to rescue cells. Count and
  // compact both banks; a primary-only baseline silently misses those records.
  const countModule = device.createShaderModule({
    code: /*wgsl*/ `
    @group(0) @binding(0) var<storage,read> primary:array<u32>;
    @group(0) @binding(1) var<storage,read> secondary:array<u32>;
    @group(0) @binding(2) var<storage,read_write> total:atomic<u32>;
    @compute @workgroup_size(64) fn count(@builtin(global_invocation_id) id:vec3u){
      let i=id.x+id.y*${width}u*64u;if i>=${slots + secondarySlots}u{return;}
      var birth=0u;if i<${slots}u{birth=primary[${fields.births}u+i];}else{birth=secondary[(i-${slots}u)*10u+8u];}
      if birth!=0u{atomicAdd(&total,1u);}
    }`,
  });
  const countPipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module: countModule, entryPoint: 'count' },
  });
  const countBindings = device.createBindGroup({
    layout: countPipeline.getBindGroupLayout(0),
    entries: [
      primary[(initialFrame - 1) % 2],
      secondary[initialFrame % 2],
      metrics,
    ].map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
  const countEncoder = device.createCommandEncoder(),
    countPass = countEncoder.beginComputePass();
  countPass.setPipeline(countPipeline);
  countPass.setBindGroup(0, countBindings);
  const countGroups = Math.ceil((slots + secondarySlots) / 64);
  countPass.dispatchWorkgroups(
    Math.min(width, countGroups),
    Math.ceil(countGroups / width)
  );
  countPass.end();
  countEncoder.copyBufferToBuffer(metrics, read);
  device.queue.submit([countEncoder.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const population = new Uint32Array(read.getMappedRange())[0];
  read.unmap();
  const baselineSlots = Math.max(1, population);
  const snapshot = buffer(
    baselineSlots * 36,
    'Orbit validation baseline',
    GPUBufferUsage.STORAGE
  );
  const table = buffer(
    baselineSlots * 8,
    'Orbit validation exact key table',
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
  );
  const counts = buffer(
    baselineSlots * 4,
    'Orbit validation occurrence counts',
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
  );
  const module = device.createShaderModule({
    code: /*wgsl*/ `
    @group(0) @binding(0) var<storage,read_write> baseline:array<u32>;
    @group(0) @binding(1) var<storage,read> primary:array<u32>;
    @group(0) @binding(2) var<storage,read> secondary:array<u32>;
    @group(0) @binding(3) var<storage,read_write> table:array<atomic<u32>>;
    @group(0) @binding(4) var<storage,read_write> counts:array<atomic<u32>>;
    @group(0) @binding(5) var<storage,read_write> metrics:array<atomic<u32>>;
    fn index(id:vec3u)->u32{return id.x+id.y*${width}u*64u;}
    fn original(i:u32)->array<u32,9>{var result:array<u32,9>;for(var k=0u;k<9u;k++){result[k]=baseline[i*9u+k];}return result;}
    fn current(i:u32)->array<u32,9>{${key('primary')}}
    fn rescue(i:u32)->array<u32,9>{let a=i*10u;return array<u32,9>(secondary[a],secondary[a+1u],secondary[a+2u],secondary[a+3u],secondary[a+7u],secondary[a+8u],secondary[a+4u],secondary[a+5u],secondary[a+6u]);}
    @compute @workgroup_size(64) fn pack(@builtin(global_invocation_id) id:vec3u){
      let i=index(id);if i>=${slots + secondarySlots}u{return;}var k:array<u32,9>;if i<${slots}u{k=current(i);}else{k=rescue(i-${slots}u);}if k[5]==0u{return;}
      let out=atomicAdd(&metrics[6],1u);for(var j=0u;j<9u;j++){baseline[out*9u+j]=k[j];}
    }
    fn hash(key:array<u32,9>)->u32{
      var h=2166136261u;for(var k=0u;k<6u;k++){h=(h^key[k])*16777619u;}
      h^=h>>16u;h*=0x7feb352du;h^=h>>15u;return h;
    }
    fn same(a:array<u32,9>,b:array<u32,9>)->bool{
      for(var k=0u;k<6u;k++){if a[k]!=b[k]{return false;}}return true;
    }
    @compute @workgroup_size(64) fn build(@builtin(global_invocation_id) id:vec3u){
      let i=index(id);if i>=${population}u{return;}let k=original(i);if k[5]==0u{return;}
      var at=hash(k)%${baselineSlots * 2}u;
      loop{let result=atomicCompareExchangeWeak(&table[at],0u,i+1u);
        if result.exchanged{return;}if result.old_value==0u{continue;}
        if same(k,original(result.old_value-1u)){atomicAdd(&metrics[7],1u);return;}
        at=(at+1u)%${baselineSlots * 2}u;}
    }
    fn check(k:array<u32,9>){
      if k[5]==0u{return;}atomicAdd(&metrics[0],1u);
      atomicAdd(&metrics[select(1u,2u,k[4]==0xffffffffu)],1u);
      var at=hash(k)%${baselineSlots * 2}u;
      loop{let entry=atomicLoad(&table[at]);if entry==0u{atomicAdd(&metrics[3],1u);return;}
        let expected=original(entry-1u);
        if same(k,expected){
          if atomicAdd(&counts[entry-1u],1u)!=0u{atomicAdd(&metrics[4],1u);}
          if k[6]!=expected[6]||k[7]!=expected[7]||k[8]!=expected[8]{atomicAdd(&metrics[5],1u);}
          return;
        }at=(at+1u)%${baselineSlots * 2}u;}
    }
    @compute @workgroup_size(64) fn checkPrimary(@builtin(global_invocation_id) id:vec3u){
      let i=index(id);if i<${slots}u{check(current(i));}
    }
    @compute @workgroup_size(64) fn checkSecondary(@builtin(global_invocation_id) id:vec3u){
      let i=index(id);if i>=${secondarySlots}u{return;}let a=i*10u;
      if secondary[a+8u]==0u{return;}
      check(array<u32,9>(secondary[a],secondary[a+1u],secondary[a+2u],secondary[a+3u],secondary[a+7u],secondary[a+8u],secondary[a+4u],secondary[a+5u],secondary[a+6u]));
    }
    @compute @workgroup_size(64) fn missing(@builtin(global_invocation_id) id:vec3u){
      let i=index(id);if i<${population}u&&atomicLoad(&counts[i])==0u{atomicAdd(&metrics[6],1u);}
    }
  `,
  });
  const binding = device.createBindGroupLayout({
    entries: Array.from({ length: 6 }, (_, binding) => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer: {
        type: binding === 1 || binding === 2 ? 'read-only-storage' : 'storage',
      },
    })),
  });
  const pipelineLayout = device.createPipelineLayout({
    bindGroupLayouts: [binding],
  });
  const pipelines = Object.fromEntries(
    ['pack', 'build', 'checkPrimary', 'checkSecondary', 'missing'].map(
      (entryPoint) => [
        entryPoint,
        device.createComputePipeline({
          layout: pipelineLayout,
          compute: { module, entryPoint },
        }),
      ]
    )
  );
  const group = (frame: number) =>
    device.createBindGroup({
      layout: binding,
      entries: [
        snapshot,
        primary[(frame - 1) % 2],
        secondary[frame % 2],
        table,
        counts,
        metrics,
      ].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  const dispatch = (
    encoder: GPUCommandEncoder,
    name: string,
    count: number,
    bindings: GPUBindGroup
  ) => {
    const groups = Math.ceil(count / 64),
      pass = encoder.beginComputePass();
    pass.setPipeline(pipelines[name]);
    pass.setBindGroup(0, bindings);
    pass.dispatchWorkgroups(Math.min(width, groups), Math.ceil(groups / width));
    pass.end();
  };
  const init = device.createCommandEncoder();
  init.clearBuffer(metrics);
  dispatch(init, 'pack', slots + secondarySlots, group(initialFrame));
  dispatch(init, 'build', population, group(initialFrame));
  init.copyBufferToBuffer(metrics, read);
  device.queue.submit([init.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const duplicates = new Uint32Array(read.getMappedRange())[7];
  read.unmap();
  if (duplicates)
    throw Error('Initial population already has duplicate keys: ' + duplicates);
  return {
    bytes: made.reduce((sum, b) => sum + b.size, 0),
    async check(frame: number) {
      const encoder = device.createCommandEncoder(),
        bindings = group(frame);
      encoder.clearBuffer(counts);
      encoder.clearBuffer(metrics);
      dispatch(encoder, 'checkPrimary', slots, bindings);
      dispatch(encoder, 'checkSecondary', secondarySlots, bindings);
      dispatch(encoder, 'missing', population, bindings);
      encoder.copyBufferToBuffer(metrics, read);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const [
        total,
        finite,
        background,
        unknown,
        duplicates,
        changedRadiance,
        missing,
      ] = new Uint32Array(read.getMappedRange());
      read.unmap();
      return {
        total,
        finite,
        background,
        unknown,
        duplicates,
        changedRadiance,
        missing,
      };
    },
    dispose() {
      made.forEach((b) => b.destroy());
    },
  };
}
