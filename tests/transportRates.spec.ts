import { it, expect } from 'vitest';
import { createGPU } from '../src/gpu';
import { chainRates, transportRates } from '../src/rays/transportRates';

it('differentiates the reciprocal transport solve against a numerical derivative', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const device = gpu.device;
  const output = gpu.createStorageBuffer(
    16,
    'Chain differential',
    GPUBufferUsage.COPY_SRC
  );
  const data = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    const module = device.createShaderModule({
      code: `
 struct HistorySample{
 trend:array<f32,16>,previousLight:vec3f,previousGain:vec3f,
 patchGain:vec3f,contribution:vec3f,
 }
 struct Node{trend:array<f32,16>,first:u32,seamStats:vec4f}
 struct ChainItem{gain:vec3f,child:u32,direct:vec3f,seam:u32}
 var<private> pathNodes:array<Node,2>;
 struct Proposal{shiftHistory:vec4f}
 struct Slot{proposal:Proposal}
 struct Scratch{slots:array<Slot,2>}
 var<private> pathScratch:Scratch;
 const CHAIN_POINT=0x80000000u;
 fn pathRead(i:u32)->HistorySample{
   var s:HistorySample;
   s.patchGain=vec3f(select(.4,.5,i==1u));
   s.previousGain=vec3f(select(.2,-.12,i==1u));
   s.previousLight=vec3f(select(.7,-.1,i==1u));s.trend[15]=1.;
   return s;
 }
 ${transportRates}
 ${chainRates(false)}
 @group(0) @binding(0) var<storage,read_write> results:vec4f;
 @compute @workgroup_size(1) fn main(){
   pathNodes[1].seamStats.w=1.;
   pathScratch.slots[1].proposal.shiftHistory=vec4f(.16);
   var terms:array<ChainItem,8>;var back:array<vec3f,8>;
   terms[0]=ChainItem(vec3f(.4),CHAIN_POINT,vec3f(1),0u);
   terms[1]=ChainItem(vec3f(.5),CHAIN_POINT+1u,vec3f(2),1u);
   back[0]=vec3f(.4);
   let rate=chainVelocity(terms,back,2u,1u,vec3f(3));
   let direct=chainVelocity(terms,back,2u,0u,vec3f(3));
   results=vec4f(rate.gain.x,rate.light.x,direct.gain.x,direct.light.x);
 }`,
    });
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: output } }],
      })
    );
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(output, 0, data, 0, 16);
    device.queue.submit([encoder.finish()]);
    await data.mapAsync(GPUMapMode.READ);
    const rates = new Float32Array(data.getMappedRange());
    for (const reciprocal of [true, false]) {
      function solve(t: number, incident: number) {
        const a = 0.4 + 0.2 * t,
          b = 0.5 - 0.12 * t;
        return (
          (2 -
            0.1 * t +
            b *
              (1 + (0.7 + 0.16) * t + a * incident * (reciprocal ? 0.5 : 1))) /
          (1 - (reciprocal ? (a * b) / 2 : 0))
        );
      }
      const slope = (x: number) =>
        (solve(0.00001, x) - solve(-0.00001, x)) / 0.00002;
      const index = reciprocal ? 0 : 2;
      expect(rates[index]).toBeCloseTo(slope(1) - slope(0), 6);
      expect(rates[index + 1]).toBeCloseTo(slope(3), 6);
    }
  } finally {
    data.destroy();
    output.destroy();
    device.destroy();
  }
});
