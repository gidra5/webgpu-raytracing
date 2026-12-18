import { expect, it } from 'vitest';
import { residualReuseShader, reuseBytes } from '../src/rays/residualReuse';
import { residualMomentsWGSL } from '../src/rays/residuals';
import { patchLayout, PATCH_WORDS } from '../src/gaussian';
import { createGPU } from '../src/gpu';
it('reprojects the residual control, rejects recycled samples and keeps guide mass separate from confidence', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const { device } = gpu;
  const result = gpu.createStorageBuffer(
    32,
    'Reprojection test',
    GPUBufferUsage.COPY_SRC
  );
  const read = device.createBuffer({
    size: 32,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const kernel = gpu.computePipeline({
      entryPoint: 'testReuse',
      shader: (x) => `
 const viewport=vec2u(3,1); const viewportf=vec2f(3,1); const cameraRayZ=-1.;const seed=12u;
 var<private> guideFrame:array<vec4u,3>;var<private> reuseView:mat4x4f;
 struct Pool{capacity:u32}
 var<private> pointPool:Pool;
 var<private> reuseBank:array<Reuse,6>;
 fn pointPoolReferenced(p:u32)->bool{return true;}
 fn pointPoolReconstructed(p:u32)->bool{return false;}
 fn pointPoolRecordWord(p:u32,k:u32)->u32{return select(0u,8u+p,k==${patchLayout(PATCH_WORDS).temporal + 22}u);}
 fn residualRGB(p:u32,k:u32)->vec3f{return vec3f(0,0,-1);}
 fn cameraFilmCoordinates(x:vec2f)->vec2f{return x;}
 ${residualMomentsWGSL}
 ${residualReuseShader(PATCH_WORDS)}
 ${x.bindVarBuffer('storage', 'output:array<vec4f>', result)}
 @compute @workgroup_size(1)
 fn testReuse(){
   pointPool.capacity=3u;reuseView=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));
   for(var k=0u;k<3u;k++){saveReuse(k,k,gatherReuse(k,k),vec3f(-.5,1,2),.25);}
   guideFrame[0].x=1u;
   let a=gatherReuse(0u,1u);
   output[0]=vec4f(a.mass,a.confidence,a.correction.xy);
   reuseBank[4].stamp=42u;
   let b=gatherReuse(0u,1u);
   output[1]=vec4f(b.mass,b.confidence,b.correction.xy);
 }
 `,
    });
    const encoder = device.createCommandEncoder(),
      pass = encoder.beginComputePass();
    pass.setPipeline(kernel.pipeline);
    kernel.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(result, read);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    expect([...new Float32Array(read.getMappedRange())]).toEqual([
      4, 0.25, -0.5, 1, 3, 0, 0, 0,
    ]);
    expect(reuseBytes).toBe(56);
  } finally {
    result.destroy();
    read.destroy();
    gpu.dispose();
  }
});
