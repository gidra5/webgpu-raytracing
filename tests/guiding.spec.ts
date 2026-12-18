import { it, expect } from 'vitest';
import { createGPU } from '../src/gpu';
import { guideShader } from '../src/rays/guiding';
import { patchStride } from '../src/gaussian';

it('normalizes the guide over solid angle and clears it at unmatched secondary hits', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const d = gpu.device;
  const result = gpu.createStorageBuffer(
    48,
    'Guide integral',
    GPUBufferUsage.COPY_SRC
  );
  const read = d.createBuffer({
    size: 48,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const shader = d.createShaderModule({
      code: `
 struct Surface{normal:vec3f,metallic:f32,roughness:f32,transmission:f32}
 struct BVHIntersectionResult{faceIdx:u32,objectIdx:u32,barycentric:vec3f}
 var<private> guideFrame:array<vec4u,3>;
 struct Pool{capacity:u32}
 const PI=3.14159265;
 var<private> pointPool:Pool;var<private> guidePoint:u32;
 var<private> guideMix:f32;var<private> guideAxis:vec3f;
 var<private> guideIndex:array<u32,4>;
 fn pointPoolReferenced(i:u32)->bool{return true;}
 fn pointPoolReconstructed(i:u32)->bool{return false;}
 var<private> learned:bool;
 fn pointPoolRecordWord(i:u32,j:u32)->u32{
 if !learned{return 0u;}
 if j==16u{return 3u;}
 if j==24u{return bitcast<u32>(1.);}
 // Cov(u,ix), Cov(t,iy), and a correlated anisotropic incident block.
 var k=j-36u;
 if k==0u||k==45u{return bitcast<u32>(.01);}
 if k==2u||k==30u{return bitcast<u32>(.005);}
 if k==19u{return bitcast<u32>(.09);}
 if k==20u{return bitcast<u32>(.025);}
 if k==27u{return bitcast<u32>(.04);}
 return 0u;}
 fn residualRGB(i:u32,j:u32)->vec3f{return vec3f(0,0,1);}
 fn random_1()->f32{return .5;}fn random_2()->vec2f{return vec2f(.5);}
 ${guideShader(patchStride(false, false), 25, true)}
 @group(0) @binding(0) var<storage,read_write> output:array<vec4f,3>;
 @compute @workgroup_size(1) fn main(){
   var result:vec4f;pointPool.capacity=1u;guideIndex[0]=1u;
   var s:Surface;s.normal=vec3f(0,0,1);
   residualSetGuide(BVHIntersectionResult(0u,0u,vec3f(0)),s,s.normal,2u);
   result.x=guideMix;
   var sum=0.;
   for(var i=0u;i<4096u;i++){
     let z=(f32(i)+.5)/4096.;sum+=guidePDF(vec3f(sqrt(1.-z*z),0,z));
   }
   result.y=sum*2.*PI/4096.;
   result.z=dot(drawGuide(),s.normal);
   guideIndex[0]=0u;
   residualSetGuide(BVHIntersectionResult(0u,0u,vec3f(0)),s,s.normal,3u);
   result.w=guideMix;output[0]=result;
   guideIndex[0]=1u;s.metallic=1.;s.roughness=.25;
   residualSetGuide(BVHIntersectionResult(0u,0u,vec3f(0)),s,vec3f(.6,0.,.8),2u);
   output[1]=vec4f(guideAxis.x,guideWidth,guideMix,0.);
   s.roughness=0.;
   residualSetGuide(BVHIntersectionResult(0u,0u,vec3f(0)),s,vec3f(.6,0.,.8),2u);
   output[1].w=guideMix;
   learned=true;s.metallic=0.;guideFrame[2].z=bitcast<u32>(.2f);
   let dist=guidePosterior(0u,vec2f(.1,0),vec2f(0));
   guideFrame[2].z=0u;
   residualSetGuide(BVHIntersectionResult(0u,0u,vec3f(0)),s,s.normal,2u);
   var pdf=0.;
   for(var i=0u;i<1024u;i++){
     let z=(f32(i)+.5)/1024.;
     for(var j=0u;j<32u;j++){
       let a=f32(j)*2.*PI/32.;
       pdf+=guidePDF(vec3f(sqrt(1.-z*z)*vec2f(cos(a),sin(a)),z));
     }
   }
   output[2]=vec4f(dist.chart,guideShape.y,pdf*2.*PI/32768.);
 }`,
    });
    const pipe = await d.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: shader, entryPoint: 'main' },
    });
    const encoder = d.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(
      0,
      d.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: result } }],
      })
    );
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(result, 0, read, 0, 48);
    d.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(read.getMappedRange());
    expect(data[0]).toBe(0.25);
    expect(data[1]).toBeCloseTo(1, 4);
    expect(data[2]).toBeCloseTo(
      1 / Math.sqrt(1 + 2 * 0.65 ** 2 * Math.log(2)),
      4
    );
    expect(data[3]).toBe(0);
    expect(data[4]).toBeLessThan(-0.5);
    expect(data[5]).toBeCloseTo(
      1 / Math.sqrt(1 / 0.65 ** 2 + 1 / (4 * 0.25 ** 4)),
      5
    );
    expect(data[6]).toBe(0.25);
    expect(data[7]).toBe(0);
    expect(data[8]).toBeCloseTo((0.1 * 0.005) / 0.0104, 5);
    expect(data[9]).toBeCloseTo((0.2 * 0.005) / (0.01 + 1 / 900), 5);
    expect(Math.abs(data[10])).toBeGreaterThan(0.02);
    expect(data[11]).toBeCloseTo(1, 3);
  } finally {
    read.destroy();
    result.destroy();
    gpu.dispose();
  }
});
