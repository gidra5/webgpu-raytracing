import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { pixelGatherShader } from '../src/shaders/pixelGather';

// Each pixel has two visible observations and three hidden ones.
// Stopping is defined over accepted samples, irrespective of list order.
it.each([0, 1])(
  'gathers visible points once with stop probability %s',
  async (probability) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const { device } = gpu;
    const pixels = 4096,
      points = pixels * 5;
    const lists = gpu.createStorageBuffer(
      (pixels + 2 * points + 16) * 4,
      'Gather links',
      GPUBufferUsage.COPY_DST
    );
    const output = gpu.createStorageBuffer(
      pixels * 16,
      'Gather results',
      GPUBufferUsage.COPY_SRC
    );
    const read = device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    try {
      device.pushErrorScope('validation');
      const pipelines = ['rescueProjectCandidates', 'rescueGatherPixel'].map(
        (entryPoint) =>
          gpu.computePipeline({
            entryPoint,
            shader: (x) => `
   const viewport=vec2u(${pixels},1);const viewportf=vec2f(viewport);
   const CACHE_NONE=0xffffffffu;const MISS_OBJECT=CACHE_NONE;
   struct HistorySample{position:vec3f,objectIdx:u32,faceIdx:u32}
   struct Pool{capacity:u32}
   const pointPool=Pool(${points}u);
   struct Input{stats:array<atomic<u32>,16>,inverse:array<atomic<u32>,${pixels}>,links:array<u32,${points}>,marks:array<u32,${points}>}
   ${x.bindVarBuffer('storage', 'rescueInput:Input', lists)}
   ${x.bindVarBuffer('storage', 'output:array<vec4u>', output)}
   struct Frame{counter:u32,padding:u32,motion:u32}
   const frame=Frame(7u,1u,0u);
   struct Sampling{sequence:vec2u}
   const sampling=Sampling(vec2u(0));
   var<private> cacheDisplayLayer:u32;var<private> cacheDisplayPixel:vec2u;
   var<private> cacheBackgroundReady:bool;var<private> cacheWeight:f32;
   var<private> cacheSum:vec3f;var<private> cacheRepresentative:u32;
   var<private> counter:u32;var<private> visits:u32;var<private> mask:u32;
   fn rescueInvocation(id:vec3u)->u32{return id.x;}
   fn pointPoolReconstructed(p:u32)->bool{return false;}
   fn pointPoolReferenced(p:u32)->bool{return p<pointPool.capacity;}
   fn pointPoolRecordWord(p:u32,w:u32)->u32{return bitcast<u32>(vec3f(f32(p/5u),0.,1.)[w]);}
   fn projectHistorySample(s:HistorySample)->vec3f{return s.position;}
   fn rescueValue(i:u32)->u32{return rescueInput.links[i-5u];}
   fn rescueSetValue(i:u32,h:u32){rescueInput.links[i-5u]=h;}
   fn pointPoolReadRecord(p:u32,n:u32)->u32{return p;}
   fn auxSparseDecode(p:u32)->HistorySample{return HistorySample(vec3f(0),0u,p);}
   fn pointPoolLoad(i:u32)->u32{return rescueInput.marks[i-17u*pointPool.capacity];}
   fn pointPoolStore(i:u32,v:u32){rescueInput.marks[i-17u*pointPool.capacity]=v;}
   fn rescueObservationValid(s:HistorySample)->bool{return true;}
   fn coverageRotationSafe(s:HistorySample,layer:u32)->bool{return false;}
   fn displayPeel(xy:vec2u)->u32{return 2u;}
   fn visibleSampleLayerGeometry(s:HistorySample,ignored:u32)->u32{
     visits++;let k=s.faceIdx%5u;mask|=1u<<k;
     return select(1u,2u,k==0u||k==4u);
   }
   fn directionalPresented(s:HistorySample)->vec3f{return vec3f(f32(s.faceIdx%5u+1u));}
   fn cachePresent(pixel:u32){output[pixel]=vec4u(u32(cacheSum.x),u32(cacheWeight),visits,mask);}
   ${pixelGatherShader(17, false, probability + '.')}
 `,
          })
      );
      // Simulate a skipped gather on the most recent camera move. Two-frame
      // old proofs would incorrectly admit every hidden point. For the first
      // pixel only, valid previous-frame proofs should avoid every trace.
      const marks = new Uint32Array(points).fill((5 << 8) | (2 << 3) | 4);
      for (let k = 0; k < 5; k++) {
        const peel = k === 0 || k === 4 ? 2 : 18;
        marks[k] = (6 << 8) | (peel << 3) | 4;
      }
      device.queue.writeBuffer(lists, (16 + pixels + points) * 4, marks);
      const encoder = device.createCommandEncoder();
      pipelines.forEach((p, i) =>
        gpu.computePass(encoder, {}, (pass) => {
          pass.setPipeline(p.pipeline);
          p.bindGroups.forEach((g, j) => pass.setBindGroup(j, g));
          pass.dispatchWorkgroups(Math.ceil((i === 0 ? points : pixels) / 64));
        })
      );
      encoder.copyBufferToBuffer(output, read);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      expect((await device.popErrorScope())?.message).toBeUndefined();
      const data = new Uint32Array(read.getMappedRange());
      let visits = 0,
        sum = 0;
      for (let i = 0; i < pixels; i++) {
        const [value, count, work, mask] = data.subarray(i * 4, i * 4 + 4);
        expect(count).toBe(probability ? 1 : 2);
        expect(probability ? [1, 5] : [6]).toContain(value);
        expect(work).toBe(mask.toString(2).replaceAll('0', '').length);
        if (!i) expect(work).toBe(0);
        else if (!probability) expect(work).toBe(5);
        visits += work;
        sum += value / count;
      }
      expect(Math.abs(sum / pixels - 3)).toBeLessThan(0.12);
      if (probability) expect(visits / pixels).toBeLessThan(2.2);
      read.unmap();
    } finally {
      read.destroy();
      output.destroy();
      lists.destroy();
      gpu.dispose();
    }
  },
  60000
);
