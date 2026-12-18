import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { pixelGatherShader } from '../src/shaders/pixelGather';
import {
  patchCodec,
  patchLayout,
  patchMembers,
  patchStride,
} from '../src/gaussian';
import { footprintShader } from '../src/shaders/patchFootprint';

it.each([false, true])(
  'preserves weighted RGB, representatives and visibility proofs on fixed lists (sparse %s)',
  async (sparse) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const { device } = gpu;
    const buckets = 83,
      points = buckets * 7,
      width = sparse ? 37 : buckets + 7,
      height = sparse ? 63 : 1,
      pixels = width * height;
    const words = patchStride(true, sparse),
      f = patchLayout(words);
    const data = new Uint32Array(points * words),
      floats = new Float32Array(data.buffer);
    const lists = new Uint32Array(16 + pixels + 2 * points + 1);
    for (let p = 0; p < points; p++) {
      const at = p * words,
        pixel = Math.floor(p / 7),
        k = p % 7;
      const head = 16 + pixel;
      lists[16 + pixels + p] = lists[head];
      lists[head] = p + 1;
      floats[at] = pixel;
      data[at + 3] = p;
      data[at + 7] = 0x80000001;
      data[at + 8] = k === 2 ? 0 : 1;
      floats[at + f.direction + 3] = k === 4 ? 0 : 1;
      floats[at + f.direction + 10] = 1;
      floats[at + f.direction + 4] = p + 1;
      floats[at + f.evidence] = k + 1;
      data[at + f.state + 2] = k === 5 ? 1 : 0;
    }
    const storage = (size: number) =>
      gpu.createStorageBuffer(
        size,
        'Gather',
        GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
      );
    const pool = storage(data.byteLength),
      input = storage(lists.byteLength);
    const output = storage(16 * (pixels + Math.ceil(points / 4)));
    const read = device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    try {
      device.pushErrorScope('validation');
      device.queue.writeBuffer(pool, 0, data);
      const build = (entryPoint: string) =>
        gpu.computePipeline({
          entryPoint,
          shader: (x) => `
    const viewport=vec2u(${width},${height});const viewportf=vec2f(viewport);
    const CACHE_NONE=0xffffffffu;const MISS_OBJECT=CACHE_NONE;const GI_SECONDARY=1u;
    struct GIState{updates:u32,lastUpdate:u32,pad:u32,flags:u32}
    struct HistorySample{position:vec3f,objectIdx:u32,faceIdx:u32,frontFace:u32,priority:u32,birth:u32,weight:f32,
      contribution:vec3f,direction:vec3f,directionUpdates:u32,directionPDF:f32,directionDirect:vec3f,gi:GIState,giError:f32,${patchMembers}}
    ${patchCodec('auxSparse', words)}
    struct Pool{capacity:u32}
    const pointPool=Pool(${points}u);
    struct Input{stats:array<atomic<u32>,16>,inverse:array<atomic<u32>,${pixels}>,links:array<u32,${points}>,offerCounts:array<atomic<u32>,${points + 1}>}
    struct Result{colors:array<vec4u,${pixels}>,flags:array<u32,${points}>}
    ${x.bindVarBuffer('read-only-storage', 'records:array<u32>', pool)}
    ${x.bindVarBuffer('storage', 'rescueInput:Input', input)}
    ${x.bindVarBuffer('storage', 'output:Result', output)}
    struct Frame{counter:u32,motion:u32}
    const frame=Frame(7u,1u);
    struct Sampling{sequence:vec2u}
    const sampling=Sampling(vec2u(0));
    struct Config{pad:vec4u}
    const rescueConfig=Config(vec4u(0));
    var<private> cacheDisplayLayer:u32;var<private> cacheDisplayPixel:vec2u;
    var<private> cacheBackgroundReady:bool;var<private> cacheWeight:f32;
    var<private> cacheObservationWeight:f32;var<private> cacheSum:vec3f;
    var<private> cacheRepresentative:u32;var<private> counter:u32;
    fn rescueInvocation(id:vec3u)->u32{return id.x;}
    fn pointPoolRecordWord(p:u32,w:u32)->u32{return records[p*${words}u+w];}
    fn pointPoolReadRecord(p:u32,n:u32)->array<u32,${words}>{
      var a:array<u32,${words}>;for(var j=0u;j<n;j++){a[j]=pointPoolRecordWord(p,j);}return a;
    }
    fn rescueValue(i:u32)->u32{return rescueInput.links[i-5u];}
    fn rescueSetValue(i:u32,v:u32){rescueInput.links[i-5u]=v;}
    fn rescueObservationValid(s:HistorySample)->bool{return s.birth!=0u;}
    fn reuseRotationLayerZero(s:HistorySample)->bool{return false;}
    fn directionalHasCurrentDirect(s:HistorySample)->bool{return true;}
    fn directionalEligibility(s:HistorySample)->u32{return u32(s.directionPDF!=0.&&s.directionOutgoing.z>.9);}
    fn displayPeel(xy:vec2u)->u32{return select(0u,CACHE_NONE,xy.x%11u==0u);}
    fn visibleSampleLayerGeometry(s:HistorySample,ignored:u32)->u32{
      return select(1u,0u,s.frontFace==1u&&s.faceIdx%7u!=6u&&u32(s.position.x)%9u!=0u&&s.faceIdx%7u!=1u);
    }
    fn giDisplayFlags(flags:u32,l:u32)->u32{return (frame.counter<<9u)|((l+1u)<<4u)|8u|(flags&7u);}
    fn giSetFlags(p:u32,value:u32){output.flags[p&0x7fffffffu]=value;}
    fn cachePresent(pixel:u32){output.colors[pixel]=vec4u(bitcast<u32>(cacheSum.x),bitcast<u32>(cacheObservationWeight),u32(cacheWeight),cacheRepresentative);}
    ${pixelGatherShader(words, false, '0.').replace(
      footprintShader,
      'fn patchFootprint(s:HistorySample,p:vec2u,l:vec2f)->vec4f{return vec4f(s.directionDirect,s.patchEvidence);}'
    )}
   `,
        });
      const index = build('rescueIndexPixels'),
        tile = build('rescueIndexTile'),
        original = build('rescueGatherPixel'),
        checked = build('rescueGatherChecked');
      const filter = build('rescueFilterPixel'),
        gather = build('rescueGatherVisible');
      const run = async (spread: number, tiled = false) => {
        device.queue.writeBuffer(input, 0, lists);
        const cmd = device.createCommandEncoder();
        cmd.clearBuffer(output);
        const dispatch = (p: typeof index, n: number, z = 1) =>
          gpu.computePass(cmd, {}, (pass) => {
            pass.setPipeline(p.pipeline);
            p.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
            pass.dispatchWorkgroups(Math.ceil(n / 64), 1, z);
          });
        if (tiled)
          dispatch(tile, Math.ceil(width / 16) * Math.ceil(height / 16) * 64);
        else if (sparse) dispatch(index, pixels);
        const n = sparse ? points : pixels;
        if (spread > 0) dispatch(filter, n, spread);
        dispatch(spread < 0 ? original : spread === 0 ? checked : gather, n);
        cmd.copyBufferToBuffer(output, read);
        device.queue.submit([cmd.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const a = new Uint32Array(read.getMappedRange()).slice();
        read.unmap();
        return a;
      };
      const baseline = await run(-1);
      expect((await device.popErrorScope())?.message).toBeUndefined();
      expect(baseline[4 + 2]).toBe(2);
      expect(baseline[4 + 3]).toBe(7);
      expect(baseline[4 * pixels + 7]).toBe((7 << 9) | 24);
      for (const spread of [0, 1, 4, 16]) {
        const result = await run(spread);
        expect(result.findIndex((v, i) => v !== baseline[i])).toBe(-1);
      }
      if (sparse)
        for (const spread of [-1, 1]) {
          const result = await run(spread, true);
          expect(result.findIndex((v, i) => v !== baseline[i])).toBe(-1);
        }
    } finally {
      for (const buffer of [read, input, output, pool]) buffer.destroy();
      gpu.dispose();
    }
  },
  60000
);

// Each pixel has two visible observations and three hidden ones.
// Stopping is defined over accepted samples, irrespective of list order.
it.each([
  [0, false],
  [1, false],
  [0, true],
  [1, true],
] as const)(
  'gathers visible points once with stop probability %s, sparse %s',
  async (probability, sparse) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const { device } = gpu;
    const occupied = 4096,
      points = occupied * 5,
      pixels = sparse ? points * 4 : occupied;
    const lists = gpu.createStorageBuffer(
      (pixels + 3 * points + 16) * 4,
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
      const pipelines = [
        'rescueProjectCandidates',
        ...(sparse ? ['rescueIndexPixels'] : []),
        'rescueGatherPixel',
      ].map((entryPoint) =>
        gpu.computePipeline({
          entryPoint,
          shader: (x) => `
   const viewport=vec2u(${pixels},1);const viewportf=vec2f(viewport);
   const CACHE_NONE=0xffffffffu;const MISS_OBJECT=CACHE_NONE;
   struct HistorySample{position:vec3f,objectIdx:u32,faceIdx:u32}
   struct Pool{capacity:u32}
   const pointPool=Pool(${points}u);
   struct Input{stats:array<atomic<u32>,16>,inverse:array<atomic<u32>,${pixels}>,links:array<u32,${points}>,marks:array<u32,${points}>,offerCounts:array<atomic<u32>,${points}>}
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
   fn cachePresent(pixel:u32){output[pixel]=vec4u(u32(cacheSum.x),u32(cacheWeight),visits,select(mask,CACHE_NONE,cacheWeight==0.));}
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
          pass.dispatchWorkgroups(Math.ceil((i === 1 ? pixels : points) / 64));
        })
      );
      encoder.copyBufferToBuffer(output, read);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      expect((await device.popErrorScope())?.message).toBeUndefined();
      const data = new Uint32Array(read.getMappedRange());
      let visits = 0,
        sum = 0;
      for (let i = 0; i < occupied; i++) {
        const [value, count, work, mask] = data.subarray(i * 4, i * 4 + 4);
        expect(count).toBe(probability ? 1 : 2);
        expect(probability ? [1, 5] : [6]).toContain(value);
        expect(work).toBe(mask.toString(2).replaceAll('0', '').length);
        if (!i) expect(work).toBe(0);
        else if (!probability) expect(work).toBe(5);
        visits += work;
        sum += value / count;
      }
      expect(Math.abs(sum / occupied - 3)).toBeLessThan(0.12);
      if (probability) expect(visits / occupied).toBeLessThan(2.2);
      expect(
        data
          .subarray(occupied * 4)
          .every((value, i) => value === (i % 4 === 3 ? 0xffffffff : 0))
      ).toBe(true);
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
