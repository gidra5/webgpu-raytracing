import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { specularStatisticsWGSL } from '../src/rays/connections';
import { specularAdmissionWGSL } from '../src/shaders/specularAdmission';
import { cacheExactShader } from '../src/shaders/directionalSamples';
import {
  sampleHistoryTypes,
  sampleOrderWGSL,
} from '../src/shaders/sampleHistory';
import { sparseHistoryLayout, sparseSampleCodec } from '../src/sparseHistory';
import { SampleRetention } from '../src/store';

it('preserves branch mass through equivalent-path merging and a full one-slot reservoir', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const lanes = 8192,
    output = gpu.createStorageBuffer(
      lanes * 48,
      'Specular group statistics',
      GPUBufferUsage.COPY_SRC
    ),
    read = gpu.device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    const pipeline = await gpu.computePipelineAsync({
      shader: (x) => `
      ${sampleHistoryTypes(1, 1, false, 0, undefined, false, true, false, sparseHistoryLayout([{ width: 1, height: 1, layers: 1 }], 1, 40, true))}
      ${sparseSampleCodec('auxSparse', 40)}
      fn connectionPending(c:SpecularConnection)->bool{return c.state!=0u&&(c.state&0xc0000000u)==0u;}
      ${specularStatisticsWGSL}${cacheExactShader(true, true)}${sampleOrderWGSL(SampleRetention.UniformReservoir)}
      var<private> records:array<HistorySample,4>;var<private> refs:array<u32,4>;var<private> counts:vec3u;
      struct Frame{counter:u32}var<private> frame:Frame;var<private> seed:u32;
      fn cacheBase(cell:u32)->u32{return 0u;}fn cacheCounts(cell:u32)->vec3u{return counts;}
      fn cacheSetCounts(cell:u32,n:vec3u){counts=n;}fn cacheCount(cell:u32)->u32{return counts.x+counts.y+counts.z;}
      fn cachePointHandle(slot:u32,current:bool)->u32{return refs[slot];}
      fn cacheCurrent(slot:u32)->HistorySample{return records[refs[slot]-1u];}
      fn cacheReference(cell:u32,slot:u32,point:u32){refs[slot]=point;}
      fn pointPoolUnmark(point:u32){}fn pointPoolSetReconstructed(point:u32,value:bool){}
      fn pointPoolWrite(point:u32,words:array<u32,40>){records[point]=auxSparseDecode(words);}
      ${specularAdmissionWGSL}
      ${x.bindVarBuffer('storage', 'result:array<vec4f>', output)}
      fn observation(value:f32,pending:bool)->HistorySample{
        var a:HistorySample;a.position=vec3f(1,2,3);a.objectIdx=4u;a.faceIdx=5u;a.frontFace=1u;a.birth=1u;a.weight=1.;a.directionOutgoing=vec3f(0,0,1);a.direction=vec3f(1,0,0);a.directionPDF=-1.;a.directionTransport=vec3f(1);a.directionUpdates=select(1u,0u,pending);a.directionObservations=1u;a.contribution=vec3f(value);a.connection.state=select(0x80000002u,2u,pending);a.connection.weight=vec3f(1);a.connection.direction=vec3f(0,1,0);return a;
      }
      @compute @workgroup_size(64)fn main(@builtin(global_invocation_id)id:vec3u){
        let lane=id.x;if lane>=${lanes}u{return;}seed=lane+1u;
        var a=observation(2.,false);a.directionObservations=2u;a.directionUpdates=2u;
        var b=observation(4.,false);b.directionObservations=3u;b.directionUpdates=5u;b.direction=vec3f(-1,0,0);
        var other=b;other.connection.weight.x=2.;
        records[0]=a;records[1]=b;records[2]=other;refs=array<u32,4>(1u,2u,3u,0u);counts=vec3u(1u,1u,1u);
        let equivalent=cacheExact(a,b);b.directionOutgoing.x=1.;let queryChanged=specularSameQuery(a,b);
        cacheMergeSpecularAt(0u,0u);
        result[lane*3u]=vec4f(f32(cacheCount(0u)),f32(records[0].directionObservations),records[0].contribution.x,f32(u32(equivalent)+2u*u32(queryChanged)));
        records[0]=observation(1.,false);refs=array<u32,4>(1u,0u,0u,0u);counts=vec3u(1u,0u,0u);
        // Deliberately make the bright branch pending: admission must not favor
        // completion, brightness, or the first branch stored in a full cell.
        for(var j=1u;j<20u;j++){frame.counter=j;let bright=j>=15u;let candidate=observation(select(1.,9.,bright),bright);cacheResampleSpecular(0u,0u,candidate,j);}
        // An intentionally wrong, even negative baseline must not change the
        // reference mean of a 20/80 two-branch transport distribution.
        let baseline=vec3f(f32(lane%17u)*7.-10.);let reuse=specularReusePlan(baseline,.25);let fresh=specularReusePlan(baseline,.75);
        let corrected=.5*reuse.xyz+.5*(fresh.xyz+fresh.w*(.2*vec3f(8)+.8*vec3f(1)));
        result[lane*3u+1u]=vec4f(records[0].contribution.x,f32(records[0].directionObservations),f32(cacheCount(0u)),corrected.x);
        records[0]=observation(1.,false);records[1]=observation(9.,false);refs=array<u32,4>(1u,2u,0u,0u);counts=vec3u(2u,0u,0u);
        var candidate=observation(4.,true);candidate.birth=10u;frame.counter=10u;cacheResampleSpecular(0u,0u,candidate,29u);
        let survivor=cacheCurrent(0u);var update=observation(1.,false);update.directionObservations=SPECULAR_UPDATE|1u;
        let correctHandle=(survivor.contribution.x==9.)==(refs[0]==2u);
        let correctUpdate=specularUpdateMatches(update,survivor,refs[0])==(survivor.contribution.x==1.);
        result[lane*3u+2u]=vec4f(f32(survivor.directionObservations),f32(cacheCount(0u)),f32(correctHandle),f32(correctUpdate));
      }`,
    });
    const e = gpu.device.createCommandEncoder();
    gpu.computePass(e, {}, (p) => {
      p.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((g, i) => p.setBindGroup(i, g));
      p.dispatchWorkgroups(lanes / 64);
    });
    e.copyBufferToBuffer(output, read);
    gpu.device.queue.submit([e.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(read.getMappedRange());
    let mean = 0;
    for (let lane = 0; lane < lanes; lane++) {
      const p = lane * 12;
      expect(Array.from(values.slice(p, p + 2))).toEqual([2, 5]);
      expect(values[p + 2]).toBeCloseTo(16 / 5, 5);
      expect(values[p + 3]).toBe(1);
      mean += values[p + 4];
      expect(values[p + 5]).toBe(20);
      expect(values[p + 6]).toBe(1);
      expect(values[p + 7]).toBeCloseTo(2.4, 4);
      expect(Array.from(values.slice(p + 8, p + 12))).toEqual([3, 1, 1, 1]);
    }
    console.info('Full specular reservoir mean', {
      expected: 3,
      measured: mean / lanes,
      independentSeeds: lanes,
    });
    // Four standard errors for the known {1,9}, 75/25 distribution.
    expect(Math.abs(mean / lanes - 3)).toBeLessThan(0.16);
    expect(errors).toEqual([]);
  } finally {
    if (read.mapState === 'mapped') read.unmap();
    read.destroy();
    output.destroy();
    gpu.dispose();
  }
});
