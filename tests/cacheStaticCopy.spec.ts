import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { defaultSettings, SampleRetention } from '../src/store';
import { sparseHistoryLayout } from '../src/sparseHistory';
import secondaryCacheShader from '../src/shaders/secondaryCache';

function declaration(source: string, name: string) {
  const start = source.indexOf(`fn ${name}(`);
  if (start < 0) throw Error('Missing production static-copy kernel');
  let end = source.indexOf('{', start) + 1;
  let depth = 1;
  while (depth && end < source.length) {
    if (source[end] === '{') depth++;
    if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(start, end);
}

it('reclassifies recovered totals after a scratch rebuild and preserves the ordinary static fast path', async () => {
  const settings = {
    ...defaultSettings,
    gBuffer: {
      ...defaultSettings.gBuffer,
      layers: 1,
      samples: 1,
      neighborSamples: 1,
      graceSamples: 1,
      policy: SampleRetention.KeepFirst,
    },
  };
  const layout = sparseHistoryLayout(
    [{ width: 1, height: 1, layers: 1 }],
    3,
    13,
    true
  );
  const copy = declaration(
    secondaryCacheShader(
      settings,
      {
        primaryLayout: layout,
        sparseLayout: layout,
        slots: 0,
        sourceSlots: 3,
        offerPrimary: 3,
        offerSlots: 3,
        metadataPrimary: 3,
        metadataAuxiliary: 0,
        metadataSlots: 4,
        freshSlots: 0,
        primaryFresh: 0,
        queueSlots: 0,
        recordWords: 13,
        cells: 0,
        primarySlots: 3,
        inverseSlots: 1,
        capacity: 3,
        retentionDiagnostics: false,
        diagnosticCapacity: 0,
        independentOwners: false,
        backwardOnly: false,
        neighborCapacity: 1,
        graceCapacity: 1,
        inlineVisibility: false,
      },
      1
    ),
    'rescueCopyStatic'
  )
    .replace('fn rescueCopyStatic(', 'fn copyCells(')
    .replace('@builtin(global_invocation_id) ', '');
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const output = gpu.createStorageBuffer(
    2 * 32,
    'Stationary cache group recovery results',
    GPUBufferUsage.COPY_SRC
  );
  const readback = gpu.device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  gpu.device.pushErrorScope('validation');
  try {
    const pipeline = gpu.computePipeline({
      shader: (x) => `
        struct Frame{counter:u32,motion:u32}struct Config{pad:vec4u}
        struct Input{cellCounts:array<u32,2>}struct HistorySample{group:u32}
        struct Result{counts:vec4u,references:vec4u}
        const CACHE_PRIMARY_CELLS=1u;const CACHE_NONE=0xffffffffu;
        var<private> frame:Frame;var<private> rescueConfig:Config;var<private> rescueInput:Input;
        var<private> cacheBoundPoint:u32;var<private> admissions:u32;var<private> refs:array<u32,3>;
        fn rescueInvocation(id:vec3u)->u32{return 0u;}
        fn cacheBase(cell:u32)->u32{return 0u;}
        fn cachePreviousCount(cell:u32)->u32{let n=rescueInput.cellCounts[0];return (n&255u)+((n>>8u)&255u)+((n>>16u)&255u);}
        fn cachePointHandle(source:u32,current:bool)->u32{return source+1u;}
        fn cacheReference(cell:u32,k:u32,point:u32){refs[k]=point;}
        fn rescueSetValue(index:u32,value:u32){}
        fn cacheSetOwnerState(point:u32,state:u32){}
        fn cacheSetOwnerPacked(point:u32,state:u32){}
        fn cacheBindPoint(source:u32,current:bool){cacheBoundPoint=source+1u;}
        fn rescueSource(source:u32)->HistorySample{return HistorySample(source+1u);}
        fn rescueValid(sample:HistorySample)->bool{return true;}
        // Only an epoch rebuild may consult geometric/group admission. The
        // ordinary static fast path must preserve existing packed groups.
        fn cacheContains(sample:HistorySample,cell:u32)->bool{return rescueConfig.pad.z!=0u;}
        fn cacheMetadata(source:u32,current:bool)->u32{return source+1u;}
        fn cacheAdmit(source:u32,cell:u32,sample:HistorySample)->bool{
          admissions++;let packed=rescueInput.cellCounts[1];
          var n=vec3u(packed&255u,(packed>>8u)&255u,(packed>>16u)&255u);
          if n[sample.group]>=1u{return false;}
          let count=n.x+n.y+n.z;cacheReference(cell,count,source+1u);
          n[sample.group]++;rescueInput.cellCounts[1]=n.x|(n.y<<8u)|(n.z<<16u);return true;
        }
        ${copy}
        ${x.bindVarBuffer('storage', 'output:array<Result>', output)}
        @compute @workgroup_size(1)fn main(@builtin(global_invocation_id) id:vec3u){
          frame=Frame(2u,0u);rescueConfig.pad=vec4u(0u,0u,select(1u,0u,id.x==1u),0u);
          // Both cases hold a neighbor and a grace record. A rebuilt input has
          // recovered only their total; the normal epoch has packed counts.
          rescueInput.cellCounts[0]=select(2u,0x10100u,id.x==1u);
          copyCells(vec3u(0));let before=rescueInput.cellCounts[1];let calls=admissions;
          let retained=vec2u(refs[0],refs[1]);
          let admitted=cacheAdmit(2u,0u,HistorySample(0u));
          output[id.x]=Result(vec4u(before,rescueInput.cellCounts[1],u32(admitted),calls),vec4u(retained,refs[2],0u));
        }
      `,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(2);
    });
    encoder.copyBufferToBuffer(output, readback);
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const error = await gpu.device.popErrorScope();
    expect(error?.message ?? '').toBe('');
    const words = new Uint32Array(readback.getMappedRange());
    expect(Array.from(words.slice(0, 4))).toEqual([0x10100, 0x10101, 1, 2]);
    expect(Array.from(words.slice(8, 12))).toEqual([0x10100, 0x10101, 1, 0]);
    expect(Array.from(words.slice(4, 7))).toEqual([1, 2, 3]);
    expect(Array.from(words.slice(12, 15))).toEqual([1, 2, 3]);
    readback.unmap();
  } finally {
    readback.destroy();
    gpu.dispose();
  }
});
