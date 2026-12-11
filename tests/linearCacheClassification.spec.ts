import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { pointPoolWGSL } from '../src/pointPool';
import secondaryCacheShader, {
  usesLinearPointClassification,
  type SecondaryCacheLayout,
} from '../src/shaders/secondaryCache';
import { sampleHistoryTypes } from '../src/shaders/sampleHistory';
import {
  sparseHistoryLayout,
  sparseRecordFields,
  sparseSampleCodec,
} from '../src/sparseHistory';
import {
  cacheRecordWords,
  defaultSettings,
  SampleRetention,
  ShadingModel,
} from '../src/store';

function declaration(source: string, name: string) {
  const start = source.indexOf(`fn ${name}(`);
  if (start < 0) throw Error('Missing production helper ' + name);
  let end = source.indexOf('{', start) + 1,
    depth = 1;
  while (depth) {
    if (source[end] === '{') depth++;
    if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(start, end).replaceAll(/@builtin\([^)]+\)/g, '');
}

it('matches cell classification while rejecting hidden and offscreen points before optical mapping', async () => {
  const settings = structuredClone(defaultSettings);
  settings.directionalSamples = true;
  settings.shadingModel = ShadingModel.MetallicRoughness;
  settings.gBuffer = {
    layers: 2,
    samples: 1,
    neighborSamples: 1,
    graceSamples: 1,
    policy: SampleRetention.ReplaceOldest,
  };
  const words = cacheRecordWords(settings),
    fields = sparseRecordFields(words),
    poolCapacity = 16;
  const primary = sparseHistoryLayout(
    [{ width: 2, height: 2, layers: 2 }],
    3,
    words,
    true
  );
  const auxiliary = sparseHistoryLayout(
    [{ width: 2, height: 2, layers: 2 }],
    3,
    words,
    true
  );
  const layout: SecondaryCacheLayout = {
    primaryLayout: primary,
    sparseLayout: auxiliary,
    slots: 24,
    primarySlots: 24,
    sourceSlots: 50,
    cells: 8,
    offerPrimary: 24,
    offerSlots: 48,
    metadataPrimary: poolCapacity,
    metadataAuxiliary: 0,
    metadataSlots: 19,
    freshSlots: 2,
    primaryFresh: 2,
    queueSlots: 0,
    recordWords: words,
    inverseSlots: 8,
    capacity: 3,
    retentionDiagnostics: false,
    diagnosticCapacity: 0,
    independentOwners: false,
    backwardOnly: false,
    neighborCapacity: 1,
    graceCapacity: 1,
    inlineVisibility: false,
    presentation: { levels: [{ count: 8, offset: 0 }], words: 0 },
  };
  expect(usesLinearPointClassification(settings, layout)).toBe(true);
  for (const patch of [
    { inlineVisibility: true },
    { independentOwners: true },
    { backwardOnly: true },
    { diagnosticCapacity: 1 },
    { retentionDiagnostics: true },
    { presentation: undefined },
  ])
    expect(
      usesLinearPointClassification(settings, { ...layout, ...patch })
    ).toBe(false);
  const generated = secondaryCacheShader(settings, layout, 65535);
  const helpers = [
    'rescueObservationValid',
    'cacheClassificationSample',
    'rescueClassifySample',
    'rescueClassifyOne',
    'rescueClassifyCoverage',
    'rescueClassifyPoints',
  ]
    .map((name) => declaration(generated, name))
    .join('\n');
  const cells = [
    [0, 2, 3],
    [],
    [],
    [1, 5],
    [],
    [],
    [],
    [],
    [6, 7, 8],
    [],
    [9, 10, 11],
    [],
    [],
    [],
    [],
    [14, 15],
  ];
  const raw = new Uint32Array(16 + 48 + poolCapacity + poolCapacity * words);
  const floats = new Float32Array(raw.buffer),
    marksAt = 64,
    recordsAt = marksAt + poolCapacity;
  cells.forEach((points, cell) => {
    raw[cell] = points.length;
    points.forEach((point, slot) => (raw[16 + cell * 3 + slot] = point + 1));
  });
  for (let point = 0; point < poolCapacity; point++) {
    const at = recordsAt + point * words;
    raw[marksAt + point] =
      point === 4 || point === 13 ? 0 : point === 12 ? 2 : point === 3 ? 3 : 1;
    floats[at] = 0.25;
    floats[at + 1] = 0.25;
    floats[at + 2] = 1;
    raw[at + 3] = point;
    floats[at + 4] = 1;
    floats[at + 5] = 2;
    floats[at + 6] = 3;
    raw[at + 7] = 0x80000003;
    raw[at + 8] = point === 0 ? 11 : 1;
    floats[at + fields.direction + 3] = [5, 6, 11, 14, 15].includes(point)
      ? -1
      : 1;
    raw[at + fields.direction + 7] = 1;
    raw[at + fields.connection + 16] = 1;
  }
  floats[recordsAt + 3 * words] = 1.25; // Reconstructed point participates normally.
  floats[recordsAt + 5 * words] = -1; // Offscreen discrete packet.
  raw[recordsAt + 2 * words + fields.connection + 14] = 1; // Pending continuation.
  raw[recordsAt + 7 * words + 8] = 0; // Marked, invalid birth.
  floats[recordsAt + 8 * words + 4] = NaN;
  floats[recordsAt + 9 * words + 1] = 1.25; // Continuous packet lacks current direct light.
  floats[recordsAt + 10 * words] = 1.25;
  floats[recordsAt + 10 * words + 1] = 1.25;
  floats[recordsAt + 11 * words + 2] = 0;
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const input = gpu.createStorageBuffer(
    raw.byteLength,
    'Linear classification fixture',
    GPUBufferUsage.COPY_DST
  );
  const scratch = gpu.createStorageBuffer(
    24 * 4,
    'Classification counts',
    GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  );
  const result = gpu.createStorageBuffer(
    96 * 4,
    'Classification comparison',
    GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  );
  const read = gpu.device.createBuffer({
    size: result.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    gpu.device.queue.writeBuffer(input, 0, raw);
    const initial = new Uint32Array(96).fill(0x12345678);
    initial.fill(0, 50);
    gpu.device.queue.writeBuffer(result, 0, initial);
    const shader = (
      x: Parameters<Parameters<typeof gpu.computePipelineAsync>[0]['shader']>[0]
    ) => `
      ${sampleHistoryTypes(4, 3, false, 0, undefined, false, true, false, primary)}${sparseSampleCodec('auxSparse', words)}
      const CACHE_NONE=0xffffffffu;const CACHE_SOURCE_COUNT=48u;const CACHE_INPUT_COUNT=50u;
      const CACHE_PRIMARY_CELLS=8u;const CACHE_AUX_CELLS=8u;const viewport=vec2u(2);const viewportf=vec2f(2);
      struct Frame{counter:u32,motion:u32}var<private> frame:Frame;var<private> counter:u32;var<private> census:u32;
      struct Config{pad:vec4u}var<private> rescueConfig:Config;var<private> cameraFlip:bool;var<private> geometryFlip:bool;
      struct Pool{capacity:u32}const pointPool=Pool(16u);
      var<private> cacheBoundPoint:u32;var<private> cacheBoundSource:u32;var<private> cacheBoundCurrent:bool;
      struct Fixture{counts:array<u32,16>,refs:array<u32,48>,marks:array<u32,16>,records:array<u32,${poolCapacity * words}>}
      ${x.bindVarBuffer('storage', 'fixture:Fixture', input)}
      struct Scratch{inverse:array<atomic<u32>,8>,stats:array<atomic<u32>,16>}${x.bindVarBuffer('storage', 'rescueInput:Scratch', scratch)}
      ${x.bindVarBuffer('storage', 'result:array<atomic<u32>>', result)}
      fn rescueInvocation(id:vec3u)->u32{return id.x+id.y*65535u*64u;}
      fn cacheBase(cell:u32)->u32{return cell*3u;}fn cacheCount(cell:u32)->u32{return fixture.counts[cell];}
      fn pointPoolLoad(at:u32)->u32{if at>=${poolCapacity * words}u{return fixture.marks[at-${poolCapacity * words}u];}return fixture.records[at];}
      fn pointPoolRecordWord(point:u32,field:u32)->u32{return pointPoolLoad(point*${words}u+field);}
      fn pointPoolReadRecord(point:u32,count:u32)->array<u32,${words}>{var raw:array<u32,${words}>;for(var k=0u;k<min(count,${words}u);k++){raw[k]=pointPoolLoad(point*${words}u+k);}return raw;}
      fn pointPoolStore(at:u32,value:u32){if at>=${poolCapacity * words}u{fixture.marks[at-${poolCapacity * words}u]=value;}else{fixture.records[at]=value;}}
      ${['pointPoolInvalidateClassification', 'pointPoolWrite'].map((name) => declaration(pointPoolWGSL(words), name).replaceAll('pointPool.values', 'fixture.records')).join('\n')}
      fn pointPoolReferenced(point:u32)->bool{return point<16u&&(fixture.marks[point]&1u)!=0u;}
      fn cachePointHandle(source:u32,current:bool)->u32{return fixture.refs[source];}
      fn cacheBindPoint(source:u32,current:bool){cacheBoundSource=source;cacheBoundCurrent=current;cacheBoundPoint=fixture.refs[source];}
      fn cacheMetadata(source:u32,current:bool)->u32{if cacheBoundPoint!=0u&&cacheBoundSource==source&&cacheBoundCurrent==current{return cacheBoundPoint;}return fixture.refs[source];}
      fn cacheOwnerState(metadata:u32)->u32{return 1u;}
      fn cacheBirth(source:u32,current:bool)->u32{return pointPoolLoad((cacheBoundPoint-1u)*${words}u+8u);}
      fn cacheCurrent(source:u32)->HistorySample{atomicAdd(&rescueInput.stats[0],1u);var empty:HistorySample;return empty;}
      fn rescueSetValue(index:u32,value:u32){atomicStore(&result[census*17u+index-4u],value);}
      fn rescueValue(index:u32)->u32{return atomicLoad(&result[census*17u+index-4u]);}
      fn directionalEligibility(sample:HistorySample)->u32{if sample.connection.state==1u{return 0u;}return select(1u,2u,sample.directionPDF<0.);}
      fn opticalCanReproject(sample:HistorySample)->bool{atomicAdd(&result[50u+sample.faceIdx],1u);return sample.faceIdx!=15u;}
      fn directionalEligible(sample:HistorySample)->bool{let kind=directionalEligibility(sample);if kind==0u{return false;}if kind==2u{return opticalCanReproject(sample);}return sample.directionPDF>0.;}
      fn directionalHasCurrentDirect(sample:HistorySample)->bool{return sample.faceIdx!=9u||cameraFlip;}
      fn projectHistorySample(sample:HistorySample)->vec3f{return sample.position+select(vec3f(0),vec3f(1,0,0),cameraFlip&&sample.faceIdx==0u);}
      fn visibleSampleLayerGeometry(sample:HistorySample,old:u32)->u32{atomicAdd(&result[66u+sample.faceIdx],1u);if (sample.faceIdx==6u&&!geometryFlip)||sample.faceIdx==14u{return CACHE_NONE;}return select(0u,1u,sample.faceIdx==10u);}
      ${helpers}
      @compute @workgroup_size(64)fn oldCells(@builtin(global_invocation_id)id:vec3u){census=0u;frame.counter=10u;rescueClassifyCoverage(id);}
      @compute @workgroup_size(64)fn linearPoints(@builtin(global_invocation_id)id:vec3u){census=1u;frame.counter=10u;rescueClassifyPoints(id);}
      fn queryWork()->u32{var sum=0u;for(var i=50u;i<82u;i++){sum+=atomicLoad(&result[i]);}return sum;}
      fn clearCounts(){for(var i=0u;i<8u;i++){atomicStore(&rescueInput.inverse[i],0u);}}
      fn pointSample(point:u32)->HistorySample{var raw:array<u32,${words}>;for(var i=0u;i<${words}u;i++){raw[i]=pointPoolLoad(point*${words}u+i);}return auxSparseDecode(raw);}
      @compute @workgroup_size(1)fn lifecycle(){
        frame.counter=10u;
        for(var point=0u;point<16u;point++){pointPoolInvalidateClassification(point);}
        for(var stage=0u;stage<8u;stage++){
          frame.counter=10u+stage;
          frame.motion=u32(stage==2u);rescueConfig.pad.z=select(0u,1u,stage==3u);
          if stage==2u{cameraFlip=true;}if stage==3u{geometryFlip=true;}
          if stage==4u{
            // Completion changes a formerly cached NONE. A recycled free slot
            // publishes a different query through the ordinary write helper.
            var completed=pointSample(2u);completed.connection.state=0u;completed.directionUpdates=1u;pointPoolWrite(2u,auxSparseEncode(completed));
            var recycled=pointSample(4u);recycled.position=vec3f(1.25,1.25,1);recycled.birth=12u;fixture.marks[4]=1u;pointPoolWrite(4u,auxSparseEncode(recycled));fixture.counts[1]=1u;fixture.refs[3]=5u;
          }
          if stage==6u{
            // Point-pool growth preserves marks but relocates/drops metadata.
            // Cache-only invalidation must ignore every old destination.
            rescueConfig.pad.z=2u;for(var point=0u;point<16u;point++){atomicStore(&result[18u+point],0u);}
          }
          if stage==7u{
            // The unsupported-mode initializer invalidates reused mark bits.
            for(var point=0u;point<16u;point++){pointPoolInvalidateClassification(point);atomicStore(&result[18u+point],123u);}
          }
          census=1u;clearCounts();let before=queryWork();for(var point=0u;point<16u;point++){rescueClassifyPoints(vec3u(point,0,0));}let work=queryWork()-before;
          var expected:array<u32,8>;for(var i=0u;i<8u;i++){expected[i]=atomicLoad(&rescueInput.inverse[i]);}
          if stage==2u{
            atomicStore(&result[90],expected[2]);atomicStore(&result[91],fixture.marks[9]&8u);
            // Camera motion is still set for the post-admission census in this
            // same frame. Unchanged packets reuse the result just computed.
            clearCounts();let beforeRepeat=queryWork();for(var point=0u;point<16u;point++){rescueClassifyPoints(vec3u(point,0,0));}
            var repeated=queryWork()==beforeRepeat;for(var i=0u;i<8u;i++){repeated=repeated&&expected[i]==atomicLoad(&rescueInput.inverse[i]);}atomicStore(&result[94],u32(repeated));
            // A real payload write in that frame must invalidate the stamp.
            var changed=pointSample(1u);changed.contribution+=vec3f(1);pointPoolWrite(1u,auxSparseEncode(changed));
            clearCounts();let beforeWrite=queryWork();for(var point=0u;point<16u;point++){rescueClassifyPoints(vec3u(point,0,0));}
            var refreshed=queryWork()-beforeWrite==1u;for(var i=0u;i<8u;i++){refreshed=refreshed&&expected[i]==atomicLoad(&rescueInput.inverse[i]);}atomicStore(&result[95],u32(refreshed));
          }
          // A fresh cell census provides the oracle for each lifecycle state.
          census=0u;clearCounts();for(var cell=0u;cell<16u;cell++){rescueClassifyCoverage(vec3u(cell,0,0));}
          var same=true;for(var i=0u;i<8u;i++){same=same&&expected[i]==atomicLoad(&rescueInput.inverse[i]);}
          var destinations=true;for(var point=0u;point<16u;point++){if pointPoolReferenced(point){destinations=destinations&&atomicLoad(&result[1u+point])==atomicLoad(&result[18u+point]);}}
          let noWork=stage==1u||stage==5u;var expectedWork=select(work>0u,work==0u,noWork);if stage==4u{expectedWork=work==2u;}
          atomicStore(&result[82u+stage],u32(same)|(u32(destinations)<<1u)|(u32(expectedWork)<<2u));
        }
        atomicStore(&result[92],fixture.marks[2]&4u);atomicStore(&result[93],fixture.marks[15]&12u);
      }
    `;
    const old = await gpu.computePipelineAsync({
      shader,
      entryPoint: 'oldCells',
    });
    const linear = await gpu.computePipelineAsync({
      shader,
      entryPoint: 'linearPoints',
    });
    const encoder = gpu.device.createCommandEncoder();
    for (const [index, pipeline] of [old, linear].entries()) {
      encoder.clearBuffer(scratch);
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(1);
      pass.end();
      encoder.copyBufferToBuffer(
        scratch,
        0,
        result,
        (34 + index * 8) * 4,
        8 * 4
      );
    }
    encoder.copyBufferToBuffer(result, read);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const values = new Uint32Array(read.getMappedRange());
    expect(Array.from(values.slice(0, 17))).toEqual(
      Array.from(values.slice(17, 34))
    );
    const expected = [2, 1, 0x80000001, 0, 0, 0, 0, 1];
    expect(Array.from(values.slice(34, 42))).toEqual(expected);
    expect(Array.from(values.slice(42, 50))).toEqual(expected);
    for (const point of [5, 6, 11, 14])
      expect(
        values[50 + point],
        `hidden/offscreen optical call at ${point}`
      ).toBe(0);
    expect(
      values[65],
      'visible but ineligible optical packet checked once per census'
    ).toBe(2);
    expect(values[68], 'pending packets never cast visibility rays').toBe(0);
    expect(values[1], 'birth frame.counter+1 remains eligible').toBe(0);
    expect(values[4], 'reconstructed live point remains eligible').toBe(1);
    for (const point of [4, 12, 13])
      expect(values[1 + point], `unreferenced point ${point}`).toBe(0x12345678);
    read.unmap();
    const lifecycle = await gpu.computePipelineAsync({
      shader,
      entryPoint: 'lifecycle',
    });
    const next = gpu.device.createCommandEncoder(),
      pass = next.beginComputePass();
    pass.setPipeline(lifecycle.pipeline);
    lifecycle.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
    pass.dispatchWorkgroups(1);
    pass.end();
    next.copyBufferToBuffer(result, read);
    gpu.device.queue.submit([next.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const lifecycleValues = new Uint32Array(read.getMappedRange());
    expect(
      Array.from(lifecycleValues.slice(82, 90)),
      'cold, warm, camera, geometry, updates, warm, relocation and mode transition'
    ).toEqual(Array(8).fill(7));
    expect(
      Array.from(lifecycleValues.slice(90, 94)),
      'missing-direct refresh and completed/NONE validity'
    ).toEqual([1, 0, 4, 4]);
    expect(
      Array.from(lifecycleValues.slice(94, 96)),
      'same-frame motion census reuse and payload-write invalidation'
    ).toEqual([1, 1]);
  } finally {
    if (read.mapState === 'mapped') read.unmap();
    input.destroy();
    scratch.destroy();
    result.destroy();
    read.destroy();
    gpu.dispose();
  }
}, 60000);
