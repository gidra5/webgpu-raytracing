import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import secondaryCacheShader from '../src/shaders/secondaryCache';
import {
  removeSpecularSlotWGSL,
  specularAdmissionWGSL,
} from '../src/shaders/specularAdmission';
import { specularQueryWGSL } from '../src/rays/connections';
import { sampleHistoryTypes } from '../src/shaders/sampleHistory';
import { sparseHistoryLayout, sparseSampleCodec } from '../src/sparseHistory';
import { defaultSettings, SampleRetention, ShadingModel } from '../src/store';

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
  return source.slice(start, end);
}

it('finds staged specular updates by canonical owner without changing spatial-oracle matches or fresh creators', async () => {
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
  const words = 169,
    primary = sparseHistoryLayout(
      [{ width: 2, height: 2, layers: 2 }],
      3,
      words,
      true
    );
  const generated = secondaryCacheShader(
    settings,
    {
      primaryLayout: primary,
      sparseLayout: primary,
      slots: 24,
      primarySlots: 24,
      sourceSlots: 50,
      cells: 8,
      offerPrimary: 24,
      offerSlots: 48,
      metadataPrimary: 8,
      metadataAuxiliary: 0,
      metadataSlots: 11,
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
    },
    65535
  );
  const helpers = [
    'cacheReference',
    'cacheQuerySample',
    'cacheFindUpdateOwner',
    'cacheFindExact',
  ]
    .map((name) => declaration(generated, name))
    .join('\n');
  const oracle = declaration(generated, 'cacheFindExact')
    .replace(
      'if (point.directionObservations&SPECULAR_UPDATE)!=0u{return cacheFindUpdateOwner(point);}',
      ''
    )
    .replace('fn cacheFindExact(', 'fn spatialOracle(');
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const output = gpu.createStorageBuffer(
    32,
    'Direct specular owner differential',
    GPUBufferUsage.COPY_SRC
  );
  const read = gpu.device.createBuffer({
    size: 32,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const job = await gpu.computePipelineAsync({
      shader: (x) => `
      ${sampleHistoryTypes(4, 3, false, 0, undefined, false, true, false, primary)}${sparseSampleCodec('auxSparse', words)}
      const CACHE_NONE=0xffffffffu;const CACHE_SOURCE_COUNT=48u;const CACHE_PRIMARY_CELLS=8u;const CACHE_AUX_CELLS=8u;const SPECULAR_UPDATE=0x80000000u;
      ${specularQueryWGSL}${declaration(specularAdmissionWGSL, 'specularUpdateMatches')}
      struct Config{pad:vec4u}const rescueConfig=Config(vec4u(0,0,0,2));
      var<private> records:array<HistorySample,8>;var<private> refs:array<u32,48>;var<private> counts:array<u32,16>;var<private> owners:array<u32,11>;var<private> marks:array<u32,8>;
      var<private> cellsRead:u32;var<private> failures:u32;var<private> maximumDirect:u32;var<private> maximumSpatial:u32;
      fn cacheBase(cell:u32)->u32{return cell*3u;}fn cacheCount(cell:u32)->u32{return counts[cell];}
      fn cacheCounts(cell:u32)->vec3u{return vec3u(counts[cell],0,0);}fn cacheSetCounts(cell:u32,n:vec3u){counts[cell]=n.x+n.y+n.z;}
      fn primarySparseSetReference(slot:u32,point:u32){refs[slot]=point;if point!=0u{marks[point-1u]|=1u;}}
      fn auxSparseSetReference(slot:u32,point:u32){primarySparseSetReference(24u+slot,point);}
      fn cacheOwnerPacked(metadata:u32)->u32{return owners[metadata];}fn cacheSetOwnerPacked(metadata:u32,value:u32){owners[metadata]=value;}
      fn pointPoolLoad(at:u32)->u32{let raw=auxSparseEncode(records[at/${words}u]);return raw[at%${words}u];}
      fn pointPoolRecordWord(point:u32,field:u32)->u32{let raw=auxSparseEncode(records[point]);return raw[field];}
      fn pointPoolReadRecord(point:u32,count:u32)->array<u32,${words}>{var raw:array<u32,${words}>;for(var word=0u;word<count;word++){raw[word]=pointPoolRecordWord(point,word);}return raw;}
      fn pointPoolReferenced(point:u32)->bool{return point<8u&&(marks[point]&1u)!=0u;}fn pointPoolUnmark(point:u32){marks[point]&=0xfffffffeu;}
      fn cachePointHandle(source:u32,current:bool)->u32{return refs[source];}
      fn cacheCurrentCellPoints(cell:u32)->vec2u{cellsRead++;return vec2u(cell*3u,0);}
      fn cacheCurrentCellPoint(range:vec2u,k:u32)->u32{return refs[range.x+k];}
      fn cacheCoordinates(sample:HistorySample,plane:u32,previous:bool)->vec3f{return vec3f(.5,.5,1);}
      fn cacheGIPlaneLayers(plane:u32)->u32{return 2u;}fn cacheLayerSize(plane:u32,depth:u32)->vec2u{return vec2u(2);}
      fn cacheLayerXY(xy:vec2f,plane:u32,depth:u32)->vec2f{return xy;}
      fn cacheCell(plane:u32,xy:vec2u,depth:u32)->u32{return plane*8u+depth*4u+xy.x+xy.y*2u;}
      fn cacheExact(a:HistorySample,b:HistorySample)->bool{return false;}
      ${helpers}${oracle}${removeSpecularSlotWGSL}
      ${x.bindVarBuffer('storage', 'output:array<u32>', output)}
      fn query(point:u32)->HistorySample{var sample=records[point];sample.directionObservations=SPECULAR_UPDATE|(point+1u);return sample;}
      fn compare(sample:HistorySample)->u32{
        let before=cellsRead;let direct=cacheFindExact(sample);maximumDirect=max(maximumDirect,cellsRead-before);
        let middle=cellsRead;let spatial=spatialOracle(sample);maximumSpatial=max(maximumSpatial,cellsRead-middle);
        failures+=u32(direct!=spatial);return direct;
      }
      @compute @workgroup_size(1)fn main(){
        for(var p=0u;p<8u;p++){var sample:HistorySample;sample.position=vec3f(f32(p)+1.,2,3);sample.faceIdx=p;sample.objectIdx=3u;sample.frontFace=1u;sample.birth=p+1u;sample.directionOutgoing=vec3f(0,0,1);records[p]=sample;owners[p+1u]=(0x1fffffffu<<2u)|(p%4u);}
        owners[9]=0x12345679u;owners[10]=0xabcdefabu;
        cacheReference(0u,0u,1u);counts[0]=1u;cacheReference(9u,0u,2u);cacheReference(9u,1u,3u);counts[9]=2u;
        cacheReference(12u,0u,4u);counts[12]=1u;cacheReference(15u,0u,6u);counts[15]=1u;cacheReference(3u,0u,7u);counts[3]=1u;cacheReference(5u,0u,8u);counts[5]=1u;
        for(var point=0u;point<8u;point++){_=compare(query(point));}
        let stale=query(5u);records[5].birth=99u;let recycled=compare(stale)==CACHE_NONE&&compare(query(5u))==45u;
        var wrong=query(0u);wrong.directionOutgoing.x=1.;let mismatch=compare(wrong)==CACHE_NONE;
        cacheRemoveSpecular(9u,0u);let compacted=compare(query(2u));let retired=compare(query(1u))==CACHE_NONE;
        cacheRemoveSpecular(3u,0u);_=compare(query(6u));
        var ownerOK=true;for(var cell=0u;cell<16u;cell++){for(var k=0u;k<counts[cell];k++){let handle=refs[cell*3u+k];ownerOK=ownerOK&&(owners[handle]>>2u)==cell&&(owners[handle]&3u)==(handle-1u)%4u;}}
        output[0]=failures;output[1]=maximumDirect;output[2]=maximumSpatial;output[3]=u32(recycled&&mismatch&&retired);output[4]=compacted;output[5]=u32(ownerOK);output[6]=owners[9];output[7]=owners[10];
      }
    `,
    });
    const encoder = gpu.device.createCommandEncoder(),
      pass = encoder.beginComputePass();
    pass.setPipeline(job.pipeline);
    job.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(output, read);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const values = new Uint32Array(read.getMappedRange());
    expect(Array.from(values.slice(0, 2))).toEqual([0, 1]);
    expect(
      values[2],
      'spatial oracle traverses multiple cells'
    ).toBeGreaterThan(1);
    expect(Array.from(values.slice(3))).toEqual([
      1, 27, 1, 0x12345679, 0xabcdefab,
    ]);
  } finally {
    if (read.mapState === 'mapped') read.unmap();
    read.destroy();
    output.destroy();
    gpu.dispose();
  }
}, 60000);
