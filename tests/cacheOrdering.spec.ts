import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import secondaryCacheShader from '../src/shaders/secondaryCache';
import {
  sampleHistoryTypes,
  sampleOrderWGSL,
} from '../src/shaders/sampleHistory';
import {
  sparseHistoryLayout,
  sparseRecordFields,
  sparseSampleCodec,
} from '../src/sparseHistory';
import {
  cacheRecordWords,
  defaultSettings,
  SampleRetention,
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
  return source.slice(start, end);
}

it.each([
  SampleRetention.KeepFirst,
  SampleRetention.ReplaceOldest,
  SampleRetention.UniformReservoir,
])(
  'preserves offer and replacement decisions with narrow record reads (policy %s)',
  async (policy) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    try {
      for (const physical of [false, true])
        for (const shared of [false, true]) {
          const settings = structuredClone(defaultSettings);
          settings.gBuffer.policy = policy;
          // Gaussian records are selected by the adaptive scheduler for either material model.
          settings.rayBudget.enabled = physical;
          const words = cacheRecordWords(settings),
            fields = sparseRecordFields(words),
            capacity = 3;
          const primary = sparseHistoryLayout(
            [{ width: 1, height: 1, layers: 1 }],
            capacity,
            words,
            shared
          );
          const auxiliary = sparseHistoryLayout(
            [{ width: 1, height: 1, layers: 1 }],
            capacity,
            words,
            shared
          );
          const generated = secondaryCacheShader(
            settings,
            {
              primaryLayout: primary,
              sparseLayout: auxiliary,
              slots: 3,
              primarySlots: 3,
              sourceSlots: 10,
              cells: 1,
              offerPrimary: 3,
              offerSlots: 6,
              metadataPrimary: 6,
              metadataAuxiliary: 0,
              metadataSlots: 11,
              freshSlots: 4,
              primaryFresh: 4,
              recordWords: words,
              inverseSlots: 1,
              capacity,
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
          const production = [
            'cacheOrderingSample',
            'cacheReplacementBefore',
            'cacheReplacement',
            'cacheOfferBefore',
          ]
            .map((name) => declaration(generated, name))
            .join('\n');
          // Current and previous records have different ages, priorities and
          // geometry. Optical/derivative words contain unrelated payload bytes.
          const records = new Uint32Array(12 * words),
            fresh = new Uint32Array(4 * words);
          function fill(data: Uint32Array, record: number, index: number) {
            const at = record * words,
              floats = new Float32Array(data.buffer);
            for (let w = 0; w < words; w++)
              data[at + w] = Math.imul(index + 1, 0x9e3779b9 ^ w) >>> 0;
            floats[at] = [0.25, 1.25, -0.25, 0.75][index % 4];
            floats[at + 1] = 0.5;
            floats[at + 2] = -2;
            data[at + 7] =
              index % 7 === 0 ? 0xffffffff : index % 2 ? 0x80000003 : 3;
            data[at + 8] = [5, 2, 5, 1, 5, 3][index % 6];
            if (fields.priority)
              data[at + 9] = Math.imul(index + 17, 0x85ebca6b) >>> 0;
            if (physical)
              data[at + fields.connection + 16] =
                index % 3 === 0 ? 0x80000001 : 2;
          }
          for (let i = 0; i < 12; i++) fill(records, i, i);
          for (let i = 0; i < 4; i++) fill(fresh, i, i + 12);
          const stored = gpu.createStorageBuffer(
            records.byteLength,
            'Ordering records',
            GPUBufferUsage.COPY_DST
          );
          const staged = gpu.createStorageBuffer(
            fresh.byteLength,
            'Ordering fresh records',
            GPUBufferUsage.COPY_DST
          );
          const result = gpu.createStorageBuffer(
            16,
            'Ordering differences',
            GPUBufferUsage.COPY_SRC
          );
          const read = gpu.device.createBuffer({
            size: 16,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
          });
          try {
            gpu.device.queue.writeBuffer(stored, 0, records);
            gpu.device.queue.writeBuffer(staged, 0, fresh);
            const job = await gpu.computePipelineAsync({
              shader: (x) => `
            ${sampleHistoryTypes(1, capacity, false, true, false, primary)}
            ${sparseSampleCodec('auxSparse', words)}${sampleOrderWGSL(policy)}
            const CACHE_SOURCE_COUNT=6u;const CACHE_NONE=0xffffffffu;const SPECULAR_UPDATE=0x80000000u;
            ${x.bindVarBuffer('read-only-storage', 'records:array<u32>', stored)}
            struct Fresh{fresh:array<u32,${4 * words}>}${x.bindVarBuffer('read-only-storage', 'rescueInput:Fresh', staged)}
            ${x.bindVarBuffer('storage', 'result:array<u32>', result)}
            fn pointPoolLoad(at:u32)->u32{return records[at];}
            fn pointPoolRecordWord(point:u32,field:u32)->u32{return pointPoolLoad(point*${words}u+field);}
            fn cachePointHandle(source:u32,current:bool)->u32{return source+1u+select(6u,0u,current);}
            fn primarySparseCurrentAddress(source:u32)->u32{return source*${words}u;}
            fn primarySparsePreviousAddress(source:u32)->u32{return (source+6u)*${words}u;}
            fn auxSparseCurrentAddress(source:u32)->u32{return (source+3u)*${words}u;}
            fn auxSparsePreviousAddress(source:u32)->u32{return (source+9u)*${words}u;}
            fn primarySparseCurrentAt(at:u32,word:u32)->u32{return records[at+word];}
            fn primarySparsePreviousAt(at:u32,word:u32)->u32{return records[at+word];}
            fn auxSparseCurrentAt(at:u32,word:u32)->u32{return records[at+word];}
            fn auxSparsePreviousAt(at:u32,word:u32)->u32{return records[at+word];}
            fn full(source:u32,current:bool)->HistorySample{
              var raw:array<u32,${words}>;
              for(var w=0u;w<${words}u;w++){
                if source>=6u{raw[w]=rescueInput.fresh[(source-6u)*${words}u+w];}
                else{raw[w]=records[(source+select(6u,0u,current))*${words}u+w];}
              }return auxSparseDecode(raw);
            }
            fn cacheBase(cell:u32)->u32{return cell*3u;}
            fn cacheCurrent(source:u32)->HistorySample{return full(source,true);}
            const viewport=vec2u(2,1);
            fn directionalSameView(sample:HistorySample)->bool{return sample.objectIdx!=0xffffffffu;}
            fn directionalEligible(sample:HistorySample)->bool{return sample.objectIdx!=0xffffffffu;}
            fn cacheQuerySample(source:u32)->HistorySample{return full(source,true);}
            fn cacheCore(sample:HistorySample,cell:u32)->bool{
              return sample.objectIdx!=0xffffffffu&&sample.position.x>=f32(cell)&&sample.position.x<f32(cell)+1.;
            }
            ${production}
            fn referenceOffer(a:u32,b:u32,cell:u32)->bool{
              let x=full(a,false);let y=full(b,false);let xc=cacheCore(x,cell);let yc=cacheCore(y,cell);if xc!=yc{return xc;}
              ${physical ? 'let xu=(x.directionObservations&SPECULAR_UPDATE)!=0u;let yu=(y.directionObservations&SPECULAR_UPDATE)!=0u;if xu!=yu{return xu;}' : ''}
              let ab=sampleBefore(x,y);let ba=sampleBefore(y,x);if ab!=ba{return ab;}return a<b;
            }
            fn referenceReplacement(sample:HistorySample,cell:u32,group:u32,n:vec3u)->u32{
              ${
                physical && shared
                  ? `if group==0u&&sample.objectIdx!=0xffffffffu{for(var k=0u;k<n.x;k++){if full(cell*3u+k,true).objectIdx==0xffffffffu{return k;}}}return CACHE_NONE;`
                  : `
              let first=select(n.x,0u,group==0u);let count=n[group];if count==0u{return CACHE_NONE;}var worst=first;
              for(var k=first+1u;k<first+count;k++){if sampleBefore(full(cell*3u+worst,true),full(cell*3u+k,true)){worst=k;}}
              return select(CACHE_NONE,worst,sampleBefore(sample,full(cell*3u+worst,true)));`
              }
            }
            @compute @workgroup_size(1) fn main(){
              var offers=0u;var replacements=0u;var checks=0u;
              let groups=array<vec3u,5>(vec3u(3,0,0),vec3u(0,3,0),vec3u(0,0,3),vec3u(1),vec3u(2,1,0));
              for(var cell=0u;cell<2u;cell++){for(var a=0u;a<10u;a++){
                for(var b=0u;b<10u;b++){offers+=u32(cacheOfferBefore(a,b,cell)!=referenceOffer(a,b,cell));checks++;}
                ${physical && shared ? 'if a<6u{for(var b=0u;b<6u;b++){offers+=u32(cacheOfferBefore(0x80000006u+a,0x80000006u+b,cell)!=referenceOffer(a,b,cell));checks++;}}' : ''}
                for(var mode=0u;mode<5u;mode++){for(var group=0u;group<3u;group++){
                  replacements+=u32(cacheReplacement(full(a,false),cell,group,groups[mode])!=referenceReplacement(full(a,false),cell,group,groups[mode]));checks++;
                }}
              }}result[0]=offers;result[1]=replacements;result[2]=checks;
            }
          `,
              entryPoint: 'main',
            });
            const encoder = gpu.device.createCommandEncoder(),
              pass = encoder.beginComputePass();
            pass.setPipeline(job.pipeline);
            job.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
            pass.dispatchWorkgroups(1);
            pass.end();
            encoder.copyBufferToBuffer(result, read);
            gpu.device.queue.submit([encoder.finish()]);
            await read.mapAsync(GPUMapMode.READ);
            expect(
              Array.from(new Uint32Array(read.getMappedRange()).slice(0, 3)),
              `physical=${physical}, shared=${shared}`
            ).toEqual([0, 0, physical && shared ? 572 : 500]);
          } finally {
            if (read.mapState === 'mapped') read.unmap();
            stored.destroy();
            staged.destroy();
            result.destroy();
            read.destroy();
          }
        }
    } finally {
      gpu.dispose();
    }
  },
  60000
);
