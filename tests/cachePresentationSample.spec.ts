import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { sampleHistoryTypes } from '../src/shaders/sampleHistory';
import { sparseHistoryLayout, sparseSampleCodec } from '../src/sparseHistory';
import secondaryCacheShader, {
  type SecondaryCacheLayout,
} from '../src/shaders/secondaryCache';
import { directionalSamplesShader } from '../src/shaders/directionalSamples';
import { ShadingModel } from '../src/store';
import { testSettings } from './support/appState';

function declaration(source: string, name: string) {
  const start = source.indexOf(`fn ${name}(`);
  if (start < 0) throw Error('Missing production helper ' + name);
  let end = source.indexOf('{', start) + 1,
    depth = 1;
  while (depth) {
    if (source[end] === '{') depth++;
    else if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(start, end);
}

it('presents the same weighted observations while reading optical models only for changed views', async () => {
  const words = 169,
    cases = 8,
    stride = 12;
  const layout = sparseHistoryLayout(
    [{ width: 1, height: 1, layers: 1 }],
    1,
    words,
    true
  );
  const settings = structuredClone(testSettings);
  settings.rayBudget.enabled = true;
  settings.reprojection.secondaryPlanes = true;
  settings.directionalSamples = true;
  settings.shadingModel = ShadingModel.MetallicRoughness;
  settings.gBuffer.samples = 1;
  settings.gBuffer.neighborSamples = 0;
  settings.gBuffer.graceSamples = 0;
  settings.gBuffer.layers = 1;
  const resource: SecondaryCacheLayout = {
    primaryLayout: layout,
    sparseLayout: layout,
    slots: 0,
    sourceSlots: 2,
    offerPrimary: 1,
    offerSlots: 1,
    metadataPrimary: 1,
    metadataAuxiliary: 0,
    metadataSlots: 3,
    freshSlots: 1,
    primaryFresh: 1,
    queueSlots: 0,
    recordWords: words,
    cells: 0,
    primarySlots: 1,
    inverseSlots: 1,
    capacity: 1,
    retentionDiagnostics: false,
    diagnosticCapacity: 0,
    independentOwners: false,
    backwardOnly: false,
    neighborCapacity: 0,
    graceCapacity: 0,
    inlineVisibility: false,
    presentation: { levels: [{ count: 1, offset: 0 }], words: 0 },
  };
  const source = secondaryCacheShader(settings, resource, 1);
  expect(declaration(source, 'rescueComposeClassified')).toContain(
    'cachePresentationSample(source)'
  );
  const directional = directionalSamplesShader(true, true);
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const output = gpu.createStorageBuffer(
    cases * stride * 4,
    'Lazy presentation differential',
    GPUBufferUsage.COPY_SRC
  );
  const read = gpu.device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  try {
    const pipeline = await gpu.computePipelineAsync({
      shader: (bindings) => `
      ${sampleHistoryTypes(1, 1, false, 0, undefined, false, true, false, layout)}
      ${sparseSampleCodec('auxSparse', words)}
      const CACHE_SOURCE_COUNT=1u;
      const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,1,1));
      struct Material{metallic:f32,transmission:f32,roughness:f32,textureLayers:vec4i}
      struct Face{materialIdx:u32}const faces=array<Face,1>(Face(0u));const materials=array<Material,1>(Material(.5,0.,.2,vec4i(-1)));
      struct Surface{normal:vec3f,emission:vec3f,metallic:f32}
      struct DirectionalObservation{value:vec3f,direct:vec3f,hasDirect:bool,valid:bool}
      struct OpticalEvaluation{valid:bool,eligible:bool,radiance:vec3f}
      var<private> pointWords:array<u32,${words}>;var<private> fresh:HistorySample;var<private> opticalReads:u32;var<private> rgbReads:u32;var<private> fallbacks:u32;
      var<private> cacheSum:vec3f;var<private> cacheDirectSum:vec3f;var<private> cacheDirectWeight:f32;var<private> cacheObservationWeight:f32;var<private> cacheWeight:f32;
      ${bindings.bindVarBuffer('storage', 'output:array<f32>', output)}
      fn pointPoolRecordWord(point:u32,field:u32)->u32{if field>=40u&&field<127u{opticalReads++;}if field>=127u{rgbReads++;}return pointWords[field];}
      fn pointPoolReadRecord(point:u32,count:u32)->array<u32,${words}>{var raw:array<u32,${words}>;for(var field=0u;field<count;field++){raw[field]=pointPoolRecordWord(point,field);}return raw;}
      fn cachePointHandle(source:u32,current:bool)->u32{return 1u;}fn cacheCurrent(source:u32)->HistorySample{fallbacks++;return fresh;}
      fn connectionPending(connection:SpecularConnection)->bool{return connection.state!=0u&&(connection.state&0xc0000000u)==0u;}
      fn directionalSurface(sample:HistorySample)->Surface{return Surface(vec3f(0,0,1),vec3f(.1,.2,.3)+sample.position*.01,.5);}
      fn brdf(surface:Surface,outgoing:vec3f,incoming:vec3f)->vec3f{return vec3f(.2,.3,.4);}
      fn opticalEvaluate(sample:HistorySample,p:vec3f,outgoing:vec3f)->OpticalEvaluation{
        var result:OpticalEvaluation;
        if sample.optical.signature!=17u||sample.optical.radius!=.25||sample.optical.data[0]!=91u||sample.optical.data[83]!=97u{return result;}
        result.eligible=true;result.valid=sample.optical.event!=3u;result.radiance=sample.contribution*vec3f(.5,1,1.5)+sample.connection.weight+sample.connection.direct;return result;
      }
      ${declaration(directional, 'directionalSameView')}
      ${declaration(directional, 'directionalEligibility')}
      ${declaration(directional, 'directionalObservation')}
      ${declaration(source, 'cachePresentationSample')}
      ${declaration(source, 'cacheDirectionalAdd')}
      fn clearTotals(){cacheSum=vec3f(0);cacheDirectSum=vec3f(0);cacheDirectWeight=0.;cacheObservationWeight=0.;cacheWeight=0.;}
      @compute @workgroup_size(1)fn main(@builtin(global_invocation_id) id:vec3u){
        var sample:HistorySample;sample.birth=3u;sample.frontFace=1u;sample.direction=vec3f(0,0,1);sample.directionOutgoing=vec3f(0,0,1);sample.directionPDF=-1.;sample.directionDirect=vec3f(.5,.6,.7);sample.directionTransport=vec3f(2,3,4);sample.directionUpdates=1u;sample.directionObservations=7u;sample.contribution=vec3f(1,2,3);
        sample.connection=SpecularConnection(vec3f(4,5,6),vec3f(0,0,1),vec3f(2,4,6),vec3f(.5,1,2),3u,4u,0x80000002u,7u);
        sample.optical.signature=17u;sample.optical.radius=.25;sample.optical.event=2u;sample.optical.data[0]=91u;sample.optical.data[83]=97u;
        sample.radianceGradientU=vec3f(7);sample.radianceGradientV=vec3f(8);sample.directionGradientU=vec3f(9);sample.radianceHessianUU=vec3f(10);
        if id.x>=1u&&id.x<=6u{sample.directionOutgoing=vec3f(1,0,0);}
        if id.x==2u||id.x==3u||id.x==6u{sample.directionPDF=.5;}
        if id.x==3u||id.x==4u{sample.optical.signature=0u;}
        if id.x==5u{sample.optical.event=3u;}
        if id.x==7u{sample.connection.state=2u;}
        pointWords=auxSparseEncode(sample);let full=auxSparseDecode(pointWords);fresh=full;
        let partial=cachePresentationSample(select(0u,CACHE_SOURCE_COUNT,id.x==6u));let optics=opticalReads;let rgb=rgbReads;let fallback=fallbacks;
        let expected=directionalObservation(full);let actual=directionalObservation(partial);let at=id.x*${stride}u;
        output[at]=length(expected.value-actual.value);output[at+1u]=length(expected.direct-actual.direct);output[at+2u]=f32(u32(expected.hasDirect!=actual.hasDirect||expected.valid!=actual.valid));
        clearTotals();cacheDirectionalAdd(full);let sum=cacheSum;let direct=cacheDirectSum;let weights=vec3f(cacheObservationWeight,cacheDirectWeight,cacheWeight);
        clearTotals();cacheDirectionalAdd(partial);output[at+3u]=length(sum-cacheSum);output[at+4u]=length(direct-cacheDirectSum);output[at+5u]=length(weights-vec3f(cacheObservationWeight,cacheDirectWeight,cacheWeight));
        output[at+6u]=f32(optics);output[at+7u]=f32(rgb);output[at+8u]=f32(fallback);output[at+9u]=f32(u32(any(partial.radianceGradientU!=vec3f(0))));output[at+10u]=f32(partial.optical.signature);output[at+11u]=f32(partial.directionObservations);
      }`,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, index) =>
        pass.setBindGroup(index, group)
      );
      pass.dispatchWorkgroups(cases);
    });
    encoder.copyBufferToBuffer(output, read);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(read.getMappedRange());
    const opticalCounts = [0, 87, 87, 1, 1, 87, 0, 0],
      signatures = [0, 17, 17, 0, 0, 17, 17, 0];
    for (let test = 0; test < cases; test++) {
      const at = test * stride;
      for (let field = 0; field < 6; field++)
        expect(
          values[at + field],
          `observation ${test}, field ${field}`
        ).toBeLessThan(1e-6);
      expect(values[at + 6]).toBe(opticalCounts[test]);
      expect(values[at + 7]).toBe(0);
      expect(values[at + 8]).toBe(Number(test === 6));
      expect(values[at + 9]).toBe(Number(test === 6));
      expect(values[at + 10]).toBe(signatures[test]);
      expect(values[at + 11]).toBe(7);
    }
    expect(errors).toEqual([]);
    read.unmap();
  } finally {
    if (read.mapState === 'mapped') read.unmap();
    read.destroy();
    output.destroy();
    gpu.dispose();
  }
}, 60000);
