import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { sampleHistoryTypes } from '../src/shaders/sampleHistory';
import { sparseHistoryLayout, sparseSampleCodec } from '../src/sparseHistory';
import secondaryCacheShader, {
  type SecondaryCacheLayout,
} from '../src/shaders/secondaryCache';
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

it('presents RGB patches with observation weighting and rejects stale delta directions', async () => {
  const words = 91,
    cases = 4,
    stride = 6;
  const layout = sparseHistoryLayout(
    [{ width: 1, height: 1, layers: 1 }],
    1,
    words,
    true
  );
  const settings = structuredClone(testSettings);
  settings.rayBudget.enabled = true;
  settings.reprojection.secondaryPlanes = true;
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

  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const output = gpu.createStorageBuffer(
    cases * stride * 4,
    'Patch presentation',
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
      ${sampleHistoryTypes(1, 1, false, true, false, layout)}
      ${sparseSampleCodec('auxSparse', words)}
      const CACHE_SOURCE_COUNT=1u;
      const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,1,1));
      ${bindings.bindVarBuffer('storage', 'output:array<f32>', output)}
      var<private> cacheWeight:f32;var<private> cacheObservationWeight:f32;var<private> cacheSum:vec3f;
      var<private> raw:array<u32,${words}>;
      fn cacheCurrent(i:u32)->HistorySample{return auxSparseDecode(raw);}
      fn patchUV(p:vec3f,f:u32,o:u32)->vec2f{return vec2f(0);}
      // Hold the regression likelihood at one to isolate evidence weighting.
      fn patchRegression(s:HistorySample,uv:vec2f,w:vec3f,o:bool)->vec4f{
        let correction=select(0.,s.patchCov[54],s.directionUpdates>=2u);
        return vec4f(s.contribution+vec3f(correction),1.);
      }
      ${['patchSupports', 'patchEyeDirection', 'directionalEligible', 'patchPresentation', 'cachePresentationSample', 'cacheDirectionalAdd'].map((n) => declaration(source, n)).join('\n')}
      @compute @workgroup_size(1)fn main(@builtin(global_invocation_id) id:vec3u){
        var sample:HistorySample;
        sample.directionOutgoing=vec3f(0,0,1);sample.directionPDF=-1.;
        sample.directionDirect=vec3f(1,2,3);sample.directionTransport=vec3f(1);
        sample.patchGain=vec3f(.5);sample.patchCov[54]=2.;sample.directionUpdates=3u;
        if id.x==1u{sample.directionOutgoing=vec3f(1,0,0);}
        if id.x==2u{sample.directionPDF=1.;sample.directionOutgoing=normalize(vec3f(.1,0,1));}
        if id.x==3u{sample.directionUpdates=0u;}
        raw=auxSparseEncode(sample);
        let decoded=cachePresentationSample(0u);
        cacheDirectionalAdd(decoded);
        let at=id.x*${stride}u;
        for(var i=0u;i<3u;i++){output[at+i]=cacheSum[i];}
        output[at+3u]=cacheObservationWeight;output[at+4u]=cacheWeight;output[at+5u]=decoded.patchCov[54];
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
    expect(Array.from(values)).toEqual([
      9, 12, 15, 3, 1, 2, 0, 0, 0, 0, 0, 2, 9, 12, 15, 3, 1, 2, 2, 3, 4, 1, 1,
      2,
    ]);
    expect(errors).toEqual([]);
    read.unmap();
  } finally {
    if (read.mapState === 'mapped') read.unmap();
    read.destroy();
    output.destroy();
    gpu.dispose();
  }
}, 60000);
