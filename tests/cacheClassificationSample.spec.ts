import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { defaultSettings } from '../src/store';
import {
  sparseHistoryLayout,
  sparseRecordFields,
  sparseSampleCodec,
} from '../src/sparseHistory';
import { sampleHistoryTypes } from '../src/shaders/sampleHistory';
import secondaryCacheShader from '../src/shaders/secondaryCache';

function declaration(source: string, name: string) {
  const start = source.indexOf(`fn ${name}(`);
  if (start < 0) throw Error('Missing production helper ' + name);
  let end = source.indexOf('{', start) + 1,
    depth = 1;
  while (depth && end < source.length) {
    if (source[end] === '{') depth++;
    else if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(start, end);
}

it.each([82, 169])(
  'classifies header-only physical records identically to full records (%s words)',
  async (words) => {
    const fields = sparseRecordFields(words);
    const layout = sparseHistoryLayout(
      [{ width: 1, height: 1, layers: 1 }],
      3,
      words,
      true
    );
    const settings = structuredClone(defaultSettings);
    settings.gi.enabled = false;
    settings.directionalSamples = true;
    settings.gBuffer.layers = 1;
    const shader = secondaryCacheShader(
      settings,
      {
        primaryLayout: layout,
        sparseLayout: layout,
        slots: 0,
        sourceSlots: 5,
        offerPrimary: 0,
        offerSlots: 3,
        metadataPrimary: 1,
        metadataAuxiliary: 0,
        metadataSlots: 4,
        freshSlots: 2,
        primaryFresh: 2,
        queueSlots: 0,
        recordWords: words,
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
    );
    const helpers = [
      'directionalSameView',
      'directionalEligibility',
      'directionalEligible',
      'directionalHasCurrentDirect',
      'rescueObservationValid',
      'cacheClassificationSample',
      'rescueClassifySample',
    ]
      .map((name) => declaration(shader, name))
      .join('\n');
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const cases = 15,
      stride = 12;
    const output = gpu.createStorageBuffer(
      (cases * stride + 1) * 4,
      'Classification prefix differential',
      GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    );
    const readback = gpu.device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const inverse = gpu.device.createBuffer({
      size: 4,
      usage: GPUBufferUsage.STORAGE,
    });
    const errors: string[] = [];
    gpu.device.addEventListener('uncapturederror', (event) =>
      errors.push(event.error.message)
    );
    try {
      const pipeline = gpu.computePipeline({
        shader: (bindings) => `
      ${sampleHistoryTypes(1, 3, false, 0, undefined, false, true, false, layout)}
      ${sparseSampleCodec('auxSparse', words)}
      const CACHE_NONE=0xffffffffu;const CACHE_SOURCE_COUNT=3u;
      const viewport=vec2u(1);const viewportf=vec2f(1);
      const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,1,1));
      struct Face{materialIdx:u32}const faces=array<Face,1>(Face(0u));
      struct Material{metallic:f32,roughness:f32,transmission:f32,textureLayers:vec4i}
      var<private> materials:array<Material,1>;
      struct Frame{counter:u32}var<private> frame:Frame;var<private> counter:u32;
      struct Input{inverse:array<atomic<u32>,1>}
      ${bindings.bindVarBuffer('storage', 'result:array<u32>', output)}
      ${bindings.bindVarBuffer('storage', 'rescueInput:Input', inverse)}
      var<private> pointWords:array<u32,${words}>;
      var<private> fresh:HistorySample;
      var<private> cacheBoundPoint:u32;var<private> cacheBoundSource:u32;var<private> cacheBoundCurrent:bool;
      var<private> loads:u32;var<private> handles:u32;var<private> fallbacks:u32;var<private> destination:u32;
      fn pointPoolLoad(at:u32)->u32{loads++;return pointWords[at];}
      fn pointPoolRecordWord(point:u32,field:u32)->u32{return pointPoolLoad(point*${words}u+field);}
      fn pointPoolReadRecord(point:u32,count:u32)->array<u32,${words}>{var raw:array<u32,${words}>;for(var k=0u;k<min(count,${words}u);k++){raw[k]=pointPoolLoad(point*${words}u+k);}return raw;}
      fn cachePointHandle(source:u32,current:bool)->u32{handles++;return select(1u,0u,source==0u);}
      fn cacheCurrent(source:u32)->HistorySample{fallbacks++;return fresh;}
      fn connectionPending(c:SpecularConnection)->bool{return c.state!=0u&&(c.state&0xc0000000u)==0u;}
      // Distinguish both optical payload shapes and inspect the last word, so
      // dropping any portion of the model changes classification eligibility.
      fn opticalCanReproject(s:HistorySample,p:vec3f,outgoing:vec3f)->bool{
        let curved=s.optical.signature==17u&&s.optical.event==1u&&s.optical.data[0]==91u;
        let planar=s.optical.signature==0x80000001u&&s.optical.event==3u&&s.optical.data[0]==73u;
        return (curved||planar)&&s.optical.radius==.25&&s.optical.data[83]==97u;
      }
      fn projectHistorySample(s:HistorySample)->vec3f{return vec3f(s.position.xy+.5,1);}
      fn visibleSampleLayer(s:HistorySample,old:u32)->u32{return select(1u,0u,s.frontFace==1u);}
      fn visibleSampleLayerGeometry(s:HistorySample,old:u32)->u32{return visibleSampleLayer(s,old);}
      fn rescueSetValue(index:u32,value:u32){destination=value;}
      ${helpers}
      fn classify(s:HistorySample)->vec2u{
        destination=CACHE_NONE;atomicStore(&rescueInput.inverse[0],0u);
        rescueClassifySample(s,1u,1u,true);
        return vec2u(destination,atomicLoad(&rescueInput.inverse[0]));
      }
      @compute @workgroup_size(1)fn main(){
        for(var test=0u;test<${cases}u;test++){
          materials[0]=Material(.5,.25,0.,vec4i(-1));
          var s:HistorySample;s.birth=3u;s.frontFace=1u;s.directionPDF=-1.;
          s.direction=vec3f(0,0,1);s.directionOutgoing=vec3f(0,0,1);s.contribution=vec3f(1,2,3);
          s.radianceGradientU=vec3f(7);s.radianceGradientV=vec3f(8);s.radianceHessianUU=vec3f(9);
          s.optical.signature=17u;s.optical.radius=.25;s.optical.event=1u;s.optical.data[0]=91u;s.optical.data[83]=97u;
          if test==1u{s.directionPDF=1.;s.directionOutgoing=vec3f(1,0,0);}
          if test==2u||test==3u||test==4u||test==5u||test==10u||test==11u||test==12u||test==13u{s.directionOutgoing=vec3f(1,0,0);}
          if test==3u{s.optical.signature=0x80000001u;s.optical.event=3u;s.optical.data[0]=73u;}
          if test==4u{s.optical.signature=0u;}
          if test==5u{s.connection.state=1u;}
          if test==6u{s.contribution.x=bitcast<f32>(result[${cases * stride}u]);}
          if test==7u{s.birth=0u;}
          if test==8u{s.position.x=2.;s.directionOutgoing=normalize(viewMatrix[3].xyz-s.position);}
          if test==9u{s.frontFace=0u;}
          if test==10u{s.optical.data[83]=0u;}
          if test==14u{s=HistorySample();}
          pointWords=auxSparseEncode(s);let full=auxSparseDecode(pointWords);fresh=full;
          cacheBoundPoint=0u;cacheBoundSource=0u;cacheBoundCurrent=false;
          var source=select(1u,0u,test==14u);
          if test==11u||test==12u{source=select(1u,0x80000000u,test==12u);cacheBoundPoint=1u;cacheBoundSource=source;cacheBoundCurrent=true;}
          if test==13u{source=CACHE_SOURCE_COUNT+1u;}
          loads=0u;handles=0u;fallbacks=0u;
          let partial=cacheClassificationSample(source);
          let wordsLoaded=loads;let lookups=handles;let fallbackCalls=fallbacks;
          let fullEligible=directionalEligible(full);let partialEligible=directionalEligible(partial);
          let reference=classify(full);let actual=classify(partial);let at=test*${stride}u;
          result[at]=u32(fullEligible);result[at+1u]=u32(partialEligible);
          result[at+2u]=reference.x;result[at+3u]=actual.x;result[at+4u]=reference.y;result[at+5u]=actual.y;
          result[at+6u]=wordsLoaded;result[at+7u]=lookups;result[at+8u]=fallbackCalls;
          result[at+9u]=u32(any(partial.radianceGradientU!=vec3f(0))||any(partial.radianceHessianUU!=vec3f(0)));
          result[at+10u]=u32(all(abs(partial.contribution)<vec3f(3.402823e38)));result[at+11u]=partial.birth;
        }
      }`,
      });
      // Nonfinite fixtures must be supplied at runtime; WGSL rejects a
      // constant expression that attempts to construct a NaN.
      gpu.device.queue.writeBuffer(
        output,
        cases * stride * 4,
        new Uint32Array([0x7fc00000])
      );
      // The classifier's real atomic count is independently reset for each path.
      try {
        const encoder = gpu.device.createCommandEncoder();
        gpu.computePass(encoder, {}, (pass) => {
          pass.setPipeline(pipeline.pipeline);
          pipeline.bindGroups.forEach((group, i) =>
            pass.setBindGroup(i, group)
          );
          pass.dispatchWorkgroups(1);
        });
        encoder.copyBufferToBuffer(output, readback);
        gpu.device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        const data = new Uint32Array(readback.getMappedRange());
        expect(errors).toEqual([]);
        const needsOptics = new Set([2, 3, 4, 10, 11, 12]);
        const opticalAccepted = new Set([2, 3, 11, 12, 13]);
        for (let test = 0; test < cases; test++) {
          const actual = Array.from(
            data.slice(test * stride, (test + 1) * stride)
          );
          expect(actual[1], 'eligibility fixture ' + test).toBe(actual[0]);
          expect(actual[3], 'destination fixture ' + test).toBe(actual[2]);
          expect(actual[5], 'count fixture ' + test).toBe(actual[4]);
          const eligible =
            [0, 1, 6, 7, 8, 9].includes(test) ||
            (!!fields.optical && opticalAccepted.has(test));
          expect(actual[0], 'expected eligibility fixture ' + test).toBe(
            Number(eligible)
          );
          const visible = eligible && ![6, 7, 8, 9].includes(test);
          expect(actual[2]).toBe(visible ? 0 : 0xffffffff);
          expect(actual[4]).toBe(visible ? (test === 1 ? 0x80000001 : 1) : 0);
          expect(actual[6]).toBe(
            test >= 13
              ? 0
              : !!fields.optical && needsOptics.has(test)
                ? fields.gradient
                : fields.optical || fields.gradient
          );
          expect(actual[7]).toBe(
            test === 11 || test === 12 || test === 13 ? 0 : 1
          );
          expect(actual[8]).toBe(Number(test === 13));
          expect(actual[9]).toBe(Number(test === 13));
          expect(actual[10]).toBe(Number(test !== 6));
          expect(actual[11]).toBe(test === 7 || test === 14 ? 0 : 3);
        }
      } finally {
        inverse.destroy();
      }
    } finally {
      inverse.destroy();
      readback.unmap();
      readback.destroy();
      output.destroy();
      gpu.dispose();
    }
  }
);
