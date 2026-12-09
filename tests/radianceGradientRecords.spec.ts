import { expect, it } from 'vitest';
import { makeShaderDataDefinitions } from 'webgpu-utils';
import { createGPU } from '../src/gpu';
import {
  sparseHistoryLayout,
  sparseRecordFields,
  sparseSampleCodec,
} from '../src/sparseHistory';
import { sampleHistoryTypes } from '../src/shaders/sampleHistory';
import {
  cacheRecordWords,
  createAppState,
  defaultSettings,
  normalizeSettings,
  ProjectionType,
  SampleRetention,
  usesRadianceGradients,
} from '../src/store';
import { raySchedulerActive } from '../src/rays/settings';

const variants = [9, 10, 13, 14, 15, 16, 19, 20];

it('keeps geometry and GI offsets stable in legacy and gradient records', () => {
  for (const words of variants) {
    const fields = sparseRecordFields(words),
      gradients = words > 14,
      base = words - (gradients ? 6 : 0),
      gi = base >= 13,
      priority = base === 10 || base === 14;
    expect(fields).toEqual({
      gi,
      priority,
      state: 9 + Number(priority),
      flags: 11 + Number(priority),
      error: 12 + Number(priority),
      gradients,
      gradient: base,
    });
  }
});

it('declares gradient members only in extended logical records', () => {
  for (const words of variants) {
    const { gi, priority, gradients } = sparseRecordFields(words);
    const layout = sparseHistoryLayout(
        [{ width: 1, height: 1, layers: 1 }],
        1,
        words
      ),
      definitions = makeShaderDataDefinitions(
        sampleHistoryTypes(
          1,
          1,
          false,
          0,
          gi ? {} : undefined,
          false,
          true,
          priority,
          layout
        )
      );
    expect(
      'radianceGradientU' in definitions.structs.HistorySample.fields
    ).toBe(gradients);
    expect(
      'radianceGradientV' in definitions.structs.HistorySample.fields
    ).toBe(gradients);
  }
});

it('rebuilds only actual record-stride transitions while keeping budget and reconstruction edits continuous', () => {
  const state = createAppState();
  try {
    state.setSettings({
      rayBudget: { enabled: true },
      reprojection: { enabled: true, secondaryPlanes: true },
      motionBlur: { enabled: false },
      camera: {
        circleOfConfusion: 0,
        projectionType: ProjectionType.Perspective,
      },
    });
    const initial = state.runtime.historyRevision;
    state.setSettings({
      rayBudget: {
        ...state.store.rayBudget,
        fixed: state.store.rayBudget.fixed + 7,
      },
    });
    expect(state.runtime.historyRevision).toBe(initial);
    state.setSettings({ reconstructionOptions: { uvGradientFill: true } });
    expect(state.runtime.historyRevision).toBe(initial);
    expect(state.setSettings({ rayBudget: { enabled: false } })).toBe(
      'resources'
    );
    expect(state.runtime.historyRevision).toBe(initial + 1);
    state.setSettings({
      rayBudget: {
        ...state.store.rayBudget,
        fixed: state.store.rayBudget.fixed + 11,
      },
    });
    expect(state.runtime.historyRevision).toBe(initial + 1);
    expect(state.setSettings({ rayBudget: { enabled: true } })).toBe(
      'resources'
    );
    expect(state.runtime.historyRevision).toBe(initial + 2);
  } finally {
    state.disposeState();
  }
});

it('scopes gradient payloads to the adaptive cache independently of the reconstruction toggle', () => {
  const adaptive = normalizeSettings(defaultSettings, {
    rayBudget: { enabled: true },
    reprojection: {
      enabled: true,
      secondaryPlanes: true,
      secondaryViews: true,
    },
    camera: {
      projectionType: ProjectionType.Perspective,
      circleOfConfusion: 0,
    },
    motionBlur: { enabled: false },
    gBuffer: { policy: SampleRetention.KeepFirst },
    gi: { enabled: true },
  });
  expect(usesRadianceGradients(adaptive)).toBe(true);
  expect(raySchedulerActive(adaptive)).toBe(true);
  expect(cacheRecordWords(adaptive)).toBe(19);
  expect(
    cacheRecordWords(
      normalizeSettings(adaptive, {
        reconstructionOptions: { uvGradientFill: true },
        gBuffer: { policy: SampleRetention.UniformReservoir },
      })
    )
  ).toBe(20);
  expect(
    cacheRecordWords(normalizeSettings(adaptive, { gi: { enabled: false } }))
  ).toBe(15);
  for (const patch of [
    { rayBudget: { enabled: false } },
    { reprojection: { secondaryPlanes: false, secondaryViews: false } },
    { camera: { circleOfConfusion: 0.1 } },
    { camera: { projectionType: ProjectionType.Orthographic } },
    { motionBlur: { enabled: true } },
  ]) {
    const compatibility = normalizeSettings(adaptive, patch);
    expect(usesRadianceGradients(compatibility)).toBe(false);
    expect(raySchedulerActive(compatibility)).toBe(false);
    expect(cacheRecordWords(compatibility)).toBe(13);
  }
});

it('round-trips signed RGB gradients while legacy codecs produce zero derivatives', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!),
    output = gpu.device.createBuffer({
      size: variants.length * 20 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    }),
    read = gpu.device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  try {
    const pipeline = gpu.computePipeline({
      shader: (x) => `
      struct GIState{updates:u32,lastUpdate:u32,owner:u32,flags:u32}
      struct HistorySample{position:vec3f,faceIdx:u32,contribution:vec3f,objectIdx:u32,birth:u32,priority:u32,weight:f32,frontFace:u32,gi:GIState,giError:f32,radianceGradientU:vec3f,radianceGradientV:vec3f}
      ${x.bindVarBuffer('storage', 'output:array<u32>', output)}
      ${variants.map((words) => sparseSampleCodec('codec' + words, words)).join('\n')}
      @compute @workgroup_size(1) fn main(){
        var sample:HistorySample;sample.position=vec3f(1,2,3);sample.faceIdx=17u;sample.contribution=vec3f(4,5,6);sample.objectIdx=23u;sample.birth=31u;sample.priority=41u;sample.weight=1.;sample.frontFace=1u;sample.gi=GIState(47u,53u,0u,59u);sample.giError=.125;
        sample.radianceGradientU=vec3f(-1.25,2.5,-3.75);sample.radianceGradientV=vec3f(4.5,-5.25,6.75);
        ${variants.map((words, index) => `{let decoded=codec${words}Decode(codec${words}Encode(sample));let encoded=codec20Encode(decoded);for(var k=0u;k<20u;k++){output[${index * 20}u+k]=encoded[k];}}`).join('\n')}
      }`,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, index) =>
        pass.setBindGroup(index, group)
      );
      pass.dispatchWorkgroups(1);
    });
    encoder.copyBufferToBuffer(output, read);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const raw = new Uint32Array(read.getMappedRange()),
      values = new Float32Array(raw.buffer);
    for (const [index, words] of variants.entries()) {
      const at = index * 20,
        fields = sparseRecordFields(words);
      expect(Array.from(values.slice(at, at + 3))).toEqual([1, 2, 3]);
      expect(raw[at + 3]).toBe(17);
      expect(Array.from(values.slice(at + 4, at + 7))).toEqual([4, 5, 6]);
      expect(raw[at + 7]).toBe((23 | 0x80000000) >>> 0);
      expect(raw[at + 8]).toBe(31);
      expect(raw[at + 9]).toBe(fields.priority ? 41 : 0);
      expect(Array.from(raw.slice(at + 10, at + 13))).toEqual(
        fields.gi ? [47, 53, 59] : [0, 0, 0]
      );
      expect(values[at + 13]).toBe(fields.gi ? 0.125 : 0);
      expect(Array.from(values.slice(at + 14, at + 20))).toEqual(
        fields.gradients
          ? [-1.25, 2.5, -3.75, 4.5, -5.25, 6.75]
          : [0, 0, 0, 0, 0, 0]
      );
    }
    read.unmap();
  } finally {
    output.destroy();
    read.destroy();
    gpu.dispose();
  }
});
