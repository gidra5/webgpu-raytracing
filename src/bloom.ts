import { createMemo, onCleanup, type Accessor } from 'solid-js';
import type { GPUContext, PipelineBuilder } from './gpu';
import { BloomEstimator, type RendererSettings } from './store';
import { createAperture, type ApertureResources } from './aperture';
import {
  bloomReprojectionTypes,
  bloomReprojectionShader,
  stationaryBloomMapping,
} from './shaders/bloomReprojection';
import {
  bloomLayout,
  bloomCommon,
  bloomSamplingTree,
  bloomCandidates,
  bloomResolve,
} from './shaders/bloom';

/** Screen-space HDR convolution with current-radiance reservoir reevaluation. */
export function createBloom(
  gpu: GPUContext,
  settings: RendererSettings,
  input: Accessor<{ texture: GPUTexture; normalized: boolean }>,
  historyIndex: Accessor<number>,
  aperture: ApertureResources = createAperture(gpu, settings),
  reprojection?: { shader: (builder: PipelineBuilder) => string }
) {
  const resetKey = createMemo(() =>
    JSON.stringify({
      bloom: { ...settings.bloom, strength: undefined },
      camera: {
        ...settings.camera,
        speed: undefined,
        runSpeed: undefined,
        sensitivity: undefined,
      },
      radiance: {
        shadingModel: settings.shadingModel,
        skybox: settings.skybox,
        environmentIntensity: settings.environmentIntensity,
        sunIntensity: settings.sunIntensity,
        sunDirection: settings.sunDirection,
      },
    })
  );
  const dimensions = createMemo(
    () => {
      const { texture, normalized } = input();
      return {
        width: texture.width,
        height: texture.height,
        depthOrArrayLayers: texture.depthOrArrayLayers,
        reconstructed: normalized ? texture : undefined,
      };
    },
    undefined,
    {
      equals: (a, b) =>
        !!a &&
        a.width === b.width &&
        a.height === b.height &&
        a.depthOrArrayLayers === b.depthOrArrayLayers &&
        a.reconstructed === b.reconstructed,
    }
  );
  const data = createMemo(
    (
      previous:
        | {
            weights: GPUBuffer;
            candidates: GPUTexture;
            history: GPUTexture[];
            reservoirs: GPUTexture[];
            frame: GPUBuffer;
            layout: ReturnType<typeof bloomLayout>;
          }
        | undefined
    ) => {
      // Parameter/input changes invalidate only bloom's history.
      resetKey();
      aperture.data();
      const size = dimensions();
      settings.reconstruction;
      JSON.stringify(settings.reconstructionOptions);
      if (previous) {
        previous.weights.destroy();
        previous.candidates.destroy();
        previous.history.forEach((t) => t.destroy());
        previous.reservoirs.forEach((t) => t.destroy());
        previous.frame.destroy();
      }
      if (!settings.bloom.enabled) return undefined;
      const { width, height, depthOrArrayLayers } = size;
      const layout = bloomLayout(width, height, depthOrArrayLayers);
      const texture = (label: string) =>
        gpu.tagResource(
          gpu.createTexture(
            { width, height, depthOrArrayLayers },
            {
              label,
              usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
            }
          ),
          'frameImages'
        );
      return {
        weights: gpu.tagResource(
          gpu.createStorageBuffer(layout.bytes, 'Bloom luminance pyramid'),
          'frameImages'
        ),
        candidates: texture('Bloom candidates'),
        history: [texture('Bloom history 0'), texture('Bloom history 1')],
        reservoirs:
          settings.bloom.estimator === BloomEstimator.ReservoirPSF &&
          settings.bloom.temporalReuse
            ? [texture('Bloom reservoir 0'), texture('Bloom reservoir 1')]
            : [],
        frame: gpu.tagResource(
          gpu.createUniformBuffer(16, 'Bloom frame'),
          'frameImages'
        ),
        layout,
      };
    }
  );
  // The image alternates each frame; track dimensions/options without depending
  // on that alternation, so resource/history lifetimes are stable.
  const pipelines = createMemo(
    (previous: ReturnType<GPUContext['computePipeline']>[] | undefined) => {
      const d = data();
      if (!d) return [];
      const source = input();
      const options = settings.bloom;
      const { width, height } = source.texture;
      const viewport = `const viewport=vec2u(${width},${height});`;
      const common = bloomCommon(
        options,
        source.normalized,
        aperture.data().factor
      );
      const apertureBindings = (x: PipelineBuilder) =>
        `${aperture.sampling(x)}\n${x.bindTexture('apertureSpectrum', 'unfilterable-float', aperture.data().spectrum)} `;
      const result: ReturnType<GPUContext['computePipeline']>[] = [];
      const add = (
        shader: Parameters<GPUContext['computePipeline']>[0]['shader']
      ) => {
        result.push(
          gpu.computePipeline({ shader }, previous?.[result.length]?.pipeline)
        );
      };
      d.layout.levels.forEach((level, index) => {
        const prev = d.layout.levels[index - 1];
        add(
          (x) => `
        ${x.bindVarBuffer('storage', 'weights:array<f32>', d.weights)}
        ${index === 0 ? `${x.bindStorageTexture('inputImage', 'read-only', source.texture, true)}\n${apertureBindings(x)}\n${viewport}\n${common}` : ''}
        @compute @workgroup_size(8,8)
        fn main(@builtin(global_invocation_id) id:vec3u) {
          if any(id.xy>=vec2u(${level.width},${level.height})){return;}
          var value=0.0;
          ${
            index === 0
              ? 'value=lum(source(vec2i(id.xy),id.z));'
              : `
          for(var i=0u;i<4u;i++) {
            let p=id.xy*2u+vec2u(i%2u,i/2u);
            if all(p<vec2u(${prev.width},${prev.height})) {
              value+=weights[${prev.offset}u+id.z*${prev.width * prev.height}u+p.y*${prev.width}u+p.x];
            }
          }`
          }
          weights[${level.offset}u+id.z*${level.width * level.height}u+id.y*${level.width}u+id.x]=value;
        }
      `
        );
      });
      const frame =
        'struct BloomFrame {seed:u32,reset:u32,motion:u32,padding:u32}';
      add(
        (x) => `
      ${x.bindStorageTexture('inputImage', 'read-only', source.texture, true)}
      ${apertureBindings(x)}
      ${x.bindStorageTexture('candidateImage', 'write-only', d.candidates, true)}
      ${d.reservoirs.length ? `${x.bindStorageTexture('previousReservoir', 'read-only', d.reservoirs[1 - historyIndex()], true)}\n${x.bindStorageTexture('currentReservoir', 'write-only', d.reservoirs[historyIndex()], true)}` : ''}
      ${x.bindVarBuffer('read-only-storage', 'weights:array<f32>', d.weights)}
      ${frame}
      ${x.bindVarBuffer('uniform', 'frame:BloomFrame', d.frame)}
      ${d.reservoirs.length && reprojection ? `${bloomReprojectionTypes}\n${reprojection.shader(x)}\n${bloomReprojectionShader(settings)}` : stationaryBloomMapping}
      ${viewport}\n${common}\n${bloomSamplingTree(d.layout.levels)}
      ${bloomCandidates(options)}
    `
      );
      add(
        (x) => `
      ${x.bindStorageTexture('inputImage', 'read-only', source.texture, true)}
      ${apertureBindings(x)}
      ${x.bindStorageTexture('candidateImage', 'read-only', d.candidates, true)}
      ${x.bindStorageTexture('previousBloom', 'read-only', d.history[1 - historyIndex()], true)}
      ${x.bindStorageTexture('outputBloom', 'write-only', d.history[historyIndex()], true)}
      ${frame}
      ${x.bindVarBuffer('uniform', 'frame:BloomFrame', d.frame)}
      ${viewport}\n${common}\n${bloomResolve(options)}
    `
      );
      return result;
    }
  );
  onCleanup(() => {
    const d = data();
    if (!d) return;
    d.weights.destroy();
    d.candidates.destroy();
    d.history.forEach((t) => t.destroy());
    d.reservoirs.forEach((t) => t.destroy());
    d.frame.destroy();
  });
  return {
    output: () => data()?.history[historyIndex()],
    encode(
      encoder: GPUCommandEncoder,
      seed: number,
      reset: boolean,
      motion = false
    ) {
      const d = data();
      if (!d) return;
      gpu.writeBuffer(
        d.frame,
        0,
        new Uint32Array([seed, Number(reset), Number(motion), 0])
      );
      pipelines().forEach((pipeline, index) => {
        const level = d.layout.levels[index];
        const width = level?.width ?? input().texture.width;
        const height = level?.height ?? input().texture.height;
        gpu.computePass(encoder, {}, (pass) => {
          pass.setPipeline(pipeline.pipeline);
          pass.setBindGroup(0, pipeline.bindGroups[0]);
          pass.dispatchWorkgroups(
            Math.ceil(width / 8),
            Math.ceil(height / 8),
            input().texture.depthOrArrayLayers
          );
        });
      });
    },
  };
}
