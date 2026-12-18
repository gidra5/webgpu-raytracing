import { createMemo, createSignal, onCleanup, type Accessor } from 'solid-js';
import { shutterWGSL } from './shaders/shutter';
import type { ShutterSampling } from './motionExposure';
import type { mat4 } from 'gl-matrix';
import type { GPUContext, PipelineBuilder } from './gpu';
import type { RendererSettings } from './store';
import {
  motionBlurShader,
  motionCorrectionShader,
  motionResolveShader,
} from './shaders/motionBlur';

/** Frozen motion-vector control variate plus independent shutter-time paths. */
export function createMotionBlur(
  gpu: GPUContext,
  settings: RendererSettings,
  input: Accessor<{ texture: GPUTexture; normalized: boolean }>,
  geometry: {
    models: GPUBuffer;
    shader: (builder: PipelineBuilder, previousModels: GPUBuffer) => string;
  },
  traceShader?: (builder: PipelineBuilder) => string
) {
  const dimensions = createMemo(
    () => {
      const t = input().texture;
      return {
        width: t.width,
        height: t.height,
        depthOrArrayLayers: t.depthOrArrayLayers,
      };
    },
    undefined,
    {
      equals: (a, b) =>
        !!a &&
        a.width === b.width &&
        a.height === b.height &&
        a.depthOrArrayLayers === b.depthOrArrayLayers,
    }
  );
  const data = createMemo(
    (
      previous:
        | {
            vectors: GPUTexture;
            proxy: GPUTexture;
            output?: GPUTexture;
            sample?: GPUTexture;
            residual?: GPUBuffer;
            models: GPUBuffer;
            frame: GPUBuffer;
            view?: GPUBuffer;
            tiles?: GPUBuffer;
            tileData: Uint32Array;
            stride: number;
            valid: boolean;
          }
        | undefined
    ) => {
      const size = dimensions();
      JSON.stringify(settings.camera);
      const sampled = settings.motionBlur.sampleTrue;
      if (previous) destroy(previous);
      if (!settings.motionBlur.enabled) return undefined;
      const texture = (label: string) =>
        gpu.tagResource(
          gpu.createTexture(size, {
            label,
            usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
          }),
          'frameImages'
        );
      const uniform = (size: number, label: string) =>
        gpu.tagResource(gpu.createUniformBuffer(size, label), 'frameImages');
      const stride = gpu.device.limits.minUniformBufferOffsetAlignment;
      const columns = Math.ceil(size.width / 64),
        rows = Math.ceil(size.height / 64);
      const tileData = new Uint32Array(
        sampled ? (columns * rows * stride) / 4 : 0
      );
      for (let y = 0; y < rows && sampled; y++)
        for (let x = 0; x < columns; x++) {
          const at = ((y * columns + x) * stride) / 4;
          tileData[at + 2] = x * 64;
          tileData[at + 3] = y * 64;
        }
      return {
        vectors: texture('Motion blur vectors'),
        proxy: texture(
          sampled ? 'Motion blur approximation' : 'Motion blur output'
        ),
        output: sampled ? texture('Motion blur output') : undefined,
        sample: sampled ? texture('Motion blur shutter sample') : undefined,
        residual: sampled
          ? gpu.tagResource(
              gpu.createStorageBuffer(
                size.width * size.height * size.depthOrArrayLayers * 16,
                'Motion blur residual',
                GPUBufferUsage.COPY_SRC
              ),
              'frameImages'
            )
          : undefined,
        models: gpu.tagResource(
          gpu.createStorageBuffer(
            geometry.models.size,
            'Motion blur previous instances',
            GPUBufferUsage.COPY_DST
          ),
          'frameImages'
        ),
        frame: uniform(16, 'Motion blur frame'),
        view: sampled ? uniform(160, 'Motion blur sampled camera') : undefined,
        tiles: sampled
          ? uniform(tileData.byteLength, 'Motion blur trace tiles')
          : undefined,
        tileData,
        stride,
        valid: false,
      };
    }
  );
  function destroy(d: Record<string, unknown>) {
    for (const value of Object.values(d))
      if (value && typeof value === 'object' && 'destroy' in value)
        (value as GPUBuffer | GPUTexture).destroy();
  }
  const [traceReady, setTraceReady] = createSignal(false);
  const pipelines = createMemo(
    (previous: ReturnType<GPUContext['computePipeline']>[] | undefined) => {
      const d = data();
      if (!d) return [];
      const source = input();
      const viewport = `const viewport=vec2u(${source.texture.width},${source.texture.height});`;
      const frame = `struct MotionBlurFrame{valid:u32,time:f32,index:u32,vectorScale:f32}`;
      const common = (x: PipelineBuilder) =>
        `${viewport}\n${frame}\n${x.bindVarBuffer('uniform', 'motionFrame:MotionBlurFrame', d.frame)}`;
      const sourceBindings = (x: PipelineBuilder) =>
        `${x.bindStorageTexture('inputImage', 'read-only', source.texture, true)}\n${x.bindStorageTexture('motionImage', 'read-only', d.vectors, true)}`;
      const result = [
        gpu.computePipeline(
          {
            shader: (x) => `
        ${common(x)}
        ${x.bindStorageTexture('motionImage', 'write-only', d.vectors, true)}
        ${geometry.shader(x, d.models)}
        @compute @workgroup_size(8,8)
        fn main(@builtin(global_invocation_id) id:vec3u) {
          if any(id.xy>=viewport){return;}
          textureStore(motionImage,vec2i(id.xy),id.z,motionVector(vec2i(id.xy),id.z,motionFrame.valid!=0u));
        }
      `,
          },
          previous?.[0]?.pipeline
        ),
        gpu.computePipeline(
          {
            shader: (x) => `
        ${common(x)}\n${sourceBindings(x)}
        ${x.bindStorageTexture('outputImage', 'write-only', d.proxy, true)}
        ${motionBlurShader(settings.motionBlur, source.normalized)}
      `,
          },
          previous?.[1]?.pipeline
        ),
      ];
      if (d.sample) {
        result.push(
          gpu.computePipeline(
            {
              shader: (x) => `
        ${common(x)}\n${sourceBindings(x)}
        ${x.bindStorageTexture('trueImage', 'read-only', d.sample, true)}
        ${x.bindVarBuffer('storage', 'motionResidual:array<vec4f>', d.residual)}
        ${motionCorrectionShader(settings.motionBlur, source.normalized)}
      `,
            },
            previous?.[2]?.pipeline
          )
        );
        result.push(
          gpu.computePipeline(
            {
              shader: (x) => `
          ${common(x)}
          ${x.bindStorageTexture('proxyImage', 'read-only', d.proxy, true)}
          ${x.bindVarBuffer('read-only-storage', 'motionResidual:array<vec4f>', d.residual)}
          ${x.bindStorageTexture('outputImage', 'write-only', d.output, true)}
          ${motionResolveShader(settings.motionBlur)}
        `,
            },
            previous?.[3]?.pipeline
          )
        );
        if (traceShader && traceReady())
          result.push(
            gpu.computePipeline(
              {
                shader: (x) => `
        ${viewport}
        ${traceShader(x)}
        ${shutterWGSL}
        ${x.bindVarBuffer('uniform', 'shutter:ShutterCamera', d.view)}
        ${x.bindStorageTexture('trueImage', 'write-only', d.sample, true)}
        struct MotionTraceFrame{seed:u32,time:f32,offset:vec2u}
        ${x.bindGroup()}
        ${x.bindVarBuffer('uniform', 'motionTrace:MotionTraceFrame', d.tiles, { size: 16, dynamic: true })}
        @compute @workgroup_size(8,8)
        fn main(@builtin(global_invocation_id) id:vec3u) {
          let p=id.xy+motionTrace.offset;if any(p>=viewport){return;}
          if !selectExposure(shutter,p.x+viewport.x*(p.y+viewport.y*id.z),motionTrace.time){return;}
          textureStore(trueImage,vec2i(p),id.z,vec4f(trueMotionSample(p,id.z,motionTrace.seed),shutterTime));
        }
      `,
              },
              previous?.[4]?.pipeline
            )
          );
      }
      return result;
    }
  );
  const dispatch = (encoder: GPUCommandEncoder, index: number) => {
    const pipeline = pipelines()[index],
      size = dimensions();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pass.setBindGroup(0, pipeline.bindGroups[0]);
      pass.dispatchWorkgroups(
        Math.ceil(size.width / 8),
        Math.ceil(size.height / 8),
        size.depthOrArrayLayers
      );
    });
  };
  onCleanup(() => {
    const d = data();
    if (d) destroy(d);
  });
  return {
    prepareTrace: () => setTraceReady(true),
    output: () => data()?.output ?? data()?.proxy,
    sampleTexture: () => data()?.sample,
    encode(encoder: GPUCommandEncoder, vectorScale = 1) {
      const d = data();
      if (!d) return;
      const frame = new ArrayBuffer(16);
      new Uint32Array(frame)[0] = Number(d.valid);
      new Float32Array(frame)[3] = vectorScale;
      gpu.writeBuffer(d.frame, 0, frame);
      if (vectorScale !== 0) dispatch(encoder, 0);
      dispatch(encoder, 1);
      if (d.output)
        encoder.copyTextureToTexture(
          { texture: d.proxy },
          { texture: d.output },
          dimensions()
        );
      encoder.copyBufferToBuffer(geometry.models, d.models);
      d.valid = true;
    },
    encodeTrace(
      encoder: GPUCommandEncoder,
      time: number,
      view: mat4,
      seed: number,
      sampling?: ShutterSampling
    ) {
      setTraceReady(true);
      const d = data(),
        pipeline = pipelines()[4];
      if (!d?.sample || !pipeline) return;
      const pose = new Float32Array(40);
      pose.set(view);
      if (sampling) {
        const { camera, stream, cohort, strata } = sampling;
        pose.set(
          [
            sampling.center ?? 0,
            sampling.duration ?? 0,
            sampling.interval?.segments ?? 1,
            sampling.interval?.padding ?? 0,
          ],
          32
        );
        new Uint32Array(pose.buffer).set(
          [sampling.interval ? 3 : camera ? 1 : 2, stream, cohort, strata],
          36
        );
        if (camera) {
          pose.set(camera.from.orientation, 16);
          pose.set(camera.to.orientation, 20);
          pose.set(camera.from.position, 24);
          pose.set(
            camera.to.position.map((x, i) => x - camera.from.position[i]),
            28
          );
          pose[31] = camera.span;
        }
      }
      gpu.writeBuffer(d.view, 0, pose);
      const floats = new Float32Array(d.tileData.buffer);
      for (let i = 0; i < d.tileData.length; i += d.stride / 4) {
        d.tileData[i] = seed;
        floats[i + 1] = time;
      }
      gpu.writeBuffer(d.tiles, 0, d.tileData);
      for (let tile = 0; tile < d.tileData.byteLength / d.stride; tile++)
        gpu.computePass(encoder, {}, (pass) => {
          pass.setPipeline(pipeline.pipeline);
          pass.setBindGroup(0, pipeline.bindGroups[0]);
          pass.setBindGroup(1, pipeline.bindGroups[1], [tile * d.stride]);
          pass.dispatchWorkgroups(8, 8, dimensions().depthOrArrayLayers);
        });
    },
    encodeSample(encoder: GPUCommandEncoder, time: number, index: number) {
      const d = data();
      if (!d?.sample) return;
      const frame = new ArrayBuffer(8);
      new Float32Array(frame)[0] = time;
      new Uint32Array(frame)[1] = index;
      gpu.writeBuffer(d.frame, 4, frame);
      dispatch(encoder, 2);
      dispatch(encoder, 3);
    },
  };
}
