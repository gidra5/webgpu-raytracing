import { mat4, vec2 } from 'gl-matrix';
import { createGPU, type GPUContext, type PipelineBuilder } from './gpu';
import {
  appState,
  type AppState,
  type RendererSettings,
  Tonemapping,
  SkyboxType,
  BlitView,
  ShadingModel,
  ProjectionType,
} from './store';
import {
  createEffect,
  createMemo,
  createSignal,
  createRoot,
  onCleanup,
} from 'solid-js';
import rng from './shaders/rng';
import tonemapping from './shaders/tonemapping';
import { loadSkybox } from './scene/environment';
import { createSceneUploader } from './scene/upload';
import { uploadTextures } from './scene/textures';
import materialWGSL, { textureSamplingWGSL } from './shaders/materials';
import lightingWGSL from './shaders/lighting';
import type { SceneAsset } from './scene/gltf';
import double from './shaders/double';
import intervals from './shaders/intervals';
import rayIntersect from './shaders/rayIntersect';
import bvh from './shaders/bvh';
import reproject from './shaders/reprojection';
import pathtracing from './shaders/pathtracing';
import {
  sampleHistoryLayout,
  sampleHistoryTypes,
  validateSampleHistoryAllocation,
  SAMPLE_BYTES,
} from './shaders/sampleHistory';
import sampleResolve from './shaders/sampleResolve';
import utils from './shaders/utils';
import constants from './shaders/constants';
import raygen from './shaders/raygen';
import structs from './shaders/structs';
import face from './shaders/face';
import {
  PROJECT_GEOMETRY_WORKGROUP_SIZE,
  projectGeometryWGSL,
} from './shaders/projectGeometry';
import { depthBinFragmentWGSL } from './depthPeeling/shaders';
import { Iterator } from 'iterator-js';
import { facesBVH } from './bv';
export type CapturedFrame = {
  width: number;
  height: number;
  pixels: Uint8Array;
};
export type RetainedSample = {
  position: number[];
  contribution: number[];
  faceIdx: number;
  objectIdx: number;
  birth: number;
  identity: number;
  weight: number;
  frontFace: number;
};
export type SampleInspection = {
  capacity: number;
  samples: RetainedSample[];
  weightSum: number;
  mean: number[];
  luminanceVariance: number;
};

function validateFrameSize(
  gpu: GPUContext,
  canvas: HTMLCanvasElement,
  settings: RendererSettings
) {
  const scale = devicePixelRatio * settings.resolutionScale;
  const width = Math.max(1, Math.round(canvas.clientWidth * scale));
  const height = Math.max(1, Math.round(canvas.clientHeight * scale));
  validateSampleHistoryAllocation(
    width,
    height,
    settings.gBuffer.layers,
    settings.gBuffer.samples,
    settings.historyBudgetMiB,
    gpu.device.limits
  );
  return { width, height };
}

function createFramePipeline(
  gpu: GPUContext,
  canvas: HTMLCanvasElement,
  context: GPUCanvasContext,
  state: AppState,
  sceneGPU: Awaited<
    ReturnType<ReturnType<typeof createSceneUploader>['loadModelsToBuffers']>
  > &
    Awaited<
      ReturnType<
        ReturnType<typeof createSceneUploader>['loadMaterialsToBuffers']
      >
    > & { materialTexture: GPUTexture; environmentURL?: string }
) {
  const {
    computePass,
    createStorageBuffer,
    createTexture,
    createUniformBuffer,
    getTimestampHandler,
    reactiveComputePipeline,
    reactiveRenderPipeline,
    reactiveUniformBuffer,
    renderBundlePass,
    renderPass,
    renderPipeline,
    writeUint32Buffer,
    device,
  } = gpu;
  const {
    store,
    runtime,
    setRuntime,
    incrementCounter,
    reprojectionFrustrum,
    setRenderGPUTime,
    setRenderJSTime,
    setView,
    viewMatrix,
    viewProjectionMatrix,
    viewInvMatrix,
  } = state;
  let frameTiles:
    | (() => {
        buffer: GPUBuffer;
        data: Uint32Array;
        count: number;
        stride: number;
      })
    | undefined;
  const materialSampler = device.createSampler({
    minFilter: 'linear',
    magFilter: 'linear',
    mipmapFilter: 'linear',
  });
  const textureSampler = device.createSampler();

  const resize = () => {
    const { width, height } = validateFrameSize(gpu, canvas, store);
    canvas.width = width;
    canvas.height = height;
    setView(vec2.fromValues(canvas.width, canvas.height));
  };

  resize();
  createEffect(() => {
    store.resolutionScale;
    resize();
  });

  type GeometryData = {
    imageTexture: GPUTexture;
    historyBuffer: GPUBuffer;
  };

  const geometryData = createMemo<GeometryData[]>((prev) => {
    if (prev) {
      for (const data of prev)
        for (const resource of Object.values(data)) resource.destroy();
    }

    const width = runtime.view[0];
    const height = runtime.view[1];
    const depthOrArrayLayers = store.gBuffer.layers;
    const options = {
      width,
      height,
      depthOrArrayLayers,
    };

    const layout = sampleHistoryLayout(
      width * height * depthOrArrayLayers,
      store.gBuffer.samples
    );
    return Iterator.natural(2)
      .map((index) => {
        return {
          imageTexture: createTexture(options, {
            dimension: '2d',
            usage: GPUTextureUsage.STORAGE_BINDING,
          }),
          historyBuffer: createStorageBuffer(
            layout.bytes,
            'Sample history ' + index,
            GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
          ),
        };
      })
      .toArray();
  });

  type DepthPeelingTextures = {
    prevDepth: GPUTexture;
    prevCount: GPUTexture;
    currDepth: GPUTexture;
    currCount: GPUTexture;
  };
  const createDepthPeelingTexture = (
    format: GPUTextureFormat,
    usage: GPUTextureUsageFlags,
    options: { width: number; height: number; depthOrArrayLayers: number }
  ) =>
    createTexture(options, {
      format,
      dimension: '2d',
      usage,
    });

  const depthPeelingData = createMemo<DepthPeelingTextures>((prev) => {
    if (prev) {
      prev.prevDepth.destroy();
      prev.prevCount.destroy();
      prev.currDepth.destroy();
      prev.currCount.destroy();
    }

    const width = runtime.view[0];
    const height = runtime.view[1];
    const depthOrArrayLayers = store.gBuffer.layers;
    const options = { width, height, depthOrArrayLayers };
    const baseUsage =
      GPUTextureUsage.RENDER_ATTACHMENT |
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_SRC |
      GPUTextureUsage.COPY_DST;

    const textures: DepthPeelingTextures = {
      prevDepth: createDepthPeelingTexture('r32float', baseUsage, options),
      prevCount: createDepthPeelingTexture('r32float', baseUsage, options),
      currDepth: createDepthPeelingTexture('r32float', baseUsage, options),
      currCount: createDepthPeelingTexture('r32float', baseUsage, options),
    };
    return textures;
  });

  const DEPTH_PEELING_EPSILON = 1e-5;

  const depthPeelingDimensions = () => ({
    width: runtime.view[0],
    height: runtime.view[1],
    depthOrArrayLayers: store.gBuffer.layers,
  });

  const resetDepthPeelingTextures = (encoder: GPUCommandEncoder) => {
    const textures = depthPeelingData();
    const { depthOrArrayLayers } = depthPeelingDimensions();

    for (const layer of Iterator.natural(depthOrArrayLayers)) {
      const upper =
        depthOrArrayLayers === 0 ? 1 : (layer + 1) / depthOrArrayLayers;
      renderPass(
        encoder,
        {
          colorAttachments: [
            {
              view: textures.prevDepth.createView({
                dimension: '2d',
                baseArrayLayer: layer,
                arrayLayerCount: 1,
              }),
              clearValue: [upper, 0, 0, 0],
              loadOp: 'clear',
              storeOp: 'store',
            },
            {
              view: textures.prevCount.createView({
                dimension: '2d',
                baseArrayLayer: layer,
                arrayLayerCount: 1,
              }),
              clearValue: [0, 0, 0, 0],
              loadOp: 'clear',
              storeOp: 'store',
            },
            {
              view: textures.currDepth.createView({
                dimension: '2d',
                baseArrayLayer: layer,
                arrayLayerCount: 1,
              }),
              clearValue: [0, 0, 0, 0],
              loadOp: 'clear',
              storeOp: 'store',
            },
            {
              view: textures.currCount.createView({
                dimension: '2d',
                baseArrayLayer: layer,
                arrayLayerCount: 1,
              }),
              clearValue: [0, 0, 0, 0],
              loadOp: 'clear',
              storeOp: 'store',
            },
          ],
        },
        () => {}
      );
    }
  };

  const copyCurrentDepthPeelingToPrevious = (encoder: GPUCommandEncoder) => {
    const textures = depthPeelingData();
    const { width, height, depthOrArrayLayers } = depthPeelingDimensions();
    const extent: GPUExtent3D = { width, height, depthOrArrayLayers };

    encoder.copyTextureToTexture(
      { texture: textures.currDepth },
      { texture: textures.prevDepth },
      extent
    );
    encoder.copyTextureToTexture(
      { texture: textures.currCount },
      { texture: textures.prevCount },
      extent
    );
  };

  const [historyIndex, setHistoryIndex] = createSignal(0);
  const prevHistoryIndex = () => (historyIndex() + 1) % 2;
  const incrementHistoryIndex = () => setHistoryIndex((historyIndex() + 1) % 2);
  const currentGeometryData = () => geometryData()[historyIndex() % 2];
  const prevGeometryData = () => geometryData()[prevHistoryIndex()];
  const imageTextureArray = () => currentGeometryData().imageTexture;
  const geometryBuffer = () => currentGeometryData().historyBuffer;
  const prevImageTextureArray = () => prevGeometryData().imageTexture;
  const prevGeometryBuffer = () => prevGeometryData().historyBuffer;
  const historyLayout = () =>
    sampleHistoryLayout(
      runtime.view[0] * runtime.view[1] * store.gBuffer.layers,
      store.gBuffer.samples
    );
  const [blitRenderBundle, setBlitRenderBundle] =
    createSignal<GPURenderBundle>();
  const [debugBVHRenderBundle, setDebugBVHRenderBundle] =
    createSignal<GPURenderBundle>();
  const [prevView, setPrevView] = createSignal<mat4>(mat4.create(), {
    equals: (a, b) => a && mat4.exactEquals(a, b),
  });
  const [viewInvBufferHi, viewInvBufferLo] = reactiveUniformBuffer(
    16,
    viewInvMatrix
  );
  const [viewBuffer] = reactiveUniformBuffer(
    16,
    viewMatrix,
    GPUBufferUsage.COPY_SRC
  );
  viewBuffer.label = 'Camera world';
  const [viewProjBuffer] = reactiveUniformBuffer(16, viewProjectionMatrix);
  const [reprojectionFrustrumBufferHi, reprojectionFrustrumBufferLo] =
    reactiveUniformBuffer(12, reprojectionFrustrum, GPUBufferUsage.COPY_SRC);

  const {
    materialsBuffer,
    facesBuffer,
    bvhBuffer,
    bvhFacesBuffer,
    bvhCount,
    modelsBuffer,
    facesCount,
    verticesBuffer,
    verticesCount,
    normalsBuffer,
    uvsBuffer,
  } = sceneGPU;

  type SkyboxData = {
    texture: GPUTexture;
    importanceSampleTexture: GPUTexture;
    backgroundTexture: GPUTexture;
  };
  let disposed = false;
  onCleanup(() => {
    disposed = true;
    for (const frame of geometryData())
      for (const resource of Object.values(frame)) resource.destroy();
    for (const resource of Object.values(depthPeelingData()))
      resource.destroy();
    frameTiles?.().buffer.destroy();
    skybox()?.texture.destroy();
    skybox()?.backgroundTexture.destroy();
    skybox()?.importanceSampleTexture.destroy();
  });
  const [skybox, setSkybox] = createSignal<SkyboxData>();

  const [enabled, setEnabled] = createSignal(false);
  let environmentLoading = false;
  let environmentPromise: Promise<void> | undefined;
  let environmentFailure: unknown;
  createEffect(() => {
    if (
      enabled() &&
      store.skybox === SkyboxType.Exr &&
      !skybox() &&
      !environmentLoading
    ) {
      environmentLoading = true;
      environmentPromise = (async () => {
        const data = await loadSkybox(gpu, sceneGPU.environmentURL);
        if (disposed) {
          data.texture.destroy();
          data.backgroundTexture.destroy();
          data.importanceSampleTexture.destroy();
        } else {
          setSkybox(data);
          state.resetCounter();
        }
      })()
        .catch((error) => {
          environmentFailure = error;
          if (!disposed) setRuntime('error', String(error));
        })
        .finally(() => {
          environmentLoading = false;
        });
    }
  });

  let previousBlit: GPURenderPipeline | undefined;
  const seedUniformBuffer = createUniformBuffer(4);

  createEffect(() => {
    const { pipeline, bindGroups } = renderPipeline(
      {
        vertexShader: () => /* wgsl */ `
      // xy pos + uv
      const FULLSCREEN_TRIANGLE = array<vec4<f32>, 3>(
        vec4(-1, 3, 0, 2),
        vec4(-1, -1, 0, 0),
        vec4(3, -1, 2, 0),
      );

      struct VertexOutput {
        @builtin(position) Position: vec4f,
        @location(0) uv: vec2f,
      }
      
      @vertex
      fn main(@builtin(vertex_index) VertexIndex: u32) -> VertexOutput {
        var output: VertexOutput;
        output.Position = vec4<f32>(FULLSCREEN_TRIANGLE[VertexIndex].xy, 0.0, 1.0);
        output.uv = FULLSCREEN_TRIANGLE[VertexIndex].zw;
        return output;
      }
    `,
        fragmentShader: (x) => /* wgsl */ `
      ${tonemapping}
      ${utils}
      ${constants}

      ${x.bindStorageTexture('imageTexture', 'read-only', imageTextureArray(), true)}
      ${x.bindStorageTexture('prevImageTexture', 'read-only', prevImageTextureArray(), true)}
      ${x.bindTexture('rasterDepthBins', 'unfilterable-float', depthPeelingData().currDepth, true)}
      ${structs}
      ${x.bindVarBuffer('read-only-storage', 'geometry: array<Geometry>', geometryBuffer(), { size: historyLayout().geometryBytes })}
      ${sampleHistoryTypes(historyLayout().pixels, store.gBuffer.samples)}
      ${x.bindVarBuffer('read-only-storage', 'retainedSamples: array<HistorySample>', geometryBuffer(), { offset: historyLayout().samplesOffset, size: historyLayout().slots * SAMPLE_BYTES })}
      ${x.bindVarBuffer('read-only-storage', 'previousGeometry: array<Geometry>', prevGeometryBuffer(), { size: historyLayout().geometryBytes })}
      ${x.bindVarBuffer('read-only-storage', 'faces: array<Face>', facesBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'models: array<Model>', modelsBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'normals: array<vec3f>', normalsBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'vertices:array<vec3f>', verticesBuffer)}
      fn depthColor(g:Geometry)->vec3f {
        if g.depth>=1e8 {return vec3f(0);}
        return vec3f(1.0/(1.0+max(0.0,g.depth)));
      }

      const viewport = vec2u(${runtime.view[0]}, ${runtime.view[1]});
      const viewportf = vec2f(viewport);
      const exposure = ${store.exposure};

      fn imageColor(color: vec3f) -> vec3f {
        let tonemapped = tonemap(color);
        return linear_to_srgb(tonemapped);
      }

      fn getColor(idx: u32, pos: vec2f) -> vec3f {
        let upos = vec2u(pos);
        let clampedLayer = clamp(${store.depthLayer}, 0, max(${store.gBuffer.layers} - 1, 0));
        let layer = u32(clampedLayer);

        if ${store.blitView == BlitView.Image} {
          let value = textureLoad(imageTexture, upos, layer);
          let color = value.rgb / max(value.w, 1.0) * exposure;
          if is_nan3(color) {
            return vec3f(1, 0, 0);
          }
          return imageColor(color);
        } else if ${store.blitView == BlitView.PrevImage} {
          let value = textureLoad(prevImageTexture, upos, layer);
          let color = value.rgb / max(value.w, 1.0) * exposure;
          return imageColor(color);
        } else if ${store.blitView == BlitView.Normals} {
          let g=geometry[idx+layer*viewport.x*viewport.y];
          if g.depth>=1e8 {return vec3f(0);}
          let f=faces[g.faceIdx];let m=models[g.objectIdx];
          let point=(m.inverseWorld*vec4f(g.position,1)).xyz;
          let dp=point-vertices[f.points[0].position];
          let aa=dot(f.e1,f.e1);let ab=dot(f.e1,f.e2);let bb=dot(f.e2,f.e2);
          let denominator=aa*bb-ab*ab;
          let u=(dot(dp,f.e1)*bb-dot(dp,f.e2)*ab)/denominator;
          let v=(dot(dp,f.e2)*aa-dot(dp,f.e1)*ab)/denominator;
          var n=f.plane.xyz;
          if ${store.normalsType}==1 {n=normals[f.points[0].normal]*(1-u-v)+normals[f.points[1].normal]*u+normals[f.points[2].normal]*v;}
          return normalize(transpose(mat3x3f(m.inverseWorld[0].xyz,m.inverseWorld[1].xyz,m.inverseWorld[2].xyz))*n)*0.5+0.5;
        } else if ${store.blitView == BlitView.HistorySamples} {
          let count=textureLoad(imageTexture,upos,layer).w;
          return vec3f(count / ${store.gBuffer.samples}.0);
        } else if ${store.blitView == BlitView.SampleVariance} {
          var count=0.0;var mean=0.0;var m2=0.0;
          for(var j=0u;j<SAMPLE_CAPACITY;j++){let sample=retainedSamples[(idx+layer*viewport.x*viewport.y)*SAMPLE_CAPACITY+j];if sample.birth==0u{continue;}let luminance=dot(sample.contribution,vec3f(0.2126,0.7152,0.0722));count+=1.0;let delta=luminance-mean;mean+=delta/count;m2+=delta*(luminance-mean);}
          let variance=m2/max(1.0,count-1.0)*exposure*exposure;return vec3f(variance/(1.0+variance));
        } else if ${store.blitView == BlitView.DepthBins} {
          return vec3f(textureLoad(rasterDepthBins,vec2i(upos),i32(layer),0).r);
        } else if ${store.blitView == BlitView.Depth} {
          return depthColor(geometry[idx+layer*viewport.x*viewport.y]);
        } else if ${store.blitView == BlitView.PrevDepth} {
          return depthColor(previousGeometry[idx+layer*viewport.x*viewport.y]);
        } else if ${store.blitView == BlitView.DepthDelta} {
          let delta=abs(depthColor(geometry[idx+layer*viewport.x*viewport.y])-depthColor(previousGeometry[idx+layer*viewport.x*viewport.y]));
          return delta*10.0;
        }
        return vec3f(0);
      }
      fn tonemap(c: vec3f) -> vec3f {
        if ${store.tonemapping} == ${Tonemapping.Reinhard} {
          return reinhard(c);
        } else if ${store.tonemapping} == ${Tonemapping.Filmic} {
          return filmic(c);
        } else if ${store.tonemapping} == ${Tonemapping.Aces} {
          return aces(c);
        } else if ${store.tonemapping} == ${Tonemapping.Lottes} {
          return lottes(c);
        } else {
          return c;
        }
      }

      @fragment
      fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
        let pos = uv * viewportf;
        let upos = vec2u(pos);
        let idx = upos.y * viewport.x + upos.x;
        return vec4f(getColor(idx, pos),1);
      }
    `,
        primitive: {
          topology: 'triangle-list',
          cullMode: 'back',
        },
      },
      previousBlit
    );
    previousBlit = pipeline;

    const bundle = renderBundlePass({}, (renderPass) => {
      renderPass.setPipeline(pipeline);
      bindGroups.forEach((bindGroup, i) =>
        renderPass.setBindGroup(i, bindGroup)
      );
      renderPass.draw(3);
    });

    setBlitRenderBundle(bundle);
  });

  const scene = () => /* wgsl */ `
  fn sceneAnyHit(ray: Ray, maxDist: f32) -> bool {
    return rayIntersectBVHAnyHit(ray, maxDist);
  }

  fn scene(ray: Ray, i: Interval) -> BVHIntersectionResult {
    return rayIntersectBVH(ray, i);
  }

  fn sceneBackface(ray: Ray, i: Interval) -> BVHIntersectionResult {
    return rayBackfaceIntersectBVH(ray, i);
  }

`;

  const skyboxModule = (x: PipelineBuilder) => {
    if (store.skybox === SkyboxType.Exr && skybox()) {
      return /* wgsl */ `
      ${x.bindTexture('skyboxImportanceSampleTexture', 'unfilterable-float', skybox().importanceSampleTexture)}
      ${x.bindTexture('skyboxTexture', 'unfilterable-float', skybox().texture)}
      ${x.bindTexture('skyboxBackground', 'unfilterable-float', skybox().backgroundTexture)}

      // Full-resolution background, independently filtered from the bounded lighting proposal.
      fn backgroundTexel(p:vec2i)->vec3f {
        let size=vec2i(textureDimensions(skyboxBackground));
        let x=((p.x%size.x)+size.x)%size.x;
        return textureLoad(skyboxBackground,vec2i(x,clamp(p.y,0,size.y-1)),0).rgb;
      }
      fn sampleSkyboxBackground(direction:vec3f)->vec3f {
        let uv=vec2f((atan2(direction.z,direction.x)*INV_PI+1.0)*0.5,acos(clamp(direction.y,-1.0,1.0))*INV_PI);
        let position=uv*vec2f(textureDimensions(skyboxBackground))-0.5;
        let base=vec2i(floor(position));let fraction=fract(position);
        let a=mix(backgroundTexel(base),backgroundTexel(base+vec2i(1,0)),fraction.x);
        let b=mix(backgroundTexel(base+vec2i(0,1)),backgroundTexel(base+vec2i(1,1)),fraction.x);
        return mix(a,b,fraction.y)*${store.environmentIntensity};
      }


      // Function to sample the skybox
      fn sampleSkyboxTexture(uv: vec2f) -> vec3f {
        let color = textureSampleLevel(skyboxTexture, textureSampler, uv, 0);
        return color.xyz * ${store.environmentIntensity};
      }

      // Function to sample the skybox
      fn sampleSkybox(dir: vec3f) -> vec3f {
        let u = (atan2(dir.z, dir.x) * INV_PI + 1) * 0.5;
        let v = acos(clamp(dir.y,-1.0,1.0)) * INV_PI;
        let uv = vec2<f32>(u, v);

        return sampleSkyboxTexture(uv);
      }
      
      fn environmentPDF(direction:vec3f)->f32 {
        let uv=vec2f((atan2(direction.z,direction.x)*INV_PI+1.0)*0.5,acos(clamp(direction.y,-1.0,1.0))*INV_PI);
        let height=f32(textureDimensions(skyboxTexture).y);
        let center=(min(floor(uv.y*height),height-1.0)+0.5)/height;
        return textureSampleLevel(skyboxTexture,textureSampler,uv,0).a*sin(center*PI)/max(sin(uv.y*PI),1e-10);
      }
      fn importanceSampleSkybox(random: vec2f) -> vec3f {
        let size=textureDimensions(skyboxImportanceSampleTexture);
        let choice=min(random,vec2f(0.99999994));
        var low=0u;var high=size.y-1u;
        while low<high {let middle=(low+high)/2u;if textureLoad(skyboxImportanceSampleTexture,vec2i(0,i32(middle)),0).g<=choice.y {low=middle+1u;}else{high=middle;}}
        let row=low;
        let rowEnd=textureLoad(skyboxImportanceSampleTexture,vec2i(0,i32(row)),0).g;
        var rowStart=0.0;if row>0u {rowStart=textureLoad(skyboxImportanceSampleTexture,vec2i(0,i32(row-1u)),0).g;}
        low=0u;high=size.x-1u;
        while low<high {let middle=(low+high)/2u;if textureLoad(skyboxImportanceSampleTexture,vec2i(i32(middle),i32(row)),0).r<=choice.x {low=middle+1u;}else{high=middle;}}
        let column=low;let cell=textureLoad(skyboxImportanceSampleTexture,vec2i(i32(column),i32(row)),0);
        var columnStart=0.0;if column>0u {columnStart=textureLoad(skyboxImportanceSampleTexture,vec2i(i32(column-1u),i32(row)),0).r;}
        let fraction=vec2f((choice.x-columnStart)/max(cell.r-columnStart,1e-20),(choice.y-rowStart)/max(rowEnd-rowStart,1e-20));
        let uv=(vec2f(f32(column),f32(row))+clamp(fraction,vec2f(1e-6),vec2f(0.999999)))/vec2f(size);
        let density=cell.b*sin((f32(row)+0.5)/f32(size.y)*PI)/max(sin(uv.y*PI),1e-10);
        return vec3f(uv,density);
      }

      // Function to convert UV coordinates to a 3D direction vector
      fn uv_to_direction(uv: vec2<f32>) -> vec3<f32> {
        // Inverse of the equirectangular projection
        let phi = (uv.x * 2 - 1) * PI; 
        let theta = uv.y * PI;

        let sinTheta = sin(theta);
        let cosTheta = cos(theta);
        let sinPhi = sin(phi);
        let cosPhi = cos(phi);

        // Standard spherical coordinates to Cartesian (assuming Y-up)
        let x = sinTheta * cosPhi;
        let y = cosTheta;
        let z = sinTheta * sinPhi;
        return normalize(vec3<f32>(x, y, z));
      }
    `;
    }

    return /* wgsl */ `
    fn sampleSkyboxBackground(dir:vec3f)->vec3f { return sampleSkybox(dir); }
    // Function to sample the skybox
    fn sampleSkybox(dir: vec3f) -> vec3f {
      return vec3f(${store.skybox === SkyboxType.None ? 0 : 0.2 * store.environmentIntensity});
    }
  `;
  };

  const COMPUTE_WORKGROUP_SIZE_X = 16;
  const boundedSubmissions =
    facesCount > 500000 && sceneGPU.instanceCount > 256;
  const TILE_GROUPS = boundedSubmissions ? 2 : 8;
  frameTiles = createMemo(
    (
      previous:
        | {
            buffer: GPUBuffer;
            data: Uint32Array;
            count: number;
            stride: number;
          }
        | undefined
    ) => {
      previous?.buffer.destroy();
      const width = runtime.view[0],
        height = runtime.view[1],
        tileSize = TILE_GROUPS * COMPUTE_WORKGROUP_SIZE_X;
      const count = Math.ceil(width / tileSize) * Math.ceil(height / tileSize);
      const stride = device.limits.minUniformBufferOffsetAlignment;
      const data = new Uint32Array((count * stride) / 4);
      let tile = 0;
      for (let y = 0; y < height; y += tileSize)
        for (let x = 0; x < width; x += tileSize) {
          data[(tile * stride) / 4 + 2] = x;
          data[(tile * stride) / 4 + 3] = y;
          tile++;
        }
      return {
        buffer: createUniformBuffer(data.byteLength, 'Frame tile parameters'),
        data,
        count,
        stride,
      };
    }
  );
  const projectionBindings = (x: PipelineBuilder) => /* wgsl */ `
    ${x.bindVarBuffer('uniform', 'viewInvMatrix: mat4x4f', viewInvBufferHi)}
    ${x.bindVarBuffer('uniform', 'viewInvMatrixLo: mat4x4f', viewInvBufferLo)}
    ${x.bindVarBuffer('uniform', 'reprojectionFrustrum: mat3x4f', reprojectionFrustrumBufferHi)}
    ${x.bindVarBuffer('uniform', 'reprojectionFrustrumLo: mat3x4f', reprojectionFrustrumBufferLo)}
    const viewport = vec2u(${runtime.view[0]},${runtime.view[1]});
    const viewportf = vec2f(viewport);
    const jitter = vec2f(0);
  `;

  const forwardHistoryPipeline = reactiveComputePipeline({
    shader: (x) => /* wgsl */ `
    ${structs}
    ${sampleHistoryTypes(historyLayout().pixels, store.gBuffer.samples)}
    ${x.bindVarBuffer('storage', 'currentHistory:SampleHistory', geometryBuffer())}
    ${x.bindVarBuffer('storage', 'previousHistory:SampleHistory', prevGeometryBuffer())}
    ${projectionBindings(x)}
    struct FrameParameters {counter:u32,motion:u32,offset:vec2u}
    ${x.bindVarBuffer('uniform', 'frame:FrameParameters', frameTiles().buffer, { size: 16 })}
    ${double}
    ${reproject(store)}
    @compute @workgroup_size(64)
    fn main(@builtin(global_invocation_id) id:vec3u) {
      let slot=id.x+id.y*${Math.min(device.limits.maxComputeWorkgroupsPerDimension, Math.ceil(historyLayout().slots / 64)) * 64}u;
      if slot>=${historyLayout().slots}u {return;}
      let s=previousHistory.samples[slot];if s.birth==0u {return;}
      let oldPixel=slot/SAMPLE_CAPACITY;
      var destination=oldPixel;
      if frame.motion!=0u {
        let projected=projectHistorySample(s);
        if !(projected.z>0.0) || !all(projected.xy>=vec2f(0)) || !all(projected.xy<viewportf) {return;}
        let pixel=vec2u(floor(projected.xy));
        let oldLayer=oldPixel/(viewport.x*viewport.y);
        destination=pixel.x+pixel.y*viewport.x+oldLayer*viewport.x*viewport.y;
      }
      previousHistory.links[slot]=atomicExchange(&currentHistory.heads[destination],slot+1u);
    }
  `,
  });

  const computePipeline = reactiveComputePipeline({
    shader: (x) => /* wgsl */ `
    ${structs}
    ${sampleHistoryTypes(historyLayout().pixels, store.gBuffer.samples)}
    ${x.bindStorageTexture('imageTexture', 'write-only', imageTextureArray(), true)}
    ${x.bindVarBuffer('storage', 'currentHistory:SampleHistory', geometryBuffer())}
    ${x.bindVarBuffer('storage', 'previousHistory:SampleHistory', prevGeometryBuffer())}
    ${x.bindVarBuffer('uniform', 'viewMatrix:mat4x4f', viewBuffer)}
    ${projectionBindings(x)}
    ${x.bindVarBuffer('read-only-storage', 'faces:array<Face>', facesBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'vertices:array<vec3f>', verticesBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'normals:array<vec3f>', normalsBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'uvs:array<vec2f>', uvsBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'materials:array<Material>', materialsBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'models:array<Model>', modelsBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'bvh:array<BoundingVolume>', bvhBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'bvhFaces:array<u32>', bvhFacesBuffer)}
    ${x.bindVarBuffer('uniform', 'seed:u32', seedUniformBuffer)}
    ${x.bindTexture('materialTextures', 'float', sceneGPU.materialTexture, true)}
    ${x.bindSampler('materialSampler', 'filtering', materialSampler)}
    ${x.bindSampler('textureSampler', 'non-filtering', textureSampler)}
    struct FrameParameters {counter:u32,motion:u32,offset:vec2u}
    ${x.bindGroup()}
    ${x.bindVarBuffer('uniform', 'frame:FrameParameters', frameTiles().buffer, { size: 16, dynamic: true })}
    var<private> counter:u32;
    var<private> layer:u32;
    ${skyboxModule(x)}
    ${tonemapping}
    ${rng}
    ${intervals}
    ${bvh(sceneGPU.tlasOffset, sceneGPU.meshStackDepth, sceneGPU.instanceStackDepth)}
    ${rayIntersect}
    ${scene()}
    ${face(store)}
    ${materialWGSL}
    ${lightingWGSL(sceneGPU.materialCount, sceneGPU.lightCount, sceneGPU.emitterOffset, sceneGPU.emitterCount)}
    ${raygen(store)}
    ${pathtracing(store, sceneGPU.emitterCount, store.skybox === SkyboxType.Exr && !!skybox())}
    ${utils}
    ${sampleResolve(store)}
  `,
  });

  const { canTimestamp, querySet, submit } = getTimestampHandler((times) => {
    setRenderGPUTime(Number(times[1] - times[0]));
  });

  createEffect(() => {
    const { pipeline: debugBVHPipeline, bindGroups: debugBVHBindGroup } =
      renderPipeline({
        vertexShader: (x) => /* wgsl */ `
        ${structs}
  
        ${x.bindVarBuffer('read-only-storage', 'bvh: array<BoundingVolume>', bvhBuffer)}
        ${x.bindVarBuffer('uniform', 'viewProjMatrix: mat4x4f', viewProjBuffer)}
  
        const EDGES_PER_CUBE = 12u;
  
        @vertex
        fn main(
          @builtin(instance_index) instanceIndex: u32,
          @builtin(vertex_index) vertexIndex: u32
        ) -> @builtin(position) vec4f {
          let lineInstanceIdx = instanceIndex % EDGES_PER_CUBE;
          let aabbInstanceIdx = instanceIndex / EDGES_PER_CUBE + ${sceneGPU.tlasOffset}u;
          let a = bvh[aabbInstanceIdx];
          let aMin = a.min;
          let aMax = a.max;
          // let aMin = vec3f(0, 0, 0);
          // let aMax = vec3f(1, 1, 1);
          var pos: vec3f;
          let fVertexIndex = f32(vertexIndex);
                        
            //      a7 _______________ a6
            //       / |             /|
            //      /  |            / |
            //  a4 /   |       a5  /  |
            //    /____|__________/   |
            //    |    |__________|___|
            //    |   / a3        |   / a2
            //    |  /            |  /
            //    | /             | /
            //    |/______________|/
            //    a0              a1
  
          let dx = aMax.x - aMin.x;
          let dy = aMax.y - aMin.y;
          let dz = aMax.z - aMin.z;
          
          let a0 = aMin;
          let a1 = vec3f(aMin.x + dx, aMin.y,      aMin.z     );
          let a2 = vec3f(aMin.x + dx, aMin.y,      aMin.z + dz);
          let a3 = vec3f(aMin.x,      aMin.y,      aMin.z + dz);
          let a4 = vec3f(aMin.x,      aMin.y + dy, aMin.z     );
          let a5 = vec3f(aMin.x + dx, aMin.y + dy, aMin.z     );
          let a6 = aMax;
          let a7 = vec3f(aMin.x,      aMin.y + dy, aMin.z + dz);
  
          if (lineInstanceIdx == 0) {
            pos = mix(a0, a1, fVertexIndex);
          } else if (lineInstanceIdx == 1) {
            pos = mix(a1, a2, fVertexIndex);
          } else if (lineInstanceIdx == 2) {
            pos = mix(a2, a3, fVertexIndex);
          } else if (lineInstanceIdx == 3) {
            pos = mix(a0, a3, fVertexIndex);
          } else if (lineInstanceIdx == 4) {
            pos = mix(a0, a4, fVertexIndex);
          } else if (lineInstanceIdx == 5) {
            pos = mix(a1, a5, fVertexIndex);
          } else if (lineInstanceIdx == 6) {
            pos = mix(a2, a6, fVertexIndex);
          } else if (lineInstanceIdx == 7) {
            pos = mix(a3, a7, fVertexIndex);
          } else if (lineInstanceIdx == 8) {
            pos = mix(a4, a5, fVertexIndex);
          } else if (lineInstanceIdx == 9) {
            pos = mix(a5, a6, fVertexIndex);
          } else if (lineInstanceIdx == 10) {
            pos = mix(a6, a7, fVertexIndex);
          } else if (lineInstanceIdx == 11) {
            pos = mix(a7, a4, fVertexIndex);
          }
          return viewProjMatrix * vec4(pos, 1);
        }
        `,
        fragmentShader: () => /* wgsl */ `
        @fragment
        fn main() -> @location(0) vec4f {
          return vec4f(0.01);
          // return vec4f(0.2); 
          // return vec4f(1);
        }
      `,
        fragmentPresentationFormatTarget: {
          blend: {
            color: {
              operation: 'add',
              srcFactor: 'one',
              dstFactor: 'one-minus-src-alpha',
            },
            alpha: {
              operation: 'add',
              srcFactor: 'one',
              dstFactor: 'one-minus-src-alpha',
            },
          },
        },
        primitive: {
          topology: 'line-list',
        },
      });

    setDebugBVHRenderBundle(
      renderBundlePass({}, (renderPass) => {
        renderPass.setPipeline(debugBVHPipeline);
        debugBVHBindGroup.forEach((bindGroup, i) =>
          renderPass.setBindGroup(i, bindGroup)
        );
        renderPass.draw(2, (bvhCount - sceneGPU.tlasOffset) * 12);
      })
    );
  });

  // TODO: culling?
  const projectionGroupsX = Math.min(
    device.limits.maxComputeWorkgroupsPerDimension,
    Math.ceil(verticesCount / PROJECT_GEOMETRY_WORKGROUP_SIZE)
  );
  const projectionRowWidth =
    projectionGroupsX * PROJECT_GEOMETRY_WORKGROUP_SIZE;
  const projectionGroupsY = Math.ceil(verticesCount / projectionRowWidth);
  // Primary/peeled ray hits are traced directly. Raster bins are only consumed by the Depth bins diagnostic.
  // Do not expand ten million instanced triangles into a second ~1 GiB buffer for ordinary rendering.
  const needsDepthBins = () => store.blitView === BlitView.DepthBins;
  const outVertices = createMemo<GPUBuffer>((previous) => {
    previous?.destroy();
    return createStorageBuffer(
      needsDepthBins() ? verticesCount * 32 : 32,
      'Out Vertices Buffer',
      GPUBufferUsage.VERTEX
    );
  });
  onCleanup(() => outVertices().destroy());
  const projectGeometryComputePipeline = reactiveComputePipeline({
    shader: (x) =>
      projectGeometryWGSL(
        `
      ${x.bindVarBuffer('read-only-storage', 'vertices: array<vec3f>', verticesBuffer)}
      ${x.bindVarBuffer('storage', 'outVertices: array<ProjectedVertex>', outVertices())}
      ${x.bindVarBuffer('uniform', 'viewProjMatrix: mat4x4f', viewProjBuffer)}
      ${structs}
      ${x.bindVarBuffer('read-only-storage', 'models:array<Model>', modelsBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'faces:array<Face>', facesBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'uvs:array<vec2f>', uvsBuffer)}
      const projectedCount=${verticesCount}u;
    `,
        true,
        projectionRowWidth
      ),
  });

  const depthBinPass = reactiveRenderPipeline({
    vertexShader:
      () => `struct VertexOutput{@builtin(position) position:vec4f,@location(0) uv:vec2f,@location(1) @interpolate(flat) material:u32}
 @vertex fn main(@location(0) position:vec4f,@location(1) uv:vec2f,@location(2) material:u32)->VertexOutput{return VertexOutput(position,uv,material);}`,
    fragmentShader: (x) =>
      depthBinFragmentWGSL(
        store.gBuffer.layers,
        `
        ${structs}
        ${textureSamplingWGSL}
        ${x.bindVarBuffer('read-only-storage', 'materials:array<Material>', materialsBuffer)}
        ${x.bindTexture('materialTextures', 'float', sceneGPU.materialTexture, true)}
        ${x.bindSampler('materialSampler', 'filtering', materialSampler)}
        ${x.bindTexture('prevDepthTexture', 'unfilterable-float', depthPeelingData().prevDepth, true)}
        ${x.bindTexture('prevCountTexture', 'unfilterable-float', depthPeelingData().prevCount, true)}
      `,
        DEPTH_PEELING_EPSILON,
        true
      ),

    fragment: {
      targets: Iterator.natural(store.gBuffer.layers)
        .map<GPUColorTargetState[]>(() => [
          {
            format: 'r32float',
            blend: {
              color: { operation: 'min', srcFactor: 'one', dstFactor: 'one' },
              alpha: { operation: 'min', srcFactor: 'one', dstFactor: 'one' },
            },
          },
          {
            format: 'r32float',
            blend: {
              color: { operation: 'add', srcFactor: 'one', dstFactor: 'one' },
              alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'one' },
            },
          },
        ])
        .flat(),
    },
    vertex: {
      buffers: [
        {
          arrayStride: 32,
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x4' },
            { shaderLocation: 1, offset: 16, format: 'float32x2' },
            { shaderLocation: 2, offset: 24, format: 'uint32' },
          ],
        },
      ],
    },
    primitive: {
      topology: 'triangle-list',
    },
  });

  let lastHistory: GeometryData | undefined;
  async function renderFrame(
    now: number,
    capture = false
  ): Promise<CapturedFrame | void> {
    setEnabled(true);
    await environmentPromise;
    if (disposed || !gpu.isCurrent) return;
    const view = viewMatrix();
    const motion = !mat4.exactEquals(view, prevView());
    const canReproject =
      store.reprojection.enabled &&
      store.camera.circleOfConfusion === 0 &&
      store.shadingModel === ShadingModel.Diffuse &&
      [ProjectionType.Perspective, ProjectionType.Orthographic].includes(
        store.camera.projectionType
      );
    if (motion && !canReproject && runtime.counter > 0) state.resetCounter();
    const transportHistory = runtime.counter > 0;
    writeUint32Buffer(
      seedUniformBuffer,
      store.randomSeed
        ? (store.randomSeed + Math.imul(runtime.counter, 747796405)) >>> 0
        : Math.random() * 0xffffffff
    );
    const tiles = frameTiles();
    for (let tile = 0; tile < tiles.count; tile++) {
      tiles.data[(tile * tiles.stride) / 4] = runtime.counter;
      tiles.data[(tile * tiles.stride) / 4 + 1] = motion ? 1 : 0;
    }
    gpu.writeBuffer(tiles.buffer, 0, tiles.data);
    incrementCounter();
    const submittedHistory = currentGeometryData();
    let encoder = device.createCommandEncoder();
    const stageDiagnostics =
      import.meta.env.DEV &&
      new URLSearchParams(location.search).has('gpu-stages');
    const submitIntermediate = async () => {
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      if (gpu.lostReason)
        throw new Error(
          'GPU device lost: ' +
            gpu.lostReason +
            ' Reduce resolution or select Reduced preview, then reload the renderer.'
        );
      encoder = device.createCommandEncoder();
    };
    const finishStage = async (label: string) => {
      if (!stageDiagnostics) return;
      console.log('[capture] Submitting ' + label);
      await submitIntermediate();
      console.log('[capture] Completed ' + label);
    };

    if (needsDepthBins()) {
      computePass(
        encoder,
        canTimestamp
          ? { timestampWrites: { querySet, beginningOfPassWriteIndex: 0 } }
          : {},
        (computePass) => {
          const [_computePipeline, computeBindGroups] =
            projectGeometryComputePipeline();
          computePass.setPipeline(_computePipeline);
          computeBindGroups.forEach((bindGroup, i) =>
            computePass.setBindGroup(i, bindGroup)
          );
          computePass.dispatchWorkgroups(projectionGroupsX, projectionGroupsY);
        }
      );

      await finishStage('projection');
      resetDepthPeelingTextures(encoder);

      for (let iteration = 0; iteration < store.gBuffer.layers; iteration++) {
        const textures = depthPeelingData();

        const colorAttachments = Iterator.natural(store.gBuffer.layers)
          .map<GPURenderPassColorAttachment[]>((layer) => [
            {
              view: textures.currDepth.createView({
                dimension: '2d',
                baseArrayLayer: layer,
                arrayLayerCount: 1,
              }),
              clearValue: [1, 0, 0, 0],
              loadOp: 'clear',
              storeOp: 'store',
            },
            {
              view: textures.currCount.createView({
                dimension: '2d',
                baseArrayLayer: layer,
                arrayLayerCount: 1,
              }),
              clearValue: [0, 0, 0, 0],
              loadOp: 'clear',
              storeOp: 'store',
            },
          ])
          .flat();

        const passDescriptor: GPURenderPassDescriptor = {
          colorAttachments,
        };

        renderPass(encoder, passDescriptor, (renderPass) => {
          const [pipeline, bindGroups] = depthBinPass();
          renderPass.setPipeline(pipeline);
          bindGroups.forEach((bindGroup, i) =>
            renderPass.setBindGroup(i, bindGroup)
          );
          renderPass.setVertexBuffer(0, outVertices());
          renderPass.draw(facesCount * 3);
        });

        copyCurrentDepthPeelingToPrevious(encoder);
      }
    }
    await finishStage('depth peeling');
    // Forward binning writes links only; no radiance or positions are filtered.
    const layout = historyLayout();
    encoder.clearBuffer(
      geometryBuffer(),
      layout.headsOffset,
      layout.pixels * 4
    );
    if (transportHistory) {
      computePass(
        encoder,
        canTimestamp && !needsDepthBins()
          ? { timestampWrites: { querySet, beginningOfPassWriteIndex: 0 } }
          : {},
        (pass) => {
          const [pipeline, bindGroups] = forwardHistoryPipeline();
          pass.setPipeline(pipeline);
          bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
          const groupsX = Math.min(
            device.limits.maxComputeWorkgroupsPerDimension,
            Math.ceil(layout.slots / 64)
          );
          pass.dispatchWorkgroups(
            groupsX,
            Math.ceil(layout.slots / (groupsX * 64))
          );
        }
      );
    }
    // Large ray workloads need queue fences between tiles to avoid Windows' GPU watchdog.
    const [rayPipeline, rayBindings] = computePipeline();
    const batchSize = boundedSubmissions ? 1 : tiles.count;
    for (let first = 0; first < tiles.count; first += batchSize) {
      computePass(
        encoder,
        canTimestamp && !needsDepthBins() && first === 0 && !transportHistory
          ? { timestampWrites: { querySet, beginningOfPassWriteIndex: 0 } }
          : {},
        (pass) => {
          pass.setPipeline(rayPipeline);
          pass.setBindGroup(0, rayBindings[0]);
          for (
            let tile = first;
            tile < Math.min(first + batchSize, tiles.count);
            tile++
          ) {
            pass.setBindGroup(1, rayBindings[1], [tile * tiles.stride]);
            pass.dispatchWorkgroups(
              TILE_GROUPS,
              TILE_GROUPS,
              store.gBuffer.layers
            );
          }
        }
      );
      if (boundedSubmissions) {
        await submitIntermediate();
        if (disposed || !gpu.isCurrent) return;
        if (stageDiagnostics && first % 8 === 0)
          console.log('[capture] Ray tile ' + (first + 1) + '/' + tiles.count);
      }
    }

    await finishStage('path tracing');
    if (disposed || !gpu.isCurrent) return;
    const presentation = context.getCurrentTexture();
    renderPass(
      encoder,
      {
        ...(canTimestamp
          ? { timestampWrites: { querySet, endOfPassWriteIndex: 1 } }
          : {}),
        colorAttachments: [
          {
            view: presentation.createView(),
            clearValue: [0, 0, 0, 1],
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
      },
      (pass) => {
        pass.executeBundles([blitRenderBundle()]);
        if (store.debugBVH) {
          pass.executeBundles([debugBVHRenderBundle()]);
        }
      }
    );

    incrementHistoryIndex();

    const bytesPerRow = Math.ceil((canvas.width * 4) / 256) * 256;
    const readback = capture
      ? device.createBuffer({
          size: bytesPerRow * canvas.height,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        })
      : undefined;
    if (readback)
      encoder.copyTextureToBuffer(
        { texture: presentation },
        { buffer: readback, bytesPerRow },
        [canvas.width, canvas.height, 1]
      );
    await submit(encoder, () => {
      device.queue.submit([encoder.finish()]);
    });

    await device.queue.onSubmittedWorkDone();
    setRenderJSTime(performance.now() - now);
    setPrevView(view);
    lastHistory = submittedHistory;
    if (readback) {
      try {
        await readback.mapAsync(GPUMapMode.READ);
        const source = new Uint8Array(readback.getMappedRange()),
          pixels = new Uint8Array(canvas.width * canvas.height * 4);
        for (let y = 0; y < canvas.height; y++)
          pixels.set(
            source.subarray(
              y * bytesPerRow,
              y * bytesPerRow + canvas.width * 4
            ),
            y * canvas.width * 4
          );
        if (presentation.format.startsWith('bgra'))
          for (let i = 0; i < pixels.length; i += 4) {
            const r = pixels[i];
            pixels[i] = pixels[i + 2];
            pixels[i + 2] = r;
          }
        readback.unmap();
        return { width: canvas.width, height: canvas.height, pixels };
      } finally {
        readback.destroy();
      }
    }
  }

  return {
    renderFrame,
    resize,
    async inspectSamples(
      x: number,
      y: number,
      layer = 0
    ): Promise<SampleInspection> {
      if (
        !Number.isInteger(x) ||
        !Number.isInteger(y) ||
        !Number.isInteger(layer) ||
        x < 0 ||
        y < 0 ||
        layer < 0 ||
        x >= runtime.view[0] ||
        y >= runtime.view[1] ||
        layer >= store.gBuffer.layers
      )
        throw new Error('Sample coordinates are outside the history buffer.');
      const capacity = store.gBuffer.samples;
      const samples: RetainedSample[] = [];
      if (lastHistory && geometryData().includes(lastHistory)) {
        const index =
          x + y * runtime.view[0] + layer * runtime.view[0] * runtime.view[1];
        const bytes = capacity * SAMPLE_BYTES;
        const readback = device.createBuffer({
          size: bytes,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        try {
          const encoder = device.createCommandEncoder();
          encoder.copyBufferToBuffer(
            lastHistory.historyBuffer,
            historyLayout().samplesOffset + index * capacity * SAMPLE_BYTES,
            readback,
            0,
            bytes
          );
          device.queue.submit([encoder.finish()]);
          await readback.mapAsync(GPUMapMode.READ);
          const data = readback.getMappedRange();
          const f = new Float32Array(data),
            u = new Uint32Array(data);
          for (let i = 0; i < capacity; i++) {
            const offset = (i * SAMPLE_BYTES) / 4;
            if (!u[offset + 8]) continue;
            samples.push({
              position: Array.from(f.slice(offset, offset + 3)),
              faceIdx: u[offset + 3],
              contribution: Array.from(f.slice(offset + 4, offset + 7)),
              objectIdx: u[offset + 7],
              birth: u[offset + 8],
              identity: u[offset + 9],
              weight: f[offset + 10],
              frontFace: u[offset + 11],
            });
          }
          readback.unmap();
        } finally {
          readback.destroy();
        }
      }
      const mean = [0, 0, 0];
      let luminanceMean = 0,
        m2 = 0,
        count = 0;
      const weightSum = samples.reduce((sum, s) => sum + s.weight, 0);
      for (const s of samples) {
        s.contribution.forEach(
          (v, i) => (mean[i] += (v * s.weight) / Math.max(1, weightSum))
        );
        const luminance =
          s.contribution[0] * 0.2126 +
          s.contribution[1] * 0.7152 +
          s.contribution[2] * 0.0722;
        count++;
        const delta = luminance - luminanceMean;
        luminanceMean += delta / count;
        m2 += delta * (luminance - luminanceMean);
      }
      return {
        capacity,
        samples,
        weightSum,
        mean,
        luminanceVariance: m2 / Math.max(1, count - 1),
      };
    },
    whenReady: async () => {
      setEnabled(true);
      await environmentPromise;
      if (environmentFailure) throw environmentFailure;
    },
  };
}

export type RenderScene = SceneAsset;
export async function createRenderer(
  canvas: HTMLCanvasElement,
  state: AppState = appState
) {
  const context = canvas.getContext('webgpu');
  if (!context)
    throw new Error(
      'WebGPU is unavailable. Use a browser with WebGPU support.'
    );
  const gpu = await createGPU(context);
  const removeValidator = state.validateSettings((settings) =>
    validateFrameSize(gpu, canvas, settings)
  );
  gpu.device.addEventListener('uncapturederror', (event) =>
    state.setRuntime('error', event.error.message)
  );
  state.setRuntime({
    gpuDescription: [
      gpu.info.vendor,
      gpu.info.architecture,
      gpu.info.description,
    ]
      .filter(Boolean)
      .join(' · '),
    timestampSupported: gpu.device.features.has('timestamp-query'),
    historyBufferLimitBytes: Math.min(
      gpu.device.limits.maxStorageBufferBindingSize,
      gpu.device.limits.maxBufferSize
    ),
  });
  let active:
    | {
        renderFrame: (
          now: number,
          capture?: boolean
        ) => Promise<CapturedFrame | void>;
        resize: () => void;
        whenReady: () => Promise<void>;
        inspectSamples: (
          x: number,
          y: number,
          layer?: number
        ) => Promise<SampleInspection>;
        dispose: () => void;
        input: RenderScene;
        updateGeometry: (deformed?: boolean) => void;
        updateLights: () => void;
      }
    | undefined;
  let accelerationRevision = state.runtime.accelerationRevision;
  let textureRevision = state.runtime.textureRevision;
  let stopped = false,
    generation = 0;
  let pending: Promise<unknown> = Promise.resolve();
  let disposal: Promise<void> | undefined;
  void gpu.device.lost.then((info) => {
    if (!stopped) {
      const message = 'GPU device lost (' + info.reason + '): ' + info.message;
      state.setRuntime('error', message);
      console.error(message);
    }
  });
  const schedule = <T>(action: () => Promise<T>): Promise<T> => {
    const result = pending.then(action);
    pending = result.catch(() => {});
    return result;
  };
  const loadScene = async (input: RenderScene) => {
    const token = ++generation;
    await gpu.device.queue.onSubmittedWorkDone();
    const before = new Set(gpu.resources);
    let disposeRoot = () => {};
    let scopeOpen = false;
    try {
      gpu.device.pushErrorScope('validation');
      scopeOpen = true;
      const uploader = createSceneUploader(gpu);
      state.setRuntime('loadingTitle', 'Uploading mesh and instance buffers…');
      const geometry = await uploader.loadModelsToBuffers(
        input.models,
        input.materials
      );
      const materials = await uploader.loadMaterialsToBuffers(
        input.materials,
        input.lights
      );
      const materialTexture = await uploadTextures(
        gpu,
        input.textures,
        state.store,
        (message) => state.setRuntime('loadingTitle', message)
      );
      state.setRuntime(
        'textureResolution',
        input.textures?.length ? materialTexture.width : 0
      );
      if (stopped || token !== generation)
        throw new Error('Scene loading was cancelled');
      const pipeline = createRoot((dispose) => {
        disposeRoot = dispose;
        return createFramePipeline(gpu, canvas, context, state, {
          ...geometry,
          ...materials,
          materialTexture,
          environmentURL: input.environmentURL,
        });
      });
      const owned = [...gpu.resources].filter((r) => !before.has(r));
      const validation = await gpu.device.popErrorScope();
      scopeOpen = false;
      if (validation) throw new Error(validation.message);
      if (input.cameras?.length) {
        const camera = input.cameras[0];
        state.setCamera(camera.position, camera.orientation);
      }
      const previous = active;
      active = {
        ...pipeline,
        input,
        updateGeometry: geometry.updateGeometry,
        updateLights: materials.updateLights,
        dispose() {
          disposeRoot();
          for (const r of owned) r.destroy();
        },
      };
      previous?.dispose();
      state.setRuntime(
        'clips',
        input.clips?.map((c) => ({
          name: c.name,
          duration: c.duration,
          camera: c.camera,
        })) ?? []
      );
      state.setRuntime('animation', {
        clip: 0,
        time: 0,
        playing: false,
        followCamera: input.clips?.[0]?.camera ?? false,
        loop: true,
        speed: 1,
      });
      accelerationRevision = state.runtime.accelerationRevision;
      textureRevision = state.runtime.textureRevision;
      state.resetCounter();
      state.setRuntime('memoryBytes', gpu.memoryBytes);
      state.setRuntime('loadingTitle', null);
    } catch (error) {
      if (scopeOpen) await gpu.device.popErrorScope();
      disposeRoot();
      for (const r of gpu.resources) if (!before.has(r)) r.destroy();
      state.setRuntime('loadingTitle', null);
      throw error;
    }
  };
  return {
    get debugGPU() {
      return import.meta.env.DEV ? gpu : undefined;
    },
    loadScene: (input: RenderScene) => schedule(() => loadScene(input)),
    unloadScene: () =>
      schedule(async () => {
        try {
          await gpu.device.queue.onSubmittedWorkDone();
        } catch {
          /* A lost device still needs its CPU scopes and resources released. */
        }
        active?.dispose();
        active = undefined;
        state.setRuntime({ clips: [], memoryBytes: gpu.memoryBytes });
        state.setRuntime('animation', 'playing', false);
        state.resetCounter();
      }),
    async readBuffer(label: string) {
      return schedule(async () => {
        const buffer = [...gpu.resources].find((r) => r.label === label) as
          | GPUBuffer
          | undefined;
        if (!buffer) throw new Error('No buffer: ' + label);
        const readback = gpu.device.createBuffer({
          size: buffer.size,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        const encoder = gpu.device.createCommandEncoder();
        encoder.copyBufferToBuffer(buffer, readback);
        gpu.device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        const data = readback.getMappedRange().slice(0);
        readback.unmap();
        readback.destroy();
        return data;
      });
    },
    setSettings: state.setSettings,
    inspectSamples: (x: number, y: number, layer = 0) =>
      schedule(async () => {
        if (!active) throw new Error('Load a scene before inspecting samples.');
        return active.inspectSamples(x, y, layer);
      }),
    whenReady: () =>
      schedule(async () => {
        await active?.whenReady();
      }),
    resize() {
      void schedule(async () => {
        try {
          active?.resize();
        } catch (error) {
          state.setRuntime('error', String(error));
        }
      });
    },
    renderFrame(now: number, capture = false) {
      return schedule(async () => {
        if (stopped) return;
        if (gpu.lostReason)
          throw new Error(
            'GPU device lost: ' +
              gpu.lostReason +
              ' Reload the renderer to recover.'
          );
        if (
          active &&
          state.runtime.accelerationRevision !== accelerationRevision
        ) {
          accelerationRevision = state.runtime.accelerationRevision;
          const input = active.input;
          for (const mesh of new Set(input.models.map((m) => m.source ?? m)))
            mesh.bvh = facesBVH(
              mesh.faces,
              mesh.vertices,
              [],
              0,
              state.store.bvh
            );
          await loadScene(input);
        }
        if (active && state.runtime.textureRevision !== textureRevision) {
          textureRevision = state.runtime.textureRevision;
          const input = active.input,
            position = [...state.runtime.position],
            orientation = [...state.runtime.orientation],
            animation = { ...state.runtime.animation };
          state.setRuntime('loadingTitle', 'Updating texture quality…');
          try {
            await loadScene(input);
            state.setCamera(position, orientation);
            state.setRuntime('animation', animation);
          } finally {
            state.setRuntime('loadingTitle', null);
          }
        }
        if (active?.input.evaluate) {
          const animation = state.runtime.animation;
          const duration = state.runtime.clips[animation.clip]?.duration ?? 0;
          if (animation.playing && duration > 0) {
            let next =
              animation.time + state.runtime.timings.dt * animation.speed;
            if (animation.loop) next %= duration;
            else if (next >= duration) {
              next = duration;
              state.setRuntime('animation', 'playing', false);
            }
            state.setRuntime('animation', 'time', next);
          }
          const changed = active.input.evaluate(
            animation.clip,
            state.runtime.animation.time,
            animation.loop
          );
          if (changed) {
            active.updateGeometry(changed === 'geometry');
            active.updateLights();
            state.resetCounter();
            if (animation.followCamera && active.input.cameras?.length) {
              const camera = active.input.cameras[0];
              state.setCamera(camera.position, camera.orientation);
            }
          }
        }
        const releaseSettings = state.holdSettings();
        try {
          const result = await active?.renderFrame(now, capture);
          state.setRuntime('memoryBytes', gpu.memoryBytes);
          return result;
        } finally {
          releaseSettings();
        }
      });
    },
    get memoryBytes() {
      return gpu.memoryBytes;
    },
    dispose() {
      stopped = true;
      generation++;
      return (disposal ??= schedule(async () => {
        try {
          await gpu.device.queue.onSubmittedWorkDone();
        } catch {
          /* Release resources after device loss too. */
        }
        active?.dispose();
        active = undefined;
        removeValidator();
        gpu.dispose();
        state.setRuntime('memoryBytes', 0);
      }));
    },
  };
}
