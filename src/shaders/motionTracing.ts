import { MeshLightSampling, type RendererSettings } from '../store';
import { animatedReads, animatedSceneWGSL } from './shutterScene';
import structs from './structs';
import tonemapping from './tonemapping';
import rng from './rng';
import intervals from './intervals';
import rayIntersect from './rayIntersect';
import face from './face';
import { materialModule } from './materials';
import lightingWGSL, {
  visibilityOptions,
  effectiveMeshSampling,
} from './lighting';
import raygen from './raygen';
import utils from './utils';
import pathtracing from './pathtracing';

/** Independent finite-depth path integration at one frozen shutter time. */
export function motionTracingShader(
  settings: RendererSettings,
  counts: {
    textures: number;
    materials: number;
    lights: number;
    emitterOffset: number;
    emitters: number;
  },
  modules: {
    bindings: string;
    traversal: string;
    scene: string;
    skybox: string;
    aperture: string;
    environment: boolean;
    runtimeParameters?: boolean;
    patches?: string;
    interval?: string;
  }
) {
  const reference = { ...settings, gi: { ...settings.gi, enabled: false } };
  const kernel = /* wgsl */ `
      const viewportf=vec2f(viewport);const jitter=vec2f(0);
      var<private> layer:u32;
      struct MotionSampleContext{vertex:u32}
      var<private> sampleContext:MotionSampleContext;
      fn sample2D(dimension:u32)->vec2f{return random_2();}
      fn independent1D(dimension:u32)->f32{return random_1();}
      ${modules.skybox}
      ${tonemapping}
${rng}
${intervals}
      ${modules.traversal}
      ${rayIntersect}
${modules.scene}
      ${face(settings, modules.runtimeParameters)}
      ${materialModule(counts.textures, false)}
      ${lightingWGSL(counts.materials, counts.lights, counts.emitterOffset, counts.emitters, false, effectiveMeshSampling(settings), ...visibilityOptions(settings, modules.runtimeParameters))}
      ${modules.aperture}
${raygen(settings, false, true)}
${utils}
      ${pathtracing(reference, counts.emitters, modules.environment, modules.runtimeParameters, 0, settings.meshLightSampling === MeshLightSampling.Resampled ? { offset: counts.emitterOffset, candidates: 16, indexed: false } : undefined, !!modules.patches)}
      ${modules.patches ?? ''}
      fn trueMotionSample(pixel:vec2u,depthLayer:u32,randomSeed:u32)->vec3f {
        layer=depthLayer;
        rng_state=randomSeed^((pixel.x+pixel.y*viewport.x)*0x9e3779b9u)^(layer*0x68bc21ebu);
        let ray=cameraRay(vec2f(pixel)+random_2(),motionView);
        var hit:BVHIntersectionResult;
        let color=tracePath(&hit,ray);
        ${modules.patches ? 'recordExposure(pixel,ray,hit,color);' : ''}
        return color;
      }

  `;
  const interval = modules.interval;
  return (
    structs +
    modules.bindings +
    (interval
      ? interval +
        '\nconst SHUTTER_LIGHT_START=' +
        counts.materials +
        'u;\n' +
        animatedSceneWGSL +
        animatedReads(kernel)
      : kernel)
  );
}
