import { usesSharedGI, SkyboxType, type RendererSettings } from '../store';
import {
  deltaInterface,
  deltaRouletteStart,
  maxDeltaSteps,
} from './deltaContinuation';
import { giSamplingModule } from './giSampling';
import { referenceLights } from './referenceLights';
import { SampleDimension } from '../sampling/types';
export default (
  store: RendererSettings,
  emitterCount: number,
  environment = false,
  runtime = false,
  residualDepth = 0,
  reference?: { offset: number; candidates: number; indexed?: boolean },
  recordShutter = false
) => {
  const ris = reference && emitterCount > 0 ? reference : undefined;
  const bounceCount = residualDepth
    ? `${residualDepth}u`
    : runtime
      ? 'u32(lightingParameters.shading.z)'
      : `${store.gi.bouncesDepth}u`;
  const add = (value: string) => `color+=throughput*${value};`;
  return /* wgsl */ `
  ${usesSharedGI(store) && store.gi.coherentSampling ? giSamplingModule(true) : ''}
  ${ris ? referenceLights(ris.offset, emitterCount, ris.candidates, residualDepth > 0, ris.indexed) : ''}
  ${
    recordShutter
      ? `var<private> shutterDirect:vec3f;
  var<private> shutterGain:vec3f;
  var<private> shutterIncident:vec3f;
  var<private> shutterTransmission:bool;
  var<private> shutterSide:u32;`
      : ''
  }
  fn tracePath(
    firstHit:ptr<function,BVHIntersectionResult>,initialRay:Ray
  )->vec3f {
    ${residualDepth ? 'var usedControl=false;' : ''}
    var ray=initialRay;var throughput=vec3f(1);var color=vec3f(0);var previousBSDFPDF=0.0;
    var previousDelta=false;
    var streamed=0u;
    for(var bounce=0u;bounce<${bounceCount};) {
      sampleContext.vertex=bounce+streamed;
      var hit:BVHIntersectionResult;
      if bounce==0u{${residualDepth ? 'if residualAnchor.hit{hit=residualAnchor;}else{hit=rayIntersectBVH(ray,primaryCameraInterval(ray));}' : 'hit=primaryScene(ray,primaryCameraInterval(ray));'}}else{hit=scene(ray,Interval(min_dist,f32max));}
      if bounce==0u{
        for(var peel=0u;peel<layer;peel++){if !hit.hit{break;}hit=primaryScene(ray,Interval(hit.barycentric.x+0.00001,primaryCameraInterval(ray).max));}
      }
      if bounce==0u{*firstHit=hit;}
      if !hit.hit {
        if bounce==0u{${add('sampleSkyboxBackground(ray.dir)')}}
        if bounce>0u {
          ${
            environment
              ? `let lightPDF=environmentPDF(ray.dir);let weight=select(previousBSDFPDF/max(1e-10,previousBSDFPDF+lightPDF),1.,previousDelta);${add('sampleSkybox(ray.dir)*weight')}`
              : add('sampleSkybox(ray.dir)')
          }
        }
        break;
      }
      let face=faces[hit.faceIdx];
      var surface:Surface;var geometric:vec3f;
      ${ris ? 'let previousLod=surfaceLod;' : ''}
      surfaceLod=textureLOD(hit,ray);${residualDepth ? 'if bounce==0u&&residualAnchor.hit{surfaceLod=0.;}' : ''}surface=surfaceAt(hit,ray);
      let inverse=models[hit.objectIdx].inverseWorld;
      geometric=normalize(transpose(mat3x3f(inverse[0].xyz,inverse[1].xyz,inverse[2].xyz))*face.plane.xyz);
      let material=materials[face.materialIdx];
      // Opaque backs block transport. Geometric primary peels still evaluate
      // a single-sided surface’s outward diffuse field without flipping it.
      if material.doubleSided==0u&&bounce>0u&&dot(geometric,ray.dir)>0.0{break;}
      if (material.doubleSided!=0u||material.transmission>0.)&&dot(geometric,ray.dir)>0.0{geometric=-geometric;}

      ${
        residualDepth
          ? `residualSetGuide(hit,surface,-ray.dir,bounce);
      if !usedControl&&guideTail.w>0.&&bounce+1u<${bounceCount}&&all(surface.emission==vec3f(0)){
        let tail=residualTail(guideTail,random_1());
        color+=throughput*tail.xyz;
        if tail.w==0.{break;}
        throughput*=tail.w;usedControl=true;
      }`
          : ''
      }
      let normal=surface.normal;
      var position=ray.pos+ray.dir*hit.barycentric.x;
      let point=offsetRay(position,geometric);
      // Match the adaptive tracer's depth convention. A reflected
      // or transmitted continuation has a discrete PDF and cannot compete
      // with a continuous direct-light proposal on the following hit.
      if bounce>0u&&${deltaInterface('surface')}{
        if streamed>=${maxDeltaSteps}u{break;}
        let next=sampleBSDF(surface,-ray.dir);
        if !next.delta||!(next.pdf>0.){break;}
        throughput*=next.weight;
        if !all(abs(throughput)<vec3f(1e20))||all(throughput==vec3f(0)){break;}
        if streamed>=${deltaRouletteStart}u{
          let survive=clamp(max(throughput.x,max(throughput.y,throughput.z)),.5,.96);
          if independent1D(${SampleDimension.Roulette}u)>=survive{break;}
          throughput/=survive;
        }
        previousDelta=true;previousBSDFPDF=next.pdf;
        ray=Ray(offsetRay(position,select(-geometric,geometric,dot(next.direction,geometric)>=0.)),next.direction);
        streamed++;
        continue;
      }
      // Discrete events always get the full emitter hit. For continuous
      // events only the resampled estimator splits it between techniques.
      if bounce==0u||${emitterCount}u==0u||previousDelta{${add('surface.emission')}}
      ${
        ris
          ? `else{color+=throughput*referenceEmitterHit(hit,geometric,ray,bounce,previousBSDFPDF,previousLod);}
      color+=throughput*(punctualRadiance(surface,point,-ray.dir,true)+referenceMesh(surface,point,-ray.dir,bounce,bounce+1u<${bounceCount}));`
          : add('directRadiance(surface,point,-ray.dir)')
      }
      ${
        environment
          ? `
        var environmentUV=sample2D(${SampleDimension.Environment}u);
        let environmentSample=importanceSampleSkybox(environmentUV);
        let direction=uv_to_direction(environmentSample.xy);let cosine=max(0.0,dot(normal,direction));
        if cosine>0.0&&environmentSample.z>0.0&&!sceneAnyHit(Ray(point,direction),f32max) {
          let lightPDF=environmentSample.z;
          let weight=select(1.0,lightPDF/max(1e-10,lightPDF+${residualDepth ? 'residualPDF(surface,-ray.dir,direction,bounce)' : 'bsdfPDF(surface,-ray.dir,direction)'}),bounce+1u<${bounceCount});
          ${add('brdf(surface,-ray.dir,direction)*sampleSkyboxTexture(environmentSample.xy)*cosine/lightPDF*weight')}
        }`
          : ''
      }
      if ${store.skybox === SkyboxType.Plain} {
        let direction=normalize(${runtime ? 'lightingParameters.sun.xyz' : `vec3f(${store.sunDirection.join(',')})`});
        var visible=false;
        ${'visible=!sceneAnyHit(Ray(point,direction),f32max);'}
        if visible{${add(`brdf(surface,-ray.dir,direction)*PI*max(0.0,dot(normal,direction))*${runtime ? 'lightingParameters.sun.w' : store.sunIntensity}`)}}
      }
      ${residualDepth ? 'let next=residualSample(surface,-ray.dir,bounce);' : 'let next=sampleBSDF(surface,-ray.dir);'}
      ${
        recordShutter
          ? `if bounce==0u{
        shutterDirect=color;shutterGain=next.weight;shutterIncident=next.direction;
        shutterTransmission=next.delta&&dot(next.direction,normal)<0.;
        shutterSide=u32(dot(face.plane.xyz,(inverse*vec4f(ray.dir,0)).xyz)<0.);
      }`
          : ''
      }
      throughput*=next.weight;
      if !(next.pdf>0.0)||!all(abs(throughput)<vec3f(f32max))||max(throughput.x,max(throughput.y,throughput.z))<1e-8{break;}
      previousBSDFPDF=next.pdf;
      previousDelta=next.delta;ray=Ray(offsetRay(position,select(-geometric,geometric,dot(next.direction,geometric)>=0.)),next.direction);
      if bounce>=2u {
        let survive=clamp(max(throughput.x,max(throughput.y,throughput.z)),0.05,0.95);
        if independent1D(${SampleDimension.Roulette}u)>survive{break;}
        throughput/=survive;
      }
      bounce++;
    }
    return color;
  }
  `;
};
