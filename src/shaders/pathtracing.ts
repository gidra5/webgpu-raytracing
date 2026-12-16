import {
  usesSharedGI,
  SkyboxType,
  ShadingModel,
  type RendererSettings,
} from '../store';
import { giSamplingModule } from './giSampling';
import { SampleDimension } from '../sampling/types';
export default (
  store: RendererSettings,
  emitterCount: number,
  environment = false,
  runtime = false,
  residualDepth = 0
) => {
  const pbr = store.shadingModel === ShadingModel.MetallicRoughness;
  const bounceCount = residualDepth
    ? `${residualDepth}u`
    : runtime
      ? 'u32(lightingParameters.shading.z)'
      : `${store.gi.bouncesDepth}u`;
  const vertexCount = bounceCount;
  const add = (value: string) => `color+=throughput*${value};`;
  return /* wgsl */ `
  ${usesSharedGI(store) && store.gi.coherentSampling ? giSamplingModule(true) : ''}
  fn tracePath(
    firstHit:ptr<function,BVHIntersectionResult>,initialRay:Ray
  )->vec3f {
    var ray=initialRay;var throughput=vec3f(1);var color=vec3f(0);var previousBSDFPDF=0.0;
    ${pbr ? 'var previousDelta=false;' : ''}
    for(var bounce=0u;bounce<${vertexCount};bounce++) {
      sampleContext.vertex=bounce;
      var hit:BVHIntersectionResult;
      if bounce==0u{${residualDepth ? 'if residualAnchor.hit{hit=residualAnchor;}else{hit=rayIntersectBVH(ray,primaryCameraInterval(ray));}' : 'hit=primaryScene(ray,primaryCameraInterval(ray));'}}else{hit=scene(ray,Interval(min_dist,f32max));}
      if bounce==0u{
        for(var peel=0u;peel<layer;peel++){if !hit.hit{break;}hit=primaryScene(ray,Interval(hit.barycentric.x+0.00001,primaryCameraInterval(ray).max));}
      }
      if bounce==0u{*firstHit=hit;}
      ${''}
      if !hit.hit {
        if bounce==0u{${add('sampleSkyboxBackground(ray.dir)')}}
        if bounce>0u {
          ${
            environment
              ? `let lightPDF=environmentPDF(ray.dir);let weight=${pbr ? 'select(previousBSDFPDF/max(1e-10,previousBSDFPDF+lightPDF),1.,previousDelta)' : 'previousBSDFPDF/max(1e-10,previousBSDFPDF+lightPDF)'};${add('sampleSkybox(ray.dir)*weight')}`
              : add('sampleSkybox(ray.dir)')
          }
        }
        break;
      }
      let face=faces[hit.faceIdx];
      var surface:Surface;var geometric:vec3f;
      surfaceLod=textureLOD(hit,ray);${residualDepth ? 'if bounce==0u&&residualAnchor.hit{surfaceLod=0.;}' : ''}surface=surfaceAt(hit,ray);
      ${residualDepth ? 'if bounce==0u{residualSetGuide(hit,surface);}' : ''}
      let inverse=models[hit.objectIdx].inverseWorld;
      geometric=normalize(transpose(mat3x3f(inverse[0].xyz,inverse[1].xyz,inverse[2].xyz))*face.plane.xyz);
      let material=materials[face.materialIdx];
      // Opaque backs block transport. Geometric primary peels still evaluate
      // a single-sided surface’s outward diffuse field without flipping it.
      if material.doubleSided==0u&&bounce>0u&&dot(geometric,ray.dir)>0.0{break;}
      if (material.doubleSided!=0u${pbr ? '||material.transmission>0.' : ''})&&dot(geometric,ray.dir)>0.0{geometric=-geometric;}
      ${store.shadingModel === ShadingModel.Diffuse ? 'surface.metallic=-1.0;' : ''}
      let normal=surface.normal;
      var position=ray.pos+ray.dir*hit.barycentric.x;
      let point=offsetRay(position,geometric);
      // Mesh-light NEE below owns direct emission after the first vertex.
      // Suppress competing BSDF emitter hits so they are not counted twice.
      if bounce==0u||${emitterCount}u==0u${pbr ? '||previousDelta' : ''}{${add('surface.emission')}}
      ${add('directRadiance(surface,point,-ray.dir)')}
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
      ${''}
      ${residualDepth ? 'let next=residualSample(surface,-ray.dir,bounce);' : 'let next=sampleBSDF(surface,-ray.dir);'}
      throughput*=next.weight;
      if !(next.pdf>0.0)||!all(abs(throughput)<vec3f(f32max))||max(throughput.x,max(throughput.y,throughput.z))<1e-8{break;}
      previousBSDFPDF=next.pdf;
      ${pbr ? 'previousDelta=next.delta;ray=Ray(offsetRay(position,select(-geometric,geometric,dot(next.direction,geometric)>=0.)),next.direction);' : 'ray=Ray(point,next.direction);'}
      if bounce>=2u {
        let survive=clamp(max(throughput.x,max(throughput.y,throughput.z)),0.05,0.95);
        if independent1D(${SampleDimension.Roulette}u)>survive{break;}
        throughput/=survive;
      }
    }
    ${''}
    return color;
  }
  ${''}
  `;
};
