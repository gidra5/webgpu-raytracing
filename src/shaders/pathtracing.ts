import {
  SkyboxType,
  ShadingModel,
  usesLegacyGI,
  type RendererSettings,
} from '../store';
import { giSamplingModule } from './giSampling';
import { SamplingPass, SampleDimension } from '../sampling/types';
/** One integrator; GI additionally records local suffixes and accepts a retained root. */
export default (
  store: RendererSettings,
  emitterCount: number,
  environment = false,
  runtime = false,
  secondary = false
) => {
  const gi = usesLegacyGI(store);
  const pbr = store.shadingModel === ShadingModel.MetallicRoughness;
  const progressive = gi;
  const coherent = progressive && store.gi.coherentSampling;
  const vertices = store.gi.bouncesDepth + Number(progressive);
  const bounceCount =
    runtime && !gi
      ? 'u32(lightingParameters.shading.z)'
      : `${store.gi.bouncesDepth}u`;
  const vertexCount = runtime && !gi ? bounceCount : `${vertices}u`;
  const oneHop = progressive && store.gi.bouncesDepth === 1;
  const recordSuffix = gi && !oneHop;
  const recordVertex = /* wgsl */ `
    var node:HistorySample;node.position=position;node.gi.flags=sunFlags;
    node.faceIdx=hit.faceIdx;node.objectIdx=hit.objectIdx;node.birth=counter+1u;node.weight=1.0;
    node.frontFace=u32(dot(worldNormalForGeometry(Geometry(node.position,1,hit.faceIdx,hit.objectIdx)),ray.dir)<0.0);
  `;
  const add = (value: string) =>
    gi
      ? `{let term=${value};giTraceLocal+=term;color+=throughput*term;}`
      : `color+=throughput*${value};`;
  return /* wgsl */ `
  ${coherent ? giSamplingModule(true) : ''}
  ${gi ? 'struct GITraceVertex {sample:HistorySample,local:vec3f,edge:vec3f} var<private> giTraceLocal:vec3f; var<private> giTraceSunFlags:u32;' : ''}
  fn ${gi ? 'tracePathCore' : 'tracePath'}(
    firstHit:ptr<function,BVHIntersectionResult>,initialRay:Ray
    ${gi ? ',root:GIRecordSurface,overrideRoot:bool' : ''}
    ${progressive ? ',reuseCached:bool' : ''}
    ${coherent ? ',observationPixel:vec2u' : ''}
  )->vec3f {
    var ray=initialRay;var throughput=vec3f(1);var color=vec3f(0);var previousBSDFPDF=0.0;
    ${pbr ? 'var previousDelta=false;' : ''}
    ${gi ? 'giTraceSunFlags=0u;' : ''}
    ${recordSuffix ? `var giVertices:array<GITraceVertex,${vertices}>;var giStored=0u;var giTerminal=vec3f(0);` : ''}
    for(var bounce=0u;bounce<${vertexCount};bounce++) {
      sampleContext.vertex=bounce;
      ${progressive ? `if bounce>=${store.gi.bouncesDepth}u&&!reuseCached{break;}` : ''}
      ${gi ? 'giTraceLocal=vec3f(0);' : ''}
      var hit:BVHIntersectionResult;
      ${gi ? 'if bounce==0u&&overrideRoot{hit=root.hit;}else{' : ''}
      if bounce==0u{hit=primaryScene(ray,primaryCameraInterval(ray));}else{hit=scene(ray,Interval(min_dist,f32max));}
      ${gi ? '}' : ''}
      if bounce==0u ${gi ? '&&!overrideRoot' : ''} {
        for(var peel=0u;peel<layer;peel++){if !hit.hit{break;}hit=primaryScene(ray,Interval(hit.barycentric.x+0.00001,primaryCameraInterval(ray).max));}
      }
      if bounce==0u{*firstHit=hit;}
      ${
        progressive
          ? `
      // Only observation passes read the prepared, frozen population. Primary
      // preparation and secondary initialization never read concurrent writes.
      if reuseCached&&bounce>0u&&hit.hit {
        let lookup=giLookupResult(hit,ray);let cached=lookup.slot;
        if cached==0xffffffffu {
          if lookup.reason==1u{}
          else{if lookup.reason==3u{}}
        }
        if cached!=0xffffffffu {

          let sample=${secondary ? 'giLoad' : 'loadCurrentSample'}(cached);
          var incoming=sample.contribution-giEmission(sample);
          ${emitterCount === 0 ? 'surfaceLod=textureLOD(hit,ray);incoming+=surfaceAt(hit,ray).emission;' : ''}
          color+=throughput*incoming;${recordSuffix ? 'giTerminal=incoming;' : ''}break;
        }
      }`
          : ''
      }
      if !hit.hit {
        if bounce==0u&&${store.skybox === SkyboxType.Exr}{${add('sampleSkyboxBackground(ray.dir)')}}
        if bounce>0u {
          ${
            environment
              ? `let lightPDF=environmentPDF(ray.dir);let weight=${pbr ? 'select(previousBSDFPDF/max(1e-10,previousBSDFPDF+lightPDF),1.,previousDelta)' : 'previousBSDFPDF/max(1e-10,previousBSDFPDF+lightPDF)'};${add('sampleSkybox(ray.dir)*weight')}`
              : add('sampleSkybox(ray.dir)')
          }
        }
        ${recordSuffix ? 'giTerminal=giTraceLocal;' : ''}break;
      }
      let face=faces[hit.faceIdx];
      var surface:Surface;var geometric:vec3f;
      ${gi ? 'if bounce==0u&&overrideRoot {surface=root.surface;geometric=root.geometric;}else{' : ''}
      surfaceLod=textureLOD(hit,ray);surface=surfaceAt(hit,ray);
      let inverse=models[hit.objectIdx].inverseWorld;
      geometric=normalize(transpose(mat3x3f(inverse[0].xyz,inverse[1].xyz,inverse[2].xyz))*face.plane.xyz);
      let material=materials[face.materialIdx];
      // Opaque backs block transport. Geometric primary peels still evaluate
      // a single-sided surface’s outward diffuse field without flipping it.
      if material.doubleSided==0u&&bounce>0u&&dot(geometric,ray.dir)>0.0{break;}
      if (material.doubleSided!=0u${pbr ? '||material.transmission>0.' : ''})&&dot(geometric,ray.dir)>0.0{geometric=-geometric;}
      ${gi ? '}' : ''}
      ${store.shadingModel === ShadingModel.Diffuse ? 'surface.metallic=-1.0;' : ''}
      let normal=surface.normal;
      var position=ray.pos+ray.dir*hit.barycentric.x;
      ${gi ? 'if bounce==0u&&overrideRoot{position=root.position;}' : ''}
      let point=offsetRay(position,geometric);
      // Mesh-light NEE below owns direct emission after the first vertex.
      // Suppress competing BSDF emitter hits so they are not counted twice.
      if bounce==0u||${emitterCount}u==0u${pbr ? '||previousDelta' : ''}{${add('surface.emission')}}
      ${add('directRadiance(surface,point,-ray.dir)')}
      ${
        environment
          ? `
        var environmentUV=sample2D(${SampleDimension.Environment}u);
        ${coherent ? 'if reuseCached&&bounce==0u{environmentUV=giCoherent2(environmentUV,observationPixel,seed,layer,viewport,0x91e10da5u);}' : ''}
        let environmentSample=importanceSampleSkybox(environmentUV);
        let direction=uv_to_direction(environmentSample.xy);let cosine=max(0.0,dot(normal,direction));
        if cosine>0.0&&environmentSample.z>0.0&&!sceneAnyHit(Ray(point,direction),f32max) {
          let lightPDF=environmentSample.z;
          let weight=select(1.0,lightPDF/max(1e-10,lightPDF+bsdfPDF(surface,-ray.dir,direction)),bounce+1u<${bounceCount}${progressive ? `||(reuseCached&&bounce<${store.gi.bouncesDepth}u)` : ''});
          ${add('brdf(surface,-ray.dir,direction)*sampleSkyboxTexture(environmentSample.xy)*cosine/lightPDF*weight')}
        }`
          : ''
      }
      ${gi ? 'var sunFlags=0u;' : ''}
      if ${store.skybox === SkyboxType.Plain} {
        let direction=normalize(${runtime ? 'lightingParameters.sun.xyz' : `vec3f(${store.sunDirection.join(',')})`});
        var visible=false;
        ${
          gi
            ? `
        // The sun is a deterministic directional source. Geometry/lighting edits
        // reset history, so its visibility at an exact retained point is stable.
        if bounce==0u&&overrideRoot&&(root.flags&GI_SUN_KNOWN)!=0u {
          visible=(root.flags&GI_SUN_VISIBLE)!=0u;
        }else{visible=!sceneAnyHit(Ray(point,direction),f32max);}
        sunFlags=GI_SUN_KNOWN|select(0u,GI_SUN_VISIBLE,visible);
        if bounce==0u{giTraceSunFlags=sunFlags;}
        `
            : 'visible=!sceneAnyHit(Ray(point,direction),f32max);'
        }
        if visible{${add(`brdf(surface,-ray.dir,direction)*PI*max(0.0,dot(normal,direction))*${runtime ? 'lightingParameters.sun.w' : store.sunIntensity}`)}}
      }
      ${
        recordSuffix
          ? `
        ${recordVertex}
        giVertices[bounce]=GITraceVertex(node,giTraceLocal,vec3f(0));giStored=bounce+1u;`
          : oneHop
            ? `
        // With one secondary vertex, its suffix is just the local observation;
        // queue it directly instead of allocating and walking a private array.
        if bounce>0u {
          ${recordVertex}
          // NEE suppresses this vertex's emission in the camera estimator.
          // A stored local radiance field still includes its own emission.
          giQueue(node,giTraceLocal${emitterCount > 0 ? '+surface.emission' : ''});
        }`
            : ''
      }
      ${progressive ? `if bounce==${store.gi.bouncesDepth}u{break;}` : ''}
      ${
        coherent
          ? `
      var bsdfUV=sample2D(${SampleDimension.BSDF}u);
      if reuseCached&&bounce==0u{bsdfUV=giCoherent2(bsdfUV,observationPixel,seed,layer,viewport,0x735a2d97u);}
      let next=sampleBSDFWithUV(surface,-ray.dir,bsdfUV);
      `
          : 'let next=sampleBSDF(surface,-ray.dir);'
      }
      ${recordSuffix ? 'giVertices[bounce].edge=next.weight;' : ''}
      throughput*=next.weight;
      if !(next.pdf>0.0)||!all(abs(throughput)<vec3f(f32max))||max(throughput.x,max(throughput.y,throughput.z))<1e-8{break;}
      previousBSDFPDF=next.pdf;
      ${pbr ? 'previousDelta=next.delta;ray=Ray(offsetRay(position,select(-geometric,geometric,dot(next.direction,geometric)>=0.)),next.direction);' : 'ray=Ray(point,next.direction);'}
      if bounce>=2u {
        let survive=clamp(max(throughput.x,max(throughput.y,throughput.z)),0.05,0.95);
        if independent1D(${SampleDimension.Roulette}u)>survive{${recordSuffix ? 'giVertices[bounce].edge=vec3f(0);' : ''}break;}
        throughput/=survive;${recordSuffix ? 'giVertices[bounce].edge/=survive;' : ''}
      }
    }
    ${
      recordSuffix
        ? `
      var suffix=giTerminal;
      for(var n=giStored;n>0u;n--) {
        let vertex=giVertices[n-1u];suffix=vertex.local+vertex.edge*suffix;
        // Restore only this vertex's emission for publication. Adding it to
        // suffix itself would count it again in preceding vertices' NEE.
        if n>1u{giQueue(vertex.sample,suffix${emitterCount > 0 ? '+giEmission(vertex.sample)' : ''});}
      }`
        : ''
    }
    return color;
  }
  ${
    gi
      ? `
    fn tracePath(firstHit:ptr<function,BVHIntersectionResult>,ray:Ray)->vec3f {
      var root:GIRecordSurface;return tracePathCore(firstHit,ray,root,false${progressive ? ',false' : ''}${coherent ? ',vec2u(0)' : ''});
    }
    fn tracePathFromSurface(firstHit:ptr<function,BVHIntersectionResult>,root:GIRecordSurface)->vec3f {
      return tracePathCore(firstHit,root.ray,root,true${progressive ? ',false' : ''}${coherent ? ',vec2u(0)' : ''});
    }
    fn traceGIFromSurface(firstHit:ptr<function,BVHIntersectionResult>,root:GIRecordSurface,pixel:vec2u,observation:u32)->vec3f {
      beginSampling(pixel,layer,${SamplingPass.GIObservation}u,observation);
      return tracePathCore(firstHit,root.ray,root,true${progressive ? ',true' : ''}${coherent ? ',pixel' : ''});
    }`
      : ''
  }
  `;
};
