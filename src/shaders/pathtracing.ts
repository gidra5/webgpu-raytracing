import { SkyboxType, type RendererSettings } from '../store';
export default (
  store: RendererSettings,
  emitterCount: number,
  environment = false
) => /* wgsl */ `
  fn pixelColor(_hit: ptr<function, BVHIntersectionResult>, _ray: Ray, maxDist: f32) -> vec3f {
    var total = vec3f(0);
    for (var sampleIdx=0u; sampleIdx<${store.samplesPerBounce}u; sampleIdx++) {
      var ray = _ray;
      var throughput = vec3f(1);
      var color = vec3f(0);
      var previousBSDFPDF=0.0;
      for (var bounce=0u; bounce<${store.bouncesDepth}u; bounce++) {
        var hit = scene(ray, Interval(select(min_dist,${store.near},bounce==0u),select(f32max,${store.far},bounce==0u)));
        if bounce==0u {for(var peel=0u;peel<layer;peel++){if !hit.hit{break;}hit=scene(ray,Interval(hit.barycentric.x+0.00001,${store.far}));}}
        if bounce == 0u { *_hit = hit; }
        if !hit.hit {
          if bounce==0u && ${store.skybox === SkyboxType.Exr} {color+=throughput*sampleSkyboxBackground(ray.dir);}
          if bounce>0u {
            ${environment ? `let lightPDF=environmentPDF(ray.dir);let weight=previousBSDFPDF/max(1e-10,previousBSDFPDF+lightPDF);color+=throughput*sampleSkybox(ray.dir)*weight;` : `color+=throughput*sampleSkybox(ray.dir);`}
          }
          break;
        }
        let f = faces[hit.faceIdx];
        surfaceLod=textureLOD(hit,ray);
        let surface=surfaceAt(hit,ray);
        let normal=surface.normal;
        let inverse=models[hit.objectIdx].inverseWorld;
        var geometric=normalize(transpose(mat3x3f(inverse[0].xyz,inverse[1].xyz,inverse[2].xyz))*f.plane.xyz);
        if dot(geometric,ray.dir)>0.0 {geometric=-geometric;}
        let p=offsetRay(ray.pos+ray.dir*hit.barycentric.x,geometric);
        if bounce==0u || ${emitterCount}u==0u { color+=throughput*surface.emission; }
        color+=throughput*directRadiance(surface,p,-ray.dir);
        ${environment ? `let environmentSample=importanceSampleSkybox(random_2());let direction=uv_to_direction(environmentSample.xy);let cosine=max(0.0,dot(normal,direction));if cosine>0.0 && environmentSample.z>0.0 && !sceneAnyHit(Ray(p,direction),f32max){let lightPDF=environmentSample.z;let weight=select(1.0,lightPDF/max(1e-10,lightPDF+bsdfPDF(surface,-ray.dir,direction)),bounce+1u<${store.bouncesDepth}u);color+=throughput*brdf(surface,-ray.dir,direction)*sampleSkyboxTexture(environmentSample.xy)*cosine/lightPDF*weight;}` : ''}
        if ${store.skybox === SkyboxType.Plain} {
          let direction = normalize(vec3f(${store.sunDirection.join(',')}));
          if !sceneAnyHit(Ray(p,direction),f32max) { color += throughput * brdf(surface,-ray.dir,direction) * PI * max(0.0,dot(normal,direction)) * ${store.sunIntensity}; }
        }
        let next=sampleBSDF(surface,-ray.dir);
        throughput*=next.weight;
        if !(next.pdf>0.0) || !all(abs(throughput)<vec3f(f32max)) || max(throughput.x,max(throughput.y,throughput.z))<1e-8 {break;}
        previousBSDFPDF=next.pdf;
        ray=Ray(p,next.direction);
        if bounce >= 2u {
          let survive=clamp(max(throughput.x,max(throughput.y,throughput.z)),0.05,0.95);
          if random_1()>survive { break; }
          throughput /= survive;
        }
      }
      total += color;
    }
    return total / ${store.samplesPerBounce};
  }

`;
