import { SkyboxType, type RendererSettings } from '../store';
/** Independent direct-light evaluator and full-scene reflected continuation. */
export default (
  settings: RendererSettings,
  emitterCount: number,
  environment: boolean
) => /* wgsl */ `
  struct TransportHit {
    hit:BVHIntersectionResult,ray:Ray,position:vec3f,geometric:vec3f,surface:Surface,
  }
  // Invocation-local first segment shared by prediction and optional reference.
  var<private> transportSecondary:BVHIntersectionResult;
  var<private> transportSecondaryReady:bool;
  fn transportPrimary(u:Primary,pixel:vec2u)->TransportHit {
    let film=vec2f(pixel)+vec2f(0.5)+(vec2f(u[0],u[1])-0.5)*${settings.camera.jitterStrength};
    let ray=cameraRay(film,viewMatrix);var hit=scene(ray,Interval(${settings.camera.near},${settings.camera.far}));
    for(var peel=0u;peel<layer;peel++){if !hit.hit{break;}hit=scene(ray,Interval(hit.barycentric.x+0.00001,${settings.camera.far}));}
    var result:TransportHit;result.ray=ray;result.hit=hit;result.position=ray.dir;
    if hit.hit {
      result.position=ray.pos+ray.dir*hit.barycentric.x;
      surfaceLod=textureLOD(hit,ray);result.surface=surfaceAt(hit,ray);result.surface.metallic=-1.0;
      let inverse=models[hit.objectIdx].inverseWorld;
      result.geometric=normalize(transpose(mat3x3f(inverse[0].xyz,inverse[1].xyz,inverse[2].xyz))*faces[hit.faceIdx].plane.xyz);
      if dot(result.geometric,ray.dir)>0.0{result.geometric=-result.geometric;}
    }return result;
  }
  fn transportCosine(u:vec2f,n:vec3f)->vec3f {
    let axis=select(vec3f(0,1,0),vec3f(1,0,0),abs(n.y)>0.9);
    let tangent=normalize(cross(axis,n));let bitangent=cross(n,tangent);
    let radius=sqrt(u.x);let phi=TWO_PI*u.y;
    return normalize(tangent*(radius*cos(phi))+bitangent*(radius*sin(phi))+n*sqrt(max(0.0,1.0-u.x)));
  }
  fn transportDirect(surface:Surface,point:vec3f,view:vec3f,u:Primary,visibility:bool)->vec3f {
    var value=punctualRadiance(surface,point,view,visibility);
    ${
      settings.skybox === SkyboxType.Plain
        ? `
    let sun=normalize(vec3f(${settings.sunDirection.join(',')}));
    if dot(surface.normal,sun)>0.0 {if !visibility || !sceneAnyHit(Ray(point,sun),f32max){value+=surface.base*max(0.0,dot(surface.normal,sun))*${settings.sunIntensity};}}`
        : ''
    }
    let areaProbability=${emitterCount > 0 ? (settings.skybox !== SkyboxType.None ? '0.5' : '1.0') : '0.0'};
    if u[3]<areaProbability {
      value+=emitterRadiance(surface,point,view,vec3f(u[3]/max(areaProbability,1e-20),u[4],u[5]),visibility)/areaProbability;
    }else{
      ${
        settings.skybox !== SkyboxType.None
          ? environment
            ? `
      let sample=importanceSampleSkybox(vec2f(u[4],u[5]));let direction=uv_to_direction(sample.xy);
      let cosine=max(0.0,dot(surface.normal,direction));
      if cosine>0.0 && sample.z>0.0 {if !visibility || !sceneAnyHit(Ray(point,direction),f32max){value+=surface.base*INV_PI*cosine*sampleSkyboxTexture(sample.xy)/(sample.z*(1.0-areaProbability));}}`
            : `
      let direction=transportCosine(vec2f(u[4],u[5]),surface.normal);
      if !visibility || !sceneAnyHit(Ray(point,direction),f32max){value+=surface.base*sampleSkybox(direction)/(1.0-areaProbability);}`
          : ''
      }
    }return value;
  }
  fn transportEmission(info:TransportHit)->vec3f {
    if info.hit.hit{return info.surface.emission;}
    ${settings.skybox === SkyboxType.Exr ? 'return sampleSkyboxBackground(info.ray.dir);' : 'return vec3f(0);'}
  }
  fn directSourceIdentity(choice:f32)->u32 {
    let areaProbability=${emitterCount > 0 ? (settings.skybox !== SkyboxType.None ? '0.5' : '1.0') : '0.0'};
    if choice<areaProbability{return emitterIdentity(choice/max(areaProbability,1e-20));}return 0u;
  }
  fn transportIsIndirect(u:Primary)->bool {
    return ${settings.gi.enabled && settings.gi.bouncesDepth > 1} && u[2]>=0.5;
  }
  fn transportBranchScale()->f32{return ${settings.gi.enabled && settings.gi.bouncesDepth > 1 ? '2.0' : '1.0'};}
  // Reflected radiance only. Emission and escaped environment are already in direct lighting.
  fn transportReflectedContinuation(initial:Ray)->vec3f {
    var ray=initial;var throughput=vec3f(1);var color=vec3f(0);
    for(var bounce=0u;bounce<${Math.max(0, settings.gi.bouncesDepth - 1)}u;bounce++) {
      var hit=transportSecondary;
      if bounce!=0u || !transportSecondaryReady{hit=scene(ray,Interval(min_dist,f32max));}
      if !hit.hit{break;}
      surfaceLod=textureLOD(hit,ray);var surface=surfaceAt(hit,ray);surface.metallic=-1.0;
      let inverse=models[hit.objectIdx].inverseWorld;
      var normal=normalize(transpose(mat3x3f(inverse[0].xyz,inverse[1].xyz,inverse[2].xyz))*faces[hit.faceIdx].plane.xyz);
      if dot(normal,ray.dir)>0.0{normal=-normal;}
      let point=offsetRay(ray.pos+ray.dir*hit.barycentric.x,normal);
      color+=throughput*transportDirect(surface,point,-ray.dir,transportUniform(),true);
      throughput*=surface.base;
      ray=Ray(point,transportCosine(random_2(),surface.normal));
    }return color;
  }
  fn transportFullReference(info:TransportHit,u:Primary)->vec3f {
    let emission=transportEmission(info);if !info.hit.hit{return emission;}
    let point=offsetRay(info.position,info.geometric);
    if !transportIsIndirect(u){return emission+transportBranchScale()*transportDirect(info.surface,point,-info.ray.dir,u,true);}
    let direction=transportCosine(vec2f(u[4],u[5]),info.surface.normal);
    return emission+transportBranchScale()*info.surface.base*transportReflectedContinuation(Ray(point,direction));
  }
  fn transportFootprint(info:TransportHit,u:Primary,pixel:vec2u)->f32 {
    if !info.hit.hit{return 0.0;}
    let film=vec2f(pixel)+vec2f(0.5)+(vec2f(u[0],u[1])-0.5)*${settings.camera.jitterStrength};
    let rx=cameraRay(film+vec2f(1,0),viewMatrix);let ry=cameraRay(film+vec2f(0,1),viewMatrix);
    let dx=dot(info.geometric,rx.dir);let dy=dot(info.geometric,ry.dir);
    if abs(dx)<1e-8 || abs(dy)<1e-8{return 0.0;}
    let px=rx.pos+rx.dir*(dot(info.position-rx.pos,info.geometric)/dx);
    let py=ry.pos+ry.dir*(dot(info.position-ry.pos,info.geometric)/dy);
    return length(cross(px-info.position,py-info.position));
  }
`;
