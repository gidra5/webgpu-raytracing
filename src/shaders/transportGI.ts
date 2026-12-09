import type { RendererSettings } from '../store';
import { diffuseConnectionWGSL } from './diffuseConnection';
/** Connections read only the frozen previous frame. Geometric layers are not bounce orders. */
export default (settings: RendererSettings) => /* wgsl */ `
  ${diffuseConnectionWGSL}
  struct TransportConnection {slot:u32,pdf:f32}
  fn transportConnection(pixel:vec2u,choice:f32)->TransportConnection {
    let low=vec2u(max(vec2i(pixel)-vec2i(2),vec2i(0)));
    let high=min(pixel+vec2u(3),viewport);let span=high-low;
    let localCount=span.x*span.y*${settings.gBuffer.layers}u*SAMPLE_CAPACITY;
    var slot=0u;
    if choice<0.25 {
      slot=min(u32(choice*4.0*f32(HISTORY_PIXELS*SAMPLE_CAPACITY)),HISTORY_PIXELS*SAMPLE_CAPACITY-1u);
    }else{
      let index=min(u32((choice-0.25)/0.75*f32(localCount)),localCount-1u);
      let node=index/SAMPLE_CAPACITY;let xy=node%(span.x*span.y);
      let p=low+vec2u(xy%span.x,xy/span.x);
      slot=(p.x+p.y*viewport.x+(node/(span.x*span.y))*viewport.x*viewport.y)*SAMPLE_CAPACITY+index%SAMPLE_CAPACITY;
    }
    let bucket=slot/SAMPLE_CAPACITY;let xy=bucket%(viewport.x*viewport.y);let p=vec2u(xy%viewport.x,xy/viewport.x);
    var pdf=0.25/f32(HISTORY_PIXELS*SAMPLE_CAPACITY);
    if all(p>=low)&&all(p<high){pdf+=0.75/f32(localCount);}
    return TransportConnection(slot,pdf);
  }
  fn transportConnectionFactor(position:vec3f,normal:vec3f,geometric:vec3f,base:vec3f,c:TransportConnection,visibility:bool)->vec3f {
    let source=previousHistory.samples[c.slot];let field=previousHistory.fields[c.slot/SAMPLE_CAPACITY];
    if source.birth==0u || source.objectIdx==MISS_OBJECT || field.count<=0.0{return vec3f(0);}
    let delta=source.position-position;let distanceSquared=dot(delta,delta);
    if distanceSquared<1e-10{return vec3f(0);}
    let distance=sqrt(distanceSquared);let direction=delta/distance;
    let cosine=max(0.0,dot(normal,direction))*max(0.0,dot(source.transport.geometric,-direction));
    if cosine<=0.0{return vec3f(0);}
    if visibility {let origin=offsetRay(position,geometric);let toSource=source.position-origin;let extent=length(toSource);if sceneAnyHit(Ray(origin,toSource/extent),max(min_dist,extent-0.0001)){return vec3f(0);}}
    let area=source.transport.area/field.count;
    return diffuseConnectionFactor(base,normal,source.transport.geometric,delta,area,c.pdf);
  }
  fn transportCachedIndirect(info:TransportHit,u:Primary,pixel:vec2u,visibility:bool)->vec4f {
    if frame.counter==0u || !info.hit.hit{return vec4f(0);}
    let connection=transportConnection(pixel,u[3]);
    let factor=transportConnectionFactor(info.position,info.surface.normal,info.geometric,info.surface.base,connection,visibility);
    let reflected=previousHistory.fields[connection.slot/SAMPLE_CAPACITY].reflected;
    return vec4f(factor*reflected,select(0.0,1.0,any(factor!=vec3f(0))));
  }
  fn transportEndpointIndirect(info:TransportHit,u:Primary)->vec4f {
    let ray=Ray(offsetRay(info.position,info.geometric),transportCosine(vec2f(u[4],u[5]),info.surface.normal));
    transportSecondary=scene(ray,Interval(min_dist,f32max));transportSecondaryReady=true;
    if frame.counter==0u || !transportSecondary.hit{return vec4f(0);}
    let hit=transportSecondary;let position=ray.pos+ray.dir*hit.barycentric.x;
    let inverse=models[hit.objectIdx].inverseWorld;
    let ng=normalize(transpose(mat3x3f(inverse[0].xyz,inverse[1].xyz,inverse[2].xyz))*faces[hit.faceIdx].plane.xyz);
    let side=u32(dot(ng,ray.dir)<0.0);
    var point:HistorySample;point.position=position;point.objectIdx=hit.objectIdx;
    let projected=projectHistorySample(point);
    if projected.z<=0.0||!all(projected.xy>=vec2f(0))||!all(projected.xy<viewportf){return vec4f(0);}
    let center=vec2i(projected.xy);var bestDistance=f32max;var reflected=vec3f(0);var matched=false;
    for(var dy=-1;dy<=1;dy++){for(var dx=-1;dx<=1;dx++) {
      let pixel=center+vec2i(dx,dy);if any(pixel<vec2i(0))||any(pixel>=vec2i(viewport)){continue;}
      for(var depth=0u;depth<${settings.gBuffer.layers}u;depth++) {
        let bucket=u32(pixel.x)+u32(pixel.y)*viewport.x+depth*viewport.x*viewport.y;
        // Bins are in current-view coordinates; linked records and field buckets retain their old ownership.
        var link=atomicLoad(&currentHistory.heads[bucket]);
        while link>0u {
          let slot=link-1u;link=previousHistory.links[slot];
          let source=previousHistory.samples[slot];
          let field=previousHistory.fields[slot/SAMPLE_CAPACITY];
          if field.count<4.0||any(field.reflected<vec3f(0)){continue;}
          if source.birth==0u||source.objectIdx!=hit.objectIdx||source.faceIdx!=hit.faceIdx||source.frontFace!=side{continue;}
          let separation=distance(source.position,position);
          let radius=2.0*sqrt(max(0.0,source.transport.area/max(source.weight,1e-20)));
          if separation<radius&&separation<bestDistance{bestDistance=separation;reflected=field.reflected;matched=true;}
        }
      }
    }}
    return vec4f(info.surface.base*reflected,select(0.0,1.0,matched));
  }
  // An independently sampled path through the frozen discrete operator, truncated at K.
  // The ordinary predictor instead propagates total accumulated radiance D + T R.
  fn transportLayerReference(info:TransportHit,u:Primary,pixel:vec2u)->vec3f {
    if frame.counter==0u || !info.hit.hit{return vec3f(0);}
    var position=info.position;var normal=info.surface.normal;var geometric=info.geometric;var base=info.surface.base;
    var receiver=pixel;var choice=u[3];var throughput=vec3f(1);var value=vec3f(0);
    for(var bounce=0u;bounce<${Math.max(0, settings.gi.bouncesDepth - 1)}u;bounce++) {
      let c=transportConnection(receiver,choice);
      let factor=transportConnectionFactor(position,normal,geometric,base,c,true);
      throughput*=factor;if !any(abs(throughput)>vec3f(0)){break;}
      let source=previousHistory.samples[c.slot];let bucket=c.slot/SAMPLE_CAPACITY;
      value+=throughput*previousHistory.fields[bucket].direct;
      position=source.position;normal=source.transport.normal;geometric=source.transport.geometric;
      base=source.transport.baseColor;
      let xy=bucket%(viewport.x*viewport.y);receiver=vec2u(xy%viewport.x,xy/viewport.x);
      choice=min(random_1(),0.99999994);
    }return value;
  }
`;
