import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { sampleHistoryTypes } from '../src/shaders/sampleHistory';
import { sparseHistoryLayout } from '../src/sparseHistory';
import { opticalCompactWGSL } from '../src/shaders/opticalCompact';
import { specularStatisticsWGSL } from '../src/rays/connections';
import { planarVisibilityWGSL } from '../src/shaders/planarPath';

it('reprojects flat mirror and glass paths over large translations with exact Snell geometry', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const output = gpu.createStorageBuffer(
    64 * 4,
    'Planar optics regression',
    GPUBufferUsage.COPY_SRC
  );
  const read = gpu.device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    const p = await gpu.computePipelineAsync({
      shader: (x) => `
      ${sampleHistoryTypes(1, 1, false, 0, undefined, false, true, false, sparseHistoryLayout([{ width: 1, height: 1, layers: 1 }], 1, 127, true))}
      const f32max=3.402823e38;const PI=3.141592653589793;
      struct Face{p0:vec3f,e1:vec3f,e2:vec3f,plane:vec4f,materialIdx:u32}
      struct Model{world:mat4x4f,inverseWorld:mat4x4f}
      struct Material{color:vec3f,transmission:f32,ior:f32,metallic:f32,roughness:f32,textureLayers:vec4i}
      struct Geometry{point:vec3f,weight:f32,face:u32,object:u32}struct Lighting{shading:vec4f}
      var<private> lightingParameters:Lighting;var<private> curved:bool;
      var<private> faces:array<Face,3>;var<private> models:array<Model,1>;var<private> materials:array<Material,2>;
      fn faceVertexTexture(f:Face,i:u32)->vec2f{return select(select(vec2f(0),vec2f(1,0),i==1u),vec2f(0,1),i==2u);}
      fn faceVertexNormal(f:Face,i:u32)->vec3f{if curved&&i==1u{return normalize(f.plane.xyz+vec3f(.1,0,0));}return f.plane.xyz;}
      fn worldNormalForGeometry(g:Geometry)->vec3f{return faces[g.face].plane.xyz;}
      fn connectionPending(c:SpecularConnection)->bool{return c.state!=0u&&(c.state&0xc0000000u)==0u;}
      struct Ray{pos:vec3f,dir:vec3f}var<private> blocker:vec4f;var<private> shadowChecks:u32;
      fn offsetRay(p:vec3f,n:vec3f)->vec3f{return p+1e-5*n;}
      fn sceneAnyHit(ray:Ray,limit:f32)->bool{shadowChecks++;if blocker.w==0.||abs(ray.dir.z)<1e-8{return false;}let t=(blocker.z-ray.pos.z)/ray.dir.z;let x=ray.pos.x+t*ray.dir.x;return t>1e-5&&t<limit&&x>blocker.x&&x<blocker.y;}
      ${specularStatisticsWGSL}${opticalCompactWGSL}${planarVisibilityWGSL}
      ${x.bindVarBuffer('storage', 'result:array<f32>', output)}
      fn root(position:vec3f,camera:vec3f,event:u32,pdf:f32)->HistorySample{
        var s:HistorySample;s.position=position;s.frontFace=1u;s.directionOutgoing=normalize(camera-position);s.optical.event=event;s.directionPDF=pdf;
        let scatter=opticalScatterValue(s,position,s.directionOutgoing);s.direction=scatter.direction;s.directionTransport=scatter.weight;s.directionUpdates=1u;s.directionObservations=7u;
        s.connection=SpecularConnection(position,s.direction,vec3f(1),vec3f(0),0u,0u,0x80000001u,1u);s.contribution=vec3f(2,3,4);return s;
      }
      @compute @workgroup_size(1)fn main(){
        let identity=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));models[0]=Model(identity,identity);
        materials[0]=Material(vec3f(.9,.8,.7),0.,1.5,1.,0.,vec4i(-1));materials[1]=Material(vec3f(.8,.9,1),1.,1.5,0.,0.,vec4i(-1));
        faces[0]=Face(vec3f(-10,-10,0),vec3f(30,0,0),vec3f(0,30,0),vec4f(0,0,1,0),0u);
        faces[1]=Face(vec3f(-10,-10,1),vec3f(30,0,0),vec3f(0,30,0),vec4f(0,0,-1,0),0u);
        faces[2]=Face(vec3f(-10,-10,2),vec3f(30,0,0),vec3f(0,30,0),vec4f(0,0,-1,0),0u);
        var mirror=root(vec3f(.6,.3,0),vec3f(0,0,3),1u,-1.);mirror.optical=planarAnchor(planarRoot(mirror),vec3f(1,.5,2),2u,0u,1u,1u);
        let m=planarProject(mirror,vec3f(4,0,3));result[0]=f32(u32(m.valid));for(var c=0u;c<3u;c++){result[1u+c]=m.position[c];}
        result[4]=f32(u32(opticalCanReproject(mirror,m.position,m.outgoing)));result[5]=f32(u32(opticalCanReproject(mirror,mirror.position,normalize(vec3f(4,0,3)-mirror.position))));
        let me=opticalEvaluate(mirror,m.position,m.outgoing);result[6]=length(me.radiance-materials[0].color*mirror.contribution);
        let outside=planarProject(mirror,vec3f(200,0,3));result[7]=f32(u32(outside.valid));
        var sky=mirror;sky.optical=planarAnchor(planarRoot(sky),sky.direction,0xffffffffu,0u,0u,2u);let ms=planarProject(sky,vec3f(4,0,3));result[8]=f32(u32(ms.valid));result[9]=ms.position.x;
        lightingParameters.shading.y=1.;curved=true;result[10]=f32(u32(planarRoot(mirror).signature!=0u));curved=false;lightingParameters.shading.y=0.;
        blocker=vec4f(1.4,1.8,1,1);result[35]=f32(u32(planarVisible(mirror.optical,mirror.position,mirror.directionOutgoing)));result[36]=f32(u32(planarVisible(mirror.optical,m.position,m.outgoing)));
        let killed=planarAnchor(mirror.optical,m.ray.direction,0xffffffffu,0u,0u,3u);shadowChecks=0u;result[37]=f32(u32(planarVisible(killed,m.position,m.outgoing)));result[38]=f32(shadowChecks);let escaped=planarAnchor(mirror.optical,m.ray.direction,0xffffffffu,0u,0u,2u);result[39]=f32(u32(planarVisible(escaped,m.position,m.outgoing)));blocker=vec4f(0);
        var chain=root(vec3f(2./3.,.2*2./3.,0),vec3f(0,0,3),1u,-1.);chain.optical=planarAppend(planarRoot(chain),1u,0u,1u,1u,-1.,vec3f(0));chain.optical=planarAnchor(chain.optical,vec3f(1,.2,.5),2u,0u,1u,1u);
        let old=planarRay(chain.optical,chain.position,chain.directionOutgoing);chain.connection.origin=old.origin;chain.connection.direction=old.direction;chain.connection.weight=old.weight;chain.contribution=old.weight*vec3f(2,3,4);
        let cm=planarProject(chain,vec3f(4,0,3));result[11]=f32(u32(cm.valid));result[12]=cm.position.x;result[13]=cm.ray.origin.x;
        let chainKilled=planarAnchor(chain.optical,cm.ray.direction,0xffffffffu,0u,0u,3u);blocker=vec4f(1.5,1.9,.5,1);result[40]=f32(u32(planarVisible(chainKilled,chain.position,chain.directionOutgoing)));result[41]=f32(u32(planarVisible(chainKilled,cm.position,cm.outgoing)));blocker=vec4f(0);
        faces[0].materialIdx=1u;faces[1].materialIdx=1u;faces[1].p0.z=-1.;faces[2].p0.z=-3.;faces[2].plane=vec4f(0,0,1,0);
        var glass=root(vec3f(0),vec3f(0,0,3),3u,-.96);glass.optical=planarAppend(planarRoot(glass),1u,0u,0u,3u,-.96,vec3f(0));glass.optical=planarAnchor(glass.optical,vec3f(0,0,-3),2u,0u,1u,1u);
        let go=planarRay(glass.optical,glass.position,glass.directionOutgoing);glass.connection.origin=go.origin;glass.connection.direction=go.direction;glass.connection.weight=go.weight;glass.contribution=go.weight*vec3f(2,3,4);
        let g=planarProject(glass,vec3f(4,1,3));result[14]=f32(u32(g.valid));for(var c=0u;c<3u;c++){result[15u+c]=g.position[c];result[18u+c]=g.ray.origin[c];result[21u+c]=g.ray.direction[c];}
        let ge=opticalEvaluate(glass,g.position,g.outgoing);result[24]=f32(u32(ge.valid));for(var c=0u;c<3u;c++){result[25u+c]=ge.radiance[c];}
        let inside=refract(-g.outgoing,vec3f(0,0,1),1./1.5);let center=g.position.x+inside.x*(-.5/inside.z);blocker=vec4f(center-.02,center+.02,-.5,1);result[42]=f32(u32(planarVisible(glass.optical,glass.position,glass.directionOutgoing)));result[43]=f32(u32(planarVisible(glass.optical,g.position,g.outgoing)));blocker=vec4f(0);
        var tir=planarRoot(glass);tir.data[2]=(3u<<28u);result[28]=f32(u32(planarRay(tir,vec3f(0),normalize(vec3f(4,0,-1))).valid));
        let gs=planarAnchor(glass.optical,go.direction,0xffffffffu,0u,0u,2u);var gsky=glass;gsky.optical=gs;let gsp=planarProject(gsky,vec3f(4,1,3));result[29]=f32(u32(gsp.valid));result[30]=gsp.position.x;
        opticalMode(0u);let fallback=planarTrace(glass);result[31]=f32(u32(fallback.signature!=0u));result[32]=length(ovValue(fallback.p)-go.origin)+length(ovValue(fallback.d)-go.direction)+length(ovValue(fallback.w)-go.weight);
        gsky.position=g.position;gsky.directionOutgoing=g.outgoing;gsky.optical=planarAnchor(glass.optical,g.ray.direction,0xffffffffu,0u,0u,2u);let tilted=planarProject(gsky,vec3f(6,1,3));result[33]=f32(u32(tilted.valid));result[34]=length(tilted.position-g.position-vec3f(2,0,0));
        result[44]=f32(planarTerminationKind(1u|OPTICAL_ENVIRONMENT_TAG));result[45]=f32(planarTerminationKind(3u|OPTICAL_ROULETTE_TAG));result[46]=f32(planarTerminationKind(1u));
        // Reference throughput is derived metadata, not reservoir mass. Root
        // events are excluded; appending an interface invalidates its cache.
        let rootModel=planarRoot(glass);var rootSample=glass;rootSample.optical=rootModel;
        result[47]=f32(u32(planarHasReference(rootModel)));result[48]=length(planarReference(rootSample,true).weight-vec3f(1));
        result[49]=f32(u32(!planarHasReference(planarAppend(rootModel,1u,0u,0u,3u,-.96,vec3f(0)))));
        var cached=glass;cached.connection.weight=go.weight*vec3f(2,3,4);cached.optical=planarCacheReference(glass.optical,go.weight);
        let expectedWeight=g.ray.weight*vec3f(2,3,4);result[50]=length(planarPayloadWeight(cached,g.ray)-expectedWeight);
        var uncached=cached;uncached.optical.data[82]=0u;result[51]=length(planarPayloadWeight(cached,g.ray)-planarPayloadWeight(uncached,g.ray));
        // A cached zero or tiny reference channel keeps the old 1e-12 guard.
        var zero=cached;zero.optical=planarCacheReference(zero.optical,vec3f(0,1e-13,2));zero.connection.weight=vec3f(9,9,8);var zeroMapped=g.ray;zeroMapped.weight=vec3f(3,5,7);
        result[52]=length(planarPayloadWeight(zero,zeroMapped)-vec3f(3,5,28));
        result[53]=f32(u32(specularEquivalent(cached,uncached)));let merged=specularMerge(cached,uncached);result[54]=f32(u32(planarHasReference(merged.optical)));
        // Successful camera reprojection rebases the geometric reference;
        // the compensated payload remains invariant for subsequent lookups.
        var moved=cached;moved.position=g.position;moved.directionOutgoing=g.outgoing;moved.connection.weight=planarPayloadWeight(cached,g.ray);moved.optical=planarCacheReference(cached.optical,g.ray.weight);
        result[55]=length(planarPayloadWeight(moved,g.ray)-expectedWeight);
      }
    `,
    });
    const e = gpu.device.createCommandEncoder();
    gpu.computePass(e, {}, (pass) => {
      pass.setPipeline(p.pipeline);
      p.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
      pass.dispatchWorkgroups(1);
    });
    e.copyBufferToBuffer(output, read);
    gpu.device.queue.submit([e.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const a = new Float32Array(read.getMappedRange());
    expect(a[0]).toBe(1);
    expect(a[1]).toBeCloseTo(2.2, 4);
    expect(a[2]).toBeCloseTo(0.3, 4);
    expect(a[3]).toBeCloseTo(0, 5);
    expect(a[4]).toBe(1);
    expect(a[5]).toBe(0);
    expect(a[6]).toBeLessThan(1e-5);
    expect(a[7]).toBe(0);
    expect(a[8]).toBe(1);
    expect(a[9]).toBeCloseTo(4.6, 4);
    expect(a[10]).toBe(0);
    expect(a[11]).toBe(1);
    expect(a[12]).toBeCloseTo(2, 4);
    expect(a[13]).toBeCloseTo(4 / 3, 4);
    expect(a[14]).toBe(1);
    let lo = 0,
      hi = 2;
    const horizontal = Math.sqrt(17);
    for (let i = 0; i < 60; i++) {
      const t = (lo + hi) / 2;
      const distance = 5 * t + t / Math.sqrt(2.25 + 1.25 * t * t);
      if (distance < horizontal) lo = t;
      else hi = t;
    }
    const tangent = (lo + hi) / 2;
    expect(a[15]).toBeCloseTo(4 - (3 * tangent * 4) / horizontal, 4);
    expect(a[16]).toBeCloseTo(1 - (3 * tangent) / horizontal, 4);
    expect(a[17]).toBeCloseTo(0, 5);
    expect(a[21]).toBeCloseTo(
      (-tangent * 4) / horizontal / Math.sqrt(1 + tangent * tangent),
      4
    );
    expect(a[22]).toBeCloseTo(
      -tangent / horizontal / Math.sqrt(1 + tangent * tangent),
      4
    );
    expect(a[23]).toBeCloseTo(-1 / Math.sqrt(1 + tangent * tangent), 4);
    const cosine = 1 / Math.sqrt(1 + tangent * tangent),
      ct = Math.sqrt(1 - (1 - cosine * cosine) / 2.25),
      eta = 1 / 1.5;
    const fresnel =
      0.5 *
      (((eta * cosine - ct) / (eta * cosine + ct)) ** 2 +
        ((cosine - eta * ct) / (cosine + eta * ct)) ** 2);
    expect(a[24]).toBe(1);
    for (let c = 0; c < 3; c++)
      expect(a[25 + c]).toBeCloseTo(
        [2, 3, 4][c] * [0.8, 0.9, 1][c] ** 2 * ((1 - fresnel) / 0.96) ** 2,
        4
      );
    expect(a[28]).toBe(0);
    expect(a[29]).toBe(1);
    expect(a[30]).toBeCloseTo(4, 4);
    expect(a[31]).toBe(1);
    expect(a[32]).toBeLessThan(1e-5);
    expect(a[33]).toBe(1);
    expect(a[34]).toBeLessThan(1e-5);
    expect(Array.from(a.slice(35, 44))).toEqual([1, 0, 1, 0, 0, 1, 0, 1, 0]);
    expect(Array.from(a.slice(44, 47))).toEqual([2, 3, 0]);
    expect(a[47]).toBe(1);
    expect(a[48]).toBeLessThan(1e-6);
    expect(a[49]).toBe(1);
    for (const index of [50, 51, 52, 55]) expect(a[index]).toBeLessThan(1e-5);
    expect(a[53]).toBe(1);
    expect(a[54]).toBe(1);
    expect(errors).toEqual([]);
  } finally {
    read.destroy();
    output.destroy();
    gpu.dispose();
  }
}, 120000);
