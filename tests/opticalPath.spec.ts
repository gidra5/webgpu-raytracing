import { opticalCompactWGSL } from '../src/shaders/opticalCompact';
import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import {
  opticalPathWGSL,
  OPTICAL_PATH_WORDS,
} from '../src/shaders/opticalPath';
import { specularStatisticsWGSL } from '../src/rays/connections';
import { sampleHistoryTypes } from '../src/shaders/sampleHistory';
import {
  sparseHistoryLayout,
  sparseRecordFields,
  sparseSampleCodec,
} from '../src/sparseHistory';
import { cacheRecordWords, ShadingModel } from '../src/store';
import { createTestState } from './support/appState';

it('allocates optical coefficients only for enabled PBR path reprojection', () => {
  const state = createTestState();
  try {
    state.setSettings({
      directionalSamples: true,
      shadingModel: ShadingModel.MetallicRoughness,
      rayBudget: { enabled: true },
      reprojection: { secondaryPlanes: true, pathReprojection: false },
    });
    const small = cacheRecordWords(state.store);
    expect(sparseRecordFields(small).optical).toBe(0);
    state.setSettings({ reprojection: { pathReprojection: true } });
    expect(cacheRecordWords(state.store) - small).toBe(OPTICAL_PATH_WORDS);
    expect(
      sparseRecordFields(cacheRecordWords(state.store)).optical
    ).toBeGreaterThan(0);
  } finally {
    state.disposeState();
  }
});

it.each([false, true])(
  'propagates analytic optical Hessians, shifts a glass chain, and separates incompatible maps (compact: %s)',
  async (compact) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const words = 40 + OPTICAL_PATH_WORDS;
    const output = gpu.createStorageBuffer(
      64 * 4,
      'Optical regression',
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
      const pipeline = await gpu.computePipelineAsync({
        shader: (x) => `
      ${sampleHistoryTypes(1, 1, false, 0, undefined, false, true, false, sparseHistoryLayout([{ width: 1, height: 1, layers: 1 }], 1, words, true))}
      ${sparseSampleCodec('codec', words)}
      const f32max=3.402823e38;const PI=3.141592653589793;
      struct Face{p0:vec3f,e1:vec3f,e2:vec3f,plane:vec4f,materialIdx:u32}
      struct Model{world:mat4x4f,inverseWorld:mat4x4f}
      struct Material{color:vec3f,transmission:f32,ior:f32,metallic:f32,roughness:f32,textureLayers:vec4i}
      struct Geometry{point:vec3f,weight:f32,face:u32,object:u32}
      struct Lighting{shading:vec4f}
      var<private> lightingParameters:Lighting;
      var<private> faces:array<Face,2>;var<private> models:array<Model,1>;var<private> materials:array<Material,1>;
      fn faceVertexTexture(f:Face,i:u32)->vec2f{if i==0u{return vec2f(0);}return select(vec2f(1,0),vec2f(0,1),i==2u);}
      fn faceVertexNormal(f:Face,i:u32)->vec3f{return f.plane.xyz;}
      fn worldNormalForGeometry(g:Geometry)->vec3f{return faces[g.face].plane.xyz;}
      fn connectionPending(c:SpecularConnection)->bool{return c.state!=0u&&(c.state&0xc0000000u)==0u;}
      ${specularStatisticsWGSL}
      ${compact ? opticalCompactWGSL : opticalPathWGSL}
      fn buildSlab(s:HistorySample)->OpticalPath{
        ${compact ? 'var result:OpticalPath;var diagonal:array<vec4f,12>;for(var mode=0u;mode<10u;mode++){opticalMode(mode);var t=opticalRoot(s);t=opticalExtend(t,vec3f(0,0,-1),1u,0u,0u,vec3f(0,0,-1),-.96,vec3f(0),3u,vec3f(.8,.9,1)*2.25);opticalCollect(t,&result,&diagonal,mode);if result.signature==0u{break;}}return result;' : 'var t=opticalRoot(s);t=opticalExtend(t,vec3f(0,0,-1),1u,0u,0u,vec3f(0,0,-1),-.96,vec3f(0),3u,vec3f(.8,.9,1)*2.25);return opticalStore(t);'}
      }
      fn buildRoot(s:HistorySample)->OpticalPath{
        ${compact ? 'var result:OpticalPath;var diagonal:array<vec4f,12>;for(var mode=0u;mode<10u;mode++){opticalMode(mode);let t=opticalRoot(s);opticalCollect(t,&result,&diagonal,mode);if result.signature==0u{break;}}return result;' : 'return opticalStore(opticalRoot(s));'}
      }
      ${x.bindVarBuffer('storage', 'result:array<f32>', output)}
      @compute @workgroup_size(1) fn main(){
        ${compact ? 'opticalMode(0u);' : ''}
        let identity=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));models[0]=Model(identity,identity);
        materials[0]=Material(vec3f(.8,.9,1),1.,1.5,0.,0.,vec4i(-1));
        faces[0]=Face(vec3f(-10,-10,0),vec3f(30,0,0),vec3f(0,30,0),vec4f(0,0,1,0),0u);
        faces[1]=Face(vec3f(-10,-10,-1),vec3f(30,0,0),vec3f(0,30,0),vec4f(0,0,-1,0),0u);
        var s:HistorySample;s.frontFace=1u;s.directionOutgoing=vec3f(0,0,1);s.direction=vec3f(0,0,-1);s.directionPDF=-.96;s.directionTransport=vec3f(.8,.9,1)/(1.5*1.5);s.directionUpdates=1u;s.directionObservations=2u;
        var t=opticalRoot(s);t=opticalExtend(t,vec3f(0,0,-1),1u,0u,0u,vec3f(0,0,-1),-.96,vec3f(0),3u,vec3f(.8,.9,1)*2.25);
        s.optical=buildSlab(s);s.connection=SpecularConnection(ovValue(t.p),ovValue(t.d),ovValue(t.w),ovValue(t.a),1u,0u,0x80000002u,1u);s.contribution=s.connection.weight;
        let encoded=codecEncode(s);let decoded=codecDecode(encoded);
        let outgoing=normalize(vec3f(.006,-.004,1));let shifted=opticalEvaluate(decoded,vec3f(.03,.02,0),outgoing);
        result[0]=f32(u32(shifted.valid));result[1]=f32(u32(s.optical.signature!=0u));result[2]=s.optical.radius;
        for(var k=0u;k<3u;k++){result[3u+k]=shifted.connection.origin[k];result[6u+k]=shifted.connection.direction[k];result[9u+k]=shifted.radiance[k];}
        // Closed-form slab geometry: two parallel interfaces restore the
        // original direction. The in-slab displacement follows Snell's law.
        let incident=-outgoing;let refracted=vec3f(incident.xy/1.5,-sqrt(1.-dot(incident.xy,incident.xy)/(1.5*1.5)));
        let endpoint=vec3f(.03,.02,0)+refracted/(-refracted.z);
        for(var k=0u;k<3u;k++){result[12u+k]=endpoint[k];result[15u+k]=incident[k];}
        let far=opticalEvaluate(decoded,vec3f(0),normalize(vec3f(.5,0,1)));result[18]=f32(u32(far.valid));
        var other=decoded;other.optical.data[0]^=1u;result[19]=f32(u32(specularEquivalent(decoded,other)));result[20]=f32(u32(specularEquivalent(decoded,decoded)));
        ${compact ? `opticalMode(0u);let qx=ojDiv(ojMul(ojVariable(.2,0u),ojVariable(.3,1u)),ojAdd(oj(1.),ojVariable(.2,0u)));opticalMode(1u);let qy=ojDiv(ojMul(ojVariable(.2,0u),ojVariable(.3,1u)),ojAdd(oj(1.),ojVariable(.2,0u)));opticalMode(4u);let qxy=ojDiv(ojMul(ojVariable(.2,0u),ojVariable(.3,1u)),ojAdd(oj(1.),ojVariable(.2,0u)));result[21]=qx.v;result[22]=qx.g;result[23]=qy.g;result[24]=qx.h;result[25]=.5*(qxy.h-qx.h-qy.h);` : `let x=ojVariable(.2,0u);let y=ojVariable(.3,1u);let q=ojDiv(ojMul(x,y),ojAdd(oj(1.),x));result[21]=q.v;result[22]=q.g.x;result[23]=q.g.y;result[24]=q.h[0][0];result[25]=q.h[0][1];`}

        // Leaving the valid refraction branch must reject the model.
        let critical=opticalScatter(ov(vec3f(0,0,-1)),ov(normalize(vec3f(.9,0,-.3))),1u,0u,0u,3u,-.96,vec3f(0));result[26]=f32(u32(critical.valid));
        let roundtrip=codecEncode(decoded);var equal=true;for(var k=0u;k<${words}u;k++){equal=equal&&encoded[k]==roundtrip[k];}result[27]=f32(u32(equal));
        var lit=decoded;lit.optical.data[63]=pack2x16float(vec2f(.2,.4));lit.directionObservations=3u;let merged=specularMerge(decoded,lit);result[28]=f32(u32(specularEquivalent(decoded,lit)));let lighting=unpack2x16float(merged.optical.data[63]);result[29]=lighting.x;result[30]=lighting.y;
        materials[0]=Material(vec3f(.9,.8,.7),0.,1.5,1.,.2,vec4i(-1));
        var glossy:HistorySample;glossy.frontFace=1u;glossy.directionOutgoing=vec3f(0,0,1);glossy.direction=reflect(vec3f(0,0,-1),normalize(vec3f(.04,-.02,1)));glossy.directionPDF=1.;glossy.optical.event=4u;glossy.directionTransport=opticalScatterValue(glossy,vec3f(0),glossy.directionOutgoing).weight;glossy.directionUpdates=1u;glossy.directionObservations=1u;
        let gt=opticalRoot(glossy);glossy.optical=buildRoot(glossy);glossy.connection=SpecularConnection(ovValue(gt.p),ovValue(gt.d),vec3f(1),vec3f(0),0u,0u,0x80000001u,1u);glossy.contribution=vec3f(1);
        let gs=opticalEvaluate(glossy,vec3f(0),outgoing);let ge=opticalScatterValue(glossy,vec3f(0),outgoing);result[31]=f32(u32(gs.valid));for(var c=0u;c<3u;c++){result[32u+c]=gs.connection.direction[c]-ge.direction[c];result[35u+c]=gs.radiance[c]-ge.weight[c];}
        materials[0].roughness=0.;glossy.optical.event=1u;glossy.direction=vec3f(0,0,1);glossy.directionPDF=-1.;glossy.directionTransport=materials[0].color;let mt=opticalRoot(glossy);glossy.optical=buildRoot(glossy);glossy.connection=SpecularConnection(ovValue(mt.p),ovValue(mt.d),vec3f(1),vec3f(0),0u,0u,0x80000001u,1u);
        let ms=opticalEvaluate(glossy,vec3f(0),outgoing);result[38]=f32(u32(ms.valid));for(var c=0u;c<3u;c++){result[39u+c]=ms.connection.direction[c]-reflect(-outgoing,vec3f(0,0,1))[c];}

      }`,
      });
      const encoder = gpu.device.createCommandEncoder();
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(pipeline.pipeline);
        pipeline.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
        pass.dispatchWorkgroups(1);
      });
      encoder.copyBufferToBuffer(output, read);
      gpu.device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const a = new Float32Array(read.getMappedRange());
      expect(Array.from(a.slice(0, 2))).toEqual([1, 1]);
      expect(a[2]).toBeGreaterThan(0.001);
      for (let c = 0; c < 3; c++) {
        expect(a[3 + c]).toBeCloseTo(a[12 + c], 4);
        expect(a[6 + c]).toBeCloseTo(a[15 + c], 4);
        expect(a[9 + c]).toBeCloseTo([0.64, 0.81, 1][c], 4);
      }
      expect(Array.from(a.slice(18, 21))).toEqual([0, 0, 1]);
      expect(a[21]).toBeCloseTo(0.05, 6);
      expect(a[22]).toBeCloseTo(0.3 / 1.2 ** 2, 6);
      expect(a[23]).toBeCloseTo(0.2 / 1.2, 6);
      expect(a[24]).toBeCloseTo(-0.6 / 1.2 ** 3, 6);
      expect(a[25]).toBeCloseTo(1 / 1.2 ** 2, 6);
      expect(a[26]).toBe(0);
      expect(a[27]).toBe(1);
      expect(a[28]).toBe(1);
      expect(a[29]).toBeCloseTo(0.12, 3);
      expect(a[30]).toBeCloseTo(0.24, 3);
      expect(a[31]).toBe(1);
      for (let c = 32; c < 38; c++) expect(Math.abs(a[c])).toBeLessThan(1e-4);
      expect(a[38]).toBe(1);
      for (let c = 39; c < 42; c++) expect(Math.abs(a[c])).toBeLessThan(1e-4);
      expect(errors).toEqual([]);
    } finally {
      if (read.mapState === 'mapped') read.unmap();
      read.destroy();
      output.destroy();
      gpu.dispose();
    }
  },
  120000
);
