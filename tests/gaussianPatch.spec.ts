import { pathProjectionWGSL } from '../src/rays/pathProjection';
import { angularConstraintWGSL } from '../src/rays/materialConstraint';
import { pathGaussianWGSL } from '../src/rays/pathGaussian';
import { it, expect } from 'vitest';
import { temporalWGSL } from '../src/rays/temporal';
import { createGPU } from '../src/gpu';
import {
  patchCodec,
  patchMembers,
  patchStride,
  patchLayout,
} from '../src/gaussian';
import { gaussianPatchShader } from '../src/shaders/gaussianPatch';
import { sparseRecordFields } from '../src/sparseHistory';
import { readRadianceDerivatives } from '../src/multiview/inspection';

it('packs 55 independent covariance entries before optional GI state', () => {
  for (const gi of [false, true])
    for (const priority of [false, true]) {
      const words = patchStride(gi, priority),
        f = patchLayout(words);
      expect(f.covariance + 55).toBe(f.temporal);
      expect(f.glass).toBe(f.evidence + 1);
      expect(f.glass + 7 + (gi ? 4 : 0)).toBe(words);
      expect(sparseRecordFields(words)).toMatchObject({
        priority,
        gi,
        gaussian: true,
        optical: 0,
        derivatives: false,
      });
    }
});

it('merges RGB patches on the GPU, preserves all cross moments and conditions in both directions', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const device = gpu.device;
  const output = gpu.createStorageBuffer(
    171 * 4,
    'Patch statistics',
    GPUBufferUsage.COPY_SRC
  );
  const read = device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const source = gaussianPatchShader(false);
  const extract = (name: string) => {
    const start = source.indexOf('fn ' + name + '(');
    if (start < 0) throw Error(name);
    return source.slice(start, source.indexOf('\n}', start) + 2);
  };
  try {
    const module = device.createShaderModule({
      code: `
    struct HistorySample{position:vec3f,faceIdx:u32,contribution:vec3f,objectIdx:u32,birth:u32,priority:u32,weight:f32,frontFace:u32,direction:vec3f,directionPDF:f32,directionDirect:vec3f,directionUpdates:u32,${patchMembers}}
    struct Frame{sceneTime:f32}
    var<private> frame:Frame;
    struct Face{p0:vec3f,e1:vec3f,e2:vec3f,materialIdx:u32,plane:vec3f}
    struct Material{textureLayers:vec4i}
    struct Model{inverseWorld:mat4x4f,world:mat4x4f}
    var<private> faces:array<Face,2>;
    var<private> materials:array<Material,1>;
    var<private> models:array<Model,1>;
    @group(0) @binding(0) var<storage,read_write> result:array<u32>;
    ${temporalWGSL}
    ${patchCodec('test', 91)}
    ${patchCodec('glass', 122)}
    ${source.slice(source.indexOf('fn directionalPack'), source.indexOf('fn directionalNormal'))}
    ${['patchIndex', 'patchSurface', 'patchSupports', 'patchCompatible', 'patchUV', 'patchChart', 'patchNeighbor', 'patchLikelihood', 'patchCanCoalesce', 'patchFraction', 'patchMerge', 'patchRegression', 'patchConvolution', 'patchFit', 'patchConditional'].map(extract).join('\n')}
    ${pathGaussianWGSL}
    ${angularConstraintWGSL}
    struct OpticalSurface{normal:vec3f,eta:f32}
    fn directionalSurface(s:HistorySample)->OpticalSurface{return OpticalSurface(vec3f(0.,0.,-1.),.66);}
    fn splitGlass(s:HistorySample)->bool{return false;}
    ${pathProjectionWGSL}
    @compute @workgroup_size(1) fn main(){
      var a:HistorySample;
      a.directionUpdates=1u;a.patchWeight=1.;a.patchWeight2=1.;a.directionPDF=1.;
      a.direction=vec3f(0,0,1);a.directionOutgoing=a.direction;
      var b=a;b.patchWeight=3.;b.patchWeight2=9.;
      b.contribution=vec3f(8,9,10);b.directionTransport=vec3f(2,4,8);
      for(var i=0u;i<7u;i++){b.patchMean[i]=f32(i+1u)*.01;}
      let packed=testEncode(patchMerge(a,b));
      for(var i=0u;i<91u;i++){result[i]=packed[i];}
      let merged=testDecode(packed);
      for(var i=0u;i<2u;i++){
        let value=patchConditional(merged,vec2f(0),a.direction,i==1u);
        for(var c=0u;c<3u;c++){result[91u+3u*i+c]=bitcast<u32>(value[c]);}
      }
      result[97]=u32(patchCompatible(a,b));
      b.directionPDF=2.;b.direction=-a.direction;result[98]=u32(patchCompatible(a,b));
      b.directionOutgoing=-a.directionOutgoing;result[99]=u32(patchCompatible(a,b));
      // A failed scattering trial contributes to the MC denominator, but
      // contributes no mass to the joint distribution.
      var zero=a;zero.patchWeight=0.;zero.patchWeight2=0.;
      let third=patchMerge(merged,zero);
      result[100]=third.directionUpdates;
      result[101]=bitcast<u32>(third.patchWeight);
      result[102]=bitcast<u32>(third.patchWeight2);
      result[103]=bitcast<u32>(third.contribution.x);
      result[104]=bitcast<u32>(third.patchCov[49]);
      result[105]=bitcast<u32>(third.directionTransport.x);
      // Joint rates (1,2), (2,4). Predict before adding the second observation.
      let first=temporalStep(vec3f(1),vec3f(2),vec3f(1.1),vec3f(2.2),array<f32,16>(),.1);
      let second=temporalStep(vec3f(1.1),vec3f(2.2),vec3f(1.3),vec3f(2.6),first.trend,.1);
      for(var k=0u;k<6u;k++){result[106u+k]=bitcast<u32>(second.trend[3u*k]);}
      result[112]=bitcast<u32>(second.gain.x);
      result[113]=bitcast<u32>(second.light.x);
      let seek=temporalStep(vec3f(1),vec3f(2),vec3f(1.1),vec3f(2.2),second.trend,-.1);
      let cut=temporalStep(vec3f(1),vec3f(2),vec3f(0),vec3f(0),second.trend,.1);
      result[114]=bitcast<u32>(seek.trend[15]);
      result[115]=bitcast<u32>(cut.light.x);
      result[116]=bitcast<u32>(cut.trend[3]);
      // Two equal covariance kernels, one bandwidth apart. The scores
      // are independent of the RGB observation and include the prior mass.
      var left=a;left.patchEvidence=1.;
      var right=left;right.patchMean[0]=.02;
      var obs=left;obs.directionTransport=vec3f(4);obs.patchWeight=2.;obs.patchWeight2=4.;
      let x=patchLikelihood(left,obs);
      let y=patchLikelihood(right,obs);
      let rho=1./(1.+exp(y.x-x.x));
      let u=patchMerge(left,patchFraction(obs,rho));
      let v=patchMerge(right,patchFraction(obs,1.-rho));
      result[118]=bitcast<u32>(y.y);
      result[119]=bitcast<u32>(rho);
      result[120]=bitcast<u32>(u.patchWeight+v.patchWeight);
      result[121]=bitcast<u32>(u.patchEvidence+v.patchEvidence);
      result[122]=bitcast<u32>(u.directionTransport.x*u.patchEvidence+v.directionTransport.x*v.patchEvidence);
      result[123]=bitcast<u32>(u.patchWeight2);
      result[124]=bitcast<u32>(v.patchWeight2);
      result[125]=bitcast<u32>(u.patchMean[0]);
      result[126]=bitcast<u32>(v.patchMean[0]);
      right.patchCov[0]=.0012;
      let broad=patchLikelihood(right,obs);
      result[127]=bitcast<u32>(broad.y);
      result[128]=bitcast<u32>(broad.x);
      result[117]=bitcast<u32>(cut.trend[0]);
      var one=a;one.patchEvidence=4.;
      var two=one;two.patchEvidence=6.;
      two.patchMean[0]+=.005;
      result[146]=u32(patchCanCoalesce(one,two,one));
      result[147]=bitcast<u32>(patchMerge(one,two).patchEvidence);
      two.patchMean[0]+=.3;
      result[148]=u32(patchCanCoalesce(one,two,one));
      one.directionPDF=-1.;
      result[149]=u32(patchCanCoalesce(one,one,one));
      models[0].inverseWorld=mat4x4f(1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1);
      let ex=vec3f(1,0,0);let ey=vec3f(0,1,0);let ez=vec3f(0,0,1);
      faces[0]=Face(vec3f(0),ex,ey,0u,ez);
      faces[1]=Face(ex+ey,-ex,-ey,0u,ez);materials[0].textureLayers=vec4i(-1);
      var adj=a;adj.faceIdx=1u;adj.position=vec3f(.7,.4,0.);
      result[129]=u32(patchNeighbor(a,adj));
      let remapped=patchChart(a,adj);
      result[130]=bitcast<u32>(remapped.patchMean[0]);
      result[131]=bitcast<u32>(remapped.patchMean[1]);
      materials[0].textureLayers.x=1;result[132]=u32(patchNeighbor(a,adj));
      materials[0].textureLayers.x=-1;faces[1].p0+=ex;result[133]=u32(patchNeighbor(a,adj));
      faces[1].p0-=ex;faces[1].plane=ex;result[134]=u32(patchNeighbor(a,adj));
      var anchor=a;anchor.patchMean[6]=frame.sceneTime;
      result[135]=bitcast<u32>(patchRegression(anchor,vec2f(0),ez,true).w);
      result[136]=bitcast<u32>(patchRegression(anchor,vec2f(.001,0),ez,true).w);
      result[164]=bitcast<u32>(patchConvolution(anchor,vec4f(.001,0,0,0),true,mat2x4f(vec4f(.001,0,0,0),vec4f(0))).w);
      result[168]=bitcast<u32>(patchFit(anchor,vec4f(0),true,mat2x4f(),true).w);
      anchor.directionUpdates=2u;anchor.position=vec3f(.02,0,0);
      result[169]=bitcast<u32>(patchFit(anchor,vec4f(.001,0,0,0),true,mat2x4f(),true).w);
      result[170]=bitcast<u32>(patchFit(anchor,vec4f(.006,0,0,0),true,mat2x4f(),true).w);
      anchor.patchCov[0]=.0004;anchor.patchCov[2]=.0002;
      anchor.patchCov[19]=.003;anchor.patchCov[27]=.005;
      anchor.patchCov[patchIndex(4,4)]=.0025;anchor.patchCov[patchIndex(5,5)]=.0025;
      let dist=pathDistribution(anchor);
      result[137]=bitcast<u32>(dist.mean.x);
      result[138]=bitcast<u32>(dist.incident[0].x);
      result[139]=bitcast<u32>(dist.incident[1].y);
      var other=dist;other.mean=vec4f(1.,1.,0.,0.);
      other.coupling=mat2x2f(0.,0.,0.,.0004);
      let joint=pathJoin(dist,other,ez);
      result[140]=bitcast<u32>(joint.incident[0].x);
      result[141]=bitcast<u32>(joint.exit[1].y);
      result[142]=bitcast<u32>(seamCovariance(dist,other,ez).z);
      result[143]=bitcast<u32>(pathMismatch(dist,other,ez));
      let dx=normalize(vec3f(.1,-.1,1.));let dy=normalize(vec3f(.11,-.13,1.));
      let err=directionalPack(-dy)-directionalPack(-dx)-pathFlip(dx)*(directionalPack(dy)-directionalPack(dx));
      let original=PathGaussian(vec4f(.12,0.,.08,0.),mat2x2f(.01,0.,0.,.01),mat2x2f(.01,0.,0.,.01),mat2x2f());
      let I=mat2x2f(1,0,0,1);
      let fixed=angularCondition(original,mat2x2f(),I,original.mean.zw,0.);
      let mirror=halfConstraint(original,ez,1.,0.);
      let glossy=halfConstraint(original,ez,1.,.4);
      let refraction=specularDirection(ez,normalize(vec3f(.6,0.,.8)),2./3.,true);
      let tir=specularDirection(ez,vec3f(.8,0.,.6),1.5,true);
      result[150]=bitcast<u32>(fixed.mean.z);
      result[151]=bitcast<u32>(fixed.incident[0].x);
      result[152]=bitcast<u32>(mirror.mean.x+mirror.mean.z);
      result[153]=bitcast<u32>(mirror.coupling[0].x);
      result[154]=bitcast<u32>(glossy.mean.x+glossy.mean.z);
      result[155]=bitcast<u32>(refraction.x);
      result[156]=bitcast<u32>(length(tir));
      result[157]=bitcast<u32>(original.mean.x);
      var reflected=a;var refracted=a;
      reflected.patchGain=vec3f(1);reflected.directionTransport=vec3f(6);
      refracted.transmitMass=1.;refracted.transmitGain=vec3f(.5);refracted.transmitLight=vec3f(2);
      refracted.patchGain=refracted.transmitGain;refracted.directionTransport=refracted.transmitLight;
      let mixture=glassDecode(glassEncode(patchMerge(reflected,refracted)));
      result[158]=bitcast<u32>(mixture.transmitMass+mixture.transmitGain.x);
      result[159]=bitcast<u32>(mixture.directionTransport.y-mixture.transmitLight.y);
      models[0].world=models[0].inverseWorld;
      var donor=anchor;donor.position=vec3f(.25,.25,0.);donor.directionOutgoing=ez;
      donor.patchGain=vec3f(1);donor.patchCov[7]=.0008;donor.patchCov[0]=.0004;
      var receiver=donor;receiver.directionPDF=-1.;receiver.position=vec3f(.28,.25,1.);receiver.directionOutgoing=-ez;
      let projected=donorShift(donor,receiver);
      result[160]=bitcast<u32>(projected.x);
      result[161]=bitcast<u32>(exitAdjustment(donor,projected,ez,vec3f(0)).shift.x);
      var color=donor;color.patchCov=array<f32,55>();
      color.patchCov[patchIndex(4,4)]=.0099;
      color.patchCov[patchIndex(4,7)]=.02;
      color.patchCov[patchIndex(4,8)]=.01;
      color.patchCov[49]=.06;color.patchCov[50]=.02;color.patchCov[52]=.02;
      let carried=exitAdjustment(color,vec2f(0),ez,vec3f(.002,0,.003));
      result[165]=bitcast<u32>(carried.moments[3]);
      result[166]=bitcast<u32>(carried.moments[6]);
      result[167]=bitcast<u32>(carried.moments[7]);
      receiver.position.x=.49;
      result[162]=bitcast<u32>(length(donorShift(donor,receiver)));
      let miss=projectSeam(donor.position,pathBasis(donor),vec2f(.25),vec3f(.8,.8,1),-ez);
      result[163]=bitcast<u32>(miss.z);
      result[144]=bitcast<u32>(err.x);result[145]=bitcast<u32>(err.y);
    }`,
    });
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const cmd = device.createCommandEncoder(),
      pass = cmd.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: output } }],
      })
    );
    pass.dispatchWorkgroups(1);
    pass.end();
    cmd.copyBufferToBuffer(output, 0, read, 0, output.size);
    device.queue.submit([cmd.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(read.getMappedRange());
    const flags = new Uint32Array(values.buffer);
    expect(flags[146]).toBe(1);
    expect(values[147]).toBeCloseTo(10);
    expect(flags[148]).toBe(0);
    expect(flags[149]).toBe(0);
    expect(values[150]).toBeCloseTo(0, 6);
    expect(values[151]).toBeCloseTo(0.01, 6);
    expect(Math.abs(values[152])).toBeLessThan(0.05);
    expect(values[153]).toBeLessThan(0);
    expect(values[154]).toBeGreaterThan(values[152]);
    expect(values[154]).toBeLessThan(0.2);
    expect(values[155]).toBeCloseTo(-0.4, 6);
    expect(values[156]).toBe(0);
    expect(values[157]).toBeCloseTo(0.12, 6);
    expect(flags[129]).toBe(1);
    expect(values[130]).toBeCloseTo(0.7);
    expect(values[131]).toBeCloseTo(0.4);
    expect([...flags.slice(132, 135)]).toEqual([0, 0, 0]);
    expect(values[135]).toBeCloseTo(1);
    expect(values[136]).toBeCloseTo(Math.exp(-0.5));
    expect(values[137]).toBeCloseTo(0.005, 6);
    expect(values[138]).toBeCloseTo(0.00295, 6);
    expect(values[139]).toBeCloseTo(0.005, 6);
    expect(values[140]).toBeCloseTo(0.00295, 6);
    const v = 0.00125,
      denom = v + 0.005 + 0.0001;
    expect(values[141]).toBeCloseTo(0.0025 - 0.0004 ** 2 / denom, 7);
    expect(values[142]).toBeCloseTo(v - (v * v) / denom, 7);
    expect(values[143]).toBe(0);
    expect(Math.hypot(values[144], values[145])).toBeLessThan(1e-6);
    const share = 1 / (1 + Math.exp(-0.5));
    expect(values[118]).toBeCloseTo(1);
    expect(values[160]).toBeCloseTo(0.03, 5);
    expect(values[161]).toBeCloseTo(0.06, 4);
    expect(values[162]).toBe(0);
    expect(values[163]).toBeLessThan(0);
    expect(values[168]).toBe(0); // A single trial cannot train a fit.
    expect(values[169]).toBeCloseTo(values[136], 6);
    expect(values[169]).toBeGreaterThan(0);
    expect(values[170]).toBe(0); // No fallback outside the ellipsoid.
    expect(values[165]).toBeCloseTo(0.006, 6);
    expect(values[166]).toBeCloseTo(0.032, 6);
    expect(values[167]).toBeCloseTo(0.006, 6);
    expect(values[164] / values[135]).toBeCloseTo(
      Math.exp(-0.25) / Math.sqrt(2),
      5
    );
    expect(values[158]).toBeCloseTo(0.75);
    expect(values[159]).toBeCloseTo(3);
    expect(values[119]).toBeCloseTo(share);
    expect(values[120]).toBeCloseTo(4);
    expect(values[121]).toBeCloseTo(3);
    expect(values[122]).toBeCloseTo(4);
    expect(values[123]).toBeCloseTo(1 + 4 * share ** 2);
    expect(values[124]).toBeCloseTo(1 + 4 * (1 - share) ** 2);
    expect(values[125]).toBe(0);
    expect(values[126]).toBeCloseTo(0.02 / (1 + 2 * (1 - share)), 6);
    expect(values[127]).toBeCloseTo(0.25);
    expect(values[128]).toBeCloseTo(-Math.log(2) - 0.125);
    const record = readRadianceDerivatives(values, 0, sparseRecordFields(91)),
      stats = record.gaussian!;
    expect(record.directionTransport).toEqual([1, 2, 4]);
    expect(stats).toMatchObject({
      observations: 2,
      weightSum: 4,
      weightSquaredSum: 10,
      weightVariance: 2,
      effectiveSamples: 1.6,
    });
    const delta = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 8, 9, 10];
    for (let i = 0; i < 10; i++) {
      expect(stats.mean[i]).toBeCloseTo(0.75 * delta[i], 5);
      for (let j = 0; j < 10; j++)
        expect(stats.covariance[i][j]).toBeCloseTo(
          0.1875 * delta[i] * delta[j],
          5
        );
    }
    for (const rgb of values.slice(91, 97))
      expect(Math.abs(rgb)).toBeLessThan(0.1);
    expect(Array.from(new Uint32Array(values.buffer).slice(97, 101))).toEqual([
      1, 1, 0, 3,
    ]);
    expect(Array.from(values.slice(101, 105))).toEqual([4, 10, 6, 12]);
    expect(values[105]).toBeCloseTo(2 / 3, 6);
    [1.5, 3, 0.25, 1, 0.5, 2, 1.2825, 2.565, 0, 0, 0, 0].forEach((v, i) =>
      expect(values[106 + i]).toBeCloseTo(v, 4)
    );
  } finally {
    read.unmap();
    read.destroy();
    output.destroy();
    gpu.dispose();
  }
});
