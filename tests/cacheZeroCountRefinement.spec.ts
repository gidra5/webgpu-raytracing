import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { pointPoolWGSL } from '../src/pointPool';
import { rayCacheWGSL } from '../src/rays/cache';
import { cacheRecordWords, SampleRetention } from '../src/store';
import { testSettings } from './support/appState';

function declaration(source: string, name: string) {
  const start = source.indexOf(`fn ${name}(`);
  if (start < 0) throw Error('Missing production refinement function');
  let end = source.indexOf('{', start) + 1;
  let depth = 1;
  while (depth && end < source.length) {
    if (source[end] === '{') depth++;
    if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(start, end);
}

it.each([
  { jacobian: false, hessian: false, reservoir: false },
  { jacobian: true, hessian: false, reservoir: false },
  { jacobian: false, hessian: true, reservoir: false },
  { jacobian: true, hessian: true, reservoir: false },
  { jacobian: true, hessian: true, reservoir: true },
])(
  'initializes a predicted non-GI point without moving its retained payload ($jacobian/$hessian/$reservoir)',
  async ({ jacobian, hessian, reservoir }) => {
    const settings = {
      ...testSettings,
      rayBudget: { ...testSettings.rayBudget, enabled: true },
      reprojection: { ...testSettings.reprojection, secondaryPlanes: true },
      reconstructionOptions: {
        ...testSettings.reconstructionOptions,
        storeJacobian: jacobian,
        storeHessian: hessian,
      },
      gBuffer: {
        ...testSettings.gBuffer,
        policy: reservoir
          ? SampleRetention.UniformReservoir
          : SampleRetention.KeepFirst,
      },
    };
    const words = cacheRecordWords(settings);
    const base = reservoir ? 10 : 9;
    const source = rayCacheWGSL(settings, 1, 2, true);
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const errors: string[] = [];
    gpu.device.addEventListener('uncapturederror', (event) =>
      errors.push(event.error.message)
    );
    const data = new Uint32Array(4 + 3 * (words + 2));
    data.set([3, 0, 3, 0]);
    for (let k = 0; k < 3 * words; k++) data[4 + k] = 0x3f000000 + k;
    data.set([1, 3, 2], 4 + 3 * words);
    const original = data.slice();
    const pool = gpu.createStorageBuffer(
      data.byteLength,
      'Zero-count retained payload',
      GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    );
    const output = gpu.createStorageBuffer(
      6 * 4,
      'Zero-count refinement result',
      GPUBufferUsage.COPY_SRC
    );
    const readback = gpu.device.createBuffer({
      size: pool.size + output.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    gpu.device.queue.writeBuffer(pool, 0, data);
    try {
      const pipeline = gpu.computePipeline({
        shader: (x) => `
          const CACHE_NONE=0xffffffffu;const f32max=3.402823466e+38;
          struct HistorySample{position:vec3f,faceIdx:u32,objectIdx:u32,frontFace:u32,contribution:vec3f,weight:f32,birth:u32,priority:u32}
          struct Frame{counter:u32}struct Anchor{point:vec4u}
          var<private> frame:Frame;var<private> counter:u32;
          var<private> freshWrites:u32;var<private> freshDestination:u32;
          ${pointPoolWGSL(words)}
          ${x.bindVarBuffer('storage', 'pointPool:PointPool', pool)}
          ${x.bindVarBuffer('storage', 'output:array<u32>', output)}
          fn cacheCount(cell:u32)->u32{return 3u;}
          fn cacheCoreCount(cell:u32)->u32{return 1u;}
          fn cacheCurrentCellPoints(cell:u32)->vec2u{return vec2u(0);}
          fn cacheCurrentCellPoint(range:vec2u,k:u32)->u32{return array<u32,3>(1u,3u,2u)[k];}
          fn cacheAnchorFor(cell:u32)->Anchor{return Anchor(vec4u(0,0,0,1));}
          fn rayTargetHash(value:u32)->u32{return value;}
          fn rescueWriteFresh(destination:u32,sample:HistorySample){freshWrites++;freshDestination=destination;}
          ${declaration(source, 'rayUninitializedPoint')}
          ${declaration(source, 'rayDiscoveryWeight')}
          ${declaration(source, 'rayPublishVertex')}
          @compute @workgroup_size(1)fn main(){
            frame.counter=70u;
            let point=rayUninitializedPoint(0u);
            output[0]=point;output[1]=bitcast<u32>(rayDiscoveryWeight(0u));
            rayPublishVertex(0u,0u,2u,point|0x80000000u,3u,vec4f(9),vec4u(99),vec3f(.25,.5,.75));
            output[2]=rayUninitializedPoint(0u);output[3]=bitcast<u32>(rayDiscoveryWeight(0u));
            // The connection endpoint is still a fresh observation, even when
            // its root refined a stable receiver in place.
            rayPublishVertex(0u,1u,2u,point|0x80000000u,3u,vec4f(8),vec4u(98),vec3f(1));
            output[4]=freshWrites;output[5]=freshDestination;
          }
        `,
      });
      const encoder = gpu.device.createCommandEncoder();
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(pipeline.pipeline);
        pipeline.bindGroups.forEach((group, index) =>
          pass.setBindGroup(index, group)
        );
        pass.dispatchWorkgroups(1);
      });
      encoder.copyBufferToBuffer(pool, 0, readback, 0, pool.size);
      encoder.copyBufferToBuffer(output, 0, readback, pool.size, output.size);
      gpu.device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const mapped = readback.getMappedRange();
      const actual = new Uint32Array(mapped, 0, data.length);
      const values = new Float32Array(mapped);
      const result = new Uint32Array(mapped, pool.size, 6);
      expect(errors).toEqual([]);
      expect(Array.from(result)).toEqual([1, 0x3f800000, 0xffffffff, 0, 1, 1]);
      const at = 4 + words;
      expect(Array.from(values.slice(at + 4, at + 7))).toEqual([
        0.25, 0.5, 0.75,
      ]);
      for (let k = 0; k < actual.length; k++) {
        if (k >= at + 4 && k < at + 7) continue;
        const expected =
          k >= at + base && k < at + words
            ? 0
            : k === 4 + 3 * words + 1
              ? 1
              : original[k];
        expect(actual[k], `preserved payload word ${k}`).toBe(expected);
      }
      readback.unmap();
    } finally {
      readback.destroy();
      output.destroy();
      pool.destroy();
      gpu.dispose();
    }
  },
  60000
);
