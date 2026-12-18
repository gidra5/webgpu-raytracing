import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { pointPoolWGSL } from '../src/pointPool';
import { rayCacheWGSL } from '../src/rays/cache';
import { gaussianPatchShader } from '../src/shaders/gaussianPatch';
import { sampleHistoryTypes } from '../src/shaders/sampleHistory';
import { sparseHistoryLayout, sparseSampleCodec } from '../src/sparseHistory';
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
  'stages a predicted non-GI point for refinement without mutating its retained payload ($jacobian/$hessian/$reservoir)',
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
    const layout = sparseHistoryLayout(
      [{ width: 1, height: 1, layers: 1 }],
      3,
      words,
      true
    );
    const patch = gaussianPatchShader(false);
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
    data.set([0x41100000, 0x41100000, 0x41100000, 99], 4 + words);
    data.set([99, 23], 4 + words + 7);
    data.set([1, 3, 2], 4 + 3 * words);
    const original = data.slice();
    const pool = gpu.createStorageBuffer(
      data.byteLength,
      'Zero-count retained payload',
      GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    );
    const output = gpu.createStorageBuffer(
      11 * 4,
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
          ${sampleHistoryTypes(1, 3, false, true, false, layout)}
          ${sparseSampleCodec('auxSparse', words)}
          const SPECULAR_UPDATE=0x80000000u;
          struct Frame{counter:u32,sceneTime:f32}struct Anchor{point:vec4u}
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
          fn patchUV(p:vec3f,f:u32,o:u32)->vec2f{return p.xy;}
          fn directionalPack(d:vec3f)->vec2f{return d.xy;}
          fn directionalNormal(s:HistorySample)->vec3f{return vec3f(0,0,1);}
          ${declaration(patch, 'patchObserve')}
          ${declaration(patch, 'patchSurface')}
          fn rescueWriteFresh(destination:u32,sample:HistorySample){
            freshWrites++;freshDestination=destination;
            output[6u+2u*destination]=sample.directionObservations;
            output[7u+2u*destination]=sample.birth;
            if destination==0u{output[10]=bitcast<u32>(sample.directionTransport.y);}
          }
          ${declaration(source, 'rayFreeSlots')}
          ${declaration(source, 'rayUninitializedPoint')}
          ${declaration(source, 'rayDiscoveryWeight')}
          ${declaration(source, 'rayPublishVertex')}
          @compute @workgroup_size(1)fn main(){
            frame.counter=70u;
            let point=rayUninitializedPoint(0u);
            output[0]=point;output[1]=bitcast<u32>(rayDiscoveryWeight(0u));
            rayPublishVertex(0u,0u,2u,point|0x80000000u,3u,vec4f(9),vec4u(99,99,0,0),vec3f(.25,.5,.75),vec3f(0,0,1),1.,vec3f(0),vec3f(0,0,1),vec3f(1));
            // Discovery sees the original receiver until admission commits.
            output[2]=rayUninitializedPoint(0u);output[3]=bitcast<u32>(rayDiscoveryWeight(0u));
            // The connection endpoint is still a fresh observation, even when
            // its root targeted a retained receiver.
            rayPublishVertex(0u,1u,2u,point|0x80000000u,3u,vec4f(8),vec4u(98),vec3f(1),vec3f(0,0,1),1.,vec3f(0),vec3f(0,0,1),vec3f(1));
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
      const result = new Uint32Array(mapped, pool.size, 11);
      expect(errors).toEqual([]);
      expect(Array.from(result)).toEqual([
        1, 0x3f800000, 1, 0x3f800000, 2, 1, 0x80000002, 23, 1, 71, 0x3f000000,
      ]);
      expect(actual).toEqual(original);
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
