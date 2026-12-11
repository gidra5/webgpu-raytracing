import { expect, it } from 'vitest';
import { createRoot } from 'solid-js';
import { createGPU } from '../src/gpu';
import { createPointPool } from '../src/pointPool';
import { linkComputeModule } from '../src/shaderModule';

it.each([
  { mode: 'unified', splitOptical: false, maxBytes: 131072 },
  { mode: 'split overflow support', splitOptical: true, maxBytes: 131072 },
  { mode: 'split direct optical', splitOptical: true, maxBytes: 65536 },
])(
  'reads populated pool records and headers through a read-only pipeline ($mode)',
  async ({ splitOptical, maxBytes }) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const words = 169;
    let dispose = () => {};
    const pool = createRoot((stop) => {
      dispose = stop;
      return createPointPool(gpu, () => words, {
        splitOptical,
        initialCapacity: 4,
        pageBytes: 65536,
        maxBytes: () => maxBytes,
        reservePageBinding: () => false,
      });
    })()!;
    const output = gpu.createStorageBuffer(
      8 * 4,
      'Read-only pool results',
      GPUBufferUsage.COPY_SRC
    );
    const read = gpu.device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const errors: string[] = [];
    gpu.device.addEventListener('uncapturederror', (event) =>
      errors.push(event.error.message)
    );
    try {
      await pool.ensure(4, 0);
      expect(pool.splitOptical).toBe(splitOptical);
      const initialize = await gpu.computePipelineAsync({
        shader: (x) => {
          const source = `
        ${pool.shader(x)}
        @compute @workgroup_size(1)fn main(){
          let point=pointPoolAllocate();var record:array<u32,169>;
          for(var field=0u;field<169u;field++){record[field]=(field+1u)*13u;}
          pointPoolWrite(point,record);
          pointPoolRecordStore(point,3u,101u);pointPoolRecordStore(point,40u,202u);
          pointPoolRecordStore(point,126u,303u);pointPoolRecordStore(point,168u,404u);
        }`;
          if (splitOptical && maxBytes === 65536)
            expect(source).not.toMatch(
              /pointPoolOptical\.(residentWords|hotOverflowBase)/
            );
          return source;
        },
      });
      const inspect = await gpu.computePipelineAsync({
        shader: (x) => {
          const source = `
        ${pool.shader(x, true)}
        ${x.bindVarBuffer('storage', 'output:array<u32>', output)}
        @compute @workgroup_size(1)fn main(){
          let record=pointPoolReadRecord(0u,169u);let prefix=pointPoolReadRecord(0u,40u);var errors=0u;
          for(var field=0u;field<169u;field++){
            var expected=(field+1u)*13u;
            if field==3u{expected=101u;}if field==40u{expected=202u;}if field==126u{expected=303u;}if field==168u{expected=404u;}
            errors+=u32(record[field]!=expected);errors+=u32(prefix[field]!=select(0u,expected,field<40u));
          }
          output[0]=pointPoolHighWater();output[1]=pointPool.capacity;output[2]=u32(pointPoolReferenced(0u));output[3]=errors;
          output[4]=pointPoolRecordWord(0u,3u);output[5]=pointPoolRecordWord(0u,40u);output[6]=pointPoolRecordWord(0u,126u);output[7]=pointPoolRecordWord(0u,168u);
        }`;
          const linked = linkComputeModule(source, 'main');
          expect(linked.symbols).toBeDefined();
          expect(linked.code).toMatch(
            /var\s*<\s*storage\s*,\s*read\s*>\s+pointPool\s*:/
          );
          if (splitOptical)
            expect(linked.code).toMatch(
              /var\s*<\s*storage\s*,\s*read\s*>\s+pointPoolOptical\s*:/
            );
          if (splitOptical)
            expect(
              /pointPoolOptical\.(residentWords|hotOverflowBase)/.test(
                linked.code
              )
            ).toBe(maxBytes > 65536);
          expect(linked.code).not.toMatch(
            /atomic\w*\s*\(\s*&\s*pointPool\.(highWater|freeCount|overflow)/
          );
          for (const name of [
            'pointPoolWrite',
            'pointPoolStore',
            'pointPoolRecordStore',
            'pointPoolAllocate',
          ])
            expect(linked.symbols?.has(name), name).toBe(false);
          return source;
        },
      });
      const encoder = gpu.device.createCommandEncoder();
      for (const pipeline of [initialize, inspect]) {
        gpu.computePass(encoder, {}, (pass) => {
          pass.setPipeline(pipeline.pipeline);
          pipeline.bindGroups.forEach((group, index) =>
            pass.setBindGroup(index, group)
          );
          pass.dispatchWorkgroups(1);
        });
      }
      encoder.copyBufferToBuffer(output, read);
      gpu.device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      expect(Array.from(new Uint32Array(read.getMappedRange()))).toEqual([
        1,
        pool.capacity,
        1,
        0,
        101,
        202,
        303,
        404,
      ]);
      expect(errors).toEqual([]);
      read.unmap();
    } finally {
      if (read.mapState === 'mapped') read.unmap();
      read.destroy();
      output.destroy();
      dispose();
      gpu.dispose();
    }
  },
  60000
);
