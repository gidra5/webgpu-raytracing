import { expect, it } from 'vitest';
import { createRoot } from 'solid-js';
import { createGPU } from '../src/gpu';
import { createPointPool, pointPoolGrowth } from '../src/pointPool';

it.each([false, true])(
  'matches scalar pool IO for record prefixes and complete writes (paged %s)',
  async (paged) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const words = 169,
      pageBytes = 65536;
    let stop = () => {};
    const pool = createRoot((dispose) => {
      stop = dispose;
      return createPointPool(gpu, () => words, {
        pageBytes,
        initialCapacity: 4,
        maxBytes: () => pageBytes * (paged ? 2 : 1),
      });
    })()!;
    const result = gpu.createStorageBuffer(
      5 * 16,
      'Bulk record IO differential',
      GPUBufferUsage.COPY_SRC
    );
    const read = gpu.device.createBuffer({
      size: result.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
      const single = pointPoolGrowth(words, 0, 0, 0, pageBytes).maximum;
      await pool.ensure(paged ? single + 1 : 64, 0);
      expect(pool.buffers()).toHaveLength(paged ? 2 : 1);
      const split = (pool.buffers()[0].size - 16) / 4;
      const crossing = Math.floor(split / words);
      const points = paged
        ? [0, crossing - 1, crossing, crossing + 1, pool.capacity - 1]
        : [0, 1, 31, 62, 63];
      if (paged) {
        expect(split % words).not.toBe(0);
        expect(crossing + 1).toBeLessThan(pool.capacity);
      }
      const job = await gpu.computePipelineAsync({
        shader: (x) => `
      ${pool.shader(x)}${x.bindVarBuffer('storage', 'result:array<u32>', result)}
      @compute @workgroup_size(1)fn main(){
        let points=array<u32,5>(${points.map((point) => `${point}u`).join(',')});
        let counts=array<u32,6>(0u,1u,40u,41u,169u,170u);
        for(var row=0u;row<5u;row++){
          let point=points[row];var record:array<u32,169>;
          for(var word=0u;word<169u;word++){record[word]=(point*0x9e3779b9u)^(word*0x85ebca6bu)^0xa511e9b3u;}
          let mark=pointPool.capacity*169u+point;pointPoolStore(mark,0x0123456fu);
          pointPoolWrite(point,record);
          var writes=0u;for(var word=0u;word<169u;word++){writes+=u32(pointPoolLoad(point*169u+word)!=record[word]);}
          var reads=0u;
          for(var query=0u;query<6u;query++){
            let count=counts[query];let prefix=pointPoolReadRecord(point,count);
            for(var word=0u;word<169u;word++){reads+=u32(prefix[word]!=select(0u,record[word],word<min(count,169u)));}
          }
          let base=point*169u;let kind=select(2u,select(1u,0u,base+169u<=${split}u),base<${split}u);
          result[row*4u]=writes;result[row*4u+1u]=reads;result[row*4u+2u]=pointPoolLoad(mark);result[row*4u+3u]=kind;
        }
      }`,
      });
      const encoder = gpu.device.createCommandEncoder(),
        pass = encoder.beginComputePass();
      pass.setPipeline(job.pipeline);
      job.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(1);
      pass.end();
      encoder.copyBufferToBuffer(result, read);
      gpu.device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const values = new Uint32Array(read.getMappedRange()),
        kinds = new Set<number>();
      points.forEach((point, row) => {
        const base = point * words,
          kind = base + words <= split ? 0 : base >= split ? 2 : 1;
        expect(
          Array.from(values.slice(row * 4, row * 4 + 4)),
          `point ${point}`
        ).toEqual([0, 0, 0x01234563, kind]);
        kinds.add(kind);
      });
      if (paged) expect([...kinds].sort()).toEqual([0, 1, 2]);
    } finally {
      if (read.mapState === 'mapped') read.unmap();
      read.destroy();
      result.destroy();
      stop();
      gpu.dispose();
    }
  },
  60000
);
