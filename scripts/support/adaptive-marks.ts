import { RASTER_CHUNK_TRIANGLES as chunkSize } from '../../src/rasterChunks';

export type MarkMode = 'full' | 'chunks' | 'triangles' | 'hybrid';
export function markMode(variant: string): MarkMode | undefined {
  return (['full', 'chunks', 'triangles', 'hybrid'] as const).find((m) =>
    variant.startsWith(m)
  );
}

const lanes = 128;
export function markLayout(
  mode: MarkMode | undefined,
  chunks: number,
  planes: number,
  pixels: number,
  reusableBytes: number
) {
  const enabled = mode && mode !== 'full';
  const triangles = mode !== 'chunks';
  const bits = enabled ? chunks * (triangles ? chunkSize : 1) : 0;
  const words = Math.ceil(bits / 32);
  const blocks = Math.ceil(words / lanes);
  // Reuse a freed chunk list if possible. A full list per triangle and
  // projection would cost nearly a GiB on Emerald. Bound the shared stream
  // and let overflowing projections draw all chunks instead of losing hits.
  const bytes = 4 * Math.min(bits * planes, pixels * 8);
  return {
    words,
    blocks,
    planes,
    chunks,
    triangles,
    storage: {
      marks: 4 * words * planes,
      scan: enabled ? 4 * (1 + blocks * planes) : 0,
      stream: bytes > reusableBytes ? bytes : 0,
    },
  };
}

/** Compact marked IDs in ascending primitive order within each projection.
 * A single allocation per projection allows uneven populations across views.
 * The chunk filter's two work lists are no longer live at this point. */
export function compactMarks(
  device: GPUDevice,
  layout: ReturnType<typeof markLayout>,
  marks: GPUBuffer,
  scan: GPUBuffer,
  stream: GPUBuffer,
  args: GPUBuffer
) {
  const { words, blocks, planes, chunks, triangles } = layout;
  const width = Math.min(
    blocks,
    device.limits.maxComputeWorkgroupsPerDimension
  );
  const module = device.createShaderModule({
    label: 'Adaptive mark compaction',
    code: /*wgsl*/ `
    const N=${lanes}u;
    const WORDS=${words}u;
    const BLOCKS=${blocks}u;
    const WIDTH=${width}u;
    struct Scan {cursor:atomic<u32>,offsets:array<u32>}
    struct Draw {vertices:u32,instances:u32,first:u32,base:u32}
    @group(0) @binding(0)var<storage,read> masks:array<u32>;
    @group(0) @binding(1)var<storage,read_write> scan:Scan;
    @group(0) @binding(2)var<storage,read_write> draws:array<Draw>;
    @group(0) @binding(3)var<storage,read_write> stream:array<u32>;
    var<workgroup> sums:array<u32,N>;
    fn prefix(i:u32,value:u32)->u32{
      sums[i]=value;workgroupBarrier();
      for(var s=1u;s<N;s*=2u){
        var v=0u;if i>=s{v=sums[i-s];}
        workgroupBarrier();sums[i]+=v;workgroupBarrier();
      }
      return sums[i]-value;
    }
    @compute @workgroup_size(N)fn countMarks(@builtin(local_invocation_index)i:u32,@builtin(workgroup_id)g:vec3u){
      let b=g.x+g.y*WIDTH;if b>=BLOCKS{return;}
      let j=b*N+i;var count=0u;
      if j<WORDS{count=countOneBits(masks[g.z*WORDS+j]);}
      sums[i]=count;workgroupBarrier();
      for(var s=N/2u;s>0u;s>>=1u){
        if i<s{sums[i]+=sums[i+s];}workgroupBarrier();
      }
      if i==0u{scan.offsets[g.z*BLOCKS+b]=sums[0];}
    }
    @compute @workgroup_size(N)fn prefixMarks(@builtin(local_invocation_index)i:u32,@builtin(workgroup_id)g:vec3u){
      let begin=i*((BLOCKS+N-1u)/N);let end=min(BLOCKS,begin+(BLOCKS+N-1u)/N);
      let at=g.x*BLOCKS;var n=0u;
      for(var j=begin;j<end;j++){n+=scan.offsets[at+j];}
      var start=prefix(i,n);
      for(var j=begin;j<end;j++){let v=scan.offsets[at+j];scan.offsets[at+j]=start;start+=v;}
      if i==N-1u{
        let base=atomicAdd(&scan.cursor,start);
        if base+start>arrayLength(&stream){
          draws[g.x]=Draw(${chunkSize * 3}u,${chunks}u,0u,0x80000000u);
        }else{
          draws[g.x]=${triangles ? 'Draw(start*3u,1u,0u,base)' : 'Draw(' + chunkSize * 3 + 'u,start,0u,base)'};
        }
      }
    }
    @compute @workgroup_size(N)fn scatterMarks(@builtin(local_invocation_index)i:u32,@builtin(workgroup_id)g:vec3u){
      let b=g.x+g.y*WIDTH;if b>=BLOCKS{return;}
      let base=draws[g.z].base;
      let j=b*N+i;var mask=0u;
      if j<WORDS{mask=masks[g.z*WORDS+j];}
      let offset=prefix(i,countOneBits(mask));
      if base==0x80000000u{return;}
      var dst=base+scan.offsets[g.z*BLOCKS+b]+offset;
      while mask!=0u{
        stream[dst]=j*32u+firstTrailingBit(mask);
        dst++;mask&=mask-1u;
      }
    }
  `,
  });
  const passes = ['countMarks', 'prefixMarks', 'scatterMarks'].map(
    (entryPoint, index) => {
      const pipeline = device.createComputePipeline({
        label: entryPoint,
        layout: 'auto',
        compute: { module, entryPoint },
      });
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [marks, scan, args, stream].flatMap((buffer, binding) =>
          (index === 0 && binding > 1) || (index === 1 && binding === 0)
            ? []
            : [{ binding, resource: { buffer } }]
        ),
      });
      return (e: GPUCommandEncoder) => {
        const pass = e.beginComputePass({ label: 'Adaptive ' + entryPoint });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        if (index === 1) pass.dispatchWorkgroups(planes);
        else pass.dispatchWorkgroups(width, Math.ceil(blocks / width), planes);
        pass.end();
      };
    }
  );
  return (e: GPUCommandEncoder) => {
    e.clearBuffer(scan, 0, 4);
    for (const pass of passes) pass(e);
  };
}
