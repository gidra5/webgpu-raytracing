import { createBufferPages, clearPages, type BufferPages } from './pages';

/** Stable lexicographic ordering of GPU-produced unsigned keys. Input: count,
 * three reserved words, then keyWords words per candidate. Callers encode birth,
 * retention priority and ordered float bits in semantic significance order.
 * Equal keys use the original ordinal, so scatter scheduling cannot break ties.
 * Initial workgroup sorts are followed by disjoint parallel merge passes.
 * No candidate payload or count is read by the CPU.
 */
export function createGpuOrder(
  device: GPUDevice,
  capacity: number,
  keyWords: number,
  options: {
    label?: string;
    pageLimit?: number;
    tag?: (buffer: GPUBuffer) => GPUBuffer;
  } = {}
) {
  if (
    !Number.isSafeInteger(capacity) ||
    capacity < 1 ||
    !Number.isSafeInteger(keyWords) ||
    keyWords < 1
  )
    throw Error('Invalid GPU ordering layout');
  const inputBytes = 16 + capacity * keyWords * 4;
  if (
    !Number.isSafeInteger(inputBytes) ||
    inputBytes >
      Math.min(
        device.limits.maxBufferSize,
        device.limits.maxStorageBufferBindingSize
      )
  )
    throw Error(
      'GPU ordering keys exceed the device storage-buffer limit; batch the candidates'
    );
  const stages = Math.max(0, Math.ceil(Math.log2(capacity / 256)));
  const layout = {
    first: 8,
    second: 8 + capacity,
    inverse: 8 + 2 * capacity,
    sorted: 8 + capacity * (stages % 2),
  };
  const label = options.label ?? 'Cache candidate ordering';
  const limit = Math.min(
    device.limits.maxBufferSize,
    device.limits.maxStorageBufferBindingSize,
    options.pageLimit ?? Infinity
  );
  const made: GPUBuffer[] = [];
  const make = (words: number, label: string, usage: number) => {
    const b = device.createBuffer({
      label,
      size: Math.max(16, words * 4),
      usage,
    });
    made.push(b);
    return options.tag?.(b) ?? b;
  };
  let pages: BufferPages,
    parameters: GPUBuffer,
    pipelines: Record<'initial' | 'merge' | 'inverse', GPUComputePipeline>,
    binding: GPUBindGroupLayout;
  const width = device.limits.maxComputeWorkgroupsPerDimension;
  try {
    pages = createBufferPages(
      8 + 3 * capacity,
      limit,
      label,
      GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
      make
    );
    parameters = make(
      Math.max(1, stages) * 64,
      label + ' merge parameters',
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    );
    const params = new Uint32Array(Math.max(1, stages) * 64);
    for (let stage = 0; stage < stages; stage++)
      params.set([256 * 2 ** stage, stage % 2, 0, 0], stage * 64);
    device.queue.writeBuffer(parameters, 0, params);
    const code = /*wgsl*/ `
      struct Words{v:array<atomic<u32>>} struct Keys{v:array<u32>} struct Stage{run:u32,source:u32,pad:vec2u}
      @group(0) @binding(0) var<storage,read_write> a:Words;
      @group(0) @binding(1) var<storage,read_write> b:Words;
      @group(0) @binding(2) var<storage,read> keys:Keys;
      @group(0) @binding(3) var<uniform> stage:Stage;
      fn load(i:u32)->u32{if i<${pages.pageWords}u{return atomicLoad(&a.v[i]);}return atomicLoad(&b.v[i-${pages.pageWords}u]);}
      fn store(i:u32,x:u32){if i<${pages.pageWords}u{atomicStore(&a.v[i],x);}else{atomicStore(&b.v[i-${pages.pageWords}u],x);}}
      fn less(x:u32,y:u32)->bool{if x==y{return false;}if x==0xffffffffu{return false;}if y==0xffffffffu{return true;}for(var k=0u;k<${keyWords}u;k++){let a=keys.v[4u+x*${keyWords}u+k];let b=keys.v[4u+y*${keyWords}u+k];if a<b{return true;}if a>b{return false;}}return x<y;}
      var<workgroup> order:array<u32,256>;
      @compute @workgroup_size(256) fn initial(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_id) local:vec3u){
        let block=group.x+group.y*${width}u;let first=block*256u;let count=min(keys.v[0],${capacity}u);if first>=count{return;}let i=first+local.x;
        if i==0u&&keys.v[0]>${capacity}u{atomicOr(&a.v[0],1u);}order[local.x]=select(0xffffffffu,i,i<count);workgroupBarrier();
        for(var size=2u;size<=256u;size*=2u){for(var stride=size/2u;stride>0u;stride/=2u){let other=local.x^stride;if other>local.x{let x=order[local.x];let y=order[other];let ascending=(local.x&size)==0u;if (ascending&&less(y,x))||(!ascending&&less(x,y)){order[local.x]=y;order[other]=x;}}workgroupBarrier();}}
        if i<${capacity}u{store(${layout.first}u+i,order[local.x]);}
      }
      fn invocation(id:vec3u)->u32{return id.x+id.y*${width}u*64u;}
      @compute @workgroup_size(64) fn merge(@builtin(global_invocation_id) id:vec3u){
        let i=invocation(id);let count=min(keys.v[0],${capacity}u);if i>=count{return;}
        let base=i/(2u*stage.run)*(2u*stage.run);let middle=min(base+stage.run,count);let end=min(base+2u*stage.run,count);let left=i<middle;
        var low=select(base,middle,left);var high=select(middle,end,left);let source=${layout.first}u+stage.source*${capacity}u;let value=load(source+i);
        let otherFirst=low;
        while low<high{let mid=(low+high)/2u;if less(load(source+mid),value){low=mid+1u;}else{high=mid;}}
        let own=i-select(middle,base,left);let destination=base+own+low-otherFirst;
        store(${layout.first}u+(1u-stage.source)*${capacity}u+destination,value);
      }
      @compute @workgroup_size(64) fn inverse(@builtin(global_invocation_id) id:vec3u){let i=invocation(id);let count=min(keys.v[0],${capacity}u);if i>=count{return;}store(${layout.inverse}u+load(${layout.sorted}u+i),i);}
    `;
    binding = device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'storage' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'storage' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'read-only-storage' },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: 'uniform',
            hasDynamicOffset: true,
            minBindingSize: 16,
          },
        },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [binding],
    });
    const module = device.createShaderModule({ label, code });
    pipelines = Object.fromEntries(
      ['initial', 'merge', 'inverse'].map((entry) => [
        entry,
        device.createComputePipeline({
          label: label + ' ' + entry,
          layout: pipelineLayout,
          compute: { module, entryPoint: entry },
        }),
      ])
    ) as typeof pipelines;
  } catch (error) {
    made.forEach((b) => b.destroy());
    throw error;
  }
  const groups = new WeakMap<GPUBuffer, GPUBindGroup>();
  let disposed = false;
  return {
    pages,
    layout,
    capacity,
    keyWords,
    encode(encoder: GPUCommandEncoder, input: GPUBuffer) {
      if (disposed) throw Error(label + ' is disposed');
      if (input.size < inputBytes)
        throw Error('GPU key buffer is smaller than its reservation');
      let group = groups.get(input);
      if (!group) {
        group = device.createBindGroup({
          layout: binding,
          entries: [...pages.buffers, input, parameters].map(
            (buffer, binding) => ({
              binding,
              resource:
                binding === 2
                  ? { buffer, size: inputBytes }
                  : binding === 3
                    ? { buffer, size: 16 }
                    : { buffer },
            })
          ),
        });
        groups.set(input, group);
      }
      clearPages(encoder, pages, 0, 32);
      const dispatch = (
        entry: keyof typeof pipelines,
        count: number,
        stage = 0
      ) => {
        const y = Math.ceil(count / width);
        if (y > width) throw Error('GPU sort dispatch exceeds device limits');
        const pass = encoder.beginComputePass({ label: label + ' ' + entry });
        pass.setPipeline(pipelines[entry]);
        pass.setBindGroup(0, group!, [stage * 256]);
        pass.dispatchWorkgroups(Math.min(count, width), y);
        pass.end();
      };
      dispatch('initial', Math.ceil(capacity / 256));
      for (let stage = 0; stage < stages; stage++)
        dispatch('merge', Math.ceil(capacity / 64), stage);
      dispatch('inverse', Math.ceil(capacity / 64));
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      made.forEach((b) => b.destroy());
    },
  };
}
