import { holdoutBytes, summarizeError } from './onlineError';
import type { GPUContext, PipelineBuilder } from '../gpu';
import { residualMomentsWGSL } from './residuals';
import { stages, zeroTimes, type Quality, type Stage } from './budget';

// The first 40 bytes belong to admission. Read both allocator counters, two
// small reductions and a timestamp for each boundary in the same mapping.
const qualityOffset = 48,
  errorOffset = 96,
  timeOffset = errorOffset + holdoutBytes;
const stamps = stages.length + 1;
export const feedbackBytes = timeOffset + stamps * 8;
export function createBudgetMeter(gpu: GPUContext) {
  const device = gpu.device;
  const queries = device.features.has('timestamp-query')
    ? device.createQuerySet({ type: 'timestamp', count: stamps })
    : undefined;
  const resolve = queries
    ? device.createBuffer({
        size: stamps * 8,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
        label: 'Budget stage timestamps',
      })
    : undefined;
  const params = gpu.createUniformBuffer(16, 'Frame budget rates');
  const moments = gpu.createStorageBuffer(
    48,
    'Budget residual estimates',
    GPUBufferUsage.COPY_SRC
  );
  const errors = gpu.createStorageBuffer(
    holdoutBytes,
    'Independent image error trials',
    GPUBufferUsage.COPY_SRC
  );
  const bind = (x: PipelineBuilder) =>
    x.bindVarBuffer('uniform', 'budget:vec4f', params);
  return {
    bind,
    errorBinding: (x: PipelineBuilder) =>
      bind(x) + x.bindVarBuffer('storage', 'errors:array<vec4f>', errors),
    upload(patches: number, image: number, points: number, frame: number) {
      device.queue.writeBuffer(
        params,
        0,
        new Float32Array([patches, image, points, frame % 16777216])
      );
    },
    mark(encoder: GPUCommandEncoder, stage: Stage | 'end') {
      if (!queries) return;
      encoder
        .beginComputePass({
          label: 'Budget ' + stage,
          timestampWrites: {
            querySet: queries,
            beginningOfPassWriteIndex:
              stage === 'end' ? stages.length : stages.indexOf(stage),
          },
        })
        .end();
    },
    // Bounded rotating sample of entries. No full-frame scans or diagnostic
    // atomics. Each lane summarizes four records of each active population.
    pipeline(
      graph: GPUBuffer | undefined,
      image: GPUBuffer | undefined,
      history: (x: PipelineBuilder) => string
    ) {
      return gpu.computePipeline({
        shader: (x) => `
   ${bind(x)}
   ${history(x)}
   ${residualMomentsWGSL}
   ${graph ? x.bindVarBuffer('read-only-storage', 'graph:array<Residual>', graph) : ''}
   ${image ? x.bindVarBuffer('read-only-storage', 'pixels:array<Residual>', image) : ''}
   ${x.bindVarBuffer('storage', 'summary:array<vec4f,3>', moments)}
   var<workgroup> g:array<vec4f,64>;
   var<workgroup> h:array<vec4f,64>;
   var<workgroup> lifetime:array<vec4f,64>;
   fn errorMoments(r:Residual,screen:bool)->vec4f{
     if r.count==0u{return vec4f(0);}
     let variance=max(vec3f(0),r.m2/f32(max(1u,r.count-1u)));
     let mu2=max(vec3f(0),r.mean*r.mean-variance/f32(r.count));
     let scale=max(.01,length(r.baseline+r.mean));
     // Undo the dominant inverse-probability amplification for ranking.
     let noise=length(sqrt(variance*select(1.,r.probability,screen)))/scale;
     let bias=length(sqrt(mu2))/scale;
     if !(noise>=0.&&bias>=0.){return vec4f(0);}
     // The signed image corrections already carry their selection
     // probability. Undoing it here would understate sparse-image error.
     let se=select(1.,length(sqrt(variance/f32(r.count)))/scale,r.probes>=2u);
     return vec4f(min(4.,bias),min(4.,noise),1.,min(4.,se));
   }
   @compute @workgroup_size(64) fn main(@builtin(local_invocation_index) i:u32){
     var a=vec4f(0);var b=vec4f(0);var life=vec4f(0);
     for(var j=0u;j<4u;j++){
       let seed=residualHash(u32(budget.w)*256u+i+j*64u);
       let id=seed%max(1u,min(pointPoolHighWater(),pointPool.capacity));
       if id<pointPool.capacity&&pointPoolReferenced(id)&&!pointPoolReconstructed(id){
          let now=u32(budget.w)+1u;
          let born=pointPoolRecordWord(id,8u);
          let age=now-min(now,born);
          life+=vec4f(f32(min(8u,age))/8.,1.,f32(age),f32(age==0u));
          ${graph ? 'if graph[id].stamp==residualKey(id){a+=errorMoments(graph[id],false);}' : ''}
       }
       ${image ? 'b+=errorMoments(pixels[seed%arrayLength(&pixels)],true);' : ''}
     }
     g[i]=a;h[i]=b;lifetime[i]=life;
     for(var stride=32u;stride>0u;stride>>=1u){
       workgroupBarrier();
       if i<stride{g[i]+=g[i+stride];h[i]+=h[i+stride];lifetime[i]+=lifetime[i+stride];}
     }
     if i==0u{summary[0]=g[0];summary[1]=h[0];summary[2]=lifetime[0];}
   }`,
      });
    },
    finish(
      encoder: GPUCommandEncoder,
      buffer: GPUBuffer,
      pointPool: GPUBuffer,
      reduction?: ReturnType<GPUContext['computePipeline']>
    ) {
      if (reduction) {
        const pass = encoder.beginComputePass({
          label: 'Budget residual feedback',
        });
        pass.setPipeline(reduction.pipeline);
        reduction.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
        pass.dispatchWorkgroups(1);
        pass.end();
        encoder.copyBufferToBuffer(moments, 0, buffer, qualityOffset, 48);
      }
      encoder.copyBufferToBuffer(errors, 0, buffer, errorOffset, holdoutBytes);
      encoder.copyBufferToBuffer(pointPool, 0, buffer, 40, 8);
      this.mark(encoder, 'end');
      if (queries && resolve) {
        encoder.resolveQuerySet(queries, 0, stamps, resolve, 0);
        encoder.copyBufferToBuffer(resolve, 0, buffer, timeOffset, stamps * 8);
      }
    },
    dispose() {
      params.destroy();
      errors.destroy();
      moments.destroy();
      queries?.destroy();
      resolve?.destroy();
    },
  };
}
export function decodeBudget(
  words: Uint32Array,
  hasTimes: boolean,
  hasQuality: boolean
) {
  const times = zeroTimes();
  if (hasTimes) {
    const data = new BigUint64Array(words.buffer, timeOffset, stamps);
    if (data[0] && data.every((v, i) => !i || v >= data[i - 1]))
      stages.forEach(
        (s, i) => (times[s] = Number(data[i + 1] - data[i]) / 1e6)
      );
  }
  const values = new Float32Array(words.buffer, qualityOffset, 12);
  function quality(i: number): Quality {
    const observations = hasQuality ? values[i + 2] : 0;
    return {
      bias: observations ? values[i] / observations : 0,
      noise: observations ? values[i + 1] / observations : 0,
      observations,
      ...(observations ? { uncertainty: values[i + 3] / observations } : {}),
    };
  }
  return {
    times,
    points: Math.max(0, words[10] - words[11]),
    error: summarizeError(
      new Float32Array(
        words.buffer,
        words.byteOffset + errorOffset,
        holdoutBytes / 4
      )
    ),
    history:
      hasQuality && values[9] > 0
        ? {
            reuse: values[8] / values[9],
            age: values[10] / values[9],
            newFraction: values[11] / values[9],
            count: values[9],
          }
        : undefined,
    graph: quality(0),
    image: quality(4),
  };
}
