import { createMemo, onCleanup } from 'solid-js';
import type { GPUContext, PipelineBuilder } from './gpu';
import {
  VisibilityMode,
  MeshLightSampling,
  ShadingModel,
  usesTransportHistory,
  type RendererSettings,
} from './store';

export const VISIBILITY_CELLS = 32768;
export const VISIBILITY_BYTES = VISIBILITY_CELLS * 64;
export const ratioVisibilityActive = (s: RendererSettings) =>
  !usesTransportHistory(s) &&
  s.shadingModel === ShadingModel.Diffuse &&
  (s.sampling.visibilityMode >= VisibilityMode.RatioRR ||
    (s.meshLightSampling === MeshLightSampling.AnalyticDiffuse &&
      s.sampling.visibilityMode === VisibilityMode.Off));

export const visibilityTypes = /* wgsl */ `
  // Live positive energy sums, followed by an immutable frame snapshot.
  struct VisibilityEntry {
    tag:atomic<u32>,count:atomic<u32>,blocked:array<atomic<u32>,3>,total:array<atomic<u32>,3>,
    frozenTag:u32,frozenCount:u32,frozenBlocked:array<f32,3>,frozenTotal:array<f32,3>,
  }
`;
export function visibilityRatioWGSL(
  cellSize: number | string,
  warmup: number | string
) {
  return /* wgsl */ `
  fn visibilityHash(value:u32)->u32 {
    var x=value;x=(x^(x>>16u))*0x7feb352du;x=(x^(x>>15u))*0x846ca68bu;return x^(x>>16u);
  }
  struct VisibilityPrediction{slot:u32,key:u32,ratio:vec3f,warm:bool}
  fn visibilityPrediction(point:vec3f,normal:vec3f)->VisibilityPrediction {
    let cell=bitcast<vec3u>(vec3i(floor(point/${cellSize})));
    let side=bitcast<vec3u>(vec3i(round(normal*4.)));
    let key=visibilityHash(cell.x^visibilityHash(cell.y)^visibilityHash(cell.z+0x9e3779b9u)^visibilityHash(side.x+13u*side.y+169u*side.z))|1u;
    let slot=visibilityHash(key^0x68bc21ebu)%${VISIBILITY_CELLS}u;
    let warm=visibilityCache[slot].frozenTag==key&&visibilityCache[slot].frozenCount>=${typeof warmup === 'number' ? `${warmup}u` : warmup};
    // The complement keeps fully visible cells exactly 1 despite floating-point
    // addition order. It is the same paired ratio: visible = total - blocked.
    var ratio=vec3f(1);if warm{for(var c=0u;c<3u;c++){let total=visibilityCache[slot].frozenTotal[c];if total>0.{ratio[c]=clamp(1.-visibilityCache[slot].frozenBlocked[c]/total,0.,1.);}}}
    return VisibilityPrediction(slot,key,ratio,warm);
  }
  fn visibilityEnergyAdd(slot:u32,component:u32,blocked:bool,value:f32) {
    var old=0u;if blocked{old=atomicLoad(&visibilityCache[slot].blocked[component]);}else{old=atomicLoad(&visibilityCache[slot].total[component]);}
    loop {
      let sum=bitcast<f32>(old)+value;if !(sum<3.402823e38){return;}
      var exchanged=false;var next=0u;
      if blocked{let r=atomicCompareExchangeWeak(&visibilityCache[slot].blocked[component],old,bitcast<u32>(sum));exchanged=r.exchanged;next=r.old_value;}
      else{let r=atomicCompareExchangeWeak(&visibilityCache[slot].total[component],old,bitcast<u32>(sum));exchanged=r.exchanged;next=r.old_value;}
      if exchanged{return;}old=next;
    }
  }
  fn visibilityObserve(prediction:VisibilityPrediction,energy:vec3f,visible:bool,probability:f32) {
    if !any(energy>vec3f(0)) || !all(abs(energy/probability)<vec3f(3.402823e38)){return;}
    var tag=atomicLoad(&visibilityCache[prediction.slot].tag);
    if tag==0u {
      let claim=atomicCompareExchangeWeak(&visibilityCache[prediction.slot].tag,0u,prediction.key);
      tag=select(claim.old_value,prediction.key,claim.exchanged);
    }
    // Hash collisions stay cold, rather than mixing unrelated surface cells.
    if tag!=prediction.key{return;}
    for(var c=0u;c<3u;c++){if energy[c]>0.{visibilityEnergyAdd(prediction.slot,c,false,energy[c]/probability);
    if !visible{visibilityEnergyAdd(prediction.slot,c,true,energy[c]/probability);}}}
    atomicAdd(&visibilityCache[prediction.slot].count,1u);
  }
`;
}

/** World-space predictor only. It never replaces retained radiance or geometry. */
export function createVisibilityCache(
  gpu: GPUContext,
  settings: RendererSettings,
  runtime = false
) {
  const resources = createMemo(() => {
    if (!ratioVisibilityActive(settings)) return;
    const buffer = gpu.createStorageBuffer(
      VISIBILITY_BYTES,
      'Visibility ratio learning',
      GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    );
    gpu.tagResource(buffer, 'history');
    onCleanup(() => buffer.destroy());
    let pipeline: Awaited<ReturnType<GPUContext['computePipelineAsync']>>;
    const ready = gpu
      .computePipelineAsync({
        shader: (x) => `${visibilityTypes}
      ${x.bindVarBuffer('storage', 'visibilityCache:array<VisibilityEntry>', buffer)}
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
        let i=id.x;if i>=${VISIBILITY_CELLS}u{return;}
        visibilityCache[i].frozenTag=atomicLoad(&visibilityCache[i].tag);
        for(var c=0u;c<3u;c++){
          visibilityCache[i].frozenBlocked[c]=bitcast<f32>(atomicLoad(&visibilityCache[i].blocked[c]));
          visibilityCache[i].frozenTotal[c]=bitcast<f32>(atomicLoad(&visibilityCache[i].total[c]));
        }
        visibilityCache[i].frozenCount=atomicLoad(&visibilityCache[i].count);
      }`,
      })
      .then((value) => {
        pipeline = value;
      });
    // Preparation reports failures when this mode is actually used.
    void ready.catch(() => {});
    return {
      buffer,
      ready,
      get pipeline() {
        return pipeline;
      },
      revision: -1,
      frame: -1,
    };
  });
  return {
    bindings(x: PipelineBuilder) {
      const r = resources();
      if (!r) return '';
      return `${visibilityTypes}${x.bindVarBuffer('storage', 'visibilityCache:array<VisibilityEntry>', r.buffer)}${visibilityRatioWGSL(runtime ? 'lightingParameters.visibility.y' : settings.sampling.visibilityCellSize, runtime ? 'u32(lightingParameters.visibility.z)' : settings.sampling.visibilityWarmup)}`;
    },
    async prepare() {
      await resources()?.ready;
    },
    begin(encoder: GPUCommandEncoder, revision: number, frame: number) {
      const r = resources();
      if (!r) return;
      if (r.revision === revision && r.frame === frame) return;
      if (r.revision !== revision) {
        encoder.clearBuffer(r.buffer);
        r.revision = revision;
      }
      r.frame = frame;
      const pass = encoder.beginComputePass({
        label: 'Visibility ratio snapshot',
      });
      pass.setPipeline(r.pipeline.pipeline);
      r.pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(VISIBILITY_CELLS / 64);
      pass.end();
    },
  };
}
