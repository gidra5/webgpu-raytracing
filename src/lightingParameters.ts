import { createEffect, onCleanup } from 'solid-js';
import type { GPUContext, PipelineBuilder } from './gpu';
import type { RendererSettings } from './store';

/** Numeric edits update this block; shader/layout choices remain specialized. */
export function createLightingParameters(gpu: GPUContext, s: RendererSettings) {
  const buffer = gpu.createUniformBuffer(48, 'Lighting and shading parameters');
  onCleanup(() => buffer.destroy());
  gpu.tagResource(buffer, 'uniforms');
  createEffect(() =>
    gpu.writeBuffer(
      buffer,
      0,
      new Float32Array([
        s.sampling.visibilityCheckProbability,
        s.sampling.visibilityCellSize,
        s.sampling.visibilityWarmup,
        0,
        ...s.sunDirection,
        s.sunIntensity,
        s.environmentIntensity,
        s.normalsType,
        s.gi.bouncesDepth,
        s.exposure,
      ])
    )
  );
  return {
    bindings: (x: PipelineBuilder) => `
    struct LightingParameters {visibility:vec4f,sun:vec4f,shading:vec4f}
    ${x.bindVarBuffer('uniform', 'lightingParameters:LightingParameters', buffer)}
  `,
  };
}
