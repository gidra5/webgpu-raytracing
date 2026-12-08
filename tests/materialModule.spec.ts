import { expect, it } from 'vitest';
import { materialModule } from '../src/shaders/materials';
import { linkComputeModule } from '../src/shaderModule';

it('removes UV-density dependencies only for scenes without any material textures', () => {
  const linked = (hasMaterialTextures?: boolean) =>
    linkComputeModule(
      `
    ${materialModule(1, false, hasMaterialTextures)}
    @compute @workgroup_size(1) fn main(){surfaceLod=textureLOD(BVHIntersectionResult(),Ray());}
  `,
      'main'
    );
  const untextured = linked(false);
  expect(untextured.symbols).toBeDefined();
  expect(untextured.code).not.toContain('faceVertexTexture');
  expect(untextured.code).not.toContain('materialTextureMaxDimension');
  expect(untextured.code).not.toContain('textureDimensions');
  // This is scene-wide: an untextured receiver can still sample a textured emitter.
  for (const textured of [linked(true), linked()]) {
    expect(textured.symbols).toBeDefined();
    expect(textured.code).toContain('faceVertexTexture');
    expect(textured.code).toContain('textureDimensions');
  }
});
