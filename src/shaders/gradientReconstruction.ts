/** Display-only Taylor reconstruction at a known visible surface. It runs after
 * color reconstruction, so approximate fills never become retained observations
 * or enter EMA/history. Real observations always take precedence, including black.
 */
export function gradientReconstructionShader(targetDifferent: boolean) {
  return /* wgsl */ `
  @compute @workgroup_size(8,8)
  fn cacheFillGradientGaps(@builtin(global_invocation_id) id:vec3u){
    if any(id.xy>=viewport){return;}
    let pixel=id.x+id.y*viewport.x;
    if gradientPixelHasObservation(pixel,id.z){return;}
    let surface=primaryRasterSurface(id.xy,id.z);
    if surface.object==MISS_OBJECT{return;}
    let front=dot(surface.normal,surface.position-viewMatrix[3].xyz)<0.0;
    if !front&&materials[faces[surface.face].materialIdx].doubleSided==0u{return;}
    var point:HistorySample;
    point.position=surface.position;point.faceIdx=surface.face;point.objectIdx=surface.object;
    point.frontFace=u32(front);point.birth=1u;point.weight=1.0;
    counter=frame.counter;layer=id.z;
    let estimate=radianceGradientLookup(point);
    if !estimate.found||!all(abs(estimate.radiance)<vec3f(3.402823e38)){return;}
    textureStore(${targetDifferent ? 'gradientOutput' : 'imageTexture'},id.xy,id.z,vec4f(estimate.radiance,0));
  }
`;
}
