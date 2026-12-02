/** One stateless Bernoulli decision per film pixel/frame, shared by all layers. */
export default /* wgsl */ `
  fn pixelRenders(pixel:vec2u)->bool {
    // A different multiplier from the frame seed's 747796405 avoids temporal cancellation.
    var h=(pixel.x+pixel.y*viewport.x)^seed^(frame.counter*0x9e3779b9u)^0x94d049bbu;
    h=(h^(h>>16u))*0x7feb352du;h=(h^(h>>15u))*0x846ca68bu;h=h^(h>>16u);
    // Exactly representable values in [0,1): endpoints need no special branches.
    return f32(h>>8u)/16777216.0<frame.renderProbability;
  }
`;
