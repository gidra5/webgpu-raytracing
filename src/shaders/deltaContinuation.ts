// Perfect, non-emissive interfaces between lighting vertices consume no
// storage. Bound closed mirror cavities independently of the lighting depth.
export const maxDeltaSteps = 128;
export const deltaRouletteStart = 24;
export const deltaInterface = (s: string) =>
  `all(${s}.emission==vec3f(0))&&(${s}.transmission>=1.||(${s}.metallic>=1.&&${s}.roughness<=.001))`;
