/** One surface event. Two triangle coordinates, two charts, time, incident RGB.
 * Use a row-major upper triangle for the weighted population covariance. */
export const PATCH_DIMENSIONS = 10;
export const PATCH_COVARIANCE_WORDS = 55;
export const PATCH_WORDS = 115;
// Transmission mass, unconditional RGB throughput and RGB product.
// Subtracting those moments from the totals gives the reflection branch.
export const GLASS_WORDS = PATCH_WORDS + 7;
const baseWords = (words: number) =>
  words >= GLASS_WORDS ? GLASS_WORDS : words < PATCH_WORDS ? 91 : PATCH_WORDS;
// New records always include reflection/transmission moments. Keep the
// smaller layouts readable for older diagnostic snapshots.
export function patchStride(gi: boolean, priority: boolean) {
  return GLASS_WORDS + Number(priority) + 4 * Number(gi);
}
export function isPatch(words: number) {
  return [0, 1, 4, 5].includes(words - baseWords(words));
}
export function patchLayout(words: number) {
  const priority = (words - baseWords(words)) % 2 === 1;
  const d = 9 + Number(priority);
  return {
    priority,
    gi: words >= baseWords(words) + 4,
    temporal: words >= PATCH_WORDS ? d + 82 : 0,
    direction: d,
    observations: d + 14,
    mass: d + 15,
    mass2: d + 16,
    gain: d + 17,
    mean: d + 20,
    covariance: d + 27,
    evidence: words >= PATCH_WORDS ? d + 105 : 0,
    glass: words >= GLASS_WORDS ? d + 106 : 0,
    state: baseWords(words) + Number(priority),
  };
}
export const patchMembers =
  'directionOutgoing:vec3f,directionTransport:vec3f,directionObservations:u32,patchEvidence:f32,patchWeight:f32,patchWeight2:f32,patchGain:vec3f,patchMean:array<f32,7>,patchCov:array<f32,55>,trend:array<f32,16>,previousLight:vec3f,previousGain:vec3f,anchorStamp:u32,transmitMass:f32,transmitGain:vec3f,transmitLight:vec3f,';
export function patchCodec(prefix: string, words: number) {
  const f = patchLayout(words),
    d = f.direction;
  const fields: [string, number][] = [
    ['position', 0],
    ['contribution', 4],
    ['direction', d],
    ['directionDirect', d + 4],
    ['directionOutgoing', d + 8],
    ['directionTransport', d + 11],
    ['patchGain', f.gain],
  ];
  if (f.glass)
    fields.push(['transmitGain', f.glass + 1], ['transmitLight', f.glass + 4]);
  if (f.temporal)
    fields.push(
      ['previousLight', f.temporal + 16],
      ['previousGain', f.temporal + 19]
    );
  return /*wgsl*/ `
  fn ${prefix}Decode(w:array<u32,${words}>)->HistorySample{
    var s:HistorySample;
    ${fields.map(([field, i]) => 's.' + field + '=bitcast<vec3f>(vec3u(w[' + i + '],w[' + (i + 1) + '],w[' + (i + 2) + ']));').join('\n')}
    s.faceIdx=w[3];s.objectIdx=select(w[7]&0x7fffffffu,0xffffffffu,w[7]==0xffffffffu);s.frontFace=w[7]>>31u;
    s.birth=w[8];s.weight=1.;${f.priority ? 's.priority=w[9];' : ''}
    s.directionPDF=bitcast<f32>(w[${d + 3}]);s.directionUpdates=w[${d + 7}];s.directionObservations=w[${f.observations}];
    ${f.glass ? 's.transmitMass=bitcast<f32>(w[' + f.glass + ']);' : ''}
    s.patchEvidence=${f.evidence ? 'bitcast<f32>(w[' + f.evidence + '])' : 'f32(s.directionUpdates)'};
    s.patchWeight=bitcast<f32>(w[${f.mass}]);s.patchWeight2=bitcast<f32>(w[${f.mass2}]);
    for(var i=0u;i<7u;i++){s.patchMean[i]=bitcast<f32>(w[${f.mean}u+i]);}
    for(var i=0u;i<55u;i++){s.patchCov[i]=bitcast<f32>(w[${f.covariance}u+i]);}
    ${
      f.temporal
        ? `for(var i=0u;i<16u;i++){s.trend[i]=bitcast<f32>(w[${f.temporal}u+i]);}
    s.anchorStamp=w[${f.temporal + 22}];`
        : ''
    }
    ${f.gi ? 's.gi=GIState(w[' + f.state + '],w[' + (f.state + 1) + '],0u,w[' + (f.state + 2) + ']);s.giError=bitcast<f32>(w[' + (f.state + 3) + ']);' : ''}
    return s;
  }
  fn ${prefix}Encode(s:HistorySample)->array<u32,${words}>{
    var w:array<u32,${words}>;
    ${fields.map(([field, i]) => ['x', 'y', 'z'].map((c, j) => 'w[' + (i + j) + ']=bitcast<u32>(s.' + field + '.' + c + ');').join('')).join('\n')}
    w[3]=s.faceIdx;w[7]=select(s.objectIdx|(s.frontFace<<31u),0xffffffffu,s.objectIdx==0xffffffffu);w[8]=s.birth;
    ${f.priority ? 'w[9]=s.priority;' : ''}
    w[${d + 3}]=bitcast<u32>(s.directionPDF);w[${d + 7}]=s.directionUpdates;w[${f.observations}]=s.directionObservations;
    ${f.glass ? 'w[' + f.glass + ']=bitcast<u32>(s.transmitMass);' : ''}
    ${f.evidence ? 'w[' + f.evidence + ']=bitcast<u32>(s.patchEvidence);' : ''}
    w[${f.mass}]=bitcast<u32>(s.patchWeight);w[${f.mass2}]=bitcast<u32>(s.patchWeight2);
    for(var i=0u;i<7u;i++){w[${f.mean}u+i]=bitcast<u32>(s.patchMean[i]);}
    for(var i=0u;i<55u;i++){w[${f.covariance}u+i]=bitcast<u32>(s.patchCov[i]);}
    ${
      f.temporal
        ? `for(var i=0u;i<16u;i++){w[${f.temporal}u+i]=bitcast<u32>(s.trend[i]);}
    w[${f.temporal + 22}]=s.anchorStamp;`
        : ''
    }
    ${f.gi ? 'w[' + f.state + ']=s.gi.updates;w[' + (f.state + 1) + ']=s.gi.lastUpdate;w[' + (f.state + 2) + ']=s.gi.flags;w[' + (f.state + 3) + ']=bitcast<u32>(s.giError);' : ''}
    return w;
  }`;
}
