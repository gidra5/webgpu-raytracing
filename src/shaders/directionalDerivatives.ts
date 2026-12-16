import {
  sparseRecordFields,
  directionalGradientField,
  directionalHessianField,
  directionalHessianStoragePairs,
} from '../sparseHistory';

export function replaceShaderFunction(
  source: string,
  name: string,
  replacement: string
) {
  const start = source.indexOf(`fn ${name}(`);
  if (start < 0) throw Error('Missing shader function ' + name);
  let end = source.indexOf('{', start) + 1,
    depth = 1;
  while (depth && end < source.length) {
    if (source[end] === '{') depth++;
    if (source[end] === '}') depth--;
    end++;
  }
  if (depth) throw Error('Unclosed shader function ' + name);
  return source.slice(0, start) + replacement + source.slice(end);
}

/** Fit UV + oriented hemisphere coordinates. Four linear and ten unique
 * quadratic coefficients; unsupported curvature falls back to the 4D slope. */
export function directionalDerivativeShader(source: string, words: number) {
  const f = sparseRecordFields(words),
    features = 4 + (f.hessians ? 10 : 0);
  const pairs = Array.from({ length: 4 }, (_, i) =>
    Array.from({ length: 4 - i }, (_, k) => [i, i + k])
  ).flat();
  const coeff = (i: number, j: number) =>
    4 +
    pairs.findIndex(([a, b]) => a === Math.min(i, j) && b === Math.max(i, j));
  const get = (sample: string, i: number) =>
    `${sample}.${directionalGradientField(i)}`;
  const h = (sample: string, i: number, j: number) =>
    `${sample}.${directionalHessianField(i, j)}`;
  const taylor =
    'gaussian' in f && f.gaussian
      ? `fn directionalTaylor(sample:HistorySample,query:HistorySample)->vec3f{
    return patchConditional(sample,patchUV(query.position,sample.faceIdx,sample.objectIdx),query.direction,false);
  }`
      : `fn directionalTaylor(sample:HistorySample,query:HistorySample)->vec3f{
    ${f.physical ? 'if !directionalCompatible(sample,query){return sample.contribution;}' : ''}let chart=radianceGradientChart(sample.faceIdx,sample.objectIdx);if !chart.valid{return sample.contribution;}
    let delta=vec4f(radianceGradientUV(chart,query.position-sample.position),directionalCoordinates(query)-directionalCoordinates(sample));
    var value=sample.contribution;
    ${f.gradients ? Array.from({ length: 4 }, (_, i) => `value+=${get('sample', i)}*delta[${i}];`).join('') : ''}
    ${f.hessians ? Array.from({ length: 4 }, (_, i) => Array.from({ length: 4 }, (_, j) => `value+=.5*${h('sample', i, j)}*delta[${i}]*delta[${j}];`).join('')).join('') : ''}
    return select(sample.contribution,value,all(abs(value)<vec3f(3.402823e38))&&all(value>=vec3f(0)));
  }`;
  source = replaceShaderFunction(
    source,
    'radianceGradientSampleAt',
    `fn radianceGradientSampleAt(sample:HistorySample,queryPosition:vec3f)->vec3f{var query=sample;query.position=queryPosition;return directionalTaylor(sample,query);}`
  );
  source = replaceShaderFunction(
    source,
    'radianceGradientPointAt',
    `fn radianceGradientPointAt(slot:u32,value:vec3f,position:vec3f,queryPosition:vec3f,face:u32,object:u32)->vec3f{
    let point=slot&0x7fffffffu;if point>=pointPool.capacity{return value;}var raw:array<u32,${words}>;for(var k=0u;k<${words}u;k++){raw[k]=pointPoolLoad(point*${words}u+k);}
    let sample=auxSparseDecode(raw);var query=sample;query.position=queryPosition;return directionalTaylor(sample,query);
  }`
  );
  if (f.derivatives) {
    source = replaceShaderFunction(
      source,
      'cacheFitRadianceGradients',
      `fn cacheFitRadianceGradients(@builtin(global_invocation_id) id:vec3u){
      let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS{return;}
      let n=cacheCount(cell);let info=cacheInfo(cell);let size=cacheLayerSize(info.x,info.w);let points=cacheCurrentCellPoints(cell);
      for(var k=0u;k<n;k++){
        let handle=cacheCurrentCellPoint(points,k);if handle==0u||!pointPoolReferenced(handle-1u)||pointPoolReconstructed(handle-1u){continue;}
        let base=(handle-1u)*${words}u;var raw:array<u32,${words}>;for(var w=0u;w<${words}u;w++){raw[w]=pointPoolLoad(base+w);}let sample=auxSparseDecode(raw);
        if sample.birth==0u||sample.birth>=frame.counter||sample.directionUpdates==0u{continue;}
        if ((frame.counter-sample.birth+handle)&15u)!=0u{continue;}
        let chart=radianceGradientChart(sample.faceIdx,sample.objectIdx);if !chart.valid{continue;}
        let radius=radianceGradientRadiusSquared(cell,sample.position,sample.faceIdx,sample.objectIdx);
        let scale=vec4f(sqrt(max(radius,1e-12))*max(vec2f(length(chart.u),length(chart.v)),vec2f(1e-12)),1.,1.);
        var fit:DirectionalFit;let angular=directionalCoordinates(sample);
        for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
          let xy=vec2i(info.yz)+vec2i(x,y);if any(xy<vec2i(0))||any(xy>=vec2i(size)){continue;}
          let neighbor=cacheCell(info.x,vec2u(xy),info.w);let count=cacheCount(neighbor);let candidates=cacheCurrentCellPoints(neighbor);
          for(var j=0u;j<count;j++){
            let other=cacheCurrentCellPoint(candidates,j);if other==0u||other==handle||!pointPoolReferenced(other-1u)||pointPoolReconstructed(other-1u){continue;}
            for(var w=0u;w<${words}u;w++){raw[w]=pointPoolLoad((other-1u)*${words}u+w);}let donor=auxSparseDecode(raw);
            if donor.faceIdx!=sample.faceIdx||donor.objectIdx!=sample.objectIdx||donor.frontFace!=sample.frontFace||donor.directionUpdates==0u${f.physical ? '||!directionalCompatible(sample,donor)' : ''}{continue;}
            let spatial=donor.position-sample.position;let distance=dot(spatial,spatial);let direction=directionalCoordinates(donor)-angular;
            if distance>=radius||dot(direction,direction)>1.||!all(abs(donor.contribution)<vec3f(3.402823e38)){continue;}
            let delta=vec4f(radianceGradientUV(chart,spatial),direction)/scale;
            if dot(delta,delta)<1e-20{continue;}
            let weight=(1.-distance/radius)/(1.+dot(direction,direction));directionalFitAdd(&fit,delta,donor.contribution-sample.contribution,weight*weight);
          }
        }}
        var result=directionalFitSolve(fit,${f.hessians ? features : 4}u);
        ${f.hessians ? 'if !result.valid{result=directionalFitSolve(fit,4u);}' : ''}
        ${f.gradients ? Array.from({ length: 4 }, (_, i) => `let g${i}=bitcast<vec3u>(result.coefficients[${i}]/scale[${i}]);for(var c=0u;c<3u;c++){pointPoolStore(base+${f.gradient + i * 3}u+c,g${i}[c]);}`).join('') : ''}
        ${
          f.hessians
            ? directionalHessianStoragePairs
                .map(([i, j], k) => {
                  const at = f.hessian + k * 3;
                  return `let h${i}${j}=bitcast<vec3u>(result.coefficients[${coeff(i, j)}]/(scale[${i}]*scale[${j}]));for(var c=0u;c<3u;c++){pointPoolStore(base+${at}u+c,h${i}${j}[c]);}`;
                })
                .join('')
            : ''
        }
      }
    }`
    );
  }
  if (f.physical) {
    source = source.replace(
      'fn radianceGradientLookup(point:HistorySample)->RadianceGradientLookup{',
      'fn radianceGradientLookup(input:HistorySample)->RadianceGradientLookup{let point=directionalInitialize(input);'
    );
    source = source.replace(
      'if pointPoolLoad(at+7u)!=identity||pointPoolLoad(at+3u)!=point.faceIdx||pointPoolLoad(at+8u)==0u{continue;}',
      `if pointPoolLoad(at+7u)!=identity||pointPoolLoad(at+3u)!=point.faceIdx||pointPoolLoad(at+8u)==0u{continue;}
    if pointPoolLoad(at+${f.direction + 7}u)==0u{continue;}var other=point;other.direction=bitcast<vec3f>(vec3u(pointPoolLoad(at+${f.direction}u),pointPoolLoad(at+${f.direction + 1}u),pointPoolLoad(at+${f.direction + 2}u)));if !directionalCompatible(point,other){continue;}`
    );
  }
  source = source.replace(
    'return RadianceGradientLookup(true,radianceGradientPointAt(handle-1u,value,position,point.position,point.faceIdx,point.objectIdx));',
    `
    var raw:array<u32,${words}>;for(var w=0u;w<${words}u;w++){raw[w]=pointPoolLoad(at+w);}let sample=auxSparseDecode(raw);var query=sample;query.position=point.position;
    if point.directionPDF!=0.{query.direction=point.direction;}
    ${f.physical ? 'query.directionOutgoing=point.directionOutgoing;query.directionTransport=point.directionTransport;query.directionPDF=point.directionPDF;query.directionDirect=point.directionDirect;' : ''}
    query.contribution=directionalTaylor(sample,query);${'gaussian' in f && f.gaussian ? 'query.directionTransport=point.patchGain*query.contribution;query.directionUpdates=0u;' : ''}return RadianceGradientLookup(true,directionalPresented(query));`
  );
  return (
    source +
    taylor +
    `
  struct DirectionalFit{matrix:array<f32,${features * features}>,rhs:array<vec3f,${features}>,count:u32}
  struct DirectionalFitResult{coefficients:array<vec3f,${features}>,valid:bool}
  fn directionalFitAdd(fit:ptr<function,DirectionalFit>,delta:vec4f,value:vec3f,weight:f32){
    let features=array<f32,${features}>(${Array.from(
      { length: 4 },
      (_, i) => `delta[${i}]`
    )
      .concat(
        f.hessians
          ? pairs.map(
              ([i, j]) => `${i === j ? '.5*' : ''}delta[${i}]*delta[${j}]`
            )
          : []
      )
      .join(',')});
    for(var i=0u;i<${features}u;i++){(*fit).rhs[i]+=weight*features[i]*value;for(var j=0u;j<${features}u;j++){(*fit).matrix[i*${features}u+j]+=weight*features[i]*features[j];}}(*fit).count++;
  }
  fn directionalFitSolve(fit:DirectionalFit,n:u32)->DirectionalFitResult{
    var result:DirectionalFitResult;if fit.count<n{return result;}
    var a=fit.matrix;var rhs=fit.rhs;var scale:array<f32,${features}>;
    for(var i=0u;i<n;i++){let diagonal=a[i*${features}u+i];if !(diagonal>1e-12){return result;}scale[i]=inverseSqrt(diagonal);}
    for(var i=0u;i<n;i++){rhs[i]*=scale[i];for(var j=0u;j<n;j++){a[i*${features}u+j]*=scale[i]*scale[j];}a[i*${features}u+i]+=1e-6;}
    for(var c=0u;c<n;c++){
      var pivot=c;var largest=abs(a[c*${features}u+c]);for(var row=c+1u;row<n;row++){let v=abs(a[row*${features}u+c]);if v>largest{largest=v;pivot=row;}}
      if !(largest>1e-4)||!(largest<3.402823e38){return result;}
      if pivot!=c{for(var j=c;j<n;j++){let v=a[c*${features}u+j];a[c*${features}u+j]=a[pivot*${features}u+j];a[pivot*${features}u+j]=v;}let v=rhs[c];rhs[c]=rhs[pivot];rhs[pivot]=v;}
      for(var row=c+1u;row<n;row++){let factor=a[row*${features}u+c]/a[c*${features}u+c];for(var j=c;j<n;j++){a[row*${features}u+j]-=factor*a[c*${features}u+j];}rhs[row]-=factor*rhs[c];}
    }
    var row=n;loop{if row==0u{break;}row--;var value=rhs[row];for(var j=row+1u;j<n;j++){value-=a[row*${features}u+j]*result.coefficients[j];}result.coefficients[row]=value/a[row*${features}u+row];if !all(abs(result.coefficients[row])<vec3f(3.402823e38)){var empty:DirectionalFitResult;return empty;}}
    for(var i=0u;i<n;i++){result.coefficients[i]*=scale[i];}result.valid=true;return result;
  }`
  );
}
