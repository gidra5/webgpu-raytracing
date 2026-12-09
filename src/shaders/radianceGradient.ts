import { sparseRecordFields } from '../sparseHistory';

/** A centered, conditioned two-dimensional fit, shared by the GPU regression. */
export const radianceGradientMathWGSL = /*wgsl*/ `
  struct RadianceGradientFit{a:vec3f,u:vec3f,v:vec3f,count:u32}
  struct RadianceGradient{u:vec3f,v:vec3f,valid:bool}
  fn radianceGradientAdd(fit:ptr<function,RadianceGradientFit>,uv:vec2f,value:vec3f,weight:f32){
    (*fit).a+=weight*vec3f(uv.x*uv.x,uv.x*uv.y,uv.y*uv.y);
    (*fit).u+=weight*uv.x*value;(*fit).v+=weight*uv.y*value;(*fit).count++;
  }
  fn radianceGradientSolve(fit:RadianceGradientFit,scale:vec2f)->RadianceGradient{
    var result=RadianceGradient(vec3f(0),vec3f(0),false);
    let a=fit.a;let product=a.x*a.z;let determinant=product-a.y*a.y;
    if fit.count<2u||!(product>1e-12)||!(determinant>product*1e-4)||any(scale<=vec2f(0)){return result;}
    // Relative diagonal regularization is independent of the mesh UV units.
    let x=a.x*1.0001;let y=a.z*1.0001;let d=x*y-a.y*a.y;
    result.u=(y*fit.u-a.y*fit.v)/(d*scale.x);
    result.v=(x*fit.v-a.y*fit.u)/(d*scale.y);
    result.valid=all(abs(result.u)<vec3f(3.402823e38))&&all(abs(result.v)<vec3f(3.402823e38));
    if !result.valid{result.u=vec3f(0);result.v=vec3f(0);}return result;
  }
  fn radianceGradientTaylor(value:vec3f,u:vec3f,v:vec3f,uv:vec2f)->vec3f{
    let result=value+u*uv.x+v*uv.y;
    return select(value,result,all(abs(result)<vec3f(3.402823e38)));
  }
`;

/** Gradients belong to canonical points. The fit phase reads immutable RGB and
 * writes only the six derivative words, so neighboring fits never race. */
export function radianceGradientShader(
  words: number,
  shared = true,
  native = false
) {
  const f = sparseRecordFields(words);
  return /*wgsl*/ `
  ${radianceGradientMathWGSL}
  struct RadianceGradientChart{u:vec3f,v:vec3f,valid:bool}
  // Raw, unwrapped mesh UVs are affine within a triangle. A deterministic
  // barycentric chart also covers meshes with missing/collapsed UV attributes.
  fn radianceGradientChart(faceIndex:u32,object:u32)->RadianceGradientChart{
    var result=RadianceGradientChart(vec3f(0),vec3f(0),false);
    let face=faces[faceIndex];let xx=dot(face.e1,face.e1);let xy=dot(face.e1,face.e2);let yy=dot(face.e2,face.e2);
    let determinant=xx*yy-xy*xy;if !(determinant>max(1e-30,xx*yy*1e-8)){return result;}
    let uv0=uvs[face.points[0].texture];var a=uvs[face.points[1].texture]-uv0;var b=uvs[face.points[2].texture]-uv0;
    let uvArea=a.x*b.y-a.y*b.x;
    if !all(abs(a)<vec2f(3.402823e38))||!all(abs(b)<vec2f(3.402823e38))||!(abs(uvArea)>max(1e-20,length(a)*length(b)*1e-6)){a=vec2f(1,0);b=vec2f(0,1);}
    let m=models[object].inverseWorld;let inverse=transpose(mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz));
    let u=inverse*((yy*face.e1-xy*face.e2)/determinant);let v=inverse*((xx*face.e2-xy*face.e1)/determinant);
    result.u=u*a.x+v*b.x;result.v=u*a.y+v*b.y;
    result.valid=all(abs(result.u)<vec3f(3.402823e38))&&all(abs(result.v)<vec3f(3.402823e38));return result;
  }
  fn radianceGradientUV(chart:RadianceGradientChart,delta:vec3f)->vec2f{return vec2f(dot(chart.u,delta),dot(chart.v,delta));}
  fn radianceGradientSampleAt(sample:HistorySample,queryPosition:vec3f)->vec3f{
    ${
      f.gradients
        ? `if sample.objectIdx==MISS_OBJECT{return sample.contribution;}let chart=radianceGradientChart(sample.faceIdx,sample.objectIdx);if !chart.valid{return sample.contribution;}
    return radianceGradientTaylor(sample.contribution,sample.radianceGradientU,sample.radianceGradientV,radianceGradientUV(chart,queryPosition-sample.position));`
        : 'return sample.contribution;'
    }
  }
  fn radianceGradientPointAt(slot:u32,value:vec3f,position:vec3f,queryPosition:vec3f,face:u32,object:u32)->vec3f{
    ${
      f.gradients && shared
        ? `let point=slot&0x7fffffffu;if point>=pointPool.capacity||object==MISS_OBJECT{return value;}let chart=radianceGradientChart(face,object);if !chart.valid{return value;}
    let base=point*${words}u+${f.gradient}u;
    let u=bitcast<vec3f>(vec3u(pointPool.values[base],pointPool.values[base+1u],pointPool.values[base+2u]));
    let v=bitcast<vec3f>(vec3u(pointPool.values[base+3u],pointPool.values[base+4u],pointPool.values[base+5u]));
    return radianceGradientTaylor(value,u,v,radianceGradientUV(chart,queryPosition-position));`
        : 'return value;'
    }
  }
  ${
    f.gradients && shared
      ? `
  // The entire 3x3 ownership neighborhood supplies the fit. Its tangent-plane
  // footprint bounds world distance, capped by the triangle's finite diameter.
  fn radianceGradientRadiusSquared(cell:u32,position:vec3f,faceIndex:u32,object:u32)->f32{
    let info=cacheInfo(cell);${native ? 'let config=cachePlaneConfig(info.x,false);let kind=cacheKind(info.x);let local=cacheLocal(position,info.x,false);' : 'let config=rescueConfig;let kind=info.x;let local=rescueLocal(position);'}
    let normal=worldNormalForGeometry(Geometry(position,1.,faceIndex,object));
    ${native ? 'let n=cacheLocalNormal(normal,info.x);' : 'let q=(viewInvMatrix*vec4f(normal,0)).xyz;let n=vec3f(q.xy,-q.z);'}
    let equation=vec4f(n,dot(n,local));let dims=cacheLayerDims(info.x,info.w,config.dims.xyz);let size=vec2f(cacheLayerSize(info.x,info.w));
    var radius=0.;for(var corner=0u;corner<4u;corner++){
      let uv=clamp(vec2f(info.yz)+.5+vec2f(select(-2.,2.,(corner&1u)!=0u),select(-2.,2.,(corner&2u)!=0u)),vec2f(0),size);
      let point=footprintPoint(kind,uv,equation,config.bounds,config.map.xy,dims);
      if point.w!=0.&&all(abs(point.xyz)<vec3f(3.402823e38)){let delta=point.xyz-local;radius=max(radius,dot(delta,delta));}
    }
    let face=faces[faceIndex];let world=models[object].world;
    let a=(world*vec4f(face.e1,0)).xyz;let b=(world*vec4f(face.e2,0)).xyz;let diameter=max(dot(a,a),max(dot(b,b),dot(a-b,a-b)));
    if !(radius>0.){radius=diameter;}return min(diameter,max(radius*1.5625,1e-12));
  }
  @compute @workgroup_size(64) fn cacheFitRadianceGradients(@builtin(global_invocation_id) id:vec3u){
    let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS{return;}
    let count=cacheCount(cell);if count==0u{return;}let info=cacheInfo(cell);let range=cacheCurrentCellPoints(cell);let size=cacheLayerSize(info.x,info.w);
    for(var k=0u;k<count;k++){
      let handle=cacheCurrentCellPoint(range,k);if handle==0u{continue;}let point=handle-1u;if !pointPoolReferenced(point){continue;}let base=point*${words}u;
      let birth=pointPool.values[base+8u];if birth==0u||birth>frame.counter{continue;}
      if birth!=frame.counter${f.gi ? `&&!(pointPool.values[base+${f.state + 1}u]==frame.counter&&pointPool.values[base+${f.state}u]>=4u)` : '&&((frame.counter-birth+point)&15u)!=0u'}{continue;}
      let identity=pointPool.values[base+7u];if identity==MISS_OBJECT{continue;}let object=identity&0x7fffffffu;let face=pointPool.values[base+3u];
      let position=bitcast<vec3f>(vec3u(pointPool.values[base],pointPool.values[base+1u],pointPool.values[base+2u]));
      let value=bitcast<vec3f>(vec3u(pointPool.values[base+4u],pointPool.values[base+5u],pointPool.values[base+6u]));
      let chart=radianceGradientChart(face,object);let radius=radianceGradientRadiusSquared(cell,position,face,object);
      let scale=sqrt(max(radius,1e-12))*max(vec2f(length(chart.u),length(chart.v)),vec2f(1e-12));var fit:RadianceGradientFit;
      if chart.valid&&radius>0.&&all(abs(value)<vec3f(3.402823e38)){
        for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
          let xy=vec2i(info.yz)+vec2i(x,y);if any(xy<vec2i(0))||any(xy>=vec2i(size)){continue;}
          let neighbor=cacheCell(info.x,vec2u(xy),info.w);let n=cacheCount(neighbor);let candidates=cacheCurrentCellPoints(neighbor);
          for(var j=0u;j<n;j++){
            let other=cacheCurrentCellPoint(candidates,j);if other==0u||other==handle||!pointPoolReferenced(other-1u){continue;}let at=(other-1u)*${words}u;
            if pointPool.values[at+7u]!=identity||pointPool.values[at+3u]!=face||pointPool.values[at+8u]==0u||pointPool.values[at+8u]>frame.counter{continue;}
            ${f.gi ? `if pointPool.values[at+${f.state + 1}u]==0u||pointPool.values[at+${f.state}u]<4u{continue;}` : ''}
            let delta=bitcast<vec3f>(vec3u(pointPool.values[at],pointPool.values[at+1u],pointPool.values[at+2u]))-position;let distance=dot(delta,delta);
            if !(distance>1e-20&&distance<radius){continue;}
            let radiance=bitcast<vec3f>(vec3u(pointPool.values[at+4u],pointPool.values[at+5u],pointPool.values[at+6u]));if !all(abs(radiance)<vec3f(3.402823e38)){continue;}
            let weight=1.-distance/radius;radianceGradientAdd(&fit,radianceGradientUV(chart,delta)/scale,radiance-value,weight*weight);
          }
        }}
      }
      let gradient=radianceGradientSolve(fit,scale);let u=bitcast<vec3u>(gradient.u);let v=bitcast<vec3u>(gradient.v);
      pointPool.values[base+${f.gradient}u]=u.x;pointPool.values[base+${f.gradient + 1}u]=u.y;pointPool.values[base+${f.gradient + 2}u]=u.z;
      pointPool.values[base+${f.gradient + 3}u]=v.x;pointPool.values[base+${f.gradient + 4}u]=v.y;pointPool.values[base+${f.gradient + 5}u]=v.z;
    }
  }
  `
      : ''
  }
  struct RadianceGradientLookup{found:bool,radiance:vec3f}
  fn radianceGradientLookup(point:HistorySample)->RadianceGradientLookup{
    var result=RadianceGradientLookup(false,vec3f(0));
    ${
      f.gradients && shared
        ? `if point.objectIdx==MISS_OBJECT||!cacheInDomain(point){return result;}
    let radius=max(1e-5,8.*max(rescueConfig.bounds.x/f32(viewport.x),rescueConfig.bounds.y/f32(viewport.y))*distance(point.position,viewMatrix[3].xyz));
    var best=radius*radius;var winner=CACHE_NONE;var origin=vec3f(0);let identity=point.objectIdx|(point.frontFace<<31u);
    for(var plane=0u;plane<rescueConfig.pad.w;plane++){
      let q=cacheCoordinates(point,plane,false);if !(q.z>0.)||!all(abs(q)<vec3f(3.402823e38)){continue;}
      for(var layer=0u;layer<cacheGIPlaneLayers(plane);layer++){
        let size=cacheLayerSize(plane,layer);let mid=vec2i(floor(cacheLayerXY(q.xy,plane,layer)));
        for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
          let xy=mid+vec2i(x,y);if any(xy<vec2i(0))||any(xy>=vec2i(size)){continue;}
          let cell=cacheCell(plane,vec2u(xy),layer);let n=cacheCount(cell);let candidates=cacheCurrentCellPoints(cell);
          for(var k=0u;k<n;k++){
            let handle=cacheCurrentCellPoint(candidates,k);if handle==0u||!pointPoolReferenced(handle-1u){continue;}let at=(handle-1u)*${words}u;
            if pointPool.values[at+7u]!=identity||pointPool.values[at+3u]!=point.faceIdx||pointPool.values[at+8u]==0u{continue;}
            ${f.gi ? `if pointPool.values[at+${f.state + 1}u]==0u||pointPool.values[at+${f.state}u]<4u{continue;}` : ''}
            let position=bitcast<vec3f>(vec3u(pointPool.values[at],pointPool.values[at+1u],pointPool.values[at+2u]));let delta=position-point.position;let metric=dot(delta,delta);if !(metric<best){continue;}
            let value=bitcast<vec3f>(vec3u(pointPool.values[at+4u],pointPool.values[at+5u],pointPool.values[at+6u]));if !all(abs(value)<vec3f(3.402823e38)){continue;}
            best=metric;winner=handle-1u;origin=position;result=RadianceGradientLookup(true,value);
          }
        }}
      }
    }
    if result.found{result.radiance=radianceGradientPointAt(winner,result.radiance,origin,point.position,point.faceIdx,point.objectIdx);}`
        : ''
    }
    return result;
  }
`;
}
