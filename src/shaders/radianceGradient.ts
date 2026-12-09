import { sparseRecordFields } from '../sparseHistory';
import { directionalDerivativeShader } from './directionalDerivatives';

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
    let x=a.x*1.00001;let y=a.z*1.00001;let d=x*y-a.y*a.y;
    result.u=(y*fit.u-a.y*fit.v)/(d*scale.x);
    result.v=(x*fit.v-a.y*fit.u)/(d*scale.y);
    result.valid=all(abs(result.u)<vec3f(3.402823e38))&&all(abs(result.v)<vec3f(3.402823e38));
    if !result.valid{result.u=vec3f(0);result.v=vec3f(0);}return result;
  }
  fn radianceGradientTaylor(value:vec3f,u:vec3f,v:vec3f,uv:vec2f)->vec3f{
    let result=value+u*uv.x+v*uv.y;
    return select(value,result,all(abs(result)<vec3f(3.402823e38))&&(any(value<vec3f(0))||all(result>=vec3f(0))));
  }
`;

/** The intercept is the stored sample's RGB. Linear nuisance coefficients keep
 * slope from being mistaken for curvature when only the Hessian is retained. */
export const radianceHessianMathWGSL = /*wgsl*/ `
  struct RadianceHessianFit{matrix:array<f32,25>,rhs:array<vec3f,5>,count:u32}
  struct RadianceHessian{u:vec3f,v:vec3f,uu:vec3f,uv:vec3f,vv:vec3f,valid:bool}
  fn radianceHessianAdd(fit:ptr<function,RadianceHessianFit>,uv:vec2f,value:vec3f,weight:f32){
    let features=array<f32,5>(uv.x,uv.y,.5*uv.x*uv.x,uv.x*uv.y,.5*uv.y*uv.y);
    for(var i=0u;i<5u;i++){
      (*fit).rhs[i]+=weight*features[i]*value;
      for(var j=0u;j<5u;j++){(*fit).matrix[i*5u+j]+=weight*features[i]*features[j];}
    }
    (*fit).count++;
  }
  fn radianceHessianSolve(fit:RadianceHessianFit,scale:vec2f)->RadianceHessian{
    var result=RadianceHessian(vec3f(0),vec3f(0),vec3f(0),vec3f(0),vec3f(0),false);
    if fit.count<5u||any(scale<=vec2f(0))||!all(abs(scale)<vec2f(3.402823e38)){return result;}
    var column:array<f32,5>;var a:array<f32,25>;var rhs:array<vec3f,5>;
    // Normalize every polynomial column, including quadratic terms, before
    // rank testing. This avoids UV-unit and neighborhood-size dependent pivots.
    for(var i=0u;i<5u;i++){
      let diagonal=fit.matrix[i*5u+i];if !(diagonal>1e-12)||!(diagonal<3.402823e38){return result;}
      column[i]=inverseSqrt(diagonal);
    }
    for(var i=0u;i<5u;i++){
      rhs[i]=fit.rhs[i]*column[i];if !all(abs(rhs[i])<vec3f(3.402823e38)){return result;}
      for(var j=0u;j<5u;j++){a[i*5u+j]=fit.matrix[i*5u+j]*column[i]*column[j];}
      // A small ridge remains below the rank threshold; unsupported geometry
      // cannot become a supported five-dimensional fit through regularization.
      a[i*5u+i]+=1e-6;
    }
    for(var c=0u;c<5u;c++){
      var pivot=c;var largest=abs(a[c*5u+c]);
      for(var row=c+1u;row<5u;row++){let value=abs(a[row*5u+c]);if value>largest{largest=value;pivot=row;}}
      if !(largest>1e-4)||!(largest<3.402823e38){return result;}
      if pivot!=c{
        for(var j=c;j<5u;j++){let value=a[c*5u+j];a[c*5u+j]=a[pivot*5u+j];a[pivot*5u+j]=value;}
        let value=rhs[c];rhs[c]=rhs[pivot];rhs[pivot]=value;
      }
      let diagonal=a[c*5u+c];
      for(var row=c+1u;row<5u;row++){
        let factor=a[row*5u+c]/diagonal;a[row*5u+c]=0.;
        for(var j=c+1u;j<5u;j++){a[row*5u+j]-=factor*a[c*5u+j];}
        rhs[row]-=factor*rhs[c];
      }
    }
    var coefficients:array<vec3f,5>;var row=5u;
    loop{if row==0u{break;}row--;var value=rhs[row];
      for(var j=row+1u;j<5u;j++){value-=a[row*5u+j]*coefficients[j];}
      coefficients[row]=value/a[row*5u+row];if !all(abs(coefficients[row])<vec3f(3.402823e38)){return result;}
    }
    result.u=coefficients[0]*column[0]/scale.x;result.v=coefficients[1]*column[1]/scale.y;
    result.uu=coefficients[2]*column[2]/(scale.x*scale.x);result.uv=coefficients[3]*column[3]/(scale.x*scale.y);result.vv=coefficients[4]*column[4]/(scale.y*scale.y);
    result.valid=all(abs(result.u)<vec3f(3.402823e38))&&all(abs(result.v)<vec3f(3.402823e38))&&all(abs(result.uu)<vec3f(3.402823e38))&&all(abs(result.uv)<vec3f(3.402823e38))&&all(abs(result.vv)<vec3f(3.402823e38));
    if !result.valid{return RadianceHessian(vec3f(0),vec3f(0),vec3f(0),vec3f(0),vec3f(0),false);}return result;
  }
  fn radianceHessianTaylor(value:vec3f,u:vec3f,v:vec3f,uu:vec3f,uv:vec3f,vu:vec3f,vv:vec3f,delta:vec2f)->vec3f{
    let result=value+u*delta.x+v*delta.y+.5*uu*delta.x*delta.x+.5*(uv+vu)*delta.x*delta.y+.5*vv*delta.y*delta.y;
    return select(value,result,all(abs(result)<vec3f(3.402823e38))&&(any(value<vec3f(0))||all(result>=vec3f(0))));
  }
`;

/** Derivatives belong to canonical points. The fit phase reads immutable RGB
 * and writes only its own derivative words, so neighboring fits never race. */
export function radianceGradientShader(
  words: number,
  shared = true,
  native = false
) {
  const f = sparseRecordFields(words);
  const derivatives = f.gradients || f.hessians;
  const sampleTaylor = f.hessians
    ? `radianceHessianTaylor(sample.contribution,${f.gradients ? 'sample.radianceGradientU,sample.radianceGradientV' : 'vec3f(0),vec3f(0)'},sample.radianceHessianUU,sample.radianceHessianUV,sample.radianceHessianVU,sample.radianceHessianVV,radianceGradientUV(chart,queryPosition-sample.position))`
    : 'radianceGradientTaylor(sample.contribution,sample.radianceGradientU,sample.radianceGradientV,radianceGradientUV(chart,queryPosition-sample.position))';
  const loadVector = (at: number) =>
    `bitcast<vec3f>(vec3u(pointPool.values[base+${at}u],pointPool.values[base+${at + 1}u],pointPool.values[base+${at + 2}u]))`;
  const source = /*wgsl*/ `
  ${radianceGradientMathWGSL}
  ${f.hessians ? radianceHessianMathWGSL : ''}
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
      derivatives
        ? `if sample.objectIdx==MISS_OBJECT{return sample.contribution;}let chart=radianceGradientChart(sample.faceIdx,sample.objectIdx);if !chart.valid{return sample.contribution;}
    return ${sampleTaylor};`
        : 'return sample.contribution;'
    }
  }
  fn radianceGradientPointAt(slot:u32,value:vec3f,position:vec3f,queryPosition:vec3f,face:u32,object:u32)->vec3f{
    ${
      derivatives && shared
        ? `let point=slot&0x7fffffffu;if point>=pointPool.capacity||object==MISS_OBJECT{return value;}let chart=radianceGradientChart(face,object);if !chart.valid{return value;}
    let base=point*${words}u;
    let u=${f.gradients ? loadVector(f.gradient) : 'vec3f(0)'};let v=${f.gradients ? loadVector(f.gradient + 3) : 'vec3f(0)'};
    ${f.hessians ? `let uu=${loadVector(f.hessian)};let uv=${loadVector(f.hessian + 3)};let vu=${loadVector(f.hessian + 6)};let vv=${loadVector(f.hessian + 9)};return radianceHessianTaylor(value,u,v,uu,uv,vu,vv,radianceGradientUV(chart,queryPosition-position));` : 'return radianceGradientTaylor(value,u,v,radianceGradientUV(chart,queryPosition-position));'}`
        : 'return value;'
    }
  }
  ${
    derivatives && shared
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
      let handle=cacheCurrentCellPoint(range,k);if handle==0u{continue;}let point=handle-1u;if !pointPoolReferenced(point)||pointPoolReconstructed(point){continue;}let base=point*${words}u;
      let birth=pointPool.values[base+8u];if birth==0u||birth>frame.counter{continue;}
      ${
        f.gi
          ? `// A noisy first observation is not a reliable polynomial intercept.
      if pointPool.values[base+${f.state}u]<4u{continue;}`
          : ''
      }
      if birth!=frame.counter${f.gi ? `&&!(pointPool.values[base+${f.state + 1}u]==frame.counter&&pointPool.values[base+${f.state}u]>=4u)` : '&&((frame.counter-birth+point)&15u)!=0u'}{continue;}
      let identity=pointPool.values[base+7u];if identity==MISS_OBJECT{continue;}let object=identity&0x7fffffffu;let face=pointPool.values[base+3u];
      let position=bitcast<vec3f>(vec3u(pointPool.values[base],pointPool.values[base+1u],pointPool.values[base+2u]));
      let value=bitcast<vec3f>(vec3u(pointPool.values[base+4u],pointPool.values[base+5u],pointPool.values[base+6u]));
      let chart=radianceGradientChart(face,object);let radius=radianceGradientRadiusSquared(cell,position,face,object);
      let scale=sqrt(max(radius,1e-12))*max(vec2f(length(chart.u),length(chart.v)),vec2f(1e-12));${f.gradients ? 'var fit:RadianceGradientFit;' : ''}${f.hessians ? 'var quadratic:RadianceHessianFit;' : ''}
      if chart.valid&&radius>0.&&all(abs(value)<vec3f(3.402823e38)){
        for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
          let xy=vec2i(info.yz)+vec2i(x,y);if any(xy<vec2i(0))||any(xy>=vec2i(size)){continue;}
          let neighbor=cacheCell(info.x,vec2u(xy),info.w);let n=cacheCount(neighbor);let candidates=cacheCurrentCellPoints(neighbor);
          for(var j=0u;j<n;j++){
            let other=cacheCurrentCellPoint(candidates,j);if other==0u||other==handle||!pointPoolReferenced(other-1u)||pointPoolReconstructed(other-1u){continue;}let at=(other-1u)*${words}u;
            if pointPool.values[at+7u]!=identity||pointPool.values[at+3u]!=face||pointPool.values[at+8u]==0u||pointPool.values[at+8u]>frame.counter{continue;}
            ${f.gi ? `if pointPool.values[at+${f.state + 1}u]==0u||pointPool.values[at+${f.state}u]<4u{continue;}` : ''}
            let delta=bitcast<vec3f>(vec3u(pointPool.values[at],pointPool.values[at+1u],pointPool.values[at+2u]))-position;let distance=dot(delta,delta);
            if !(distance>1e-20&&distance<radius){continue;}
            let radiance=bitcast<vec3f>(vec3u(pointPool.values[at+4u],pointPool.values[at+5u],pointPool.values[at+6u]));if !all(abs(radiance)<vec3f(3.402823e38)){continue;}
            let weight=1.-distance/radius;let uv=radianceGradientUV(chart,delta)/scale;let difference=radiance-value;
            ${f.gradients ? 'radianceGradientAdd(&fit,uv,difference,weight*weight);' : ''}${f.hessians ? 'radianceHessianAdd(&quadratic,uv,difference,weight*weight);' : ''}
          }
        }}
      }
      ${f.gradients ? 'var gradient=radianceGradientSolve(fit,scale);' : ''}${f.hessians ? `let hessian=radianceHessianSolve(quadratic,scale);${f.gradients ? 'if hessian.valid{gradient.u=hessian.u;gradient.v=hessian.v;}' : ''}` : ''}
      ${
        f.gradients
          ? `let u=bitcast<vec3u>(gradient.u);let v=bitcast<vec3u>(gradient.v);
      pointPool.values[base+${f.gradient}u]=u.x;pointPool.values[base+${f.gradient + 1}u]=u.y;pointPool.values[base+${f.gradient + 2}u]=u.z;
      pointPool.values[base+${f.gradient + 3}u]=v.x;pointPool.values[base+${f.gradient + 4}u]=v.y;pointPool.values[base+${f.gradient + 5}u]=v.z;`
          : ''
      }
      ${
        f.hessians
          ? `let uu=bitcast<vec3u>(hessian.uu);let uv=bitcast<vec3u>(hessian.uv);let vv=bitcast<vec3u>(hessian.vv);
      pointPool.values[base+${f.hessian}u]=uu.x;pointPool.values[base+${f.hessian + 1}u]=uu.y;pointPool.values[base+${f.hessian + 2}u]=uu.z;
      pointPool.values[base+${f.hessian + 3}u]=uv.x;pointPool.values[base+${f.hessian + 4}u]=uv.y;pointPool.values[base+${f.hessian + 5}u]=uv.z;
      pointPool.values[base+${f.hessian + 6}u]=uv.x;pointPool.values[base+${f.hessian + 7}u]=uv.y;pointPool.values[base+${f.hessian + 8}u]=uv.z;
      pointPool.values[base+${f.hessian + 9}u]=vv.x;pointPool.values[base+${f.hessian + 10}u]=vv.y;pointPool.values[base+${f.hessian + 11}u]=vv.z;`
          : ''
      }
    }
  }
  `
      : ''
  }
  struct RadianceGradientLookup{found:bool,radiance:vec3f}
  // Display reconstruction needs one compatible estimate, not the globally
  // nearest point. Try the owning cell first and leave as soon as it succeeds.
  // The primary plane expands with sparse a-trous stencils at strides 1, 2, 4.
  // Auxiliary planes retain their local overlap search and all distance limits.
  fn radianceGradientLookup(point:HistorySample)->RadianceGradientLookup{
    var result=RadianceGradientLookup(false,vec3f(0));
    ${
      shared
        ? `if point.objectIdx==MISS_OBJECT||!cacheInDomain(point){return result;}
    let radius=max(1e-5,8.*max(rescueConfig.bounds.x/f32(viewport.x),rescueConfig.bounds.y/f32(viewport.y))*distance(point.position,viewMatrix[3].xyz));
    let radiusSquared=radius*radius;let identity=point.objectIdx|(point.frontFace<<31u);
    ${native ? 'let camera=rescueLocal(point.position);' : ''}
    let neighbors=array<vec2i,9>(vec2i(0),vec2i(-1,0),vec2i(1,0),vec2i(0,-1),vec2i(0,1),vec2i(-1,-1),vec2i(1,-1),vec2i(-1,1),vec2i(1,1));
    for(var plane=0u;plane<rescueConfig.pad.w;plane++){
      ${
        native
          ? `let config=cachePlaneConfig(plane,false);let local=cacheViewPoint(camera,cachePlaneKinds[plane].x);let tolerance=cachePlaneDistanceTolerance(local,config);
      if cachePlaneDistanceLowerBound(local,plane,config)>radius+tolerance{continue;}
      let q=cacheCoordinatesLocal(local,plane,config);`
          : 'let q=cacheCoordinates(point,plane,false);'
      }if !(q.z>0.)||!all(abs(q)<vec3f(3.402823e38)){continue;}
      let scales=select(1u,3u,plane==0u);
      for(var scale=0u;scale<scales;scale++){
        let stride=i32(1u<<scale);
        // Check local cells in every layer before widening the search.
        for(var layer=0u;layer<cacheGIPlaneLayers(plane);layer++){
          let size=cacheLayerSize(plane,layer);let mid=vec2i(floor(cacheLayerXY(q.xy,plane,layer)));
          // The center was already tested at stride one; do not revisit it.
          for(var neighbor=u32(scale>0u);neighbor<9u;neighbor++){
            let xy=mid+neighbors[neighbor]*stride;if any(xy<vec2i(0))||any(xy>=vec2i(size)){continue;}
            let cell=cacheCell(plane,vec2u(xy),layer);let n=cacheCount(cell);if n==0u{continue;}
            ${native ? 'if cacheCellDepthDistanceLowerBound(local,cacheKind(plane),cacheDepthInterval(cell))>radius+tolerance{continue;}' : ''}
            let candidates=cacheCurrentCellPoints(cell);
            for(var k=0u;k<n;k++){
              let handle=cacheCurrentCellPoint(candidates,k);if handle==0u||!pointPoolReferenced(handle-1u)||pointPoolReconstructed(handle-1u){continue;}let at=(handle-1u)*${words}u;
              if pointPool.values[at+7u]!=identity||pointPool.values[at+3u]!=point.faceIdx||pointPool.values[at+8u]==0u{continue;}
              ${f.gi ? `if pointPool.values[at+${f.state + 1}u]==0u||pointPool.values[at+${f.state}u]<4u{continue;}` : ''}
              let position=bitcast<vec3f>(vec3u(pointPool.values[at],pointPool.values[at+1u],pointPool.values[at+2u]));let delta=position-point.position;let metric=dot(delta,delta);if !(metric<radiusSquared){continue;}
              let value=bitcast<vec3f>(vec3u(pointPool.values[at+4u],pointPool.values[at+5u],pointPool.values[at+6u]));if !all(abs(value)<vec3f(3.402823e38)){continue;}
              return RadianceGradientLookup(true,radianceGradientPointAt(handle-1u,value,position,point.position,point.faceIdx,point.objectIdx));
            }
          }
        }
      }
    }`
        : ''
    }
    return result;
  }
`;
  return f.directional ? directionalDerivativeShader(source, words) : source;
}
