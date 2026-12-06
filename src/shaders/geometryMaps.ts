import structs from './structs';
import { textureSamplingModule } from './materials';
import { viewBasisWGSL } from '../cacheViews';

/** Two-sided geometric peels: reversed-Z perspective primary and log-depth auxiliary. */
export const geometryMapShader = (
  textureCount: number,
  packed = false
) => /*wgsl*/ `
        ${structs}
        struct Config{bounds:vec4f,map:vec4f,dims:vec4u,pad:vec4u,planes:array<vec4u,4>${packed ? ',domain:vec4f' : ''}}
        struct PassConfig{plane:u32,layer:u32,pad:vec2u}
        @group(0) @binding(0) var<storage,read> faces:array<Face>;
        @group(0) @binding(1) var<storage,read> models:array<Model>;
        @group(0) @binding(2) var<storage,read> uvs:array<vec2f>;
        @group(0) @binding(3) var<storage,read> materials:array<Material>;
        @group(0) @binding(4) var<uniform> config:Config;
        @group(0) @binding(5) var<uniform> cameraInverse:mat4x4f;
        @group(0) @binding(6) var previousLayer:texture_2d<${packed ? 'u32' : 'f32'}>;
        @group(0) @binding(7) var materialSampler:sampler;
        @group(0) @binding(8) var<uniform> raster:PassConfig;
        ${Array.from({ length: textureCount }, (_, i) => `@group(0) @binding(${9 + i}) var materialTextures${i || ''}:texture_2d_array<f32>;`).join('\n')}
        ${textureSamplingModule(textureCount)}
        struct Vertex { @builtin(position) clip:vec4f,@location(0) world:vec3f,@location(1) uv:vec2f,@location(2) @interpolate(flat) face:u32,@location(3) @interpolate(flat) object:u32 }
        ${packed ? viewBasisWGSL : ''}
        fn local(p:vec3f)->vec3f{let q=(cameraInverse*vec4f(p,1)).xyz;return ${packed ? 'cacheViewPoint(vec3f(q.xy,-q.z),config.pad.x)' : 'vec3f(q.xy,-q.z)'};}
        fn logDepth(z:f32)->f32{return log((config.map.x+z)/(config.map.x+config.bounds.z))/config.map.y;}
        fn span(p:vec3f,n:vec3f)->f32{
          let z=max(p.z,config.bounds.z);let m=vec3f(z*n.xy,dot(n,vec3f(p.xy/z,1))*(config.map.x+z)*config.map.y);
          if raster.plane<2u{return (abs(m.x)*2.0*config.bounds.x/f32(config.dims.x)+abs(m.z)/f32(config.dims.z))/(2.0*max(abs(m.y),1e-12));}
          return (abs(m.y)*2.0*config.bounds.y/f32(config.dims.y)+abs(m.z)/f32(config.dims.z))/(2.0*max(abs(m.x),1e-12));
        }
        @vertex fn vertex(@builtin(vertex_index) i:u32,@builtin(instance_index) object:u32)->Vertex {
          let face=models[object].faces.offset+i/3u;let f=faces[face];let k=i%3u;
          let point=f.p0+select(vec3f(0),select(f.e1,f.e2,k==2u),k!=0u);
          let world=(models[object].world*vec4f(point,1)).xyz;let p=local(world);let z=max(p.z,config.bounds.z);
          if raster.plane==4u{
            let clipDepth=config.bounds.z*(config.bounds.w-p.z)/(config.bounds.w-config.bounds.z);
            return Vertex(vec4f(p.x/config.bounds.x,-p.y/config.bounds.y,clipDepth,p.z),world,uvs[f.points[k].texture],face,object);
          }
          let sign=select(-1.0,1.0,raster.plane%2u==0u);let horizontal=select(p.y/config.bounds.y,p.x/config.bounds.x,raster.plane<2u);
          let depth=sign*select(p.x/config.bounds.x,p.y/config.bounds.y,raster.plane<2u);
          return Vertex(vec4f(horizontal,(1.0-2.0*logDepth(z))*z,depth,z),world,uvs[f.points[k].texture],face,object);
        }
        ${packed ? 'struct Fragment{@location(0) packed:vec4u}' : 'struct Fragment{@location(0) geometry:vec4f,@location(1) identity:vec2u}'}
        @fragment fn fragment(v:Vertex)->Fragment {
          let p=local(v.world);if p.z<config.bounds.z||p.z>config.bounds.w||any(abs(p.xy/p.z)>config.bounds.xy){discard;}
          ${packed ? 'let base=(cameraInverse*vec4f(v.world,1)).xyz;if cacheViewOwner(vec3f(base.xy,-base.z),config.domain.xy)!=config.pad.x{discard;}' : ''}
          let sign=select(-1.0,1.0,raster.plane%2u==0u);var depth=p.z;
          if raster.plane!=4u{depth=sign*select(p.x,p.y,raster.plane<2u)/p.z;if depth<0.0{discard;}}
          let face=faces[v.face];let material=materials[face.materialIdx];
          if material.alphaCutoff>=0.0&&material.opacity*materialTexture(material,0u,v.uv).a<material.alphaCutoff{discard;}
          let m=models[v.object].inverseWorld;let normal=normalize(transpose(mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz))*face.plane.xyz);
          if raster.layer>0u{${packed ? `let stored=textureLoad(previousLayer,vec2i(v.clip.xy),0);if stored.z==0xffffffffu{discard;}let pf=faces[stored.y];let pm=models[stored.z].inverseWorld;let pn=normalize(transpose(mat3x3f(pm[0].xyz,pm[1].xyz,pm[2].xyz))*pf.plane.xyz);let previous=vec4f(pn,bitcast<f32>(stored.x));` : 'let previous=textureLoad(previousLayer,vec2i(v.clip.xy),0);if dot(previous.xyz,previous.xyz)<=0.0{discard;}'}
            if raster.plane==4u{if depth<=previous.w+max(0.00001,abs(previous.w)*4.7683716e-7){discard;}}
            else{
            let localNormal=(cameraInverse*vec4f(previous.xyz,0)).xyz;let n=${packed ? 'cacheViewPoint(vec3f(localNormal.xy,-localNormal.z),config.pad.x)' : 'vec3f(localNormal.xy,-localNormal.z)'};
            let uv=vec2f((2.0*v.clip.x/f32(config.planes[raster.plane].x)-1.0)*select(config.bounds.y,config.bounds.x,raster.plane<2u),(v.clip.y${packed ? '-f32(config.dims.y+raster.plane*config.dims.z)' : ''})/f32(config.dims.z));
            let z=(config.map.x+config.bounds.z)*exp(uv.y*config.map.y)-config.map.x;
            let anchor=select(vec3f(sign*previous.w*z,uv.x*z,z),vec3f(uv.x*z,sign*previous.w*z,z),raster.plane<2u);
            if depth<=previous.w+max(2.0*span(anchor,n),config.map.z/z){discard;}
          }}
          return ${packed ? 'Fragment(vec4u(bitcast<u32>(depth),v.face,v.object,0u))' : 'Fragment(vec4f(normal,depth),vec2u(v.face,v.object))'};
        }
      `;

export const primaryRasterSurfaceWGSL = /*wgsl*/ `
  struct LayerMapConfig{bounds:vec4f,map:vec4f,dims:vec4u,pad:vec4u,planes:array<vec4u,4>}
  struct RasterSurface{position:vec3f,normal:vec3f,face:u32,object:u32}
  fn primaryRasterSurface(pixel:vec2u,depth:u32)->RasterSurface{
    let g=textureLoad(primaryGeometryMaps,vec2i(pixel),i32(depth),0);
    let id=textureLoad(primaryIdentityMaps,vec2i(pixel),i32(depth),0);
    let uv=((vec2f(pixel)+.5)/vec2f(layerMapConfig.dims.xy)*2.-1.)*layerMapConfig.bounds.xy;
    if id.y==0xffffffffu{return RasterSurface(normalize((viewMatrix*vec4f(uv,-1,0)).xyz),vec3f(0),depth,0xffffffffu);}
    let position=(viewMatrix*vec4f(uv*g.w,-g.w,1)).xyz;
    return RasterSurface(position,g.xyz,id.x,id.y);
  }
`;
