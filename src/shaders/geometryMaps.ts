import { RASTER_CHUNK_TRIANGLES } from '../rasterChunks';
import structs from './structs';
import { textureSamplingModule } from './materials';
import { viewBasisWGSL } from '../cacheViews';
import { rasterVisibilityWGSL } from '../visibility/rasterShader';

export const peelLimitWGSL = (packed: boolean) => /*wgsl*/ `
        fn span(p:vec3f,n:vec3f)->f32{
          let z=max(p.z,config.bounds.z);let m=vec3f(z*n.xy,dot(n,vec3f(p.xy/z,1))*(config.map.x+z)*config.map.y);
          if raster.plane<2u{return (abs(m.x)*2.0*config.bounds.x/f32(config.dims.x)+abs(m.z)/f32(config.dims.z))/(2.0*max(abs(m.y),1e-12));}
          return (abs(m.y)*2.0*config.bounds.y/f32(config.dims.y)+abs(m.z)/f32(config.dims.z))/(2.0*max(abs(m.x),1e-12));
        }
        // Minimum depth required to separate the next surface at this pixel.
        fn peelLimit(pixel:vec2f,depth:f32,normal:vec3f)->f32{
            if raster.plane==4u{return depth+max(0.00001,abs(depth)*4.7683716e-7);}
            let sign=select(-1.0,1.0,raster.plane%2u==0u);
            let localNormal=(cameraInverse*vec4f(normal,0)).xyz;let n=${packed ? 'cacheViewPoint(vec3f(localNormal.xy,-localNormal.z),config.pad.x)' : 'vec3f(localNormal.xy,-localNormal.z)'};
            let uv=vec2f((2.0*pixel.x/f32(config.planes[raster.plane].x)-1.0)*select(config.bounds.y,config.bounds.x,raster.plane<2u),pixel.y/f32(config.dims.z));
            let z=(config.map.x+config.bounds.z)*exp(uv.y*config.map.y)-config.map.x;
            let anchor=select(vec3f(sign*depth*z,uv.x*z,z),vec3f(uv.x*z,sign*depth*z,z),raster.plane<2u);
            return depth+max(2.0*span(anchor,n),config.map.z/z);
        }
`;

/** Two-sided geometric peels: reversed-Z perspective primary and log-depth auxiliary. */
export const geometryMapShader = (
  textureCount: number,
  packed = false,
  localModels = false,
  chunks = false,
  extension?: {
    declarations: string;
    accepted: string;
    rowOffset?: string;
    chunkToken?: boolean;
    order?: boolean;
    orderedBinding?: boolean;
    materialClass?: number;
    direct?: boolean;
    acceptDepth?: string;
    markedDraw?: 'chunks' | 'triangles';
    output?: string;
    result?: string;
  }
) => {
  let code = /*wgsl*/ `
        ${localModels ? 'enable subgroups;' : ''}
        ${structs}
        struct Config{bounds:vec4f,map:vec4f,dims:vec4u,pad:vec4u,planes:array<vec4u,4>${packed ? ',domain:vec4f' : ''}}
        struct PassConfig{plane:u32,layer:u32,origin:vec2u}
        @group(0) @binding(0) var<storage,read> faces:array<Face>;
        @group(0) @binding(1) var<storage,read> models:array<Model>;
        @group(0) @binding(2) var<storage,read> uvs:array<vec2f>;
        @group(0) @binding(3) var<storage,read> materials:array<Material>;
        @group(0) @binding(4) var<uniform> config:Config;
        @group(0) @binding(5) var<uniform> cameraInverse:mat4x4f;
        @group(0) @binding(7) var materialSampler:sampler;
        @group(0) @binding(8) var<uniform> raster:PassConfig;
        ${Array.from({ length: textureCount }, (_, i) => `@group(0) @binding(${9 + i}) var materialTextures${i || ''}:texture_2d_array<f32>;`).join('\n')}
        ${
          chunks
            ? `struct RasterChunk{lo:vec3f,first:u32,hi:vec3f,count:u32}
        @group(0) @binding(${9 + textureCount})var<storage,read> rasterChunks:array<RasterChunk>;
        @group(0) @binding(${10 + textureCount})var<storage,read> rasterInstances:array<vec2u>;
        @group(0) @binding(${11 + textureCount})var<storage,read> rasterCandidates:array<u32>;`
            : ''
        }
        ${textureCount ? textureSamplingModule(textureCount) : ''}
        struct Vertex { @builtin(position) clip:vec4f,@location(0) world:vec3f,@location(1) uv:vec2f,@location(2) @interpolate(flat) face:u32,@location(3) @interpolate(flat) object:u32 ${extension?.chunkToken ? ',@location(5) @interpolate(flat) token:u32' : ''}${localModels ? ',@location(4) bary:vec3f' : ''} }
        ${localModels ? rasterVisibilityWGSL : ''}
        ${packed ? viewBasisWGSL : ''}
        fn local(p:vec3f)->vec3f{let q=(cameraInverse*vec4f(p,1)).xyz;return ${packed ? 'cacheViewPoint(vec3f(q.xy,-q.z),config.pad.x)' : 'vec3f(q.xy,-q.z)'};}
        fn logDepth(z:f32)->f32{return log((config.map.x+z)/(config.map.x+config.bounds.z))/config.map.y;}
        ${peelLimitWGSL(packed)}
        @vertex fn vertex(@builtin(vertex_index) i:u32,@builtin(instance_index) instance:u32)->Vertex {
          ${
            chunks
              ? `${
                  extension?.markedDraw
                    ? `var token=0u;
          if instance>=0x80000000u{token=(instance-0x80000000u)*${RASTER_CHUNK_TRIANGLES}u+i/3u;}
          else{token=${extension.markedDraw === 'triangles' ? 'rasterCandidates[instance+i/3u]' : `rasterCandidates[instance]*${RASTER_CHUNK_TRIANGLES}u+i/3u`};}
          let chunkId=token/${RASTER_CHUNK_TRIANGLES}u;let offset=token%${RASTER_CHUNK_TRIANGLES}u;`
                    : `let chunkId=${extension?.direct ? 'instance' : 'rasterCandidates[instance]'};let offset=i/3u;${extension?.chunkToken ? `let token=chunkId*${RASTER_CHUNK_TRIANGLES}u+offset;` : ''}`
                }
          let pair=rasterInstances[chunkId];let chunk=rasterChunks[pair.x];let object=pair.y;
          if offset>=chunk.count{var empty:Vertex;empty.clip=vec4f(2,2,2,1);return empty;}
          let face=chunk.first+offset;`
              : 'let object=instance;let face=models[object].faces.offset+i/3u;'
          }let f=faces[face];let k=i%3u;
          ${localModels ? 'let bary=vec3f(f32(k==0u),f32(k==1u),f32(k==2u));' : ''}
          let point=f.p0+select(vec3f(0),select(f.e1,f.e2,k==2u),k!=0u);
          let world=(models[object].world*vec4f(point,1)).xyz;let p=local(world);let z=max(p.z,config.bounds.z);
          if raster.plane==4u{
            let clipDepth=config.bounds.z*(config.bounds.w-p.z)/(config.bounds.w-config.bounds.z);
            return Vertex(vec4f(p.x/config.bounds.x,-p.y/config.bounds.y,clipDepth,p.z),world,uvs[f.points[k].texture],face,object${extension?.chunkToken ? `,token` : ''}${localModels ? ',bary' : ''});
          }
          let sign=select(-1.0,1.0,raster.plane%2u==0u);let horizontal=select(p.y/config.bounds.y,p.x/config.bounds.x,raster.plane<2u);
          let depth=sign*select(p.x/config.bounds.x,p.y/config.bounds.y,raster.plane<2u);
          return Vertex(vec4f(horizontal,(1.0-2.0*logDepth(z))*z,${packed ? 'z-depth' : 'depth'},z),world,uvs[f.points[k].texture],face,object${extension?.chunkToken ? `,token` : ''}${localModels ? ',bary' : ''});
        }
        ${extension?.orderedBinding ? `@group(0)@binding(${12 + textureCount})var<storage,read> faceOrder:array<u32>;` : ''}
        ${extension?.declarations ?? ''}
        struct Fragment{${extension?.output ?? (packed ? '@location(0) packed:vec4u' : '@location(0) geometry:vec4f,@location(1) identity:vec2u')}${localModels ? Array.from({ length: 4 }, (_, i) => `,@location(${i + (packed && !extension?.output ? 1 : 2)}) local${i}:vec4f`).join('') : ''}}
        @fragment fn fragment(v:Vertex)->Fragment {
          ${localModels ? 'var valid=true;' : ''}
          let pixel=v.clip.xy-vec2f(raster.origin)${extension?.rowOffset ? '-vec2f(0.,f32(' + extension.rowOffset + '))' : ''};
          let p=local(v.world);if p.z<config.bounds.z||p.z>config.bounds.w||any(abs(p.xy/p.z)>config.bounds.xy){discard;}
          ${packed ? 'let base=(cameraInverse*vec4f(v.world,1)).xyz;if cacheViewOwner(vec3f(base.xy,-base.z),config.domain.xy)!=config.pad.x{discard;}' : ''}
          let sign=select(-1.0,1.0,raster.plane%2u==0u);var depth=p.z;
          if raster.plane!=4u{depth=sign*select(p.x,p.y,raster.plane<2u)/p.z;if depth<0.0{discard;}}
          let face=faces[v.face];let material=materials[face.materialIdx];
          if material.alphaCutoff>=0.0&&material.opacity${textureCount ? '*materialTexture(material,0u,v.uv).a' : ''}<material.alphaCutoff{discard;}
          let m=models[v.object].inverseWorld;let normal=normalize(transpose(mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz))*face.plane.xyz);
          ${extension?.acceptDepth ?? ''}
          // VR_COMMIT
          ${
            packed
              ? `var limit=0u;
          if raster.layer+1u<config.dims.w{limit=bitcast<u32>(peelLimit(pixel,depth,normal));}`
              : ''
          }
          // EXPERIMENT_COMMIT
          return ${extension?.result ?? (packed ? 'Fragment(vec4u(bitcast<u32>(depth),v.face,v.object,limit)' : 'Fragment(vec4f(normal,depth),vec2u(v.face,v.object)')}${localModels ? ',quad.a,quad.b,quad.plane,quad.center' : ''});
        }
      `;
  if (extension?.order)
    code = code.replace(
      'let face=chunk.first+offset;',
      'let face=faceOrder[chunk.first+offset];'
    );
  if (extension?.materialClass === 0 || extension?.materialClass === 1) {
    code = code
      .replace('@location(1) uv:vec2f,', '')
      .replaceAll('uvs[f.points[k].texture],', '')
      .replace(
        /if material\.alphaCutoff>=0\.0&&material\.opacity.*?\{discard;\}/,
        extension.materialClass === 1
          ? 'if material.opacity<material.alphaCutoff{discard;}'
          : ''
      );
    if (!localModels && extension.materialClass === 0)
      code = code.replace('let material=materials[face.materialIdx];', '');
  }
  if (localModels)
    code = code.replaceAll('discard;', 'valid=false;').replace(
      '// VR_COMMIT',
      `
 let transform=models[v.object].world;
 let va=(transform*vec4f(face.p0,1)).xyz;let vb=(transform*vec4f(face.p0+face.e1,1)).xyz;let vc=(transform*vec4f(face.p0+face.e2,1)).xyz;
 let quad=vrBuild(v.world,normal,v.bary,mat3x3f(va,vb,vc),valid,material.alphaCutoff>=0.);
 if !valid{discard;}
 `
    );
  return code.replace('// EXPERIMENT_COMMIT', extension?.accepted ?? '');
};

export const primaryRasterSurfaceWGSL = /*wgsl*/ `
  struct LayerMapConfig{bounds:vec4f,map:vec4f,dims:vec4u,pad:vec4u,planes:array<vec4u,4>}
  struct RasterSurface{position:vec3f,normal:vec3f,face:u32,object:u32}
  fn primaryRasterSurface(pixel:vec2u,depth:u32)->RasterSurface{
    let g=readPrimaryGeometryMaps(vec2i(pixel),depth);
    let id=readPrimaryIdentityMaps(vec2i(pixel),depth);
    let uv=((vec2f(pixel)+.5)/vec2f(layerMapConfig.dims.xy)*2.-1.)*layerMapConfig.bounds.xy;
    if id.y==0xffffffffu{return RasterSurface(normalize((viewMatrix*vec4f(uv,-1,0)).xyz),vec3f(0),depth,0xffffffffu);}
    let position=(viewMatrix*vec4f(uv*g.w,-g.w,1)).xyz;
    return RasterSurface(position,g.xyz,id.x,id.y);
  }
`;
