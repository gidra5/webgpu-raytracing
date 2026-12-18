import { mat4, quat, vec3 } from 'gl-matrix';
import type { GPUContext, PipelineBuilder } from '../gpu';
import { defs } from './structs';

export function shutterPose(view: mat4) {
  return {
    position: Array.from(mat4.getTranslation(vec3.create(), view)),
    orientation: Array.from(mat4.getRotation(quat.create(), view)),
  };
}

/** Capture the beginning of one interval. Its end uses the ordinary scene
 * bindings. Existing indices, textures and BVH topology are shared. */
export function shutterScene(
  gpu: GPUContext,
  buffers: {
    models: GPUBuffer;
    faces: GPUBuffer;
    bvh: GPUBuffer;
    normals: GPUBuffer;
    materials: GPUBuffer;
  }
) {
  const types = {
    models: 'Model',
    faces: 'Face',
    bvh: 'BoundingVolume',
    normals: 'vec3f',
    materials: 'Material',
  } as const;
  let bytes = 0;
  const layout = (Object.keys(types) as (keyof typeof types)[]).map((name) => {
    const buffer = buffers[name],
      type = types[name],
      stride = type === 'vec3f' ? 16 : defs.structs[type].size;
    const offset = bytes;
    bytes += buffer.size;
    return {
      name,
      bytes: buffer.size,
      offset,
      stride,
      count: buffer.size / stride,
      buffer,
      type,
    };
  });
  const limits = gpu.device.limits;
  if (
    bytes > Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize)
  )
    return;
  const start = gpu.createStorageBuffer(
    bytes,
    'Shutter interval start',
    GPUBufferUsage.COPY_DST
  );
  gpu.tagResource(
    start,
    'geometry',
    layout.map(({ name, bytes, offset, stride, count }) => ({
      name,
      bytes,
      offset,
      stride,
      count,
    }))
  );
  return {
    capture(encoder: GPUCommandEncoder) {
      for (const field of layout)
        encoder.copyBufferToBuffer(
          field.buffer,
          0,
          start,
          field.offset,
          field.bytes
        );
    },
    bindings(x: PipelineBuilder) {
      return (
        'struct IntervalScene{' +
        layout
          .map(
            ({ name, type, count }) =>
              name + ':array<' + type + ',' + count + '>'
          )
          .join(',') +
        '}\n' +
        x.bindVarBuffer(
          'read-only-storage',
          'intervalStart:IntervalScene',
          start
        )
      );
    },
    dispose() {
      start.destroy();
    },
  };
}

// Specialize the shared tracing modules at generation time. The only nested
// indices in these read-only lookups are triangle IDs and normal indices.
export function animatedReads(source: string) {
  return source
    .replace(
      /\b(models|bvh|faces|normals|materials)\[((?:[^\[\]]|\[[^\[\]]*\])*)\]/g,
      (_, array: string, index: string) =>
        'shutter_' + array + '(' + index + ')'
    )
    .replaceAll('bitcast<f32>(bvhFaces[base+3u])', 'shutterArea(base)');
}

export const animatedSceneWGSL = /*wgsl*/ `
 fn shutter_bvh(i:u32)->BoundingVolume{
   var v=bvh[i];let a=intervalStart.bvh[i];
   let extra=select(0.,shutter.timeline.w,i>=SCENE_BVH_ROOT);
   v.min=min(v.min,a.min)-extra;v.max=max(v.max,a.max)+extra;return v;
 }
 fn shutter_faces(i:u32)->Face{
   var v=faces[i];let a=intervalStart.faces[i];
   v.p0=mix(a.p0,v.p0,shutterLocal);v.e1=mix(a.e1,v.e1,shutterLocal);v.e2=mix(a.e2,v.e2,shutterLocal);
   let n=cross(v.e1,v.e2);v.area=.5*length(n);
   v.plane=n/max(2.*v.area,1e-25);
   return v;
 }
 fn shutter_normals(i:u32)->vec3f{
   let n=mix(intervalStart.normals[i],normals[i],shutterLocal);return n/max(length(n),1e-25);
 }
 fn shutter_materials(i:u32)->Material{
   var m=materials[i];let a=intervalStart.materials[i];
   m.color=mix(a.color,m.color,shutterLocal);m.emission=mix(a.emission,m.emission,shutterLocal);
   m.roughness=mix(a.roughness,m.roughness,shutterLocal);
   let dir=mix(a.textureTransforms[0].xyz,m.textureTransforms[0].xyz,shutterLocal);
   if i>=SHUTTER_LIGHT_START{m.textureTransforms[0]=vec4f(dir/max(length(dir),1e-25),0);}
   return m;
 }
 fn shutter_models(i:u32)->Model{
   var m=models[i];
   let startWorld=intervalStart.models[i].world;
   let world=startWorld*(1.-shutterLocal)+m.world*shutterLocal;
   let a=world[0].xyz;let b=world[1].xyz;let c=world[2].xyz;
   let det=dot(a,cross(b,c));
   if abs(det)<1e-20{m.faces.count=0u;return m;}
   let inv=transpose(mat3x3f(cross(b,c),cross(c,a),cross(a,b)))*(1./det);
   m.world=world;
   m.inverseWorld=mat4x4f(vec4f(inv[0],0),vec4f(inv[1],0),vec4f(inv[2],0),vec4f(-(inv*world[3].xyz),1));
   return m;
 }
 // The end-pose selection CDF remains the proposal. Only its conversion
 // to a world area density uses the sampled geometry.
 fn shutterArea(base:u32)->f32{
   let m=shutter_models(bvhFaces[base]);let f=shutter_faces(bvhFaces[base+1u]);
   return .5*length(cross((m.world*vec4f(f.e1,0)).xyz,(m.world*vec4f(f.e2,0)).xyz));
 }
`;
