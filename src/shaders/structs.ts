import { makeShaderDataDefinitions } from 'webgpu-utils';

const structs = /* wgsl */ `
  struct Geometry {
    position: vec3f,
    depth: f32,
    faceIdx: u32,
    objectIdx: u32,
  }

  struct Ray {
    pos: vec3f, // Origin
    dir: vec3f, // Direction (normalized)
  };

  struct BoundRay {
    pos: vec3f, // Origin
    dir: vec3f, // Direction (normalized)
    maxDist: f32,
  };

  struct BoundingVolume {
    min: vec3f,
    // Internal: right child. Leaf: bitwise complement of primitive-list offset.
    rightIdx: i32,
    max: vec3f,
    facesCount: u32,
  }
  
  struct Offset {
    offset: u32,
    count: u32,
  }

  struct Model {
    faces: Offset,
    bvh: Offset,
    world: mat4x4f,
    inverseWorld: mat4x4f,
    vertices: Offset,
    projectedOffset: u32,
    _padding: u32,
  }

  struct FacePoint {
    normal: u32,
    texture: u32,
  }

  struct Face {
    // Cache the ray-intersection origin in the existing 96-byte triangle record.
    p0: vec3f,
    materialIdx: u32,
    e1: vec3f,
    area: f32,
    e2: vec3f,
    plane: vec3f,
    points: array<FacePoint, 3>
  }

  struct Material {
    color: vec3f,
    emission: vec3f,
    metallic: f32,
    roughness: f32,
    opacity: f32,
    alphaCutoff: f32,
    doubleSided: u32,
    normalScale: f32,
    textureLayers: vec4i,
    textureTransforms: array<vec4f,4>,
    textureRotation: vec4f,
    textureWrapping: array<vec2u,4>,
  };
`;

export const defs = makeShaderDataDefinitions(structs);
export default structs;
