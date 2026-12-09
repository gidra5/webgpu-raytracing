import { mat4, vec3, vec4 } from 'gl-matrix';
import type { BoundingVolumeHierarchy } from '../bv';
type Vertex = {
  position: number;
  normal: number;
  texture: number;
};
export type Face = {
  points: [Vertex, Vertex, Vertex];
  plane: vec4;
  e1: vec3;
  e2: vec3;
  materialIdx: number;
  area: number;
  idx: number;
};

export type Model = {
  name: string;
  vertices: vec3[];
  normals: vec3[];
  uvs: vec3[];
  faces: Face[];
  bvh: BoundingVolumeHierarchy;
  /** Shared mesh data; transforms belong to the instance, not its vertices. */
  source?: Model;
  matrix?: mat4;
};
export type TextureData = {
  native?: import('./blockTexture').BlockTextureSource;
  name: string;
  bytes: Uint8Array;
  mimeType: string;
  width?: number;
  height?: number;
};
export type TextureRef = {
  index: number;
  texCoord?: number;
  offset?: number[];
  scale?: number[];
  rotation?: number;
  wrapS?: number;
  wrapT?: number;
};
export type Material = {
  name: string;
  color: vec3;
  emission: vec3;
  metallic?: number;
  roughness?: number;
  transmission?: number;
  ior?: number;
  opacity?: number;
  alphaCutoff?: number;
  doubleSided?: boolean;
  normalScale?: number;
  baseColorTexture?: TextureRef;
  normalTexture?: TextureRef;
  metallicRoughnessTexture?: TextureRef;
  emissiveTexture?: TextureRef;
};
export type PunctualLight = {
  type: 'directional' | 'point' | 'spot';
  color: number[];
  intensity: number;
  position: number[];
  direction: number[];
  range?: number;
  innerCone?: number;
  outerCone?: number;
};
export const createFace = (desc: {
  idx: number;
  materialIdx: number;
  p0: vec3;
  p1: vec3;
  p2: vec3;
  points: [Vertex, Vertex, Vertex];
}): Face => {
  const { points, materialIdx, idx, p0, p1, p2 } = desc;

  const e1 = vec3.sub(vec3.create(), p1, p0);
  const e2 = vec3.sub(vec3.create(), p2, p0);
  const normal = vec3.cross(vec3.create(), e1, e2);
  const area = vec3.length(normal) / 2;
  vec3.normalize(normal, normal);
  const normalD = vec3.dot(p0, normal);

  return {
    points,
    plane: vec4.fromValues(normal[0], normal[1], normal[2], normalD),
    e1,
    e2,
    materialIdx,
    area,
    idx,
  };
};
