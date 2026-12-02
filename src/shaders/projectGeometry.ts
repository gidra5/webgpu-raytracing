export const PROJECT_GEOMETRY_WORKGROUP_SIZE = 64;

export const projectGeometryWGSL = (
  bindings: string,
  instanced = false,
  rowWidth = 0
): string =>
  instanced
    ? /* wgsl */ `
  ${bindings}
  struct ProjectedVertex {position:vec4f,uv:vec2f,material:u32,padding:u32}
  @compute @workgroup_size(${PROJECT_GEOMETRY_WORKGROUP_SIZE})
  fn main(@builtin(global_invocation_id) id:vec3u){
    let vertexIndex=id.x+id.y*${rowWidth}u;if vertexIndex>=projectedCount{return;}
    var low=0u;var high=arrayLength(&models);
    while low<high{let middle=(low+high)/2u;if models[middle].projectedOffset<=vertexIndex{low=middle+1u;}else{high=middle;}}
    let model=models[max(1u,low)-1u];let corner=vertexIndex-model.projectedOffset;
    let face=faces[model.faces.offset+corner/3u];let point=face.points[corner%3u];
    let position=face.p0+select(vec3f(0),face.e1,corner%3u==1u)+select(vec3f(0),face.e2,corner%3u==2u);
    outVertices[vertexIndex]=ProjectedVertex(viewProjMatrix*model.world*vec4f(position,1),uvs[point.texture],face.materialIdx,0u);
  }
`
    : /* wgsl */ `
  ${bindings}
  @compute @workgroup_size(${PROJECT_GEOMETRY_WORKGROUP_SIZE})
  fn main(@builtin(global_invocation_id) id:vec3u){
    if id.x>=arrayLength(&vertices){return;}
    outVertices[id.x]=viewProjMatrix*vec4f(vertices[id.x],1);
  }
`;
