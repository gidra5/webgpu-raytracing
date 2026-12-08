import type { GPUContext } from './gpu';
import structs from './shaders/structs';

export type RasterCullBounds = readonly [number, number, number, number];
export type RasterCullPlane = {
  view: number;
  kind: number;
  bounds: RasterCullBounds;
};
type RasterCullScene = {
  modelsBuffer: GPUBuffer;
  bvhBuffer: GPUBuffer;
  rasterDraws: { object: number; triangles: number }[];
};

let enabled = true;
/** Benchmark switch: set before creating a renderer; ordinary builds cull. */
export function setRasterCullingEnabled(value: boolean) {
  if (import.meta.env.DEV) enabled = value;
}

function localPlanes(bounds: RasterCullBounds, kind: number) {
  const [a, b, near, far] = bounds;
  const planes = [
    [0, 0, 1, -near],
    [0, 0, -1, far],
    [1, 0, a, 0],
    [-1, 0, a, 0],
    [0, 1, b, 0],
    [0, -1, b, 0],
    kind === 0
      ? [0, 0, 0, 1]
      : kind < 3
        ? [0, kind === 1 ? 1 : -1, 0, 0]
        : [kind === 3 ? 1 : -1, 0, 0, 0],
  ];
  return planes.map((p) => {
    const length = Math.hypot(p[0], p[1], p[2]) || 1;
    return p.map((v) => v / length);
  });
}

/** Positive-forward cache-view half-spaces, expressed in camera coordinates. */
export function rasterCullCameraPlanes(
  view: number,
  bounds: RasterCullBounds,
  kind: number
) {
  return localPlanes(bounds, kind).map(([x, y, z, w]) => {
    // Inverse of cacheViewPoint: rotate a view covector into the base view.
    let normal: number[];
    switch (view) {
      case 0:
        normal = [x, y, z];
        break;
      case 1:
        normal = [-x, y, -z];
        break;
      case 2:
        normal = [z, y, -x];
        break;
      case 3:
        normal = [-z, y, x];
        break;
      case 4:
        normal = [x, z, -y];
        break;
      default:
        normal = [x, -z, y];
    }
    return [normal[0], normal[1], -normal[2], w];
  });
}

/** CPU reference for the same conservative support test used by the GPU. */
export function cacheFrustumIntersectsBounds(
  min: ArrayLike<number>,
  max: ArrayLike<number>,
  modelToView: ArrayLike<number>,
  bounds: RasterCullBounds,
  kind: number
) {
  const center = [0, 1, 2].map((k) => (min[k] + max[k]) * 0.5),
    extent = [0, 1, 2].map((k) => (max[k] - min[k]) * 0.5);
  return localPlanes(bounds, kind).every((p) => {
    const q = [0, 1, 2, 3].map(
        (c) =>
          modelToView[c * 4] * p[0] +
          modelToView[c * 4 + 1] * p[1] +
          modelToView[c * 4 + 2] * p[2] +
          modelToView[c * 4 + 3] * p[3]
      ),
      distance = q[0] * center[0] + q[1] * center[1] + q[2] * center[2],
      radius =
        Math.abs(q[0]) * extent[0] +
        Math.abs(q[1]) * extent[1] +
        Math.abs(q[2]) * extent[2],
      tolerance =
        8e-6 * Math.max(1, Math.abs(distance) + Math.abs(q[3]) + radius);
    return distance + q[3] + radius >= -tolerance;
  });
}

/** One argument range per instance/plane, reused by every depth peel. Bundles
 * remain fixed; culling only changes instanceCount between compute/render. */
export function createRasterCulling(
  gpu: GPUContext,
  scene: RasterCullScene,
  inverse: GPUBuffer,
  planes: RasterCullPlane[],
  label: string,
  own: (buffer: GPUBuffer) => void
) {
  const { device } = gpu,
    count = scene.rasterDraws.length,
    bytes = count * planes.length * 16;
  if (
    (import.meta.env.DEV && !enabled) ||
    !device.features.has('indirect-first-instance') ||
    !count ||
    !planes.length ||
    bytes >
      Math.min(
        device.limits.maxBufferSize,
        device.limits.maxStorageBufferBindingSize
      )
  )
    return;
  const domains = gpu.tagResource(
    device.createBuffer({
      label: label + ' culling planes',
      size: planes.length * 7 * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }),
    'acceleration'
  );
  own(domains);
  const argumentsBuffer = gpu.tagResource(
    device.createBuffer({
      label: label + ' culled draw arguments',
      size: bytes,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.COPY_DST,
    }),
    'acceleration'
  );
  own(argumentsBuffer);
  const planeData = new Float32Array(
      planes.flatMap((p) =>
        rasterCullCameraPlanes(p.view, p.bounds, p.kind).flat()
      )
    ),
    argumentsData = new Uint32Array(count * planes.length * 4);
  for (let plane = 0; plane < planes.length; plane++)
    scene.rasterDraws.forEach((draw, i) =>
      argumentsData.set(
        [draw.triangles * 3, 1, 0, draw.object],
        (plane * count + i) * 4
      )
    );
  device.queue.writeBuffer(domains, 0, planeData);
  device.queue.writeBuffer(argumentsBuffer, 0, argumentsData);
  const width = Math.min(256, device.limits.maxComputeWorkgroupsPerDimension),
    pipeline = gpu.computePipeline({
      entryPoint: 'cullRasterInstances',
      shader: (x) => /*wgsl*/ `
    ${structs}
    struct CullDomain{planes:array<vec4f,7>}
    struct RasterDraw{vertexCount:u32,instanceCount:u32,firstVertex:u32,firstInstance:u32}
    ${x.bindVarBuffer('read-only-storage', 'cullModels:array<Model>', scene.modelsBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'cullBounds:array<BoundingVolume>', scene.bvhBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'cullDomains:array<CullDomain>', domains)}
    ${x.bindVarBuffer('storage', 'cullArguments:array<RasterDraw>', argumentsBuffer)}
    ${x.bindVarBuffer('uniform', 'cullCamera:mat4x4f', inverse)}
    @compute @workgroup_size(64) fn cullRasterInstances(@builtin(global_invocation_id) id:vec3u){
      let draw=id.x+id.y*${width * 64}u;if draw>=${count}u{return;}
      let object=cullArguments[draw].firstInstance;let model=cullModels[object];let box=cullBounds[model.bvh.offset];
      let center=(box.min+box.max)*.5;let extent=(box.max-box.min)*.5;
      let transform=transpose(cullCamera*model.world);
      // Include world magnitudes to cover cancellation differences from the
      // raster vertex shader's separate model/world and camera transforms.
      let worldCenter=(model.world*vec4f(center,1)).xyz;
      let worldExtent=abs(model.world[0].xyz)*extent.x+abs(model.world[1].xyz)*extent.y+abs(model.world[2].xyz)*extent.z;
      let magnitude=max(abs(worldCenter)+worldExtent,abs(cullCamera[3].xyz));
      let worldTolerance=8e-6*max(1.,max(magnitude.x,max(magnitude.y,magnitude.z)));
      for(var plane=0u;plane<${planes.length}u;plane++){
        var visible=true;
        for(var side=0u;side<7u;side++){
          let q=transform*cullDomains[plane].planes[side];let distance=dot(q.xyz,center);let radius=dot(abs(q.xyz),extent);
          let tolerance=max(worldTolerance,8e-6*max(1.,abs(distance)+abs(q.w)+radius));
          if distance+q.w+radius < -tolerance{visible=false;break;}
        }
        cullArguments[plane*${count}u+draw].instanceCount=u32(visible);
      }
    }`,
    });
  return {
    buffers: [domains, argumentsBuffer],
    arguments: argumentsBuffer,
    offset: (plane: number, draw: number) => (plane * count + draw) * 16,
    encode(encoder: GPUCommandEncoder) {
      gpu.computePass(
        encoder,
        { label: label + ' instance culling' },
        (pass) => {
          pass.setPipeline(pipeline.pipeline);
          pipeline.bindGroups.forEach((group, i) =>
            pass.setBindGroup(i, group)
          );
          const groups = Math.ceil(count / 64);
          pass.dispatchWorkgroups(
            Math.min(width, groups),
            Math.ceil(groups / width)
          );
        }
      );
    },
  };
}
