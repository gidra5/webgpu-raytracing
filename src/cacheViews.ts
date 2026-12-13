import type { RendererSettings } from './store';
import { resolveCache, type CacheLayout } from './multiview/projection';
import { sparseGridCells, type SparseGrid } from './sparseHistory';
import { raySchedulerActive } from './rays/settings';

/** Legacy pixel tracing keeps its uniform peel grid. */
export const cacheLayerResolutionScale = (s: RendererSettings) =>
  raySchedulerActive(s) ? s.reprojection.layerResolutionScale : 1;

export type RescuePlane = SparseGrid & {
  view: number;
  kind: number;
  first: number;
  chain: number;
};
export type RescueViewLayout = {
  planes: RescuePlane[];
  cache: CacheLayout;
  width: number;
  height: number;
  depth: number;
};
export const secondaryViewLayers = (s: RendererSettings) =>
  Math.max(2, s.gBuffer.layers);

/** Secondary views use fixed base resolutions and at least two geometry peels. All
 * cache planes share the configured resolution reduction for deeper layers. */
export function rescueViewLayout(
  s: RendererSettings,
  width: number,
  height: number
): RescueViewLayout {
  const cache = resolveCache(
    s.multiview,
    s.camera,
    width,
    height,
    s.reprojection.secondaryDepthResolution
  );
  const planes: RescuePlane[] = [];
  let first = 0,
    chain = width * height;
  const add = (
    view: number,
    kind: number,
    w: number,
    h: number,
    layers: number
  ) => {
    planes.push({
      key: `${view}/${kind}`,
      view,
      kind,
      width: w,
      height: h,
      layers,
      layerScale: cacheLayerResolutionScale(s),
      first,
      chain,
    });
    first += sparseGridCells(planes[planes.length - 1]);
    chain += w * h;
  };
  if (s.reprojection.secondaryPlanes)
    for (let kind = 1; kind < 5; kind++)
      add(
        0,
        kind,
        kind < 3 ? width : height,
        s.reprojection.secondaryDepthResolution,
        s.gBuffer.layers
      );
  for (let view = 1; view < 6; view++)
    if (s.reprojection.secondaryViews) {
      const v = cache.views[view],
        layers = secondaryViewLayers(s);
      for (
        let kind = 0;
        kind < (s.reprojection.secondaryPlanes ? 5 : 1);
        kind++
      )
        add(
          view,
          kind,
          kind < 3 ? v.axes.u : v.axes.v,
          kind === 0 ? v.axes.v : v.axes.w,
          layers
        );
    }
  return {
    planes,
    cache,
    width,
    height,
    depth: s.reprojection.secondaryDepthResolution,
  };
}

/** Same exclusive domains and fixed seam order as the existing six-view math. */
export const viewBasisWGSL = /*wgsl*/ `
fn cacheViewPoint(p:vec3f,id:u32)->vec3f{
  switch id{case 0u:{return p;}case 1u:{return vec3f(-p.x,p.y,-p.z);}case 2u:{return vec3f(-p.z,p.y,p.x);}case 3u:{return vec3f(p.z,p.y,-p.x);}case 4u:{return vec3f(p.x,-p.z,p.y);}default:{return vec3f(p.x,p.z,-p.y);}}
}
fn cacheFromView(p:vec3f,id:u32)->vec3f{
  switch id{case 0u:{return p;}case 1u:{return vec3f(-p.x,p.y,-p.z);}case 2u:{return vec3f(p.z,p.y,-p.x);}case 3u:{return vec3f(-p.z,p.y,p.x);}case 4u:{return vec3f(p.x,p.z,-p.y);}default:{return vec3f(p.x,-p.z,p.y);}}
}
fn cacheViewOwner(p:vec3f,extent:vec2f)->u32{
  let a=abs(p)/vec3f(extent,1);if a.z>=a.x&&a.z>=a.y{return select(1u,0u,p.z>=0.);}
  if a.x>=a.y{return select(3u,2u,p.x>=0.);}return select(5u,4u,p.y>=0.);
}
`;
