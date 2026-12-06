import type { RendererSettings } from './store';
import { resolveCache, type CacheLayout } from './multiview/projection';
import type { SparseGrid } from './sparseHistory';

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
/** Forward stays identical to the existing viewport/rescue setup. Other views
 * repeat that setup at their base resolutions, with one peel count per view.
 * Per-plane counts, per-view quotas, deep LOD and selection modes are not used. */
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
    s.gBuffer.samples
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
      first,
      chain,
    });
    first += w * h * layers;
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
    if (s.multiview.views[view].enabled) {
      const v = cache.views[view],
        layers = Math.max(
          ...s.multiview.views[view].planes.map((p) => p.layers)
        );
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
