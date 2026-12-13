import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { createVisibilityDiagnostics } from '../src/visibility/diagnostics';
import {
  VisibilityFlag,
  visibilityLayout,
  type VisibilityQuery,
} from '../src/visibility/types';

const fixture = /*wgsl*/ `
fn offsetRay(p:vec3f,n:vec3f)->vec3f{return p+n*.001;}
fn fixturePoint(cell:u32,uv:vec2f)->vec3f{let x=uv.x/16.*4.-2.;return vec3f(x,uv.y/16.*4.-2.,fixture.w*x);}
fn vdSurface(cell:u32)->VDSurface{
 let info=vdInfo(cell);let p=fixturePoint(cell,vec2f(info.yz)+.5);var s:VDSurface;
 let boundary=fixture.x+select(0.,fixture.y,info.x>0u);
 s.position=p;s.normal=normalize(vec3f(-fixture.w,0,1));s.face=select(0u,1u,p.y> -2.+(p.x+2.)*4./(boundary+2.));s.object=select(0u,info.x,fixture.y!=0.);s.valid=u32(p.x<boundary);s.cutout=u32(fixture.z>0.);return s;
}
fn vdPoint(cell:u32,uv:vec2f)->vec4f{return vec4f(fixturePoint(cell,uv),1);}
fn vdProject(cell:u32,p:vec3f)->vec3f{return vec3f((p.xy+2.)*4.,1.);}
fn vdDepth(cell:u32,p:vec3f)->f32{return -p.z;}
fn vdTriangle(face:u32,object:u32,k:u32)->vec3f{
 let boundary=fixture.x+select(0.,fixture.y,object>0u);let corners=array<vec2f,4>(vec2f(-2,-2),vec2f(boundary,-2),vec2f(boundary,2),vec2f(-2,2));
 let indices=array<u32,6>(0u,1u,2u,0u,2u,3u);let xy=corners[indices[face*3u+k]];return vec3f(xy,fixture.w*xy.x);
}
fn fixtureHit(a:vec3f,d:vec3f,limit:f32,boundary:f32)->bool{
 let divisor=d.z-fixture.w*d.x;if abs(divisor)<1e-10{return false;}let t=(fixture.w*a.x-a.z)/divisor;
 let p=a+t*d;return t>1e-5&&t<limit&&p.x>=-2.&&p.x<=boundary&&abs(p.y)<=2.;
}
fn vdHit(cell:u32,a:vec3f,d:vec3f,limit:f32)->bool{
 let info=vdInfo(cell);if !fixtureHit(a,d,limit,fixture.x+select(0.,fixture.y,info.x>0u)){return false;}let t=(fixture.w*a.x-a.z)/(d.z-fixture.w*d.x);let q=vdProject(cell,a+t*d);return all(q.xy>=vec2f(info.yz))&&all(q.xy<vec2f(info.yz)+1.);
}
fn vdExact(a:vec3f,d:vec3f,limit:f32)->bool{return fixtureHit(a,d,limit,max(fixture.x,fixture.x+fixture.y));}
`;
const q = (x: number, radius = 0.3): VisibilityQuery => ({
  a: [x, 0.13, 1],
  b: [x, 0.13, -1],
  radius,
});

it('builds odd-sized independent layer hierarchies without mixing their cell ranges', () => {
  const l = visibilityLayout([
    { plane: 0, layer: 0, width: 17, height: 9, first: 0 },
    { plane: 1, layer: 2, width: 3, height: 1, first: 153 },
  ]);
  expect(l.cells).toBe(156);
  expect(l.levels.map((x) => [x.width, x.height])).toEqual([
    [3, 2],
    [2, 1],
    [1, 1],
    [1, 1],
  ]);
  expect(l.grids[1].base).toBe(l.grids[0].root + 1);
  expect(() =>
    visibilityLayout([{ plane: 0, layer: 0, width: 2, height: 1, first: 2 }])
  ).toThrow();
});

it('extracts one boundary per cell, traverses it, and differentiates a circular visibility footprint', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const parameters = gpu.device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const probe = gpu.device.createBuffer({
    size: 4,
    usage:
      GPUBufferUsage.STORAGE |
      GPUBufferUsage.COPY_SRC |
      GPUBufferUsage.COPY_DST,
  });
  const diagnostic = createVisibilityDiagnostics(
    gpu,
    (x) =>
      x.bindVarBuffer('uniform', 'fixture:vec4f', parameters) +
      x.bindVarBuffer('storage', 'surfaceReads:array<atomic<u32>,1>', probe) +
      fixture.replace(
        'let info=vdInfo(cell);let p=fixturePoint',
        'atomicAdd(&surfaceReads[0],1u);let info=vdInfo(cell);let p=fixturePoint'
      )
  );
  const grids = [{ plane: 0, layer: 0, width: 16, height: 16, first: 0 }];
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    gpu.device.queue.writeBuffer(
      parameters,
      0,
      new Float32Array([0.2, 0, 0, 0])
    );
    const built = await diagnostic.update(grids, 'initial');
    expect(built.available, built.reason).toBe(true);
    expect(built.boundaryCells).toBeGreaterThan(8);
    expect(built.boundaryCells).toBeLessThan(35);
    const snapshot = await diagnostic.snapshot();
    // Interior triangle-ID/UV-style seams do not turn into geometric boundaries.
    expect(Array.from(snapshot.states).filter((x) => x >= 4).length).toBe(
      built.boundaryCells
    );
    const points = [
      q(0.3),
      q(0.1),
      q(0.3, 0),
      { a: [0, 0, 0], b: [0, 0, 0], radius: 1 } as VisibilityQuery,
    ];
    const values = await diagnostic.query(points, true);
    expect(values[0].visibility).toBe(1);
    expect(values[0].referenceVisibility).toBe(1);
    const endpoints = await diagnostic.query(
      [
        {
          a: [0.1, 0.13, 0],
          b: [0.1, 0.13, 1],
          normalA: [0, 0, -2],
          radius: 0,
        },
        {
          a: [0.1, 0.13, 1],
          b: [0.1, 0.13, 0],
          normalB: [0, 0, -2],
          radius: 0,
        },
      ],
      true
    );
    expect(endpoints.map((v) => [v.visibility, v.referenceVisibility])).toEqual(
      [
        [1, 1],
        [1, 1],
      ]
    );
    expect(values[1].visibility).toBe(0);
    expect(values[1].referenceVisibility).toBe(0);
    expect(values[0].boundaryDistance).toBeCloseTo(0.1, 4);
    expect(
      values[0].filteredVisibility,
      JSON.stringify({
        value: values[0],
        complex: built.complexCells,
        states: Array.from(snapshot.states),
      })
    ).not.toBeNull();
    const u = 1 / 3;
    expect(values[0].filteredVisibility!).toBeCloseTo(
      0.5 + (Math.asin(u) + u * Math.sqrt(1 - u * u)) / Math.PI,
      4
    );
    const h = 0.001,
      base = q(0.3);
    const finite = await diagnostic.query([
      { ...base, a: [0.3 + h, 0.13, 1] },
      { ...base, a: [0.3 - h, 0.13, 1] },
      { ...base, b: [0.3 + h, 0.13, -1] },
      { ...base, b: [0.3 - h, 0.13, -1] },
    ]);
    expect(values[0].gradientA![0]).toBeCloseTo(
      (finite[0].filteredVisibility! - finite[1].filteredVisibility!) / (2 * h),
      2
    );
    expect(values[0].gradientB![0]).toBeCloseTo(
      (finite[2].filteredVisibility! - finite[3].filteredVisibility!) / (2 * h),
      2
    );
    // Dense disk sampling is validation only, never part of the field query.
    const footprint: VisibilityQuery[] = [];
    for (let r = 0; r < 64; r++)
      for (let angle = 0; angle < 64; angle++) {
        const length = 0.3 * Math.sqrt((r + 0.5) / 64),
          phi = ((angle + 0.5) * 2 * Math.PI) / 64,
          x = 0.3 + length * Math.cos(phi),
          y = 0.13 + length * Math.sin(phi);
        footprint.push({ a: [x, y, 1], b: [x, y, -1], radius: 0 });
      }
    const sampled = await diagnostic.query(footprint, true);
    expect(
      sampled.reduce((v, s) => v + s.referenceVisibility!, 0) / sampled.length
    ).toBeCloseTo(values[0].filteredVisibility!, 2);
    const lineQueries = [-0.8, -0.1, 0.21, 0.6, 1.4].map((x) => q(x, 0.02));
    const nearest = await diagnostic.query(lineQueries);
    lineQueries.forEach((point, index) => {
      let expected = Infinity;
      for (let at = 0; at < snapshot.boundaries.length; at += 16) {
        const a = snapshot.boundaries.slice(at, at + 3),
          b = snapshot.boundaries.slice(at + 4, at + 7),
          d = Array.from(b, (v, k) => v - a[k]);
        const w = [point.a[0] - a[0], point.a[1] - a[1], -a[2]],
          t = Math.max(
            0,
            Math.min(
              1,
              w.reduce((v, c, k) => v + c * d[k], 0) /
                d.reduce((v, c) => v + c * c, 0)
            )
          );
        expected = Math.min(
          expected,
          Math.hypot(...w.map((v, k) => v - t * d[k]))
        );
      }
      expect(nearest[index].boundaryDistance).toBeCloseTo(expected, 4);
    });
    expect(values[2].gradientA).toBeNull();
    expect(values[3].flags & VisibilityFlag.Degenerate).not.toBe(0);
    expect(
      values.every((x) => (x.flags & VisibilityFlag.Incomplete) !== 0)
    ).toBe(true);
    expect(await diagnostic.update(grids, 'initial')).toEqual(
      diagnostic.report()
    );
    const duplicated = [
      ...grids,
      { ...grids[0], plane: 1, layer: 1, first: 256 },
    ];
    await diagnostic.update(duplicated, 'duplicate');
    expect(
      (await diagnostic.query([q(0.3)]))[0].filteredVisibility
    ).toBeCloseTo(values[0].filteredVisibility!, 4);
    gpu.device.queue.writeBuffer(
      parameters,
      0,
      new Float32Array([0.2, 0.3, 0, 0])
    );
    await diagnostic.update(duplicated, 'competing');
    const competing = (await diagnostic.query([q(0.3)]))[0];
    expect(competing.flags & VisibilityFlag.Ambiguous).not.toBe(0);
    expect(competing.gradientA).toBeNull();
    gpu.device.queue.writeBuffer(
      parameters,
      0,
      new Float32Array([0.2, 1.8, 0, 0])
    );
    await diagnostic.update(duplicated, 'hidden');
    const hidden = (await diagnostic.query([q(0.3)], true))[0];
    expect(hidden.visibility).toBe(0);
    expect(hidden.gradientA).toBeNull();
    // Motion and deformation rebuild observations rather than retaining stale geometry.
    gpu.device.queue.writeBuffer(
      parameters,
      0,
      new Float32Array([0.7, 0, 0, 0.3])
    );
    expect((await diagnostic.update(grids, 'deformed')).available).toBe(true);
    expect((await diagnostic.query([q(0.3)], true))[0].visibility).toBe(0);
    // Unrepresented cutout contours are complex, never fabricated gradients.
    gpu.device.queue.writeBuffer(
      parameters,
      0,
      new Float32Array([0.2, 0, 1, 0])
    );
    const cutout = await diagnostic.update(grids, 'cutout');
    expect(cutout.complexCells).toBeGreaterThan(0);
    expect((await diagnostic.query([q(0.3)]))[0].gradientA).toBeNull();
    // A field containing only uncertain patches has no global nearest edge.
    // Far-away queries must reject it without reconstructing cell geometry.
    expect(cutout.boundaryCells).toBe(0);
    gpu.device.queue.writeBuffer(probe, 0, new Uint32Array([0]));
    const far = (await diagnostic.query([q(10)]))[0];
    expect(far.boundaryDistance).toBeNull();
    expect(far.flags & VisibilityFlag.Complex).toBe(0);
    const reads = gpu.device.createBuffer({
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = gpu.device.createCommandEncoder();
    encoder.copyBufferToBuffer(probe, 0, reads, 0, 4);
    gpu.device.queue.submit([encoder.finish()]);
    await reads.mapAsync(GPUMapMode.READ);
    expect(new Uint32Array(reads.getMappedRange())[0]).toBe(0);
    reads.unmap();
    reads.destroy();
    // Disabling while an asynchronous compilation/readback is pending cannot publish stale data.
    const interrupted = diagnostic.update(grids, 'interrupted');
    diagnostic.clear();
    await interrupted;
    expect(diagnostic.report().available).toBe(false);
    await expect(diagnostic.query([{ ...q(0), radius: -1 }])).rejects.toThrow();
    diagnostic.clear();
    await expect(diagnostic.query([q(0.3)])).rejects.toThrow();
    expect(errors).toEqual([]);
  } finally {
    diagnostic.dispose();
    parameters.destroy();
    probe.destroy();
    gpu.dispose();
  }
}, 120000);
