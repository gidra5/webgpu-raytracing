import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { createVisibilityDiagnostics } from '../src/visibility/diagnostics';
import { VisibilityFlag, type VisibilityQuery } from '../src/visibility/types';

it('evaluates addressed models with gradients, support rejection and no compute build', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const parameters = gpu.device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const diagnostic = createVisibilityDiagnostics(
    gpu,
    (x) =>
      x.bindVarBuffer('uniform', 'params:vec4f', parameters) +
      /*wgsl*/ `
 fn offsetRay(p:vec3f,n:vec3f)->vec3f{return p+n*.001;}
 fn vlRasterModel(q:VDQuery)->VLLocal{var m:VLLocal;m.edge.a=vec4f(.25,-2,params.x,1);m.edge.b=vec4f(.25,2,params.x,1);m.edge.inside=vec4f(-1,0,0,params.y);m.edge.identity=vec4u(bitcast<u32>(q.b.w),0,0,select(2u,3u,params.y>0.));m.plane=vec4f(0,0,1,params.x);m.center=vec4f(.125,.13,params.x,.375);m.bounds=VDBounds(vec4f(-.5,-2,params.x-.1,0),vec4f(.75,2,params.x+.1,0));return m;}
 fn vdExact(a:vec3f,d:vec3f,limit:f32)->bool{let t=(params.x-a.z)/d.z;return t>0.&&t<limit&&(a+t*d).x<.25;}
 `,
    'local',
    { sources: () => [], planes: () => [], supported: () => true }
  );
  const grids = [{ plane: 0, layer: 0, width: 16, height: 16, first: 0 }];
  const q = (x: number): VisibilityQuery => ({
    a: [x, 0.13, 1],
    b: [x, 0.13, -1],
    radius: 0.3,
    cell: { plane: 0, layer: 0, x: 9, y: 8 },
  });
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    const result = await diagnostic.update(grids, 'first');
    expect(result.available, result.reason).toBe(true);
    expect(result.boundaryCells).toBe(-1);
    expect(
      [...gpu.resources].some((r) =>
        /Visibility (local construction|direct cell)/.test(r.label)
      )
    ).toBe(false);
    const values = await diagnostic.query(
      [q(0.35), q(0.15), q(10), { ...q(0.35), radius: 1 }],
      true
    );
    expect(
      values.slice(0, 2).map((v) => [v.visibility, v.referenceVisibility])
    ).toEqual([
      [1, 1],
      [0, 0],
    ]);
    expect(values[0].filteredVisibility).toBeCloseTo(
      0.5 + (Math.asin(1 / 3) + (1 / 3) * Math.sqrt(8 / 9)) / Math.PI,
      3
    );
    expect(values[0].flags & VisibilityFlag.Local).not.toBe(0);
    expect(
      values
        .slice(2)
        .every(
          (v) => v.visibility === -1 && (v.flags & VisibilityFlag.Unknown) !== 0
        )
    ).toBe(true);
    const h = 0.001,
      base = q(0.35);
    const finite = await diagnostic.query([
      { ...base, a: [0.35 + h, 0.13, 1] },
      { ...base, a: [0.35 - h, 0.13, 1] },
      { ...base, b: [0.35 + h, 0.13, -1] },
      { ...base, b: [0.35 - h, 0.13, -1] },
    ]);
    expect(values[0].gradientA![0]).toBeCloseTo(
      (finite[0].filteredVisibility! - finite[1].filteredVisibility!) / (2 * h),
      2
    );
    expect(values[0].gradientB![0]).toBeCloseTo(
      (finite[2].filteredVisibility! - finite[3].filteredVisibility!) / (2 * h),
      2
    );
    await diagnostic.update(grids, 'moved');
    await expect(
      diagnostic.query([{ a: [0, 0, 1], b: [0, 0, -1], radius: 0.1 }])
    ).rejects.toThrow('cell address');
    gpu.device.queue.writeBuffer(
      parameters,
      0,
      new Float32Array([0.2, 1, 0, 0])
    );
    await diagnostic.update(grids, 'cutout');
    expect(
      (await diagnostic.query([q(0.1)]))[0].flags & VisibilityFlag.Unknown
    ).not.toBe(0);
    expect(errors).toEqual([]);
  } finally {
    diagnostic.dispose();
    parameters.destroy();
    gpu.dispose();
  }
}, 120000);
