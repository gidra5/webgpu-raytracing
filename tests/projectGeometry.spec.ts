import { describe, expect, it } from 'vitest';
import {
  PROJECT_GEOMETRY_WORKGROUP_SIZE,
  projectGeometryWGSL,
} from '../src/shaders/projectGeometry';

const gpuSupported = typeof navigator !== 'undefined' && !!navigator.gpu;
const describeIf = gpuSupported ? describe : describe.skip;

describeIf('geometry projection GPU pipeline', () => {
  it('projects padded vec3 vertices into complete clip coordinates across workgroups', async () => {
    const adapter = await navigator.gpu.requestAdapter();
    expect(adapter).toBeTruthy();
    const device = await adapter!.requestDevice();
    const buffers: GPUBuffer[] = [];
    const uncapturedErrors: string[] = [];
    device.addEventListener('uncapturederror', (event) => {
      uncapturedErrors.push(event.error.message);
    });
    device.pushErrorScope('validation');

    let validationError: GPUError | null;
    try {
      // The final workgroup is partial, and array<vec3f> has a 16-byte stride.
      const vertexCount = PROJECT_GEOMETRY_WORKGROUP_SIZE + 3;
      const vertices = new Float32Array(vertexCount * 4);
      const expected = new Float32Array(vertices.length);
      for (let i = 0; i < vertexCount; i += 1) {
        const x = (i - 33) / 8;
        const y = ((i % 7) - 3) / 4;
        const z = ((i % 11) - 5) / 2;
        vertices.set([x, y, z, 12345], i * 4);
        expected.set(
          [2 * x + 5, 3 * y + 6, 4 * z + 7, 0.5 * x - 0.25 * y + 0.125 * z + 2],
          i * 4
        );
      }
      // Column-major matrix with a varying homogeneous w coordinate.
      const matrix = new Float32Array([
        2, 0, 0, 0.5, 0, 3, 0, -0.25, 0, 0, 4, 0.125, 5, 6, 7, 2,
      ]);

      const verticesBuffer = device.createBuffer({
        size: vertices.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      buffers.push(verticesBuffer);
      device.queue.writeBuffer(verticesBuffer, 0, vertices);

      const outVerticesBuffer = device.createBuffer({
        size: expected.byteLength,
        usage:
          GPUBufferUsage.STORAGE |
          GPUBufferUsage.VERTEX |
          GPUBufferUsage.COPY_SRC,
      });
      buffers.push(outVerticesBuffer);

      const viewProjBuffer = device.createBuffer({
        size: matrix.byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      buffers.push(viewProjBuffer);
      device.queue.writeBuffer(viewProjBuffer, 0, matrix);

      const readback = device.createBuffer({
        size: expected.byteLength,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      buffers.push(readback);

      const shader = device.createShaderModule({
        code: projectGeometryWGSL(/* wgsl */ `
          @group(0) @binding(0) var<storage, read> vertices: array<vec3f>;
          @group(0) @binding(1) var<storage, read_write> outVertices: array<vec4f>;
          @group(0) @binding(2) var<uniform> viewProjMatrix: mat4x4f;
        `),
      });
      const compilationInfo = await shader.getCompilationInfo();
      expect(
        compilationInfo.messages.filter((message) => message.type === 'error')
      ).toEqual([]);

      const pipeline = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: shader, entryPoint: 'main' },
      });
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: verticesBuffer } },
          { binding: 1, resource: { buffer: outVerticesBuffer } },
          { binding: 2, resource: { buffer: viewProjBuffer } },
        ],
      });

      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(
        Math.ceil(vertexCount / PROJECT_GEOMETRY_WORKGROUP_SIZE)
      );
      pass.end();
      encoder.copyBufferToBuffer(
        outVerticesBuffer,
        0,
        readback,
        0,
        expected.byteLength
      );
      device.queue.submit([encoder.finish()]);

      await readback.mapAsync(GPUMapMode.READ);
      const actual = new Float32Array(readback.getMappedRange().slice(0));
      readback.unmap();
      expect(actual).toEqual(expected);
    } finally {
      validationError = await device.popErrorScope();
      buffers.forEach((buffer) => buffer.destroy());
      device.destroy();
    }

    expect(validationError).toBeNull();
    expect(uncapturedErrors).toEqual([]);
  });
});

it('projects instanced geometry across two dispatch dimensions', async () => {
  const [
    { createGPU },
    { createSceneUploader },
    { createFace },
    { facesBVH },
    { default: structs },
    { mat4, vec3 },
  ] = await Promise.all([
    import('../src/gpu'),
    import('../src/scene/upload'),
    import('../src/scene/geometry'),
    import('../src/bv'),
    import('../src/shaders/structs'),
    import('gl-matrix'),
  ]);
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  try {
    const vertices = [
      vec3.fromValues(0, 0, 0),
      vec3.fromValues(1, 0, 0),
      vec3.fromValues(0, 1, 0),
    ];
    const faces = [
      createFace({
        idx: 0,
        materialIdx: 0,
        p0: vertices[0],
        p1: vertices[1],
        p2: vertices[2],
        points: [0, 1, 2].map((i) => ({
          position: i,
          normal: i,
          texture: i,
        })) as any,
      }),
    ];
    const source = {
      name: 'Triangle',
      vertices,
      normals: vertices.map(() => vec3.fromValues(0, 0, 1)),
      uvs: vertices,
      faces,
      bvh: facesBVH(faces, vertices),
    };
    const models = Array.from({ length: 50 }, (_, i) => ({
      ...source,
      source,
      matrix: mat4.fromTranslation(mat4.create(), [i, 0, -2]),
    }));
    const scene = await createSceneUploader(gpu).loadModelsToBuffers(models);
    const output = gpu.createStorageBuffer(
      scene.verticesCount * 32,
      'Projected',
      GPUBufferUsage.COPY_SRC
    );
    const matrix = gpu.createUniformBuffer(64);
    gpu.writeBuffer(matrix, 0, new Float32Array(mat4.create()));
    const { pipeline, bindGroups } = gpu.computePipeline({
      shader: (x) =>
        projectGeometryWGSL(
          `${structs}
      ${x.bindVarBuffer('read-only-storage', 'vertices:array<vec3f>', scene.verticesBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'models:array<Model>', scene.modelsBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'faces:array<Face>', scene.facesBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'uvs:array<vec2f>', scene.uvsBuffer)}
      ${x.bindVarBuffer('storage', 'outVertices:array<ProjectedVertex>', output)}
      ${x.bindVarBuffer('uniform', 'viewProjMatrix:mat4x4f', matrix)}
      const projectedCount=${scene.verticesCount}u;`,
          true,
          64
        ),
    });
    const readback = gpu.device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    try {
      const encoder = gpu.device.createCommandEncoder(),
        pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      bindGroups.forEach((b, i) => pass.setBindGroup(i, b));
      pass.dispatchWorkgroups(1, 3);
      pass.end();
      encoder.copyBufferToBuffer(output, readback);
      gpu.device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const data = new Float32Array(readback.getMappedRange());
      for (let i = 0; i < scene.verticesCount; i++)
        expect([...data.slice(i * 8, i * 8 + 4)]).toEqual([
          Math.floor(i / 3) + vertices[i % 3][0],
          vertices[i % 3][1],
          -2,
          1,
        ]);
      readback.unmap();
    } finally {
      readback.destroy();
    }
  } finally {
    gpu.dispose();
  }
});
