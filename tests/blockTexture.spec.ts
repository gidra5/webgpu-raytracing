import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { parseBlockDDS, uploadBlockMip } from '../src/scene/blockTexture';
import { textureAllocationBytes } from '../src/gpuMemory';
import fixture from './fixtures/block-textures.json';
import { uploadTextures } from '../src/scene/textures';

const decode = (text: string) =>
  Uint8Array.from(atob(text), (c) => c.charCodeAt(0));

it('uses native material bytes without image decoding and disposes cancelled uploads', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  if (!gpu.device.features.has('texture-compression-bc')) {
    gpu.dispose();
    return;
  }
  try {
    const bytes = decode(fixture.rgba),
      hash = Array.from(
        new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)),
        (b) => b.toString(16).padStart(2, '0')
      ).join('');
    const image = {
      name: 'Native material',
      bytes: new Uint8Array(),
      mimeType: 'image/png',
      native: {
        uri: 'data:application/octet-stream;base64,' + fixture.rgba,
        sha256: hash,
        width: 8,
        height: 8,
        format: 'bc7-rgba-unorm' as const,
      },
    };
    const result = await uploadTextures(gpu, [image]);
    expect(result.textures[0].format).toBe('bc7-rgba-unorm');
    expect(result.textures[0].depthOrArrayLayers).toBe(1);
    expect(result.addresses).toEqual([0]);
    expect(result.rasterTextures).toEqual([]);
    result.textures.forEach((t) => t.destroy());
    const shared = await uploadTextures(
      gpu,
      [image, image],
      undefined,
      undefined,
      [
        {
          name: 'mask',
          color: [1, 1, 1],
          emission: [0, 0, 0],
          alphaCutoff: 0,
          baseColorTexture: { index: 1 },
        },
        {
          name: 'opaque',
          color: [1, 1, 1],
          emission: [0, 0, 0],
          baseColorTexture: { index: 0 },
          normalTexture: { index: 1 },
        },
      ]
    );
    expect(shared.addresses).toEqual([65536, 0]);
    expect(shared.rasterTextures).toHaveLength(1);
    expect(shared.rasterTextures[0]).toBe(shared.textures[0]);
    expect(shared.textures.map((t) => t.depthOrArrayLayers)).toEqual([1, 1]);
    shared.textures.forEach((t) => t.destroy());
    const before = gpu.resources.size,
      cancel = new AbortController();
    cancel.abort();
    await expect(
      uploadTextures(gpu, [image], undefined, cancel.signal)
    ).rejects.toThrow();
    expect(gpu.resources.size).toBe(before);
  } finally {
    gpu.dispose();
  }
});

it('validates native block mip ranges and counts the physical tail blocks', () => {
  const bytes = decode(fixture.rgba);
  const image = parseBlockDDS(bytes);
  expect(image.format).toBe('bc7-rgba-unorm');
  expect(image.mips.map((m) => m.data.length)).toEqual([64, 16, 16, 16]);
  expect(() => parseBlockDDS(bytes.subarray(0, bytes.length - 1))).toThrow(
    'Truncated'
  );
  const corrupt = bytes.slice();
  new DataView(corrupt.buffer).setUint32(140, 2, true);
  expect(() => parseBlockDDS(corrupt)).toThrow('single');
  expect(
    textureAllocationBytes({
      width: 8,
      height: 8,
      depthOrArrayLayers: 3,
      dimension: '2d',
      mipLevelCount: 4,
      sampleCount: 1,
      format: image.format,
    })
  ).toBe(112 * 3);
});

it('uploads full BC7 mip chains without losing cutout alpha, and BC6H keeps HDR radiance', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const { device } = gpu;
  if (!device.features.has('texture-compression-bc')) {
    gpu.dispose();
    return;
  }
  device.pushErrorScope('validation');
  const read = device.createBuffer({
    size: 64,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const textures = [fixture.rgba, fixture.hdr].map((data) => {
      const source = parseBlockDDS(decode(data));
      const texture = device.createTexture({
        size: [source.width, source.height],
        format: source.format,
        mipLevelCount: source.mips.length,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      source.mips.forEach((mip, level) =>
        uploadBlockMip(device, texture, mip, level)
      );
      return texture;
    });
    const output = gpu.createStorageBuffer(
      64,
      'Decoded block pixels',
      GPUBufferUsage.COPY_SRC
    );
    const p = await gpu.computePipelineAsync({
      shader: (x) => `
      ${x.bindTexture('rgba', 'float', textures[0])}
      ${x.bindTexture('hdr', 'float', textures[1])}
      ${x.bindVarBuffer('storage', 'out:array<vec4f>', output)}
      @compute @workgroup_size(1) fn main(){
        out[0]=textureLoad(rgba,vec2i(0,0),0);out[1]=textureLoad(rgba,vec2i(1,0),0);
        out[2]=textureLoad(rgba,vec2i(0),3);out[3]=textureLoad(hdr,vec2i(0),0);
      }`,
    });
    const e = device.createCommandEncoder(),
      pass = e.beginComputePass();
    pass.setPipeline(p.pipeline);
    p.bindGroups.forEach((b, i) => pass.setBindGroup(i, b));
    pass.dispatchWorkgroups(1);
    pass.end();
    e.copyBufferToBuffer(output, 0, read, 0, 64);
    device.queue.submit([e.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const values = Array.from(new Float32Array(read.getMappedRange()));
    read.unmap();
    expect(values[0]).toBeGreaterThan(0.99);
    expect(values[3]).toBeLessThan(0.01);
    expect(values[7]).toBeGreaterThan(0.99);
    expect(values[11]).toBeCloseTo(0.5, 1);
    [8, 4, 2].forEach((v, i) => expect(values[12 + i]).toBeCloseTo(v, 1));
    expect((await device.popErrorScope())?.message).toBeUndefined();
    textures.forEach((t) => t.destroy());
  } finally {
    read.destroy();
    gpu.dispose();
  }
});
