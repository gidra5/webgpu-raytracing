import { validatePNG } from '../scripts/png-integrity.mjs';
import { describe, it, expect } from 'vitest';
import { Document, WebIO } from '@gltf-transform/core';
import { encodeAcceleration } from '../src/scene/accelerationCache';
import { hierarchyDepth, MESH_BVH_BUILDER } from '../src/bv';
import { defaultSettings, SamplingMethod, ShadingModel } from '../src/store';
import { resourcePreferences, settingsForScene } from '../src/scene/catalog';
import { mat4, vec3 } from 'gl-matrix';
import { sceneFromDocument, loadGLTF } from '../src/scene/gltf';
import {
  instanceBounds,
  instanceTransform,
  buildInstanceBVH,
  refitInstances,
} from '../src/scene/acceleration';

it('selects scene coherence defaults and uses PBR for the glass reference scene', () => {
  const scene = sceneFromDocument(document().doc);
  const resources = resourcePreferences({
    ...structuredClone(defaultSettings),
    sampling: {
      ...defaultSettings.sampling,
      method: SamplingMethod.STBN,
      giBlueNoiseBase: false,
    },
    gi: {
      ...defaultSettings.gi,
      enabled: true,
      bouncesDepth: 3,
      coherentSampling: false,
    },
  });
  const large = {
    ...scene,
    models: Array.from({ length: 100001 }, () => scene.models[0]),
    cameras: [{ name: 'Test', position: [0, 0, 3], orientation: [0, 0, 0, 1] }],
  };
  const selected = settingsForScene(large, 'sponza', resources);
  expect(selected.sampling.method).toBe(SamplingMethod.STBN);
  expect(selected.gi).toMatchObject({
    enabled: true,
    bouncesDepth: 3,
    coherentSampling: true,
  });
  const reference = settingsForScene(scene, 'reference', {
    ...resources,
    gi: { ...resources.gi, coherentSampling: true },
  });
  expect(reference.gi).toMatchObject({
    enabled: false,
    bouncesDepth: 8,
    coherentSampling: false,
  });
  expect(reference.shadingModel).toBe(ShadingModel.MetallicRoughness);
  expect(reference).not.toHaveProperty('directionalSamples');
});

function document() {
  const doc = new Document(),
    buffer = doc.createBuffer();
  const position = doc
    .createAccessor()
    .setBuffer(buffer)
    .setType('VEC3')
    .setArray(new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]));
  const primitive = doc.createPrimitive().setAttribute('POSITION', position);
  const mesh = doc.createMesh().addPrimitive(primitive);
  const a = doc.createNode('A').setMesh(mesh),
    b = doc.createNode('B').setMesh(mesh).setTranslation([4, 0, 0]);
  doc.createScene().addChild(a).addChild(b);
  return { doc, buffer, primitive, a, b };
}
describe('scene conversion and acceleration', () => {
  it('hides collapsed instances and restores the shared mesh range on the next pose', () => {
    const { doc, buffer, a, b } = document();
    const times = doc
      .createAccessor()
      .setBuffer(buffer)
      .setType('SCALAR')
      .setArray(new Float32Array([0, 1]));
    const scales = doc
      .createAccessor()
      .setBuffer(buffer)
      .setType('VEC3')
      .setArray(new Float32Array([0, 0, 0, 1, 1, 1]));
    const sampler = doc
      .createAnimationSampler()
      .setInput(times)
      .setOutput(scales);
    const channel = doc
      .createAnimationChannel()
      .setTargetNode(a)
      .setTargetPath('scale')
      .setSampler(sampler);
    doc.createAnimation().addSampler(sampler).addChannel(channel);
    b.setTranslation([1, 2, 3]);
    const scene = sceneFromDocument(doc);
    const [moving, fixed] = scene.models;
    const range = { offset: 17, count: 1 };
    expect(scene.evaluate!(0, 0, false)).toBe('transforms');
    expect(instanceTransform(moving, range).faces.count).toBe(0);
    expect(instanceTransform(fixed, range).faces.count).toBe(1);
    expect(scene.evaluate!(0, 1, false)).toBe('transforms');
    expect(instanceTransform(moving, range).faces).toEqual({
      offset: 17,
      count: 1,
    });
    moving.matrix = mat4.fromScaling(mat4.create(), [0, 1, 1]);
    expect(() => instanceTransform(moving, range)).toThrow('singular');
  });
  it('refits a skewed instance tree after leaves cross its original spatial partitions', () => {
    const mesh = sceneFromDocument(document().doc).models[0];
    const models = Array.from({ length: 512 }, (_, i) => ({
      ...mesh,
      matrix: mat4.fromTranslation(mat4.create(), [2 ** (i / 4), 0, 0]),
    }));
    const tree = buildInstanceBVH(models);
    const originalDepth = hierarchyDepth(tree),
      topology = tree.map((node) => ({
        rightIdx: node.rightIdx,
        faces: [...node.faces],
      }));
    // Exponential spacing exercises a much deeper SAH tree than a median split.
    expect(originalDepth).toBeGreaterThan(10);
    expect(originalDepth).toBeLessThanOrEqual(33);
    const check = () => {
      const found: number[] = [];
      for (let index = tree.length - 1; index >= 0; index--) {
        const node = tree[index];
        const bounds =
          node.rightIdx < 0
            ? node.faces.map((id) => {
                found.push(id);
                return instanceBounds(models[id]);
              })
            : [tree[index + 1], tree[node.rightIdx]];
        expect(bounds.length).toBeGreaterThan(0);
        for (let axis = 0; axis < 3; axis++) {
          expect(node.min[axis]).toBe(
            Math.min(...bounds.map((bound) => bound.min[axis]))
          );
          expect(node.max[axis]).toBe(
            Math.max(...bounds.map((bound) => bound.max[axis]))
          );
        }
      }
      expect(found.sort((a, b) => a - b)).toEqual(models.map((_, i) => i));
    };
    check();
    models.forEach((model, i) => {
      model.matrix = mat4.fromTranslation(mat4.create(), [
        (((i * 73) % models.length) - 256) * 0.3,
        (i % 7) * 0.7,
        (i % 11) - 5,
      ]);
      mat4.rotateY(model.matrix, model.matrix, (i % 9) * 0.19);
      mat4.scale(model.matrix, model.matrix, [
        0.5 + (i % 5) * 0.2,
        0.7 + (i % 4) * 0.1,
        1,
      ]);
    });
    refitInstances(tree, models);
    expect(
      tree.map((node) => ({ rightIdx: node.rightIdx, faces: [...node.faces] }))
    ).toEqual(topology);
    expect(hierarchyDepth(tree)).toBe(originalDepth);
    check();
  });
  it('retains coincident instances and honors the depth bound when centers cannot be split', () => {
    const mesh = sceneFromDocument(document().doc).models[0];
    const models = Array.from({ length: 65 }, (_, i) => ({
      ...mesh,
      matrix: mat4.fromTranslation(mat4.create(), [i < 33 ? 0 : 100, 0, 0]),
    }));
    const tree = buildInstanceBVH(models, { maxDepth: 3, leafSoftMaxSize: 1 });
    const found: number[] = [];
    const visit = (index: number, depth: number) => {
      const node = tree[index];
      expect(depth).toBeLessThanOrEqual(3);
      if (node.rightIdx < 0) {
        found.push(...node.faces);
        for (const id of node.faces) {
          const bound = instanceBounds(models[id]);
          for (let axis = 0; axis < 3; axis++) {
            expect(node.min[axis]).toBeLessThanOrEqual(bound.min[axis]);
            expect(node.max[axis]).toBeGreaterThanOrEqual(bound.max[axis]);
          }
        }
      } else {
        for (const child of [index + 1, node.rightIdx]) {
          for (let axis = 0; axis < 3; axis++) {
            expect(node.min[axis]).toBeLessThanOrEqual(tree[child].min[axis]);
            expect(node.max[axis]).toBeGreaterThanOrEqual(
              tree[child].max[axis]
            );
          }
          visit(child, depth + 1);
        }
      }
    };
    visit(0, 0);
    expect(found.sort((a, b) => a - b)).toEqual(models.map((_, i) => i));
    expect(buildInstanceBVH([])).toEqual([]);
  });
  it('shares mesh storage while retaining independent instance transforms', () => {
    const { doc } = document();
    const scene = sceneFromDocument(doc);
    expect(scene.evaluate).toBeUndefined();
    expect(scene.models).toHaveLength(2);
    expect(scene.models[0].source).toBe(scene.models[1].source);
    expect(instanceBounds(scene.models[0]).min[0]).toBeCloseTo(-1);
    expect(instanceBounds(scene.models[1]).min[0]).toBeCloseTo(3);
    const tree = buildInstanceBVH(scene.models, {
      maxDepth: 4,
      leafSoftMaxSize: 1,
    });
    expect(tree).toHaveLength(3);
    expect(tree[0].max[0]).toBeCloseTo(5);
    scene.models[1].matrix = mat4.fromTranslation(mat4.create(), [10, 0, 0]);
    refitInstances(tree, scene.models);
    expect(tree[0].max[0]).toBeCloseTo(11);
  });
  it('evaluates morph targets before refitting stable triangle bounds', () => {
    const { doc, buffer, primitive, a, b } = document();
    b.setMesh(null);
    const delta = doc
      .createAccessor()
      .setBuffer(buffer)
      .setType('VEC3')
      .setArray(new Float32Array([0, 0, 2, 0, 0, 2, 0, 0, 2]));
    primitive.addTarget(
      doc.createPrimitiveTarget().setAttribute('POSITION', delta)
    );
    const input = doc
      .createAccessor()
      .setBuffer(buffer)
      .setType('SCALAR')
      .setArray(new Float32Array([0, 1]));
    const output = doc
      .createAccessor()
      .setBuffer(buffer)
      .setType('SCALAR')
      .setArray(new Float32Array([0, 1]));
    const sampler = doc
      .createAnimationSampler()
      .setInput(input)
      .setOutput(output)
      .setInterpolation('LINEAR');
    doc
      .createAnimation()
      .addChannel(
        doc
          .createAnimationChannel()
          .setTargetNode(a)
          .setTargetPath('weights')
          .setSampler(sampler)
      );
    const scene = sceneFromDocument(doc);
    scene.evaluate(0, 0.5, false);
    const mesh = scene.models[0].source!;
    expect(mesh.vertices[0][2]).toBeCloseTo(1);
    expect(mesh.bvh[0].min[2]).toBeCloseTo(1);
    expect(mesh.faces[0].idx).toBe(0);
    expect(scene.evaluate(0, 0.5, false)).toBe(false);
  });
  it('applies joint matrices to positions and normals before ray tracing', () => {
    const { doc, buffer, primitive, a, b } = document();
    b.setMesh(null);
    const joint = doc.createNode('Joint').setTranslation([0, 0, 3]);
    doc.getRoot().listScenes()[0].addChild(joint);
    primitive.setAttribute(
      'JOINTS_0',
      doc
        .createAccessor()
        .setBuffer(buffer)
        .setType('VEC4')
        .setArray(new Uint16Array(12))
    );
    primitive.setAttribute(
      'WEIGHTS_0',
      doc
        .createAccessor()
        .setBuffer(buffer)
        .setType('VEC4')
        .setArray(new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]))
    );
    a.setSkin(doc.createSkin().addJoint(joint));
    const scene = sceneFromDocument(doc);
    expect(scene.models[0].source!.vertices[0][2]).toBeCloseTo(3);
    expect(vec3.length(scene.models[0].source!.normals[0])).toBeCloseTo(1);
  });
});

it('rejects a damaged prepared PNG before it reaches browser decoding', () => {
  const bytes = Uint8Array.from(
    atob(
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4AWP4z8DAAAAEAQEAtXZJLAAAAABJRU5ErkJggg=='
    ),
    (c) => c.charCodeAt(0)
  );
  expect(() => validatePNG(bytes, 'fixture')).not.toThrow();
  const damaged = bytes.slice();
  damaged[45] ^= 1;
  expect(() => validatePNG(damaged, 'fixture')).toThrow('PNG checksum failed');
  const options = { dropInvalidICC: true };
  expect(() => validatePNG(damaged, 'fixture', options)).toThrow(
    'PNG checksum failed'
  );
  const withBadProfile = Uint8Array.from([
    ...bytes.subarray(0, 33),
    0,
    0,
    0,
    1,
    ...new TextEncoder().encode('iCCP'),
    42,
    0,
    0,
    0,
    0,
    ...bytes.subarray(33),
  ]);
  expect(() => validatePNG(withBadProfile, 'fixture')).toThrow(
    'PNG checksum failed'
  );
  expect(validatePNG(withBadProfile, 'fixture', options)).toEqual(bytes);
});

it('loads a separate binary acceleration cache and rejects damaged downloads', async () => {
  const { doc, primitive } = document();
  const original = sceneFromDocument(doc),
    nodes = original.models[0].bvh;
  const originalMin = nodes[0].min[0];
  // A valid conservative expansion distinguishes cache reuse from rebuilding.
  nodes[0].min[0] -= 0.25;
  const bytes = encodeAcceleration(nodes);
  const hash = async (data: Uint8Array) =>
    Array.from(
      new Uint8Array(
        await crypto.subtle.digest('SHA-256', new Uint8Array(data))
      ),
      (b) => b.toString(16).padStart(2, '0')
    ).join('');
  const cacheURL = URL.createObjectURL(new Blob([new Uint8Array(bytes)]));
  primitive.setExtras({
    rendererBVH: {
      encoding: 'bvh-v1',
      builder: MESH_BVH_BUILDER,
      offset: 0,
      nodes: nodes.length,
      bytes: bytes.length,
    },
  });
  doc.getRoot().setExtras({
    rendererAcceleration: {
      uri: cacheURL,
      sha256: await hash(bytes),
      bytes: bytes.length,
    },
  });
  const glb = await new WebIO().writeBinary(doc),
    url = URL.createObjectURL(new Blob([new Uint8Array(glb)]));
  let damagedURL: string | undefined, badGLBURL: string | undefined;
  try {
    const loaded = await loadGLTF(
      url,
      'Cached scene',
      undefined,
      await hash(glb)
    );
    expect(loaded.models[0].bvh[0].faces).toEqual(nodes[0].faces);
    expect(loaded.models[0].bvh[0].min[0]).toBeCloseTo(nodes[0].min[0]);
    expect(loaded.models[0].source).toBe(loaded.models[1].source);
    const descriptor = primitive.getExtras().rendererBVH as Record<
      string,
      unknown
    >;
    const { builder: _builder, ...legacyDescriptor } = descriptor;
    primitive.setExtras({
      ...primitive.getExtras(),
      rendererBVH: legacyDescriptor,
    });
    const upgraded = sceneFromDocument(doc, 'Legacy cached scene', bytes);
    expect(upgraded.models[0].bvh[0].min[0]).toBeCloseTo(originalMin);
    await expect(loadGLTF(url, 'Bad scene', undefined, '00')).rejects.toThrow(
      'scene checksum mismatch'
    );
    const damaged = bytes.slice();
    damaged[0] ^= 1;
    damagedURL = URL.createObjectURL(new Blob([damaged]));
    doc.getRoot().setExtras({
      rendererAcceleration: {
        uri: damagedURL,
        sha256: await hash(bytes),
        bytes: bytes.length,
      },
    });
    badGLBURL = URL.createObjectURL(
      new Blob([new Uint8Array(await new WebIO().writeBinary(doc))])
    );
    await expect(loadGLTF(badGLBURL, 'Bad cache')).rejects.toThrow(
      'Acceleration cache checksum mismatch'
    );
  } finally {
    for (const link of [url, cacheURL, damagedURL, badGLBURL])
      if (link) URL.revokeObjectURL(link);
  }
});
