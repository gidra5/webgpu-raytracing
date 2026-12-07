import { validatePNG } from '../scripts/png-integrity.mjs';
import { describe, it, expect } from 'vitest';
import { Document, WebIO } from '@gltf-transform/core';
import { encodeAcceleration } from '../src/scene/accelerationCache';
import { MESH_BVH_BUILDER } from '../src/bv';
import { defaultSettings, SamplingMethod } from '../src/store';
import { resourcePreferences, settingsForScene } from '../src/scene/catalog';
import { mat4, vec3 } from 'gl-matrix';
import { sceneFromDocument, loadGLTF } from '../src/scene/gltf';
import {
  instanceBounds,
  buildInstanceBVH,
  refitInstances,
} from '../src/scene/acceleration';

it('selects scene coherence defaults while preserving the other GI preferences', () => {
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
    enabled: true,
    bouncesDepth: 3,
    coherentSampling: false,
  });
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
