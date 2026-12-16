import { Document, type Node } from '@gltf-transform/core';
import { KHRLightsPunctual } from '@gltf-transform/extensions';
import { expect, it } from 'vitest';
import { sceneFromDocument } from '../src/scene/gltf';

function fixture() {
  const doc = new Document(),
    buffer = doc.createBuffer(),
    root = doc.createScene();
  const positions = doc
    .createAccessor()
    .setBuffer(buffer)
    .setType('VEC3')
    .setArray(new Float32Array([-1, -1, -2, 1, -1, -2, 0, 1, -2]));
  const mesh = doc
    .createNode('Mesh')
    .setMesh(
      doc
        .createMesh()
        .addPrimitive(doc.createPrimitive().setAttribute('POSITION', positions))
    );
  const camera = doc
    .createNode('Camera')
    .setCamera(doc.createCamera().setType('perspective').setYFov(1));
  const rig = doc.createNode('Camera rig').addChild(camera);
  root.addChild(mesh).addChild(rig);
  const animate = (name: string, node: Node) => {
    const input = doc
      .createAccessor()
      .setBuffer(buffer)
      .setType('SCALAR')
      .setArray(new Float32Array([0, 2]));
    const output = doc
      .createAccessor()
      .setBuffer(buffer)
      .setType('VEC3')
      .setArray(new Float32Array([0, 0, 0, 0.2, 0, 0]));
    doc
      .createAnimation(name)
      .addChannel(
        doc
          .createAnimationChannel()
          .setTargetNode(node)
          .setTargetPath('translation')
          .setSampler(
            doc.createAnimationSampler().setInput(input).setOutput(output)
          )
      );
  };
  return { doc, root, mesh, camera, rig, animate };
}

it('classifies camera ancestor motion without touching static meshes or their acceleration data', () => {
  const f = fixture();
  f.animate('Camera tour', f.rig);
  const scene = sceneFromDocument(f.doc),
    model = scene.models[0],
    matrix = model.matrix,
    bvh = model.bvh;
  expect(scene.clips![0].camera).toBe(true);
  expect(scene.evaluate!(0, 0.5, false)).toBe('camera');
  expect(scene.cameras![0].position[0]).toBeCloseTo(0.05);
  expect(model.matrix).toBe(matrix);
  expect(model.bvh).toBe(bvh);
  expect(scene.evaluate!(0, 0.5, false)).toBe(false);
  expect(scene.evaluate!(0, 1, false)).toBe('camera');
  expect(scene.evaluate!(0, 3, false)).toBe('camera');
  expect(scene.evaluate!(0, 4, false)).toBe(false);
});

it('invalidates once when switching from object motion to a camera-only clip', () => {
  const f = fixture();
  f.animate('Object motion', f.mesh);
  f.animate('Camera tour', f.rig);
  const scene = sceneFromDocument(f.doc),
    move = scene.clips!.findIndex((c) => c.name === 'Object motion'),
    tour = 1 - move;
  expect(scene.evaluate!(move, 1, false)).toBe('transforms');
  expect(scene.models[0].matrix![12]).toBeCloseTo(0.1);
  expect(scene.visibilityBounds![0]).toBeCloseTo(-1);
  expect(scene.visibilityBounds![6]).toBeCloseTo(-0.9);
  expect(scene.connectionBounds).toEqual(scene.visibilityBounds);
  expect(scene.evaluate!(tour, 0.5, false)).toBe('transforms');
  expect(scene.models[0].matrix![12]).toBe(0);
  expect(scene.visibilityBounds![0]).toBeCloseTo(-0.9);
  expect(scene.visibilityBounds![6]).toBeCloseTo(-1);
  expect(scene.evaluate!(tour, 1, false)).toBe('camera');
});

it('keeps mixed camera and mesh ancestor animation invalidating', () => {
  const f = fixture();
  f.root.removeChild(f.mesh);
  f.rig.addChild(f.mesh);
  f.animate('Mixed rig', f.rig);
  const scene = sceneFromDocument(f.doc);
  expect(scene.evaluate!(0, 1, false)).toBe('transforms');
  expect(scene.models[0].matrix![12]).toBeCloseTo(0.1);
  expect(scene.cameras![0].position[0]).toBeCloseTo(0.1);
});

it('distinguishes animated lighting from camera-only motion', () => {
  const f = fixture(),
    ext = f.doc.createExtension(KHRLightsPunctual);
  const light = f.doc
    .createNode('Light')
    .setExtension('KHR_lights_punctual', ext.createLight().setType('point'));
  f.root.addChild(light);
  f.animate('Light motion', light);
  f.animate('Camera tour', f.rig);
  const scene = sceneFromDocument(f.doc);
  expect(scene.evaluate!(0, 1, false)).toBe('lights');
  expect(scene.lights![0].position[0]).toBeCloseTo(0.1);
  expect(scene.evaluate!(1, 0.5, false)).toBe('lights');
  expect(scene.lights![0].position[0]).toBe(0);
  expect(scene.evaluate!(1, 1, false)).toBe('camera');
});
