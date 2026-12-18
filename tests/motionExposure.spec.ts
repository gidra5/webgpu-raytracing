import { expect, it, vi } from 'vitest';
import { quat } from 'gl-matrix';
import { createMotionExposure, shutterSamples, stationaryShutter } from '../src/motionExposure';
import type { SceneAsset } from '../src/scene/gltf';

it('stratifies continuous shutter time independently and deterministically', () => {
  const samples = shutterSamples(16, 123);
  expect(samples).toEqual(shutterSamples(16, 123));
  expect(samples).not.toEqual(shutterSamples(16, 124));
  for (let i = 0; i < samples.length; i++) {
    expect(samples[i]).toBeGreaterThanOrEqual(i / 16);
    expect(samples[i]).toBeLessThan((i + 1) / 16);
  }
  expect(samples.some((t, i) => t !== (i + 0.5) / 16)).toBe(true);
});

it('samples deformation and camera animation and restores the center without changing the timeline', () => {
  const timeline = {
    clip: 0,
    time: 0.5,
    speed: 2,
    loop: true,
    followCamera: true,
  };
  const camera = { position: [0, 0, 0], orientation: [0, 0, 0, 1] };
  let geometry = 0.5;
  const uploads = vi.fn(),
    lights = vi.fn();
  const scene: SceneAsset = {
    name: 'Animated',
    models: [],
    materials: [],
    cameras: [{ name: 'Camera', ...camera }],
    evaluate: vi.fn((_clip, time) => {
      geometry = time * time;
      scene.cameras![0].position = [time, 0, 0];
      return 'geometry' as const;
    }),
  };
  const exposure = createMotionExposure(
    scene,
    timeline,
    camera,
    undefined,
    1 / 60,
    60,
    uploads,
    lights
  );
  try {
    const view = exposure.at(0.01);
    expect(view[12]).toBeCloseTo(0.52);
    expect(geometry).toBeCloseTo(0.52 ** 2);
    expect(uploads).toHaveBeenLastCalledWith(true);
    exposure.at(-0.01);
    expect(geometry).toBeCloseTo(0.48 ** 2);
    throw new Error('Sample failure');
  } catch (error) {
    expect(String(error)).toContain('Sample failure');
  } finally {
    exposure.restore();
  }
  expect(geometry).toBe(0.25);
  expect(scene.cameras![0].position).toEqual([0.5, 0, 0]);
  expect(timeline.time).toBe(0.5);
  expect(lights).toHaveBeenCalledTimes(3);
});

it('extrapolates manual camera translation and rotation across the centered shutter', () => {
  const scene: SceneAsset = { name: 'Static', models: [], materials: [] };
  const rotation = quat.setAxisAngle(quat.create(), [0, 1, 0], Math.PI / 2);
  const camera = { position: [1, 0, 0], orientation: Array.from(rotation) };
  const previous = { position: [0, 0, 0], orientation: [0, 0, 0, 1] };
  const exposure = createMotionExposure(
    scene,
    { clip: 0, time: 0, speed: 1, loop: false, followCamera: false },
    camera,
    previous,
    0.1,
    10,
    vi.fn(),
    vi.fn()
  );
  expect(exposure.vectorScale).toBe(1);
  expect(stationaryShutter(exposure,180)).toBe(false);
  expect(stationaryShutter(exposure,0)).toBe(true);
  expect(exposure.at(-0.025)[12]).toBeCloseTo(0.75);
  const after = exposure.at(0.025);
  expect(after[12]).toBeCloseTo(1.25);
  expect(after[0]).toBeCloseTo(Math.cos(Math.PI * 0.625), 5);
  expect(camera.position).toEqual([1, 0, 0]);
  const first = createMotionExposure(
    scene,
    { clip: 0, time: 0, speed: 1, loop: false, followCamera: false },
    camera,
    undefined,
    0,
    60,
    vi.fn(),
    vi.fn()
  );
  expect(first.at(1)[12]).toBe(1);
  expect(stationaryShutter(first,180)).toBe(true);
  expect(stationaryShutter(undefined,180)).toBe(false);
  const same = {...first.camera!,from:structuredClone(camera)};
  expect(stationaryShutter({...first,camera:same},180)).toBe(true);
  same.from.position[0]+=1e-8;
  expect(stationaryShutter({...first,camera:same},180)).toBe(false);
  same.from.position[0]=camera.position[0];
  same.from.orientation[1]+=1e-8;
  expect(stationaryShutter({...first,camera:same},180)).toBe(false);
});

it('samples camera-only shutter poses without uploading geometry or lights', () => {
  const camera = { position: [0, 0, 0], orientation: [0, 0, 0, 1] };
  const scene: SceneAsset = {
    name: 'Camera tour',
    models: [],
    materials: [],
    cameras: [{ name: 'Camera', ...camera }],
    evaluate: (_clip, time) => {
      scene.cameras![0].position = [time, 0, 0];
      return 'camera';
    },
  };
  const geometry = vi.fn(),
    lights = vi.fn();
  const exposure = createMotionExposure(
    scene,
    { clip: 0, time: 1, speed: 1, loop: false, followCamera: true },
    camera,
    undefined,
    1 / 60,
    60,
    geometry,
    lights
  );
  expect(stationaryShutter(exposure,180)).toBe(false);
  expect(exposure.at(0.01)[12]).toBeCloseTo(1.01);
  exposure.restore();
  expect(scene.cameras![0].position).toEqual([1, 0, 0]);
  expect(geometry).not.toHaveBeenCalled();
  expect(lights).not.toHaveBeenCalled();
});
