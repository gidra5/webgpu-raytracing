import { describe, it, expect } from 'vitest';
import {
  sampleTrack,
  evaluateClip,
  type AnimationClip,
} from '../src/scene/animation';

describe('glTF animation sampling', () => {
  it('clamps endpoints and interpolates translations', () => {
    const track = {
      times: [0, 2],
      values: [0, 1, 2, 4, 5, 6],
      size: 3,
      interpolation: 'LINEAR' as const,
    };
    expect(sampleTrack(track, -1)).toEqual([0, 1, 2]);
    expect(sampleTrack(track, 1)).toEqual([2, 3, 4]);
    expect(sampleTrack(track, 10)).toEqual([4, 5, 6]);
  });
  it('holds STEP values and evaluates cubic tangents in seconds', () => {
    expect(
      sampleTrack(
        { times: [0, 2], values: [0, 4], size: 1, interpolation: 'STEP' },
        1
      )
    ).toEqual([0]);
    expect(
      sampleTrack(
        {
          times: [0, 2],
          values: [0, 0, 2, 0, 4, 0],
          size: 1,
          interpolation: 'CUBICSPLINE',
        },
        1
      )[0]
    ).toBeCloseTo(2.5);
  });
  it('normalizes quaternion interpolation and takes the shortest rotation', () => {
    const value = sampleTrack(
      {
        times: [0, 1],
        values: [0, 0, 0, 1, 0, 0, 0, -1],
        size: 4,
        interpolation: 'LINEAR',
        rotation: true,
      },
      0.5
    );
    expect(Math.hypot(...value)).toBeCloseTo(1);
    expect(Math.abs(value[3])).toBeCloseTo(1);
  });
  it('loops deterministically and respects nonlooping end poses', () => {
    let value: number[] = [];
    const clip: AnimationClip = {
      name: 'Move',
      duration: 2,
      tracks: [
        {
          times: [0, 2],
          values: [0, 4],
          size: 1,
          interpolation: 'LINEAR',
          apply: (v) => (value = v),
        },
      ],
    };
    evaluateClip(clip, 3, true);
    expect(value).toEqual([2]);
    evaluateClip(clip, 3, false);
    expect(value).toEqual([4]);
  });
});
