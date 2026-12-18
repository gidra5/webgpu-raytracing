import referenceViews from '../../src/scene/referenceViews.json' with { type: 'json' };

// The hooded light is rarely sampled through the curved mirror. Use the
// longer pair of runs for both the published image and all HDR comparisons.
export function referenceCheckpoints(pose) {
  const frames = pose === 'caustics-mirror' ? 8192 : 1024;
  return [42, 31337].map((seed) => ({
    seed,
    frames,
    id: `ris-${seed}-${frames}`,
  }));
}

// Keep the calibrated PBR dusk captures separate from the retired diffuse run.
export function convergenceSeries(
  scene,
  profile,
  width,
  height,
  pose = 'overview'
) {
  if (
    pose !== 'overview' &&
    (scene !== 'reference' || !Object.hasOwn(referenceViews, pose))
  )
    throw Error('Invalid camera frame for ' + scene + ': ' + pose);
  const series = scene === 'emerald-dusk' ? 'emerald-dusk-pbr' : scene;
  const suffix = pose === 'overview' ? '' : '-' + pose;
  return `${series}${suffix}-${profile}-${width}x${height}`;
}
