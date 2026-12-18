// Use SYNC=1 for exact attribution. Wall time includes LDR and HDR readback,
// browser startup and pipeline compilation, so match on GPU time only.
import { readFileSync, existsSync } from 'node:fs';
const [dir, ...ids] = process.argv.slice(2);
if (ids.length < 2)
  throw Error('Specify a directory and two or more stationary captures');
const read = (id) => JSON.parse(readFileSync(dir + '/' + id + '.json', 'utf8'));
const curves = ids.map((id) => {
  const meta = read(id);
  if (meta.motion) throw Error('Compare at a common pose');
  // The first three frames can include allocator resets and shader warming.
  const costs = meta.feedback.filter((f) => f.captureFrame > 3);
  if (
    !costs?.length ||
    costs.length !== meta.frames - 3 ||
    !costs.every(
      (r, i) =>
        r.gpu &&
        r.captureFrame === i + 4 &&
        (!i || r.frame === costs[i - 1].frame + 1)
    )
  )
    throw Error('Expected every GPU frame in ' + id);
  let ms = 0;
  const checkpoints = [];
  for (const f of costs) {
    ms += f.ms;
    const name = meta.mode + '-' + meta.seed + '-' + f.captureFrame;
    if (!existsSync(dir + '/' + name + '.json')) continue;
    const header = read(name);
    if (
      header.ms > meta.ms ||
      header.cameraPose !== meta.cameraPose ||
      header.motion ||
      JSON.stringify(header.settings) !== JSON.stringify(meta.settings)
    )
      continue;
    checkpoints.push({ name, ms });
  }
  return checkpoints;
});
const budget = Math.min(...curves.map((c) => c.at(-1).ms));
for (const fraction of [0.25, 0.5, 1]) {
  const ms = fraction * budget;
  const points = curves.map((c) =>
    c.reduce((a, b) => (Math.abs(a.ms - ms) < Math.abs(b.ms - ms) ? a : b))
  );
  console.log(JSON.stringify({ ms, points }));
}
