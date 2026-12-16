// Archive reproducible lab results separately from the browser's large
// intermediate files. Keep exact input endpoints for every disagreement.
import fs from 'node:fs';
const dir = 'docs/visibility-mip-results';
fs.mkdirSync(dir, { recursive: true });
const load = (name) =>
  JSON.parse(
    fs.readFileSync('.cache/visibility-mips/' + name + '.json', 'utf8')
  );
const save = (name, rows) =>
  fs.writeFileSync(
    dir + '/' + name,
    rows.map((r) => JSON.stringify(r)).join('\n') + '\n'
  );
const sweep = load('reference-2560-8-sweep');
const records = [sweep];
for (const stem of [
  'reference-512-8',
  'bistro-exterior-512-8',
  'emerald-day-512-8',
  'reference-2560-8',
]) {
  const run = load(stem + '-lab');
  if (run.count !== 16384 || run.layers !== 8 || run.projections !== 30)
    throw Error('Unexpected lab settings for ' + stem);
  const unique = new Map();
  for (const mode of ['legacy', 'aligned']) {
    const report = run[mode];
    const seen = new Set(),
      examples = new Set();
    if (mode === 'aligned') report.failureIndices = [];
    for (const c of report.cases) {
      if (seen.has(c.index)) throw Error('Duplicate probe ' + c.index);
      seen.add(c.index);
      const row = unique.get(c.index) ?? {
        index: c.index,
        group: c.group,
        segment: c.segment,
      };
      if (JSON.stringify(row.segment) !== JSON.stringify(c.segment))
        throw Error('Unmatched segment');
      const failed = Object.keys(c.answers).filter(
        (k) => c.answers[k] !== null && c.answers[k] !== c.reference
      );
      if (mode === 'aligned') {
        // This ablation changes the segment itself. Save every seed index,
        // and full inputs for overlapping errors and one per new signature.
        const mask = report.policies.reduce(
          (m, p, i) => m | (Number(failed.includes(p.policy)) << i),
          0
        );
        report.failureIndices.push([c.index, c.reference, mask]);
        const key = [c.group, c.reference, mask].join('/');
        if (!unique.has(c.index) && examples.has(key)) continue;
        examples.add(key);
      }
      row[mode] = {
        reference: c.reference,
        failed,
        votes: c.votes,
        closest: c.closest,
      };
      unique.set(c.index, row);
    }
    for (const { policy, rates } of report.policies) {
      const expected = rates.reduce(
        (a, r) => a + r.falseVisible + r.falseBlocked,
        0
      );
      if (
        report.cases.filter(
          (c) => c.answers[policy] !== null && c.answers[policy] !== c.reference
        ).length !== expected
      )
        throw Error('Incomplete capture for ' + stem + ' ' + policy);
    }
    delete report.cases;
  }
  const cases = [...unique.values()].sort((a, b) => a.index - b.index);
  console.log(stem, cases.length);
  save(stem + '.jsonl', cases);
  records.push(run);
}
save('measurements.jsonl', records);
