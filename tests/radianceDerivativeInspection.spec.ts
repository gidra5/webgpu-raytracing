import { expect, it } from 'vitest';
import { sparseRecordFields } from '../src/sparseHistory';
import { readRadianceDerivatives } from '../src/multiview/inspection';

it.each(
  [9, 10, 13, 14].flatMap((base) => [
    { words: base, jacobian: false, hessian: false },
    { words: base + 6, jacobian: true, hessian: false },
    { words: base + 12, jacobian: false, hessian: true },
    { words: base + 18, jacobian: true, hessian: true },
  ])
)(
  'inspects optional derivative records without inventing missing terms ($words words)',
  ({ words, jacobian, hessian }) => {
    const fields = sparseRecordFields(words);
    const backing = new Float32Array(8 + words * 2);
    const values = new Float32Array(backing.buffer, 8 * 4, words * 2);
    for (let i = 0; i < words; i++) values[words + i] = 100 + i;
    const actual = readRadianceDerivatives(values, words, fields);
    if (jacobian) {
      expect(actual.radianceGradient?.u).toEqual([
        100 + fields.gradient,
        101 + fields.gradient,
        102 + fields.gradient,
      ]);
      expect(actual.radianceGradient?.v).toEqual([
        103 + fields.gradient,
        104 + fields.gradient,
        105 + fields.gradient,
      ]);
    } else expect(actual).not.toHaveProperty('radianceGradient');
    if (hessian) {
      for (const [component, offset] of [
        ['uu', 0],
        ['uv', 3],
        ['vu', 6],
        ['vv', 9],
      ] as const) {
        expect(actual.radianceHessian?.[component]).toEqual([
          100 + fields.hessian + offset,
          101 + fields.hessian + offset,
          102 + fields.hessian + offset,
        ]);
      }
    } else expect(actual).not.toHaveProperty('radianceHessian');
  }
);
