import { spawn } from 'node:child_process';
import { mkdir, writeFile, readFile, appendFile } from 'node:fs/promises';
import { createWriteStream } from 'node:fs';
import { join } from 'node:path';

const root = process.env.STACK_ROOT ?? '.cache/pass2';
const scenes = ['reference', 'bistro-exterior', 'emerald-day'];
const baseline = ['compactStack1', 'compactWide1'];
const cluster = [
  'morton',
  'area',
  'longest',
  'split',
  'mixed',
  'split+morton',
  'split+area',
  'split+longest',
];
const experiment = [
  ...new Set([
    'compactStack1',
    'compactWide1',
    'lab',
    'lab+mask',
    'lab+reject0',
    'lab+reject2',
    'lab+reject4',
    'lab+rejectK',
    'lab+guard',
    'lab+rank',
    'lab+reject2+rank',
    'lab+slots',
    'lab+double',
    'lab+slots+rank',
    'lab+double+rank',
    'lab+simple',
    'lab+cap0',
    'lab+cap2',
    'lab+cap8',
    'lab+short',
    'lab+plus',
    'lab+wide',
    'lab+block2',
    'lab+block4',
    'lab+block8',
    'lab+page2',
    'lab+page4',
    'lab+page8',
    'lab+tilepool',
    'lab+block2+budget',
    'lab+block4+budget',
    'lab+block8+budget',
    'lab+page2+budget',
    'lab+page4+budget',
    'lab+page8+budget',
    'compactStack1',
    'compactWide1',
    'lab+tiles',
    'lab+mid+slots',
    'lab+upper+slots+rank',
    'lab+morton',
    'lab+area',
    'lab+longest',
    'lab+split',
    'lab+mixed',
    'lab+split+morton',
    'lab+r3+mid',
    'lab+mid+reject0',
    'lab+upper+reject0',
    'lab+upper+slots',
    'lab+mid+slots+pool9',
    'lab+wide+short',
    'lab+wide+block2',
    'lab+wide+reject2',
    'lab+wide+pool4',
    'lab+wide+pool3',
    'lab+wide+pool2',
    'lab+r1+scale100',
    'lab+r1+scale875',
    'lab+r1+scale75',
    'lab+r1+scale50',
    'lab+r3+scale100',
    'lab+r3+scale875',
    'lab+r3+scale75',
    'lab+r3+scale50',
    'compactStack1',
    'compactWide1',
    'lab+early',
    'lab+split+wide+short',
    'lab+wide+cap0+short',
    'lab+wide+block2+reject0',
    'lab+r3+thin+scale50',
    'lab+r3+thin+scale50+wide',
    'lab+r3+thin+scale50+wide+short',
    'lab+r3+thin+scale50+wide+cap0+short',
    'lab+r3+thin+scale50+wide+cap0+short+split',
    'lab+r3+thin+scale50+wide+short+split+pool4',
    'lab+r3+thin+scale50+wide+short+split+block2',
    'lab+r3+thin+scale50+short+split',
    'lab+r3+thin+scale75',
    'lab+r3+thin+scale75+wide',
    'lab+r3+thin+scale75+wide+short',
    'lab+r3+thin+scale75+wide+cap0+short',
    'lab+r3+thin+scale75+wide+cap0+short+split',
    'lab+r3+thin+scale75+wide+short+split+pool4',
    'lab+r3+thin+scale75+wide+short+split+block2',
    'lab+r3+thin+scale75+short+split',
    ...cluster.map((x) => 'lab+' + x),
  ]),
];
const packed = [100, 875, 75, 50].flatMap((scale) =>
  ['r2', 'r3+pack', 'r3+thin+wide+short+pack'].map(
    (x) => 'lab+' + x + '+scale' + scale
  )
);
const finalists = [
  'lab+reject0',
  'lab+short',
  'lab+block2',
  'lab+split',
  'lab+longest',
  'lab+wide+short',
  'lab+split+wide+short',
  'lab+r3+thin+wide+short+pack',
  'lab+r3+thin+wide+short+pack+scale50',
  'lab+r3+thin+wide+short+pack+split+sparse+scale50',
  'lab+r3+thin+wide+short+pack+split+sparse+scale75',
];
const runs = [];
function add(name, scene, width, variants, extra = {}) {
  const env = {
    RASTER_SCENE: scene,
    RASTER_WIDTHS: width,
    RASTER_LOCAL: 0,
    PEEL_LAYERS: 8,
    BIN_METRICS: 1,
    BIN_PASS_DETAILS: 1,
    BIN_REPEAT: 3,
    BIN_STEPS: 8,
    BIN_MODES: 'baseline,A1',
    BIN_VARIANTS: variants.join(','),
    ...extra,
  };
  runs.push({ name, env });
}
const sparse = [75, 50].flatMap((scale) =>
  ['', '+pool4', '+pool3', '+block2'].map(
    (tag) => 'lab+r3+thin+wide+short+pack+split+sparse+scale' + scale + tag
  )
);
for (const local of [0, 1])
  add('verify-sparse-' + local, 'reference', 512, [...baseline, ...sparse], {
    RASTER_LOCAL: local,
    BIN_GPU_COMPARE: 'check',
  });
add(
  'verify-repeat-emerald',
  'emerald-day',
  2560,
  [
    ...baseline,
    ...sparse,
    'lab+r3+thin+wide+short+pack+scale50+split',
    'lab+r3+thin+wide+short+pack+scale75+split+block2',
  ],
  { BIN_GPU_COMPARE: 1 }
);
add('verify-sparse-emerald', 'emerald-day', 2560, [...baseline, ...sparse], {
  BIN_GPU_COMPARE: 1,
});
for (const id of [0, 2])
  add(
    'verify-tail-' + id,
    scenes[id],
    id ? 2560 : 512,
    [
      ...baseline,
      'lab+mid+reject0+tail',
      'lab+upper+reject0+tail',
      'lab+wide+mid+reject0+tail',
      'lab+wide+mid+reject0+tail+short',
    ],
    { BIN_GPU_COMPARE: 1 }
  );
add(
  'verify-visibility',
  'reference',
  512,
  [
    ...baseline,
    'lab',
    'lab+r3+thin+wide+short+pack+split+sparse',
    'lab+r3+thin+wide+short+pack+split+sparse+scale50',
  ],
  { BIN_GPU_COMPARE: 'check', RASTER_LOCAL: 1 }
);
const small = 'lab+r3+thin+wide+short+split+sparse+scale50';
for (const [policy, steps, shade] of [
  ['UniformReservoir', 32, 'diffuse'],
  ['KeepFirst', 128, 'diffuse'],
  ['ReplaceOldest', 32, 'preset'],
  ['ReplaceOldest', 128, 'preset'],
]) {
  add('verify-cohort-' + policy + '-' + steps, 'reference', 512, [small], {
    STACK_REPLAY: 1,
    STACK_STEPS: steps,
    STACK_SHADE: shade,
    STACK_POLICY: policy,
  });
}
add(
  'verify-profile',
  'reference',
  512,
  ['lab+wide+short', 'lab+r3+thin+wide+short+split+sparse'],
  { STACK_REPLAY: 1, STACK_TIMING: 1, STACK_WARM: 72, STACK_SHADE: 'diffuse' }
);
for (const scale of [50, 75]) {
  add(
    'verify-integrated-' + scale,
    'reference',
    512,
    ['lab+r3+thin+wide+short+pack+split+sparse+scale' + scale],
    {
      STACK_REPLAY: 1,
      STACK_SHADE: 'diffuse',
      STACK_TIMING: 1,
      STACK_PACKED: 1,
      STACK_WARM: 72,
    }
  );
}
const combos = [
  'lab',
  'lab+wide+short',
  'lab+split+wide+short',
  ...[75, 50].flatMap((scale) =>
    ['', '+split', '+split+block2', '+split+pool2', '+split+pool3'].map(
      (extra) => 'lab+r3+thin+wide+short+pack+scale' + scale + extra
    )
  ),
];
add('verify-emerald', 'emerald-day', 2560, [...baseline, ...combos]);
add('verify-bistro', 'bistro-exterior', 1920, [...baseline, ...combos]);
add(
  'verify-diffuse',
  'reference',
  512,
  ['lab+wide+short', 'lab+r3+thin+wide+short+split+block2'],
  { STACK_REPLAY: 1, STACK_SHADE: 'diffuse', STACK_STEPS: 8, STACK_WARM: 6 }
);
add('verify-packed', 'reference', 512, ['lab+r3+thin+wide+short+pack'], {
  STACK_REPLAY: 1,
  STACK_SHADE: 'diffuse',
  STACK_TIMING: 1,
  STACK_PACKED: 1,
  STACK_WARM: 72,
});
for (const id of [0, 2]) {
  const scene = scenes[id],
    w = id ? 2560 : 512;
  add('packing-' + id, scene, w, [...baseline, ...packed]);
  add('screen-' + id, scene, w, experiment);
  for (const size of [16, 32, 64])
    add(
      'chunks-' + id + '-' + size,
      scene,
      w,
      [...baseline, ...cluster.map((x) => 'lab+' + x)],
      { RASTER_CHUNK_SIZE: size }
    );
  add(
    'history-' + id,
    scene,
    w,
    [
      ...baseline,
      'lab+slots',
      'lab+mid+slots',
      'lab+upper+slots',
      'lab+mid+reject0',
      'lab+upper+reject0',
    ],
    { BIN_STEPS: '32,128' }
  );
}
for (const scene of scenes)
  for (const local of [0, 1]) {
    add(
      'matrix-' + scene + '-' + local,
      scene,
      '512,1920,2560',
      [...baseline, ...finalists],
      { BIN_GPU_COMPARE: 1, RASTER_LOCAL: local, PEEL_LAYERS: '2,4,8,16' }
    );
    add(
      'motion-' + scene + '-' + local,
      scene,
      '512,1920,2560',
      [...baseline, ...finalists],
      {
        BIN_GPU_COMPARE: 1,
        RASTER_LOCAL: local,
        PEEL_LAYERS: '2,4,8',
        BIN_STEPS: '',
      }
    );
    for (const width of [512, 1920, 2560])
      for (const steps of [32, 128]) {
        for (const scale of [75, 50]) {
          const vars =
            scale === 75
              ? [
                  'lab+wide+short',
                  'lab+r3+thin+wide+short',
                  'lab+reject0',
                  'lab+short',
                  'lab+block2',
                  'lab+split',
                  'lab+longest',
                  'lab+r3+thin+wide+short+split+block2',
                  'lab+r3+thin+wide+short+split+sparse',
                ]
              : [
                  'lab+r3+thin+wide+short+scale50',
                  'lab+r3+thin+wide+short+split+block2+scale50',
                  small,
                ];
          add(
            ['replay', scene, width, steps, scale, local].join('-'),
            scene,
            width,
            vars,
            {
              STACK_REPLAY: 1,
              RASTER_LOCAL: local,
              STACK_STEPS: steps,
              STACK_CAPTURE:
                width === 512 && !local && steps === 32
                  ? 'representative'
                  : 'none',
              STACK_SHADE: 'diffuse,preset',
              STACK_POLICY: 'KeepFirst,ReplaceOldest,UniformReservoir',
              PEEL_LAYERS: '2,4,8',
            }
          );
        }
      }
    if (!local)
      add(
        'profile-' + scene,
        scene,
        '512,1920,2560',
        ['lab+wide+short', 'lab+r3+thin+wide+short'],
        {
          STACK_REPLAY: 1,
          STACK_TIMING: 1,
          STACK_WARM: 72,
          STACK_STEPS: 8,
          STACK_SHADE: 'diffuse,preset',
        }
      );
  }
// Check the actual scene settings before screening the larger policy matrix.
for (const scene of ['emerald-day', 'bistro-exterior']) {
  add(
    'verify-catalog-' + scene,
    scene,
    512,
    [
      'lab+wide+short',
      'lab+r3+thin+wide+short+split+sparse',
      'lab+r3+thin+wide+short+split+block2',
    ],
    {
      STACK_REPLAY: 1,
      STACK_STEPS: 32,
      STACK_SHADE: 'preset,diffuse',
      STACK_WARM: 6,
    }
  );
  add('verify-catalog-half-' + scene, scene, 512, [small], {
    STACK_REPLAY: 1,
    STACK_STEPS: 32,
    STACK_SHADE: 'preset,diffuse',
    STACK_WARM: 6,
  });
  add(
    'verify-1440-' + scene,
    scene,
    2560,
    ['lab+r3+thin+wide+short+pack+split+sparse+scale50'],
    {
      STACK_REPLAY: 1,
      STACK_STEPS: 8,
      STACK_WARM: 72,
      STACK_SHADE: 'preset,diffuse',
      STACK_PACKED: 1,
      STACK_TIMING: 1,
    }
  );
}
for (const scene of scenes) {
  // Unlike the ablation profiles, these never keep both scratch pools alive.
  for (const scale of [75, 50]) {
    const common = {
      STACK_CYCLE: 1,
      STACK_REPLAY: 1,
      STACK_STEPS: 8,
      STACK_WARM: 72,
      STACK_SHADE: 'preset,diffuse',
      STACK_TIMING: 1,
    };
    add(
      'verify-control-' + scene + '-' + scale,
      scene,
      2560,
      ['compactStack1'],
      { ...common, STACK_SCALE: scale / 100 }
    );
    add(
      'verify-packed-' + scene + '-' + scale,
      scene,
      2560,
      ['lab+r3+thin+wide+short+pack+split+sparse+scale' + scale],
      { ...common, STACK_PACKED: 1 }
    );
  }
}
// Reduced-residency companion to the full preset with the same geometry
// and explicitly bounded optical pool for adapters that start paging.
for (const scale of [50, 75])
  for (const packed of [false, true])
    add(
      'verify-resident-' + (packed ? 'packed' : 'stack') + '-' + scale,
      'reference',
      2560,
      packed
        ? ['lab+r3+thin+wide+short+pack+split+sparse+scale' + scale]
        : ['compactStack1'],
      {
        STACK_CYCLE: 1,
        STACK_SCALE: scale / 100,
        STACK_PACKED: Number(packed),
        STACK_REPLAY: 1,
        STACK_TIMING: 1,
        STACK_WARM: 72,
        STACK_POOL_MIB: 1024,
        STACK_SHADE: 'preset,diffuse',
      }
    );
// Also compare the original and half-scale catalog captures at scene exposure.
for (const half of [false, true])
  add(
    'verify-exposure-' + (half ? 'half-' : '') + 'emerald-day',
    'emerald-day',
    512,
    half ? [small] : ['lab+r3+thin+wide+short+split+sparse'],
    { STACK_REPLAY: 1, STACK_STEPS: 32, STACK_SHADE: 'preset', STACK_WARM: 6 }
  );
// Screen independent mechanisms from the same checkpoint, including
// deliberately undersized overflow pools. Keep the logical scale fixed.
const pairedScreen = experiment.filter(
  (v) => v.startsWith('lab') && !/scale(50|100|875)/.test(v)
);
for (const scene of scenes) {
  add(
    'verify-pairs-' + scene,
    scene,
    512,
    [...pairedScreen, 'lab+r3+thin+wide+short+split+sparse'],
    { STACK_PAIRED_ONLY: 1, STACK_REPLAY: 1, STACK_SHADE: 'diffuse,preset' }
  );
}
// Additional controls where the dense full-height scratch estimate excludes
// visibility-enabled comparisons. This uses the original scissored stack.
for (const scene of scenes) {
  for (const w of [1920, 2560])
    add(
      'verify-bands-' + scene + '-' + w,
      scene,
      w,
      [...baseline, ...finalists],
      {
        RASTER_LOCAL: 1,
        BIN_GPU_COMPARE: 1,
        ...(w === 2560 && scene !== 'reference'
          ? { BIN_STREAM_VISIBILITY: 1 }
          : {}),
        BIN_BAND_MIB: 256,
        BIN_MAX_MIB: 5550,
      }
    );
}
// Retain identities, depths and normal/visibility fingerprints at high
// resolution while recycling the sequential reference attachments.
for (const scene of scenes.slice(0, 1)) {
  add(
    'verify-stream-' + scene,
    scene,
    scene === 'reference' ? 512 : 2560,
    [...baseline, ...finalists],
    {
      RASTER_LOCAL: 1,
      BIN_GPU_COMPARE: scene === 'reference' ? 'check' : 1,
      BIN_BAND_MIB: 256,
      BIN_MAX_MIB: 5550,
      BIN_STREAM_VISIBILITY: 1,
    }
  );
}
for (const scene of scenes.slice(1))
  add(
    'verify-fitting-' + scene,
    scene,
    '1920,2560',
    [50, 75].flatMap((scale) =>
      [5, 9, 16, 24, 32].map(
        (pool) =>
          'lab+r3+thin+wide+short+pack+split+sparse+fit+scale' +
          scale +
          '+pool' +
          pool
      )
    ),
    {
      RASTER_LOCAL: 1,
      BIN_GPU_COMPARE: 1,
      BIN_BAND_MIB: 768,
      BIN_MAX_MIB: 6380,
      BIN_STREAM_VISIBILITY: 1,
    }
  );
// At low K the number of candidate fragments does not necessarily shrink.
for (const scene of scenes.slice(1))
  for (const motion of [false, true]) {
    add(
      'verify-floor-' + scene + '-' + Number(motion),
      scene,
      '512,1920,2560',
      [
        ...baseline,
        ...[50, 75].flatMap((scale) =>
          ['', '+floor16', '+pool9', '+floor16+pool9'].map(
            (opt) =>
              'lab+r3+thin+wide+short+pack+split+sparse+scale' + scale + opt
          )
        ),
      ],
      { BIN_GPU_COMPARE: 1, BIN_STEPS: motion ? '' : 8, PEEL_LAYERS: '2,4' }
    );
  }
// Compare the same samples under the same presentation seed and camera.
// Include a failure-prone fixed-bin layout as a positive error control.
for (const scene of ['emerald-day', 'bistro-exterior', 'reference'])
  for (const scale of [75, 50]) {
    const variants =
      scale === 75
        ? [
            'lab+wide+short',
            'lab+double',
            'lab+mid+slots',
            'lab+split+wide+short',
            'lab+r3+thin+wide+short+split+sparse',
            'lab+r3+thin+wide+short+split+block2',
          ]
        : [small, 'lab+r3+thin+wide+short+split+sparse+scale50+pool2'];
    add('verify-hdr-' + scene + '-' + scale, scene, 512, variants, {
      STACK_REPLAY: 1,
      STACK_PAIRED_ONLY: 1,
      STACK_PAIRED_HDR: 1,
      STACK_SHADE: 'diffuse,preset',
    });
  }
// Short and long motion controls for finalist validation before the
// exhaustive sweep. Each configuration can be resumed independently.
for (const [scene, width, layers, local, steps, shade, policy, scale] of [
  ['bistro-exterior', 512, 4, 1, 128, 'diffuse', 'UniformReservoir', 50],
  ['emerald-day', 512, 2, 1, 128, 'preset', 'KeepFirst', 75],
  ['reference', 512, 4, 1, 32, 'diffuse', 'ReplaceOldest', 75],
  ['emerald-day', 1920, 8, 0, 32, 'preset', 'ReplaceOldest', 50],
  ['bistro-exterior', 1920, 4, 0, 32, 'diffuse', 'UniformReservoir', 75],
  ['reference', 1920, 2, 0, 32, 'diffuse', 'KeepFirst', 50],
  ['emerald-day', 2560, 2, 0, 32, 'diffuse', 'KeepFirst', 50],
  ['bistro-exterior', 2560, 4, 0, 32, 'preset', 'ReplaceOldest', 50],
]) {
  const variant = 'lab+r3+thin+wide+short+split+sparse+scale' + scale;
  const names = layers < 8 ? [variant, variant + '+floor16+pool9'] : [variant];
  add(
    [
      'verify-motion',
      scene,
      width,
      layers,
      local,
      steps,
      shade,
      policy,
      scale,
    ].join('-'),
    scene,
    width,
    names,
    {
      RASTER_LOCAL: local,
      PEEL_LAYERS: layers,
      STACK_REPLAY: 1,
      STACK_SHADE: shade,
      STACK_POLICY: policy,
      STACK_STEPS: steps,
      STACK_PAIRED_HDR: 1,
      STACK_CAPTURE: 'none',
    }
  );
}
for (const scene of scenes) {
  add(
    'verify-native-' + scene,
    scene,
    scene === 'reference' ? 512 : 2560,
    [
      'compactStack1',
      'lab+r3+pack+native+scale75',
      'lab+r3+pack+native+scale50',
    ],
    { BIN_GPU_COMPARE: scene === 'reference' ? 'check' : 1, PEEL_LAYERS: '2,8' }
  );
}
add('verify-app-emerald-day', 'emerald-day', 2560, ['compactStack1'], {
  STACK_ORIGINAL_ORDER: 1,
  STACK_APPLICATION: 1,
  STACK_CYCLE: 1,
  STACK_TIMING: 1,
  STACK_SHADE: 'preset',
  STACK_REPLAY: 1,
  STACK_WARM: 72,
  STACK_SCALE: 0.75,
});
add(
  'verify-matched-emerald-day',
  'emerald-day',
  512,
  ['lab+r3+thin+wide+sparse'],
  {
    STACK_PAIRED_HDR: 1,
    STACK_REPLAY: 1,
    STACK_SHADE: 'diffuse,preset',
    STACK_STEPS: 8,
    STACK_CAPTURE: 'none',
  }
);
const relaxed = 'lab+r3+thin+wide+sparse+pack';
for (const scene of ['emerald-day', 'bistro-exterior', 'reference']) {
  add(
    'ties-' + scene,
    scene,
    scene === 'reference' ? 512 : 2560,
    [
      'lab+r3+pack+native+scale75',
      ...[
        '',
        '+short',
        '+longest',
        '+longest+short',
        '+split+short',
        '+split+longest+short',
      ].map((x) => relaxed + x),
    ],
    { BIN_GPU_COMPARE: scene === 'reference' ? 'check' : 1 }
  );
}
const reuseTests = [
  '',
  '+prior',
  '+warpbound',
  '+confirm',
  '+nearfirst',
  '+confirm+nearfirst',
].map((x) => relaxed + '+short+longest' + x);
for (const scene of ['reference', 'emerald-day', 'bistro-exterior']) {
  add('reuse-' + scene, scene, scene === 'reference' ? 512 : 2560, reuseTests, {
    BIN_GPU_COMPARE: scene === 'reference' ? 'check' : 1,
  });
}
for (const scene of ['emerald-day', 'bistro-exterior']) {
  for (const warm of [false, true])
    add(
      (warm ? 'reuse-audit-' : 'ties-audit-') + scene,
      scene,
      512,
      [
        'lab+r3+thin+wide+sparse',
        ...['', '+prior', '+spillonly', '+spillonly+slack50', '+confirm'].map(
          (x) => 'lab+r3+thin+wide+sparse+short+split+longest' + x
        ),
      ],
      {
        STACK_WARM_PAIR: warm ? 1 : 0,
        STACK_PAIRED_HDR: 1,
        STACK_PAIRED_ONLY: 1,
        STACK_REPLAY: 1,
        STACK_SHADE: 'preset',
        STACK_STEPS: 8,
        STACK_CAPTURE: 'none',
      }
    );
  for (const history of [false, true])
    add(
      (history ? 'reuse-app-' : 'ties-app-') + scene,
      scene,
      2560,
      ['compactStack1'],
      {
        STACK_NO_HISTORY: history ? 0 : 1,
        STACK_APPLICATION: 1,
        STACK_CYCLE: 1,
        STACK_TIMING: 1,
        STACK_SHADE: 'preset',
        STACK_REPLAY: 1,
        STACK_WARM: 72,
        STACK_SCALE: 0.75,
      }
    );
}
const spillBase = relaxed + '+short+split+longest';
for (const scene of ['emerald-day', 'bistro-exterior']) {
  add(
    'reuse-spill-' + scene,
    scene,
    2560,
    [
      '',
      '+spillonly',
      '+spillonly+slack50',
      '+spillonly+slack100',
      '+prior+slack50',
      '+prior+slack100',
    ]
      .map((x) => spillBase + x)
      .concat([
        'lab+r3+pack+native+scale75',
        'lab+r3+pack+native+scale75+split+longest',
      ]),
    { BIN_GPU_COMPARE: 1 }
  );
}
for (const scene of ['emerald-day', 'bistro-exterior']) {
  const native = 'lab+r3+thin+wide+sparse+pack+native+scale75+split+longest';
  add(
    'reuse-direct-' + scene,
    scene,
    2560,
    [
      'lab+r3+pack+native+scale75',
      native,
      native + '+spillonly',
      native + '+spillonly+slack50',
    ],
    { BIN_GPU_COMPARE: 1 }
  );
}
// Shard the longer trajectory jobs by layer and retention policy. A failed
// device allocation in one case need not invalidate other measurements.
if (process.argv.includes('--shard')) {
  const jobs = runs.splice(0);
  for (const { name, env } of jobs) {
    if (!name.startsWith('replay-')) {
      runs.push({ name, env });
      continue;
    }
    for (const k of String(env.PEEL_LAYERS).split(','))
      for (const p of env.STACK_POLICY.split(','))
        for (const s of env.STACK_SHADE.split(',')) {
          runs.push({
            name: [name, k, p, s].join('-'),
            env: { ...env, PEEL_LAYERS: k, STACK_POLICY: p, STACK_SHADE: s },
          });
        }
  }
}
const pattern = new RegExp(process.argv[2] ?? '^packing-0$');
await mkdir(root, { recursive: true });
for (const { name, env } of runs.filter((r) => pattern.test(r.name))) {
  const output = join(root, name);
  if (process.argv.includes('--list')) {
    console.log(name, env);
    continue;
  }
  const prior = await readFile(join(output, 'config.json'), 'utf8').then(
    JSON.parse,
    () => null
  );
  const done = await readFile(join(output, 'results.json'), 'utf8').then(
    JSON.parse,
    () => null
  );
  if (done?.errors?.length === 0) {
    if (JSON.stringify(env) !== JSON.stringify(prior))
      throw Error(
        'Different options for ' +
          name +
          '. Set STACK_ROOT to a new results directory.'
      );
    console.log('already complete', name);
    continue;
  }
  await mkdir(output, { recursive: true });
  await writeFile(join(output, 'progress.jsonl'), '');
  await writeFile(join(output, 'config.json'), JSON.stringify(env, null, 2));
  const log = createWriteStream(output + '.log');
  console.log(new Date().toISOString(), 'start', name);
  const child = spawn(
    process.execPath,
    ['scripts/benchmark-raster-batches.mjs'],
    {
      env: { ...process.env, ...env, RASTER_OUTPUT: output },
      windowsHide: true,
    }
  );
  child.stdout.pipe(log, { end: false });
  child.stderr.pipe(log, { end: false });
  // Windows exposes residency through adapter-wide counters. Use a separate
  // process so the sampler never inserts GPU work into the timed command stream.
  const sampler =
    env.STACK_TIMING && process.platform === 'win32'
      ? spawn(
          'powershell.exe',
          [
            '-NoProfile',
            '-NonInteractive',
            '-Command',
            `
 $ErrorActionPreference='Stop'
 while(Get-Process -Id ${child.pid} -ErrorAction SilentlyContinue){
 $adapters=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory
 foreach($a in $adapters){
 [pscustomobject]@{time=[DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds();adapter=$a.Name;dedicated=$a.DedicatedUsage;shared=$a.SharedUsage}|ConvertTo-Json -Compress
 }
 Start-Sleep -Seconds 2
 }`,
          ],
          { windowsHide: true }
        )
      : undefined;
  sampler?.stdout.pipe(createWriteStream(join(output, 'adapter.jsonl')));
  const code = await new Promise((resolve) => child.on('close', resolve));
  sampler?.kill();
  log.end();
  await appendFile(
    join(root, 'runs.jsonl'),
    JSON.stringify({ name, code, time: new Date().toISOString() }) + '\n'
  );
  if (code && process.argv.includes('--continue-on-error')) {
    process.exitCode = 1;
    continue;
  }
  if (code) throw Error('Benchmark failed. Inspect ' + output + '.log');
}
