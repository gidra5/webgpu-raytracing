// Isolated classifier sweep. Never overrides normal renderer pipelines.
const reuse = process.argv.includes('--reuse');
const production = reuse || process.argv.includes('--production');
const inline = process.argv.includes('--inline');
const native = process.argv.includes('--native') || inline;
const guards = process.argv.includes('--guards');
Object.assign(process.env, {
  COVERAGE_SWEEP: native && !inline ? '0' : '1',
  COVERAGE_REUSE: reuse ? '1' : '0',
  COVERAGE_INLINE: inline ? '1' : '0',
  COVERAGE_PRODUCTION: production ? '1' : '0',
  COVERAGE_GUARDS: guards ? '1' : '0',
  RASTER_WIDTHS: '1920',
  RASTER_LOCAL: '0',
  PEEL_LAYERS: '8',
  RASTER_SCENE: 'emerald-day',
  STACK_REPLAY: '1',
  STACK_TIMING: '1',
  STACK_APPLICATION: '1',
  STACK_WARM: '72',
  STACK_CYCLE: '1',
  STACK_SCALE: '0.75',
  BIN_MODES: 'baseline,A1',
  BIN_VARIANTS: 'compactStack1',
  RASTER_OUTPUT: reuse
    ? '.cache/coverage-reuse'
    : native
      ? inline
        ? '.cache/coverage-inline'
        : '.cache/coverage-native'
      : production
        ? '.cache/coverage-production'
        : guards
          ? '.cache/coverage-guards'
          : '.cache/coverage-sweep',
  RASTER_PORT: '3193',
});
await import('./benchmark-raster-batches.mjs');
