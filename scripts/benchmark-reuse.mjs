const fallback = process.argv.includes('--fallback');
const small = process.argv.includes('--small');
const scene = small ? 'reference' : 'emerald-day';
Object.assign(process.env, {
  FALLBACK_LAB: fallback ? '1' : '0',
  REUSE_LAB: '1',
  RASTER_WIDTHS: small ? '512' : '1920',
  RASTER_LOCAL: '0',
  PEEL_LAYERS: '8',
  RASTER_SCENE: scene,
  STACK_REPLAY: '1',
  STACK_TIMING: '1',
  STACK_APPLICATION: '1',
  STACK_SHADE: 'diffuse',
  STACK_WARM: small ? '10' : '72',
  STACK_CYCLE: '1',
  STACK_SCALE: '0.75',
  BIN_MODES: 'baseline,A1',
  BIN_VARIANTS: 'compactStack1',
  RASTER_OUTPUT: (fallback ? '.cache/fallback-' : '.cache/reuse-') + scene,
  RASTER_PORT: small ? '3195' : '3196',
});
await import('./benchmark-raster-batches.mjs');
