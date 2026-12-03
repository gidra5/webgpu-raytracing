// Reuse the GI profiler so submission, shader and memory measurements stay comparable.
process.env.BENCH_SAMPLERS = '1';
await import('./benchmark-gi.mjs');
