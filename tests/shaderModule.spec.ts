import { expect, it } from 'vitest';
import { linkComputeModule, LRUCache } from '../src/shaderModule';

it('keeps transitive functions, structs, array dimensions, globals and attributes for one entry point', () => {
  const source = `enable f16;
    const N=4u;const UNUSED=17.;
    struct Data {values:array<u32,N>}
    @group(0) @binding(0) var<storage,read_write> data:Data;
    @group(0) @binding(1) var<uniform> lighting:f32;
    fn helper()->u32{return N;}
    fn shaded()->f32{return lighting*UNUSED;}
    /* { fn fake(){ /* nested } */ } */
    @compute @workgroup_size(N) fn cache(){data.values[0]=helper();}
    @compute @workgroup_size(1) fn trace(){data.values[0]=u32(shaded());}`;
  const cache = linkComputeModule(source, 'cache');
  expect(cache.code).toContain('workgroup_size(N)');
  expect(cache.code).toContain('struct Data');
  expect(cache.code).toContain('enable f16;');
  expect(cache.code).toContain('fn helper');
  expect(cache.code).not.toContain('fn trace');
  expect(cache.code).not.toContain('fn shaded');
  expect(cache.code).not.toContain('lighting');
  expect(cache.code).not.toContain('UNUSED');
  expect(cache.symbols?.has('data')).toBe(true);
  expect(
    linkComputeModule(source.replace('UNUSED=17.', 'UNUSED=91.'), 'cache').code
  ).toBe(cache.code);
  expect(linkComputeModule(source, 'trace').code).toContain('lighting');
});
it('preserves specialization overrides and assertions, and passes malformed modules to native diagnostics', () => {
  const source =
    'override unused:u32=2;const N=4;const_assert N>0;@compute @workgroup_size(1) fn main(){}';
  expect(linkComputeModule(source, 'main').code).toContain('override unused');
  expect(linkComputeModule(source, 'main').code).toContain('const N');
  const malformed = '@compute @workgroup_size(1) fn main(){';
  expect(linkComputeModule(malformed, 'main')).toEqual({
    code: malformed,
    symbols: undefined,
  });
  expect(linkComputeModule(source, 'missing')).toEqual({
    code: source,
    symbols: undefined,
  });
  const unknown = 'future_syntax something;' + source;
  expect(linkComputeModule(unknown, 'main')).toEqual({
    code: unknown,
    symbols: undefined,
  });
});
it('bounds variant retention and updates recency when a pipeline is reused', () => {
  const cache = new LRUCache<number>(2);
  cache.set('a', 1);
  cache.set('b', 2);
  expect(cache.get('a')).toBe(1);
  cache.set('c', 3);
  expect(cache.get('b')).toBeUndefined();
  expect(cache.get('a')).toBe(1);
  expect(cache.size).toBe(2);
  cache.clear();
  expect(cache.size).toBe(0);
});
