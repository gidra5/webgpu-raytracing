/** Generate a partition point: count the leading entries for which before is
 * true. The predicate must be monotone (true, then false); result is in [0,count].
 * Saturated CDF callers search the first N-1 entries. Saturated predecessor
 * callers search the last N-1 entries. Exact lower bounds search all N entries.
 *
 * Numeric sizes unroll at shader creation. Runtime sizes are evaluated once;
 * their loop is uniform when the supplied count is uniform. Empty searches
 * perform no loads. Clamp each probe before evaluating its predicate, because
 * select evaluates both value operands. */
export function partitionPointWGSL(
  count: number | string,
  before: (index: string) => string,
  result = 'low'
) {
  if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(result))
    throw new Error('Invalid search result identifier');
  const prefix = result + '_search_',
    probe = prefix + 'probe',
    index = prefix + 'index',
    accepted = prefix + 'before';
  const stepCode = (step: string, limit?: string) => `
    let ${probe}=${limit ? `min(${result}+${step},${limit})` : `${result}+${step}`};
    let ${index}=${probe}-1u;
    let ${accepted}=${before(index)};
    ${result}=select(${result},${probe},${accepted});`;
  const declaration = `var ${result}=0u;\n`;
  if (typeof count === 'number') {
    if (!Number.isSafeInteger(count) || count < 0 || count > 0xffffffff)
      throw new Error('Search count must fit u32');
    if (!count) return declaration;
    const first = 2 ** Math.floor(Math.log2(count));
    let code = declaration;
    for (let step = first; step >= 1; step /= 2) {
      // Earlier probes set only higher bits. When their largest possible
      // candidate fits, this probe needs neither a clamp nor a range check.
      const limit = 2 * first - step <= count ? undefined : `${count}u`;
      code += `{${stepCode(`${step}u`, limit)}\n}\n`;
    }
    return code;
  }
  if (!count.trim()) throw new Error('Search count expression is empty');
  const size = prefix + 'count',
    step = prefix + 'step';
  return `${declaration}{
    let ${size}=${count};
    if (${size}>0u) {
      for(var ${step}=1u<<(31u-countLeadingZeros(${size}));${step}>0u;${step}>>=1u){
        ${stepCode(step, size)}
      }
    }
  }\n`;
}
