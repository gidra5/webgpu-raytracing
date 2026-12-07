type Token = { text: string; start: number; end: number };
type Declaration = {
  name?: string;
  start: number;
  end: number;
  tokens: Token[];
  root: boolean;
};

/** Bounded, device-local caches must not retain every settings permutation. */
export class LRUCache<T> {
  private values = new Map<string, T>();
  constructor(readonly capacity: number) {}
  get(key: string) {
    const value = this.values.get(key);
    if (value !== undefined) {
      this.values.delete(key);
      this.values.set(key, value);
    }
    return value;
  }
  set(key: string, value: T) {
    this.values.delete(key);
    this.values.set(key, value);
    while (this.values.size > this.capacity)
      this.values.delete(this.values.keys().next().value!);
    return value;
  }
  clear() {
    this.values.clear();
  }
  get size() {
    return this.values.size;
  }
}

function tokenize(source: string) {
  const tokens: Token[] = [];
  let i = 0;
  while (i < source.length) {
    if (/\s/.test(source[i])) {
      i++;
      continue;
    }
    if (source.startsWith('//', i)) {
      const end = source.indexOf('\n', i + 2);
      i = end < 0 ? source.length : end + 1;
      continue;
    }
    if (source.startsWith('/*', i)) {
      i += 2;
      let depth = 1;
      while (i < source.length && depth) {
        if (source.startsWith('/*', i)) {
          depth++;
          i += 2;
        } else if (source.startsWith('*/', i)) {
          depth--;
          i += 2;
        } else i++;
      }
      if (depth) throw Error('Unterminated WGSL comment');
      continue;
    }
    const start = i;
    if (/[A-Za-z_]/.test(source[i])) {
      i++;
      while (i < source.length && /[A-Za-z_0-9]/.test(source[i])) i++;
    } else i++;
    tokens.push({ text: source.slice(start, i), start, end: i });
  }
  return tokens;
}

/** Entry-point module linker, not an optimizer: keep declarations referenced by
 * name transitively, including types, globals and workgroup attributes. Local
 * name collisions conservatively retain extra declarations. Unknown syntax
 * falls back to the complete source so native diagnostics are preserved. */
export function linkComputeModule(source: string, entryPoint: string) {
  try {
    const tokens = tokenize(source),
      declarations: Declaration[] = [];
    let i = 0;
    const balanced = (open: string, close: string) => {
      if (tokens[i]?.text !== open) throw Error('Expected ' + open);
      let depth = 0;
      do {
        const t = tokens[i++]?.text;
        if (t === open) depth++;
        else if (t === close) depth--;
        if (i > tokens.length) throw Error('Unbalanced declaration');
      } while (depth);
    };
    while (i < tokens.length) {
      const first = i;
      while (tokens[i]?.text === '@') {
        i += 2;
        if (tokens[i]?.text === '(') balanced('(', ')');
      }
      const kind = tokens[i++]?.text;
      let name: string | undefined;
      if (kind === 'fn' || kind === 'struct') {
        name = tokens[i++]?.text;
        while (i < tokens.length && tokens[i].text !== '{') i++;
        balanced('{', '}');
        if (tokens[i]?.text === ';') i++;
      } else {
        if (['const', 'override', 'alias'].includes(kind!))
          name = tokens[i]?.text;
        else if (kind === 'var') {
          if (tokens[i]?.text === '<') {
            while (i < tokens.length && tokens[i].text !== '>') i++;
            i++;
          }
          name = tokens[i]?.text;
        } else if (
          !['enable', 'requires', 'diagnostic', 'const_assert'].includes(kind!)
        )
          throw Error('Unknown WGSL declaration');
        while (i < tokens.length && tokens[i].text !== ';') i++;
        if (i >= tokens.length) throw Error('Unterminated declaration');
        i++;
      }
      declarations.push({
        name,
        start: tokens[first].start,
        end: tokens[i - 1].end,
        tokens: tokens.slice(first, i),
        root: !name || kind === 'override',
      });
    }
    const named = new Map<string, Declaration>();
    for (const d of declarations)
      if (d.name) {
        if (named.has(d.name)) throw Error('Duplicate declaration');
        named.set(d.name, d);
      }
    if (!named.has(entryPoint)) throw Error('Entry point missing');
    const kept = new Set<Declaration>();
    const pending = [
      named.get(entryPoint)!,
      ...declarations.filter((d) => d.root),
    ];
    while (pending.length) {
      const d = pending.pop()!;
      if (kept.has(d)) continue;
      kept.add(d);
      for (const t of d.tokens) {
        const dependency = named.get(t.text);
        if (dependency && !kept.has(dependency)) pending.push(dependency);
      }
    }
    return {
      code: declarations
        .filter((d) => kept.has(d))
        .map((d) => source.slice(d.start, d.end))
        .join('\n'),
      symbols: new Set([...kept].flatMap((d) => (d.name ? [d.name] : []))),
    };
  } catch {
    return { code: source, symbols: undefined };
  }
}
