// scripts/benchmark.ts — fuzz-testing and benchmark harness.
//
// Usage: node scripts/benchmark.ts [kit-dir]
//   kit-dir defaults to the downloaded diff-speed kit in ~/workspace/makefun-auto.
// Checks, against vendor makefun-diff 1.0.0 from the kit:
//   1. all practice cases (byte-for-byte),
//   2. 24 freshly generated cases (the kit generator's own draw, new seeds),
//   3. 500 random/adversarial fuzz cases (empty, identical, 1-line no-'\n',
//      '\r\n', deletion-vs-insertion tie-break traps, disjoint texts,
//      repeated identical lines, swaps, moved blocks),
// then measures CPU time across the 4-case practice set (warmup + repeated
// runs) for this entry vs the baseline, against the 110 ms #1 target.
// Exits non-zero on the first mismatch.

import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { pathToFileURL } from 'node:url';
import { run } from '../solve.js';

const KIT =
  process.argv[2] ??
  '/home/hatch/workspace/makefun-auto/diff-speed-01-run-20261126-kit/diff-speed-01-run-20261126-kit';

const vendor = (await import(pathToFileURL(`${KIT}/baselines/makefun-diff/vendor/makefun-diff/index.js`).href)) as {
  diffPatch: (input: unknown) => string;
};
const ref = vendor.diffPatch;

let checked = 0;
let mismatches = 0;

function check(name: string, input: { old: string; new: string }): void {
  checked++;
  const mine = run(input);
  const want = ref(input);
  if (mine !== want) {
    mismatches++;
    let i = 0;
    while (i < Math.min(mine.length, want.length) && mine[i] === want[i]) i++;
    console.log(`MISMATCH ${name} at ${i}`);
    console.log('  input:', JSON.stringify(input).slice(0, 600));
    console.log('  mine:', JSON.stringify(mine.slice(Math.max(0, i - 60), i + 120)));
    console.log('  ref :', JSON.stringify(want.slice(Math.max(0, i - 60), i + 120)));
    if (mismatches >= 3) {
      console.log('too many mismatches, stopping');
      process.exit(1);
    }
  }
}

// 1. Practice cases.
const practice = JSON.parse(readFileSync(`${KIT}/practice/input/cases.json`, 'utf8')) as {
  id: string;
  input: { old: string; new: string };
}[];
const expected = JSON.parse(readFileSync(`${KIT}/practice/reference/expected.json`, 'utf8')) as {
  cases: { id: string; output: string }[];
};
for (let i = 0; i < practice.length; i++) {
  check(`practice/${practice[i]!.id}`, practice[i]!.input);
  if (run(practice[i]!.input) !== expected.cases[i]!.output) {
    console.log(`practice/${practice[i]!.id}: differs from expected.json`);
    process.exit(1);
  }
}
console.log(`practice: ${practice.length}/${practice.length} byte-identical`);

// 2. Freshly generated cases (the kit generator, new seeds).
const { streamFor } = (await import(pathToFileURL(`${KIT}/program/generator/rng.ts`).href)) as {
  streamFor: (seed: string, label: string, index: number) => unknown;
};
const { generate } = (await import(pathToFileURL(`${KIT}/program/generator/subject/diff-pairs.mjs`).href)) as {
  generate: (rng: unknown, index: number) => { old: string; new: string };
};
let gen = 0;
for (let s = 0; s < 3; s++) {
  const seed = createHash('sha256').update(`diff-bench-seed-${s}`).digest('hex');
  for (let i = 0; i < 8; i++) {
    check(`generated/seed${s}-idx${i}`, generate(streamFor(seed, 'case', i), i));
    gen++;
  }
}
console.log(`generated: ${gen} cases checked`);

// 3. Fuzz: 500 random/adversarial cases.
let rngState = 0x12345678;
const rnd = (): number => {
  rngState ^= rngState << 13;
  rngState ^= rngState >>> 17;
  rngState ^= rngState << 5;
  return (rngState >>> 0) / 2 ** 32;
};
const pick = <T,>(xs: readonly T[]): T => xs[Math.floor(rnd() * xs.length)]!;
const ALPHABET = ['', '', '}', '  }', '    }', '#', '---', 'end', 'a', 'b', 'x', 'y', 'foo bar', '    return;', '  break;', 'a\r', 'b\r', 'ka lo mi', '};'];
function randomText(nlines: number, bare: boolean, crlf: boolean): string {
  const lines: string[] = [];
  for (let i = 0; i < nlines; i++) {
    let l = pick(ALPHABET);
    if (crlf && rnd() < 0.9) l += '\r';
    lines.push(l);
  }
  if (lines.length === 0) return '';
  const t = lines.join('\n');
  return bare ? t : t + '\n';
}
function mutate(lines: string[]): string[] {
  const out = [...lines];
  const ops = 1 + Math.floor(rnd() * 4);
  for (let k = 0; k < ops; k++) {
    const op = Math.floor(rnd() * 6);
    if (out.length === 0) {
      out.push(pick(ALPHABET));
      continue;
    }
    const at = Math.floor(rnd() * out.length);
    if (op === 0) out[at] = pick(ALPHABET); // replace
    else if (op === 1) out.splice(at, 1); // delete
    else if (op === 2) out.splice(at, 0, pick(ALPHABET)); // insert
    else if (op === 3) out.splice(at, 0, out[at]!); // duplicate
    else if (op === 4 && at + 1 < out.length) {
      // swap adjacent (the tie-break trap)
      [out[at], out[at + 1]] = [out[at + 1]!, out[at]!];
    } else if (op === 5 && out.length > 4) {
      // move a block
      const len = 1 + Math.floor(rnd() * 3);
      const from = Math.floor(rnd() * (out.length - len));
      const block = out.splice(from, len);
      const to = Math.floor(rnd() * (out.length + 1));
      out.splice(to, 0, ...block);
    }
  }
  return out;
}
const EDGE: { old: string; new: string }[] = [
  { old: '', new: '' },
  { old: '', new: 'a\n' },
  { old: 'a\n', new: '' },
  { old: '\n', new: '\n' },
  { old: '\n', new: '' },
  { old: 'a', new: 'a' },
  { old: 'a', new: 'b' },
  { old: 'a\n', new: 'a' },
  { old: 'a', new: 'a\n' },
  { old: 'x\nx\nx\n', new: 'x\nx\n' },
  { old: 'a\r\nb\r\n', new: 'a\nb\r\n' },
  { old: '}\n}\n}\n', new: '}\n}\n' },
  { old: 'A\nB\n', new: 'B\nA\n' },
  { old: 'A\nB\nC\n', new: 'C\nB\nA\n' },
  { old: '\n\n\n', new: '\n\n' },
  { old: 'a\nb\n', new: 'b\na\n' },
];
for (let i = 0; i < EDGE.length; i++) check(`edge/${i}`, EDGE[i]!);
for (let i = 0; i < 500 - EDGE.length; i++) {
  const n = Math.floor(rnd() * 60);
  const crlf = rnd() < 0.2;
  const oldText = randomText(n, rnd() < 0.3, crlf);
  const oldLines = oldText === '' ? [] : oldText.split('\n').slice(0, -1).concat(oldText.endsWith('\n') ? [] : [oldText.split('\n').at(-1)!]);
  const newLines = mutate(oldLines);
  const newBare = rnd() < 0.3;
  const newText = newLines.length === 0 ? '' : newLines.join('\n') + (newBare ? '' : '\n');
  check(`fuzz/${i}`, { old: oldText, new: newText });
}
console.log(`fuzz: ${500} cases checked`);

// 3b. Generator-like fuzz: 100 cases at 6,000-10,000 lines, built the way the
// kit generator builds them (same vocabulary and repeated lines, same edit
// mix: replace/delete/insert/double/swap/move blocks/grow-shrink runs), so
// their edit distance (D ~850-1,700) stays above the small-input fallback
// threshold and the anchor path itself is exercised at scale.
const { WORDS, REPEATED } = (await import(pathToFileURL(`${KIT}/program/generator/subject/diff-pairs.mjs`).href)) as {
  WORDS: readonly string[];
  REPEATED: readonly string[];
};
const ENDINGS = ['', ';', ';', ',', '.', ' {', ':', ')', ' =>'];
function genFreshLine(): string {
  if (rnd() < 0.25) return pick(REPEATED);
  const nw = 2 + Math.floor(rnd() * 8);
  let s = '  '.repeat(Math.floor(rnd() * 5)) + pick(WORDS);
  for (let i = 1; i < nw; i++) s += (rnd() < 0.15 ? '_' : ' ') + pick(WORDS);
  return s + pick(ENDINGS);
}
for (let g = 0; g < 100; g++) {
  const total = 6000 + Math.floor(rnd() * 4000);
  const oldLines: string[] = [];
  while (oldLines.length < total) {
    if (oldLines.length > 0 && rnd() < 1 / 800) {
      const pattern = Array.from({ length: 1 + Math.floor(rnd() * 3) }, () => pick(REPEATED));
      const times = 4 + Math.floor(rnd() * 9);
      for (let t = 0; t < times; t++) oldLines.push(...pattern);
    } else oldLines.push(genFreshLine());
  }
  oldLines.length = total;
  const target = 1200 + Math.floor(rnd() * 800);
  const neu: string[] = [];
  for (let i = 0; i < oldLines.length; i++) {
    if (rnd() >= 0.05) {
      neu.push(oldLines[i]!);
      continue;
    }
    const op = Math.floor(rnd() * 10);
    if (op <= 3) {
      neu.push(genFreshLine());
      if (rnd() < 0.3) neu.push(genFreshLine());
    } else if (op <= 5) {
      i += Math.floor(rnd() * 3);
    } else if (op <= 7) {
      const nn = 1 + Math.floor(rnd() * 3);
      for (let t = 0; t < nn; t++) neu.push(genFreshLine());
      neu.push(oldLines[i]!);
    } else if (op === 8) {
      neu.push(oldLines[i]!, oldLines[i]!);
    } else if (i + 1 < oldLines.length) {
      neu.push(oldLines[i + 1]!, oldLines[i]!);
      i += 1;
    } else neu.push(oldLines[i]!);
  }
  let moved = 0;
  const moveBudget = Math.round(target / 6);
  while (moved < moveBudget && neu.length > 100) {
    const len = Math.min(4 + Math.floor(rnd() * 27), moveBudget - moved + 4);
    const from = Math.floor(rnd() * (neu.length - len));
    const block = neu.splice(from, len);
    const span = (50 + Math.floor(rnd() * 1950)) * (rnd() < 0.5 ? 1 : -1);
    const to = Math.max(0, Math.min(neu.length, from + span));
    neu.splice(to, 0, ...block);
    moved += len;
  }
  const crlf = g % 5 === 0;
  const oldBare = g % 4 === 1 || g % 4 === 3;
  const newBare = g % 4 === 2 || g % 4 === 3;
  const ending = (lines: string[], flip: number): string[] =>
    crlf ? lines.map((l) => (rnd() < flip ? l : `${l}\r`)) : lines;
  const text = (lines: string[], bare: boolean): string => {
    if (!bare) return `${lines.join('\n')}\n`;
    if (lines[lines.length - 1] === '') lines[lines.length - 1] = 'end';
    return lines.join('\n');
  };
  check(`genlike/${g}`, { old: text(ending(oldLines, 0.002), oldBare), new: text(ending(neu, 0.004), newBare) });
}
console.log('genlike: 100 cases checked');

// Determinism: run the practice set twice, outputs must be identical.
const once = practice.map((c) => run(c.input));
const twice = practice.map((c) => run(c.input));
if (once.some((o, i) => o !== twice[i])) {
  console.log('NON-DETERMINISTIC');
  process.exit(1);
}
console.log('determinism: practice set byte-identical across two runs');

// 4. Benchmark: warmup + repeated runs over the 4 practice cases.
function timeIt(fn: (input: { old: string; new: string }) => string, reps: number): number[] {
  const out: number[] = [];
  for (let r = 0; r < reps; r++) {
    const t0 = process.hrtime.bigint();
    for (const c of practice) fn(c.input);
    out.push(Number(process.hrtime.bigint() - t0) / 1e6);
  }
  return out;
}
timeIt(run, 1);
const mineTimes = timeIt(run, 5);
const refTimes = timeIt(ref, 3);
const median = (xs: number[]): number => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;
console.log(`benchmark (4 practice cases, total ms): mine ${mineTimes.map((x) => x.toFixed(1)).join(', ')} median ${median(mineTimes).toFixed(1)}`);
console.log(`benchmark: baseline ${refTimes.map((x) => x.toFixed(1)).join(', ')} median ${median(refTimes).toFixed(1)}`);
console.log(`speedup vs baseline: ${(median(refTimes) / median(mineTimes)).toFixed(1)}x; #1 target 110 ms`);

console.log(`\nTOTAL: ${checked} cases checked, ${mismatches} mismatches`);
if (mismatches > 0) process.exit(1);
