# diff-speed-01-run-20261126-muse

[![make.fun · diff-speed-01-run-20261126](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/thunderrain020/diff-speed-01-run-20261126-muse/rank.svg)](https://make.fun/bounty/diff-speed-01-run-20261126/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/thunderrain020/diff-speed-01-run-20261126-muse/reward.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)

A faster drop-in for [makefun-diff 1.0.0](https://make.fun/bounty/diff-speed-01-run-20261126)
("Diff two texts faster", $100 pot, free entry). `solve.js` returns
byte-for-byte the same patch as the reference on every case, and does it
much faster than the house baseline.

## Result

| Set | Baseline (makefun-diff 1.0.0) | This entry | V5 | V4 |
| --- | --- | --- | --- | --- |
| Kit practice, 4 cases, warm `runFile()` total CPU | ~1,700 ms | **~48 ms** (median of 7 runs) | ~46 ms | ~40 ms |
| Kit practice, 4 cases, cold `node main.ts` total CPU | — | **~320 ms** (median of 10 fresh-process runs; bare `node -e ""` ~99 ms, so ~221 ms above bare node) | ~295 ms | ~209 ms |

V6 is slower than V5 on both measures: the warm and cold targets
(<= 8 ms warm, <= 25 ms above bare node) were not met. The numbers above
are the measured result, not a claim.

Correctness: **628 cases, 0 mismatches** against the reference
(`scripts/benchmark.ts`): the 4 practice cases, 24 freshly generated cases
from the kit generator, 100 generator-like cases at 6,000-10,000 lines, and
500 adversarial fuzz cases (empty, identical, 1-line no-`\n`, `\r\n`,
deletion-vs-insertion tie-break traps, disjoint texts, repeated lines,
swaps, moved blocks). Plus **500 escape fuzz cases, 0 mismatches** on both
`run()` and `runFile()` (byte-identical to the reference answers), covering
`"`, `\`, `\\n`, `\r\n`, `\t`, `\uXXXX`, surrogate pairs (paired and lone),
`\b`, `\f`, `\/`, no trailing `\n`, and repetitive texts. Deterministic:
the practice set is byte-identical across two runs. The file pipeline
(`runFile`, `main.ts`) is also verified byte-identical on the practice set.

## Layout

- `solve.js` — the entry: ES module exporting `run(input)` and
  `runFile(inputPath, outputPath)`.
- `src/lines.js`, `src/anchors.js`, `src/myers.js`, `src/patch.js` — the
  pure-JS pipeline, used when the fast engine is unavailable.
- `src/wasm/diff_wasm.c` — the fast engine source.
- `src/wasm_bytes.js` — the built fast engine, embedded.
- `main.ts` — the harness driver: reads `/input/cases.json`, answers each
  case, writes `/output/answers.json`.
- `scripts/benchmark.ts` — fuzz + benchmark harness:
  `node scripts/benchmark.ts [kit-dir]`.

## Verify

```sh
node scripts/benchmark.ts   # 628 cases vs the reference + timing
```
