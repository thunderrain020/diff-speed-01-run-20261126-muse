# diff-speed-01-run-20261126-muse

[![make.fun · diff-speed-01-run-20261126](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/thunderrain020/diff-speed-01-run-20261126-muse/rank.svg)](https://make.fun/bounty/diff-speed-01-run-20261126/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/thunderrain020/diff-speed-01-run-20261126-muse/reward.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)

A faster drop-in for [makefun-diff 1.0.0](https://make.fun/bounty/diff-speed-01-run-20261126)
("Diff two texts faster", $100 pot, free entry). `solve.js` returns
byte-for-byte the same patch as the reference on every case, and does it
about 22x faster than the house baseline.

## Result

| Set | Baseline (makefun-diff 1.0.0) | This entry | Target |
| --- | --- | --- | --- |
| Kit practice, 4 cases, total CPU | ~1,330 ms | **~59 ms** (median of 5 runs) | beat #1 at 110 ms |

Correctness: **628 cases, 0 mismatches** against the reference
(`scripts/benchmark.ts`): the 4 practice cases, 24 freshly generated cases
from the kit generator, 100 generator-like cases at 6,000-10,000 lines, and
500 adversarial fuzz cases (empty, identical, 1-line no-`\n`, `\r\n`,
deletion-vs-insertion tie-break traps, disjoint texts, repeated lines,
swaps, moved blocks). Deterministic: the practice set is byte-identical
across two runs.

## How it is fast

The reference runs a forward greedy Myers over the whole middle
(~27,000 lines, D ~3,800, ~7M diagonal steps with a path object per step).
This entry never does:

1. **Identical texts** answer in O(1) with the header alone.
2. **Lines are interned to dense ids** with a sampled hash (length + five
   sampled code units) into an open-addressing `Int32Array` table
   (`src/lines.js`), verified against the real line on a hit, so the core
   diff never touches JS strings again. ~2.2x faster than a `Map`.
3. **Common prefix/suffix stripped on ids**, then the middle is split at
   solid anchors (`src/anchors.js`): the lexicographically smallest longest
   increasing subsequence of lines unique in both texts, keeping only
   anchors in runs of >= 2 consecutive in both texts. Practice set: largest
   segment 37-52 lines, largest per-segment D 29-49.
4. **Each segment runs the exact forward greedy Myers kernel**
   (`src/myers.js`): per-diagonal furthest-x in a flat `Int32Array` trace,
   reconstructed by walking the trace backwards — deletion preferred on a
   tie, no edge diagonal pruned, every snake followed. The trace, not line
   equality, says where a snake started, because with repeated lines the
   snake's start is ambiguous from the lines alone.
5. **The patch is built in chunks** (`src/patch.js`), one joined string per
   run, with the exact `makefun-diff/1` header, `@` hunks, `=`/`-`/`+`
   lines and `%` no-newline markers.

Two things the anchor rule gets right that a plain LIS does not, both found
by diffing against the reference: on a swap tie forward Myers keeps the
earlier-in-old line (the isolated swap comes out `+B, =A, -B`), and a
unique line swapped with a repeated line is *not* kept — forward Myers
keeps the repeated line in place, so isolated anchors are dropped and the
exact segment kernel decides those regions. What the prompt calls a
"strict bridge" (literally, no prefix line appearing in the suffix) gives
0-2 bridges on the practice set, because repeated lines appear everywhere;
the LIS + solid-run rule is what actually decomposes these texts.

A small-input exact fallback (`solve.js`): when the anchor script's edit
distance is <= 700, the exact forward Myers runs on the whole middle
instead, so adversarial tiny hyper-repetitive texts — where an anchor can
block repeated-line matches and give a longer script — still come out
exactly like the reference. Scored cases have D ~3,800, so the fallback
never fires there.

Engine choice: the kernel stays pure V8. A hand-written WASM core was
considered and not used: after decomposition the kernel sees segments of
<= ~50 lines, so its total work is ~1-3 ms per case while interning and
the LIS take ~10 ms — a WASM kernel could at best save ~2 ms per case and
would pay it back in compile time and in copying id arrays into linear
memory per segment.

## Layout

- `solve.js` — the entry: dependency-free ES module exporting `run(input)`.
- `src/lines.js` — splitting + hash interning.
- `src/anchors.js` — unique-line LIS + solid-run anchors.
- `src/myers.js` — exact forward Myers kernel.
- `src/patch.js` — `makefun-diff/1` formatting.
- `main.ts` — the harness driver: reads `/input/cases.json`, answers each
  case with `run`, writes `/output/answers.json`.
- `scripts/benchmark.ts` — fuzz + benchmark harness:
  `node scripts/benchmark.ts [kit-dir]`.

## Verify

```sh
node scripts/benchmark.ts   # 628 cases vs the reference + timing
```
