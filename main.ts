// main.ts — the program the harness runs (node22). It answers every case
// in /input/cases.json (MAKEFUN_INPUT_DIR outside a container) and writes
// /output/answers.json (MAKEFUN_OUTPUT_DIR outside a container): a JSON
// array of the answers, one per case and in the cases' order. The whole
// file pipeline runs inside the native engine via runFile().

import { join } from 'node:path';
import { setFlagsFromString } from 'node:v8';

// V8's incremental marking off, set before solve.js is imported so all of its
// work runs under it (the house baseline runs with --no-incremental-marking,
// and an entry may tune V8's flags too).
setFlagsFromString('--no-incremental-marking');

/** solve.js, imported by its URL (a .js module carries no types) and typed by its contract. */
const { runFile } = (await import(new URL('./solve.js', import.meta.url).href)) as {
  runFile: (inputPath: string, outputPath: string) => number;
};

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

runFile(join(INPUT_DIR, 'cases.json'), join(OUTPUT_DIR, 'answers.json'));
