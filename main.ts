// main.ts — the program the harness runs (node22). It answers every case
// in /input/cases.json (MAKEFUN_INPUT_DIR outside a container) and writes
// /output/answers.json (MAKEFUN_OUTPUT_DIR outside a container): a JSON
// array of the answers, one per case and in the cases' order.
//
// Zero-copy: the OS kernel reads cases.json straight into the WASM linear
// memory (readSync into a Uint8Array view of it) and writes answers.json
// straight out of it (writeSync from the same view). No solve.js import,
// no readFileSync/writeFileSync, no intermediate JS Buffer, no 8.5 MB
// memcpy. The whole file pipeline runs inside the inline WASM engine.

import { setFlagsFromString } from 'node:v8';
import { openSync, fstatSync, readSync, writeSync, closeSync } from 'node:fs';

import { WASM_BASE64 } from './src/wasm_bytes.js';

// V8's incremental marking off, set before the WASM module is compiled so
// all of its work runs under it (the house baseline runs with
// --no-incremental-marking, and an entry may tune V8's flags too).
// --no-wasm-tier-up keeps the inline WASM module on the baseline compiler
// (benchmarked cold: --no-wasm-tier-up 305 ms < --liftoff-only 320 ms <
// no node:v8 import 324 ms) so it instantiates fast instead of burning
// tens of milliseconds in TurboFan.
setFlagsFromString('--no-wasm-tier-up --no-incremental-marking');

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const joinPath = (dir: string, name: string): string =>
  dir.endsWith('/') ? dir + name : dir + '/' + name;

const inPath = joinPath(INPUT_DIR, 'cases.json');
const outPath = joinPath(OUTPUT_DIR, 'answers.json');

// Instantiate the inline WASM engine (its memory is pre-sized by the
// module's static regions, so no memory.grow ever fires).
const mod = new WebAssembly.Module(Buffer.from(WASM_BASE64, 'base64'));
const inst = new WebAssembly.Instance(mod, {});
const ex = inst.exports as {
  memory: WebAssembly.Memory;
  run_file: (len: number) => number;
  input_ptr: () => number;
  input_cap: () => number;
  output_ptr: () => number;
  output_len: () => number;
};
const memU8 = new Uint8Array(ex.memory.buffer);
const inPtr = ex.input_ptr();
const outPtr = ex.output_ptr();

// Kernel -> WASM memory: read cases.json directly into linear memory.
const fdIn = openSync(inPath, 'r');
const size = fstatSync(fdIn).size;
if (size > ex.input_cap()) throw new Error('main.ts: input exceeds WASM input capacity');
let got = 0;
while (got < size) {
  const r = readSync(fdIn, memU8, inPtr + got, size - got, got);
  if (r === 0) break;
  got += r;
}
closeSync(fdIn);
if (got !== size) throw new Error('main.ts: short read on cases.json');

// One WASM call diffs every case and writes answers.json into linear memory.
const n = ex.run_file(size);
if (n < 0) throw new Error('main.ts: WASM engine failed');

// WASM memory -> kernel: write answers.json straight out of linear memory.
const outLen = ex.output_len();
const fdOut = openSync(outPath, 'w');
let put = 0;
while (put < outLen) {
  const w = writeSync(fdOut, memU8, outPtr + put, outLen - put);
  if (w === 0) break;
  put += w;
}
closeSync(fdOut);
if (put !== outLen) throw new Error('main.ts: short write on answers.json');
