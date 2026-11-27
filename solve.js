// solve.js — a faster drop-in for makefun-diff 1.0.0.
//
// run(input) returns, for { old, new }, exactly the patch makefun-diff 1.0.0
// returns. The engine is an inline SIMD128 WebAssembly module
// (src/wasm_bytes.js, compiled from src/wasm/diff_wasm.c): it diffs
// directly on the raw JSON bytes, never unescaping or re-escaping them.
// When the module cannot load, or a case needs the exact decode path, the
// pure-JS pipeline in src/ runs instead. Either way the answer is
// byte-for-byte the reference output.

import { readFileSync, writeFileSync } from 'node:fs';

import { WASM_BASE64 } from './src/wasm_bytes.js';
import { internLines } from './src/lines.js';
import { solidAnchors } from './src/anchors.js';
import { appendSegmentRuns } from './src/myers.js';
import { buildPatch } from './src/patch.js';

/** The WASM engine, once instantiated; null when it cannot load. */
let wasm = null;
let wasmFailed = false;

function wasmEngine() {
  if (wasm !== null) return wasm;
  if (wasmFailed) return null;
  try {
    const bytes = Buffer.from(WASM_BASE64, 'base64');
    const mod = new WebAssembly.Module(bytes);
    const inst = new WebAssembly.Instance(mod, {});
    const ex = inst.exports;
    if (!ex || !ex.memory || typeof ex.run_file !== 'function') throw new Error('bad wasm exports');
    wasm = { mem: ex.memory, runFile: ex.run_file, inputPtr: ex.input_ptr, inputCap: ex.input_cap, outputPtr: ex.output_ptr, outputLen: ex.output_len };
    return wasm;
  } catch {
    wasmFailed = true;
    return null;
  }
}

/** Line count of a text: its '\n's, plus one when it is non-empty and does not end in one. */
function countLines(text) {
  if (text === '') return 0;
  let n = 0;
  for (let i = text.indexOf('\n'); i !== -1; i = text.indexOf('\n', i + 1)) n++;
  return text.endsWith('\n') ? n : n + 1;
}

/** The pure-JS pipeline. */
function runJs(old, nw) {
  const { oldParts, newParts, oldIds, newIds, oldBare, newBare, distinct } = internLines(old, nw);
  const n = oldIds.length;
  const m = newIds.length;

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && oldIds[prefix] === newIds[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && oldIds[n - 1 - suffix] === newIds[m - 1 - suffix]) suffix++;

  const a1 = n - suffix;
  const b1 = m - suffix;
  const anchors = solidAnchors(oldIds, newIds, prefix, a1, prefix, b1, distinct);

  const runs = [];
  if (prefix > 0) runs.push({ kind: 0, count: prefix });
  let pa = prefix;
  let pb = prefix;
  for (let i = 0; i < anchors.count; i++) {
    const x = anchors.xs[i];
    const y = anchors.ys[i];
    appendSegmentRuns(oldIds, newIds, pa, x, pb, y, runs);
    // The anchor line itself is kept.
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === 0) last.count += 1;
    else runs.push({ kind: 0, count: 1 });
    pa = x + 1;
    pb = y + 1;
  }
  appendSegmentRuns(oldIds, newIds, pa, a1, pb, b1, runs);
  if (suffix > 0) {
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === 0) last.count += suffix;
    else runs.push({ kind: 0, count: suffix });
  }

  // Small-input exact fallback. When the anchor script's edit distance is
  // small, the exact forward Myers on the whole middle costs ~D^2/2 node
  // steps, so run it and use its script instead — it is the reference
  // algorithm, so it cannot disagree.
  let anchorD = 0;
  for (const r of runs) if (r.kind !== 0) anchorD += r.count;
  if (anchorD <= 700) {
    const exact = [];
    if (prefix > 0) exact.push({ kind: 0, count: prefix });
    appendSegmentRuns(oldIds, newIds, prefix, a1, prefix, b1, exact);
    if (suffix > 0) {
      const last = exact[exact.length - 1];
      if (last !== undefined && last.kind === 0) last.count += suffix;
      else exact.push({ kind: 0, count: suffix });
    }
    return buildPatch(oldParts, newParts, oldBare, newBare, n, m, exact);
  }

  return buildPatch(oldParts, newParts, oldBare, newBare, n, m, runs);
}

/**
 * Run the WASM file pipeline on a JSON byte array and return the parsed
 * answers array, or null when the engine is unavailable or the case needs
 * the JS pipeline.
 */
function runWasmJson(jsonBytes) {
  const w = wasmEngine();
  if (w === null) return null;
  if (jsonBytes.length > w.inputCap()) return null;
  const mem = new Uint8Array(w.mem.buffer);
  mem.set(jsonBytes, w.inputPtr());
  const n = w.runFile(jsonBytes.length);
  if (n < 0) return null;
  const out = Buffer.from(w.mem.buffer, w.outputPtr(), w.outputLen());
  return JSON.parse(out.toString('utf8'));
}

/** makefun-diff 1.0.0's answer for one case's input, faster. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const { old, new: nw } = input;
  if (old === nw) {
    const n = countLines(old);
    return `makefun-diff/1 old=${n} new=${n} hunks=0 deleted=0 inserted=0\n`;
  }

  // One case through the same WASM file pipeline main.ts uses: the JSON
  // form is the engine's native input, so run() and runFile() agree by
  // construction. Any failure falls through to the pure-JS pipeline.
  try {
    const json = Buffer.from(JSON.stringify([{ input: { old, new: nw } }]), 'utf8');
    const answers = runWasmJson(json);
    if (answers !== null && Array.isArray(answers) && answers.length === 1 && typeof answers[0] === 'string') {
      return answers[0];
    }
  } catch {
    // Fall through to the pure-JS pipeline.
  }
  return runJs(old, nw);
}

/** The pure-JS file pipeline (fallback when the WASM engine is absent). */
function runFileJs(inputPath, outputPath) {
  const cases = JSON.parse(readFileSync(inputPath, 'utf8'));
  const answers = [];
  for (const c of cases) answers.push(run(c.input));
  writeFileSync(outputPath, JSON.stringify(answers));
  return answers.length;
}

/**
 * Answer every case in the JSON file at inputPath and write the JSON
 * array of answers to outputPath. The WASM engine does the whole file
 * when it loads; otherwise the JS pipeline above runs.
 * Returns the number of cases answered.
 */
export function runFile(inputPath, outputPath) {
  try {
    const w = wasmEngine();
    if (w !== null) {
      const buf = readFileSync(inputPath);
      if (buf.length <= w.inputCap()) {
        const mem = new Uint8Array(w.mem.buffer);
        mem.set(buf, w.inputPtr());
        const n = w.runFile(buf.length);
        if (n >= 0) {
          const out = Buffer.from(w.mem.buffer, w.outputPtr(), w.outputLen());
          writeFileSync(outputPath, out);
          return n;
        }
      }
    }
  } catch {
    // Fall through to the JS pipeline.
  }
  return runFileJs(inputPath, outputPath);
}
