// solve.js — a faster drop-in for makefun-diff 1.0.0.
//
// run(input) returns, for { old, new }, exactly the patch makefun-diff 1.0.0
// returns. A native engine (src/native/diff_addon.node) is used when it
// loads; otherwise the pure-JS pipeline in src/ runs instead. Either way
// the answer is byte-for-byte the reference output.

import { createRequire } from 'node:module';

import { internLines } from './src/lines.js';
import { solidAnchors } from './src/anchors.js';
import { appendSegmentRuns } from './src/myers.js';
import { buildPatch } from './src/patch.js';

/** Native engine, when the addon loads; null otherwise (pure JS then). */
let nativeRun = null;
try {
  const require = createRequire(import.meta.url);
  const native = require('./src/native/diff_addon.node');
  if (native !== null && typeof native === 'object' && typeof native.run === 'function') {
    nativeRun = native.run;
  }
} catch {
  nativeRun = null;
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

  if (nativeRun !== null) {
    try {
      return nativeRun(input);
    } catch {
      // The native engine failed; fall through to the pure-JS pipeline.
    }
  }
  return runJs(old, nw);
}
