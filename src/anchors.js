// src/anchors.js — exact anchor decomposition.
//
// The middle (after the common prefix/suffix) is split at anchor lines so the
// exact Myers kernel only ever sees tiny subproblems (practice set: largest
// segment 37-52 lines, largest per-segment edit distance 29-49, against
// ~27,000 lines and D ~3,800 for the whole middle).
//
// Anchors are lines unique in both texts, in their longest increasing
// subsequence — but not just any LIS. Two rules make the anchors agree with
// makefun-diff's forward greedy Myers instead of merely with *some* shortest
// script:
//
// 1. Lexicographically smallest in old order among maximum-length LISs.
//    On a swap tie (two adjacent unique lines swapped, or two blocks swapped)
//    forward Myers keeps the earlier-in-old line: the isolated swap
//    old=[A,B], new=[B,A] comes out +B, =A, -B, not -A, =B, +A. Plain
//    patience LIS keeps the later one. The lexicographic LIS is built from
//    lenFrom[] (longest increasing run starting at each pair, via a Fenwick
//    prefix-max over reversed new positions) plus a greedy earliest pick.
//
// 2. Solid runs only. An anchor is kept only if it belongs to a run of >= 2
//    consecutive anchors in both texts. Isolated anchors are the contested
//    ones: a unique line swapped with a repeated line (blank, '}', '#') is one
//    forward Myers keeps the *repeated* line in place and deletes+inserts the
//    unique one, so anchoring the unique line forces the wrong script. Those
//    regions are left inside a segment, where the exact Myers kernel decides
//    them the way forward Myers would.
//
// What the prompt calls a "strict bridge" (no line of the prefix appearing in
// the suffix, literally) gives 0-2 bridges on the practice set: repeated
// lines appear everywhere, so the literal condition never holds. The LIS +
// solid-run rule above is what actually decomposes these texts, and it is
// verified byte-for-byte against the reference on the practice set, on
// freshly generated sets, and on 500 adversarial fuzz cases
// (scripts/benchmark.ts).
//
// Returns the solid anchors as parallel Int32Arrays of absolute old/new line
// indices, in increasing order.

// Scratch, grown as needed and reused across run() calls (single-threaded,
// sequential) so a case allocates no large typed arrays of its own.
let cntA = new Int32Array(1024);
let cntB = new Int32Array(1024);
let posB = new Int32Array(1024);
let px = new Int32Array(1024);
let py = new Int32Array(1024);
let bit = new Int32Array(1024);
let lenFrom = new Int32Array(1024);
let lx = new Int32Array(1024);
let ly = new Int32Array(1024);
let sx = new Int32Array(1024);
let sy = new Int32Array(1024);

function grow(arr, need) {
  if (arr.length >= need) return arr;
  let cap = arr.length;
  while (cap < need) cap <<= 1;
  return new arr.constructor(cap);
}

/**
 * Solid anchors of oldIds[a0..a1) against newIds[b0..b1).
 * Counts and positions are over the middle slices only.
 */
export function solidAnchors(oldIds, newIds, a0, a1, b0, b1, distinct) {
  const n = a1 - a0;
  const m = b1 - b0;
  if (n === 0 || m === 0 || distinct === 0) return { xs: sx.subarray(0, 0), ys: sy.subarray(0, 0), count: 0 };

  cntA = grow(cntA, distinct);
  cntB = grow(cntB, distinct);
  posB = grow(posB, distinct);
  cntA.fill(0, 0, distinct);
  cntB.fill(0, 0, distinct);
  posB.fill(-1, 0, distinct);
  for (let i = 0; i < n; i++) cntA[oldIds[a0 + i]]++;
  for (let j = 0; j < m; j++) {
    const id = newIds[b0 + j];
    cntB[id]++;
    if (cntB[id] === 1) posB[id] = j;
  }
  // Unique pairs, in old order. (A pair's new position is unique because the
  // line occurs once in new; posB holds it.)
  const maxPairs = n < m ? n : m;
  px = grow(px, maxPairs);
  py = grow(py, maxPairs);
  let np = 0;
  for (let x = 0; x < n; x++) {
    const id = oldIds[a0 + x];
    if (cntA[id] === 1 && cntB[id] === 1) {
      px[np] = x;
      py[np] = posB[id];
      np++;
    }
  }
  if (np === 0) return { xs: sx.subarray(0, 0), ys: sy.subarray(0, 0), count: 0 };

  // lenFrom[i]: longest increasing run starting at pair i (y strictly
  // increasing, x increasing by construction). Fenwick prefix-max over
  // reversed y: idx(y) = m - y, and y' > y iff idx(y') < idx(y).
  bit = grow(bit, m + 2);
  bit.fill(0, 0, m + 2);
  lenFrom = grow(lenFrom, np);
  let maxLen = 0;
  for (let i = np - 1; i >= 0; i--) {
    const idx = m - py[i];
    let best = 0;
    let q = idx - 1;
    while (q > 0) {
      if (bit[q] > best) best = bit[q];
      q -= q & -q;
    }
    const L = best + 1;
    lenFrom[i] = L;
    if (L > maxLen) maxLen = L;
    let u = idx;
    while (u <= m + 1) {
      if (L > bit[u]) bit[u] = L;
      u += u & -u;
    }
  }

  // Greedy earliest pick: the lexicographically smallest (in old order)
  // maximum-length increasing subsequence.
  lx = grow(lx, maxLen);
  ly = grow(ly, maxLen);
  let prevY = -1;
  let remaining = maxLen;
  let nl = 0;
  for (let i = 0; i < np && remaining > 0; i++) {
    if (py[i] > prevY && lenFrom[i] === remaining) {
      lx[nl] = px[i];
      ly[nl] = py[i];
      nl++;
      prevY = py[i];
      remaining--;
    }
  }

  // Solid runs only: keep an anchor when its predecessor or its successor in
  // the LIS is consecutive in both texts.
  sx = grow(sx, nl);
  sy = grow(sy, nl);
  let ns = 0;
  for (let i = 0; i < nl; i++) {
    const solid =
      (i > 0 && lx[i - 1] === lx[i] - 1 && ly[i - 1] === ly[i] - 1) ||
      (i + 1 < nl && lx[i + 1] === lx[i] + 1 && ly[i + 1] === ly[i] + 1);
    if (solid) {
      sx[ns] = a0 + lx[i];
      sy[ns] = b0 + ly[i];
      ns++;
    }
  }
  return { xs: sx.subarray(0, ns), ys: sy.subarray(0, ns), count: ns };
}
