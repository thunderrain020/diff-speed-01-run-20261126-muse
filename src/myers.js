// src/myers.js — the exact forward greedy Myers kernel.
//
// This is makefun-diff's search, not a heuristic variant: for d = 0, 1, 2, ...
// and each diagonal k = x - y from -d to d in steps of 2, the furthest point a
// path of d edits reaches on k is one old line past the furthest (d-1)-point
// on k-1 (a deletion) or one new line past the furthest (d-1)-point on k+1
// (an insertion), whichever lies further into the old text, and the deletion
// when both reach the same point; no move past either text's end, no edge
// diagonal pruned, every equal-line snake followed as far as it goes; the
// first path to reach both ends is the script.
//
// The reference keeps a path object per diagonal (jsdiff's addToPath /
// extractCommon). This kernel keeps only the furthest x per diagonal in a
// flat Int32Array trace — row d starts at index d*d and holds 2d+1 entries —
// and reconstructs the script by walking the trace backwards. The backward
// walk reads the landing point straight from the trace (never by retracting
// along equal lines: with repeated lines the snake's start is ambiguous from
// the lines alone, and retracting by equality picks the wrong step).
//
// Runs are appended straight into the caller's runs list (kind 0 keep,
// 1 delete, 2 insert, merged with a same-kind run before them), so a segment
// costs no intermediate array. Fast paths cover the segments this entry
// actually sees most: empty on one side, or identical.
//
// Engine choice (prompt step 1.3): this is the pure-V8 engine. A hand-written
// WASM core was considered and not used: after anchor decomposition the
// kernel sees segments of <= ~50 lines with D <= ~50, so its total work is
// ~1-3 ms per case while interning and the LIS take ~10-15 ms — a WASM kernel
// could at best save ~2 ms per case and would pay it back in compile time and
// in copying the id arrays into linear memory per segment. The kernel stays
// in JS, where the trace buffer is reused across segments and cases.

// Reusable trace buffer (row d at offset d*d, length 2d+1; total (D+1)^2).
let traceBuf = new Int32Array(65536);

function ensureTrace(need) {
  if (need <= traceBuf.length) return;
  let cap = traceBuf.length;
  while (cap < need) cap <<= 1;
  traceBuf = new Int32Array(cap);
}

function pushRun(runs, kind, count) {
  if (count <= 0) return;
  const last = runs[runs.length - 1];
  if (last !== undefined && last.kind === kind) last.count += count;
  else runs.push({ kind, count });
}

/**
 * Append the exact forward-Myers runs of oldIds[a0..a1) into newIds[b0..b1).
 */
export function appendSegmentRuns(oldIds, newIds, a0, a1, b0, b1, runs) {
  const N = a1 - a0;
  const M = b1 - b0;
  if (N === 0) {
    pushRun(runs, 2, M);
    return;
  }
  if (M === 0) {
    pushRun(runs, 1, N);
    return;
  }
  // Identical segment: one keep run, no search. (Same length is required:
  // a longer side still has lines left over after the shared prefix.)
  if (N === M) {
    let equal = true;
    for (let i = 0; i < N; i++) {
      if (oldIds[a0 + i] !== newIds[b0 + i]) {
        equal = false;
        break;
      }
    }
    if (equal) {
      pushRun(runs, 0, N);
      return;
    }
  }

  const snake = (x, y) => {
    while (x < N && y < M && oldIds[a0 + x] === newIds[b0 + y]) {
      x++;
      y++;
    }
    return x;
  };

  // Forward search, storing each row's furthest x.
  let D = -1;
  const v0 = snake(0, 0);
  ensureTrace(1);
  traceBuf[0] = v0;
  if (v0 === N && v0 === M) D = 0;
  for (let d = 1; D < 0 && d <= N + M; d++) {
    const prevOff = (d - 1) * (d - 1);
    const curOff = d * d;
    ensureTrace(curOff + 2 * d + 1);
    let done = false;
    for (let k = -d, ki = 0; k <= d; k += 2, ki++) {
      const delV = k - 1 >= -(d - 1) && k - 1 <= d - 1 ? traceBuf[prevOff + ((k - 1 + (d - 1)) >> 1)] : -1;
      const insV = k + 1 >= -(d - 1) && k + 1 <= d - 1 ? traceBuf[prevOff + ((k + 1 + (d - 1)) >> 1)] : -1;
      const canDel = delV >= 0 && delV < N;
      const canIns = insV >= 0 && insV - k <= M;
      if (!canDel && !canIns) {
        traceBuf[curOff + ki] = -1;
        continue;
      }
      const delX = canDel ? delV + 1 : -1;
      const insX = canIns ? insV : -1;
      const x0 = canDel && (!canIns || delX >= insX) ? delX : insX;
      const x = snake(x0, x0 - k);
      traceBuf[curOff + ki] = x;
      if (x === N && x - k === M) {
        D = d;
        done = true;
        break;
      }
    }
    if (done) break;
  }
  if (D < 0) throw new Error('makefun-diff: the search ended without reaching both ends');
  if (D === 0) {
    pushRun(runs, 0, N);
    return;
  }

  // Backward walk over the trace. At step d the path is at the end of d's
  // snake on diagonal k = x - y; its landing x0 is the forward choice from
  // row d-1, and the snake length is x - x0.
  const ops = [];
  let x = N;
  let y = M;
  for (let d = D; d >= 1; d--) {
    const k = x - y;
    const prevOff = (d - 1) * (d - 1);
    const getV = (kk) =>
      kk >= -(d - 1) && kk <= d - 1 ? traceBuf[prevOff + ((kk + (d - 1)) >> 1)] : -1;
    const delV = getV(k - 1);
    const insV = getV(k + 1);
    const canDel = delV >= 0 && delV < N;
    const canIns = insV >= 0 && insV - k <= M;
    if (!canDel && !canIns) throw new Error('myers: backtrack stuck');
    const delX = canDel ? delV + 1 : -1;
    const insX = canIns ? insV : -1;
    const isDel = canDel && (!canIns || delX >= insX);
    const x0 = isDel ? delX : insX;
    const keep = x - x0;
    if (keep < 0) throw new Error('myers: backtrack negative snake');
    if (keep > 0) ops.push([0, keep]);
    if (isDel) {
      ops.push([1, 1]);
      x = x0 - 1;
      y = x0 - k;
    } else {
      ops.push([2, 1]);
      x = x0;
      y = x0 - k - 1;
    }
  }
  // What is left is the initial snake from (0,0).
  if (x !== y) throw new Error('myers: backtrack ended off-diagonal');
  if (x > 0) ops.push([0, x]);
  ops.reverse();
  for (const [kind, count] of ops) pushRun(runs, kind, count);
}
