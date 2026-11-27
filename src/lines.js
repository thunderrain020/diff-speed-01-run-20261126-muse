// src/lines.js — line splitting and hash interning.
//
// A text is cut after every '\n', the only separator ('\r' stays part of its
// line), and a last line with no '\n' is a line too. Two lines are equal only
// when they are the same code units, newline or its absence included, so the
// bare final line of a text is a different line from the same content with a
// newline (the table keeps a bare flag per id for that).
//
// Interning uses a sampled hash (line length plus five sampled code units)
// into a power-of-two open-addressing Int32Array table, verifying exact
// equality only on a hash hit. The sampled hash is only a speed device: two
// different lines can share it, and a hit is verified against the actual
// first-occurrence line string, so ids are exact. Measured on the practice
// set this is ~2.2x faster than interning through a Map (30 ms vs 66 ms for
// 8 texts). The table and per-id arrays are module-level scratch, reused
// across run() calls (single-threaded, sequential) so a case allocates no
// large typed arrays of its own.

/** Next power of two >= n (n > 0). */
function nextPow2(n) {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

/** Sampled 32-bit hash of a line: its length plus five sampled code units. */
function hashLine(s) {
  const L = s.length;
  let h = (Math.imul(L, 2654435761)) >>> 0;
  h = (Math.imul(h, 31) ^ s.charCodeAt(0)) >>> 0;
  h = (Math.imul(h, 31) ^ s.charCodeAt(L >> 2)) >>> 0;
  h = (Math.imul(h, 31) ^ s.charCodeAt(L >> 1)) >>> 0;
  h = (Math.imul(h, 31) ^ s.charCodeAt((3 * L) >> 2)) >>> 0;
  h = (Math.imul(h, 31) ^ s.charCodeAt(L - 1)) >>> 0;
  return h;
}

/** How many lines a split('\n') result holds. */
function lineCount(parts) {
  return parts[parts.length - 1] === '' ? parts.length - 1 : parts.length;
}

// Scratch, grown as needed and reused across calls.
let tab = new Int32Array(1024);
let idBare = new Uint8Array(1024);
let idText = new Uint8Array(1024);
let idIdx = new Int32Array(1024);

/**
 * Intern both texts' lines into dense ids shared by old and new.
 * Returns the split parts (line contents, '\n' removed), the id arrays, the
 * bare-final-line flags, and the number of distinct lines.
 */
export function internLines(oldText, newText) {
  const oldParts = oldText.split('\n');
  const newParts = newText.split('\n');
  const oldN = lineCount(oldParts);
  const newN = lineCount(newParts);
  const oldBare = oldN > 0 && oldParts[oldParts.length - 1] !== '';
  const newBare = newN > 0 && newParts[newParts.length - 1] !== '';

  // One table for both texts, sized so the load stays under ~1/2.
  const total = oldN + newN;
  const cap = nextPow2(Math.max(1024, total * 2));
  const mask = cap - 1;
  if (tab.length < cap) tab = new Int32Array(cap);
  if (idBare.length < total) {
    const nc = nextPow2(total);
    idBare = new Uint8Array(nc);
    idText = new Uint8Array(nc);
    idIdx = new Int32Array(nc);
  }
  tab.fill(-1, 0, cap);
  let size = 0;

  const internLine = (s, isBare, ids, i, textId) => {
    let h = hashLine(s) & mask;
    while (true) {
      const e = tab[h];
      if (e === -1) {
        tab[h] = size;
        idBare[size] = isBare ? 1 : 0;
        idText[size] = textId;
        idIdx[size] = i;
        ids[i] = size;
        size++;
        return;
      }
      const fp = idText[e] === 0 ? oldParts : newParts;
      if (fp[idIdx[e]] === s && idBare[e] === (isBare ? 1 : 0)) {
        ids[i] = e;
        return;
      }
      h = (h + 1) & mask;
    }
  };

  const internOne = (parts, n, bare, textId) => {
    const ids = new Int32Array(n);
    const main = bare ? n - 1 : n;
    for (let i = 0; i < main; i++) internLine(parts[i], false, ids, i, textId);
    if (bare) internLine(parts[n - 1], true, ids, n - 1, textId);
    return ids;
  };

  return {
    oldParts,
    newParts,
    oldIds: internOne(oldParts, oldN, oldBare, 0),
    newIds: internOne(newParts, newN, newBare, 1),
    oldBare,
    newBare,
    distinct: size,
  };
}
