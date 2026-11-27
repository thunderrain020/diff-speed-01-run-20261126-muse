// src/patch.js — makefun-diff/1 patch formatting.
//
// A first line "makefun-diff/1 old=N new=M hunks=H deleted=D inserted=I",
// then each hunk: "@ os ol ns nl" (os one more than the old lines before the
// hunk, ol the old lines it covers, ns and nl the same in the new text) and
// one line per line it covers: "=" and the line if kept, "-" if deleted, "+"
// if inserted. Each run of changes lists its deletions before its insertions
// and shows up to 3 kept lines before and after it, and two runs at most 6
// kept lines apart share a hunk. A line that ends its text with no newline is
// written with one and followed by a line "%". Identical texts are the first
// line alone.
//
// Runs arrive as [{kind, count}] with kind 0 keep, 1 delete, 2 insert over
// the full texts' line indices. Lines are emitted as chunks: a run's lines
// joined with '\n' + op, which avoids one string allocation per line (the
// output is ~500 KB per case, ~27,000 lines).

const CONTEXT = 3;

/** One run of lines from split parts, as the patch writes it. */
function emitRun(out, op, parts, a, b, bare, totalLines) {
  if (b <= a) return;
  let s = op + parts[a];
  for (let i = a + 1; i < b; i++) s += '\n' + op + parts[i];
  out.push(s);
  // The run's last line is the text's bare final line: it is written with a
  // newline and followed by "%" on a line of its own.
  out.push(bare && b === totalLines ? '\n%\n' : '\n');
}

/**
 * Build the patch string for the full texts from their runs.
 * oldParts/newParts are the split('\n') contents; oldBare/newBare say whether
 * the text's last line has no trailing newline; n/m are the line counts.
 */
export function buildPatch(oldParts, newParts, oldBare, newBare, n, m, runs) {
  // The change runs: each a stretch of deletions and insertions between two
  // kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === 0) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === 1) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }

  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      emitRun(out, '=', oldParts, at, c.o, oldBare, n);
      emitRun(out, '-', oldParts, c.o, c.o + c.dels, oldBare, n);
      emitRun(out, '+', newParts, c.p, c.p + c.ins, newBare, m);
      at = c.o + c.dels;
    }
    emitRun(out, '=', oldParts, at, oldEnd, oldBare, n);
  }
  return out.join('');
}
