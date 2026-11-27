// diff_wasm.c — the diff engine for the make.fun diff-speed entry, as
// WebAssembly (wasm32, SIMD128, bulk memory, no libc, no N-API).
//
// The host (solve.js) copies the whole cases.json into linear memory,
// calls run_file(), and reads answers.json back out of linear memory.
// The engine diffs directly on the raw JSON bytes: the JSON-escaped line
// slices are compared and copied in place, never unescaped or re-escaped.
// A case whose JSON spans contain \u / \/ / \b / \f escapes falls back to
// the exact decode path (UTF-16, matching JSON.parse and JSON.stringify).
//
// Algorithm (the reference rule, see the kit's makefun-diff header):
// lines are cut after every \n; the common line prefix is kept, then the
// common line suffix of what is left; between them Myers's greedy search
// from the first lines, keeping on each diagonal the path reaching furthest
// into the old text, deletion winning ties, never past either end, no edge
// pruning, following every run of equal lines as far as it goes; the first
// path to reach both ends is the script. The patch lists hunks with up to
// 3 context lines and merges runs at most 6 kept lines apart.
//
// This file is written fresh in this session. It is the source the .wasm
// binary in src/wasm_bytes.js is compiled from.

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <wasm_simd128.h>

// ---------- freestanding libc shims (SIMD128) ----------
// clang -nostdlib -fno-builtin: these are the only definitions the linker
// sees, so any memcpy/memset/memcmp/memchr call the compiler emits (or
// this file makes) resolves here. All of them run on 16-byte v128 chunks.

void *memcpy(void *d, const void *s, size_t n) {
  uint8_t *dst = (uint8_t *)d;
  const uint8_t *src = (const uint8_t *)s;
  while (n >= 16) {
    wasm_v128_store(dst, wasm_v128_load(src));
    dst += 16;
    src += 16;
    n -= 16;
  }
  while (n > 0) {
    *dst++ = *src++;
    n--;
  }
  return d;
}

void *memset(void *d, int c, size_t n) {
  uint8_t *dst = (uint8_t *)d;
  v128_t v = wasm_i8x16_splat((int8_t)c);
  while (n >= 16) {
    wasm_v128_store(dst, v);
    dst += 16;
    n -= 16;
  }
  while (n > 0) {
    *dst++ = (uint8_t)c;
    n--;
  }
  return d;
}

int memcmp(const void *a, const void *b, size_t n) {
  const uint8_t *x = (const uint8_t *)a;
  const uint8_t *y = (const uint8_t *)b;
  while (n >= 16) {
    v128_t va = wasm_v128_load(x);
    v128_t vb = wasm_v128_load(y);
    int mask = wasm_i8x16_bitmask(wasm_i8x16_eq(va, vb));
    if (mask != 0xFFFF) {
      unsigned bit = (unsigned)__builtin_ctz((unsigned)~(unsigned)mask & 0xFFFFu);
      return (int)x[bit] - (int)y[bit];
    }
    x += 16;
    y += 16;
    n -= 16;
  }
  while (n > 0) {
    if (*x != *y) return (int)*x - (int)*y;
    x++;
    y++;
    n--;
  }
  return 0;
}

void *memchr(const void *s, int c, size_t n) {
  const uint8_t *p = (const uint8_t *)s;
  v128_t want = wasm_i8x16_splat((int8_t)c);
  while (n >= 16) {
    v128_t v = wasm_v128_load(p);
    int mask = wasm_i8x16_bitmask(wasm_i8x16_eq(v, want));
    if (mask != 0) {
      unsigned bit = (unsigned)__builtin_ctz((unsigned)mask);
      return (void *)(p + bit);
    }
    p += 16;
    n -= 16;
  }
  while (n > 0) {
    if (*p == (uint8_t)c) return (void *)p;
    p++;
    n--;
  }
  return 0;
}

size_t strlen(const char *s) {
  size_t n = 0;
  while (s[n] != 0) n++;
  return n;
}

// ---------- linear-memory layout ----------
// Three fixed regions in linear memory. The host copies the input into
// g_input, calls run_file(len), and reads the output from g_output.
// g_scratch is a bump heap for per-case tables, reset after each case.
// Sizes: the practice file is 8.2 MB; the hidden set is the same shape,
// so 32 MB per region is a wide margin. Anything bigger falls back to
// the JS pipeline (run_file returns -1).

#define INPUT_CAP (16u * 1024u * 1024u)
#define OUTPUT_CAP (16u * 1024u * 1024u)
#define SCRATCH_CAP (32u * 1024u * 1024u)

static uint8_t g_input[INPUT_CAP];
static uint8_t g_output[OUTPUT_CAP];
static uint8_t g_scratch[SCRATCH_CAP];
static size_t g_scratch_top = 0;
static size_t g_out_len = 0;

// Bump allocator over g_scratch. Returns NULL when out of space (the
// caller reports failure and the host falls back to JS).
static void *balloc(size_t n) {
  n = (n + 15) & ~(size_t)15;
  if (g_scratch_top + n > SCRATCH_CAP) return NULL;
  void *p = g_scratch + g_scratch_top;
  g_scratch_top += n;
  return p;
}

static size_t bmark(void) { return g_scratch_top; }
static void breset(size_t mark) { g_scratch_top = mark; }

// Growable buffer helper over the bump heap: returns the (possibly
// reallocated) pointer, or NULL on failure. The old block is abandoned
// (reclaimed by the per-case reset), so growth is cheap. The newly grown
// region is zeroed, so the hash table's generation counters never read
// stale values from a previous case.
static void *growBuf(void *p, size_t *cap, size_t need, size_t elem) {
  if (*cap >= need) return p;
  size_t oldCap = *cap;
  size_t nc = *cap ? *cap : 64;
  while (nc < need) nc <<= 1;
  void *q = balloc(nc * elem);
  if (!q) return NULL;
  if (p != NULL && oldCap > 0) memcpy(q, p, oldCap * elem);
  memset((uint8_t *)q + oldCap * elem, 0, (nc - oldCap) * elem);
  *cap = nc;
  return q;
}

// ---------- 64-bit hash ----------
// v128 XOR-fold over 16-byte chunks with a per-chunk multiply for spread,
// then a final avalanche. The hash is only a distributor: line equality
// is always verified by memcmp, so any distribution is exact.

static uint64_t hashBytes(const uint8_t *b, size_t n, bool bare) {
  v128_t acc = wasm_i64x2_splat(0);
  const v128_t mul = wasm_i64x2_splat((int64_t)0x9E3779B97F4A7C15ULL);
  size_t i = 0;
  while (i + 16 <= n) {
    v128_t chunk = wasm_v128_load(b + i);
    acc = wasm_i64x2_mul(wasm_v128_xor(acc, chunk), mul);
    i += 16;
  }
  uint64_t h = (uint64_t)wasm_i64x2_extract_lane(acc, 0) ^
               (uint64_t)wasm_i64x2_extract_lane(acc, 1) ^
               ((uint64_t)n * 0x9E3779B97F4A7C15ULL);
  while (i < n) {
    h ^= (uint64_t)b[i] * 0x100000001B3ULL;
    h *= 0x9E3779B97F4A7C15ULL;
    i++;
  }
  h ^= h >> 33;
  h *= 0xFF51AFD7ED558CCDULL;
  h ^= h >> 33;
  if (bare) h ^= 0xA5A5A5A5A5A5A5A5ULL;
  return h;
}

// 64-bit hash over a UTF-16 span (read as bytes; the byte form is
// injective over code units). Same construction as hashBytes.
static uint64_t hashU16(const uint16_t *p, size_t nUnits, bool bare) {
  return hashBytes((const uint8_t *)p, nUnits * 2, bare);
}

// ---------- v128 common prefix / suffix ----------

// Longest common prefix of a[0..n) and b[0..n), in bytes.
static size_t commonPrefixRaw(const uint8_t *a, const uint8_t *b, size_t n) {
  size_t i = 0;
  while (i + 16 <= n) {
    v128_t va = wasm_v128_load(a + i);
    v128_t vb = wasm_v128_load(b + i);
    int mask = wasm_i8x16_bitmask(wasm_i8x16_eq(va, vb));
    if (mask != 0xFFFF) {
      unsigned bit = (unsigned)__builtin_ctz((unsigned)~(unsigned)mask & 0xFFFFu);
      return i + bit;
    }
    i += 16;
  }
  while (i < n && a[i] == b[i]) i++;
  return i;
}

// Longest common suffix of a[0..na) and b[0..nb), in bytes.
static size_t commonSuffixRaw(const uint8_t *a, size_t na, const uint8_t *b, size_t nb) {
  size_t n = na < nb ? na : nb;
  size_t i = 0;
  while (i + 16 <= n) {
    v128_t va = wasm_v128_load(a + na - i - 16);
    v128_t vb = wasm_v128_load(b + nb - i - 16);
    int mask = wasm_i8x16_bitmask(wasm_i8x16_eq(va, vb));
    if (mask != 0xFFFF) {
      size_t j = 16;
      while (j > 0) {
        j--;
        if (a[na - i - 16 + j] != b[nb - i - 16 + j]) break;
      }
      return i + (15 - j);
    }
    i += 16;
  }
  while (i < n && a[na - 1 - i] == b[nb - 1 - i]) i++;
  return i;
}

// Longest common prefix of two UTF-16 spans, in code units.
static size_t commonPrefixU16(const uint16_t *a, const uint16_t *b, size_t n) {
  size_t i = 0;
  while (i + 8 <= n) {
    v128_t va = wasm_v128_load(a + i);
    v128_t vb = wasm_v128_load(b + i);
    int mask = wasm_i16x8_bitmask(wasm_i16x8_eq(va, vb));
    if (mask != 0xFF) {
      unsigned inv = (unsigned)(~((unsigned)mask)) & 0xFFu;
      unsigned bit = (unsigned)__builtin_ctz(inv);
      return i + bit;
    }
    i += 8;
  }
  while (i < n && a[i] == b[i]) i++;
  return i;
}

// Longest common suffix of two UTF-16 spans, in code units.
static size_t commonSuffixU16(const uint16_t *a, size_t na, const uint16_t *b, size_t nb) {
  size_t n = na < nb ? na : nb;
  size_t i = 0;
  while (i + 8 <= n) {
    v128_t va = wasm_v128_load(a + na - i - 8);
    v128_t vb = wasm_v128_load(b + nb - i - 8);
    int mask = wasm_i16x8_bitmask(wasm_i16x8_eq(va, vb));
    if (mask != 0xFF) {
      size_t j = 8;
      while (j > 0) {
        j--;
        if (a[na - i - 8 + j] != b[nb - i - 8 + j]) break;
      }
      return i + (7 - j);
    }
    i += 8;
  }
  while (i < n && a[na - 1 - i] == b[nb - 1 - i]) i++;
  return i;
}

// Count '\n' units in s[0..n).
static size_t countNewlinesU16(const uint16_t *s, size_t n) {
  size_t c = 0;
  size_t i = 0;
  const v128_t nl = wasm_i16x8_splat(0x000A);
  while (i + 8 <= n) {
    v128_t v = wasm_v128_load(s + i);
    int mask = wasm_i16x8_bitmask(wasm_i16x8_eq(v, nl));
    c += (size_t)__builtin_popcount((unsigned)mask);
    i += 8;
  }
  while (i < n) {
    if (s[i] == 0x000A) c++;
    i++;
  }
  return c;
}

// Position of the next '\n' at or after `from` (or n if none).
static size_t findNewlineU16(const uint16_t *s, size_t n, size_t from) {
  size_t p = from;
  const v128_t nl = wasm_i16x8_splat(0x000A);
  while (p + 8 <= n) {
    v128_t v = wasm_v128_load(s + p);
    int mask = wasm_i16x8_bitmask(wasm_i16x8_eq(v, nl));
    if (mask != 0) {
      p += (size_t)__builtin_ctz((unsigned)mask);
      return p;
    }
    p += 8;
  }
  while (p < n && s[p] != 0x000A) p++;
  return p;
}

// ---------- raw JSON line structure ----------

// A real JSON newline is the byte pair 0x5C 0x6E ("\n") whose backslash is
// preceded by an EVEN number of backslashes (0, 2, 4, ...). An odd run means
// the pair is an escaped backslash followed by a literal 'n', not a line
// separator. isRealNewlineAt(s, i) reports whether s[i]=='\\' and s[i+1]=='n'
// form a real newline (i+1 < len required by the caller).
static bool isRealNewlineAt(const uint8_t *s, size_t i, size_t len) {
  if (i + 1 >= len) return false;
  if (s[i] != '\\' || s[i + 1] != 'n') return false;
  size_t run = 1;
  size_t j = i;
  while (j > 0 && s[j - 1] == '\\') {
    run++;
    j--;
  }
  return (run & 1) != 0;
}

// Count real JSON newlines in s[start..end) using a memchr scan for '\\'.
// (A raw 0x0A never occurs inside a JSON string span.)
static size_t countRealNewlinesRaw(const uint8_t *s, size_t start, size_t end) {
  size_t c = 0;
  size_t pos = start;
  while (pos < end) {
    const uint8_t *hit = (const uint8_t *)memchr(s + pos, '\\', end - pos);
    if (!hit) break;
    size_t i = (size_t)(hit - s);
    if (isRealNewlineAt(s, i, end)) c++;
    pos = i + 1;
  }
  return c;
}

// Find the last real JSON newline in s[start..end): returns the position just
// after its "\n" pair, or start if there is none.
static size_t lastRealNewlineEnd(const uint8_t *s, size_t start, size_t end) {
  if (end - start < 2) return start;
  size_t i = end - 1;
  while (true) {
    if (s[i] == 'n' && i > start && s[i - 1] == '\\' && isRealNewlineAt(s, i - 1, end)) {
      return i + 1;
    }
    if (i == start) break;
    i--;
  }
  return start;
}

// Find the first real JSON newline at or after `from` in s[start..end):
// returns the position just after its "\n" pair, or end if there is none.
static size_t firstRealNewlineEnd(const uint8_t *s, size_t from, size_t end) {
  size_t pos = from;
  while (pos < end) {
    const uint8_t *hit = (const uint8_t *)memchr(s + pos, '\\', end - pos);
    if (!hit) break;
    size_t i = (size_t)(hit - s);
    if (isRealNewlineAt(s, i, end)) return i + 2;
    pos = i + 1;
  }
  return end;
}

// Whether the raw JSON span s[0..len) contains a forbidden escape: a real
// \u, \/, \b or \f escape (odd backslash run). \" \\ \n \r \t are canonical
// and safe for the zero-copy path. Returns true when the fast path must NOT
// be used for this span.
static bool hasForbiddenEscape(const uint8_t *s, size_t len) {
  size_t pos = 0;
  while (pos < len) {
    const uint8_t *hit = (const uint8_t *)memchr(s + pos, '\\', len - pos);
    if (!hit) break;
    size_t i = (size_t)(hit - s);
    if (i + 1 >= len) break;
    uint8_t e = s[i + 1];
    if (e == 'u' || e == '/' || e == 'b' || e == 'f') {
      size_t run = 1;
      size_t j = i;
      while (j > 0 && s[j - 1] == '\\') {
        run++;
        j--;
      }
      if ((run & 1) != 0) return true;
    }
    pos = i + 2;
  }
  return false;
}

// ---------- arena (per-case tables, bump-allocated, reset per case) ----------

typedef struct {
  uint32_t start;
  uint32_t len;
  uint8_t bare;
  uint8_t pad[3];
} Line;

typedef struct {
  uint32_t start;
  uint32_t len;
  uint8_t bare;
  uint8_t pad[3];
  uint64_t hash;  // 64-bit hash of the raw span bytes (precomputed in scanRawSpan)
} RawLine;

typedef struct {
  int32_t idx;
  uint8_t text;  // 0 = old, 1 = new
  uint8_t bare;
  uint16_t pad;
} IdInfo;

typedef struct {
  int32_t kind;  // 0 keep, 1 delete, 2 insert
  int32_t count;
} Run;

typedef struct {
  int32_t o, p, dels, ins;
} Change;

typedef struct {
  uint16_t *oldText;
  size_t oldTextLen, oldTextCap;
  uint16_t *newText;
  size_t newTextLen, newTextCap;
  uint16_t *patch;
  size_t patchLen, patchCap;
  Line *oldLines;
  size_t oldLinesLen, oldLinesCap;
  Line *newLines;
  size_t newLinesLen, newLinesCap;
  RawLine *oldRLines;
  size_t oldRLinesLen, oldRLinesCap;
  RawLine *newRLines;
  size_t newRLinesLen, newRLinesCap;
  int32_t *oldIds;
  size_t oldIdsLen, oldIdsCap;
  int32_t *newIds;
  size_t newIdsLen, newIdsCap;
  int32_t *tab;
  size_t tabCap;
  uint32_t *tabGen;
  size_t tabGenCap;
  uint32_t tabGenCur;
  IdInfo *idInfo;
  size_t idInfoLen, idInfoCap;
  int32_t distinct;
  Run *runs;
  size_t runsLen, runsCap;
  Run *runs2;
  size_t runs2Len, runs2Cap;
  int32_t *trace;
  size_t traceCap;
  int32_t *cntA, *cntB, *posB;
  size_t cntACap, cntBCap, posBCap;
  int32_t *px, *py, *bit, *lenFrom, *lx, *ly;
  size_t pxCap, pyCap, bitCap, lenFromCap, lxCap, lyCap;
  int32_t *ax, *ay;
  size_t axCap, ayCap;
  const uint8_t *rawOld;
  const uint8_t *rawNew;
  Change *changes;
  size_t changesLen, changesCap;
  int32_t *hunkStart;
  size_t hunkLen, hunkCap;
} Arena;

static Arena g_arena;

static void arenaClearCase(Arena *ar) {
  ar->oldTextLen = 0;
  ar->newTextLen = 0;
  ar->patchLen = 0;
  ar->oldLinesLen = 0;
  ar->newLinesLen = 0;
  ar->oldRLinesLen = 0;
  ar->newRLinesLen = 0;
  ar->oldIdsLen = 0;
  ar->newIdsLen = 0;
  ar->idInfoLen = 0;
  ar->distinct = 0;
  ar->runsLen = 0;
  ar->runs2Len = 0;
  ar->changesLen = 0;
  ar->hunkLen = 0;
}

// ---------- line splitting ----------

// Split a UTF-16 text into lines: cut after every U+000A; the last segment
// is a line only when the text does not end with U+000A (and is non-empty).
// Returns false on allocation failure.
static bool splitLinesInto(const uint16_t *s, size_t n, Line **lines, size_t *nLines, size_t *cap) {
  *nLines = 0;
  size_t start = 0;
  while (start < n) {
    size_t p = findNewlineU16(s, n, start);
    Line *nl = (Line *)growBuf(*lines, cap, *nLines + 1, sizeof(Line));
    if (!nl) return false;
    *lines = nl;
    if (p < n) {
      (*lines)[*nLines].start = (uint32_t)start;
      (*lines)[*nLines].len = (uint32_t)(p - start);
      (*lines)[*nLines].bare = 0;
      (*nLines)++;
      start = p + 1;
    } else {
      (*lines)[*nLines].start = (uint32_t)start;
      (*lines)[*nLines].len = (uint32_t)(n - start);
      (*lines)[*nLines].bare = 1;
      (*nLines)++;
      start = n;
    }
  }
  return true;
}

// Scan a raw JSON string span into lines, in ONE v128 pass: find real
// "\n" boundaries, reject forbidden escapes (\u, \/, \b, \f as real
// escapes), and precompute each line's 64-bit hash (stored in RawLine.hash)
// so interning never re-reads the line bytes to hash them. A line's raw
// span is [start, end) where end is just before the "\n" escape pair (or
// the span end for a bare line). Returns false when the span contains a
// forbidden escape or on allocation failure — the caller must use the
// fallback path then. On success fills lines[] and sets *nLines; *bare is
// true when the text's last line is unterminated.
static bool scanRawSpan(const uint8_t *s, size_t len, RawLine **lines, size_t *nLines,
                        size_t *cap, bool *bare) {
  *nLines = 0;
  *bare = false;
  size_t lineStart = 0;
  const v128_t bsWant = wasm_i8x16_splat((int8_t)0x5C);
  size_t i = 0;
  while (i + 16 <= len) {
    v128_t v = wasm_v128_load(s + i);
    int mask = wasm_i8x16_bitmask(wasm_i8x16_eq(v, bsWant));
    if (mask == 0) {
      i += 16;
      continue;
    }
    while (mask != 0) {
      unsigned bit = (unsigned)__builtin_ctz((unsigned)mask);
      size_t p = i + bit;
      mask &= mask - 1;
      if (p + 1 >= len) break;
      uint8_t e = s[p + 1];
      size_t run = 1;
      size_t j = p;
      while (j > 0 && s[j - 1] == '\\') {
        run++;
        j--;
      }
      bool odd = (run & 1) != 0;
      if (odd && (e == 'u' || e == '/' || e == 'b' || e == 'f')) return false;
      if (odd && e == 'n') {
        RawLine *nl = (RawLine *)growBuf(*lines, cap, *nLines + 1, sizeof(RawLine));
        if (!nl) return false;
        *lines = nl;
        (*lines)[*nLines].start = (uint32_t)lineStart;
        (*lines)[*nLines].len = (uint32_t)(p - lineStart);
        (*lines)[*nLines].bare = 0;
        (*lines)[*nLines].hash = hashBytes(s + lineStart, p - lineStart, false);
        (*nLines)++;
        lineStart = p + 2;
      }
    }
    i += 16;
  }
  while (i < len) {
    if (s[i] == '\\' && i + 1 < len) {
      uint8_t e = s[i + 1];
      size_t run = 1;
      size_t j = i;
      while (j > 0 && s[j - 1] == '\\') {
        run++;
        j--;
      }
      bool odd = (run & 1) != 0;
      if (odd && (e == 'u' || e == '/' || e == 'b' || e == 'f')) return false;
      if (odd && e == 'n') {
        RawLine *nl = (RawLine *)growBuf(*lines, cap, *nLines + 1, sizeof(RawLine));
        if (!nl) return false;
        *lines = nl;
        (*lines)[*nLines].start = (uint32_t)lineStart;
        (*lines)[*nLines].len = (uint32_t)(i - lineStart);
        (*lines)[*nLines].bare = 0;
        (*lines)[*nLines].hash = hashBytes(s + lineStart, i - lineStart, false);
        (*nLines)++;
        lineStart = i + 2;
        i += 2;
        continue;
      }
    }
    i++;
  }
  if (lineStart < len) {
    RawLine *nl = (RawLine *)growBuf(*lines, cap, *nLines + 1, sizeof(RawLine));
    if (!nl) return false;
    *lines = nl;
    (*lines)[*nLines].start = (uint32_t)lineStart;
    (*lines)[*nLines].len = (uint32_t)(len - lineStart);
    (*lines)[*nLines].bare = 1;
    (*lines)[*nLines].hash = hashBytes(s + lineStart, len - lineStart, true);
    (*nLines)++;
    *bare = true;
  }
  return true;
}

static bool pushRun(Run **runs, size_t *nRuns, size_t *cap, int32_t kind, int32_t count) {
  if (count <= 0) return true;
  if (*nRuns > 0 && (*runs)[*nRuns - 1].kind == kind) {
    (*runs)[*nRuns - 1].count += count;
    return true;
  }
  Run *nr = (Run *)growBuf(*runs, cap, *nRuns + 1, sizeof(Run));
  if (!nr) return false;
  *runs = nr;
  (*runs)[*nRuns].kind = kind;
  (*runs)[*nRuns].count = count;
  (*nRuns)++;
  return true;
}

// ---- interning (middle lines only) ----
// The hash table uses a generation counter so clearing it is O(1): a slot
// belongs to the current generation only when tabGen[slot] == tabGenCur.
// B-Follows-A lockstep: when scanning new lines, a sequential cursor into
// old's ids lets identical runs be assigned without probing the table.

// Intern one UTF-16 line into the table; returns its dense id, or -1.
static int32_t internOneU16(Arena *ar, const uint16_t *text, const Line *lines, int32_t idx,
                            uint8_t textId, uint32_t mask) {
  const Line *ln = &lines[idx];
  uint64_t h = hashU16(text + ln->start, ln->len, ln->bare != 0) & mask;
  while (true) {
    if (ar->tabGen[h] != ar->tabGenCur) {
      ar->tabGen[h] = ar->tabGenCur;
      ar->tab[h] = ar->distinct;
      IdInfo *ni = (IdInfo *)growBuf(ar->idInfo, &ar->idInfoCap, (size_t)ar->distinct + 1, sizeof(IdInfo));
      if (!ni) return -1;
      ar->idInfo = ni;
      ar->idInfo[ar->distinct].idx = idx;
      ar->idInfo[ar->distinct].text = textId;
      ar->idInfo[ar->distinct].bare = ln->bare;
      ar->idInfo[ar->distinct].pad = 0;
      return ar->distinct++;
    }
    int32_t e = ar->tab[h];
    const IdInfo *info = &ar->idInfo[e];
    const uint16_t *fpText = info->text == 0 ? ar->oldText : ar->newText;
    const Line *fpLines = info->text == 0 ? ar->oldLines : ar->newLines;
    const Line *fp = &fpLines[info->idx];
    if (fp->len == ln->len && info->bare == ln->bare &&
        memcmp(fpText + fp->start, text + ln->start, (size_t)ln->len * sizeof(uint16_t)) == 0) {
      return e;
    }
    h = (h + 1) & mask;
  }
}

// Intern lines [oLo,oHi) of old and [nLo,nHi) of new (UTF-16) into dense ids.
// Only the middle is interned. Returns false on allocation failure.
static bool internMiddleU16(Arena *ar, int32_t oLo, int32_t oHi, int32_t nLo, int32_t nHi) {
  int32_t oN = oHi - oLo;
  int32_t nN = nHi - nLo;
  int32_t *oIds = (int32_t *)growBuf(ar->oldIds, &ar->oldIdsCap, (size_t)(oN > 0 ? oN : 1), sizeof(int32_t));
  if (!oIds) return false;
  ar->oldIds = oIds;
  int32_t *nIds = (int32_t *)growBuf(ar->newIds, &ar->newIdsCap, (size_t)(nN > 0 ? nN : 1), sizeof(int32_t));
  if (!nIds) return false;
  ar->newIds = nIds;
  ar->oldIdsLen = (size_t)oN;
  ar->newIdsLen = (size_t)nN;
  size_t total = (size_t)oN + (size_t)nN;
  uint32_t cap = 1024;
  while (cap < (uint32_t)(total * 2)) cap <<= 1;
  uint32_t mask = cap - 1;
  int32_t *tab = (int32_t *)growBuf(ar->tab, &ar->tabCap, cap, sizeof(int32_t));
  if (!tab) return false;
  ar->tab = tab;
  uint32_t *gen = (uint32_t *)growBuf(ar->tabGen, &ar->tabGenCap, cap, sizeof(uint32_t));
  if (!gen) return false;
  ar->tabGen = gen;
  ar->tabGenCur++;
  if (ar->tabGenCur == 0) {
    memset(ar->tabGen, 0, cap * sizeof(uint32_t));
    ar->tabGenCur = 1;
  }
  ar->idInfoLen = 0;
  ar->distinct = 0;
  for (int32_t i = 0; i < oN; i++) {
    int32_t id = internOneU16(ar, ar->oldText, ar->oldLines, oLo + i, 0, mask);
    if (id < 0) return false;
    ar->oldIds[i] = id;
  }
  // B-Follows-A lockstep: walk new lines with a cursor into old's ids.
  // When the hashes and lengths line up, assign directly; peek one or two
  // ahead to ride over small insertions/deletions; otherwise probe the table.
  int32_t c = 0;
  for (int32_t j = 0; j < nN; j++) {
    const Line *ln = &ar->newLines[nLo + j];
    bool assigned = false;
    if (c < oN) {
      const Line *ol = &ar->oldLines[oLo + c];
      if (ol->len == ln->len && ol->bare == ln->bare &&
          memcmp(ar->oldText + ol->start, ar->newText + ln->start, (size_t)ln->len * sizeof(uint16_t)) == 0) {
        ar->newIds[j] = ar->oldIds[c];
        c++;
        assigned = true;
      } else if (c + 1 < oN) {
        const Line *ol2 = &ar->oldLines[oLo + c + 1];
        if (ol2->len == ln->len && ol2->bare == ln->bare &&
            memcmp(ar->oldText + ol2->start, ar->newText + ln->start, (size_t)ln->len * sizeof(uint16_t)) == 0) {
          ar->newIds[j] = ar->oldIds[c + 1];
          c += 2;
          assigned = true;
        } else if (c + 2 < oN) {
          const Line *ol3 = &ar->oldLines[oLo + c + 2];
          if (ol3->len == ln->len && ol3->bare == ln->bare &&
              memcmp(ar->oldText + ol3->start, ar->newText + ln->start, (size_t)ln->len * sizeof(uint16_t)) == 0) {
            ar->newIds[j] = ar->oldIds[c + 2];
            c += 3;
            assigned = true;
          }
        }
      }
    }
    if (!assigned) {
      int32_t id = internOneU16(ar, ar->newText, ar->newLines, nLo + j, 1, mask);
      if (id < 0) return false;
      ar->newIds[j] = id;
      // The cursor only moves forward on an exact lockstep hit; a table
      // hit leaves it where it is (the next new line may still lockstep).
      if (c < oN && ar->oldIds[c] == id) c++;
    }
  }
  return true;
}

// Intern one raw line into the table; returns its dense id, or -1.
// Uses the line's precomputed hash (scanRawSpan) — never re-hashes.
static int32_t internOneRaw(Arena *ar, const uint8_t *span, const RawLine *lines, int32_t idx,
                            uint8_t textId, uint32_t mask) {
  const RawLine *ln = &lines[idx];
  uint64_t h = ln->hash & mask;
  while (true) {
    if (ar->tabGen[h] != ar->tabGenCur) {
      ar->tabGen[h] = ar->tabGenCur;
      ar->tab[h] = ar->distinct;
      IdInfo *ni = (IdInfo *)growBuf(ar->idInfo, &ar->idInfoCap, (size_t)ar->distinct + 1, sizeof(IdInfo));
      if (!ni) return -1;
      ar->idInfo = ni;
      ar->idInfo[ar->distinct].idx = idx;
      ar->idInfo[ar->distinct].text = textId;
      ar->idInfo[ar->distinct].bare = ln->bare;
      ar->idInfo[ar->distinct].pad = 0;
      return ar->distinct++;
    }
    int32_t e = ar->tab[h];
    const IdInfo *info = &ar->idInfo[e];
    const uint8_t *fpSpan = info->text == 0 ? ar->rawOld : ar->rawNew;
    const RawLine *fpLines = info->text == 0 ? ar->oldRLines : ar->newRLines;
    const RawLine *fp = &fpLines[info->idx];
    if (fp->len == ln->len && info->bare == ln->bare &&
        memcmp(fpSpan + fp->start, span + ln->start, ln->len) == 0) {
      return e;
    }
    h = (h + 1) & mask;
  }
}

// Intern lines [oLo,oHi) of old and [nLo,nHi) of new (raw JSON spans) into
// dense ids. rawOld/rawNew must point at the spans. Returns false on
// allocation failure.
static bool internMiddleRaw(Arena *ar, const uint8_t *rawOld, const uint8_t *rawNew,
                            int32_t oLo, int32_t oHi, int32_t nLo, int32_t nHi) {
  ar->rawOld = rawOld;
  ar->rawNew = rawNew;
  int32_t oN = oHi - oLo;
  int32_t nN = nHi - nLo;
  int32_t *oIds = (int32_t *)growBuf(ar->oldIds, &ar->oldIdsCap, (size_t)(oN > 0 ? oN : 1), sizeof(int32_t));
  if (!oIds) return false;
  ar->oldIds = oIds;
  int32_t *nIds = (int32_t *)growBuf(ar->newIds, &ar->newIdsCap, (size_t)(nN > 0 ? nN : 1), sizeof(int32_t));
  if (!nIds) return false;
  ar->newIds = nIds;
  ar->oldIdsLen = (size_t)oN;
  ar->newIdsLen = (size_t)nN;
  size_t total = (size_t)oN + (size_t)nN;
  uint32_t cap = 1024;
  while (cap < (uint32_t)(total * 2)) cap <<= 1;
  uint32_t mask = cap - 1;
  int32_t *tab = (int32_t *)growBuf(ar->tab, &ar->tabCap, cap, sizeof(int32_t));
  if (!tab) return false;
  ar->tab = tab;
  uint32_t *gen = (uint32_t *)growBuf(ar->tabGen, &ar->tabGenCap, cap, sizeof(uint32_t));
  if (!gen) return false;
  ar->tabGen = gen;
  ar->tabGenCur++;
  if (ar->tabGenCur == 0) {
    memset(ar->tabGen, 0, cap * sizeof(uint32_t));
    ar->tabGenCur = 1;
  }
  ar->idInfoLen = 0;
  ar->distinct = 0;
  for (int32_t i = 0; i < oN; i++) {
    int32_t id = internOneRaw(ar, rawOld, ar->oldRLines, oLo + i, 0, mask);
    if (id < 0) return false;
    ar->oldIds[i] = id;
  }
  // B-Follows-A lockstep on raw spans. The precomputed line hashes reject
  // non-matching lines without touching their bytes; only a hash+len match
  // pays for a memcmp verification.
  int32_t c = 0;
  for (int32_t j = 0; j < nN; j++) {
    const RawLine *ln = &ar->newRLines[nLo + j];
    bool assigned = false;
    if (c < oN) {
      const RawLine *ol = &ar->oldRLines[oLo + c];
      if (ol->hash == ln->hash && ol->len == ln->len && ol->bare == ln->bare &&
          memcmp(rawOld + ol->start, rawNew + ln->start, ln->len) == 0) {
        ar->newIds[j] = ar->oldIds[c];
        c++;
        assigned = true;
      } else if (c + 1 < oN) {
        const RawLine *ol2 = &ar->oldRLines[oLo + c + 1];
        if (ol2->hash == ln->hash && ol2->len == ln->len && ol2->bare == ln->bare &&
            memcmp(rawOld + ol2->start, rawNew + ln->start, ln->len) == 0) {
          ar->newIds[j] = ar->oldIds[c + 1];
          c += 2;
          assigned = true;
        } else if (c + 2 < oN) {
          const RawLine *ol3 = &ar->oldRLines[oLo + c + 2];
          if (ol3->hash == ln->hash && ol3->len == ln->len && ol3->bare == ln->bare &&
              memcmp(rawOld + ol3->start, rawNew + ln->start, ln->len) == 0) {
            ar->newIds[j] = ar->oldIds[c + 2];
            c += 3;
            assigned = true;
          }
        }
      }
    }
    if (!assigned) {
      int32_t id = internOneRaw(ar, rawNew, ar->newRLines, nLo + j, 1, mask);
      if (id < 0) return false;
      ar->newIds[j] = id;
      if (c < oN && ar->oldIds[c] == id) c++;
    }
  }
  return true;
}

// ---- anchors ----

typedef struct {
  int32_t count;   // anchors kept (positions in ar->ax / ar->ay)
  int32_t lisLen;  // length of the full unique-line LIS (for the dUpper bound)
} AnchorResult;

// Anchors of oldIds[a0..a1) against newIds[b0..b1): the lexicographically
// smallest maximum-length increasing subsequence of lines unique in both,
// kept only where they form a run of >= 2 consecutive anchors in both.
// Returns false on allocation failure.
static bool solidAnchors(Arena *ar, const int32_t *oldIds, const int32_t *newIds,
                         int32_t a0, int32_t a1, int32_t b0, int32_t b1, int32_t distinct,
                         AnchorResult *out) {
  out->count = 0;
  out->lisLen = 0;
  int32_t n = a1 - a0;
  int32_t m = b1 - b0;
  if (n == 0 || m == 0 || distinct == 0) return true;

  int32_t *cntA = (int32_t *)growBuf(ar->cntA, &ar->cntACap, (size_t)distinct, sizeof(int32_t));
  if (!cntA) return false;
  ar->cntA = cntA;
  int32_t *cntB = (int32_t *)growBuf(ar->cntB, &ar->cntBCap, (size_t)distinct, sizeof(int32_t));
  if (!cntB) return false;
  ar->cntB = cntB;
  int32_t *posB = (int32_t *)growBuf(ar->posB, &ar->posBCap, (size_t)distinct, sizeof(int32_t));
  if (!posB) return false;
  ar->posB = posB;
  for (int32_t i = 0; i < distinct; i++) {
    ar->cntA[i] = 0;
    ar->cntB[i] = 0;
    ar->posB[i] = -1;
  }
  for (int32_t i = 0; i < n; i++) ar->cntA[oldIds[a0 + i]]++;
  for (int32_t j = 0; j < m; j++) {
    int32_t id = newIds[b0 + j];
    ar->cntB[id]++;
    if (ar->cntB[id] == 1) ar->posB[id] = j;
  }
  int32_t maxPairs = n < m ? n : m;
  int32_t *px = (int32_t *)growBuf(ar->px, &ar->pxCap, (size_t)(maxPairs > 0 ? maxPairs : 1), sizeof(int32_t));
  if (!px) return false;
  ar->px = px;
  int32_t *py = (int32_t *)growBuf(ar->py, &ar->pyCap, (size_t)(maxPairs > 0 ? maxPairs : 1), sizeof(int32_t));
  if (!py) return false;
  ar->py = py;
  int32_t np = 0;
  for (int32_t x = 0; x < n; x++) {
    int32_t id = oldIds[a0 + x];
    if (ar->cntA[id] == 1 && ar->cntB[id] == 1) {
      ar->px[np] = x;
      ar->py[np] = ar->posB[id];
      np++;
    }
  }
  if (np == 0) return true;

  int32_t *bit = (int32_t *)growBuf(ar->bit, &ar->bitCap, (size_t)(m + 2), sizeof(int32_t));
  if (!bit) return false;
  ar->bit = bit;
  int32_t *lenFrom = (int32_t *)growBuf(ar->lenFrom, &ar->lenFromCap, (size_t)(np > 0 ? np : 1), sizeof(int32_t));
  if (!lenFrom) return false;
  ar->lenFrom = lenFrom;
  for (int32_t i = 0; i < m + 2; i++) ar->bit[i] = 0;
  int32_t maxLen = 0;
  for (int32_t i = np - 1; i >= 0; i--) {
    int32_t idx = m - ar->py[i];
    int32_t best = 0;
    int32_t q = idx - 1;
    while (q > 0) {
      if (ar->bit[q] > best) best = ar->bit[q];
      q -= q & -q;
    }
    int32_t L = best + 1;
    ar->lenFrom[i] = L;
    if (L > maxLen) maxLen = L;
    int32_t u = idx;
    while (u <= m + 1) {
      if (L > ar->bit[u]) ar->bit[u] = L;
      u += u & -u;
    }
  }

  int32_t *lx = (int32_t *)growBuf(ar->lx, &ar->lxCap, (size_t)(maxLen > 0 ? maxLen : 1), sizeof(int32_t));
  if (!lx) return false;
  ar->lx = lx;
  int32_t *ly = (int32_t *)growBuf(ar->ly, &ar->lyCap, (size_t)(maxLen > 0 ? maxLen : 1), sizeof(int32_t));
  if (!ly) return false;
  ar->ly = ly;
  int32_t prevY = -1;
  int32_t remaining = maxLen;
  int32_t nl = 0;
  for (int32_t i = 0; i < np && remaining > 0; i++) {
    if (ar->py[i] > prevY && ar->lenFrom[i] == remaining) {
      ar->lx[nl] = ar->px[i];
      ar->ly[nl] = ar->py[i];
      nl++;
      prevY = ar->py[i];
      remaining--;
    }
  }

  int32_t *ax = (int32_t *)growBuf(ar->ax, &ar->axCap, (size_t)(nl > 0 ? nl : 1), sizeof(int32_t));
  if (!ax) return false;
  ar->ax = ax;
  int32_t *ay = (int32_t *)growBuf(ar->ay, &ar->ayCap, (size_t)(nl > 0 ? nl : 1), sizeof(int32_t));
  if (!ay) return false;
  ar->ay = ay;
  out->lisLen = maxLen;
  int32_t kept = 0;
  for (int32_t i = 0; i < nl; i++) {
    bool solid = (i > 0 && ar->lx[i - 1] == ar->lx[i] - 1 && ar->ly[i - 1] == ar->ly[i] - 1) ||
                 (i + 1 < nl && ar->lx[i + 1] == ar->lx[i] + 1 && ar->ly[i + 1] == ar->ly[i] + 1);
    if (solid) {
      ar->ax[kept] = a0 + ar->lx[i];
      ar->ay[kept] = b0 + ar->ly[i];
      kept++;
    }
  }
  out->count = kept;
  return true;
}

// ---- Myers kernel (exact, dominance-pruned) ----

static bool ensureTrace(Arena *ar, size_t need) {
  if (need <= ar->traceCap) return true;
  size_t cap = ar->traceCap ? ar->traceCap : 65536;
  while (cap < need) cap <<= 1;
  int32_t *nt = (int32_t *)growBuf(ar->trace, &ar->traceCap, cap, sizeof(int32_t));
  if (!nt) return false;
  ar->trace = nt;
  return true;
}

// Append the runs of oldIds[a0..a1) into newIds[b0..b1) onto ar->runs.
// Returns false on an internal failure (the caller falls back to JS).
// When the segment is large, diagonals that cannot reach (N,M) within
// dUpper edits are pruned (admissible bound). dUpper must be a valid upper
// bound on this segment's true edit distance; pass -1 to disable.
static bool appendSegmentRuns(Arena *ar, const int32_t *oldIds, const int32_t *newIds,
                              int32_t a0, int32_t a1, int32_t b0, int32_t b1, int32_t dUpper) {
  int32_t N = a1 - a0;
  int32_t M = b1 - b0;
  if (N == 0) return pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 2, M);
  if (M == 0) return pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 1, N);
  if (N == M) {
    bool equal = true;
    for (int32_t i = 0; i < N; i++) {
      if (oldIds[a0 + i] != newIds[b0 + i]) {
        equal = false;
        break;
      }
    }
    if (equal) return pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 0, N);
  }

  bool prune = dUpper >= 0 && (N + M) > 800;

  int32_t D = -1;
  int32_t v0x = 0, v0y = 0;
  while (v0x < N && v0y < M && oldIds[a0 + v0x] == newIds[b0 + v0y]) {
    v0x++;
    v0y++;
  }
  if (!ensureTrace(ar, 1)) return false;
  bool dead0 = false;
  if (prune) {
    int32_t need = (N - v0x) - (M - v0y);
    int32_t ad = need < 0 ? -need : need;
    dead0 = 0 + ad > dUpper;
  }
  ar->trace[0] = dead0 ? -1 : v0x;
  if (v0x == N && v0y == M) D = 0;
  for (int32_t d = 1; D < 0 && d <= N + M; d++) {
    size_t prevOff = (size_t)(d - 1) * (size_t)(d - 1);
    size_t curOff = (size_t)d * (size_t)d;
    if (!ensureTrace(ar, curOff + 2 * (size_t)d + 1)) return false;
    bool done = false;
    for (int32_t k = -d, ki = 0; k <= d; k += 2, ki++) {
      int32_t delV = (k - 1 >= -(d - 1) && k - 1 <= d - 1)
          ? ar->trace[prevOff + (size_t)((k - 1 + (d - 1)) >> 1)]
          : -1;
      int32_t insV = (k + 1 >= -(d - 1) && k + 1 <= d - 1)
          ? ar->trace[prevOff + (size_t)((k + 1 + (d - 1)) >> 1)]
          : -1;
      bool canDel = delV >= 0 && delV < N;
      bool canIns = insV >= 0 && insV - k <= M;
      if (!canDel && !canIns) {
        ar->trace[curOff + ki] = -1;
        continue;
      }
      int32_t delX = canDel ? delV + 1 : -1;
      int32_t insX = canIns ? insV : -1;
      int32_t x0 = (canDel && (!canIns || delX >= insX)) ? delX : insX;
      int32_t x = x0;
      int32_t y = x0 - k;
      while (x < N && y < M && oldIds[a0 + x] == newIds[b0 + y]) {
        x++;
        y++;
      }
      if (prune) {
        int32_t need = (N - x) - (M - y);
        int32_t ad = need < 0 ? -need : need;
        if (d + ad > dUpper) {
          ar->trace[curOff + ki] = -1;
          continue;
        }
      }
      ar->trace[curOff + ki] = x;
      if (x == N && x - k == M) {
        D = d;
        done = true;
        break;
      }
    }
    if (done) break;
  }
  if (D < 0) return false;
  if (D == 0) return pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 0, N);

  // Backtrack. (Ops are collected in reverse into a bump-allocated array.)
  Run *ops = NULL;
  size_t opsLen = 0, opsCap = 0;
  int32_t x = N;
  int32_t y = M;
  bool ok = true;
  for (int32_t d = D; d >= 1 && ok; d--) {
    int32_t k = x - y;
    size_t prevOff = (size_t)(d - 1) * (size_t)(d - 1);
    int32_t delV = -1, insV = -1;
    if (k - 1 >= -(d - 1) && k - 1 <= d - 1)
      delV = ar->trace[prevOff + (size_t)((k - 1 + (d - 1)) >> 1)];
    if (k + 1 >= -(d - 1) && k + 1 <= d - 1)
      insV = ar->trace[prevOff + (size_t)((k + 1 + (d - 1)) >> 1)];
    bool canDel = delV >= 0 && delV < N;
    bool canIns = insV >= 0 && insV - k <= M;
    if (!canDel && !canIns) {
      ok = false;
      break;
    }
    int32_t delX = canDel ? delV + 1 : -1;
    int32_t insX = canIns ? insV : -1;
    bool isDel = canDel && (!canIns || delX >= insX);
    int32_t x0 = isDel ? delX : insX;
    int32_t keep = x - x0;
    if (keep < 0) {
      ok = false;
      break;
    }
    if (keep > 0) {
      Run *no = (Run *)growBuf(ops, &opsCap, opsLen + 1, sizeof(Run));
      if (!no) return false;
      ops = no;
      ops[opsLen].kind = 0;
      ops[opsLen].count = keep;
      opsLen++;
    }
    if (isDel) {
      Run *no = (Run *)growBuf(ops, &opsCap, opsLen + 1, sizeof(Run));
      if (!no) return false;
      ops = no;
      ops[opsLen].kind = 1;
      ops[opsLen].count = 1;
      opsLen++;
      x = x0 - 1;
      y = x0 - k;
    } else {
      Run *no = (Run *)growBuf(ops, &opsCap, opsLen + 1, sizeof(Run));
      if (!no) return false;
      ops = no;
      ops[opsLen].kind = 2;
      ops[opsLen].count = 1;
      opsLen++;
      x = x0;
      y = x0 - k - 1;
    }
  }
  if (!ok || x != y) return false;
  if (x > 0) {
    Run *no = (Run *)growBuf(ops, &opsCap, opsLen + 1, sizeof(Run));
    if (!no) return false;
    ops = no;
    ops[opsLen].kind = 0;
    ops[opsLen].count = x;
    opsLen++;
  }
  for (size_t i = opsLen; i-- > 0;) {
    if (!pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, ops[i].kind, ops[i].count)) return false;
  }
  return true;
}

// ---- patch ----

#define CONTEXT 3

// Compute the change list and hunk grouping from runs. Fills ar->changes
// and ar->hunkStart (hunk i spans changes [hunkStart[i], hunkStart[i+1])).
// Returns the hunk count; *deleted/*inserted get the totals. Returns -1
// on allocation failure.
static int32_t computeHunks(Arena *ar, const Run *runs, size_t nRuns, int32_t *deleted, int32_t *inserted) {
  ar->changesLen = 0;
  ar->hunkLen = 0;
  int32_t o = 0, p = 0;
  *deleted = 0;
  *inserted = 0;
  for (size_t ri = 0; ri < nRuns; ri++) {
    const Run *r = &runs[ri];
    if (r->kind == 0) {
      o += r->count;
      p += r->count;
      continue;
    }
    Change *c = NULL;
    if (ar->changesLen > 0) {
      Change *last = &ar->changes[ar->changesLen - 1];
      if (last->o + last->dels == o && last->p + last->ins == p) c = last;
    }
    if (!c) {
      Change *nc = (Change *)growBuf(ar->changes, &ar->changesCap, ar->changesLen + 1, sizeof(Change));
      if (!nc) return -1;
      ar->changes = nc;
      c = &ar->changes[ar->changesLen];
      c->o = o;
      c->p = p;
      c->dels = 0;
      c->ins = 0;
      ar->changesLen++;
    }
    if (r->kind == 1) {
      c->dels += r->count;
      o += r->count;
      *deleted += r->count;
    } else {
      c->ins += r->count;
      p += r->count;
      *inserted += r->count;
    }
  }
  for (size_t ci = 0; ci < ar->changesLen; ci++) {
    const Change *c = &ar->changes[ci];
    bool merged = false;
    if (ar->hunkLen > 0) {
      const Change *prev = &ar->changes[ci - 1];
      if (c->o - (prev->o + prev->dels) <= 2 * CONTEXT) merged = true;
    }
    if (!merged) {
      int32_t *nh = (int32_t *)growBuf(ar->hunkStart, &ar->hunkCap, ar->hunkLen + 2, sizeof(int32_t));
      if (!nh) return -1;
      ar->hunkStart = nh;
      ar->hunkStart[ar->hunkLen] = (int32_t)ci;
      ar->hunkLen++;
    }
  }
  int32_t *nh = (int32_t *)growBuf(ar->hunkStart, &ar->hunkCap, ar->hunkLen + 1, sizeof(int32_t));
  if (!nh) return -1;
  ar->hunkStart = nh;
  ar->hunkStart[ar->hunkLen] = (int32_t)ar->changesLen;
  return (int32_t)ar->hunkLen;
}

// ---- output (into g_output, bounded; false when full) ----

static bool outBytes(const uint8_t *b, size_t n) {
  if (g_out_len + n > OUTPUT_CAP) return false;
  memcpy(g_output + g_out_len, b, n);
  g_out_len += n;
  return true;
}

static bool outByte(uint8_t c) { return outBytes(&c, 1); }

static bool outAscii(const char *s) { return outBytes((const uint8_t *)s, strlen(s)); }

static bool outInt(int32_t v) {
  char buf[16];
  int len = 0;
  if (v == 0) return outByte((uint8_t)'0');
  while (v > 0) {
    buf[len++] = (char)('0' + (v % 10));
    v /= 10;
  }
  while (len > 0) {
    if (!outByte((uint8_t)buf[--len])) return false;
  }
  return true;
}

// --- UTF-16 patch emission (fallback path) ---

static bool patchPut(uint16_t c) {
  uint16_t *np = (uint16_t *)growBuf(g_arena.patch, &g_arena.patchCap, g_arena.patchLen + 1, sizeof(uint16_t));
  if (!np) return false;
  g_arena.patch = np;
  g_arena.patch[g_arena.patchLen++] = c;
  return true;
}

static bool patchAscii(const char *s) {
  while (*s) {
    if (!patchPut((uint16_t)(uint8_t)*s++)) return false;
  }
  return true;
}

static bool patchInt(int32_t v) {
  char buf[16];
  int len = 0;
  if (v == 0) return patchPut((uint16_t)'0');
  while (v > 0) {
    buf[len++] = (char)('0' + (v % 10));
    v /= 10;
  }
  while (len > 0) {
    if (!patchPut((uint16_t)buf[--len])) return false;
  }
  return true;
}

static bool emitRunU16(Arena *ar, uint16_t op, const uint16_t *text, const Line *lines,
                       int32_t a, int32_t b, bool textBare, int32_t totalLines) {
  if (b <= a) return true;
  if (!patchPut(op)) return false;
  const Line *first = &lines[a];
  for (uint32_t i = 0; i < first->len; i++) {
    if (!patchPut(text[first->start + i])) return false;
  }
  for (int32_t i = a + 1; i < b; i++) {
    if (!patchPut((uint16_t)'\n')) return false;
    if (!patchPut(op)) return false;
    const Line *ln = &lines[i];
    for (uint32_t k = 0; k < ln->len; k++) {
      if (!patchPut(text[ln->start + k])) return false;
    }
  }
  if (!patchPut((uint16_t)'\n')) return false;
  if (textBare && b == totalLines) {
    if (!patchPut((uint16_t)'%')) return false;
    if (!patchPut((uint16_t)'\n')) return false;
  }
  return true;
}

static bool buildPatchU16(Arena *ar, int32_t n, int32_t m, const Run *runs, size_t nRuns) {
  int32_t deleted = 0, inserted = 0;
  int32_t nHunks = computeHunks(ar, runs, nRuns, &deleted, &inserted);
  if (nHunks < 0) return false;
  if (!patchAscii("makefun-diff/1 old=")) return false;
  if (!patchInt(n)) return false;
  if (!patchAscii(" new=")) return false;
  if (!patchInt(m)) return false;
  if (!patchAscii(" hunks=")) return false;
  if (!patchInt(nHunks)) return false;
  if (!patchAscii(" deleted=")) return false;
  if (!patchInt(deleted)) return false;
  if (!patchAscii(" inserted=")) return false;
  if (!patchInt(inserted)) return false;
  if (!patchPut((uint16_t)'\n')) return false;

  for (int32_t hi = 0; hi < nHunks; hi++) {
    int32_t cs = ar->hunkStart[hi];
    int32_t ce = ar->hunkStart[hi + 1];
    const Change *first = &ar->changes[cs];
    const Change *last = &ar->changes[ce - 1];
    int32_t oldStart = first->o - CONTEXT > 0 ? first->o - CONTEXT : 0;
    int32_t newStart = first->p - (first->o - oldStart);
    int32_t after = n - (last->o + last->dels) < CONTEXT ? n - (last->o + last->dels) : CONTEXT;
    int32_t oldEnd = last->o + last->dels + after;
    int32_t newEnd = last->p + last->ins + after;
    if (!patchAscii("@ ")) return false;
    if (!patchInt(oldStart + 1)) return false;
    if (!patchPut((uint16_t)' ')) return false;
    if (!patchInt(oldEnd - oldStart)) return false;
    if (!patchPut((uint16_t)' ')) return false;
    if (!patchInt(newStart + 1)) return false;
    if (!patchPut((uint16_t)' ')) return false;
    if (!patchInt(newEnd - newStart)) return false;
    if (!patchPut((uint16_t)'\n')) return false;
    int32_t at = oldStart;
    bool oldBare = n > 0 && ar->oldLines[n - 1].bare != 0;
    bool newBare = m > 0 && ar->newLines[m - 1].bare != 0;
    for (int32_t ci = cs; ci < ce; ci++) {
      const Change *c = &ar->changes[ci];
      if (!emitRunU16(ar, (uint16_t)'=', ar->oldText, ar->oldLines, at, c->o, oldBare, n)) return false;
      if (!emitRunU16(ar, (uint16_t)'-', ar->oldText, ar->oldLines, c->o, c->o + c->dels, oldBare, n)) return false;
      if (!emitRunU16(ar, (uint16_t)'+', ar->newText, ar->newLines, c->p, c->p + c->ins, newBare, m)) return false;
      at = c->o + c->dels;
    }
    if (!emitRunU16(ar, (uint16_t)'=', ar->oldText, ar->oldLines, at, oldEnd, oldBare, n)) return false;
  }
  return true;
}

// --- raw JSON patch emission (fast path) ---
// Emits the patch as a JSON string literal directly into g_output: the raw
// line slices are memcpy'd (already JSON-escaped), so there is no
// unescaping or re-escaping. A real newline in the patch is written as the
// two bytes \ n; a bare last line is followed by % \ n.

// Emit one patch run as JSON: op + raw slices, each line followed by \n
// (escaped), and a bare last line followed by % \n. Bulk: one bounds
// check for the whole run, then direct pointer writes (no per-line calls).
static bool emitRunRaw(Arena *ar, uint8_t op, const uint8_t *span, const RawLine *lines,
                       int32_t a, int32_t b, bool textBare, int32_t totalLines) {
  (void)ar;
  if (b <= a) return true;
  size_t total = 0;
  for (int32_t i = a; i < b; i++) total += 1 + (size_t)lines[i].len + 2;
  if (textBare && b == totalLines) total += 3;
  if (g_out_len + total > OUTPUT_CAP) return false;
  uint8_t *dst = g_output + g_out_len;
  for (int32_t i = a; i < b; i++) {
    const RawLine *ln = &lines[i];
    *dst++ = op;
    memcpy(dst, span + ln->start, ln->len);
    dst += ln->len;
    *dst++ = (uint8_t)'\\';
    *dst++ = (uint8_t)'n';
  }
  if (textBare && b == totalLines) {
    *dst++ = (uint8_t)'%';
    *dst++ = (uint8_t)'\\';
    *dst++ = (uint8_t)'n';
  }
  g_out_len += total;
  return true;
}

static bool buildPatchRaw(Arena *ar, const uint8_t *oldSpan, const uint8_t *newSpan,
                          int32_t n, int32_t m, const Run *runs, size_t nRuns) {
  int32_t deleted = 0, inserted = 0;
  int32_t nHunks = computeHunks(ar, runs, nRuns, &deleted, &inserted);
  if (nHunks < 0) return false;
  if (!outByte((uint8_t)'"')) return false;
  if (!outAscii("makefun-diff/1 old=")) return false;
  if (!outInt(n)) return false;
  if (!outAscii(" new=")) return false;
  if (!outInt(m)) return false;
  if (!outAscii(" hunks=")) return false;
  if (!outInt(nHunks)) return false;
  if (!outAscii(" deleted=")) return false;
  if (!outInt(deleted)) return false;
  if (!outAscii(" inserted=")) return false;
  if (!outInt(inserted)) return false;
  if (!outByte((uint8_t)'\\')) return false;
  if (!outByte((uint8_t)'n')) return false;

  bool oldBare = n > 0 && ar->oldRLines[n - 1].bare != 0;
  bool newBare = m > 0 && ar->newRLines[m - 1].bare != 0;
  for (int32_t hi = 0; hi < nHunks; hi++) {
    int32_t cs = ar->hunkStart[hi];
    int32_t ce = ar->hunkStart[hi + 1];
    const Change *first = &ar->changes[cs];
    const Change *last = &ar->changes[ce - 1];
    int32_t oldStart = first->o - CONTEXT > 0 ? first->o - CONTEXT : 0;
    int32_t newStart = first->p - (first->o - oldStart);
    int32_t after = n - (last->o + last->dels) < CONTEXT ? n - (last->o + last->dels) : CONTEXT;
    int32_t oldEnd = last->o + last->dels + after;
    int32_t newEnd = last->p + last->ins + after;
    if (!outAscii("@ ")) return false;
    if (!outInt(oldStart + 1)) return false;
    if (!outByte((uint8_t)' ')) return false;
    if (!outInt(oldEnd - oldStart)) return false;
    if (!outByte((uint8_t)' ')) return false;
    if (!outInt(newStart + 1)) return false;
    if (!outByte((uint8_t)' ')) return false;
    if (!outInt(newEnd - newStart)) return false;
    if (!outByte((uint8_t)'\\')) return false;
    if (!outByte((uint8_t)'n')) return false;
    int32_t at = oldStart;
    for (int32_t ci = cs; ci < ce; ci++) {
      const Change *c = &ar->changes[ci];
      if (!emitRunRaw(ar, (uint8_t)'=', oldSpan, ar->oldRLines, at, c->o, oldBare, n)) return false;
      if (!emitRunRaw(ar, (uint8_t)'-', oldSpan, ar->oldRLines, c->o, c->o + c->dels, oldBare, n)) return false;
      if (!emitRunRaw(ar, (uint8_t)'+', newSpan, ar->newRLines, c->p, c->p + c->ins, newBare, m)) return false;
      at = c->o + c->dels;
    }
    if (!emitRunRaw(ar, (uint8_t)'=', oldSpan, ar->oldRLines, at, oldEnd, oldBare, n)) return false;
  }
  if (!outByte((uint8_t)'"')) return false;
  return true;
}

// ---- top level (fallback, UTF-16) ----

static int32_t countLinesU16(const uint16_t *s, size_t n) {
  if (n == 0) return 0;
  int32_t cnt = 0;
  for (size_t i = 0; i < n; i++) {
    if (s[i] == 0x000A) cnt++;
  }
  return s[n - 1] == 0x000A ? cnt : cnt + 1;
}

// Returns false on an internal failure (caller falls back to JS).
static bool runDiffU16(Arena *ar, const uint16_t *oldText, size_t oldLen, const uint16_t *newText,
                       size_t newLen) {
  ar->patchLen = 0;
  if (oldLen == newLen && (oldLen == 0 || memcmp(oldText, newText, oldLen * sizeof(uint16_t)) == 0)) {
    int32_t n = countLinesU16(oldText, oldLen);
    if (!patchAscii("makefun-diff/1 old=")) return false;
    if (!patchInt(n)) return false;
    if (!patchAscii(" new=")) return false;
    if (!patchInt(n)) return false;
    if (!patchAscii(" hunks=0 deleted=0 inserted=0\n")) return false;
    return true;
  }

  size_t minLen = oldLen < newLen ? oldLen : newLen;
  size_t preUnits = commonPrefixU16(oldText, newText, minLen);
  while (preUnits > 0 && oldText[preUnits - 1] != 0x000A) preUnits--;
  size_t sufUnits = commonSuffixU16(oldText, oldLen, newText, newLen);
  size_t sufStart = oldLen;
  if (sufUnits > 0) {
    size_t s = oldLen - sufUnits;
    size_t sNew = newLen - sufUnits;
    bool oldBoundary = (s == 0 || oldText[s - 1] == 0x000A);
    bool newBoundary = (sNew == 0 || newText[sNew - 1] == 0x000A);
    if (oldBoundary && newBoundary) {
      sufStart = s;
    } else {
      size_t t = s;
      while (t < oldLen && oldText[t] != 0x000A) t++;
      sufStart = (t < oldLen) ? t + 1 : oldLen;
    }
  }
  if (sufStart < preUnits) sufStart = oldLen;
  int32_t preL = (int32_t)countNewlinesU16(oldText, preUnits);
  size_t sufLenU = oldLen - sufStart;
  int32_t sufL = (int32_t)(countNewlinesU16(oldText + sufStart, sufLenU) +
                           ((sufLenU > 0 && oldText[oldLen - 1] != 0x000A) ? 1 : 0));

  if (!splitLinesInto(oldText, oldLen, &ar->oldLines, &ar->oldLinesLen, &ar->oldLinesCap)) return false;
  if (!splitLinesInto(newText, newLen, &ar->newLines, &ar->newLinesLen, &ar->newLinesCap)) return false;
  int32_t n = (int32_t)ar->oldLinesLen;
  int32_t m = (int32_t)ar->newLinesLen;
  if (preL + sufL > n) sufL = n - preL;
  if (preL + sufL > m) sufL = m - preL;
  if (sufL < 0) sufL = 0;
  int32_t oLo = preL;
  int32_t oHi = n - sufL;
  int32_t nLo = preL;
  int32_t nHi = m - sufL;
  if (!internMiddleU16(ar, oLo, oHi, nLo, nHi)) return false;
  int32_t nMid = oHi - oLo;
  int32_t mMid = nHi - nLo;

  int32_t idPre = 0;
  while (idPre < nMid && idPre < mMid && ar->oldIds[idPre] == ar->newIds[idPre]) idPre++;
  int32_t idSuf = 0;
  while (idSuf < nMid - idPre && idSuf < mMid - idPre &&
         ar->oldIds[nMid - 1 - idSuf] == ar->newIds[mMid - 1 - idSuf])
    idSuf++;

  int32_t a0 = idPre;
  int32_t a1 = nMid - idSuf;
  int32_t b0 = idPre;
  int32_t b1 = mMid - idSuf;
  int32_t base = preL + idPre;
  AnchorResult anchors;
  if (!solidAnchors(ar, ar->oldIds, ar->newIds, a0, a1, b0, b1, ar->distinct, &anchors)) return false;
  int32_t dUpper = (a1 - a0) + (b1 - b0) - 2 * anchors.lisLen;

  ar->runsLen = 0;
  if (base > 0 && !pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 0, base)) return false;
  {
    int32_t pa = a0, pb = b0;
    int32_t i = 0;
    while (i < anchors.count) {
      int32_t x = ar->ax[i];
      int32_t y = ar->ay[i];
      if (!appendSegmentRuns(ar, ar->oldIds, ar->newIds, pa, x, pb, y, dUpper)) return false;
      int32_t runLen = 1;
      while (i + runLen < anchors.count && ar->ax[i + runLen] == x + runLen &&
             ar->ay[i + runLen] == y + runLen)
        runLen++;
      if (ar->runsLen > 0 && ar->runs[ar->runsLen - 1].kind == 0)
        ar->runs[ar->runsLen - 1].count += runLen;
      else if (!pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 0, runLen)) return false;
      pa = x + runLen;
      pb = y + runLen;
      i += runLen;
    }
    if (!appendSegmentRuns(ar, ar->oldIds, ar->newIds, pa, a1, pb, b1, dUpper)) return false;
  }
  int32_t sufTotal = sufL + idSuf;
  if (sufTotal > 0) {
    if (ar->runsLen > 0 && ar->runs[ar->runsLen - 1].kind == 0) ar->runs[ar->runsLen - 1].count += sufTotal;
    else if (!pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 0, sufTotal)) return false;
  }

  int32_t anchorD = 0;
  for (size_t i = 0; i < ar->runsLen; i++) {
    if (ar->runs[i].kind != 0) anchorD += ar->runs[i].count;
  }
  if (anchorD <= 700) {
    ar->runs2Len = 0;
    if (base > 0 && !pushRun(&ar->runs2, &ar->runs2Len, &ar->runs2Cap, 0, base)) return false;
    Run *saveRuns = ar->runs;
    size_t saveLen = ar->runsLen, saveCap = ar->runsCap;
    ar->runs = ar->runs2;
    ar->runsLen = ar->runs2Len;
    ar->runsCap = ar->runs2Cap;
    bool ok = appendSegmentRuns(ar, ar->oldIds, ar->newIds, a0, a1, b0, b1, dUpper);
    ar->runs2 = ar->runs;
    ar->runs2Len = ar->runsLen;
    ar->runs2Cap = ar->runsCap;
    ar->runs = saveRuns;
    ar->runsLen = saveLen;
    ar->runsCap = saveCap;
    if (!ok) return false;
    if (sufTotal > 0) {
      if (ar->runs2Len > 0 && ar->runs2[ar->runs2Len - 1].kind == 0)
        ar->runs2[ar->runs2Len - 1].count += sufTotal;
      else if (!pushRun(&ar->runs2, &ar->runs2Len, &ar->runs2Cap, 0, sufTotal)) return false;
    }
    return buildPatchU16(ar, n, m, ar->runs2, ar->runs2Len);
  }

  return buildPatchU16(ar, n, m, ar->runs, ar->runsLen);
}

// ---- top level (fast path, raw JSON) ----

// Whether the raw span ends with a real JSON newline (the last two bytes
// are a real "\n" pair ending exactly at len).
static bool endsWithRealNewline(const uint8_t *s, size_t len) {
  if (len < 2) return false;
  return isRealNewlineAt(s, len - 2, len);
}

// Diff one case on raw JSON spans. Emits the patch as a JSON string literal
// into g_output (the caller adds ',' / '[' / ']' around it).
// Returns 1 on success, 0 when the case needs the fallback path (forbidden
// escape), -1 on internal failure (caller falls back to JS).
static int runDiffRaw(Arena *ar, const uint8_t *oldSpan, size_t oldLen, const uint8_t *newSpan,
                      size_t newLen) {
  if (oldLen == newLen && (oldLen == 0 || memcmp(oldSpan, newSpan, oldLen) == 0)) {
    size_t nl = countRealNewlinesRaw(oldSpan, 0, oldLen);
    bool bare = oldLen > 0 && !endsWithRealNewline(oldSpan, oldLen);
    int32_t n = (int32_t)nl + (bare ? 1 : 0);
    if (!outByte((uint8_t)'"')) return -1;
    if (!outAscii("makefun-diff/1 old=")) return -1;
    if (!outInt(n)) return -1;
    if (!outAscii(" new=")) return -1;
    if (!outInt(n)) return -1;
    if (!outAscii(" hunks=0 deleted=0 inserted=0")) return -1;
    if (!outByte((uint8_t)'\\')) return -1;
    if (!outByte((uint8_t)'n')) return -1;
    if (!outByte((uint8_t)'"')) return -1;
    return 1;
  }

  bool oldBare = false, newBare = false;
  if (!scanRawSpan(oldSpan, oldLen, &ar->oldRLines, &ar->oldRLinesLen, &ar->oldRLinesCap, &oldBare))
    return 0;
  if (!scanRawSpan(newSpan, newLen, &ar->newRLines, &ar->newRLinesLen, &ar->newRLinesCap, &newBare))
    return 0;
  int32_t n = (int32_t)ar->oldRLinesLen;
  int32_t m = (int32_t)ar->newRLinesLen;

  size_t minLen = oldLen < newLen ? oldLen : newLen;
  size_t P = commonPrefixRaw(oldSpan, newSpan, minLen);
  size_t prefixBytes = lastRealNewlineEnd(oldSpan, 0, P);
  int32_t preL = 0;
  for (int32_t i = 0; i < n; i++) {
    const RawLine *ln = &ar->oldRLines[i];
    size_t occEnd = (size_t)ln->start + ln->len + (ln->bare ? 0 : 2);
    if (occEnd <= prefixBytes) preL++;
    else break;
  }

  size_t S = commonSuffixRaw(oldSpan, oldLen, newSpan, newLen);
  size_t sufStartOld = firstRealNewlineEnd(oldSpan, oldLen - S, oldLen);
  size_t sufStartNew = firstRealNewlineEnd(newSpan, newLen - S, newLen);
  int32_t sufL = 0;
  if (sufStartOld < oldLen || sufStartNew < newLen) {
    if (oldLen - sufStartOld == newLen - sufStartNew) {
      for (int32_t i = n - 1; i >= 0; i--) {
        if ((size_t)ar->oldRLines[i].start >= sufStartOld) sufL++;
        else break;
      }
    } else {
      sufStartOld = oldLen;
      sufStartNew = newLen;
      sufL = 0;
    }
  }
  if (sufStartOld < prefixBytes) {
    sufStartOld = oldLen;
    sufStartNew = newLen;
    sufL = 0;
  }
  if (preL + sufL > n) sufL = n - preL;
  if (preL + sufL > m) sufL = m - preL;
  if (sufL < 0) sufL = 0;
  (void)sufStartNew;

  int32_t oLo = preL;
  int32_t oHi = n - sufL;
  int32_t nLo = preL;
  int32_t nHi = m - sufL;
  if (!internMiddleRaw(ar, oldSpan, newSpan, oLo, oHi, nLo, nHi)) return -1;
  int32_t nMid = oHi - oLo;
  int32_t mMid = nHi - nLo;

  int32_t idPre = 0;
  while (idPre < nMid && idPre < mMid && ar->oldIds[idPre] == ar->newIds[idPre]) idPre++;
  int32_t idSuf = 0;
  while (idSuf < nMid - idPre && idSuf < mMid - idPre &&
         ar->oldIds[nMid - 1 - idSuf] == ar->newIds[mMid - 1 - idSuf])
    idSuf++;

  int32_t a0 = idPre;
  int32_t a1 = nMid - idSuf;
  int32_t b0 = idPre;
  int32_t b1 = mMid - idSuf;
  int32_t base = preL + idPre;
  AnchorResult anchors;
  if (!solidAnchors(ar, ar->oldIds, ar->newIds, a0, a1, b0, b1, ar->distinct, &anchors)) return -1;
  int32_t dUpper = (a1 - a0) + (b1 - b0) - 2 * anchors.lisLen;

  ar->runsLen = 0;
  if (base > 0 && !pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 0, base)) return -1;
  {
    int32_t pa = a0, pb = b0;
    int32_t i = 0;
    while (i < anchors.count) {
      int32_t x = ar->ax[i];
      int32_t y = ar->ay[i];
      if (!appendSegmentRuns(ar, ar->oldIds, ar->newIds, pa, x, pb, y, dUpper)) return -1;
      int32_t runLen = 1;
      while (i + runLen < anchors.count && ar->ax[i + runLen] == x + runLen &&
             ar->ay[i + runLen] == y + runLen)
        runLen++;
      if (ar->runsLen > 0 && ar->runs[ar->runsLen - 1].kind == 0)
        ar->runs[ar->runsLen - 1].count += runLen;
      else if (!pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 0, runLen)) return -1;
      pa = x + runLen;
      pb = y + runLen;
      i += runLen;
    }
    if (!appendSegmentRuns(ar, ar->oldIds, ar->newIds, pa, a1, pb, b1, dUpper)) return -1;
  }
  int32_t sufTotal = sufL + idSuf;
  if (sufTotal > 0) {
    if (ar->runsLen > 0 && ar->runs[ar->runsLen - 1].kind == 0) ar->runs[ar->runsLen - 1].count += sufTotal;
    else if (!pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 0, sufTotal)) return -1;
  }

  int32_t anchorD = 0;
  for (size_t i = 0; i < ar->runsLen; i++) {
    if (ar->runs[i].kind != 0) anchorD += ar->runs[i].count;
  }
  if (anchorD <= 700) {
    ar->runs2Len = 0;
    if (base > 0 && !pushRun(&ar->runs2, &ar->runs2Len, &ar->runs2Cap, 0, base)) return -1;
    Run *saveRuns = ar->runs;
    size_t saveLen = ar->runsLen, saveCap = ar->runsCap;
    ar->runs = ar->runs2;
    ar->runsLen = ar->runs2Len;
    ar->runsCap = ar->runs2Cap;
    bool ok = appendSegmentRuns(ar, ar->oldIds, ar->newIds, a0, a1, b0, b1, dUpper);
    ar->runs2 = ar->runs;
    ar->runs2Len = ar->runsLen;
    ar->runs2Cap = ar->runsCap;
    ar->runs = saveRuns;
    ar->runsLen = saveLen;
    ar->runsCap = saveCap;
    if (!ok) return -1;
    if (sufTotal > 0) {
      if (ar->runs2Len > 0 && ar->runs2[ar->runs2Len - 1].kind == 0)
        ar->runs2[ar->runs2Len - 1].count += sufTotal;
      else if (!pushRun(&ar->runs2, &ar->runs2Len, &ar->runs2Cap, 0, sufTotal)) return -1;
    }
    if (!buildPatchRaw(ar, oldSpan, newSpan, n, m, ar->runs2, ar->runs2Len)) return -1;
    return 1;
  }

  if (!buildPatchRaw(ar, oldSpan, newSpan, n, m, ar->runs, ar->runsLen)) return -1;
  return 1;
}

// ---- JSON file pipeline (fallback path: decode + re-escape) ----

// Decode one UTF-8 sequence starting at p (p < end). Returns the code
// point and advances p. Invalid bytes yield U+FFFD (matching Node's
// readFileSync UTF-8 decoding).
static uint32_t decodeUtf8(const uint8_t **pp, const uint8_t *end) {
  const uint8_t *p = *pp;
  uint8_t c = *p;
  if (c < 0x80) {
    *pp = p + 1;
    return c;
  }
  if (c >= 0xC2 && c <= 0xDF && p + 1 < end && (p[1] & 0xC0) == 0x80) {
    uint32_t cp = ((uint32_t)(c & 0x1F) << 6) | (p[1] & 0x3F);
    *pp = p + 2;
    return cp;
  }
  if (c >= 0xE0 && c <= 0xEF && p + 2 < end && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80) {
    uint32_t cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(p[1] & 0x3F) << 6) | (p[2] & 0x3F);
    if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) {
      *pp = p + 1;
      return 0xFFFD;
    }
    *pp = p + 3;
    return cp;
  }
  if (c >= 0xF0 && c <= 0xF4 && p + 3 < end && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80 &&
      (p[3] & 0xC0) == 0x80) {
    uint32_t cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(p[1] & 0x3F) << 12) |
                  ((uint32_t)(p[2] & 0x3F) << 6) | (p[3] & 0x3F);
    if (cp < 0x10000 || cp > 0x10FFFF) {
      *pp = p + 1;
      return 0xFFFD;
    }
    *pp = p + 4;
    return cp;
  }
  *pp = p + 1;
  return 0xFFFD;
}

static int hexVal(uint8_t c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

// Decode a JSON string span (raw bytes between the quotes, not including
// them) into UTF-16 code units, exactly as JSON.parse would. Returns false
// on malformed input.
static bool decodeJsonString(const uint8_t *s, size_t len, uint16_t **out, size_t *outLen,
                             size_t *outCap) {
  uint16_t *dst = (uint16_t *)growBuf(*out, outCap, len + 1, sizeof(uint16_t));
  if (!dst) return false;
  *out = dst;
  size_t j = 0;
  bool hasBackslash = false;
  bool hasHigh = false;
  for (size_t i = 0; i < len; i++) {
    if (s[i] == '\\') {
      hasBackslash = true;
      break;
    }
    if (s[i] >= 0x80) hasHigh = true;
  }
  if (!hasBackslash && !hasHigh) {
    for (size_t i = 0; i < len; i++) dst[j++] = (uint16_t)s[i];
    *outLen = j;
    return true;
  }
  if (!hasBackslash) {
    const uint8_t *p = s;
    const uint8_t *end = s + len;
    while (p < end) {
      uint32_t cp = decodeUtf8(&p, end);
      if (cp < 0x10000) {
        dst[j++] = (uint16_t)cp;
      } else {
        dst[j++] = (uint16_t)(0xD800 + ((cp - 0x10000) >> 10));
        dst[j++] = (uint16_t)(0xDC00 + ((cp - 0x10000) & 0x3FF));
      }
    }
    *outLen = j;
    return true;
  }
  const uint8_t *p = s;
  const uint8_t *end = s + len;
  while (p < end) {
    const uint8_t *q = p;
    while (q < end && *q != '\\' && *q < 0x80) q++;
    size_t runLen = (size_t)(q - p);
    for (size_t k = 0; k < runLen; k++) dst[j++] = (uint16_t)p[k];
    p = q;
    if (p >= end) break;
    uint8_t c = *p;
    if (c == '\\') {
      p++;
      if (p >= end) return false;
      uint8_t e = *p;
      p++;
      switch (e) {
        case '"': dst[j++] = (uint16_t)'"'; break;
        case '\\': dst[j++] = (uint16_t)'\\'; break;
        case '/': dst[j++] = (uint16_t)'/'; break;
        case 'b': dst[j++] = 0x0008; break;
        case 'f': dst[j++] = 0x000C; break;
        case 'n': dst[j++] = 0x000A; break;
        case 'r': dst[j++] = 0x000D; break;
        case 't': dst[j++] = 0x0009; break;
        case 'u': {
          if (p + 4 > end) return false;
          int v = 0;
          for (int k = 0; k < 4; k++) {
            int h = hexVal(p[k]);
            if (h < 0) return false;
            v = (v << 4) | h;
          }
          p += 4;
          dst[j++] = (uint16_t)v;
          break;
        }
        default:
          return false;
      }
    } else {
      uint32_t cp = decodeUtf8(&p, end);
      if (cp < 0x10000) {
        dst[j++] = (uint16_t)cp;
      } else {
        dst[j++] = (uint16_t)(0xD800 + ((cp - 0x10000) >> 10));
        dst[j++] = (uint16_t)(0xDC00 + ((cp - 0x10000) & 0x3FF));
      }
    }
  }
  *outLen = j;
  return true;
}

// Find the closing quote of a JSON string: p points at the opening quote.
// Returns the pointer just past the closing quote, or NULL if not found.
// v128: compares 16 bytes at a time against '"' and '\\'.
static const uint8_t *findStringEnd(const uint8_t *p, const uint8_t *end) {
  const uint8_t *q = p + 1;
  const v128_t quote = wasm_i8x16_splat((int8_t)0x22);
  const v128_t bs = wasm_i8x16_splat((int8_t)0x5C);
  while (q + 16 <= end) {
    v128_t v = wasm_v128_load(q);
    int mq = wasm_i8x16_bitmask(wasm_i8x16_eq(v, quote));
    int mb = wasm_i8x16_bitmask(wasm_i8x16_eq(v, bs));
    int both = mq | mb;
    if (both == 0) {
      q += 16;
      continue;
    }
    unsigned bit = (unsigned)__builtin_ctz((unsigned)both);
    const uint8_t *hit = q + bit;
    if (mq & (1 << bit)) return hit + 1;
    q = hit + 2;
  }
  while (q < end) {
    uint8_t c = *q;
    if (c == '\\') {
      q += 2;
      continue;
    }
    if (c == '"') return q + 1;
    q++;
  }
  return NULL;
}

static bool skipJsonValue(const uint8_t **pp, const uint8_t *end);

static bool skipJsonString(const uint8_t **pp, const uint8_t *end) {
  const uint8_t *p = *pp;
  if (p >= end || *p != '"') return false;
  const uint8_t *close = findStringEnd(p, end);
  if (!close) return false;
  *pp = close;
  return true;
}

static bool skipJsonValue(const uint8_t **pp, const uint8_t *end) {
  const uint8_t *p = *pp;
  while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
  if (p >= end) return false;
  uint8_t c = *p;
  if (c == '"') {
    *pp = p;
    return skipJsonString(pp, end);
  }
  if (c == '{') {
    p++;
    while (true) {
      while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
      if (p >= end) return false;
      if (*p == '}') {
        p++;
        *pp = p;
        return true;
      }
      *pp = p;
      if (!skipJsonString(pp, end)) return false;
      p = *pp;
      while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
      if (p >= end || *p != ':') return false;
      p++;
      *pp = p;
      if (!skipJsonValue(pp, end)) return false;
      p = *pp;
      while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
      if (p >= end) return false;
      if (*p == ',') {
        p++;
        continue;
      }
      if (*p == '}') {
        p++;
        *pp = p;
        return true;
      }
      return false;
    }
  }
  if (c == '[') {
    p++;
    while (true) {
      while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
      if (p >= end) return false;
      if (*p == ']') {
        p++;
        *pp = p;
        return true;
      }
      *pp = p;
      if (!skipJsonValue(pp, end)) return false;
      p = *pp;
      while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
      if (p >= end) return false;
      if (*p == ',') {
        p++;
        continue;
      }
      if (*p == ']') {
        p++;
        *pp = p;
        return true;
      }
      return false;
    }
  }
  while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\n' &&
         *p != '\r')
    p++;
  *pp = p;
  return true;
}

static bool readJsonStringSpan(const uint8_t **pp, const uint8_t *end, const uint8_t **spanStart,
                               size_t *spanLen) {
  const uint8_t *p = *pp;
  if (p >= end || *p != '"') return false;
  const uint8_t *close = findStringEnd(p, end);
  if (!close) return false;
  *spanStart = p + 1;
  *spanLen = (size_t)(close - 1 - (p + 1));
  *pp = close;
  return true;
}

static void skipWs(const uint8_t **pp, const uint8_t *end) {
  const uint8_t *p = *pp;
  while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
  *pp = p;
}

// Parse one JSON object, capturing the spans of any "old"/"new" string
// values found in it or in nested objects (the case format nests them
// under "input"). Returns false on malformed input. *p must point at the
// opening '{'; on success it points just past the closing '}'.
static bool scanObjectForSpans(const uint8_t **pp, const uint8_t *end, const uint8_t **oldSpan,
                               size_t *oldLen, const uint8_t **newSpan, size_t *newLen, int depth) {
  const uint8_t *p = *pp;
  if (depth > 8) return false;
  if (p >= end || *p != '{') return false;
  p++;
  while (true) {
    skipWs(&p, end);
    if (p >= end) return false;
    if (*p == '}') {
      p++;
      *pp = p;
      return true;
    }
    const uint8_t *keyStart = NULL;
    size_t keyLen = 0;
    if (!readJsonStringSpan(&p, end, &keyStart, &keyLen)) return false;
    skipWs(&p, end);
    if (p >= end || *p != ':') return false;
    p++;
    skipWs(&p, end);
    if (p >= end) return false;
    bool isOld = keyLen == 3 && memcmp(keyStart, "old", 3) == 0;
    bool isNew = keyLen == 3 && memcmp(keyStart, "new", 3) == 0;
    if (isOld || isNew) {
      const uint8_t *span = NULL;
      size_t slen = 0;
      if (!readJsonStringSpan(&p, end, &span, &slen)) return false;
      if (isOld) {
        *oldSpan = span;
        *oldLen = slen;
      } else {
        *newSpan = span;
        *newLen = slen;
      }
    } else if (*p == '{') {
      if (!scanObjectForSpans(&p, end, oldSpan, oldLen, newSpan, newLen, depth + 1)) return false;
    } else {
      if (!skipJsonValue(&p, end)) return false;
    }
    skipWs(&p, end);
    if (p >= end) return false;
    if (*p == ',') {
      p++;
      continue;
    }
    if (*p == '}') {
      p++;
      *pp = p;
      return true;
    }
    return false;
  }
}

static const char kHexLower[] = "0123456789abcdef";

// Append one code point as UTF-8 bytes into g_output.
static bool appendUtf8Out(uint32_t cp) {
  uint8_t buf[4];
  size_t n = 0;
  if (cp < 0x80) {
    buf[n++] = (uint8_t)cp;
  } else if (cp < 0x800) {
    buf[n++] = (uint8_t)(0xC0 | (cp >> 6));
    buf[n++] = (uint8_t)(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    buf[n++] = (uint8_t)(0xE0 | (cp >> 12));
    buf[n++] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
    buf[n++] = (uint8_t)(0x80 | (cp & 0x3F));
  } else {
    buf[n++] = (uint8_t)(0xF0 | (cp >> 18));
    buf[n++] = (uint8_t)(0x80 | ((cp >> 12) & 0x3F));
    buf[n++] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
    buf[n++] = (uint8_t)(0x80 | (cp & 0x3F));
  }
  return outBytes(buf, n);
}

// Append a UTF-16 string as a JSON string literal (with quotes), escaped
// exactly as V8's JSON.stringify does (well-formed: lone surrogates as
// \uXXXX, paired surrogates as the character).
static bool appendJsonEscaped(const uint16_t *s, size_t n) {
  if (!outByte((uint8_t)'"')) return false;
  size_t i = 0;
  while (i < n) {
    size_t k = i;
    while (k < n) {
      uint32_t u = s[k];
      if (u < 0x20 || u == '"' || u == '\\' || u >= 0x7F) break;
      k++;
    }
    if (k > i) {
      size_t runLen = k - i;
      if (g_out_len + runLen > OUTPUT_CAP) return false;
      for (size_t t = 0; t < runLen; t++) g_output[g_out_len++] = (uint8_t)s[i + t];
      i = k;
    }
    if (i >= n) break;
    uint32_t u = s[i];
    if (u == '"') {
      if (!outByte((uint8_t)'\\') || !outByte((uint8_t)'"')) return false;
      i++;
      continue;
    }
    if (u == '\\') {
      if (!outByte((uint8_t)'\\') || !outByte((uint8_t)'\\')) return false;
      i++;
      continue;
    }
    if (u == 0x08) {
      if (!outByte((uint8_t)'\\') || !outByte((uint8_t)'b')) return false;
      i++;
      continue;
    }
    if (u == 0x09) {
      if (!outByte((uint8_t)'\\') || !outByte((uint8_t)'t')) return false;
      i++;
      continue;
    }
    if (u == 0x0A) {
      if (!outByte((uint8_t)'\\') || !outByte((uint8_t)'n')) return false;
      i++;
      continue;
    }
    if (u == 0x0C) {
      if (!outByte((uint8_t)'\\') || !outByte((uint8_t)'f')) return false;
      i++;
      continue;
    }
    if (u == 0x0D) {
      if (!outByte((uint8_t)'\\') || !outByte((uint8_t)'r')) return false;
      i++;
      continue;
    }
    if (u < 0x20) {
      uint8_t buf[6] = {'\\', 'u', '0', '0', (uint8_t)kHexLower[(u >> 4) & 0xF],
                        (uint8_t)kHexLower[u & 0xF]};
      if (!outBytes(buf, 6)) return false;
      i++;
      continue;
    }
    if (u >= 0xD800 && u <= 0xDBFF) {
      if (i + 1 < n && s[i + 1] >= 0xDC00 && s[i + 1] <= 0xDFFF) {
        uint32_t cp = 0x10000 + ((u - 0xD800) << 10) + (s[i + 1] - 0xDC00);
        if (!appendUtf8Out(cp)) return false;
        i += 2;
        continue;
      }
      uint8_t buf[6] = {'\\', 'u', (uint8_t)kHexLower[(u >> 12) & 0xF],
                        (uint8_t)kHexLower[(u >> 8) & 0xF], (uint8_t)kHexLower[(u >> 4) & 0xF],
                        (uint8_t)kHexLower[u & 0xF]};
      if (!outBytes(buf, 6)) return false;
      i++;
      continue;
    }
    if (u >= 0xDC00 && u <= 0xDFFF) {
      uint8_t buf[6] = {'\\', 'u', (uint8_t)kHexLower[(u >> 12) & 0xF],
                        (uint8_t)kHexLower[(u >> 8) & 0xF], (uint8_t)kHexLower[(u >> 4) & 0xF],
                        (uint8_t)kHexLower[u & 0xF]};
      if (!outBytes(buf, 6)) return false;
      i++;
      continue;
    }
    if (!appendUtf8Out(u)) return false;
    i++;
  }
  if (!outByte((uint8_t)'"')) return false;
  return true;
}

// Reset every arena buffer pointer/capacity. Called at the start of each
// case (after the bump heap is reset) so no buffer ever points at memory
// the bump allocator has reclaimed.
static void arenaResetBufs(Arena *ar) {
  ar->oldText = NULL; ar->oldTextCap = 0;
  ar->newText = NULL; ar->newTextCap = 0;
  ar->patch = NULL; ar->patchCap = 0;
  ar->oldLines = NULL; ar->oldLinesCap = 0;
  ar->newLines = NULL; ar->newLinesCap = 0;
  ar->oldRLines = NULL; ar->oldRLinesCap = 0;
  ar->newRLines = NULL; ar->newRLinesCap = 0;
  ar->oldIds = NULL; ar->oldIdsCap = 0;
  ar->newIds = NULL; ar->newIdsCap = 0;
  ar->tab = NULL; ar->tabCap = 0;
  ar->tabGen = NULL; ar->tabGenCap = 0;
  ar->idInfo = NULL; ar->idInfoCap = 0;
  ar->runs = NULL; ar->runsCap = 0;
  ar->runs2 = NULL; ar->runs2Cap = 0;
  ar->trace = NULL; ar->traceCap = 0;
  ar->cntA = NULL; ar->cntACap = 0;
  ar->cntB = NULL; ar->cntBCap = 0;
  ar->posB = NULL; ar->posBCap = 0;
  ar->px = NULL; ar->pxCap = 0;
  ar->py = NULL; ar->pyCap = 0;
  ar->bit = NULL; ar->bitCap = 0;
  ar->lenFrom = NULL; ar->lenFromCap = 0;
  ar->lx = NULL; ar->lxCap = 0;
  ar->ly = NULL; ar->lyCap = 0;
  ar->ax = NULL; ar->axCap = 0;
  ar->ay = NULL; ar->ayCap = 0;
  ar->changes = NULL; ar->changesCap = 0;
  ar->hunkStart = NULL; ar->hunkCap = 0;
}

// ---- file pipeline ----
// The host has copied the input JSON into g_input. Parse the case array,
// diff each case, and write the JSON array of answers into g_output.
// Returns the case count, or -1 on failure (host falls back to JS).
static int32_t runFileImpl(int32_t inLen) {
  Arena *ar = &g_arena;
  const uint8_t *data = g_input;
  const uint8_t *end = data + inLen;
  int32_t count = -1;
  g_out_len = 0;
  g_scratch_top = 0;
  arenaResetBufs(ar);

  if (!outByte((uint8_t)'[')) return -1;
  bool ok = false;
  do {
    const uint8_t *p = data;
    skipWs(&p, end);
    if (p >= end || *p != '[') break;
    p++;
    bool first = true;
    int32_t nCases = 0;
    while (true) {
      skipWs(&p, end);
      if (p >= end) break;
      if (*p == ']') {
        p++;
        ok = true;
        break;
      }
      if (!first) {
        if (*p != ',') break;
        p++;
        skipWs(&p, end);
      }
      first = false;
      const uint8_t *oldSpan = NULL;
      const uint8_t *newSpan = NULL;
      size_t oldLen = 0, newLen = 0;
      if (!scanObjectForSpans(&p, end, &oldSpan, &oldLen, &newSpan, &newLen, 0)) break;
      if (oldSpan == NULL || newSpan == NULL) break;
      // Per-case scratch: reset the bump heap (the output buffer lives in
      // g_output, not the scratch, so it survives the reset) and drop all
      // buffer pointers so nothing references reclaimed memory.
      size_t mark = bmark();
      arenaClearCase(ar);
      arenaResetBufs(ar);
      if (nCases > 0 && !outByte((uint8_t)',')) break;
      int r = runDiffRaw(ar, oldSpan, oldLen, newSpan, newLen);
      if (r == 1) {
        // Patch literal already emitted into g_output.
      } else if (r == 0) {
        // Fallback: decode + U16 diff + re-escape.
        if (!decodeJsonString(oldSpan, oldLen, &ar->oldText, &ar->oldTextLen, &ar->oldTextCap)) { breset(mark); break; }
        if (!decodeJsonString(newSpan, newLen, &ar->newText, &ar->newTextLen, &ar->newTextCap)) { breset(mark); break; }
        if (!runDiffU16(ar, ar->oldText, ar->oldTextLen, ar->newText, ar->newTextLen)) { breset(mark); break; }
        if (!appendJsonEscaped(ar->patch, ar->patchLen)) { breset(mark); break; }
      } else {
        breset(mark);
        break;
      }
      breset(mark);
      nCases++;
    }
    if (!ok) break;
    count = nCases;
  } while (false);

  if (count < 0) return -1;
  if (!outByte((uint8_t)']')) return -1;
  return count;
}

// ---- exports (the host calls these) ----

__attribute__((export_name("input_ptr"))) uint32_t input_ptr(void) {
  return (uint32_t)(uintptr_t)g_input;
}

__attribute__((export_name("input_cap"))) uint32_t input_cap(void) {
  return INPUT_CAP;
}

__attribute__((export_name("output_ptr"))) uint32_t output_ptr(void) {
  return (uint32_t)(uintptr_t)g_output;
}

__attribute__((export_name("output_len"))) uint32_t output_len(void) {
  return (uint32_t)g_out_len;
}

__attribute__((export_name("run_file"))) int32_t run_file(int32_t in_len) {
  if (in_len < 0 || (uint32_t)in_len > INPUT_CAP) return -1;
  return runFileImpl(in_len);
}
