// Native implementation of the diff pipeline (N-API, node_api.h), pure C11.
// No libstdc++, no std::vector, no malloc per line: one reusable flat arena.
// Works on UTF-16 code units for the fallback path (exactly matching the JS
// strings' semantics) and on raw JSON bytes for the fast path (zero-copy:
// the JSON-escaped line slices are diffed and copied in place, never
// unescaped or re-escaped). The JS wrapper (solve.js) falls back to the
// pure-JS pipeline when this module cannot be loaded. runFile() runs the
// whole file pipeline in C (mmap + JSON scan + diff + direct JSON output).

#define NAPI_VERSION 8
#include <node_api.h>

#include <immintrin.h>
#include <nmmintrin.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

// ---------- runtime SIMD dispatch ----------

static bool g_hasAvx2 = false;
static bool g_simdInit = false;

static void initSimd(void) {
  if (g_simdInit) return;
  g_simdInit = true;
#if defined(__GNUC__)
  __builtin_cpu_init();
  g_hasAvx2 = __builtin_cpu_supports("avx2") != 0;
#endif
}

// ---------- small utils ----------

static uint32_t nextPow2(uint32_t n) {
  uint32_t p = 1;
  while (p < n) p <<= 1;
  return p;
}

// Growable buffer helper: returns the (possibly reallocated) pointer.
static void *growBuf(void *p, size_t *cap, size_t need, size_t elem) {
  if (*cap >= need) return p;
  size_t nc = *cap ? *cap : 64;
  while (nc < need) nc <<= 1;
  void *q = realloc(p, nc * elem);
  if (!q) abort();
  *cap = nc;
  return q;
}

// 64-bit hash over a byte span. Hardware CRC32 (SSE4.2) over 8-byte chunks,
// then a final multiply for spread. Verification is exact, so the hash is
// only a distributor.
static uint64_t hashBytes(const uint8_t *b, size_t n, bool bare) {
  uint32_t crc = 0;
  size_t i = 0;
  while (i + 8 <= n) {
    uint64_t x;
    memcpy(&x, b + i, 8);
    crc = (uint32_t)_mm_crc32_u64(crc, x);
    i += 8;
  }
  while (i < n) {
    crc = _mm_crc32_u8(crc, b[i]);
    i++;
  }
  uint64_t h = (uint64_t)crc ^ ((uint64_t)n * 0x9E3779B97F4A7C15ULL);
  h ^= h >> 33;
  h *= 0xFF51AFD7ED558CCDULL;
  h ^= h >> 33;
  if (bare) h ^= 0xA5A5A5A5A5A5A5A5ULL;
  return h;
}

// 64-bit hash over a UTF-16 span (read as bytes; the byte form is injective
// over code units). Same construction as hashBytes.
static uint64_t hashU16(const uint16_t *p, size_t nUnits, bool bare) {
  return hashBytes((const uint8_t *)p, nUnits * 2, bare);
}

// ---------- raw-byte common prefix / suffix (AVX2 memcmp) ----------

// Longest common prefix of a[0..na) and b[0..nb), in bytes. AVX2 path
// (32 bytes/compare) when available, else scalar.
__attribute__((target("avx2"))) static size_t commonPrefixRawAvx2(const uint8_t *a, const uint8_t *b, size_t n) {
  size_t i = 0;
  while (i + 32 <= n) {
    __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
    __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
    __m256i eq = _mm256_cmpeq_epi8(va, vb);
    uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
    if (mask != 0xFFFFFFFFu) {
      uint32_t inv = ~mask;
      unsigned bit = (unsigned)__builtin_ctz(inv);
      return i + bit;
    }
    i += 32;
  }
  while (i < n && a[i] == b[i]) i++;
  return i;
}

static size_t commonPrefixRawScalar(const uint8_t *a, const uint8_t *b, size_t n) {
  size_t i = 0;
  while (i < n && a[i] == b[i]) i++;
  return i;
}

static size_t commonPrefixRaw(const uint8_t *a, const uint8_t *b, size_t n) {
  initSimd();
  return g_hasAvx2 ? commonPrefixRawAvx2(a, b, n) : commonPrefixRawScalar(a, b, n);
}

// Longest common suffix of a[0..na) and b[0..nb), in bytes.
__attribute__((target("avx2"))) static size_t commonSuffixRawAvx2(const uint8_t *a, size_t na, const uint8_t *b, size_t nb) {
  size_t n = na < nb ? na : nb;
  size_t i = 0;
  while (i + 32 <= n) {
    __m256i va = _mm256_loadu_si256((const __m256i *)(a + na - i - 32));
    __m256i vb = _mm256_loadu_si256((const __m256i *)(b + nb - i - 32));
    __m256i eq = _mm256_cmpeq_epi8(va, vb);
    uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
    if (mask != 0xFFFFFFFFu) {
      // Mismatch inside this 32-byte block; find the last equal byte.
      size_t j = 32;
      while (j > 0) {
        j--;
        if (a[na - i - 32 + j] != b[nb - i - 32 + j]) break;
      }
      return i + (31 - j);
    }
    i += 32;
  }
  while (i < n && a[na - 1 - i] == b[nb - 1 - i]) i++;
  return i;
}

static size_t commonSuffixRawScalar(const uint8_t *a, size_t na, const uint8_t *b, size_t nb) {
  size_t n = na < nb ? na : nb;
  size_t i = 0;
  while (i < n && a[na - 1 - i] == b[nb - 1 - i]) i++;
  return i;
}

static size_t commonSuffixRaw(const uint8_t *a, size_t na, const uint8_t *b, size_t nb) {
  initSimd();
  return g_hasAvx2 ? commonSuffixRawAvx2(a, na, b, nb) : commonSuffixRawScalar(a, na, b, nb);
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
  // Count the backslash run ending at i (parity only matters).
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
  // Scan backwards for 'n' preceded by '\\'.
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
      // Real escape only when the backslash run is odd.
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

// ---------- arena (reusable flat buffers, zero malloc/free per case) ----------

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
  // decoded texts (UTF-16), reused across cases (fallback path)
  uint16_t *oldText;
  size_t oldTextLen, oldTextCap;
  uint16_t *newText;
  size_t newTextLen, newTextCap;
  // patch output (UTF-16, fallback path)
  uint16_t *patch;
  size_t patchLen, patchCap;
  // JSON output buffer (UTF-8 bytes)
  uint8_t *out;
  size_t outLen, outCap;
  // line tables (UTF-16, fallback path)
  Line *oldLines;
  size_t oldLinesLen, oldLinesCap;
  Line *newLines;
  size_t newLinesLen, newLinesCap;
  // raw line tables (fast path: spans into the mmap'd JSON)
  RawLine *oldRLines;
  size_t oldRLinesLen, oldRLinesCap;
  RawLine *newRLines;
  size_t newRLinesLen, newRLinesCap;
  // interned ids
  int32_t *oldIds;
  size_t oldIdsLen, oldIdsCap;
  int32_t *newIds;
  size_t newIdsLen, newIdsCap;
  // hash table + id info
  int32_t *tab;
  size_t tabCap;
  IdInfo *idInfo;
  size_t idInfoLen, idInfoCap;
  int32_t distinct;
  // runs + trace
  Run *runs;
  size_t runsLen, runsCap;
  // second runs buffer (small-input exact fallback)
  Run *runs2;
  size_t runs2Len, runs2Cap;
  int32_t *trace;
  size_t traceCap;
  // anchor scratch (each buffer has its own capacity)
  int32_t *cntA, *cntB, *posB;
  size_t cntACap, cntBCap, posBCap;
  int32_t *px, *py, *bit, *lenFrom, *lx, *ly;
  size_t pxCap, pyCap, bitCap, lenFromCap, lxCap, lyCap;
  int32_t *ax, *ay;
  size_t axCap, ayCap;
  // raw JSON spans for the fast path (kept alive by the mmap)
  const uint8_t *rawOld;
  const uint8_t *rawNew;
  // patch hunk scratch
  Change *changes;
  size_t changesLen, changesCap;
  int32_t *hunkStart;
  size_t hunkLen, hunkCap;
} Arena;

static void arenaClearCase(Arena *ar) {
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
}

// ---------- byte-level common prefix / suffix (UTF-16, fallback path) ----------

__attribute__((target("avx2"))) static size_t commonPrefixU16Avx2(const uint16_t *a, const uint16_t *b, size_t n) {
  size_t i = 0;
  while (i + 16 <= n) {
    __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
    __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
    __m256i eq = _mm256_cmpeq_epi16(va, vb);
    uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
    if (mask != 0xFFFFFFFFu) {
      uint32_t inv = ~mask;
      unsigned bit = (unsigned)__builtin_ctz(inv);
      return i + bit / 2;
    }
    i += 16;
  }
  while (i < n && a[i] == b[i]) i++;
  return i;
}

static size_t commonPrefixU16Sse2(const uint16_t *a, const uint16_t *b, size_t n) {
  size_t i = 0;
  while (i + 8 <= n) {
    __m128i va = _mm_loadu_si128((const __m128i *)(a + i));
    __m128i vb = _mm_loadu_si128((const __m128i *)(b + i));
    __m128i eq = _mm_cmpeq_epi16(va, vb);
    int mask = _mm_movemask_epi8(eq);
    if (mask != 0xFFFF) {
      unsigned inv = (unsigned)(~((unsigned)mask)) & 0xFFFFu;
      unsigned bit = (unsigned)__builtin_ctz(inv);
      return i + bit / 2;
    }
    i += 8;
  }
  while (i < n && a[i] == b[i]) i++;
  return i;
}

static size_t commonPrefixU16(const uint16_t *a, const uint16_t *b, size_t n) {
  initSimd();
  return g_hasAvx2 ? commonPrefixU16Avx2(a, b, n) : commonPrefixU16Sse2(a, b, n);
}

__attribute__((target("avx2"))) static size_t commonSuffixU16Avx2(const uint16_t *a, size_t na, const uint16_t *b, size_t nb) {
  size_t n = na < nb ? na : nb;
  size_t i = 0;
  while (i + 16 <= n) {
    __m256i va = _mm256_loadu_si256((const __m256i *)(a + na - i - 16));
    __m256i vb = _mm256_loadu_si256((const __m256i *)(b + nb - i - 16));
    __m256i eq = _mm256_cmpeq_epi16(va, vb);
    uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
    if (mask != 0xFFFFFFFFu) {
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

static size_t commonSuffixU16Sse2(const uint16_t *a, size_t na, const uint16_t *b, size_t nb) {
  size_t n = na < nb ? na : nb;
  size_t i = 0;
  while (i + 8 <= n) {
    __m128i va = _mm_loadu_si128((const __m128i *)(a + na - i - 8));
    __m128i vb = _mm_loadu_si128((const __m128i *)(b + nb - i - 8));
    __m128i eq = _mm_cmpeq_epi16(va, vb);
    int mask = _mm_movemask_epi8(eq);
    if (mask != 0xFFFF) {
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

static size_t commonSuffixU16(const uint16_t *a, size_t na, const uint16_t *b, size_t nb) {
  initSimd();
  return g_hasAvx2 ? commonSuffixU16Avx2(a, na, b, nb) : commonSuffixU16Sse2(a, na, b, nb);
}

// Count '\n' units in s[0..n).
__attribute__((target("avx2"))) static size_t countNewlinesU16Avx2(const uint16_t *s, size_t n) {
  size_t c = 0;
  size_t i = 0;
  const __m256i nl = _mm256_set1_epi16(0x000A);
  while (i + 16 <= n) {
    __m256i v = _mm256_loadu_si256((const __m256i *)(s + i));
    __m256i eq = _mm256_cmpeq_epi16(v, nl);
    uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
    c += (size_t)__builtin_popcount(mask) / 2;
    i += 16;
  }
  while (i < n) {
    if (s[i] == 0x000A) c++;
    i++;
  }
  return c;
}

static size_t countNewlinesU16Sse2(const uint16_t *s, size_t n) {
  size_t c = 0;
  size_t i = 0;
  const __m128i nl = _mm_set1_epi16(0x000A);
  while (i + 8 <= n) {
    __m128i v = _mm_loadu_si128((const __m128i *)(s + i));
    __m128i eq = _mm_cmpeq_epi16(v, nl);
    int mask = _mm_movemask_epi8(eq);
    c += (size_t)__builtin_popcount((unsigned)mask) / 2;
    i += 8;
  }
  while (i < n) {
    if (s[i] == 0x000A) c++;
    i++;
  }
  return c;
}

static size_t countNewlinesU16(const uint16_t *s, size_t n) {
  initSimd();
  return g_hasAvx2 ? countNewlinesU16Avx2(s, n) : countNewlinesU16Sse2(s, n);
}

// Position of the next '\n' at or after `from` (or n if none).
__attribute__((target("avx2"))) static size_t findNewlineU16Avx2(const uint16_t *s, size_t n, size_t from) {
  size_t p = from;
  const __m256i nl = _mm256_set1_epi16(0x000A);
  while (p + 16 <= n) {
    __m256i v = _mm256_loadu_si256((const __m256i *)(s + p));
    __m256i eq = _mm256_cmpeq_epi16(v, nl);
    uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
    if (mask != 0) {
      p += (unsigned)__builtin_ctz(mask) / 2;
      return p;
    }
    p += 16;
  }
  while (p < n && s[p] != 0x000A) p++;
  return p;
}

static size_t findNewlineU16Sse2(const uint16_t *s, size_t n, size_t from) {
  size_t p = from;
  const __m128i nl = _mm_set1_epi16(0x000A);
  while (p + 8 <= n) {
    __m128i v = _mm_loadu_si128((const __m128i *)(s + p));
    __m128i eq = _mm_cmpeq_epi16(v, nl);
    int mask = _mm_movemask_epi8(eq);
    if (mask != 0) {
      p += (size_t)__builtin_ctz((unsigned)mask) / 2;
      return p;
    }
    p += 8;
  }
  while (p < n && s[p] != 0x000A) p++;
  return p;
}

static size_t findNewlineU16(const uint16_t *s, size_t n, size_t from) {
  initSimd();
  return g_hasAvx2 ? findNewlineU16Avx2(s, n, from) : findNewlineU16Sse2(s, n, from);
}

// Split a UTF-16 text into lines: cut after every U+000A; the last segment
// is a line only when the text does not end with U+000A (and is non-empty).
static void splitLinesInto(const uint16_t *s, size_t n, Line **lines, size_t *nLines, size_t *cap) {
  *nLines = 0;
  size_t start = 0;
  while (start < n) {
    size_t p = findNewlineU16(s, n, start);
    *lines = (Line *)growBuf(*lines, cap, *nLines + 1, sizeof(Line));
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
}

// ---------- raw JSON line scan (fast path) ----------

// Scan a raw JSON string span into lines. A line's raw span is [start, end)
// where end is just before the "\n" escape pair (or the span end for a bare
// line). Returns false when the span contains a forbidden escape (\u, \/, \b,
// \f as a real escape) — the caller must use the fallback path then.
// On success fills lines[] and sets *nLines; *bare is true when the text's
// last line is unterminated (non-empty and no trailing newline).
static bool scanRawSpan(const uint8_t *s, size_t len, RawLine **lines, size_t *nLines,
                        size_t *cap, bool *bare) {
  *nLines = 0;
  *bare = false;
  size_t lineStart = 0;
  size_t pos = 0;
  while (pos < len) {
    const uint8_t *hit = (const uint8_t *)memchr(s + pos, '\\', len - pos);
    if (!hit) break;
    size_t i = (size_t)(hit - s);
    if (i + 1 >= len) break;  // trailing backslash (malformed); treat as plain
    uint8_t e = s[i + 1];
    // True backslash-run parity at i.
    size_t run = 1;
    size_t j = i;
    while (j > 0 && s[j - 1] == '\\') {
      run++;
      j--;
    }
    bool odd = (run & 1) != 0;
    if (odd && (e == 'u' || e == '/' || e == 'b' || e == 'f')) return false;
    if (odd && e == 'n') {
      *lines = (RawLine *)growBuf(*lines, cap, *nLines + 1, sizeof(RawLine));
      (*lines)[*nLines].start = (uint32_t)lineStart;
      (*lines)[*nLines].len = (uint32_t)(i - lineStart);
      (*lines)[*nLines].bare = 0;
      (*nLines)++;
      lineStart = i + 2;
      pos = i + 2;
    } else {
      pos = i + 2;
    }
  }
  if (lineStart < len) {
    *lines = (RawLine *)growBuf(*lines, cap, *nLines + 1, sizeof(RawLine));
    (*lines)[*nLines].start = (uint32_t)lineStart;
    (*lines)[*nLines].len = (uint32_t)(len - lineStart);
    (*lines)[*nLines].bare = 1;
    (*nLines)++;
    *bare = true;
  }
  return true;
}

static void pushRun(Run **runs, size_t *nRuns, size_t *cap, int32_t kind, int32_t count) {
  if (count <= 0) return;
  if (*nRuns > 0 && (*runs)[*nRuns - 1].kind == kind) {
    (*runs)[*nRuns - 1].count += count;
    return;
  }
  *runs = (Run *)growBuf(*runs, cap, *nRuns + 1, sizeof(Run));
  (*runs)[*nRuns].kind = kind;
  (*runs)[*nRuns].count = count;
  (*nRuns)++;
}

// ---- interning (middle lines only) ----

// Intern one UTF-16 line into the table; returns its dense id.
static int32_t internOneU16(Arena *ar, const uint16_t *text, const Line *lines, int32_t idx,
                            uint8_t textId, uint32_t mask) {
  const Line *ln = &lines[idx];
  uint64_t h = hashU16(text + ln->start, ln->len, ln->bare != 0) & mask;
  while (true) {
    int32_t e = ar->tab[h];
    if (e < 0) {
      ar->tab[h] = ar->distinct;
      ar->idInfo = (IdInfo *)growBuf(ar->idInfo, &ar->idInfoCap, (size_t)ar->distinct + 1, sizeof(IdInfo));
      ar->idInfo[ar->distinct].idx = idx;
      ar->idInfo[ar->distinct].text = textId;
      ar->idInfo[ar->distinct].bare = ln->bare;
      ar->idInfo[ar->distinct].pad = 0;
      return ar->distinct++;
    }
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
// Only the middle is interned; the byte-level prefix/suffix lines are known
// identical and never enter the table.
static void internMiddleU16(Arena *ar, int32_t oLo, int32_t oHi, int32_t nLo, int32_t nHi) {
  int32_t oN = oHi - oLo;
  int32_t nN = nHi - nLo;
  ar->oldIds = (int32_t *)growBuf(ar->oldIds, &ar->oldIdsCap, (size_t)(oN > 0 ? oN : 1), sizeof(int32_t));
  ar->newIds = (int32_t *)growBuf(ar->newIds, &ar->newIdsCap, (size_t)(nN > 0 ? nN : 1), sizeof(int32_t));
  ar->oldIdsLen = (size_t)oN;
  ar->newIdsLen = (size_t)nN;
  size_t total = (size_t)oN + (size_t)nN;
  uint32_t cap = nextPow2((uint32_t)(total * 2 > 1024 ? total * 2 : 1024));
  uint32_t mask = cap - 1;
  ar->tab = (int32_t *)growBuf(ar->tab, &ar->tabCap, cap, sizeof(int32_t));
  for (uint32_t i = 0; i < cap; i++) ar->tab[i] = -1;
  ar->idInfoLen = 0;
  ar->distinct = 0;
  for (int32_t i = 0; i < oN; i++) {
    ar->oldIds[i] = internOneU16(ar, ar->oldText, ar->oldLines, oLo + i, 0, mask);
  }
  for (int32_t i = 0; i < nN; i++) {
    ar->newIds[i] = internOneU16(ar, ar->newText, ar->newLines, nLo + i, 1, mask);
  }
}

// Intern one raw line into the table; returns its dense id. The raw bytes
// are the canonical JSON-escaped form, so raw equality is decoded equality.
static int32_t internOneRaw(Arena *ar, const uint8_t *span, const RawLine *lines, int32_t idx,
                            uint8_t textId, uint32_t mask) {
  const RawLine *ln = &lines[idx];
  uint64_t h = hashBytes(span + ln->start, ln->len, ln->bare != 0) & mask;
  while (true) {
    int32_t e = ar->tab[h];
    if (e < 0) {
      ar->tab[h] = ar->distinct;
      ar->idInfo = (IdInfo *)growBuf(ar->idInfo, &ar->idInfoCap, (size_t)ar->distinct + 1, sizeof(IdInfo));
      ar->idInfo[ar->distinct].idx = idx;
      ar->idInfo[ar->distinct].text = textId;
      ar->idInfo[ar->distinct].bare = ln->bare;
      ar->idInfo[ar->distinct].pad = 0;
      return ar->distinct++;
    }
    const IdInfo *info = &ar->idInfo[e];
    // The first-occurrence line's span: old span is ar->rawOld, new is ar->rawNew.
    // (Set by the caller before interning; see internMiddleRaw.)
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
// dense ids. rawOld/rawNew must point at the spans (kept alive by the mmap).
static void internMiddleRaw(Arena *ar, const uint8_t *rawOld, const uint8_t *rawNew,
                            int32_t oLo, int32_t oHi, int32_t nLo, int32_t nHi) {
  ar->rawOld = rawOld;
  ar->rawNew = rawNew;
  int32_t oN = oHi - oLo;
  int32_t nN = nHi - nLo;
  ar->oldIds = (int32_t *)growBuf(ar->oldIds, &ar->oldIdsCap, (size_t)(oN > 0 ? oN : 1), sizeof(int32_t));
  ar->newIds = (int32_t *)growBuf(ar->newIds, &ar->newIdsCap, (size_t)(nN > 0 ? nN : 1), sizeof(int32_t));
  ar->oldIdsLen = (size_t)oN;
  ar->newIdsLen = (size_t)nN;
  size_t total = (size_t)oN + (size_t)nN;
  uint32_t cap = nextPow2((uint32_t)(total * 2 > 1024 ? total * 2 : 1024));
  uint32_t mask = cap - 1;
  ar->tab = (int32_t *)growBuf(ar->tab, &ar->tabCap, cap, sizeof(int32_t));
  for (uint32_t i = 0; i < cap; i++) ar->tab[i] = -1;
  ar->idInfoLen = 0;
  ar->distinct = 0;
  for (int32_t i = 0; i < oN; i++) {
    ar->oldIds[i] = internOneRaw(ar, rawOld, ar->oldRLines, oLo + i, 0, mask);
  }
  for (int32_t i = 0; i < nN; i++) {
    ar->newIds[i] = internOneRaw(ar, rawNew, ar->newRLines, nLo + i, 1, mask);
  }
}

// ---- anchors ----

typedef struct {
  int32_t count;   // anchors kept (positions in ar->ax / ar->ay)
  int32_t lisLen;  // length of the full unique-line LIS (for the dUpper bound)
} AnchorResult;

// Anchors of oldIds[a0..a1) against newIds[b0..b1): the lexicographically
// smallest maximum-length increasing subsequence of lines unique in both,
// kept only where they form a run of >= 2 consecutive anchors in both.
static AnchorResult solidAnchors(Arena *ar, const int32_t *oldIds, const int32_t *newIds,
                                 int32_t a0, int32_t a1, int32_t b0, int32_t b1, int32_t distinct) {
  AnchorResult out;
  out.count = 0;
  out.lisLen = 0;
  int32_t n = a1 - a0;
  int32_t m = b1 - b0;
  if (n == 0 || m == 0 || distinct == 0) return out;

  ar->cntA = (int32_t *)growBuf(ar->cntA, &ar->cntACap, (size_t)distinct, sizeof(int32_t));
  ar->cntB = (int32_t *)growBuf(ar->cntB, &ar->cntBCap, (size_t)distinct, sizeof(int32_t));
  ar->posB = (int32_t *)growBuf(ar->posB, &ar->posBCap, (size_t)distinct, sizeof(int32_t));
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
  ar->px = (int32_t *)growBuf(ar->px, &ar->pxCap, (size_t)(maxPairs > 0 ? maxPairs : 1), sizeof(int32_t));
  ar->py = (int32_t *)growBuf(ar->py, &ar->pyCap, (size_t)(maxPairs > 0 ? maxPairs : 1), sizeof(int32_t));
  int32_t np = 0;
  for (int32_t x = 0; x < n; x++) {
    int32_t id = oldIds[a0 + x];
    if (ar->cntA[id] == 1 && ar->cntB[id] == 1) {
      ar->px[np] = x;
      ar->py[np] = ar->posB[id];
      np++;
    }
  }
  if (np == 0) return out;

  ar->bit = (int32_t *)growBuf(ar->bit, &ar->bitCap, (size_t)(m + 2), sizeof(int32_t));
  ar->lenFrom = (int32_t *)growBuf(ar->lenFrom, &ar->lenFromCap, (size_t)(np > 0 ? np : 1), sizeof(int32_t));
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

  ar->lx = (int32_t *)growBuf(ar->lx, &ar->lxCap, (size_t)(maxLen > 0 ? maxLen : 1), sizeof(int32_t));
  ar->ly = (int32_t *)growBuf(ar->ly, &ar->lyCap, (size_t)(maxLen > 0 ? maxLen : 1), sizeof(int32_t));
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

  ar->ax = (int32_t *)growBuf(ar->ax, &ar->axCap, (size_t)(nl > 0 ? nl : 1), sizeof(int32_t));
  ar->ay = (int32_t *)growBuf(ar->ay, &ar->ayCap, (size_t)(nl > 0 ? nl : 1), sizeof(int32_t));
  out.lisLen = maxLen;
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
  out.count = kept;
  return out;
}

// ---- Myers kernel (exact, dominance-pruned) ----

static void ensureTrace(Arena *ar, size_t need) {
  if (need <= ar->traceCap) return;
  size_t cap = ar->traceCap ? ar->traceCap : 65536;
  while (cap < need) cap <<= 1;
  ar->trace = (int32_t *)growBuf(ar->trace, &ar->traceCap, cap, sizeof(int32_t));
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
  if (N == 0) {
    pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 2, M);
    return true;
  }
  if (M == 0) {
    pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 1, N);
    return true;
  }
  if (N == M) {
    bool equal = true;
    for (int32_t i = 0; i < N; i++) {
      if (oldIds[a0 + i] != newIds[b0 + i]) {
        equal = false;
        break;
      }
    }
    if (equal) {
      pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 0, N);
      return true;
    }
  }

  bool prune = dUpper >= 0 && (N + M) > 800;

  int32_t D = -1;
  // v0 = snake(0,0)
  int32_t v0x = 0, v0y = 0;
  while (v0x < N && v0y < M && oldIds[a0 + v0x] == newIds[b0 + v0y]) {
    v0x++;
    v0y++;
  }
  ensureTrace(ar, 1);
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
    ensureTrace(ar, curOff + 2 * (size_t)d + 1);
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
  if (D == 0) {
    pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 0, N);
    return true;
  }

  // Backtrack. (Ops are collected in reverse into a local scratch array.)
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
      ops = (Run *)growBuf(ops, &opsCap, opsLen + 1, sizeof(Run));
      ops[opsLen].kind = 0;
      ops[opsLen].count = keep;
      opsLen++;
    }
    if (isDel) {
      ops = (Run *)growBuf(ops, &opsCap, opsLen + 1, sizeof(Run));
      ops[opsLen].kind = 1;
      ops[opsLen].count = 1;
      opsLen++;
      x = x0 - 1;
      y = x0 - k;
    } else {
      ops = (Run *)growBuf(ops, &opsCap, opsLen + 1, sizeof(Run));
      ops[opsLen].kind = 2;
      ops[opsLen].count = 1;
      opsLen++;
      x = x0;
      y = x0 - k - 1;
    }
  }
  if (!ok || x != y) {
    free(ops);
    return false;
  }
  if (x > 0) {
    ops = (Run *)growBuf(ops, &opsCap, opsLen + 1, sizeof(Run));
    ops[opsLen].kind = 0;
    ops[opsLen].count = x;
    opsLen++;
  }
  for (size_t i = opsLen; i-- > 0;) {
    pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, ops[i].kind, ops[i].count);
  }
  free(ops);
  return true;
}

// ---- patch ----

#define CONTEXT 3

// Compute the change list and hunk grouping from runs. Fills ar->changes
// and ar->hunkStart (hunk i spans changes [hunkStart[i], hunkStart[i+1])).
// Returns the hunk count; *deleted/*inserted get the totals.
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
      ar->changes = (Change *)growBuf(ar->changes, &ar->changesCap, ar->changesLen + 1, sizeof(Change));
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
      int32_t hs = ar->hunkStart[ar->hunkLen - 1];
      // Last change of the current hunk is changes[ci-1] (since ci is the
      // next change after the hunk's last). The hunk's last change is at
      // index ci-1 when the hunk is open.
      const Change *prev = &ar->changes[ci - 1];
      (void)hs;
      if (c->o - (prev->o + prev->dels) <= 2 * CONTEXT) merged = true;
    }
    if (!merged) {
      ar->hunkStart = (int32_t *)growBuf(ar->hunkStart, &ar->hunkCap, ar->hunkLen + 2, sizeof(int32_t));
      ar->hunkStart[ar->hunkLen] = (int32_t)ci;
      ar->hunkLen++;
    }
  }
  ar->hunkStart = (int32_t *)growBuf(ar->hunkStart, &ar->hunkCap, ar->hunkLen + 1, sizeof(int32_t));
  ar->hunkStart[ar->hunkLen] = (int32_t)ar->changesLen;
  return (int32_t)ar->hunkLen;
}

// --- UTF-16 patch emission (fallback path) ---

static void patchPut(Arena *ar, uint16_t c) {
  ar->patch = (uint16_t *)growBuf(ar->patch, &ar->patchCap, ar->patchLen + 1, sizeof(uint16_t));
  ar->patch[ar->patchLen++] = c;
}

static void patchAscii(Arena *ar, const char *s) {
  while (*s) patchPut(ar, (uint16_t)(uint8_t)*s++);
}

static void patchInt(Arena *ar, int32_t v) {
  char buf[16];
  int len = 0;
  if (v == 0) {
    patchPut(ar, (uint16_t)'0');
    return;
  }
  while (v > 0) {
    buf[len++] = (char)('0' + (v % 10));
    v /= 10;
  }
  while (len > 0) patchPut(ar, (uint16_t)buf[--len]);
}

static void emitRunU16(Arena *ar, uint16_t op, const uint16_t *text, const Line *lines,
                       int32_t a, int32_t b, bool textBare, int32_t totalLines) {
  if (b <= a) return;
  patchPut(ar, op);
  const Line *first = &lines[a];
  for (uint32_t i = 0; i < first->len; i++) patchPut(ar, text[first->start + i]);
  for (int32_t i = a + 1; i < b; i++) {
    patchPut(ar, (uint16_t)'\n');
    patchPut(ar, op);
    const Line *ln = &lines[i];
    for (uint32_t k = 0; k < ln->len; k++) patchPut(ar, text[ln->start + k]);
  }
  patchPut(ar, (uint16_t)'\n');
  if (textBare && b == totalLines) {
    patchPut(ar, (uint16_t)'%');
    patchPut(ar, (uint16_t)'\n');
  }
}

static void buildPatchU16(Arena *ar, int32_t n, int32_t m, const Run *runs, size_t nRuns) {
  int32_t deleted = 0, inserted = 0;
  int32_t nHunks = computeHunks(ar, runs, nRuns, &deleted, &inserted);
  patchAscii(ar, "makefun-diff/1 old=");
  patchInt(ar, n);
  patchAscii(ar, " new=");
  patchInt(ar, m);
  patchAscii(ar, " hunks=");
  patchInt(ar, nHunks);
  patchAscii(ar, " deleted=");
  patchInt(ar, deleted);
  patchAscii(ar, " inserted=");
  patchInt(ar, inserted);
  patchPut(ar, (uint16_t)'\n');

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
    patchAscii(ar, "@ ");
    patchInt(ar, oldStart + 1);
    patchPut(ar, (uint16_t)' ');
    patchInt(ar, oldEnd - oldStart);
    patchPut(ar, (uint16_t)' ');
    patchInt(ar, newStart + 1);
    patchPut(ar, (uint16_t)' ');
    patchInt(ar, newEnd - newStart);
    patchPut(ar, (uint16_t)'\n');
    int32_t at = oldStart;
    bool oldBare = n > 0 && ar->oldLines[n - 1].bare != 0;
    bool newBare = m > 0 && ar->newLines[m - 1].bare != 0;
    for (int32_t ci = cs; ci < ce; ci++) {
      const Change *c = &ar->changes[ci];
      emitRunU16(ar, (uint16_t)'=', ar->oldText, ar->oldLines, at, c->o, oldBare, n);
      emitRunU16(ar, (uint16_t)'-', ar->oldText, ar->oldLines, c->o, c->o + c->dels, oldBare, n);
      emitRunU16(ar, (uint16_t)'+', ar->newText, ar->newLines, c->p, c->p + c->ins, newBare, m);
      at = c->o + c->dels;
    }
    emitRunU16(ar, (uint16_t)'=', ar->oldText, ar->oldLines, at, oldEnd, oldBare, n);
  }
}

// --- raw JSON patch emission (fast path) ---
// Emits the patch as a JSON string literal directly into ar->out: the raw
// line slices are memcpy'd (already JSON-escaped), so there is no
// unescaping or re-escaping. A real newline in the patch is written as the
// two bytes \ n; a bare last line is followed by % \ n.

static void outBytes(Arena *ar, const uint8_t *b, size_t n) {
  ar->out = (uint8_t *)growBuf(ar->out, &ar->outCap, ar->outLen + n, 1);
  memcpy(ar->out + ar->outLen, b, n);
  ar->outLen += n;
}

static void outByte(Arena *ar, uint8_t c) { outBytes(ar, &c, 1); }

static void outAscii(Arena *ar, const char *s) { outBytes(ar, (const uint8_t *)s, strlen(s)); }

static void outInt(Arena *ar, int32_t v) {
  char buf[16];
  int len = 0;
  if (v == 0) {
    outByte(ar, (uint8_t)'0');
    return;
  }
  while (v > 0) {
    buf[len++] = (char)('0' + (v % 10));
    v /= 10;
  }
  while (len > 0) outByte(ar, (uint8_t)buf[--len]);
}

// Emit one patch run as JSON: op + raw slices, each line followed by \n
// (escaped), and a bare last line followed by % \n.
static void emitRunRaw(Arena *ar, uint8_t op, const uint8_t *span, const RawLine *lines,
                       int32_t a, int32_t b, bool textBare, int32_t totalLines) {
  if (b <= a) return;
  for (int32_t i = a; i < b; i++) {
    outByte(ar, op);
    const RawLine *ln = &lines[i];
    outBytes(ar, span + ln->start, ln->len);
    outByte(ar, (uint8_t)'\\');
    outByte(ar, (uint8_t)'n');
  }
  if (textBare && b == totalLines) {
    outByte(ar, (uint8_t)'%');
    outByte(ar, (uint8_t)'\\');
    outByte(ar, (uint8_t)'n');
  }
}

static void buildPatchRaw(Arena *ar, const uint8_t *oldSpan, const uint8_t *newSpan,
                          int32_t n, int32_t m, const Run *runs, size_t nRuns) {
  int32_t deleted = 0, inserted = 0;
  int32_t nHunks = computeHunks(ar, runs, nRuns, &deleted, &inserted);
  outByte(ar, (uint8_t)'"');
  outAscii(ar, "makefun-diff/1 old=");
  outInt(ar, n);
  outAscii(ar, " new=");
  outInt(ar, m);
  outAscii(ar, " hunks=");
  outInt(ar, nHunks);
  outAscii(ar, " deleted=");
  outInt(ar, deleted);
  outAscii(ar, " inserted=");
  outInt(ar, inserted);
  outByte(ar, (uint8_t)'\\');
  outByte(ar, (uint8_t)'n');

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
    outAscii(ar, "@ ");
    outInt(ar, oldStart + 1);
    outByte(ar, (uint8_t)' ');
    outInt(ar, oldEnd - oldStart);
    outByte(ar, (uint8_t)' ');
    outInt(ar, newStart + 1);
    outByte(ar, (uint8_t)' ');
    outInt(ar, newEnd - newStart);
    outByte(ar, (uint8_t)'\\');
    outByte(ar, (uint8_t)'n');
    int32_t at = oldStart;
    for (int32_t ci = cs; ci < ce; ci++) {
      const Change *c = &ar->changes[ci];
      emitRunRaw(ar, (uint8_t)'=', oldSpan, ar->oldRLines, at, c->o, oldBare, n);
      emitRunRaw(ar, (uint8_t)'-', oldSpan, ar->oldRLines, c->o, c->o + c->dels, oldBare, n);
      emitRunRaw(ar, (uint8_t)'+', newSpan, ar->newRLines, c->p, c->p + c->ins, newBare, m);
      at = c->o + c->dels;
    }
    emitRunRaw(ar, (uint8_t)'=', oldSpan, ar->oldRLines, at, oldEnd, oldBare, n);
  }
  outByte(ar, (uint8_t)'"');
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
    patchAscii(ar, "makefun-diff/1 old=");
    patchInt(ar, n);
    patchAscii(ar, " new=");
    patchInt(ar, n);
    patchAscii(ar, " hunks=0 deleted=0 inserted=0\n");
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

  splitLinesInto(oldText, oldLen, &ar->oldLines, &ar->oldLinesLen, &ar->oldLinesCap);
  splitLinesInto(newText, newLen, &ar->newLines, &ar->newLinesLen, &ar->newLinesCap);
  int32_t n = (int32_t)ar->oldLinesLen;
  int32_t m = (int32_t)ar->newLinesLen;
  if (preL + sufL > n) sufL = n - preL;
  if (preL + sufL > m) sufL = m - preL;
  if (sufL < 0) sufL = 0;
  bool oldBare = n > 0 && ar->oldLines[n - 1].bare != 0;
  bool newBare = m > 0 && ar->newLines[m - 1].bare != 0;
  (void)oldBare;
  (void)newBare;
  int32_t oLo = preL;
  int32_t oHi = n - sufL;
  int32_t nLo = preL;
  int32_t nHi = m - sufL;
  internMiddleU16(ar, oLo, oHi, nLo, nHi);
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
  AnchorResult anchors = solidAnchors(ar, ar->oldIds, ar->newIds, a0, a1, b0, b1, ar->distinct);
  int32_t dUpper = (a1 - a0) + (b1 - b0) - 2 * anchors.lisLen;

  ar->runsLen = 0;
  if (base > 0) pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 0, base);
  {
    // Coalesce consecutive anchors into single keep runs.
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
      else pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 0, runLen);
      pa = x + runLen;
      pb = y + runLen;
      i += runLen;
    }
    if (!appendSegmentRuns(ar, ar->oldIds, ar->newIds, pa, a1, pb, b1, dUpper)) return false;
  }
  int32_t sufTotal = sufL + idSuf;
  if (sufTotal > 0) {
    if (ar->runsLen > 0 && ar->runs[ar->runsLen - 1].kind == 0) ar->runs[ar->runsLen - 1].count += sufTotal;
    else pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 0, sufTotal);
  }

  int32_t anchorD = 0;
  for (size_t i = 0; i < ar->runsLen; i++) {
    if (ar->runs[i].kind != 0) anchorD += ar->runs[i].count;
  }
  if (anchorD <= 700) {
    ar->runs2Len = 0;
    if (base > 0) pushRun(&ar->runs2, &ar->runs2Len, &ar->runs2Cap, 0, base);
    // Run the exact Myers on the whole middle into runs2. appendSegmentRuns
    // appends to ar->runs, so swap the buffers around the call.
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
      else pushRun(&ar->runs2, &ar->runs2Len, &ar->runs2Cap, 0, sufTotal);
    }
    buildPatchU16(ar, n, m, ar->runs2, ar->runs2Len);
    return true;
  }

  buildPatchU16(ar, n, m, ar->runs, ar->runsLen);
  return true;
}

// ---- top level (fast path, raw JSON) ----

// Whether the raw span ends with a real JSON newline (the last two bytes
// are a real "\n" pair ending exactly at len).
static bool endsWithRealNewline(const uint8_t *s, size_t len) {
  if (len < 2) return false;
  return isRealNewlineAt(s, len - 2, len);
}

// Diff one case on raw JSON spans. Emits the patch as a JSON string literal
// into ar->out (the caller adds ',' / '[' / ']' around it).
// Returns 1 on success, 0 when the case needs the fallback path (forbidden
// escape), -1 on internal failure (caller falls back to JS).
static int runDiffRaw(Arena *ar, const uint8_t *oldSpan, size_t oldLen, const uint8_t *newSpan,
                      size_t newLen) {
  // Identical texts (raw bytes equal => decoded texts equal, canonical).
  if (oldLen == newLen && (oldLen == 0 || memcmp(oldSpan, newSpan, oldLen) == 0)) {
    size_t nl = countRealNewlinesRaw(oldSpan, 0, oldLen);
    bool bare = oldLen > 0 && !endsWithRealNewline(oldSpan, oldLen);
    int32_t n = (int32_t)nl + (bare ? 1 : 0);
    outByte(ar, (uint8_t)'"');
    outAscii(ar, "makefun-diff/1 old=");
    outInt(ar, n);
    outAscii(ar, " new=");
    outInt(ar, n);
    outAscii(ar, " hunks=0 deleted=0 inserted=0");
    outByte(ar, (uint8_t)'\\');
    outByte(ar, (uint8_t)'n');
    outByte(ar, (uint8_t)'"');
    return 1;
  }

  // Scan both spans into raw lines; a forbidden escape routes to fallback.
  bool oldBare = false, newBare = false;
  if (!scanRawSpan(oldSpan, oldLen, &ar->oldRLines, &ar->oldRLinesLen, &ar->oldRLinesCap, &oldBare))
    return 0;
  if (!scanRawSpan(newSpan, newLen, &ar->newRLines, &ar->newRLinesLen, &ar->newRLinesCap, &newBare))
    return 0;
  int32_t n = (int32_t)ar->oldRLinesLen;
  int32_t m = (int32_t)ar->newRLinesLen;

  // Raw-byte common prefix, rounded down to a line boundary.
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

  // Raw-byte common suffix, rounded forward to a line boundary in each text.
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
  // Clamp: the suffix must not overlap the prefix (the id-level strip below
  // reclaims any real suffix the byte rounding missed).
  if (sufStartOld < prefixBytes) {
    sufStartOld = oldLen;
    sufStartNew = newLen;
    sufL = 0;
  }
  if (preL + sufL > n) sufL = n - preL;
  if (preL + sufL > m) sufL = m - preL;
  if (sufL < 0) sufL = 0;
  (void)sufStartNew;

  // Intern only the middle.
  int32_t oLo = preL;
  int32_t oHi = n - sufL;
  int32_t nLo = preL;
  int32_t nHi = m - sufL;
  internMiddleRaw(ar, oldSpan, newSpan, oLo, oHi, nLo, nHi);
  int32_t nMid = oHi - oLo;
  int32_t mMid = nHi - nLo;

  // Id-level strip on the middle (catches what byte rounding missed).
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
  AnchorResult anchors = solidAnchors(ar, ar->oldIds, ar->newIds, a0, a1, b0, b1, ar->distinct);
  int32_t dUpper = (a1 - a0) + (b1 - b0) - 2 * anchors.lisLen;

  ar->runsLen = 0;
  if (base > 0) pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 0, base);
  {
    // Coalesce consecutive anchors into single keep runs: the segments
    // between anchor runs are the only Myers segments, so the number of
    // segment calls drops from (#anchors + 1) to (#anchor-runs + 1).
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
      else pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 0, runLen);
      pa = x + runLen;
      pb = y + runLen;
      i += runLen;
    }
    if (!appendSegmentRuns(ar, ar->oldIds, ar->newIds, pa, a1, pb, b1, dUpper)) return -1;
  }
  int32_t sufTotal = sufL + idSuf;
  if (sufTotal > 0) {
    if (ar->runsLen > 0 && ar->runs[ar->runsLen - 1].kind == 0) ar->runs[ar->runsLen - 1].count += sufTotal;
    else pushRun(&ar->runs, &ar->runsLen, &ar->runsCap, 0, sufTotal);
  }

  int32_t anchorD = 0;
  for (size_t i = 0; i < ar->runsLen; i++) {
    if (ar->runs[i].kind != 0) anchorD += ar->runs[i].count;
  }
  if (anchorD <= 700) {
    ar->runs2Len = 0;
    if (base > 0) pushRun(&ar->runs2, &ar->runs2Len, &ar->runs2Cap, 0, base);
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
      else pushRun(&ar->runs2, &ar->runs2Len, &ar->runs2Cap, 0, sufTotal);
    }
    buildPatchRaw(ar, oldSpan, newSpan, n, m, ar->runs2, ar->runs2Len);
    return 1;
  }

  buildPatchRaw(ar, oldSpan, newSpan, n, m, ar->runs, ar->runsLen);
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
// on malformed input. out is resized to the decoded length.
static bool decodeJsonString(const uint8_t *s, size_t len, uint16_t **out, size_t *outLen,
                             size_t *outCap) {
  *out = (uint16_t *)growBuf(*out, outCap, len + 1, sizeof(uint16_t));
  uint16_t *dst = *out;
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

// Skip one JSON value starting at *p (p points at the value's first byte).
// Advances *p past it. Returns false on malformed input.
static bool skipJsonValue(const uint8_t **pp, const uint8_t *end);
static const uint8_t *findStringEnd(const uint8_t *p, const uint8_t *end);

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

// Find the closing quote of a JSON string: *p points at the opening quote.
// Returns the pointer just past the closing quote, or NULL if not found.
// AVX2: compares 32 bytes at a time against '"' and '\\'.
__attribute__((target("avx2"))) static const uint8_t *findStringEndAvx2(const uint8_t *p,
                                                                        const uint8_t *end) {
  const uint8_t *q = p + 1;
  const __m256i quote = _mm256_set1_epi8((char)0x22);
  const __m256i bs = _mm256_set1_epi8((char)0x5C);
  while (q + 32 <= end) {
    __m256i v = _mm256_loadu_si256((const __m256i *)q);
    uint32_t mq = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, quote));
    uint32_t mb = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, bs));
    uint32_t both = mq | mb;
    if (both == 0) {
      q += 32;
      continue;
    }
    unsigned bit = (unsigned)__builtin_ctz(both);
    const uint8_t *hit = q + bit;
    if (mq & (1u << bit)) {
      // Closing quote.
      return hit + 1;
    }
    // Backslash: skip the escape pair and resume after it.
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

static const uint8_t *findStringEndSse2(const uint8_t *p, const uint8_t *end) {
  const uint8_t *q = p + 1;
  const __m128i quote = _mm_set1_epi8((char)0x22);
  const __m128i bs = _mm_set1_epi8((char)0x5C);
  while (q + 16 <= end) {
    __m128i v = _mm_loadu_si128((const __m128i *)q);
    int mq = _mm_movemask_epi8(_mm_cmpeq_epi8(v, quote));
    int mb = _mm_movemask_epi8(_mm_cmpeq_epi8(v, bs));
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

static const uint8_t *findStringEnd(const uint8_t *p, const uint8_t *end) {
  initSimd();
  return g_hasAvx2 ? findStringEndAvx2(p, end) : findStringEndSse2(p, end);
}

// Find the span of a JSON string value: *p points at the opening quote.
// On success sets *spanStart/*spanLen (bytes between the quotes) and
// advances *p past the closing quote.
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

// Append one code point as UTF-8 bytes into ar->out.
static void appendUtf8Out(Arena *ar, uint32_t cp) {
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
  outBytes(ar, buf, n);
}

// Append a UTF-16 string as a JSON string literal (with quotes), escaped
// exactly as V8's JSON.stringify does (well-formed: lone surrogates as
// \uXXXX, paired surrogates as the character).
static void appendJsonEscaped(Arena *ar, const uint16_t *s, size_t n) {
  outByte(ar, (uint8_t)'"');
  size_t i = 0;
  while (i < n) {
    size_t k = i;
    while (k < n) {
      uint32_t u = s[k];
      if (u < 0x20 || u == '"' || u == '\\' || u >= 0x7F) break;
      k++;
    }
    if (k > i) {
      // Bulk-copy the safe ASCII run (narrowing).
      size_t runLen = k - i;
      ar->out = (uint8_t *)growBuf(ar->out, &ar->outCap, ar->outLen + runLen, 1);
      for (size_t t = 0; t < runLen; t++) ar->out[ar->outLen++] = (uint8_t)s[i + t];
      i = k;
    }
    if (i >= n) break;
    uint32_t u = s[i];
    if (u == '"') {
      outByte(ar, (uint8_t)'\\');
      outByte(ar, (uint8_t)'"');
      i++;
      continue;
    }
    if (u == '\\') {
      outByte(ar, (uint8_t)'\\');
      outByte(ar, (uint8_t)'\\');
      i++;
      continue;
    }
    if (u == 0x08) {
      outByte(ar, (uint8_t)'\\');
      outByte(ar, (uint8_t)'b');
      i++;
      continue;
    }
    if (u == 0x09) {
      outByte(ar, (uint8_t)'\\');
      outByte(ar, (uint8_t)'t');
      i++;
      continue;
    }
    if (u == 0x0A) {
      outByte(ar, (uint8_t)'\\');
      outByte(ar, (uint8_t)'n');
      i++;
      continue;
    }
    if (u == 0x0C) {
      outByte(ar, (uint8_t)'\\');
      outByte(ar, (uint8_t)'f');
      i++;
      continue;
    }
    if (u == 0x0D) {
      outByte(ar, (uint8_t)'\\');
      outByte(ar, (uint8_t)'r');
      i++;
      continue;
    }
    if (u < 0x20) {
      uint8_t buf[6] = {'\\', 'u', '0', '0', (uint8_t)kHexLower[(u >> 4) & 0xF],
                        (uint8_t)kHexLower[u & 0xF]};
      outBytes(ar, buf, 6);
      i++;
      continue;
    }
    if (u >= 0xD800 && u <= 0xDBFF) {
      if (i + 1 < n && s[i + 1] >= 0xDC00 && s[i + 1] <= 0xDFFF) {
        uint32_t cp = 0x10000 + ((u - 0xD800) << 10) + (s[i + 1] - 0xDC00);
        appendUtf8Out(ar, cp);
        i += 2;
        continue;
      }
      uint8_t buf[6] = {'\\', 'u', (uint8_t)kHexLower[(u >> 12) & 0xF],
                        (uint8_t)kHexLower[(u >> 8) & 0xF], (uint8_t)kHexLower[(u >> 4) & 0xF],
                        (uint8_t)kHexLower[u & 0xF]};
      outBytes(ar, buf, 6);
      i++;
      continue;
    }
    if (u >= 0xDC00 && u <= 0xDFFF) {
      uint8_t buf[6] = {'\\', 'u', (uint8_t)kHexLower[(u >> 12) & 0xF],
                        (uint8_t)kHexLower[(u >> 8) & 0xF], (uint8_t)kHexLower[(u >> 4) & 0xF],
                        (uint8_t)kHexLower[u & 0xF]};
      outBytes(ar, buf, 6);
      i++;
      continue;
    }
    appendUtf8Out(ar, u);
    i++;
  }
  outByte(ar, (uint8_t)'"');
}

// Run the whole file pipeline in C: mmap input, parse cases, diff each,
// write answers.json. Returns the case count, or -1 on failure.
static int32_t runFileImpl(Arena *ar, const char *inputPath, const char *outputPath) {
  int fd = open(inputPath, O_RDONLY);
  if (fd < 0) return -1;
  struct stat st;
  if (fstat(fd, &st) != 0) {
    close(fd);
    return -1;
  }
  size_t len = (size_t)st.st_size;
  const uint8_t *data = NULL;
  if (len > 0) {
    void *mm = mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mm == MAP_FAILED) {
      close(fd);
      return -1;
    }
    data = (const uint8_t *)mm;
  }
  const uint8_t *end = data + len;

  int32_t count = -1;
  ar->outLen = 0;
  ar->out = (uint8_t *)growBuf(ar->out, &ar->outCap, len + 1024, 1);
  outByte(ar, (uint8_t)'[');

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
      arenaClearCase(ar);
      if (nCases > 0) outByte(ar, (uint8_t)',');
      int r = runDiffRaw(ar, oldSpan, oldLen, newSpan, newLen);
      if (r == 1) {
        // Patch literal already emitted into ar->out.
      } else if (r == 0) {
        // Fallback: decode + U16 diff + re-escape.
        if (!decodeJsonString(oldSpan, oldLen, &ar->oldText, &ar->oldTextLen, &ar->oldTextCap)) break;
        if (!decodeJsonString(newSpan, newLen, &ar->newText, &ar->newTextLen, &ar->newTextCap)) break;
        if (!runDiffU16(ar, ar->oldText, ar->oldTextLen, ar->newText, ar->newTextLen)) break;
        appendJsonEscaped(ar, ar->patch, ar->patchLen);
      } else {
        break;
      }
      nCases++;
    }
    if (!ok) break;
    count = nCases;
  } while (false);

  if (len > 0 && data != NULL) munmap((void *)data, len);
  close(fd);
  if (count < 0) return -1;

  outByte(ar, (uint8_t)']');
  int ofd = open(outputPath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (ofd < 0) return -1;
  size_t written = 0;
  while (written < ar->outLen) {
    ssize_t w = write(ofd, ar->out + written, ar->outLen - written);
    if (w <= 0) {
      close(ofd);
      return -1;
    }
    written += (size_t)w;
  }
  close(ofd);
  return count;
}

// ---- N-API binding ----

static _Thread_local Arena g_arena;

static napi_value RunDiff(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  if (napi_get_cb_info(env, info, &argc, argv, NULL, NULL) != napi_ok) return NULL;
  if (argc < 1) {
    napi_throw_type_error(env, NULL, "makefun-diff: the input is { old, new }, two strings");
    return NULL;
  }
  napi_value input = argv[0];
  napi_valuetype t = napi_undefined;
  napi_typeof(env, input, &t);
  if (t != napi_object) {
    napi_throw_type_error(env, NULL, "makefun-diff: the input is { old, new }, two strings");
    return NULL;
  }
  napi_value oldVal = NULL, newVal = NULL;
  napi_get_named_property(env, input, "old", &oldVal);
  napi_get_named_property(env, input, "new", &newVal);
  napi_typeof(env, oldVal, &t);
  if (t != napi_string) {
    napi_throw_type_error(env, NULL, "makefun-diff: the input is { old, new }, two strings");
    return NULL;
  }
  napi_typeof(env, newVal, &t);
  if (t != napi_string) {
    napi_throw_type_error(env, NULL, "makefun-diff: the input is { old, new }, two strings");
    return NULL;
  }
  size_t oldLen = 0, newLen = 0;
  napi_get_value_string_utf16(env, oldVal, NULL, 0, &oldLen);
  napi_get_value_string_utf16(env, newVal, NULL, 0, &newLen);
  Arena *ar = &g_arena;
  ar->oldText = (uint16_t *)growBuf(ar->oldText, &ar->oldTextCap, oldLen + 1, sizeof(uint16_t));
  ar->newText = (uint16_t *)growBuf(ar->newText, &ar->newTextCap, newLen + 1, sizeof(uint16_t));
  napi_get_value_string_utf16(env, oldVal, (char16_t *)ar->oldText, oldLen + 1, &oldLen);
  napi_get_value_string_utf16(env, newVal, (char16_t *)ar->newText, newLen + 1, &newLen);
  ar->oldTextLen = oldLen;
  ar->newTextLen = newLen;
  arenaClearCase(ar);
  if (!runDiffU16(ar, ar->oldText, oldLen, ar->newText, newLen)) {
    napi_throw_error(env, NULL, "makefun-diff: native search failed");
    return NULL;
  }
  napi_value result = NULL;
  napi_create_string_utf16(env, (const char16_t *)ar->patch, ar->patchLen, &result);
  return result;
}

static napi_value RunFile(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value argv[2];
  if (napi_get_cb_info(env, info, &argc, argv, NULL, NULL) != napi_ok) return NULL;
  if (argc < 2) {
    napi_throw_type_error(env, NULL, "runFile(inputPath, outputPath)");
    return NULL;
  }
  size_t inLen = 0, outLen = 0;
  napi_get_value_string_utf8(env, argv[0], NULL, 0, &inLen);
  napi_get_value_string_utf8(env, argv[1], NULL, 0, &outLen);
  char *inPath = (char *)malloc(inLen + 1);
  char *outPath = (char *)malloc(outLen + 1);
  if (!inPath || !outPath) {
    free(inPath);
    free(outPath);
    napi_throw_error(env, NULL, "makefun-diff: out of memory");
    return NULL;
  }
  napi_get_value_string_utf8(env, argv[0], inPath, inLen + 1, &inLen);
  napi_get_value_string_utf8(env, argv[1], outPath, outLen + 1, &outLen);
  Arena *ar = &g_arena;
  int32_t n = runFileImpl(ar, inPath, outPath);
  free(inPath);
  free(outPath);
  if (n < 0) {
    napi_throw_error(env, NULL, "makefun-diff: runFile failed");
    return NULL;
  }
  napi_value result = NULL;
  napi_create_int32(env, n, &result);
  return result;
}

NAPI_MODULE_INIT() {
  napi_property_descriptor desc[] = {
      {"run", NULL, RunDiff, NULL, NULL, NULL, napi_default, NULL},
      {"runFile", NULL, RunFile, NULL, NULL, NULL, napi_default, NULL},
  };
  napi_define_properties(env, exports, 2, desc);
  return exports;
}
