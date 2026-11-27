// Native implementation of the diff pipeline (N-API, node_api.h).
// Works on UTF-16 code units, exactly matching the JS strings' semantics.
// The JS wrapper (solve.js) falls back to the pure-JS pipeline when this
// module cannot be loaded. runFile() runs the whole file pipeline in C++
// (mmap + streaming JSON parse + diff + direct JSON output).

#define NAPI_VERSION 8
#include <node_api.h>

#include <immintrin.h>
#include <nmmintrin.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
namespace {

// ---------- runtime SIMD dispatch ----------

bool g_hasAvx2 = false;
bool g_simdInit = false;

inline void initSimd() {
  if (g_simdInit) return;
  g_simdInit = true;
#if defined(__GNUC__)
  __builtin_cpu_init();
  g_hasAvx2 = __builtin_cpu_supports("avx2") != 0;
#endif
}

// ---------- small utils ----------

inline uint32_t nextPow2(uint32_t n) {
  uint32_t p = 1;
  while (p < n) p <<= 1;
  return p;
}

// 64-bit hash over a line's code units (read as bytes; the byte form is
// injective over code units). Hardware CRC32 (SSE4.2) over 8-byte chunks,
// then a single final multiply for spread. Verification is exact, so the
// hash is only a distributor.
inline uint64_t hashLine(const char16_t* p, size_t nUnits, bool bare) {
  const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
  const size_t n = nUnits * 2;
  uint32_t crc = 0;
  size_t i = 0;
  while (i + 8 <= n) {
    uint64_t x;
    std::memcpy(&x, b + i, 8);
    crc = static_cast<uint32_t>(_mm_crc32_u64(crc, x));
    i += 8;
  }
  while (i < n) {
    crc = _mm_crc32_u8(crc, b[i]);
    i++;
  }
  uint64_t h = static_cast<uint64_t>(crc) ^ (static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ULL);
  h ^= h >> 33;
  h *= 0xFF51AFD7ED558CCDULL;
  h ^= h >> 33;
  if (bare) h ^= 0xA5A5A5A5A5A5A5A5ULL;
  return h;
}

// ---------- byte-level common prefix / suffix (SIMD, code units) ----------

// Longest common prefix of a[0..na) and b[0..nb), in UTF-16 units.
// AVX2 path (16 units/compare) when available, else SSE2 (8 units).
__attribute__((target("avx2"))) size_t commonPrefixAvx2(const char16_t* a, const char16_t* b, size_t n) {
  size_t i = 0;
  const __m256i zero = _mm256_setzero_si256();
  (void)zero;
  while (i + 16 <= n) {
    __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
    __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
    __m256i eq = _mm256_cmpeq_epi16(va, vb);
    const uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(eq));
    if (mask != 0xFFFFFFFFu) {
      const uint32_t inv = ~mask;
      const unsigned bit = __builtin_ctz(inv);
      return i + bit / 2;
    }
    i += 16;
  }
  while (i < n && a[i] == b[i]) i++;
  return i;
}

size_t commonPrefixSse2(const char16_t* a, const char16_t* b, size_t n) {
  size_t i = 0;
  while (i + 8 <= n) {
    __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
    __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
    __m128i eq = _mm_cmpeq_epi16(va, vb);
    const int mask = _mm_movemask_epi8(eq);
    if (mask != 0xFFFF) {
      const unsigned inv = static_cast<unsigned>(~static_cast<unsigned>(mask)) & 0xFFFFu;
      const unsigned bit = __builtin_ctz(inv);
      return i + bit / 2;
    }
    i += 8;
  }
  while (i < n && a[i] == b[i]) i++;
  return i;
}

inline size_t commonPrefix(const char16_t* a, const char16_t* b, size_t n) {
  initSimd();
  return g_hasAvx2 ? commonPrefixAvx2(a, b, n) : commonPrefixSse2(a, b, n);
}

// Longest common suffix of a[0..na) and b[0..nb), in UTF-16 units.
__attribute__((target("avx2"))) size_t commonSuffixAvx2(const char16_t* a, size_t na, const char16_t* b, size_t nb) {
  size_t n = na < nb ? na : nb;
  size_t i = 0;
  while (i + 16 <= n) {
    __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + na - i - 16));
    __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + nb - i - 16));
    __m256i eq = _mm256_cmpeq_epi16(va, vb);
    const uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(eq));
    if (mask != 0xFFFFFFFFu) {
      // Mismatch inside this 16-unit block; find the last equal unit.
      // Scan the block from its end backwards.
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

size_t commonSuffixSse2(const char16_t* a, size_t na, const char16_t* b, size_t nb) {
  size_t n = na < nb ? na : nb;
  size_t i = 0;
  while (i + 8 <= n) {
    __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + na - i - 8));
    __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + nb - i - 8));
    __m128i eq = _mm_cmpeq_epi16(va, vb);
    const int mask = _mm_movemask_epi8(eq);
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

inline size_t commonSuffix(const char16_t* a, size_t na, const char16_t* b, size_t nb) {
  initSimd();
  return g_hasAvx2 ? commonSuffixAvx2(a, na, b, nb) : commonSuffixSse2(a, na, b, nb);
}

// Count '\n' units in s[0..n).
__attribute__((target("avx2"))) size_t countNewlinesAvx2(const char16_t* s, size_t n) {
  size_t c = 0;
  size_t i = 0;
  const __m256i nl = _mm256_set1_epi16(0x000A);
  while (i + 16 <= n) {
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i));
    __m256i eq = _mm256_cmpeq_epi16(v, nl);
    const uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(eq));
    c += static_cast<size_t>(__builtin_popcount(mask)) / 2;
    i += 16;
  }
  while (i < n) {
    if (s[i] == u'\n') c++;
    i++;
  }
  return c;
}

size_t countNewlinesSse2(const char16_t* s, size_t n) {
  size_t c = 0;
  size_t i = 0;
  const __m128i nl = _mm_set1_epi16(0x000A);
  while (i + 8 <= n) {
    __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i));
    __m128i eq = _mm_cmpeq_epi16(v, nl);
    const int mask = _mm_movemask_epi8(eq);
    c += static_cast<size_t>(__builtin_popcount(static_cast<unsigned>(mask))) / 2;
    i += 8;
  }
  while (i < n) {
    if (s[i] == u'\n') c++;
    i++;
  }
  return c;
}

inline size_t countNewlines(const char16_t* s, size_t n) {
  initSimd();
  return g_hasAvx2 ? countNewlinesAvx2(s, n) : countNewlinesSse2(s, n);
}

// Position of the next '\n' at or after `from` (or n if none).
__attribute__((target("avx2"))) size_t findNewlineAvx2(const char16_t* s, size_t n, size_t from) {
  size_t p = from;
  const __m256i nl = _mm256_set1_epi16(0x000A);
  while (p + 16 <= n) {
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + p));
    __m256i eq = _mm256_cmpeq_epi16(v, nl);
    const uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(eq));
    if (mask != 0) {
      p += __builtin_ctz(mask) / 2;
      return p;
    }
    p += 16;
  }
  while (p < n && s[p] != u'\n') p++;
  return p;
}

size_t findNewlineSse2(const char16_t* s, size_t n, size_t from) {
  size_t p = from;
  const __m128i nl = _mm_set1_epi16(0x000A);
  while (p + 8 <= n) {
    __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + p));
    __m128i eq = _mm_cmpeq_epi16(v, nl);
    const int mask = _mm_movemask_epi8(eq);
    if (mask != 0) {
      p += static_cast<size_t>(__builtin_ctz(static_cast<unsigned>(mask))) / 2;
      return p;
    }
    p += 8;
  }
  while (p < n && s[p] != u'\n') p++;
  return p;
}

inline size_t findNewline(const char16_t* s, size_t n, size_t from) {
  initSimd();
  return g_hasAvx2 ? findNewlineAvx2(s, n, from) : findNewlineSse2(s, n, from);
}

// ---------- arena (reusable buffers, zero malloc/free per case) ----------

struct Line {
  uint32_t start;
  uint32_t len;
  bool bare;
};

struct IdInfo {
  int32_t idx;
  uint8_t text;  // 0 = old, 1 = new
  uint8_t bare;
  uint16_t pad;
};

struct Run {
  int32_t kind;  // 0 keep, 1 delete, 2 insert
  int32_t count;
};

struct Arena {
  // decoded texts (UTF-16), reused across cases
  std::vector<char16_t> oldText, newText;
  // patch output (UTF-16)
  std::u16string patch;
  // JSON output buffer (UTF-8 bytes)
  std::vector<uint8_t> out;
  // line tables
  std::vector<Line> oldLines, newLines;
  // interned ids
  std::vector<int32_t> oldIds, newIds;
  // hash table + id info
  std::vector<int32_t> tab;
  std::vector<IdInfo> idInfo;
  int32_t distinct = 0;
  // runs + trace
  std::vector<Run> runs;
  std::vector<int32_t> trace;
  // anchor scratch
  std::vector<int32_t> cntA, cntB, posB;
  std::vector<int32_t> px, py, bit, lenFrom, lx, ly;
  std::vector<int32_t> ax, ay;

  void clearCase() {
    patch.clear();
    oldLines.clear();
    newLines.clear();
    oldIds.clear();
    newIds.clear();
    idInfo.clear();
    distinct = 0;
    runs.clear();
    // tab / trace / scratch keep capacity; contents reset by users
  }
};

// Split a text into lines: cut after every U+000A; the last segment is a
// line only when the text does not end with U+000A (and is non-empty).
// The segment's length excludes the U+000A. Newline search is SIMD.
void splitLinesInto(const char16_t* s, size_t n, std::vector<Line>& lines) {
  lines.clear();
  lines.reserve(n / 32 + 1);
  size_t start = 0;
  while (start < n) {
    const size_t p = findNewline(s, n, start);
    if (p < n) {
      lines.push_back(Line{static_cast<uint32_t>(start), static_cast<uint32_t>(p - start), false});
      start = p + 1;
    } else {
      lines.push_back(Line{static_cast<uint32_t>(start), static_cast<uint32_t>(n - start), true});
      start = n;
    }
  }
}

inline void pushRun(std::vector<Run>& runs, int32_t kind, int32_t count) {
  if (count <= 0) return;
  if (!runs.empty() && runs.back().kind == kind) runs.back().count += count;
  else runs.push_back(Run{kind, count});
}

inline void ensureTrace(Arena& ar, size_t need) {
  if (need <= ar.trace.size()) return;
  size_t cap = ar.trace.size() ? ar.trace.size() : 65536;
  while (cap < need) cap <<= 1;
  ar.trace.resize(cap);
}

// ---- interning (middle lines only) ----

// Intern lines [lo,hi) of old and [lo2,hi2) of new into dense ids.
// Only the middle is interned; the byte-level prefix/suffix lines are
// known identical and never enter the table.
void internMiddle(Arena& ar, const char16_t* oldText, const char16_t* newText,
                  int32_t oLo, int32_t oHi, int32_t nLo, int32_t nHi) {
  const int32_t oN = oHi - oLo;
  const int32_t nN = nHi - nLo;
  ar.oldIds.assign(oN, -1);
  ar.newIds.assign(nN, -1);
  const size_t total = static_cast<size_t>(oN) + static_cast<size_t>(nN);
  const uint32_t cap = nextPow2(static_cast<uint32_t>(total * 2 > 1024 ? total * 2 : 1024));
  const uint32_t mask = cap - 1;
  ar.tab.assign(cap, -1);
  ar.idInfo.clear();
  ar.idInfo.reserve(total);
  int32_t size = 0;

  auto internOne = [&](const char16_t* text, const std::vector<Line>& lines, int32_t lo,
                       int32_t* ids, int32_t count, uint8_t textId) {
    for (int32_t i = 0; i < count; i++) {
      const Line& ln = lines[lo + i];
      uint64_t h = hashLine(text + ln.start, ln.len, ln.bare) & mask;
      while (true) {
        const int32_t e = ar.tab[h];
        if (e < 0) {
          ar.tab[h] = size;
          ar.idInfo.push_back(IdInfo{lo + i, textId, ln.bare ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0), 0});
          ids[i] = size;
          size++;
          break;
        }
        const IdInfo& info = ar.idInfo[e];
        const char16_t* fpText = info.text == 0 ? oldText : newText;
        const std::vector<Line>& fpLines = info.text == 0 ? ar.oldLines : ar.newLines;
        const Line& fp = fpLines[info.idx];
        if (fp.len == ln.len && info.bare == (ln.bare ? 1 : 0) &&
            std::memcmp(fpText + fp.start, text + ln.start, ln.len * sizeof(char16_t)) == 0) {
          ids[i] = e;
          break;
        }
        h = (h + 1) & mask;
      }
    }
  };

  internOne(oldText, ar.oldLines, oLo, ar.oldIds.data(), oN, 0);
  internOne(newText, ar.newLines, nLo, ar.newIds.data(), nN, 1);
  ar.distinct = size;
}

// ---- anchors ----

struct AnchorOut {
  std::vector<int32_t> xs, ys;  // positions in the middle's id coordinates
  int32_t lisLen = 0;  // length of the full unique-line LIS (for the dUpper bound)
};

// Anchors of oldIds[a0..a1) against newIds[b0..b1): the lexicographically
// smallest maximum-length increasing subsequence of lines unique in both,
// kept only where they form a run of >= 2 consecutive anchors in both.
// (Run-anchors were tried and removed: they can sit off the reference's
// tie-break path and change hunk boundaries.)
AnchorOut solidAnchors(Arena& ar, const int32_t* oldIds, const int32_t* newIds,
                       int32_t a0, int32_t a1, int32_t b0, int32_t b1, int32_t distinct) {
  AnchorOut out;
  const int32_t n = a1 - a0;
  const int32_t m = b1 - b0;
  if (n == 0 || m == 0 || distinct == 0) return out;

  ar.cntA.assign(distinct, 0);
  ar.cntB.assign(distinct, 0);
  ar.posB.assign(distinct, -1);
  for (int32_t i = 0; i < n; i++) ar.cntA[oldIds[a0 + i]]++;
  for (int32_t j = 0; j < m; j++) {
    const int32_t id = newIds[b0 + j];
    ar.cntB[id]++;
    if (ar.cntB[id] == 1) ar.posB[id] = j;
  }
  const int32_t maxPairs = n < m ? n : m;
  ar.px.assign(maxPairs, 0);
  ar.py.assign(maxPairs, 0);
  int32_t np = 0;
  for (int32_t x = 0; x < n; x++) {
    const int32_t id = oldIds[a0 + x];
    if (ar.cntA[id] == 1 && ar.cntB[id] == 1) {
      ar.px[np] = x;
      ar.py[np] = ar.posB[id];
      np++;
    }
  }
  if (np == 0) return out;

  // lenFrom[i]: longest increasing run starting at pair i. Fenwick
  // prefix-max over reversed y: idx(y) = m - y.
  ar.bit.assign(m + 2, 0);
  ar.lenFrom.assign(np, 0);
  int32_t maxLen = 0;
  for (int32_t i = np - 1; i >= 0; i--) {
    const int32_t idx = m - ar.py[i];
    int32_t best = 0;
    int32_t q = idx - 1;
    while (q > 0) {
      if (ar.bit[q] > best) best = ar.bit[q];
      q -= q & -q;
    }
    const int32_t L = best + 1;
    ar.lenFrom[i] = L;
    if (L > maxLen) maxLen = L;
    int32_t u = idx;
    while (u <= m + 1) {
      if (L > ar.bit[u]) ar.bit[u] = L;
      u += u & -u;
    }
  }

  ar.lx.assign(maxLen, 0);
  ar.ly.assign(maxLen, 0);
  int32_t prevY = -1;
  int32_t remaining = maxLen;
  int32_t nl = 0;
  for (int32_t i = 0; i < np && remaining > 0; i++) {
    if (ar.py[i] > prevY && ar.lenFrom[i] == remaining) {
      ar.lx[nl] = ar.px[i];
      ar.ly[nl] = ar.py[i];
      nl++;
      prevY = ar.py[i];
      remaining--;
    }
  }

  out.xs.reserve(nl);
  out.ys.reserve(nl);
  out.lisLen = maxLen;
  for (int32_t i = 0; i < nl; i++) {
    const bool solid =
        (i > 0 && ar.lx[i - 1] == ar.lx[i] - 1 && ar.ly[i - 1] == ar.ly[i] - 1) ||
        (i + 1 < nl && ar.lx[i + 1] == ar.lx[i] + 1 && ar.ly[i + 1] == ar.ly[i] + 1);
    if (solid) {
      out.xs.push_back(a0 + ar.lx[i]);
      out.ys.push_back(b0 + ar.ly[i]);
    }
  }
  return out;
}

// ---- Myers kernel (exact, dominance-pruned) ----

// Append the runs of oldIds[a0..a1) into newIds[b0..b1). Returns false on
// an internal failure (the caller falls back to the JS pipeline).
// When the segment is large, diagonals that cannot reach (N,M) within
// dUpper edits are pruned (admissible bound: from (x,y) at depth d, at
// least |(N-x)-(M-y)| more edits are needed). dUpper must be a valid
// upper bound on this segment's true edit distance; pass -1 to disable.
bool appendSegmentRuns(Arena& ar, const int32_t* oldIds, const int32_t* newIds,
                       int32_t a0, int32_t a1, int32_t b0, int32_t b1,
                       std::vector<Run>& runs, int32_t dUpper) {
  const int32_t N = a1 - a0;
  const int32_t M = b1 - b0;
  if (N == 0) {
    pushRun(runs, 2, M);
    return true;
  }
  if (M == 0) {
    pushRun(runs, 1, N);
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
      pushRun(runs, 0, N);
      return true;
    }
  }

  auto snake = [&](int32_t x, int32_t y) {
    while (x < N && y < M && oldIds[a0 + x] == newIds[b0 + y]) {
      x++;
      y++;
    }
    return x;
  };

  const bool prune = dUpper >= 0 && (N + M) > 800;
  auto dead = [&](int32_t d, int32_t x, int32_t k) -> bool {
    if (!prune) return false;
    const int32_t y = x - k;
    const int32_t need = (N - x) - (M - y);
    const int32_t ad = need < 0 ? -need : need;
    return d + ad > dUpper;
  };

  int32_t D = -1;
  const int32_t v0 = snake(0, 0);
  ensureTrace(ar, 1);
  ar.trace[0] = (prune && dead(0, v0, 0)) ? -1 : v0;
  if (v0 == N && v0 == M) D = 0;
  for (int32_t d = 1; D < 0 && d <= N + M; d++) {
    const size_t prevOff = static_cast<size_t>(d - 1) * static_cast<size_t>(d - 1);
    const size_t curOff = static_cast<size_t>(d) * static_cast<size_t>(d);
    ensureTrace(ar, curOff + 2 * d + 1);
    bool done = false;
    for (int32_t k = -d, ki = 0; k <= d; k += 2, ki++) {
      const int32_t delV = (k - 1 >= -(d - 1) && k - 1 <= d - 1)
          ? ar.trace[prevOff + static_cast<size_t>((k - 1 + (d - 1)) >> 1)]
          : -1;
      const int32_t insV = (k + 1 >= -(d - 1) && k + 1 <= d - 1)
          ? ar.trace[prevOff + static_cast<size_t>((k + 1 + (d - 1)) >> 1)]
          : -1;
      const bool canDel = delV >= 0 && delV < N;
      const bool canIns = insV >= 0 && insV - k <= M;
      if (!canDel && !canIns) {
        ar.trace[curOff + ki] = -1;
        continue;
      }
      const int32_t delX = canDel ? delV + 1 : -1;
      const int32_t insX = canIns ? insV : -1;
      const int32_t x0 = (canDel && (!canIns || delX >= insX)) ? delX : insX;
      const int32_t x = snake(x0, x0 - k);
      if (dead(d, x, k)) {
        ar.trace[curOff + ki] = -1;
        continue;
      }
      ar.trace[curOff + ki] = x;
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
    pushRun(runs, 0, N);
    return true;
  }

  std::vector<Run> ops;
  int32_t x = N;
  int32_t y = M;
  for (int32_t d = D; d >= 1; d--) {
    const int32_t k = x - y;
    const size_t prevOff = static_cast<size_t>(d - 1) * static_cast<size_t>(d - 1);
    auto getV = [&](int32_t kk) -> int32_t {
      if (kk < -(d - 1) || kk > d - 1) return -1;
      return ar.trace[prevOff + static_cast<size_t>((kk + (d - 1)) >> 1)];
    };
    const int32_t delV = getV(k - 1);
    const int32_t insV = getV(k + 1);
    const bool canDel = delV >= 0 && delV < N;
    const bool canIns = insV >= 0 && insV - k <= M;
    if (!canDel && !canIns) return false;
    const int32_t delX = canDel ? delV + 1 : -1;
    const int32_t insX = canIns ? insV : -1;
    const bool isDel = canDel && (!canIns || delX >= insX);
    const int32_t x0 = isDel ? delX : insX;
    const int32_t keep = x - x0;
    if (keep < 0) return false;
    if (keep > 0) ops.push_back(Run{0, keep});
    if (isDel) {
      ops.push_back(Run{1, 1});
      x = x0 - 1;
      y = x0 - k;
    } else {
      ops.push_back(Run{2, 1});
      x = x0;
      y = x0 - k - 1;
    }
  }
  if (x != y) return false;
  if (x > 0) ops.push_back(Run{0, x});
  std::reverse(ops.begin(), ops.end());
  for (const Run& op : ops) pushRun(runs, op.kind, op.count);
  return true;
}

// ---- patch ----

inline void appendAscii(std::u16string& out, const char* s) {
  while (*s) out.push_back(static_cast<char16_t>(*s++));
}

inline void appendInt(std::u16string& out, int32_t v) {
  char buf[16];
  int len = 0;
  if (v == 0) {
    out.push_back(u'0');
    return;
  }
  while (v > 0) {
    buf[len++] = static_cast<char>('0' + (v % 10));
    v /= 10;
  }
  while (len > 0) out.push_back(static_cast<char16_t>(buf[--len]));
}

inline void emitRun(std::u16string& out, char16_t op, const char16_t* text,
                    const std::vector<Line>& lines, int32_t a, int32_t b, bool textBare,
                    int32_t totalLines) {
  if (b <= a) return;
  out.push_back(op);
  const Line& first = lines[a];
  out.append(text + first.start, first.len);
  for (int32_t i = a + 1; i < b; i++) {
    out.push_back(u'\n');
    out.push_back(op);
    const Line& ln = lines[i];
    out.append(text + ln.start, ln.len);
  }
  out.push_back(u'\n');
  if (textBare && b == totalLines) {
    out.push_back(u'%');
    out.push_back(u'\n');
  }
}

const int32_t CONTEXT = 3;

struct Change {
  int32_t o, p, dels, ins;
};

void buildPatch(const char16_t* oldText, const std::vector<Line>& oldLines, bool oldBare, int32_t n,
                const char16_t* newText, const std::vector<Line>& newLines, bool newBare, int32_t m,
                const std::vector<Run>& runs, std::u16string& out) {
  std::vector<Change> changes;
  int32_t o = 0, p = 0, deleted = 0, inserted = 0;
  for (const Run& r : runs) {
    if (r.kind == 0) {
      o += r.count;
      p += r.count;
      continue;
    }
    Change* c = nullptr;
    if (!changes.empty()) {
      Change& last = changes.back();
      if (last.o + last.dels == o && last.p + last.ins == p) c = &last;
    }
    if (!c) {
      changes.push_back(Change{o, p, 0, 0});
      c = &changes.back();
    }
    if (r.kind == 1) {
      c->dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c->ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  std::vector<std::vector<Change>> hunks;
  for (const Change& c : changes) {
    if (!hunks.empty()) {
      std::vector<Change>& h = hunks.back();
      const Change& prev = h.back();
      if (c.o - (prev.o + prev.dels) <= 2 * CONTEXT) {
        h.push_back(c);
        continue;
      }
    }
    hunks.push_back(std::vector<Change>{c});
  }

  appendAscii(out, "makefun-diff/1 old=");
  appendInt(out, n);
  appendAscii(out, " new=");
  appendInt(out, m);
  appendAscii(out, " hunks=");
  appendInt(out, static_cast<int32_t>(hunks.size()));
  appendAscii(out, " deleted=");
  appendInt(out, deleted);
  appendAscii(out, " inserted=");
  appendInt(out, inserted);
  out.push_back(u'\n');

  for (const std::vector<Change>& h : hunks) {
    const Change& first = h.front();
    const Change& last = h.back();
    const int32_t oldStart = first.o - CONTEXT > 0 ? first.o - CONTEXT : 0;
    const int32_t newStart = first.p - (first.o - oldStart);
    const int32_t after = n - (last.o + last.dels) < CONTEXT ? n - (last.o + last.dels) : CONTEXT;
    const int32_t oldEnd = last.o + last.dels + after;
    const int32_t newEnd = last.p + last.ins + after;
    appendAscii(out, "@ ");
    appendInt(out, oldStart + 1);
    out.push_back(u' ');
    appendInt(out, oldEnd - oldStart);
    out.push_back(u' ');
    appendInt(out, newStart + 1);
    out.push_back(u' ');
    appendInt(out, newEnd - newStart);
    out.push_back(u'\n');
    int32_t at = oldStart;
    for (const Change& c : h) {
      emitRun(out, u'=', oldText, oldLines, at, c.o, oldBare, n);
      emitRun(out, u'-', oldText, oldLines, c.o, c.o + c.dels, oldBare, n);
      emitRun(out, u'+', newText, newLines, c.p, c.p + c.ins, newBare, m);
      at = c.o + c.dels;
    }
    emitRun(out, u'=', oldText, oldLines, at, oldEnd, oldBare, n);
  }
}

// ---- top level ----

int32_t countLinesU16(const char16_t* s, size_t n) {
  if (n == 0) return 0;
  int32_t cnt = 0;
  for (size_t i = 0; i < n; i++) {
    if (s[i] == u'\n') cnt++;
  }
  return s[n - 1] == u'\n' ? cnt : cnt + 1;
}

// Returns false on an internal failure (caller falls back to JS).
bool runDiff(Arena& ar, const char16_t* oldText, size_t oldLen, const char16_t* newText,
             size_t newLen, std::u16string& out) {
  if (oldLen == newLen && (oldLen == 0 || std::memcmp(oldText, newText, oldLen * sizeof(char16_t)) == 0)) {
    const int32_t n = countLinesU16(oldText, oldLen);
    appendAscii(out, "makefun-diff/1 old=");
    appendInt(out, n);
    appendAscii(out, " new=");
    appendInt(out, n);
    appendAscii(out, " hunks=0 deleted=0 inserted=0\n");
    return true;
  }

  // Byte-level common prefix/suffix, rounded to whole lines, so the
  // prefix/suffix lines are never interned.
  const size_t minLen = oldLen < newLen ? oldLen : newLen;
  size_t preUnits = commonPrefix(oldText, newText, minLen);
  while (preUnits > 0 && oldText[preUnits - 1] != u'\n') preUnits--;
  size_t sufUnits = commonSuffix(oldText, oldLen, newText, newLen);
  size_t sufStart = oldLen;  // start of the suffix in oldText units
  if (sufUnits > 0) {
    size_t s = oldLen - sufUnits;
    size_t sNew = newLen - sufUnits;  // corresponding start in newText
    const bool oldBoundary = (s == 0 || oldText[s - 1] == u'\n');
    const bool newBoundary = (sNew == 0 || newText[sNew - 1] == u'\n');
    if (oldBoundary && newBoundary) {
      sufStart = s;  // already at a line boundary in both texts
    } else {
      // Advance into the suffix to just after the next '\n'. That '\n' is
      // inside the identical suffix bytes, so the new position is a line
      // boundary in both texts. (If there is no '\n' left, the suffix is
      // empty.) This matters when the byte before the suffix differs
      // between old and new (e.g. old ends "...\r\n\r\n" while new ends
      // "...;\r\n"): the raw byte suffix is then a whole line in old but
      // only a tail fragment in new, and must be dropped.
      size_t t = s;
      while (t < oldLen && oldText[t] != u'\n') t++;
      sufStart = (t < oldLen) ? t + 1 : oldLen;
    }
  }
  // Clamp: suffix must not overlap the prefix.
  if (sufStart < preUnits) {
    sufStart = oldLen;
  }
  const int32_t preL = static_cast<int32_t>(countNewlines(oldText, preUnits));
  // Suffix line count: one per '\n', plus one more if the suffix is
  // non-empty and ends on a bare (unterminated) line.
  size_t sufLenU = oldLen - sufStart;
  int32_t sufL = static_cast<int32_t>(
      countNewlines(oldText + sufStart, sufLenU) +
      ((sufLenU > 0 && oldText[oldLen - 1] != u'\n') ? 1 : 0));

  splitLinesInto(oldText, oldLen, ar.oldLines);
  splitLinesInto(newText, newLen, ar.newLines);
  const int32_t n = static_cast<int32_t>(ar.oldLines.size());
  const int32_t m = static_cast<int32_t>(ar.newLines.size());
  // The byte prefix and suffix are computed independently on the full
  // texts, so on a short text they can overlap (a repeated line can be
  // both the last prefix line and the first suffix line). The suffix
  // must fit in the lines remaining after the prefix in BOTH texts, or
  // the middle range goes negative and the interning/Myers index out of
  // range. Clamp it (the id-level strip below reclaims any real suffix
  // the byte rounding missed).
  if (preL + sufL > n) sufL = n - preL;
  if (preL + sufL > m) sufL = m - preL;
  if (sufL < 0) sufL = 0;
  const bool oldBare = n > 0 && ar.oldLines.back().bare;
  const bool newBare = m > 0 && ar.newLines.back().bare;
  // Intern only the middle.
  const int32_t oLo = preL;
  const int32_t oHi = n - sufL;
  const int32_t nLo = preL;
  const int32_t nHi = m - sufL;
  internMiddle(ar, oldText, newText, oLo, oHi, nLo, nHi);
  const int32_t nMid = oHi - oLo;
  const int32_t mMid = nHi - nLo;

  // Id-level strip on the middle (catches what byte rounding missed).
  int32_t idPre = 0;
  while (idPre < nMid && idPre < mMid && ar.oldIds[idPre] == ar.newIds[idPre]) idPre++;
  int32_t idSuf = 0;
  while (idSuf < nMid - idPre && idSuf < mMid - idPre &&
         ar.oldIds[nMid - 1 - idSuf] == ar.newIds[mMid - 1 - idSuf])
    idSuf++;

  const int32_t a0 = idPre;
  const int32_t a1 = nMid - idSuf;
  const int32_t b0 = idPre;
  const int32_t b1 = mMid - idSuf;
  const int32_t base = preL + idPre;  // middle-middle start in full-line coords
  AnchorOut anchors = solidAnchors(ar, ar.oldIds.data(), ar.newIds.data(), a0, a1, b0, b1, ar.distinct);

  // Upper bound on the middle's edit distance (LIS of unique lines is a
  // common subsequence, so D <= N+M-2*LIS). Valid for every segment.
  // Reuses the LIS length solidAnchors already computed (same range) so
  // the LIS is not computed twice.
  const int32_t dUpper = (a1 - a0) + (b1 - b0) - 2 * anchors.lisLen;

  std::vector<Run>& runs = ar.runs;
  runs.clear();
  if (base > 0) runs.push_back(Run{0, base});
  {
    int32_t pa = a0, pb = b0;
    for (size_t i = 0; i < anchors.xs.size(); i++) {
      const int32_t x = anchors.xs[i];
      const int32_t y = anchors.ys[i];
      if (!appendSegmentRuns(ar, ar.oldIds.data(), ar.newIds.data(), pa, x, pb, y, runs, dUpper)) return false;
      // Anchor line itself is kept; runs are in middle coords here, so
      // shift the anchor keep by base when merging: handled below by
      // building runs in middle coords then offsetting at the end.
      if (!runs.empty() && runs.back().kind == 0) runs.back().count += 1;
      else runs.push_back(Run{0, 1});
      pa = x + 1;
      pb = y + 1;
    }
    if (!appendSegmentRuns(ar, ar.oldIds.data(), ar.newIds.data(), pa, a1, pb, b1, runs, dUpper)) return false;
  }
  // Runs are (kind,count) sequences: the leading keep is the byte/id
  // prefix in full-line coords, the middle runs follow in order, and the
  // trailing suffix keep is appended. Counts need no offsetting.
  const int32_t sufTotal = sufL + idSuf;
  if (sufTotal > 0) {
    if (!runs.empty() && runs.back().kind == 0) runs.back().count += sufTotal;
    else runs.push_back(Run{0, sufTotal});
  }

  int32_t anchorD = 0;
  for (const Run& r : runs) {
    if (r.kind != 0) anchorD += r.count;
  }
  if (anchorD <= 700) {
    std::vector<Run> exact;
    if (base > 0) exact.push_back(Run{0, base});
    if (!appendSegmentRuns(ar, ar.oldIds.data(), ar.newIds.data(), a0, a1, b0, b1, exact, dUpper)) return false;
    if (sufTotal > 0) {
      if (!exact.empty() && exact.back().kind == 0) exact.back().count += sufTotal;
      else exact.push_back(Run{0, sufTotal});
    }
    buildPatch(oldText, ar.oldLines, oldBare, n, newText, ar.newLines, newBare, m, exact, out);
    return true;
  }

  buildPatch(oldText, ar.oldLines, oldBare, n, newText, ar.newLines, newBare, m, runs, out);
  return true;
}

// ---- JSON file pipeline ----

// Decode one UTF-8 sequence starting at p (p < end). Returns the code
// point and advances p. Invalid bytes yield U+FFFD (matching Node's
// readFileSync UTF-8 decoding).
inline uint32_t decodeUtf8(const uint8_t*& p, const uint8_t* end) {
  const uint8_t c = *p;
  if (c < 0x80) {
    p++;
    return c;
  }
  if (c >= 0xC2 && c <= 0xDF && p + 1 < end && (p[1] & 0xC0) == 0x80) {
    const uint32_t cp = ((c & 0x1F) << 6) | (p[1] & 0x3F);
    p += 2;
    return cp;
  }
  if (c >= 0xE0 && c <= 0xEF && p + 2 < end && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80) {
    uint32_t cp = ((c & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
    // Reject overlongs and UTF-16 surrogates.
    if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) {
      p += 1;
      return 0xFFFD;
    }
    p += 3;
    return cp;
  }
  if (c >= 0xF0 && c <= 0xF4 && p + 3 < end && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80 &&
      (p[3] & 0xC0) == 0x80) {
    uint32_t cp = ((c & 0x07) << 18) | ((p[1] & 0x3F) << 12) | ((p[2] & 0x3F) << 6) | (p[3] & 0x3F);
    if (cp < 0x10000 || cp > 0x10FFFF) {
      p += 1;
      return 0xFFFD;
    }
    p += 4;
    return cp;
  }
  p += 1;
  return 0xFFFD;
}

inline void appendUtf16(std::vector<char16_t>& out, uint32_t cp) {
  if (cp < 0x10000) {
    out.push_back(static_cast<char16_t>(cp));
  } else {
    cp -= 0x10000;
    out.push_back(static_cast<char16_t>(0xD800 + (cp >> 10)));
    out.push_back(static_cast<char16_t>(0xDC00 + (cp & 0x3FF)));
  }
}

inline int hexVal(uint8_t c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

// Decode a JSON string span (raw bytes between the quotes, not including
// them) into UTF-16 code units, exactly as JSON.parse would. Fast path
// when there is no backslash.
bool decodeJsonString(const uint8_t* s, size_t len, std::vector<char16_t>& out) {
  // Output in UTF-16 units is <= len (each escape yields <= 1 unit), so
  // resize once and write through a raw pointer (no per-unit push_back).
  out.resize(len + 1);
  char16_t* dst = out.data();
  size_t j = 0;
  // Fast path: no backslash. Still need UTF-8 -> UTF-16.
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
    // Pure ASCII, no escapes: widening copy (auto-vectorized).
    for (size_t i = 0; i < len; i++) dst[j++] = static_cast<char16_t>(s[i]);
    out.resize(j);
    return true;
  }
  if (!hasBackslash) {
    // UTF-8, no escapes.
    const uint8_t* p = s;
    const uint8_t* end = s + len;
    while (p < end) {
      uint32_t cp = decodeUtf8(p, end);
      if (cp < 0x10000) {
        dst[j++] = static_cast<char16_t>(cp);
      } else {
        dst[j++] = static_cast<char16_t>(0xD800 + ((cp - 0x10000) >> 10));
        dst[j++] = static_cast<char16_t>(0xDC00 + ((cp - 0x10000) & 0x3FF));
      }
    }
    out.resize(j);
    return true;
  }
  // Full decode with escapes. Copy runs of plain ASCII bytes in bulk
  // between escapes (widening copy, auto-vectorized); handle each escape
  // and each high byte individually.
  const uint8_t* p = s;
  const uint8_t* end = s + len;
  while (p < end) {
    // Find the next backslash or high byte.
    const uint8_t* q = p;
    while (q < end && *q != '\\' && *q < 0x80) q++;
    const size_t runLen = static_cast<size_t>(q - p);
    for (size_t k = 0; k < runLen; k++) dst[j++] = static_cast<char16_t>(p[k]);
    p = q;
    if (p >= end) break;
    const uint8_t c = *p;
    if (c == '\\') {
      p++;
      if (p >= end) return false;
      const uint8_t e = *p;
      p++;
      switch (e) {
        case '"': dst[j++] = u'"'; break;
        case '\\': dst[j++] = u'\\'; break;
        case '/': dst[j++] = u'/'; break;
        case 'b': dst[j++] = u'\b'; break;
        case 'f': dst[j++] = u'\f'; break;
        case 'n': dst[j++] = u'\n'; break;
        case 'r': dst[j++] = u'\r'; break;
        case 't': dst[j++] = u'\t'; break;
        case 'u': {
          if (p + 4 > end) return false;
          int v = 0;
          for (int k = 0; k < 4; k++) {
            const int h = hexVal(p[k]);
            if (h < 0) return false;
            v = (v << 4) | h;
          }
          p += 4;
          dst[j++] = static_cast<char16_t>(v);
          break;
        }
        default:
          return false;
      }
    } else {
      // High byte: UTF-8 sequence.
      uint32_t cp = decodeUtf8(p, end);
      if (cp < 0x10000) {
        dst[j++] = static_cast<char16_t>(cp);
      } else {
        dst[j++] = static_cast<char16_t>(0xD800 + ((cp - 0x10000) >> 10));
        dst[j++] = static_cast<char16_t>(0xDC00 + ((cp - 0x10000) & 0x3FF));
      }
    }
  }
  out.resize(j);
  return true;
}

// Skip one JSON value starting at *p (p points at the value's first
// byte). Advances *p past it. Returns false on malformed input.
bool skipJsonValue(const uint8_t*& p, const uint8_t* end);

bool skipJsonString(const uint8_t*& p, const uint8_t* end) {
  // *p points at the opening quote.
  if (p >= end || *p != '"') return false;
  p++;
  while (p < end) {
    const uint8_t c = *p;
    if (c == '\\') {
      p += 2;
      continue;
    }
    if (c == '"') {
      p++;
      return true;
    }
    p++;
  }
  return false;
}

bool skipJsonValue(const uint8_t*& p, const uint8_t* end) {
  while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
  if (p >= end) return false;
  const uint8_t c = *p;
  if (c == '"') return skipJsonString(p, end);
  if (c == '{') {
    p++;
    while (true) {
      while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
      if (p >= end) return false;
      if (*p == '}') {
        p++;
        return true;
      }
      if (!skipJsonString(p, end)) return false;
      while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
      if (p >= end || *p != ':') return false;
      p++;
      if (!skipJsonValue(p, end)) return false;
      while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
      if (p >= end) return false;
      if (*p == ',') {
        p++;
        continue;
      }
      if (*p == '}') {
        p++;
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
        return true;
      }
      if (!skipJsonValue(p, end)) return false;
      while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
      if (p >= end) return false;
      if (*p == ',') {
        p++;
        continue;
      }
      if (*p == ']') {
        p++;
        return true;
      }
      return false;
    }
  }
  // Number / literal: scan to a delimiter.
  while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\n' &&
         *p != '\r')
    p++;
  return true;
}

// Find the span of a JSON string value: *p points at the opening quote.
// On success sets *spanStart/*spanLen (bytes between the quotes) and
// advances *p past the closing quote.
bool readJsonStringSpan(const uint8_t*& p, const uint8_t* end, const uint8_t*& spanStart,
                        size_t& spanLen) {
  if (p >= end || *p != '"') return false;
  p++;
  spanStart = p;
  while (p < end) {
    const uint8_t c = *p;
    if (c == '\\') {
      p += 2;
      continue;
    }
    if (c == '"') {
      spanLen = static_cast<size_t>(p - spanStart);
      p++;
      return true;
    }
    p++;
  }
  return false;
}

inline void skipWs(const uint8_t*& p, const uint8_t* end) {
  while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
}

// Parse one JSON object, capturing the spans of any "old"/"new" string
// values found in it or in nested objects (the case format nests them
// under "input"). Returns false on malformed input. *p must point at
// the opening '{'; on success it points just past the closing '}'.
bool scanObjectForSpans(const uint8_t*& p, const uint8_t* end, const uint8_t*& oldSpan,
                        size_t& oldLen, const uint8_t*& newSpan, size_t& newLen, int depth) {
  if (depth > 8) return false;
  if (p >= end || *p != '{') return false;
  p++;
  while (true) {
    skipWs(p, end);
    if (p >= end) return false;
    if (*p == '}') {
      p++;
      return true;
    }
    const uint8_t* keyStart = nullptr;
    size_t keyLen = 0;
    if (!readJsonStringSpan(p, end, keyStart, keyLen)) return false;
    skipWs(p, end);
    if (p >= end || *p != ':') return false;
    p++;
    skipWs(p, end);
    if (p >= end) return false;
    const bool isOld = keyLen == 3 && std::memcmp(keyStart, "old", 3) == 0;
    const bool isNew = keyLen == 3 && std::memcmp(keyStart, "new", 3) == 0;
    if (isOld || isNew) {
      const uint8_t* span = nullptr;
      size_t slen = 0;
      if (!readJsonStringSpan(p, end, span, slen)) return false;
      if (isOld) {
        oldSpan = span;
        oldLen = slen;
      } else {
        newSpan = span;
        newLen = slen;
      }
    } else if (*p == '{') {
      if (!scanObjectForSpans(p, end, oldSpan, oldLen, newSpan, newLen, depth + 1)) return false;
    } else {
      if (!skipJsonValue(p, end)) return false;
    }
    skipWs(p, end);
    if (p >= end) return false;
    if (*p == ',') {
      p++;
      continue;
    }
    if (*p == '}') {
      p++;
      return true;
    }
    return false;
  }
}

// Append one UTF-16 code unit as UTF-8 bytes.
inline void appendUtf8(std::vector<uint8_t>& out, uint32_t cp) {
  if (cp < 0x80) {
    out.push_back(static_cast<uint8_t>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<uint8_t>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<uint8_t>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<uint8_t>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<uint8_t>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<uint8_t>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<uint8_t>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<uint8_t>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<uint8_t>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<uint8_t>(0x80 | (cp & 0x3F)));
  }
}

const char kHexLower[] = "0123456789abcdef";

// Append a UTF-16 string as a JSON string literal (with quotes), escaped
// exactly as V8's JSON.stringify does (well-formed: lone surrogates as
// \uXXXX, paired surrogates as the character).
void appendJsonEscaped(std::vector<uint8_t>& out, const char16_t* s, size_t n) {
  // Append s as a JSON string literal (with quotes). Runs of safe ASCII
  // (0x20-0x7E except '"' and '\\') are copied in bulk via a narrowing
  // loop (auto-vectorized); only chars needing an escape are handled one
  // by one. Output is written through a raw pointer into a pre-sized
  // tail of `out` (grown on the rare path where escapes blow past the
  // 2x reserve).
  const size_t base = out.size();
  out.resize(base + n * 2 + 64);
  uint8_t* dst = out.data() + base;
  size_t j = 0;
  size_t cap = n * 2 + 64;
  auto ensure = [&](size_t need) {
    if (j + need > cap) {
      // Rare: many escapes. Grow the vector and re-point dst.
      const size_t newCap = j + need + 1024;
      out.resize(base + newCap);
      dst = out.data() + base;
      cap = newCap;
    }
  };
  ensure(1);
  dst[j++] = '"';
  size_t i = 0;
  while (i < n) {
    // Find the next char needing an escape (or a non-ASCII unit).
    size_t k = i;
    while (k < n) {
      const uint32_t u = s[k];
      if (u < 0x20 || u == '"' || u == '\\' || u >= 0x7F) break;
      k++;
    }
    // Bulk-copy the safe ASCII run [i, k) (narrowing, auto-vectorized).
    const size_t runLen = k - i;
    if (runLen > 0) {
      ensure(runLen);
      for (size_t t = 0; t < runLen; t++) dst[j++] = static_cast<uint8_t>(s[i + t]);
      i = k;
    }
    if (i >= n) break;
    const uint32_t u = s[i];
    if (u == '"') { ensure(2); dst[j++] = '\\'; dst[j++] = '"'; i++; continue; }
    if (u == '\\') { ensure(2); dst[j++] = '\\'; dst[j++] = '\\'; i++; continue; }
    if (u == 0x08) { ensure(2); dst[j++] = '\\'; dst[j++] = 'b'; i++; continue; }
    if (u == 0x09) { ensure(2); dst[j++] = '\\'; dst[j++] = 't'; i++; continue; }
    if (u == 0x0A) { ensure(2); dst[j++] = '\\'; dst[j++] = 'n'; i++; continue; }
    if (u == 0x0C) { ensure(2); dst[j++] = '\\'; dst[j++] = 'f'; i++; continue; }
    if (u == 0x0D) { ensure(2); dst[j++] = '\\'; dst[j++] = 'r'; i++; continue; }
    if (u < 0x20) {
      ensure(6);
      dst[j++] = '\\'; dst[j++] = 'u'; dst[j++] = '0'; dst[j++] = '0';
      dst[j++] = static_cast<uint8_t>(kHexLower[(u >> 4) & 0xF]);
      dst[j++] = static_cast<uint8_t>(kHexLower[u & 0xF]);
      i++;
      continue;
    }
    if (u >= 0xD800 && u <= 0xDBFF) {
      if (i + 1 < n && s[i + 1] >= 0xDC00 && s[i + 1] <= 0xDFFF) {
        const uint32_t cp = 0x10000 + ((u - 0xD800) << 10) + (s[i + 1] - 0xDC00);
        ensure(4);
        // appendUtf8 into the raw tail.
        if (cp < 0x80) { dst[j++] = static_cast<uint8_t>(cp); }
        else if (cp < 0x800) { dst[j++] = static_cast<uint8_t>(0xC0 | (cp >> 6)); dst[j++] = static_cast<uint8_t>(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { dst[j++] = static_cast<uint8_t>(0xE0 | (cp >> 12)); dst[j++] = static_cast<uint8_t>(0x80 | ((cp >> 6) & 0x3F)); dst[j++] = static_cast<uint8_t>(0x80 | (cp & 0x3F)); }
        else { dst[j++] = static_cast<uint8_t>(0xF0 | (cp >> 18)); dst[j++] = static_cast<uint8_t>(0x80 | ((cp >> 12) & 0x3F)); dst[j++] = static_cast<uint8_t>(0x80 | ((cp >> 6) & 0x3F)); dst[j++] = static_cast<uint8_t>(0x80 | (cp & 0x3F)); }
        i += 2;
        continue;
      }
      // Lone high surrogate -> \uXXXX.
      ensure(6);
      dst[j++] = '\\'; dst[j++] = 'u';
      dst[j++] = static_cast<uint8_t>(kHexLower[(u >> 12) & 0xF]);
      dst[j++] = static_cast<uint8_t>(kHexLower[(u >> 8) & 0xF]);
      dst[j++] = static_cast<uint8_t>(kHexLower[(u >> 4) & 0xF]);
      dst[j++] = static_cast<uint8_t>(kHexLower[u & 0xF]);
      i++;
      continue;
    }
    if (u >= 0xDC00 && u <= 0xDFFF) {
      // Lone low surrogate -> \uXXXX.
      ensure(6);
      dst[j++] = '\\'; dst[j++] = 'u';
      dst[j++] = static_cast<uint8_t>(kHexLower[(u >> 12) & 0xF]);
      dst[j++] = static_cast<uint8_t>(kHexLower[(u >> 8) & 0xF]);
      dst[j++] = static_cast<uint8_t>(kHexLower[(u >> 4) & 0xF]);
      dst[j++] = static_cast<uint8_t>(kHexLower[u & 0xF]);
      i++;
      continue;
    }
    // Non-ASCII, non-surrogate: UTF-8 encode (1-3 bytes).
    ensure(3);
    if (u < 0x80) { dst[j++] = static_cast<uint8_t>(u); }
    else if (u < 0x800) { dst[j++] = static_cast<uint8_t>(0xC0 | (u >> 6)); dst[j++] = static_cast<uint8_t>(0x80 | (u & 0x3F)); }
    else { dst[j++] = static_cast<uint8_t>(0xE0 | (u >> 12)); dst[j++] = static_cast<uint8_t>(0x80 | ((u >> 6) & 0x3F)); dst[j++] = static_cast<uint8_t>(0x80 | (u & 0x3F)); }
    i++;
  }
  ensure(1);
  dst[j++] = '"';
  out.resize(base + j);
}

// Run the whole file pipeline in C++: mmap input, parse cases, diff
// each, write answers.json. Returns the case count, or -1 on failure.
int32_t runFileImpl(Arena& ar, const char* inputPath, const char* outputPath) {
  const int fd = open(inputPath, O_RDONLY);
  if (fd < 0) return -1;
  struct stat st;
  if (fstat(fd, &st) != 0) {
    close(fd);
    return -1;
  }
  const size_t len = static_cast<size_t>(st.st_size);
  const uint8_t* data = nullptr;
  if (len > 0) {
    void* m = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) {
      close(fd);
      return -1;
    }
    data = static_cast<const uint8_t*>(m);
  }
  const uint8_t* end = data + len;

  int32_t count = -1;
  std::vector<uint8_t>& out = ar.out;
  out.clear();
  out.reserve(len + 1024);
  out.push_back('[');

  bool ok = false;
  do {
    const uint8_t* p = data;
    skipWs(p, end);
    if (p >= end || *p != '[') break;
    p++;
    bool first = true;
    int32_t nCases = 0;
    while (true) {
      skipWs(p, end);
      if (p >= end) break;
      if (*p == ']') {
        p++;
        ok = true;
        break;
      }
      if (!first) {
        if (*p != ',') break;
        p++;
        skipWs(p, end);
      }
      first = false;
      // One case object ("old"/"new" nested under "input").
      const uint8_t* oldSpan = nullptr;
      const uint8_t* newSpan = nullptr;
      size_t oldLen = 0, newLen = 0;
      if (!scanObjectForSpans(p, end, oldSpan, oldLen, newSpan, newLen, 0)) break;
      if (oldSpan == nullptr || newSpan == nullptr) break;
      // Decode + diff this case.
      ar.clearCase();
      if (!decodeJsonString(oldSpan, oldLen, ar.oldText)) break;
      if (!decodeJsonString(newSpan, newLen, ar.newText)) break;
      ar.patch.clear();
      if (!runDiff(ar, ar.oldText.data(), ar.oldText.size(), ar.newText.data(), ar.newText.size(),
                   ar.patch))
        break;
      if (nCases > 0) out.push_back(',');
      appendJsonEscaped(out, ar.patch.data(), ar.patch.size());
      nCases++;
    }
    if (!ok) break;
    count = nCases;
  } while (false);

  if (len > 0 && data != nullptr) munmap(const_cast<uint8_t*>(data), len);
  close(fd);
  if (count < 0) return -1;

  out.push_back(']');
  // No trailing newline: output must be byte-identical to JSON.stringify(answers).
  const int ofd = open(outputPath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (ofd < 0) return -1;
  size_t written = 0;
  while (written < out.size()) {
    const ssize_t w = write(ofd, out.data() + written, out.size() - written);
    if (w <= 0) {
      close(ofd);
      return -1;
    }
    written += static_cast<size_t>(w);
  }
  close(ofd);
  return count;
}

}  // namespace

// ---- N-API binding ----

namespace {

thread_local Arena g_arena;

napi_value getStringArg(napi_env env, napi_value v, std::string& out) {
  size_t len = 0;
  if (napi_get_value_string_utf8(env, v, nullptr, 0, &len) != napi_ok) return nullptr;
  out.resize(len);
  if (napi_get_value_string_utf8(env, v, out.data(), len + 1, &len) != napi_ok) return nullptr;
  return v;
}

napi_value Run(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  if (napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr) != napi_ok) return nullptr;
  if (argc < 1) {
    napi_throw_type_error(env, nullptr, "makefun-diff: the input is { old, new }, two strings");
    return nullptr;
  }
  napi_value input = argv[0];
  napi_valuetype t = napi_undefined;
  napi_typeof(env, input, &t);
  if (t != napi_object) {
    napi_throw_type_error(env, nullptr, "makefun-diff: the input is { old, new }, two strings");
    return nullptr;
  }
  napi_value oldVal = nullptr, newVal = nullptr;
  napi_get_named_property(env, input, "old", &oldVal);
  napi_get_named_property(env, input, "new", &newVal);
  napi_typeof(env, oldVal, &t);
  if (t != napi_string) {
    napi_throw_type_error(env, nullptr, "makefun-diff: the input is { old, new }, two strings");
    return nullptr;
  }
  napi_typeof(env, newVal, &t);
  if (t != napi_string) {
    napi_throw_type_error(env, nullptr, "makefun-diff: the input is { old, new }, two strings");
    return nullptr;
  }
  size_t oldLen = 0, newLen = 0;
  napi_get_value_string_utf16(env, oldVal, nullptr, 0, &oldLen);
  napi_get_value_string_utf16(env, newVal, nullptr, 0, &newLen);
  std::vector<char16_t> oldBuf(oldLen + 1), newBuf(newLen + 1);
  napi_get_value_string_utf16(env, oldVal, oldBuf.data(), oldLen + 1, &oldLen);
  napi_get_value_string_utf16(env, newVal, newBuf.data(), newLen + 1, &newLen);

  Arena& ar = g_arena;
  ar.clearCase();
  ar.patch.clear();
  if (!runDiff(ar, oldBuf.data(), oldLen, newBuf.data(), newLen, ar.patch)) {
    napi_throw_error(env, nullptr, "makefun-diff: native search failed");
    return nullptr;
  }
  napi_value result = nullptr;
  napi_create_string_utf16(env, ar.patch.data(), ar.patch.size(), &result);
  return result;
}

napi_value RunFile(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value argv[2];
  if (napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr) != napi_ok) return nullptr;
  if (argc < 2) {
    napi_throw_type_error(env, nullptr, "runFile(inputPath, outputPath)");
    return nullptr;
  }
  std::string inputPath, outputPath;
  if (!getStringArg(env, argv[0], inputPath) || !getStringArg(env, argv[1], outputPath)) {
    napi_throw_type_error(env, nullptr, "runFile(inputPath, outputPath)");
    return nullptr;
  }
  Arena& ar = g_arena;
  const int32_t n = runFileImpl(ar, inputPath.c_str(), outputPath.c_str());
  if (n < 0) {
    napi_throw_error(env, nullptr, "makefun-diff: runFile failed");
    return nullptr;
  }
  napi_value result = nullptr;
  napi_create_int32(env, n, &result);
  return result;
}

}  // namespace

NAPI_MODULE_INIT() {
  napi_property_descriptor desc[] = {
      {"run", nullptr, Run, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"runFile", nullptr, RunFile, nullptr, nullptr, nullptr, napi_default, nullptr},
  };
  napi_define_properties(env, exports, 2, desc);
  return exports;
}
