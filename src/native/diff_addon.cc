// Native implementation of the diff pipeline (N-API, node_api.h).
// Works on UTF-16 code units, exactly matching the JS strings' semantics.
// The JS wrapper (solve.js) falls back to the pure-JS pipeline when this
// module cannot be loaded.

#define NAPI_VERSION 8
#include <node_api.h>

#include <immintrin.h>
#include <nmmintrin.h>

#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

namespace {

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

struct Line {
  uint32_t start;
  uint32_t len;
  bool bare;
};

// Split a text into lines: cut after every U+000A; the last segment is a
// line only when the text does not end with U+000A (and is non-empty).
// The segment's length excludes the U+000A. Newline search is SSE2
// (8 units per compare).
std::vector<Line> splitLines(const char16_t* s, size_t n) {
  std::vector<Line> lines;
  lines.reserve(n / 32 + 1);
  const __m128i nl = _mm_set1_epi16(0x000A);
  size_t start = 0;
  while (start < n) {
    size_t p = start;
    // Vector scan for the next U+000A.
    while (p + 8 <= n) {
      __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + p));
      __m128i eq = _mm_cmpeq_epi16(v, nl);
      const int mask = _mm_movemask_epi8(eq);
      if (mask != 0) {
        p += static_cast<size_t>(__builtin_ctz(static_cast<unsigned>(mask))) / 2;
        break;
      }
      p += 8;
    }
    while (p < n && s[p] != u'\n') p++;
    if (p < n) {
      lines.push_back(Line{static_cast<uint32_t>(start), static_cast<uint32_t>(p - start), false});
      start = p + 1;
    } else {
      lines.push_back(Line{static_cast<uint32_t>(start), static_cast<uint32_t>(n - start), true});
      start = n;
    }
  }
  return lines;
}

struct Interned {
  std::vector<int32_t> oldIds;
  std::vector<int32_t> newIds;
  std::vector<Line> oldLines;
  std::vector<Line> newLines;
  int32_t distinct = 0;
};

// Intern both texts' lines into dense ids shared by old and new. A line's
// identity is (content, bare). Verification is exact (length + bare +
// memcmp), so the hash is only a distributor.
Interned internLines(const char16_t* oldText, size_t oldLen, const char16_t* newText, size_t newLen) {
  Interned r;
  r.oldLines = splitLines(oldText, oldLen);
  r.newLines = splitLines(newText, newLen);
  const size_t oldN = r.oldLines.size();
  const size_t newN = r.newLines.size();
  r.oldIds.assign(oldN, -1);
  r.newIds.assign(newN, -1);
  const size_t total = oldN + newN;
  const uint32_t cap = nextPow2(static_cast<uint32_t>(total * 2 > 1024 ? total * 2 : 1024));
  const uint32_t mask = cap - 1;
  std::vector<int32_t> tab(cap, -1);
  // Per id: first occurrence, packed in one entry so verification is a
  // single lookup (text 0=old, 1=new; line index; bare flag).
  struct IdInfo {
    int32_t idx;
    uint8_t text;
    uint8_t bare;
    uint16_t pad;
  };
  std::vector<IdInfo> idInfo;
  idInfo.reserve(total);
  int32_t size = 0;

  auto internOne = [&](const char16_t* text, const std::vector<Line>& lines, int32_t* ids, uint8_t textId) {
    for (size_t i = 0; i < lines.size(); i++) {
      const Line& ln = lines[i];
      uint64_t h = hashLine(text + ln.start, ln.len, ln.bare) & mask;
      while (true) {
        const int32_t e = tab[h];
        if (e < 0) {
          tab[h] = size;
          idInfo.push_back(IdInfo{static_cast<int32_t>(i), textId, ln.bare ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0), 0});
          ids[i] = size;
          size++;
          break;
        }
        const IdInfo& info = idInfo[e];
        const char16_t* fpText = info.text == 0 ? oldText : newText;
        const std::vector<Line>& fpLines = info.text == 0 ? r.oldLines : r.newLines;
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

  internOne(oldText, r.oldLines, r.oldIds.data(), 0);
  internOne(newText, r.newLines, r.newIds.data(), 1);
  r.distinct = size;
  return r;
}

struct Anchors {
  std::vector<int32_t> xs;
  std::vector<int32_t> ys;
};

// Anchors of oldIds[a0..a1) against newIds[b0..b1): the lexicographically
// smallest maximum-length increasing subsequence of lines unique in both,
// kept only where they form a run of >= 2 consecutive anchors in both.
Anchors solidAnchors(const int32_t* oldIds, const int32_t* newIds, int32_t a0, int32_t a1,
                     int32_t b0, int32_t b1, int32_t distinct) {
  Anchors out;
  const int32_t n = a1 - a0;
  const int32_t m = b1 - b0;
  if (n == 0 || m == 0 || distinct == 0) return out;

  std::vector<int32_t> cntA(distinct, 0), cntB(distinct, 0), posB(distinct, -1);
  for (int32_t i = 0; i < n; i++) cntA[oldIds[a0 + i]]++;
  for (int32_t j = 0; j < m; j++) {
    const int32_t id = newIds[b0 + j];
    cntB[id]++;
    if (cntB[id] == 1) posB[id] = j;
  }
  const int32_t maxPairs = n < m ? n : m;
  std::vector<int32_t> px(maxPairs), py(maxPairs);
  int32_t np = 0;
  for (int32_t x = 0; x < n; x++) {
    const int32_t id = oldIds[a0 + x];
    if (cntA[id] == 1 && cntB[id] == 1) {
      px[np] = x;
      py[np] = posB[id];
      np++;
    }
  }
  if (np == 0) return out;

  // lenFrom[i]: longest increasing run starting at pair i. Fenwick
  // prefix-max over reversed y: idx(y) = m - y.
  std::vector<int32_t> bit(m + 2, 0);
  std::vector<int32_t> lenFrom(np, 0);
  int32_t maxLen = 0;
  for (int32_t i = np - 1; i >= 0; i--) {
    const int32_t idx = m - py[i];
    int32_t best = 0;
    int32_t q = idx - 1;
    while (q > 0) {
      if (bit[q] > best) best = bit[q];
      q -= q & -q;
    }
    const int32_t L = best + 1;
    lenFrom[i] = L;
    if (L > maxLen) maxLen = L;
    int32_t u = idx;
    while (u <= m + 1) {
      if (L > bit[u]) bit[u] = L;
      u += u & -u;
    }
  }

  std::vector<int32_t> lx(maxLen), ly(maxLen);
  int32_t prevY = -1;
  int32_t remaining = maxLen;
  int32_t nl = 0;
  for (int32_t i = 0; i < np && remaining > 0; i++) {
    if (py[i] > prevY && lenFrom[i] == remaining) {
      lx[nl] = px[i];
      ly[nl] = py[i];
      nl++;
      prevY = py[i];
      remaining--;
    }
  }

  out.xs.reserve(nl);
  out.ys.reserve(nl);
  for (int32_t i = 0; i < nl; i++) {
    const bool solid =
        (i > 0 && lx[i - 1] == lx[i] - 1 && ly[i - 1] == ly[i] - 1) ||
        (i + 1 < nl && lx[i + 1] == lx[i] + 1 && ly[i + 1] == ly[i] + 1);
    if (solid) {
      out.xs.push_back(a0 + lx[i]);
      out.ys.push_back(b0 + ly[i]);
    }
  }
  return out;
}

// ---- Myers kernel ----

struct Run {
  int32_t kind;  // 0 keep, 1 delete, 2 insert
  int32_t count;
};

inline void pushRun(std::vector<Run>& runs, int32_t kind, int32_t count) {
  if (count <= 0) return;
  if (!runs.empty() && runs.back().kind == kind) runs.back().count += count;
  else runs.push_back(Run{kind, count});
}

// Reusable trace buffer (row d at offset d*d, length 2d+1).
thread_local std::vector<int32_t> g_trace;

inline void ensureTrace(size_t need) {
  if (need <= g_trace.size()) return;
  size_t cap = g_trace.size() ? g_trace.size() : 65536;
  while (cap < need) cap <<= 1;
  g_trace.resize(cap);
}

// Append the runs of oldIds[a0..a1) into newIds[b0..b1). Returns false on an
// internal failure (the caller falls back to the JS pipeline).
bool appendSegmentRuns(const int32_t* oldIds, const int32_t* newIds, int32_t a0, int32_t a1,
                       int32_t b0, int32_t b1, std::vector<Run>& runs) {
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

  int32_t D = -1;
  const int32_t v0 = snake(0, 0);
  ensureTrace(1);
  g_trace[0] = v0;
  if (v0 == N && v0 == M) D = 0;
  for (int32_t d = 1; D < 0 && d <= N + M; d++) {
    const size_t prevOff = static_cast<size_t>(d - 1) * static_cast<size_t>(d - 1);
    const size_t curOff = static_cast<size_t>(d) * static_cast<size_t>(d);
    ensureTrace(curOff + 2 * d + 1);
    bool done = false;
    for (int32_t k = -d, ki = 0; k <= d; k += 2, ki++) {
      const int32_t delV = (k - 1 >= -(d - 1) && k - 1 <= d - 1)
          ? g_trace[prevOff + static_cast<size_t>((k - 1 + (d - 1)) >> 1)]
          : -1;
      const int32_t insV = (k + 1 >= -(d - 1) && k + 1 <= d - 1)
          ? g_trace[prevOff + static_cast<size_t>((k + 1 + (d - 1)) >> 1)]
          : -1;
      const bool canDel = delV >= 0 && delV < N;
      const bool canIns = insV >= 0 && insV - k <= M;
      if (!canDel && !canIns) {
        g_trace[curOff + ki] = -1;
        continue;
      }
      const int32_t delX = canDel ? delV + 1 : -1;
      const int32_t insX = canIns ? insV : -1;
      const int32_t x0 = (canDel && (!canIns || delX >= insX)) ? delX : insX;
      const int32_t x = snake(x0, x0 - k);
      g_trace[curOff + ki] = x;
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
      return g_trace[prevOff + static_cast<size_t>((kk + (d - 1)) >> 1)];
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

int32_t countLines(const char16_t* s, size_t n) {
  if (n == 0) return 0;
  int32_t cnt = 0;
  for (size_t i = 0; i < n; i++) {
    if (s[i] == u'\n') cnt++;
  }
  return s[n - 1] == u'\n' ? cnt : cnt + 1;
}

// Returns false on an internal failure (caller falls back to JS).
bool runDiff(const char16_t* oldText, size_t oldLen, const char16_t* newText, size_t newLen,
             std::u16string& out) {
  if (oldLen == newLen && (oldLen == 0 || std::memcmp(oldText, newText, oldLen * sizeof(char16_t)) == 0)) {
    const int32_t n = countLines(oldText, oldLen);
    appendAscii(out, "makefun-diff/1 old=");
    appendInt(out, n);
    appendAscii(out, " new=");
    appendInt(out, n);
    appendAscii(out, " hunks=0 deleted=0 inserted=0\n");
    return true;
  }

  Interned in = internLines(oldText, oldLen, newText, newLen);
  const int32_t n = static_cast<int32_t>(in.oldIds.size());
  const int32_t m = static_cast<int32_t>(in.newIds.size());
  const bool oldBare = !in.oldLines.empty() && in.oldLines.back().bare;
  const bool newBare = !in.newLines.empty() && in.newLines.back().bare;

  int32_t prefix = 0;
  while (prefix < n && prefix < m && in.oldIds[prefix] == in.newIds[prefix]) prefix++;
  int32_t suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix &&
         in.oldIds[n - 1 - suffix] == in.newIds[m - 1 - suffix])
    suffix++;

  const int32_t a1 = n - suffix;
  const int32_t b1 = m - suffix;
  Anchors anchors = solidAnchors(in.oldIds.data(), in.newIds.data(), prefix, a1, prefix, b1, in.distinct);

  std::vector<Run> runs;
  {
    if (prefix > 0) runs.push_back(Run{0, prefix});
    int32_t pa = prefix, pb = prefix;
    for (size_t i = 0; i < anchors.xs.size(); i++) {
      const int32_t x = anchors.xs[i];
      const int32_t y = anchors.ys[i];
      if (!appendSegmentRuns(in.oldIds.data(), in.newIds.data(), pa, x, pb, y, runs)) return false;
      if (!runs.empty() && runs.back().kind == 0) runs.back().count += 1;
      else runs.push_back(Run{0, 1});
      pa = x + 1;
      pb = y + 1;
    }
    if (!appendSegmentRuns(in.oldIds.data(), in.newIds.data(), pa, a1, pb, b1, runs)) return false;
    if (suffix > 0) {
      if (!runs.empty() && runs.back().kind == 0) runs.back().count += suffix;
      else runs.push_back(Run{0, suffix});
    }
  }

  int32_t anchorD = 0;
  for (const Run& r : runs) {
    if (r.kind != 0) anchorD += r.count;
  }
  if (anchorD <= 700) {
    std::vector<Run> exact;
    if (prefix > 0) exact.push_back(Run{0, prefix});
    if (!appendSegmentRuns(in.oldIds.data(), in.newIds.data(), prefix, a1, prefix, b1, exact)) return false;
    if (suffix > 0) {
      if (!exact.empty() && exact.back().kind == 0) exact.back().count += suffix;
      else exact.push_back(Run{0, suffix});
    }
    buildPatch(oldText, in.oldLines, oldBare, n, newText, in.newLines, newBare, m, exact, out);
    return true;
  }

  buildPatch(oldText, in.oldLines, oldBare, n, newText, in.newLines, newBare, m, runs, out);
  return true;
}

// ---- N-API binding ----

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

  std::u16string out;
  out.reserve(oldLen + newLen + 1024);
  if (!runDiff(oldBuf.data(), oldLen, newBuf.data(), newLen, out)) {
    napi_throw_error(env, nullptr, "makefun-diff: native search failed");
    return nullptr;
  }
  napi_value result = nullptr;
  napi_create_string_utf16(env, out.data(), out.size(), &result);
  return result;
}

}  // namespace

NAPI_MODULE_INIT() {
  napi_property_descriptor desc = {"run", nullptr, Run, nullptr, nullptr, nullptr, napi_default,
                                   nullptr};
  napi_define_properties(env, exports, 1, &desc);
  return exports;
}
