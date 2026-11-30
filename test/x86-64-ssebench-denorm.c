// Denormal-operand (DE) fixture: scalar SSE results && MXCSR flags for
// denormal inputs under all four rounding modes, including DE sticky/
// clearing, DAZ=0, UE/PE interaction, inf/zero/NaN operands, CVT,
// MIN/MAX && COMISS/CMPSS. The checksum canonicalizes only NaN result
// payloads (the tier's documented gap), so the native binary, the
// interpreter && the JIT must agree exactly. Run with DAZ=FTZ=0.
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <xmmintrin.h>
#include <emmintrin.h>

static uint64_t h = 0x9e3779b97f4a7c15ULL;
static uint64_t mix(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return x;
}
static void fold(uint64_t v) { h = mix(h ^ v); }
static uint32_t fb(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static uint64_t db(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static float bf(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static double bd(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
static void setrc(uint32_t rc) {
  uint32_t m = _mm_getcsr();
  _mm_setcsr((m & ~0x6000u) | ((rc & 3u) << 13));
  _mm_setcsr(_mm_getcsr() & ~0x3fu);
}
static uint32_t flags(void) { return _mm_getcsr() & 0x3fu; }

// Fold an f32 result && the flags sampled before the canonicalization
// (which uses bit tests only, so it cannot disturb MXCSR).
static void foldf(float r) {
  uint32_t b = fb(r);
  uint32_t f = flags();
  if ((b & 0x7f800000u) == 0x7f800000u && (b & 0x007fffffu) != 0) b = 0x7fc00000u;
  fold(((uint64_t)b << 8) | f);
}
static void foldd(double r) {
  uint64_t b = db(r);
  uint32_t f = flags();
  if ((b & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL && (b & 0x000fffffffffffffULL) != 0)
    b = 0x7ff8000000000000ULL;
  fold((b << 8) | f);
}

static const uint32_t sv[16] = {
  0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u,
  0x7f800000u, 0xff800000u, 0x7fc00001u, 0x7f800001u,
  0x00000001u, 0x007fffffu, 0x00800000u, 0x7f7fffffu,
  0x3f000000u, 0x40000000u, 0xbf000000u, 0x40400000u,
};

static void binop(int op, uint32_t ab, uint32_t bb, uint32_t rc) {
  setrc(rc);
  volatile float x = bf(ab), y = bf(bb);
  float r;
  switch (op) {
    case 0: r = x + y; break;
    case 1: r = x - y; break;
    case 2: r = x * y; break;
    case 3: r = x / y; break;
    case 4: r = _mm_cvtss_f32(_mm_min_ss(_mm_set_ss(x), _mm_set_ss(y))); break;
    case 5: r = _mm_cvtss_f32(_mm_max_ss(_mm_set_ss(x), _mm_set_ss(y))); break;
    default: r = _mm_cvtss_f32(_mm_cmpgt_ss(_mm_set_ss(x), _mm_set_ss(y))); break;
  }
  foldf(r);
}
static void sqrtop(uint32_t ab, uint32_t rc) {
  setrc(rc);
  volatile float x = bf(ab);
  foldf(__builtin_sqrtf(x));
}
static void cvtops(uint32_t rc) {
  static const uint64_t dv[6] = {
    0x0000000000000001ULL, 0x000fffffffffffffULL, 0x0010000000000000ULL,
    0x3ff0000000000000ULL, 0x7ff0000000000000ULL, 0x7ff8000000000001ULL,
  };
  for (unsigned i = 0; i < 16; i++) {
    setrc(rc);
    volatile float x = bf(sv[i]);
    foldd((double)x); // CVTSS2SD
    volatile int32_t t = _mm_cvtss_si32(_mm_set_ss(x));
    fold((uint64_t)(uint32_t)t << 8 | flags()); // CVTSS2SI: PE, no DE
    setrc(rc);
    volatile int32_t q = _mm_cvttss_si32(_mm_set_ss(x));
    fold((uint64_t)(uint32_t)q << 8 | flags());
  }
  for (unsigned i = 0; i < 6; i++) {
    setrc(rc);
    volatile double d = bd(dv[i]);
    foldf((float)d); // CVTSD2SS: DE for denormal f64 source
    volatile int32_t t = _mm_cvtsd_si32(_mm_set_sd(d));
    fold((uint64_t)(uint32_t)t << 8 | flags());
  }
}
static void f64ops(uint32_t rc) {
  static const uint64_t dv[10] = {
    0x0000000000000001ULL, 0x000fffffffffffffULL, 0x0010000000000000ULL,
    0x0000000000000000ULL, 0x8000000000000000ULL, 0x3ff0000000000000ULL,
    0x7ff0000000000000ULL, 0xfff0000000000000ULL,
    0x7ff8000000000001ULL, 0x7ff0000000000001ULL,
  };
  const double one = 1.0;
  for (unsigned i = 0; i < 10; i++) {
    setrc(rc);
    volatile double a = bd(dv[i]), b = one;
    foldd(a + b);
    setrc(rc); foldd(a - b);
    setrc(rc); foldd(a * b);
    setrc(rc); foldd(a / b);
    setrc(rc); foldd(__builtin_sqrt(a));
    setrc(rc); foldd(_mm_cvtsd_f64(_mm_min_sd(_mm_set_sd(a), _mm_set_sd(b))));
    setrc(rc); foldd(_mm_cvtsd_f64(_mm_max_sd(_mm_set_sd(a), _mm_set_sd(b))));
  }
  // Divide-by-zero suppresses DE even with a denormal numerator.
  setrc(rc);
  volatile double dn = bd(1), z = bd(0);
  foldd(dn / z);
}

static void compares(uint32_t rc) {
  setrc(rc);
  volatile float x = bf(0x00000001u), y = bf(0x3f800000u);
  volatile int c = _mm_comilt_ss(_mm_set_ss(x), _mm_set_ss(y));
  fold(((uint64_t)(uint32_t)c << 8) | flags()); // COMISS: DE
  setrc(rc);
  volatile int u = _mm_ucomilt_ss(_mm_set_ss(x), _mm_set_ss(y));
  fold(((uint64_t)(uint32_t)u << 8) | flags()); // UCOMISS: DE
  setrc(rc);
  volatile float cc = _mm_cvtss_f32(_mm_cmpgt_ss(_mm_set_ss(x), _mm_set_ss(y)));
  foldf(cc); // CMPSS with a denormal: DE
}
static void sticky(uint32_t rc) {
  setrc(rc);
  volatile float a = bf(0x00000001u), one = bf(0x3f800000u);
  volatile float r1 = a + one;      // DE + PE
  foldf(r1);
  volatile float b = bf(0x3f800000u), c = bf(0x40000000u);
  volatile float r2 = b + c;        // no new flags; DE stays sticky
  foldf(r2);
  _mm_setcsr(_mm_getcsr() & ~0x3fu); // clear
  fold(flags());
}

int main(void) {
  for (uint32_t rc = 0; rc < 4; rc++) {
    for (unsigned i = 0; i < 16; i++)
      for (unsigned j = 0; j < 16; j++)
        for (int op = 0; op < 6; op++) binop(op, sv[i], sv[j], rc);
    for (unsigned i = 0; i < 16; i++) sqrtop(sv[i], rc);
    cvtops(rc);
    f64ops(rc);
    compares(rc);
    sticky(rc);
    // Underflow with a denormal input: DE + UE + PE (or an exact denormal
    // result with DE only, depending on the rounding mode).
    setrc(rc);
    volatile float t = bf(0x00000001u), half = bf(0x3f000000u);
    foldf(t * half);
    setrc(rc);
    volatile float mn = bf(0x00800000u);
    foldf(mn * half); // denormal result, normal input: no DE
    setrc(rc);
    volatile float d2 = bf(0x007fffffu);
    foldf(d2 * bf(0x40000000u)); // denormal input, normal result: DE only
  }
  printf("denorm-h=%016llx\n", (unsigned long long)h);
  return (int)(h & 0xff);
}
