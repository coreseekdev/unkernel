// Scalar-SSE workload and exactness battery for the x86-64 JIT's narrow
// scalar-float helper: ADDSS/SUBSS/MULSS/DIVSS/SQRTSS/MINSS/MAXSS and the
// common CVT forms, under all four MXCSR rounding modes with sticky
// exception flags, NaN/denormal/inf/zero operands, and flag accumulation
// across several operations. The hot loop is a real scalar workload for
// the paired benchmark; the battery runs once and folds every result and
// flag word into stdout and the exit status.
//
// setrc/flags are noinline on purpose: an unrelated pre-existing JIT issue
// (integer loop whose counter is strength-reduced to the MXCSR RC field)
// changes results only for the inlined form. See .agents/x86_64-jit.md.
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <xmmintrin.h>
#include <emmintrin.h>

#define BUF 1024
#ifndef ROUNDS
#define ROUNDS 20000
#endif

static float a[BUF], b[BUF], c[BUF];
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

// +0, -0, 1, -1, +inf, -inf, qNaN, sNaN, two denormals, min normal,
// max finite, +-2, +-0.5, 3.
static const uint32_t sv[18] = {
  0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u,
  0x7f800000u, 0xff800000u, 0x7fc00000u, 0x7f800001u,
  0x00000001u, 0x007fffffu, 0x00800000u, 0x7f7fffffu,
  0xff7fffffu, 0x40000000u, 0xc0000000u, 0x3f000000u,
  0xbf000000u, 0x40400000u,
};

__attribute__((noinline)) static void setrc(uint32_t rc) {
  uint32_t m = _mm_getcsr();
  _mm_setcsr((m & ~0x6000u) | ((rc & 3u) << 13));
  _mm_setcsr(_mm_getcsr() & ~0x3fu); // clear the sticky exception flags
}
__attribute__((noinline)) static uint32_t flags(void) { return _mm_getcsr() & 0x3fu; }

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
    default: r = _mm_cvtss_f32(_mm_max_ss(_mm_set_ss(x), _mm_set_ss(y))); break;
  }
  fold(((uint64_t)fb(r) << 8) | flags());
}

static void sqrtop(uint32_t ab, uint32_t rc) {
  setrc(rc);
  volatile float x = bf(ab);
  float r = __builtin_sqrtf(x);
  fold(((uint64_t)fb(r) << 8) | flags());
}

static void sticky(uint32_t rc) {
  setrc(rc);
  volatile float big = bf(0x7f7fffff), z = bf(0x00000000);
  volatile float tiny = bf(0x00000001), half = bf(0x3f000000);
  volatile float inf = bf(0x7f800000);
  volatile float r1 = big * big;          // OE + PE
  volatile float r2 = z / z;              // IE
  volatile float r3 = bf(0x3f800000) / z; // ZE
  volatile float r4 = tiny * half;        // UE + PE
  volatile float r5 = inf - inf;          // IE
  fold((uint64_t)fb(r1) << 8); fold((uint64_t)fb(r2) << 8);
  fold((uint64_t)fb(r3) << 8); fold((uint64_t)fb(r4) << 8);
  fold((uint64_t)fb(r5) << 8); fold(flags());
}

// The interpreter preserves the destination's upper lanes for scalar ops.
// Load nonzero upper lanes, run the scalar op, and fold all four lanes.
static void upper(uint32_t rc) {
  for (int op = 0; op < 5; op++) {
    setrc(rc);
    volatile float lanes[4] = { 1.5f, 7.0f, 8.0f, 9.0f };
    __m128 v = _mm_loadu_ps((const float *)lanes);
    __m128 s = _mm_set_ss(2.25f);
    switch (op) {
      case 0: v = _mm_add_ss(v, s); break;
      case 1: v = _mm_mul_ss(v, s); break;
      case 2: v = _mm_sqrt_ss(v); break;
      case 3: v = _mm_min_ss(v, s); break;
      default: v = _mm_cvtsi32_ss(v, 5); break;
    }
    volatile float outl[4];
    _mm_storeu_ps((float *)outl, v);
    fold(((uint64_t)fb(outl[0]) << 8) | flags());
    fold(fb(outl[1])); fold(fb(outl[2])); fold(fb(outl[3]));
  }
  // CVTSS2SD keeps the destination's upper f64; CVTSD2SS keeps the upper
  // three f32 lanes.
  {
    setrc(rc);
    volatile double dl[2] = { 8.0, 9.0 };
    __m128d d = _mm_loadu_pd((const double *)dl);
    d = _mm_cvtss_sd(d, _mm_set_ss(3.5f));
    volatile double dout[2];
    _mm_storeu_pd((double *)dout, d);
    fold(db(dout[0]) << 8 | flags());
    fold(db(dout[1]));
  }
  {
    setrc(rc);
    volatile float fl[4] = { 6.0f, 7.0f, 8.0f, 9.0f };
    __m128 f = _mm_loadu_ps((const float *)fl);
    f = _mm_cvtsd_ss(f, _mm_set_sd(1.25));
    volatile float fout[4];
    _mm_storeu_ps((float *)fout, f);
    fold(((uint64_t)fb(fout[0]) << 8) | flags());
    fold(fb(fout[1])); fold(fb(fout[2])); fold(fb(fout[3]));
  }
}

static void cvt(uint32_t rc) {
  static const int32_t iv[8] = { 0, 1, -1, 16777217, 2147483647, -2147483647 - 1, 123456789, -7654321 };
  static const uint32_t fv[10] = {
    0x00000000u, 0x80000000u, 0x3fc00000u, 0xbfc00000u,
    0x4f000000u, 0xcf000000u, 0x7fc00000u, 0x7f800000u,
    0x00000001u, 0x7f7fffffu,
  };
  for (unsigned i = 0; i < 8; i++) {
    setrc(rc);
    volatile int32_t x = iv[i];
    float f = (float)x; // CVTSI2SS r32
    fold(((uint64_t)fb(f) << 8) | flags());
  }
  for (unsigned i = 0; i < 8; i++) {
    setrc(rc);
    volatile int64_t x = (int64_t)iv[i] * 0x100000001LL;
    float f = (float)x; // CVTSI2SS r64
    fold(((uint64_t)fb(f) << 8) | flags());
  }
  for (unsigned i = 0; i < 10; i++) {
    setrc(rc);
    volatile float x = bf(fv[i]);
    int32_t t = (int32_t)x;   // CVTTSS2SI r32
    int64_t t64 = (int64_t)x; // CVTTSS2SI r64
    fold(((uint64_t)(uint32_t)t << 8) | flags());
    fold((uint64_t)t64 | ((uint64_t)flags() << 32));
  }
  for (unsigned i = 0; i < 10; i++) {
    setrc(rc);
    volatile float x = bf(fv[i]);
    int32_t t = _mm_cvtss_si32(_mm_set_ss(x)); // CVTSS2SI r32
    fold(((uint64_t)(uint32_t)t << 8) | flags());
  }
  for (unsigned i = 0; i < 10; i++) {
    setrc(rc);
    volatile float x = bf(fv[i]);
    double d = (double)x; // CVTSS2SD (exact)
    fold(db(d)); fold(flags());
  }
  static const uint64_t dv[8] = {
    0x3ff0000000000000ULL, 0xbff0000000000000ULL,
    0x3ff0000002000000ULL, 0x3ff0000003000000ULL,
    0x7ff0000000000000ULL, 0x7ff8000000000000ULL,
    0x0000000000000001ULL, 0x47efffffe0000000ULL,
  };
  for (unsigned i = 0; i < 8; i++) {
    setrc(rc);
    volatile double d = bd(dv[i]);
    float f = (float)d; // CVTSD2SS (rounded by MXCSR)
    fold(((uint64_t)fb(f) << 8) | flags());
  }
}

int main(void) {
  for (int i = 0; i < BUF; i++) {
    a[i] = (float)(i % 17 + 1) + 0.5f;
    b[i] = (float)(i % 13 + 2) + 0.25f;
  }
  for (int r = 0; r < ROUNDS; r++)
    for (int j = 0; j < BUF; j++) {
      float x = a[j] + b[j];
      x = x * a[j];
      x = x / b[j];
      x = __builtin_sqrtf(x);
      c[j] = x;
    }
  uint64_t s = 0;
  for (int j = 0; j < BUF; j++) s += (uint64_t)(c[j] * 1000.0f);
  fold(s);

  for (uint32_t rc = 0; rc < 4; rc++) {
    for (unsigned i = 0; i < 18; i++)
      for (unsigned j = 0; j < 18; j++)
        for (int op = 0; op < 6; op++) binop(op, sv[i], sv[j], rc);
    for (unsigned i = 0; i < 18; i++) sqrtop(sv[i], rc);
    sticky(rc);
    upper(rc);
    cvt(rc);
  }

  printf("scalar-h=%016llx\n", (unsigned long long)h);
  return (int)(h & 0xff);
}
