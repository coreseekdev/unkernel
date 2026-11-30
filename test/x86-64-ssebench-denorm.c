// Denormal/DAZ/FTZ fixture: scalar SSE results and MXCSR flags for
// denormal inputs under all four rounding modes, including DE/DAZ/FTZ,
// sticky/clearing, UE/PE interaction, inf/zero/NaN operands, CVT,
// MIN/MAX, COMISS/UCOMISS/CMPSS. The default sections run with
// DAZ=FTZ=0; explicit sections then exercise DAZ, FTZ and both. The
// checksum canonicalizes only NaN result payloads (the tier's documented
// gap), so the native binary, interpreter and JIT must agree exactly.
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
  uint32_t m = 0x1f80u; // reset DAZ/FTZ as well
  _mm_setcsr((m & ~0x6000u) | ((rc & 3u) << 13));
  _mm_setcsr(_mm_getcsr() & ~0x3fu);
}
static void setmx(uint32_t rc, uint32_t extra) {
  uint32_t m = 0x1f80u | extra;
  _mm_setcsr((m & ~0x6000u) | ((rc & 3u) << 13));
  _mm_setcsr(_mm_getcsr() & ~0x3fu);
}
static uint32_t flags(void) { return _mm_getcsr() & 0x3fu; }

// Fold an f32 result and the flags sampled before the canonicalization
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
static float cmpss_pred(float x, float y, int p) {
  __m128 a = _mm_set_ss(x), b = _mm_set_ss(y);
  switch (p) {
    case 0: return _mm_cvtss_f32(_mm_cmpeq_ss(a, b));
    case 1: return _mm_cvtss_f32(_mm_cmplt_ss(a, b));
    case 2: return _mm_cvtss_f32(_mm_cmple_ss(a, b));
    case 3: return _mm_cvtss_f32(_mm_cmpunord_ss(a, b));
    case 4: return _mm_cvtss_f32(_mm_cmpneq_ss(a, b));
    case 5: return _mm_cvtss_f32(_mm_cmpnlt_ss(a, b));
    case 6: return _mm_cvtss_f32(_mm_cmpnle_ss(a, b));
    default: return _mm_cvtss_f32(_mm_cmpord_ss(a, b));
  }
}

// COMISS is signaling (IE on qNaN), UCOMISS is quiet (IE only on sNaN);
// CMPSS raises IE for sNaN on every predicate and for qNaN on the
// signaling predicates 1,2,5,6. Fold result + MXCSR for both orders.
static float fmin32(float a, float b) { return _mm_cvtss_f32(_mm_min_ss(_mm_set_ss(a), _mm_set_ss(b))); }
static float fmax32(float a, float b) { return _mm_cvtss_f32(_mm_max_ss(_mm_set_ss(a), _mm_set_ss(b))); }
static double fmin64(double a, double b) { return _mm_cvtsd_f64(_mm_min_sd(_mm_set_sd(a), _mm_set_sd(b))); }
static double fmax64(double a, double b) { return _mm_cvtsd_f64(_mm_max_sd(_mm_set_sd(a), _mm_set_sd(b))); }

static void binmx(int op, uint32_t a, uint32_t b, uint32_t rc, uint32_t extra) {
  setmx(rc, extra);
  volatile float x = bf(a), y = bf(b);
  float r;
  switch (op) {
    case 0: r = x + y; break;
    case 1: r = x - y; break;
    case 2: r = x * y; break;
    case 3: r = x / y; break;
    case 4: r = fmin32(x, y); break;
    case 5: r = fmax32(x, y); break;
    default: r = _mm_cvtss_f32(_mm_cmpgt_ss(_mm_set_ss(x), _mm_set_ss(y))); break;
  }
  foldf(r);
}
static void sqrtmx(uint32_t a, uint32_t rc, uint32_t extra) {
  setmx(rc, extra);
  volatile float x = bf(a);
  foldf(__builtin_sqrtf(x));
}
static void commx(uint32_t a, uint32_t b, uint32_t rc, uint32_t extra) {
  setmx(rc, extra);
  volatile float x = bf(a), y = bf(b);
  volatile int c = _mm_comilt_ss(_mm_set_ss(x), _mm_set_ss(y));
  fold(((uint64_t)(uint32_t)c << 8) | flags());
  setmx(rc, extra);
  volatile int u = _mm_ucomilt_ss(_mm_set_ss(x), _mm_set_ss(y));
  fold(((uint64_t)(uint32_t)u << 8) | flags());
}
static void cvtmx(uint32_t a, uint32_t rc, uint32_t extra) {
  setmx(rc, extra);
  volatile float x = bf(a);
  volatile double d = (double)x;
  foldd(d);
  setmx(rc, extra);
  volatile int32_t i = _mm_cvtss_si32(_mm_set_ss(x));
  fold(((uint64_t)(uint32_t)i << 8) | flags());
  setmx(rc, extra);
  volatile int32_t t = _mm_cvttss_si32(_mm_set_ss(x));
  fold(((uint64_t)(uint32_t)t << 8) | flags());
}
static void binmx64(int op, uint64_t a, uint64_t b, uint32_t rc, uint32_t extra) {
  setmx(rc, extra);
  volatile double x = bd(a), y = bd(b);
  double r;
  switch (op) {
    case 0: r = x + y; break;
    case 1: r = x - y; break;
    case 2: r = x * y; break;
    case 3: r = x / y; break;
    case 4: r = fmin64(x, y); break;
    default: r = fmax64(x, y); break;
  }
  foldd(r);
}
static void sqmx64(uint64_t a, uint32_t rc, uint32_t extra) {
  setmx(rc, extra);
  volatile double x = bd(a);
  foldd(__builtin_sqrt(x));
}
static void d2smx(uint64_t a, uint32_t rc, uint32_t extra) {
  setmx(rc, extra);
  volatile double x = bd(a);
  __m128 r = _mm_cvtsd_ss(_mm_setzero_ps(), _mm_set_sd(x));
  foldf(_mm_cvtss_f32(r));
  setmx(rc, extra);
  volatile int32_t i = _mm_cvtsd_si32(_mm_set_sd(x));
  fold(((uint64_t)(uint32_t)i << 8) | flags());
}
static void dazftz(uint32_t rc, uint32_t extra) {
  const uint32_t dn = 1, dnm = 0x007fffff, minn = 0x00800000, one = 0x3f800000;
  const uint32_t half = 0x3f000000, two = 0x40000000, z = 0, inf = 0x7f800000, q = 0x7fc00001;
  binmx(0, dn, one, rc, extra); binmx(0, dn, dn, rc, extra); binmx(0, dnm, one, rc, extra);
  binmx(1, dn, one, rc, extra); binmx(1, dn, dn, rc, extra); binmx(1, dn, z, rc, extra);
  binmx(2, dn, one, rc, extra); binmx(2, dn, two, rc, extra); binmx(2, dn, half, rc, extra);
  binmx(2, minn, half, rc, extra); binmx(2, dn, z, rc, extra); binmx(2, dn, inf, rc, extra);
  binmx(2, dn, q, rc, extra);
  binmx(3, dn, one, rc, extra); binmx(3, dn, two, rc, extra); binmx(3, dn, half, rc, extra);
  binmx(3, minn, half, rc, extra); binmx(3, dn, z, rc, extra); binmx(3, z, dn, rc, extra);
  binmx(3, one, dn, rc, extra);
  sqrtmx(dn, rc, extra); sqrtmx(dnm, rc, extra); sqrtmx(minn, rc, extra);
  binmx(4, dn, one, rc, extra); binmx(4, dn, z, rc, extra); binmx(4, minn, half, rc, extra);
  binmx(5, dn, one, rc, extra); binmx(5, dn, z, rc, extra);
  binmx(6, dn, z, rc, extra); binmx(6, z, dn, rc, extra);
  commx(dn, z, rc, extra);
  cvtmx(dn, rc, extra); cvtmx(dnm, rc, extra);

  const uint64_t d1 = 1, dmax = 0x000fffffffffffffULL, dmin = 0x0010000000000000ULL;
  const uint64_t d1n = 0x3ff0000000000000ULL, dh = 0x3fe0000000000000ULL;
  const uint64_t d2 = 0x4000000000000000ULL, dz = 0, dinf = 0x7ff0000000000000ULL;
  binmx64(0, d1, d1n, rc, extra); binmx64(0, d1, d1, rc, extra); binmx64(0, dmax, d1n, rc, extra);
  binmx64(1, d1, d1n, rc, extra); binmx64(1, d1, d1, rc, extra);
  binmx64(2, d1, d1n, rc, extra); binmx64(2, d1, d2, rc, extra); binmx64(2, d1, dh, rc, extra);
  binmx64(2, dmin, dh, rc, extra); binmx64(2, d1, dz, rc, extra); binmx64(2, d1, dinf, rc, extra);
  binmx64(3, d1, d1n, rc, extra); binmx64(3, d1, d2, rc, extra); binmx64(3, dmin, dh, rc, extra);
  binmx64(3, d1, dz, rc, extra);
  sqmx64(d1, rc, extra); sqmx64(dmax, rc, extra); sqmx64(dmin, rc, extra);
  binmx64(4, d1, d1n, rc, extra); binmx64(4, d1, dz, rc, extra);
  binmx64(5, d1, d1n, rc, extra); binmx64(5, d1, dz, rc, extra);
  d2smx(d1, rc, extra); d2smx(dmax, rc, extra); d2smx(0x3800000000000000ULL, rc, extra);

  // Sticky flags across a following normal op, then clearing.
  setmx(rc, extra);
  volatile float s1 = bf(minn), s2 = bf(half);
  foldf(s1 * s2);
  volatile float s3 = bf(one), s4 = bf(one);
  foldf(s3 + s4);
  _mm_setcsr(_mm_getcsr() & ~0x3fu);
  fold(flags());
}

static void cmpnan(uint32_t rc) {
  static const uint32_t nv[2] = { 0x7fc00001u, 0x7f800001u };
  static const uint64_t nd[2] = { 0x7ff8000000000001ULL, 0x7ff0000000000001ULL };
  for (int k = 0; k < 2; k++) {
    for (int ord = 0; ord < 2; ord++) {
      uint32_t v = ord ? 0x3f800000u : nv[k];
      uint32_t w = ord ? nv[k] : 0x3f800000u;
      for (int p = 0; p < 8; p++) {
        setrc(rc);
        volatile float x = bf(v), y = bf(w);
        uint32_t r = fb(cmpss_pred(x, y, p));
        fold(((uint64_t)r << 8) | flags());
      }
      setrc(rc);
      volatile float x = bf(v), y = bf(w);
      volatile int c = _mm_comilt_ss(_mm_set_ss(x), _mm_set_ss(y));
      fold(((uint64_t)(uint32_t)c << 8) | flags());
      setrc(rc);
      volatile int u = _mm_ucomilt_ss(_mm_set_ss(x), _mm_set_ss(y));
      fold(((uint64_t)(uint32_t)u << 8) | flags());

      uint64_t dv = ord ? 0x3ff0000000000000ULL : nd[k];
      uint64_t dw = ord ? nd[k] : 0x3ff0000000000000ULL;
      setrc(rc);
      volatile double dx = bd(dv), dy = bd(dw);
      volatile int dc = _mm_comilt_sd(_mm_set_sd(dx), _mm_set_sd(dy));
      fold(((uint64_t)(uint32_t)dc << 8) | flags());
      setrc(rc);
      volatile int du = _mm_ucomilt_sd(_mm_set_sd(dx), _mm_set_sd(dy));
      fold(((uint64_t)(uint32_t)du << 8) | flags());
    }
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
        for (int op = 0; op < 7; op++) binop(op, sv[i], sv[j], rc);
    for (unsigned i = 0; i < 16; i++) sqrtop(sv[i], rc);
    cvtops(rc);
    f64ops(rc);
    cmpnan(rc);
    compares(rc);
    sticky(rc);
    dazftz(rc, 0x40);
    dazftz(rc, 0x8000);
    dazftz(rc, 0x8040);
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
