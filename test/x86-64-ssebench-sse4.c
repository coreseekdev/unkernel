// Real SSSE3/SSE4.1 integer workload: PHADD/PHSUB/PHADDSW/PHSUBSW,
// PMADDUBSW, PSIGN, PABS, PALIGNR, PBLENDVB/PBLENDW, PTEST, PMOVSX/ZX,
// PMULLD/PMULDQ, PCMPEQQ/PCMPGTQ and PACKUSDW. Memory and register forms
// are mixed; the checksum is deterministic so the native binary, the
// interpreter and the JIT must agree.
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <tmmintrin.h>
#include <smmintrin.h>

#define BUF 64
#ifndef ROUNDS
#define ROUNDS 2000
#endif

static uint64_t h = 0x9e3779b97f4a7c15ULL;
static uint64_t mix(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return x;
}
static void fold(uint64_t v) { h = mix(h ^ v); }
static void foldv(__m128i v) {
  volatile uint64_t t[2];
  _mm_storeu_si128((__m128i *)(void *)t, v);
  fold(t[0]);
  fold(t[1]);
}
static void foldi(int v) { fold((uint64_t)(uint32_t)v); }

static uint8_t a[BUF], b[BUF], m[BUF];
static __m128i adata[4] __attribute__((aligned(16)));

static void edge(void) {
  __m128i a = _mm_set_epi16((short)0x7fff, (short)0x7fff, (short)0x8000,
                            (short)0x8000, 1, -1, (short)0x7fff, (short)0x8000);
  __m128i b = _mm_set_epi16((short)0x7fff, 1, -1, (short)0x8000,
                            0, 1, -1, (short)0x7fff);
  foldv(_mm_hadd_epi16(a, b));
  foldv(_mm_hadds_epi16(a, b));
  foldv(_mm_hsubs_epi16(a, b));
  foldv(_mm_hadd_epi32(a, b));
  foldv(_mm_hsub_epi32(a, b));

  __m128i au = _mm_set1_epi8((char)0xff);
  __m128i bs = _mm_set1_epi8(0x7f);
  foldv(_mm_maddubs_epi16(au, bs));
  __m128i zn = _mm_set1_epi8(0);
  foldv(_mm_maddubs_epi16(zn, au));

  foldv(_mm_abs_epi8(_mm_set1_epi8((char)0x80)));
  foldv(_mm_abs_epi16(_mm_set1_epi16((short)0x8000)));
  foldv(_mm_abs_epi32(_mm_set1_epi32((int)0x80000000)));
  __m128i sg = _mm_set_epi8(0, -1, 1, 0, -1, 1, 0, -1, 1, 0, -1, 1, 0, -1, 1, -1);
  foldv(_mm_sign_epi8(au, sg));
  foldv(_mm_sign_epi16(_mm_set1_epi16(7), a));
  foldv(_mm_sign_epi32(_mm_set1_epi32(7), _mm_set1_epi32(-1)));

  __m128i m1 = _mm_set1_epi32(0x40000000);
  foldv(_mm_mullo_epi32(m1, m1));
  __m128i ql = _mm_set_epi32((int)0x80000000, 0x7fffffff,
                             (int)0x80000000, 0x7fffffff);
  foldv(_mm_mul_epi32(ql, ql));
  foldv(_mm_cmpeq_epi64(ql, ql));
  foldv(_mm_cmpgt_epi64(ql, _mm_set1_epi64x(0)));

  __m128i p = _mm_set_epi32(0x7fffffff, (int)0x80000000, -1, 0x10000);
  __m128i q = _mm_set_epi32(0xffff, 0, 1, -0x10000);
  foldv(_mm_packus_epi32(p, q));

  foldv(_mm_alignr_epi8(a, b, 0));
  foldv(_mm_alignr_epi8(a, b, 5));
  foldv(_mm_alignr_epi8(a, b, 10));
  foldv(_mm_alignr_epi8(a, b, 15));
  foldv(_mm_alignr_epi8(a, b, 20));
  foldv(_mm_alignr_epi8(a, b, 25));
  foldv(_mm_alignr_epi8(a, b, 31));
  foldv(_mm_blend_epi16(a, b, 0x00));
  foldv(_mm_blend_epi16(a, b, 0xff));
  foldv(_mm_blendv_epi8(a, b, _mm_set1_epi8((char)0x80)));
  foldv(_mm_blendv_epi8(a, b, _mm_set1_epi8(0)));

  foldi(_mm_testz_si128(_mm_setzero_si128(), _mm_setzero_si128()));
  foldi(_mm_testc_si128(_mm_setzero_si128(), _mm_setzero_si128()));
  foldi(_mm_testz_si128(_mm_set1_epi8(-1), _mm_set1_epi8(0)));
  foldi(_mm_testc_si128(_mm_set1_epi8(-1), _mm_set1_epi8(-1)));

  // PMULHRSW rounding edges, integer min/max, PHMINPOSUW, blends.
  foldv(_mm_mulhrs_epi16(a, b));
  foldv(_mm_mulhrs_epi16(_mm_set1_epi16((short)0x8000), _mm_set1_epi16((short)0x8000)));
  foldv(_mm_mulhrs_epi16(_mm_set1_epi16((short)0x7fff), _mm_set1_epi16((short)0x7fff)));
  foldv(_mm_min_epi8(a, b));
  foldv(_mm_max_epi8(a, b));
  foldv(_mm_min_epi32(a, b));
  foldv(_mm_max_epi32(a, b));
  foldv(_mm_min_epu16(a, b));
  foldv(_mm_max_epu16(a, b));
  foldv(_mm_min_epu32(a, b));
  foldv(_mm_max_epu32(a, b));
  foldv(_mm_minpos_epu16(a));
  foldv(_mm_minpos_epu16(_mm_set_epi16(1, 2, 3, 4, 5, 6, 7, 7)));
  {
    __m128i vm = _mm_loadu_si128((const __m128i *)(const void *)m);
    foldv(_mm_castps_si128(_mm_blendv_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b),
                                         _mm_castsi128_ps(vm))));
    foldv(_mm_castpd_si128(_mm_blendv_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b),
                                         _mm_castsi128_pd(vm))));
  }
  foldv(_mm_blend_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b), 0x0));
  foldv(_mm_blend_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b), 0x5));
  foldv(_mm_blend_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b), 0xa));
  foldv(_mm_blend_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b), 0xf));
  foldv(_mm_blend_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b), 0x1));
  foldv(_mm_blend_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b), 0x2));
  foldv(_mm_blend_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b), 0x3));

  // SSE3 horizontal add/sub and SSE4.1 packed rounding/dot product on
  // controlled normal floats (the tier's packed float path is exact RNE for
  // these; NaN/denormal packed exactness is a documented deviation).
  {
    volatile float pfa[4] = { 1.5f, -2.25f, 3.75f, 0.5f };
    volatile float pfb[4] = { -1.25f, 4.5f, 2.0f, -0.75f };
    __m128 fa = _mm_loadu_ps((const float *)(const void *)pfa);
    __m128 fb = _mm_loadu_ps((const float *)(const void *)pfb);
    foldv(_mm_castps_si128(_mm_hadd_ps(fa, fb)));
    foldv(_mm_castps_si128(_mm_hsub_ps(fa, fb)));
    foldv(_mm_castps_si128(_mm_round_ps(fa, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    foldv(_mm_castps_si128(_mm_round_ps(fa, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC)));
    foldv(_mm_castps_si128(_mm_round_ps(fa, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC)));
    foldv(_mm_castps_si128(_mm_round_ps(fa, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC)));
    foldv(_mm_castps_si128(_mm_dp_ps(fa, fb, 0xff)));
    foldv(_mm_castps_si128(_mm_dp_ps(fa, fb, 0x7f)));
    foldv(_mm_castps_si128(_mm_dp_ps(fa, fb, 0x2a)));
    volatile double pda[2] = { 1.5, -2.25 };
    volatile double pdb[2] = { -1.25, 4.5 };
    __m128d da = _mm_loadu_pd((const double *)(const void *)pda);
    __m128d db = _mm_loadu_pd((const double *)(const void *)pdb);
    foldv(_mm_castpd_si128(_mm_hadd_pd(da, db)));
    foldv(_mm_castpd_si128(_mm_hsub_pd(da, db)));
    foldv(_mm_castpd_si128(_mm_round_pd(da, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    foldv(_mm_castpd_si128(_mm_round_pd(da, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC)));
    foldv(_mm_castpd_si128(_mm_dp_pd(da, db, 0x33)));
    foldv(_mm_castpd_si128(_mm_dp_pd(da, db, 0xff)));
  }
}

static void setmx(uint32_t rc, uint32_t extra) {
  uint32_t m = 0x1f80u | extra;
  _mm_setcsr((m & ~0x6000u) | ((rc & 3u) << 13));
  _mm_setcsr(_mm_getcsr() & ~0x3fu);
}
static void foldd(double d) { uint64_t u; memcpy(&u, &d, 8); fold(u); }

static void rndd(uint64_t x, unsigned imm) {
  volatile double v; memcpy((void *)&v, &x, 8);
  volatile double dest[2] = { 2.0, 3.0 };
  double out[2];
#define D(n) case n: asm volatile("movupd %1,%%xmm0\n\troundsd $" #n ", %2, %%xmm0\n\tmovupd %%xmm0,%0" : "=m"(out) : "m"(dest), "m"(v) : "xmm0","memory"); break;
  switch (imm) {
    D(0) D(1) D(2) D(3) D(4) D(5) D(6) D(7)
    D(8) D(9) D(10) D(11) D(12) D(13) D(14) D(15)
    default: out[0] = v; out[1] = dest[1]; break;
  }
#undef D
  foldd(out[0]); foldd(out[1]); fold(_mm_getcsr() & 0x3f);
}

static void rndd_all(void) {
  static const uint64_t vals[] = {
    0x4004000000000000ULL, 0xc004000000000000ULL, 0x400c000000000000ULL,
    0xc00c000000000000ULL, 0x3ff8000000000000ULL, 0xbff8000000000000ULL,
    0x3fe0000000000000ULL, 0xbfe0000000000000ULL, 0x4330000000000001ULL,
    0x0000000000000000ULL, 0x8000000000000000ULL, 0x7ff0000000000000ULL,
    0xfff0000000000000ULL, 0x0000000000000001ULL, 0x8000000000000001ULL,
    0x7ff8000000000001ULL, 0x7ff0000000000001ULL,
  };
  for (uint32_t rc = 0; rc < 4; rc++) {
    for (unsigned imm = 0; imm < 16; imm++) {
      setmx(rc, 0);
      for (unsigned vi = 0; vi < sizeof(vals) / sizeof(vals[0]); vi++) rndd(vals[vi], imm);
    }
    setmx(rc, 0x40);
    for (unsigned vi = 0; vi < sizeof(vals) / sizeof(vals[0]); vi++) rndd(vals[vi], 4);
    setmx(rc, 0x8040);
    for (unsigned vi = 0; vi < sizeof(vals) / sizeof(vals[0]); vi++) rndd(vals[vi], 12);
  }
}

int main(void) {
  for (int i = 0; i < BUF; i++) {
    a[i] = (uint8_t)(i * 37 + 11);
    b[i] = (uint8_t)(i * 53 + 7);
    m[i] = (uint8_t)((i & 3) == 0 ? 0x80 : (i & 3) == 1 ? 0x00 : 0xff);
  }
  memcpy(adata, a, BUF);
  edge();
  rndd_all();
  volatile uint32_t rounds = ROUNDS;
  for (uint32_t r = 0; r < rounds; r++) {
    for (int j = 0; j < BUF; j += 16) {
      __m128i va = _mm_loadu_si128((const __m128i *)(a + j));
      __m128i vb = _mm_loadu_si128((const __m128i *)(b + j));
      __m128i vm = _mm_loadu_si128((const __m128i *)(m + j));

      foldv(_mm_hadd_epi16(va, vb));
      foldv(_mm_hadd_epi32(va, vb));
      foldv(_mm_hadds_epi16(va, vb));
      foldv(_mm_hsub_epi16(va, vb));
      foldv(_mm_hsub_epi32(va, vb));
      foldv(_mm_hsubs_epi16(va, vb));
      foldv(_mm_maddubs_epi16(va, vb));
      foldv(_mm_sign_epi8(va, vb));
      foldv(_mm_sign_epi16(va, vb));
      foldv(_mm_sign_epi32(va, vb));
      foldv(_mm_abs_epi8(va));
      foldv(_mm_abs_epi16(va));
      foldv(_mm_abs_epi32(va));
      foldv(_mm_alignr_epi8(va, vb, 5));
      foldv(_mm_alignr_epi8(va, vb, 19));
      foldv(_mm_blendv_epi8(va, vb, vm));
      foldv(_mm_blend_epi16(va, vb, 0x5a));
      foldi(_mm_extract_epi8(va, 0));
      foldi(_mm_extract_epi8(va, 15));
      foldi(_mm_extract_epi16(va, 3));
      foldi(_mm_extract_epi32(va, 2));
      fold((uint64_t)_mm_extract_epi64(va, 1));
      foldi(_mm_extract_ps(_mm_castsi128_ps(va), 1));
      foldv(_mm_insert_epi8(va, 0x5a, 0));
      foldv(_mm_insert_epi8(va, 0x5a, 15));
      foldv(_mm_insert_epi32(va, 0x12345678, 2));
      foldv(_mm_insert_epi64(va, 0x0123456789abcdefLL, 1));
      foldv(_mm_castps_si128(_mm_insert_ps(_mm_castsi128_ps(va), _mm_castsi128_ps(vb), 0x20)));
      foldv(_mm_castps_si128(_mm_insert_ps(_mm_castsi128_ps(va), _mm_castsi128_ps(vb), 0x51)));
      foldv(_mm_mpsadbw_epu8(va, vb, 0x00));
      foldv(_mm_mpsadbw_epu8(va, vb, 0x05));
      foldv(_mm_mpsadbw_epu8(va, vb, 0x1f));
      foldv(_mm_mulhrs_epi16(va, vb));
      foldv(_mm_min_epi8(va, vb));
      foldv(_mm_max_epi8(va, vb));
      foldv(_mm_min_epi32(va, vb));
      foldv(_mm_max_epi32(va, vb));
      foldv(_mm_min_epu16(va, vb));
      foldv(_mm_max_epu16(va, vb));
      foldv(_mm_min_epu32(va, vb));
      foldv(_mm_max_epu32(va, vb));
      foldv(_mm_minpos_epu16(va));
      foldv(_mm_castps_si128(_mm_blendv_ps(_mm_castsi128_ps(va), _mm_castsi128_ps(vb),
                                           _mm_castsi128_ps(vm))));
      foldv(_mm_castpd_si128(_mm_blendv_pd(_mm_castsi128_pd(va), _mm_castsi128_pd(vb),
                                           _mm_castsi128_pd(vm))));
      foldv(_mm_blend_ps(_mm_castsi128_ps(va), _mm_castsi128_ps(vb), 0x5));
      foldv(_mm_blend_ps(_mm_castsi128_ps(va), _mm_castsi128_ps(vb), 0xa));
      foldv(_mm_blend_pd(_mm_castsi128_pd(va), _mm_castsi128_pd(vb), 0x2));
      if (j == 0) foldv(_mm_stream_load_si128(&adata[j / 16]));
      foldi(_mm_testz_si128(va, vb));
      foldi(_mm_testc_si128(va, vb));

      // PMOVSX/ZX register and memory forms.
      foldv(_mm_cvtepi8_epi16(va));
      foldv(_mm_cvtepi8_epi32(va));
      foldv(_mm_cvtepi8_epi64(va));
      foldv(_mm_cvtepi16_epi32(va));
      foldv(_mm_cvtepi16_epi64(va));
      foldv(_mm_cvtepi32_epi64(va));
      foldv(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(a + j))));
      foldv(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(*(const int32_t *)(a + j))));
      foldv(_mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(b + j))));
      foldv(_mm_cvtepu32_epi64(_mm_loadl_epi64((const __m128i *)(a + j))));
      foldv(_mm_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(a + j))));
      foldv(_mm_cvtepu16_epi64(_mm_loadl_epi64((const __m128i *)(b + j))));

      foldv(_mm_mullo_epi32(va, vb));
      foldv(_mm_mul_epi32(va, vb));
      foldv(_mm_cmpeq_epi64(va, vb));
      foldv(_mm_cmpgt_epi64(va, vb));
      foldv(_mm_packus_epi32(va, vb));
      foldv(_mm_shuffle_epi8(va, vb));
    }
  }
  printf("sse4-h=%016llx\n", (unsigned long long)h);
  return (int)(h & 0xff);
}
