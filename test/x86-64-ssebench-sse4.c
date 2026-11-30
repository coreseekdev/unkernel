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
}

int main(void) {
  for (int i = 0; i < BUF; i++) {
    a[i] = (uint8_t)(i * 37 + 11);
    b[i] = (uint8_t)(i * 53 + 7);
    m[i] = (uint8_t)((i & 3) == 0 ? 0x80 : (i & 3) == 1 ? 0x00 : 0xff);
  }
  edge();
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
