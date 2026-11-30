// AES-NI + PCLMULQDQ fixture: one encoding per instruction, random blocks.
// Native, interpreter and JIT must agree (the host CPU has AES/PCLMUL).
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <wmmintrin.h>
#include <smmintrin.h>

static uint64_t h = 0x9e3779b97f4a7c15ULL;
static uint64_t mix(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return x;
}
static void fold(uint64_t v) { h = mix(h ^ v); }
static void foldv(__m128i v) {
  uint64_t t[2];
  memcpy(t, &v, 16);
  fold(t[0]);
  fold(t[1]);
}

static uint8_t seed[64] __attribute__((aligned(16)));
static volatile uint8_t vseed[64] __attribute__((aligned(16)));

int main(void) {
  for (int i = 0; i < 64; i++) seed[i] = (uint8_t)(i * 73 + 19);
  memcpy((void *)vseed, seed, 64);
  __m128i a0 = _mm_loadu_si128((const __m128i *)(const void *)(vseed + 0));
  __m128i a1 = _mm_loadu_si128((const __m128i *)(const void *)(vseed + 16));
  __m128i a2 = _mm_loadu_si128((const __m128i *)(const void *)(vseed + 32));
  __m128i a3 = _mm_loadu_si128((const __m128i *)(const void *)(vseed + 48));

  foldv(_mm_aesenc_si128(a0, a1));
  foldv(_mm_aesenc_si128(a2, a3));
  foldv(_mm_aesenclast_si128(a0, a1));
  foldv(_mm_aesdec_si128(a0, a1));
  foldv(_mm_aesdec_si128(a2, a3));
  foldv(_mm_aesdeclast_si128(a0, a1));
  foldv(_mm_aesimc_si128(a0));
  foldv(_mm_aesimc_si128(a3));
  foldv(_mm_aeskeygenassist_si128(a0, 0x01));
  foldv(_mm_aeskeygenassist_si128(a1, 0x1b));
  foldv(_mm_aeskeygenassist_si128(a2, 0x80));
  foldv(_mm_aeskeygenassist_si128(a3, 0xff));
  foldv(_mm_clmulepi64_si128(a0, a1, 0x00));
  foldv(_mm_clmulepi64_si128(a0, a1, 0x01));
  foldv(_mm_clmulepi64_si128(a0, a1, 0x10));
  foldv(_mm_clmulepi64_si128(a0, a1, 0x11));
  foldv(_mm_clmulepi64_si128(a2, a3, 0x00));
  foldv(_mm_clmulepi64_si128(a2, a3, 0x11));

  // Chained AES rounds (exercises repeated encryption rounds/keys).
  __m128i b0 = a1, b1 = a2;
  for (int r = 0; r < 9; r++) {
    b0 = _mm_aesenc_si128(b0, a0);
    b1 = _mm_aesenc_si128(b1, a1);
  }
  foldv(_mm_aesenclast_si128(b0, a2));
  foldv(_mm_aesenclast_si128(b1, a3));

  printf("aes-h=%016llx\n", (unsigned long long)h);
  return (int)(h & 0xff);
}
