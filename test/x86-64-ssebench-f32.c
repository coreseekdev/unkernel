#include <immintrin.h>
#include <stdint.h>

#ifndef ROUNDS
#define ROUNDS 10000
#endif
#define BUF 4096
static float fa[BUF] __attribute__((aligned(64)));
static float fb[BUF] __attribute__((aligned(64)));
static float fc[BUF] __attribute__((aligned(64)));
static uint32_t special_a[4] = {0x7fc00000u, 0x7f800000u, 0x00000001u, 0x7f7fffffu};
static uint32_t special_b[4] = {0x3f800000u, 0xbf800000u, 0x00000002u, 0x7f7fffffu};

static inline __m128 ld(const void *p) {
  __m128 v;
  __asm__ volatile("movdqu (%1), %0" : "=x"(v) : "r"(p) : "memory");
  return v;
}
static inline void st(void *p, __m128 v) {
  __asm__ volatile("movdqu %0, (%1)" :: "x"(v), "r"(p) : "memory");
}

__attribute__((noinline)) static uint64_t k_fadd(void) {
  __m128 acc = _mm_setzero_ps();
  for (int r = 0; r < ROUNDS; r++) {
    for (int j = 0; j < BUF; j += 4) {
      __m128 x = ld(fa + j), y = ld(fb + j);
      __m128 s = _mm_add_ps(x, y);
      st(fc + j, s);
      acc = _mm_add_ps(acc, s);
    }
  }
  st(fc, acc);
  return ((const uint64_t *)fc)[0];
}
__attribute__((noinline)) static uint64_t k_fmul(void) {
  __m128 acc = _mm_setzero_ps();
  for (int r = 0; r < ROUNDS; r++) {
    for (int j = 0; j < BUF; j += 4) {
      __m128 x = ld(fa + j), y = ld(fb + j);
      __m128 s = _mm_mul_ps(x, y);
      st(fc + j, s);
      acc = _mm_mul_ps(acc, s);
    }
  }
  st(fc, acc);
  return ((const uint64_t *)fc)[0];
}
__attribute__((noinline)) static uint64_t k_fdiv(void) {
  __m128 acc = _mm_setzero_ps();
  for (int r = 0; r < ROUNDS; r++) {
    for (int j = 0; j < BUF; j += 4) {
      __m128 x = ld(fa + j), y = ld(fb + j);
      __m128 s = _mm_div_ps(x, y);
      st(fc + j, s);
      acc = _mm_add_ps(acc, s);
    }
  }
  st(fc, acc);
  return ((const uint64_t *)fc)[0];
}
__attribute__((noinline)) static uint64_t k_fsqrt(void) {
  __m128 acc = _mm_setzero_ps();
  for (int r = 0; r < ROUNDS; r++) {
    for (int j = 0; j < BUF; j += 4) {
      __m128 x = ld(fa + j);
      __m128 s = _mm_sqrt_ps(_mm_and_ps(x, _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff))));
      st(fc + j, s);
      acc = _mm_add_ps(acc, s);
    }
  }
  st(fc, acc);
  return ((const uint64_t *)fc)[0];
}
__attribute__((noinline)) static uint64_t k_fdot(void) {
  __m128 acc = _mm_setzero_ps();
  for (int r = 0; r < ROUNDS; r++) {
    for (int j = 0; j < BUF; j += 4) {
      __m128 x = ld(fa + j), y = ld(fb + j);
      __m128 m = _mm_mul_ps(x, y);
      m = _mm_add_ps(m, _mm_shuffle_ps(m, m, 0x4e));
      m = _mm_add_ps(m, _mm_shuffle_ps(m, m, 0xb1));
      acc = _mm_add_ps(acc, m);
    }
  }
  st(fc, acc);
  return ((const uint64_t *)fc)[0];
}
__attribute__((noinline)) static uint64_t k_fmat(void) {
  __m128 acc = _mm_setzero_ps();
  for (int r = 0; r < ROUNDS; r++) {
    __m128 a0 = ld(fa + 0), a1 = ld(fa + 4), a2 = ld(fa + 8), a3 = ld(fa + 12);
    __m128 b0 = ld(fb + 0), b1 = ld(fb + 4), b2 = ld(fb + 8), b3 = ld(fb + 12);
    for (int i = 0; i < 4; i++) {
      __m128 row = (i == 0) ? a0 : (i == 1) ? a1 : (i == 2) ? a2 : a3;
      __m128 c0 = _mm_shuffle_ps(row, row, 0x00);
      __m128 c1 = _mm_shuffle_ps(row, row, 0x55);
      __m128 c2 = _mm_shuffle_ps(row, row, 0xaa);
      __m128 c3 = _mm_shuffle_ps(row, row, 0xff);
      __m128 o = _mm_add_ps(_mm_add_ps(_mm_mul_ps(b0, c0), _mm_mul_ps(b1, c1)),
                            _mm_add_ps(_mm_mul_ps(b2, c2), _mm_mul_ps(b3, c3)));
      st(fc + 4 * i, o);
      acc = _mm_add_ps(acc, o);
    }
  }
  st(fc, acc);
  return ((const uint64_t *)fc)[0];
}
__attribute__((noinline)) static uint64_t k_fspecial(void) {
  __m128 a = ld(special_a), b = ld(special_b);
  __m128 r = _mm_add_ps(a, b);
  r = _mm_add_ps(r, _mm_mul_ps(a, b));
  r = _mm_add_ps(r, _mm_div_ps(a, b));
  r = _mm_add_ps(r, _mm_sqrt_ps(_mm_and_ps(a, _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff)))));
  r = _mm_add_ps(r, _mm_min_ps(a, b));
  r = _mm_add_ps(r, _mm_max_ps(a, b));
  st(fc, r);
  return ((const uint64_t *)fc)[0] ^ ((const uint64_t *)fc)[1];
}
__attribute__((noinline)) static uint64_t k_fround(void) {
  unsigned old = _mm_getcsr();
  uint64_t s = 0;
  for (unsigned rc = 0; rc < 4; rc++) {
    _mm_setcsr((old & ~0x6000u) | (rc << 13));
    __m128 acc = _mm_setzero_ps();
    for (int j = 0; j < BUF; j += 4) {
      __m128 x = ld(fa + j), y = ld(fb + j);
      acc = _mm_add_ps(acc, _mm_add_ps(x, y));
      acc = _mm_add_ps(acc, _mm_mul_ps(x, y));
    }
    st(fc + 4 * rc, acc);
    s ^= ((const uint64_t *)fc)[2 * rc] ^ ((const uint64_t *)fc)[2 * rc + 1];
    s ^= (uint64_t)_mm_getcsr();
  }
  _mm_setcsr(old);
  return s;
}
int main(void) {
  for (int i = 0; i < BUF; i++) { fa[i] = (float)((i % 17) + 1) + 0.5f; fb[i] = (float)((i % 13) + 2) + 0.25f; }
  uint64_t s = 0;
  s += k_fadd(); s += k_fmul(); s += k_fdiv(); s += k_fsqrt();
  s += k_fdot(); s += k_fmat(); s += k_fspecial(); s += k_fround();
  return (int)(s & 0xff);
}
