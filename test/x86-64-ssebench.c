#include <immintrin.h>
#include <stdint.h>

#define BUF 4096
#define ROUNDS 50000
static uint8_t a[BUF] __attribute__((aligned(64)));
static uint8_t b[BUF] __attribute__((aligned(64)));
static uint8_t c[BUF] __attribute__((aligned(64)));
static const uint8_t rev[16] = {15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0};

__attribute__((noinline)) static uint64_t k_memcpy(void) {
  uint64_t s = 0;
  for (int r = 0; r < ROUNDS; r++) {
    for (int j = 0; j < BUF; j += 16) {
      __m128i v = _mm_loadu_si128((const __m128i *)(a + j));
      _mm_storeu_si128((__m128i *)(b + j), v);
    }
    s += ((const uint64_t *)b)[0];
  }
  return s;
}
__attribute__((noinline)) static uint64_t k_memset(void) {
  __m128i v = _mm_set1_epi8(0x5a);
  uint64_t s = 0;
  for (int r = 0; r < ROUNDS; r++) {
    for (int j = 0; j < BUF; j += 16) _mm_store_si128((__m128i *)(c + j), v);
    s += ((const uint64_t *)c)[0];
  }
  return s;
}
__attribute__((noinline)) static uint64_t k_add(void) {
  __m128i acc = _mm_setzero_si128();
  for (int r = 0; r < ROUNDS; r++) {
    for (int j = 0; j < BUF; j += 16) acc = _mm_add_epi8(acc, _mm_loadu_si128((const __m128i *)(a + j)));
    acc = _mm_add_epi16(acc, acc);
    acc = _mm_add_epi32(acc, acc);
    acc = _mm_add_epi64(acc, acc);
    acc = _mm_sub_epi8(acc, _mm_set1_epi8(1));
    acc = _mm_sub_epi16(acc, _mm_set1_epi16(2));
    acc = _mm_sub_epi32(acc, _mm_set1_epi32(3));
    acc = _mm_sub_epi64(acc, _mm_set1_epi64x(4));
  }
  _mm_storeu_si128((__m128i *)c, acc);
  return ((uint64_t *)c)[0];
}
__attribute__((noinline)) static uint64_t k_cmp(void) {
  __m128i acc = _mm_setzero_si128();
  for (int r = 0; r < ROUNDS; r++) {
    for (int j = 0; j < BUF; j += 16) {
      __m128i x = _mm_loadu_si128((const __m128i *)(a + j));
      __m128i y = _mm_loadu_si128((const __m128i *)(b + j));
      acc = _mm_or_si128(acc, _mm_cmpeq_epi8(x, y));
      acc = _mm_and_si128(acc, _mm_cmpgt_epi16(x, y));
      acc = _mm_or_si128(acc, _mm_cmpeq_epi32(x, y));
      acc = _mm_and_si128(acc, _mm_cmpgt_epi32(x, y));
    }
  }
  _mm_storeu_si128((__m128i *)c, acc);
  return ((uint64_t *)c)[0];
}
__attribute__((noinline)) static uint64_t k_shift(void) {
  __m128i v = _mm_set1_epi16(0x1234);
  for (int r = 0; r < ROUNDS; r++) {
    v = _mm_slli_epi16(v, 1);
    v = _mm_srli_epi32(v, 2);
    v = _mm_srai_epi16(v, 3);
    v = _mm_slli_epi64(v, 1);
    v = _mm_srli_epi16(v, 1);
    v = _mm_srai_epi32(v, 2);
  }
  _mm_storeu_si128((__m128i *)c, v);
  return ((uint64_t *)c)[0];
}
__attribute__((noinline)) static uint64_t k_shuffle(void) {
  __m128i v = _mm_loadu_si128((const __m128i *)a);
  __m128i m = _mm_loadu_si128((const __m128i *)rev);
  for (int r = 0; r < ROUNDS; r++) {
    v = _mm_shuffle_epi32(v, 0x1b);
    v = _mm_shufflelo_epi16(v, 0x1b);
    v = _mm_shufflehi_epi16(v, 0x1b);
    v = _mm_unpacklo_epi8(v, m);
    v = _mm_unpackhi_epi16(v, m);
    v = _mm_unpacklo_epi32(v, m);
  }
  _mm_storeu_si128((__m128i *)c, v);
  return ((uint64_t *)c)[0];
}
int main(void) {
  for (int i = 0; i < BUF; i++) { a[i] = (uint8_t)(i * 7 + 3); b[i] = (uint8_t)(i * 13 + 5); }
  uint64_t s = 0;
  s += k_memcpy(); s += k_memset(); s += k_add(); s += k_cmp(); s += k_shift(); s += k_shuffle();
  return (int)(s & 0xff);
}
