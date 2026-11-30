// CRC32 (SSE4.2) workload: the CRC-32C instruction over u64/u32/u16/u8
// sources, with a software reference (reflected polynomial 0x82f63b78)
// and the standard 0xffffffff/0xffffffff check value. Native, interpreter
// and JIT status/stdout must agree.
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <nmmintrin.h>

#define BUF 4096
#ifndef ROUNDS
#define ROUNDS 20000
#endif

static uint64_t h = 0x9e3779b97f4a7c15ULL;
static uint64_t mix(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return x;
}
static void fold(uint64_t v) { h = mix(h ^ v); }

static uint32_t ref_crc32c(uint32_t crc, const uint8_t *p, size_t n) {
  while (n--) {
    crc ^= *p++;
    for (int k = 0; k < 8; k++) crc = (crc >> 1) ^ (0x82f63b78u & (0u - (crc & 1)));
  }
  return crc;
}

int main(void) {
  static uint8_t buf[BUF];
  for (int i = 0; i < BUF; i++) buf[i] = (uint8_t)(i * 29 + 7);
  // Standard CRC-32C check value: 0xffffffff / "123456789" -> 0xe3069283.
  // r64 destination with an 8-bit source (F2 REX.W 0F 38 F0).
  uint64_t c64 = 0x0123456789abcdefULL;
  uint8_t b8 = 0x5a;
  asm volatile("crc32b %1, %0" : "+r"(c64) : "r"(b8));
  fold(c64);

  // Memory-source forms at each width.
  uint32_t cm = 0x12345678u;
  uint8_t mb = 0x5a;
  uint16_t mw = 0x1234;
  uint32_t md = 0x89abcdefu;
  uint64_t mq = 0x0123456789abcdefULL;
  uint64_t cq = 0xfedcba9876543210ULL;
  asm volatile("crc32b %1, %0" : "+r"(cm) : "m"(mb));
  asm volatile("crc32w %1, %0" : "+r"(cm) : "m"(mw));
  asm volatile("crc32l %1, %0" : "+r"(cm) : "m"(md));
  asm volatile("crc32q %1, %0" : "+r"(cq) : "m"(mq));
  fold(cm);
  fold(cq);

  uint32_t check = 0xffffffffu;
  const char *s = "123456789";
  for (const char *p = s; *p; p++) check = _mm_crc32_u8(check, (uint8_t)*p);
  if ((check ^ 0xffffffffu) != 0xe3069283u) fold(0xbad0c0deu);
  fold(check);

  volatile uint32_t rounds = ROUNDS;
  uint32_t crc = 0x12345678u;
  for (uint32_t r = 0; r < rounds; r++) {
    for (int i = 0; i < BUF; i += 8) {
      uint64_t v = 0;
      memcpy(&v, buf + i, 8);
      uint64_t c = _mm_crc32_u64(crc, v);
      c = _mm_crc32_u32((uint32_t)c, (uint32_t)(v >> 17));
      c = _mm_crc32_u16((uint32_t)c, (uint16_t)(v >> 7));
      c = _mm_crc32_u8((uint32_t)c, (uint8_t)(v >> 3));
      crc = (uint32_t)c;
      fold(crc);
    }
  }
  // Cross-check a full byte-wise run against the software reference.
  uint32_t sw = ref_crc32c(0x12345678u, buf, BUF);
  uint32_t hw = 0x12345678u;
  for (int i = 0; i < BUF; i++) hw = _mm_crc32_u8(hw, buf[i]);
  if (sw != hw) fold(0xbad0c0deu);
  fold(sw);
  printf("crc32-h=%016llx\n", (unsigned long long)h);
  return (int)(h & 0xff);
}
