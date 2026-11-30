// ROUNDSS (SSE4.1, scalar) fixture: imm rounding modes 0..3, current
// MXCSR.RC (imm bit 2), precision suppression (bit 3), special values and
// upper-lane preservation. Native/interpreter/JIT must agree.
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <xmmintrin.h>
#include <smmintrin.h>

static uint64_t h = 0x9e3779b97f4a7c15ULL;
static uint64_t mix(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return x;
}
static void fold(uint64_t v) { h = mix(h ^ v); }
static uint32_t fb(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float bf(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static void setmx(uint32_t rc, uint32_t extra) {
  uint32_t m = 0x1f80u | extra;
  _mm_setcsr((m & ~0x6000u) | ((rc & 3u) << 13));
  _mm_setcsr(_mm_getcsr() & ~0x3fu);
}
static uint32_t flags(void) { return _mm_getcsr() & 0x3fu; }

static void rnd(uint32_t x, unsigned imm, uint32_t rc, uint32_t extra) {
  setmx(rc, extra);
  volatile float v = bf(x);
  volatile float dest[4] = { 2.0f, 3.0f, 4.0f, 5.0f };
  float out[4];
#define C(n) case n: asm volatile("movups %1,%%xmm0\n\tmovss %2,%%xmm1\n\troundss $" #n ",%%xmm1,%%xmm0\n\tmovups %%xmm0,%0" : "=m"(out) : "m"(dest), "m"(v) : "xmm0","xmm1","memory"); break;
  switch (imm) {
    C(0) C(1) C(2) C(3) C(4) C(5) C(6) C(7)
    C(8) C(9) C(10) C(11) C(12) C(13) C(14) C(15)
    C(16) C(24) C(31)
    default: out[0] = v; out[1] = dest[1]; out[2] = dest[2]; out[3] = dest[3]; break;
  }
#undef C
  fold(fb(out[0]));
  fold(fb(out[1]));
  fold(fb(out[2]));
  fold(fb(out[3]));
  fold(flags());
}

static void rndmem(uint32_t x, unsigned imm) {
  setmx(0, 0);
  volatile float v = bf(x);
  volatile float dest[4] = { 2.0f, 3.0f, 4.0f, 5.0f };
  float out[4];
#define M(n) case n: asm volatile("movups %1,%%xmm0\n\troundss $" #n ", %2, %%xmm0\n\tmovups %%xmm0,%0" : "=m"(out) : "m"(dest), "m"(v) : "xmm0","memory"); break;
  switch (imm) {
    M(0) M(1) M(2) M(3) M(4) M(8) M(12)
    default: out[0] = v; out[1] = dest[1]; out[2] = dest[2]; out[3] = dest[3]; break;
  }
#undef M
  fold(fb(out[0])); fold(fb(out[1])); fold(fb(out[2])); fold(fb(out[3])); fold(flags());
}

int main(void) {
  static const uint32_t vals[17] = {
    0x40200000u, 0xc0200000u, 0x40600000u, 0xc0600000u,
    0x3fc00000u, 0xbfc00000u, 0x3f000000u, 0xbf000000u,
    0x4b000001u, 0x00000000u, 0x80000000u, 0x7f800000u,
    0xff800000u, 0x00000001u, 0x80000001u, 0x7fc00001u,
    0x7f800001u,
  };
  for (uint32_t rc = 0; rc < 4; rc++) {
    for (unsigned imm = 0; imm < 32; imm++) {
      if (imm != 16 && imm != 24 && imm >= 16 && imm != 31) continue;
      for (unsigned vi = 0; vi < 17; vi++) rnd(vals[vi], imm, rc, 0);
    }
    for (unsigned vi = 0; vi < 17; vi++) rnd(vals[vi], 4, rc, 0x40);
    for (unsigned vi = 0; vi < 17; vi++) rnd(vals[vi], 12, rc, 0x8040);
    for (unsigned vi = 0; vi < 17; vi++) rndmem(vals[vi], (unsigned)(vi % 13));
  }
  printf("round-h=%016llx\n", (unsigned long long)h);
  return (int)(h & 0xff);
}
