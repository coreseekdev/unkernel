// AVX/AVX2 subset fixture: 128/256-bit moves, packed float arithmetic,
// logical/integer ops, VSHUFPS, VBROADCASTSS, VPERM2F128, VZEROUPPER and the
// upper-lane rules (VEX.128 zeroes, legacy SSE preserves). The surrounding C
// is baseline x86-64; every VEX instruction is written explicitly, so the
// fixture exercises exactly the implemented subset. Native, interpreter and
// JIT must agree.
#include <stdint.h>
#include <string.h>
#include <stdio.h>

static uint64_t h = 0x9e3779b97f4a7c15ULL;
static uint64_t mix(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return x;
}
static void fold(uint64_t v) { h = mix(h ^ v); }
static void foldbuf(const uint32_t *p, int n) {
  for (int i = 0; i < n; i++) fold(p[i]);
}

static uint32_t ia[8] __attribute__((aligned(32)));
static uint32_t ib[8] __attribute__((aligned(32)));
static uint32_t ob[8] __attribute__((aligned(32)));

#define LD256 "vmovups %[a], %%ymm0\n\tvmovups %[b], %%ymm1\n\t"
#define LD256A "vmovaps %[a], %%ymm0\n\tvmovaps %[b], %%ymm1\n\t"
#define ST256 "vmovups %%ymm0, %[o]\n\t"
#define OP256(insn)                                                       \
  do {                                                                    \
    asm volatile(LD256 insn " %%ymm1, %%ymm0, %%ymm0\n\t" ST256           \
                 :                                                        \
                 : [a] "m"(ia), [b] "m"(ib), [o] "m"(ob)                  \
                 : "memory", "ymm0", "ymm1");                             \
    foldbuf(ob, 8);                                                       \
  } while (0)
#define OP256I(insn, imm)                                                 \
  do {                                                                    \
    asm volatile(LD256 insn " $" #imm ", %%ymm1, %%ymm0, %%ymm0\n\t" ST256 \
                 :                                                        \
                 : [a] "m"(ia), [b] "m"(ib), [o] "m"(ob)                  \
                 : "memory", "ymm0", "ymm1");                             \
    foldbuf(ob, 8);                                                       \
  } while (0)
#define OP128(insn)                                                       \
  do {                                                                    \
    asm volatile("vmovups %[a], %%xmm0\n\tvmovups %[b], %%xmm1\n\t"       \
                 insn " %%xmm1, %%xmm0, %%xmm0\n\t"                       \
                 "vmovups %%xmm0, %[o]\n\t"                               \
                 :                                                        \
                 : [a] "m"(ia), [b] "m"(ib), [o] "m"(ob)                  \
                 : "memory", "xmm0", "xmm1");                             \
    foldbuf(ob, 4);                                                       \
  } while (0)

int main(void) {
  for (int i = 0; i < 8; i++) {
    ia[i] = 0x3fc00000u + (uint32_t)(i * 0x01020304u); // 1.5, 2.5, ...
    ib[i] = 0x40000000u + (uint32_t)(i * 0x05060708u); // 2.0, 3.0, ...
  }
  // Keep the values finite and denominators nonzero.
  for (int i = 0; i < 8; i++) {
    ia[i] = (ia[i] & 0x007fffffu) | 0x3f800000u; // [1,2)
    ib[i] = (ib[i] & 0x007fffffu) | 0x3f800000u;
  }

  OP256("vaddps");
  OP256("vsubps");
  OP256("vmulps");
  OP256("vdivps");
  OP256("vxorps");
  OP256("vandps");
  OP256("vorps");
  OP256("vpxor");
  OP256("vpaddd");
  OP256I("vshufps", 0x1b);
  OP256I("vshufps", 0xe4);
  OP256I("vperm2f128", 0x20);
  OP256I("vperm2f128", 0x31);
  OP256I("vperm2f128", 0x08);

  // VBROADCASTSS from memory (m32).
  asm volatile("vbroadcastss %[a], %%ymm0\n\t" ST256
               :
               : [a] "m"(ia), [o] "m"(ob)
               : "memory", "ymm0");
  foldbuf(ob, 8);

  // 128-bit VEX forms: result and upper-zeroing.
  OP128("vaddps");
  OP128("vsubps");
  OP128("vmulps");
  OP128("vdivps");
  OP128("vxorps");
  OP128("vpxor");
  OP128("vpaddd");
  asm volatile("vmovups %[a], %%xmm0\n\t"
               "vmovups %[b], %%xmm1\n\t"
               "vshufps $0x1b, %%xmm1, %%xmm0, %%xmm0\n\t"
               "vmovups %%xmm0, %[o]\n\t"
               :
               : [a] "m"(ia), [b] "m"(ib), [o] "m"(ob)
               : "memory", "xmm0", "xmm1");
  foldbuf(ob, 4);
  asm volatile("vbroadcastss %[a], %%xmm0\n\t"
               "vmovups %%xmm0, %[o]\n\t"
               :
               : [a] "m"(ia), [o] "m"(ob)
               : "memory", "xmm0");
  foldbuf(ob, 4);

  // Aligned 256-bit load/store.
  asm volatile(LD256A ST256
               :
               : [a] "m"(ia), [b] "m"(ib), [o] "m"(ob)
               : "memory", "ymm0", "ymm1");
  foldbuf(ob, 8);

  // VEX.128 must zero the upper 128; legacy SSE must preserve it.
  asm volatile("vmovups %[a], %%ymm0\n\t"
               "vaddps %[b], %%xmm0, %%xmm0\n\t"
               "vmovups %%ymm0, %[o]\n\t"
               :
               : [a] "m"(ia), [b] "m"(ib), [o] "m"(ob)
               : "memory", "ymm0");
  foldbuf(ob, 8);
  asm volatile("vmovups %[a], %%ymm1\n\t"
               "addps %[b], %%xmm1\n\t"
               "vmovups %%ymm1, %[o]\n\t"
               :
               : [a] "m"(ia), [b] "m"(ib), [o] "m"(ob)
               : "memory", "ymm1");
  foldbuf(ob, 8);

  // vzeroupper zeroes the upper halves.
  asm volatile("vmovups %[a], %%ymm2\n\t"
               "vzeroupper\n\t"
               "vmovups %%ymm2, %[o]\n\t"
               :
               : [a] "m"(ia), [o] "m"(ob)
               : "memory", "ymm2");
  foldbuf(ob, 8);

  printf("avx-h=%016llx\n", (unsigned long long)h);
  return (int)(h & 0xff);
}
