// EVEX packed-FP loop oracle: add/mul/sqrt, masked/zeroed add, FP compare
// to k and masked store.  Routed through the exact interpreter; the JIT
// deliberately hands packed FP back.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef ROUNDS
#define ROUNDS 2000
#endif

__asm__(
".text\n.globl evex_fp_loop\n.type evex_fp_loop,@function\n"
"evex_fp_loop:\n"
"  mov %rdx, %r8\n"
"  vmovups (%rsi), %zmm1\n"
"  xor %rax, %rax\n"
"  test %r8, %r8\n"
"  jz .done\n"
".loop:\n"
"  vmovups (%rsi,%rax), %zmm0\n"
"  vaddps %zmm1, %zmm0, %zmm0\n"
"  vmulps %zmm1, %zmm0, %zmm0\n"
"  vsqrtps %zmm0, %zmm2\n"
"  vaddps %zmm2, %zmm1, %zmm3\n"
"  vcmpps $0, %zmm0, %zmm3, %k1\n"
"  vmovups %zmm3, (%rdi,%rax){%k1}\n"
"  vmovups %zmm3, 64(%rdi,%rax)\n"
"  add $128, %rax\n"
"  cmp %r8, %rax\n"
"  jb .loop\n"
".done:\n"
"  vzeroupper\n"
"  ret\n.size evex_fp_loop,.-evex_fp_loop\n"
);

extern void evex_fp_loop(uint8_t *out, const uint8_t *in, size_t n);

static float in[256] __attribute__((aligned(64)));
static uint8_t out[512] __attribute__((aligned(64)));

static uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

int main(void) {
    for (int i = 0; i < 256; i++) in[i] = (float)(i % 13) + 0.5f;
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int r = 0; r < ROUNDS; r++) {
        memset(out, 0, sizeof(out));
        evex_fp_loop(out, (const uint8_t *)in, sizeof(out) - 128);
        for (int i = 0; i < 512; i++) h = mix(h ^ out[i]);
    }
    printf("evexfp-h=%016llx\n", (unsigned long long)h);
    return (int)(h & 0xff);
}
