// EVEX/AVX-512 hot-loop fixture: 512/256/128-bit moves, masked merge/zero,
// d/q add/sub/logical, compare-to-k, GPR broadcast, DQU8/16 copies and
// upper-quarter zeroing.  File-scope asm so the surrounding C is baseline.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef ROUNDS
#define ROUNDS 2000
#endif

__asm__(
".text\n"
".globl evex_loop\n"
".type evex_loop,@function\n"
"evex_loop:\n"
"  mov %rdx, %r9\n"
"  mov $0x11223344, %r8d\n"
"  vmovdqu32 (%rsi), %zmm1\n"
"  vpbroadcastd %r8d, %zmm12\n"
"  xor %rax, %rax\n"
"  test %r9, %r9\n"
"  jz .done\n"
".loop:\n"
"  vmovdqu32 (%rsi,%rax), %zmm0\n"
"  vpaddd %zmm1, %zmm0, %zmm0\n"
"  vpsubq %zmm1, %zmm0, %zmm2\n"
"  vpandd %zmm1, %zmm2, %zmm3\n"
"  vpord %zmm12, %zmm3, %zmm4\n"
"  vpxord %zmm1, %zmm4, %zmm5\n"
"  vpcmpeqd %zmm1, %zmm5, %k1\n"
"  vmovdqu32 %zmm5, %zmm6{%k1}{z}\n"
"  vpaddd %zmm6, %zmm0, %zmm0\n"
"  vmovdqu32 %zmm0, (%rdi,%rax)\n"
"  vmovdqu32 (%rsi,%rax), %zmm8{%k1}{z}\n"
"  vpaddd %zmm8, %zmm0, %zmm8\n"
"  vmovdqu32 %zmm8, 64(%rdi,%rax){%k1}\n"
"  vmovdqu8 128(%rsi,%rax), %zmm7\n"
"  vmovdqu8 %zmm7, 128(%rdi,%rax)\n"
"  vmovdqu16 192(%rsi,%rax), %zmm9\n"
"  vmovdqu16 %zmm9, 192(%rdi,%rax)\n"
"  vmovdqu32 (%rsi,%rax), %ymm10\n"
"  vpaddd %ymm1, %ymm10, %ymm10\n"
"  vmovdqu32 %ymm10, 256(%rdi,%rax)\n"
"  vmovdqu32 (%rsi,%rax), %xmm11\n"
"  vpaddd %xmm1, %xmm11, %xmm11\n"
"  vmovdqu32 %zmm11, 320(%rdi,%rax)\n"
"  vpcmpeqq %zmm1, %zmm5, %k2\n"
"  vmovdqu64 %zmm5, %zmm13{%k2}{z}\n"
"  vmovdqu64 %zmm13, 384(%rdi,%rax)\n"
"  vmovdqu32 (%rsi,%rax), %ymm14{%k1}{z}\n"
"  vpaddd %ymm12, %ymm14, %ymm14\n"
"  vmovdqu32 %ymm14, 448(%rdi,%rax){%k1}\n"
"  vmovdqu32 (%rsi,%rax), %xmm15{%k1}{z}\n"
"  vpaddd %xmm12, %xmm15, %xmm15\n"
"  vmovdqu32 %xmm15, 512(%rdi,%rax){%k1}\n"
"  vpaddd (%rsi,%rax){1to16}, %zmm1, %zmm16\n"
"  vmovdqu32 %zmm16, 576(%rdi,%rax)\n"
"  vpbroadcastd %xmm1, %zmm17\n"
"  vmovdqu32 %zmm17, 640(%rdi,%rax)\n"
"  vpcmpud $2, (%rsi,%rax){1to16}, %zmm16, %k3\n"
"  vmovdqu8 (%rsi,%rax), %zmm19{%k3}{z}\n"
"  vmovdqu8 %zmm19, 704(%rdi,%rax){%k3}\n"
"  vpermilps $0x1b, %zmm0, %zmm20\n"
"  vmovdqu32 %zmm20, 768(%rdi,%rax)\n"
"  vpermd %zmm1, %zmm2, %zmm21\n"
"  vmovdqu32 %zmm21, 832(%rdi,%rax)\n"
"  vandps %zmm1, %zmm2, %zmm22\n"
"  vmovdqu32 %zmm22, 896(%rdi,%rax)\n"
"  vptestmd %zmm1, %zmm22, %k4\n"
"  vmovdqu32 %zmm22, %zmm23{%k4}{z}\n"
"  vmovdqu32 %zmm23, 960(%rdi,%rax)\n"
"  add $1024, %rax\n"
"  cmp %r9, %rax\n"
"  jb .loop\n"
".done:\n"
"  vzeroupper\n"
"  ret\n"
".size evex_loop,.-evex_loop\n"
);

extern void evex_loop(uint8_t *out, const uint8_t *in, size_t n);

static uint8_t in[4096] __attribute__((aligned(64)));
static uint8_t out[4096] __attribute__((aligned(64)));

static uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

int main(void) {
    for (int i = 0; i < 4096; i++) in[i] = (uint8_t)(i * 13 + 7);
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int r = 0; r < ROUNDS; r++) {
        memset(out, 0, sizeof(out));
        evex_loop(out, in, sizeof(out) - 1024);
        for (int i = 0; i < 4096; i++) h = mix(h ^ out[i]);
    }
    printf("evex6-h=%016llx\n", (unsigned long long)h);
    return (int)(h & 0xff);
}
