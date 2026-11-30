// AVX2 hot-loop fixture: a realistic memcpy/byte/float-bitwise loop built
// only from the JIT-translated VEX subset (VMOVUPS/VMOVAPS/VMOVDQU/VMOVDQA,
// VPADD*/VPSUB*, VPAND/VPOR/VPXOR, VANDPS/VORPS/VXORPS, VPCMPEQD, VPSHUFB,
// VPSHUFD, VPERM2I128/VINSERTF128/VEXTRACTF128, VPBROADCASTB/SS,
// VZEROUPPER/VZEROALL).  Native, interpreter and JIT execute exactly the
// same hand-written bytes; the surrounding C is baseline x86-64.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef ROUNDS
#define ROUNDS 400
#endif

__asm__(
".text\n"
".globl avx2_mix\n"
".type avx2_mix,@function\n"
"avx2_mix:\n"
"  mov %rdx, %r8\n"
"  vmovaps (%rsi), %ymm4\n"
"  vpshufd $0x1b, %ymm4, %ymm5\n"
"  vpbroadcastb (%rsi), %ymm6\n"
"  vbroadcastss (%rsi), %ymm7\n"
"  vpxor %ymm3, %ymm3, %ymm3\n"
"  xor %rax, %rax\n"
"  test %r8, %r8\n"
"  jz .done\n"
".loop:\n"
"  vmovaps (%rsi,%rax,1), %ymm0\n"
"  vmovdqu 32(%rsi,%rax,1), %ymm1\n"
"  vpaddb %ymm4, %ymm0, %ymm0\n"
"  vpaddw %ymm4, %ymm0, %ymm0\n"
"  vpaddd %ymm4, %ymm0, %ymm0\n"
"  vpaddq %ymm4, %ymm0, %ymm0\n"
"  vpsubb %ymm6, %ymm0, %ymm0\n"
"  vpsubw %ymm6, %ymm0, %ymm0\n"
"  vpsubd %ymm6, %ymm0, %ymm0\n"
"  vpsubq %ymm6, %ymm0, %ymm0\n"
"  vpshufb %ymm5, %ymm0, %ymm0\n"
"  vpxor %ymm7, %ymm0, %ymm0\n"
"  vandps %ymm4, %ymm0, %ymm2\n"
"  vorps  %ymm6, %ymm2, %ymm2\n"
"  vxorps %ymm7, %ymm2, %ymm2\n"
"  vpcmpeqd %ymm2, %ymm0, %ymm2\n"
"  vpshufd $0x4e, %ymm2, %ymm2\n"
"  vperm2i128 $0x20, %ymm2, %ymm0, %ymm2\n"
"  vinsertf128 $1, %xmm1, %ymm2, %ymm2\n"
"  vextractf128 $1, %ymm2, %xmm9\n"
"  vpaddd %xmm9, %xmm1, %xmm10\n"
"  vpxor %xmm10, %xmm9, %xmm9\n"
"  vmovaps %ymm0, (%rdi,%rax,1)\n"
"  vmovdqa %xmm9, 32(%rdi,%rax,1)\n"
"  vextractf128 $0, %ymm2, %xmm11\n"
"  vmovdqu %xmm11, 48(%rdi,%rax,1)\n"
"  vpxor %ymm0, %ymm3, %ymm3\n"
"  add $64, %rax\n"
"  cmp %r8, %rax\n"
"  jb .loop\n"
".done:\n"
"  vmovups %ymm3, (%rcx)\n"
"  vmovdqu (%rsi), %ymm12\n"
"  vpxor %xmm13, %xmm13, %xmm13\n"
"  vpaddd %xmm4, %xmm13, %xmm13\n"
"  vmovups %ymm13, 32(%rcx)\n"
"  vmovdqu %ymm12, 64(%rcx)\n"
"  vpshufd $0x1b, %xmm4, %xmm14\n"
"  vmovups %ymm14, 96(%rcx)\n"
"  vmovups %xmm12, %xmm15\n"
"  vmovups %ymm15, 128(%rcx)\n"
"  vpshufb %xmm5, %xmm4, %xmm0\n"
"  vmovups %ymm0, 160(%rcx)\n"
"  vpcmpeqd %xmm2, %xmm1, %xmm2\n"
"  vmovups %ymm2, 192(%rcx)\n"
"  vpaddb %xmm6, %xmm7, %xmm8\n"
"  vmovups %ymm8, 224(%rcx)\n"
"  vzeroupper\n"
"  ret\n"
".size avx2_mix,.-avx2_mix\n"
"\n"
".globl avx2_zeroall\n"
".type avx2_zeroall,@function\n"
"avx2_zeroall:\n"
"  vmovdqu (%rdi), %ymm0\n"
"  vzeroall\n"
"  vmovdqu %ymm0, (%rdi)\n"
"  ret\n"
".size avx2_zeroall,.-avx2_zeroall\n"
);

extern void avx2_mix(void *dst, const void *src, size_t n, void *acc);
extern void avx2_zeroall(void *p);

static uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

int main(void) {
    static uint8_t src[4096] __attribute__((aligned(64)));
    static uint8_t dst[4096] __attribute__((aligned(64)));
    static uint8_t acc[256] __attribute__((aligned(64)));
    static uint8_t za[64] __attribute__((aligned(64)));
    for (int i = 0; i < 4096; i++) src[i] = (uint8_t)(i * 37 + 11);
    memset(dst, 0, sizeof(dst));
    memset(acc, 0, sizeof(acc));
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int r = 0; r < ROUNDS; r++) {
        avx2_mix(dst, src, sizeof(src), acc);
        for (int i = 0; i < 4096; i++) h = mix(h ^ dst[i]);
        for (int i = 0; i < 256; i++) h = mix(h ^ acc[i]);
        avx2_zeroall(za);
        for (int i = 0; i < 64; i++) h = mix(h ^ za[i]);
    }
    printf("avx2loop-h=%016llx\n", (unsigned long long)h);
    return (int)(h & 0xff);
}
