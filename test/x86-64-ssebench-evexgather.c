// EVEX gather/scatter oracle: DD/DQ/QD/QQ and PS/PD-equivalent integer
// forms at 512, 256 and 128; VSIB scale/disp, masking, mask-bit clearing,
// merge, destination zeroing above the gathered element count, and
// fault suppression for masked-off lanes with wild indices.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint8_t scratch[1024] __attribute__((aligned(64)));

__asm__(
".text\n.globl evex_gs\n.type evex_gs,@function\n"
"evex_gs:\n"
"  mov %rcx, %r9\n"                       /* scratch */
"  mov $0xffff, %eax\n  kmovw %eax, %k1\n"
"  mov $0x1f1f, %eax\n  kmovw %eax, %k2\n"
"  mov $0x00ff, %eax\n  kmovw %eax, %k3\n"
"  /* VPGATHERDD 512 */\n"
"  vmovdqu32 448(%rdx), %zmm1\n"
"  vmovdqu32 256(%rdx), %zmm0\n"
"  vpgatherdd (%rdi,%zmm0,4), %zmm1{%k1}\n"
"  vmovdqu32 %zmm1, 0(%rsi)\n"
"  kmovq %k1, %rax\n  mov %rax, 512(%rsi)\n"
"  /* VPGATHERDQ 512 (qword data, dword index) */\n"
"  vmovdqu32 448(%rdx), %zmm1\n"
"  vmovdqu32 256(%rdx), %ymm0\n"
"  vpgatherdq (%rdi,%ymm0,4), %zmm1{%k1}\n"
"  vmovdqu32 %zmm1, 64(%rsi)\n"
"  kmovq %k1, %rax\n  mov %rax, 520(%rsi)\n"
"  /* VPGATHERQD 512 (dword data, qword index) */\n"
"  vmovdqu32 448(%rdx), %zmm1\n"
"  vmovdqu64 320(%rdx), %zmm0\n"
"  vpgatherqd (%rdi,%zmm0,4), %ymm1{%k1}\n"
"  vmovdqu32 %zmm1, 128(%rsi)\n"
"  kmovq %k1, %rax\n  mov %rax, 528(%rsi)\n"
"  /* VPGATHERQQ 512 */\n"
"  vmovdqu32 448(%rdx), %zmm1\n"
"  vmovdqu64 320(%rdx), %zmm0\n"
"  vpgatherqq (%rdi,%zmm0,8), %zmm1{%k1}\n"
"  vmovdqu32 %zmm1, 192(%rsi)\n"
"  kmovq %k1, %rax\n  mov %rax, 536(%rsi)\n"
"  /* scatter storage: separate scratch regions */\n"
"  vmovdqu32 448(%rdx), %zmm1\n"
"  vmovdqu32 256(%rdx), %zmm0\n"
"  vpscatterdd %zmm1, 0(%r9,%zmm0,4){%k1}\n"
"  kmovq %k1, %rax\n  mov %rax, 544(%rsi)\n"
"  vmovdqu32 448(%rdx), %zmm1\n"
"  vmovdqu32 256(%rdx), %ymm0\n"
"  vpscatterdq %zmm1, 128(%r9,%ymm0,4){%k1}\n"
"  kmovq %k1, %rax\n  mov %rax, 552(%rsi)\n"
"  vmovdqu32 448(%rdx), %ymm1\n"
"  vmovdqu64 320(%rdx), %zmm0\n"
"  vpscatterqd %ymm1, 256(%r9,%zmm0,4){%k1}\n"
"  kmovq %k1, %rax\n  mov %rax, 560(%rsi)\n"
"  vmovdqu32 448(%rdx), %zmm1\n"
"  vmovdqu64 320(%rdx), %zmm0\n"
"  vpscatterqq %zmm1, 384(%r9,%zmm0,8){%k1}\n"
"  kmovq %k1, %rax\n  mov %rax, 568(%rsi)\n"
"  /* fault suppression: masked-off wild indices must not fault */\n"
"  vmovdqu32 448(%rdx), %zmm1\n"
"  vmovdqu32 384(%rdx), %zmm0\n"
"  vpgatherdd (%rdi,%zmm0,4), %zmm1{%k2}\n"
"  vmovdqu32 %zmm1, 640(%rsi)\n"
"  kmovq %k2, %rax\n  mov %rax, 704(%rsi)\n"
"  vmovdqu32 448(%rdx), %zmm1\n"
"  vmovdqu32 384(%rdx), %zmm0\n"
"  vpscatterdd %zmm1, 512(%r9,%zmm0,4){%k2}\n"
"  kmovq %k2, %rax\n  mov %rax, 712(%rsi)\n"
"  /* 256-bit */\n"
"  vmovdqu32 448(%rdx), %ymm1\n"
"  vmovdqu32 256(%rdx), %ymm0\n"
"  vpgatherdd (%rdi,%ymm0,4), %ymm1{%k3}\n"
"  vmovdqu32 %ymm1, 784(%rsi)\n"
"  kmovq %k3, %rax\n  mov %rax, 816(%rsi)\n"
"  vmovdqu32 448(%rdx), %ymm1\n"
"  vmovdqu32 256(%rdx), %ymm0\n"
"  vpscatterdd %ymm1, 768(%r9,%ymm0,4){%k3}\n"
"  kmovq %k3, %rax\n  mov %rax, 856(%rsi)\n"
"  /* 128-bit */\n"
"  vmovdqu32 448(%rdx), %xmm1\n"
"  vmovdqu32 256(%rdx), %xmm0\n"
"  vpgatherdd (%rdi,%xmm0,4), %xmm1{%k3}\n"
"  vmovdqu32 %xmm1, 864(%rsi)\n"
"  kmovq %k3, %rax\n  mov %rax, 880(%rsi)\n"
"  vmovdqu32 448(%rdx), %xmm1\n"
"  vmovdqu32 256(%rdx), %xmm0\n"
"  vpscatterdd %xmm1, 832(%r9,%xmm0,4){%k3}\n"
"  kmovq %k3, %rax\n  mov %rax, 912(%rsi)\n"
"  /* snapshot all scatter targets */\n"
"  vmovdqu64 0(%r9), %zmm2\n  vmovdqu64 %zmm2, 928(%rsi)\n"
"  vmovdqu64 64(%r9), %zmm2\n  vmovdqu64 %zmm2, 992(%rsi)\n"
"  vmovdqu64 128(%r9), %zmm2\n  vmovdqu64 %zmm2, 1056(%rsi)\n"
"  vmovdqu64 192(%r9), %zmm2\n  vmovdqu64 %zmm2, 1120(%rsi)\n"
"  vmovdqu64 256(%r9), %zmm2\n  vmovdqu64 %zmm2, 1184(%rsi)\n"
"  vmovdqu64 320(%r9), %zmm2\n  vmovdqu64 %zmm2, 1248(%rsi)\n"
"  vmovdqu64 384(%r9), %zmm2\n  vmovdqu64 %zmm2, 1312(%rsi)\n"
"  vmovdqu64 448(%r9), %zmm2\n  vmovdqu64 %zmm2, 1376(%rsi)\n"
"  vzeroupper\n"
"  ret\n.size evex_gs,.-evex_gs\n"
);

extern void evex_gs(void *data, void *out, const void *in, void *scratch);

static uint8_t in[512] __attribute__((aligned(64)));
static uint8_t out[1600] __attribute__((aligned(64)));

static uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

int main(void) {
    for (int i = 0; i < 256; i++) in[i] = (uint8_t)(i * 37 + 11);
    for (int i = 0; i < 16; i++) ((uint32_t *)(in + 256))[i] = (uint32_t)i;
    for (int i = 0; i < 8; i++) ((uint64_t *)(in + 320))[i] = (uint64_t)i;
    for (int i = 0; i < 16; i++) ((uint32_t *)(in + 384))[i] = (uint32_t)i;
    /* Wild indices in the masked-off lanes (k2 = 0x1f1f). */
    const int holes[] = { 5, 6, 7, 13, 14, 15 };
    for (unsigned h = 0; h < 6; h++) ((uint32_t *)(in + 384))[holes[h]] = 0x0fffffffu;
    for (int i = 0; i < 64; i++) in[448 + i] = 0xdd;
    memset(scratch, 0, sizeof(scratch));
    memset(out, 0, sizeof(out));
    evex_gs(in, out, in, scratch);
    uint64_t hash = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < (int)sizeof(out); i++) hash = mix(hash ^ out[i]);
    printf("evexgather-h=%016llx\n", (unsigned long long)hash);
    return (int)(hash & 0xff);
}
