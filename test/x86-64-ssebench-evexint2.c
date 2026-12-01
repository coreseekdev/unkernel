// EVEX integer subgroup oracle: shifts/rotates (imm/reg/var), ternlog,
// abs, saturating add/sub, lzcnt, conflict, pshufd, masked/broadcast.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

__asm__(
".text\n.globl evex_int2\n.type evex_int2,@function\n"
"evex_int2:\n"
"  mov %rdi, %r8\n"
"  mov %rsi, %r9\n"
"  mov $0x1f1f, %eax\n  kmovw %eax, %k1\n"
"  mov $0x00ff, %eax\n  kmovw %eax, %k2\n"
"  vmovdqu64 0(%r9), %zmm1\n"
"  vmovdqu64 64(%r9), %zmm2\n"
"  vmovdqu64 128(%r9), %zmm3\n"
"  /* immediate shifts/rotates */\n"
"  vpslld $3, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 0(%r8)\n"
"  vpsrad $5, %zmm2, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 64(%r8)\n"
"  vpsrlw $7, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 128(%r8)\n"
"  vpsllq $9, %zmm2, %zmm0{%k2}\n  vmovdqu64 %zmm0, 192(%r8)\n"
"  vprold $11, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 256(%r8)\n"
"  vprorq $13, %zmm2, %zmm0{%k2}{z}\n  vmovdqu64 %zmm0, 320(%r8)\n"
"  /* variable-count shifts/rotates */\n"
"  vpsllvd %zmm3, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 384(%r8)\n"
"  vpsravd %zmm3, %zmm2, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 448(%r8)\n"
"  vpsrlvq %zmm3, %zmm1, %zmm0{%k2}\n  vmovdqu64 %zmm0, 512(%r8)\n"
"  vprolvd %zmm3, %zmm2, %zmm0\n  vmovdqu64 %zmm0, 576(%r8)\n"
"  vprorvd %zmm3, %zmm1, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 640(%r8)\n"
"  vpsllvw %zmm3, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 704(%r8)\n"
"  vpsravw %zmm3, %zmm2, %zmm0\n  vmovdqu64 %zmm0, 768(%r8)\n"
"  /* register-count shift */\n"
"  vpslld %xmm3, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 832(%r8)\n"
"  vpsrlq %xmm3, %zmm2, %zmm0{%k2}\n  vmovdqu64 %zmm0, 896(%r8)\n"
"  /* ternlog */\n"
"  vmovdqu64 0(%r9), %zmm0\n"
"  vpternlogd $0x96, %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 960(%r8)\n"
"  vmovdqu64 64(%r9), %zmm0\n"
"  vpternlogd $0xe8, %zmm2, %zmm1, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 1024(%r8)\n"
"  vpternlogq $0x7a, %zmm3, %zmm2, %zmm1\n  vmovdqu64 %zmm1, 1088(%r8)\n"
"  /* abs */\n"
"  vpabsd %zmm2, %zmm0\n  vmovdqu64 %zmm0, 1152(%r8)\n"
"  vpabsb %zmm1, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 1216(%r8)\n"
"  vpabsw %zmm2, %zmm0\n  vmovdqu64 %zmm0, 1280(%r8)\n"
"  vpabsq %zmm1, %zmm0{%k2}\n  vmovdqu64 %zmm0, 1344(%r8)\n"
"  /* saturating add/sub */\n"
"  vpaddsb %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1408(%r8)\n"
"  vpaddsw %zmm2, %zmm1, %zmm0{%k1}\n  vmovdqu64 %zmm0, 1472(%r8)\n"
"  vpaddusb %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1536(%r8)\n"
"  vpaddusw %zmm2, %zmm1, %zmm0{%k2}{z}\n  vmovdqu64 %zmm0, 1600(%r8)\n"
"  vpsubsb %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1664(%r8)\n"
"  vpsubsw %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1728(%r8)\n"
"  vpsubusb %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1792(%r8)\n"
"  vpsubusw %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1856(%r8)\n"
"  /* lzcnt / conflict / pshufd */\n"
"  vplzcntd %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1920(%r8)\n"
"  vplzcntq %zmm2, %zmm0{%k2}{z}\n  vmovdqu64 %zmm0, 1984(%r8)\n"
"  vpconflictd %zmm1, %zmm0\n  vmovdqu64 %zmm0, 2048(%r8)\n"
"  vpconflictq %zmm2, %zmm0{%k1}\n  vmovdqu64 %zmm0, 2112(%r8)\n"
"  vpshufd $0x4e, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 2176(%r8)\n"
"  vpshufd $0x1b, %zmm2, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 2240(%r8)\n"
"  /* broadcast forms */\n"
"  vpabsd 0(%r9){1to16}, %zmm0\n  vmovdqu64 %zmm0, 2304(%r8)\n"
"  vplzcntd 64(%r9){1to16}, %zmm0{%k1}\n  vmovdqu64 %zmm0, 2368(%r8)\n"
"  vpconflictd 0(%r9){1to16}, %zmm0\n  vmovdqu64 %zmm0, 2432(%r8)\n"
"  /* 256/128 forms */\n"
"  vpslld $2, %ymm1, %ymm0\n  vmovdqu64 %ymm0, 2496(%r8)\n"
"  vpternlogd $0x96, %ymm2, %ymm1, %ymm0\n  vmovdqu64 %ymm0, 2528(%r8)\n"
"  vpsllvd %xmm3, %xmm1, %xmm0\n  vmovdqu64 %xmm0, 2560(%r8)\n"
"  vpaddsb %xmm2, %xmm1, %xmm0\n  vmovdqu64 %xmm0, 2576(%r8)\n"
"  vzeroupper\n"
"  ret\n.size evex_int2,.-evex_int2\n"
);

extern void evex_int2(uint8_t *out, const uint8_t *in);

static uint8_t in[256] __attribute__((aligned(64)));
static uint8_t out[2688] __attribute__((aligned(64)));

static uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

int main(void) {
    for (int i = 0; i < 256; i++) in[i] = (uint8_t)(i * 37 + 11);
    /* bounded shift counts in the count vector (bytes 128..): low nibble */
    for (int i = 128; i < 192; i++) in[i] &= 0x3f;
    /* small values so saturating/abs lanes vary */
    memset(out, 0, sizeof(out));
    evex_int2(out, in);
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < (int)sizeof(out); i++) h = mix(h ^ out[i]);
    printf("evexint2-h=%016llx\n", (unsigned long long)h);
    return (int)(h & 0xff);
}
