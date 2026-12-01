// EVEX broadcast oracle: VPBROADCASTB/W/D/Q from GPR and memory,
// VPBROADCASTD/Q from xmm, VPBROADCASTMB2Q/MW2D, masking/merge/zero.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

__asm__(
".text\n.globl evex_bcast\n.type evex_bcast,@function\n"
"evex_bcast:\n"
"  mov %rdi, %r8\n"
"  mov %rsi, %r9\n"
"  mov $0x1f1f, %eax\n  kmovw %eax, %k1\n"
"  mov $0x00ff, %eax\n  kmovw %eax, %k2\n"
"  /* GPR sources */\n"
"  mov $0xa5, %eax\n  vpbroadcastb %eax, %zmm0\n  vmovdqu64 %zmm0, 0(%r8)\n"
"  mov $0xa55a, %eax\n  vpbroadcastw %eax, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 64(%r8)\n"
"  mov $0xdeadbeef, %eax\n  vpbroadcastd %eax, %zmm0\n  vmovdqu64 %zmm0, 128(%r8)\n"
"  mov $0x1122334455667788, %rax\n  vpbroadcastq %rax, %zmm0{%k2}\n  vmovdqu64 %zmm0, 192(%r8)\n"
"  /* memory sources */\n"
"  vpbroadcastb 0(%r9), %zmm0\n  vmovdqu64 %zmm0, 256(%r8)\n"
"  vpbroadcastw 8(%r9), %zmm0{%k2}{z}\n  vmovdqu64 %zmm0, 320(%r8)\n"
"  vpbroadcastd 16(%r9), %zmm0{%k1}\n  vmovdqu64 %zmm0, 384(%r8)\n"
"  vpbroadcastq 24(%r9), %zmm0\n  vmovdqu64 %zmm0, 448(%r8)\n"
"  /* xmm source forms */\n"
"  vmovdqu32 32(%r9), %xmm1\n"
"  vpbroadcastd %xmm1, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 512(%r8)\n"
"  vmovdqu64 48(%r9), %xmm1\n"
"  vpbroadcastq %xmm1, %zmm0\n  vmovdqu64 %zmm0, 576(%r8)\n"
"  /* mask-register broadcasts */\n"
"  mov $0xa5, %eax\n  kmovw %eax, %k2\n"
"  vpbroadcastmb2q %k2, %zmm0\n  vmovdqu64 %zmm0, 640(%r8)\n"
"  mov $0x5a5a, %eax\n  kmovw %eax, %k2\n"
"  vpbroadcastmw2d %k2, %zmm0\n  vmovdqu64 %zmm0, 704(%r8)\n"
"  /* 256/128 forms */\n"
"  vpbroadcastb %eax, %ymm0\n  vmovdqu64 %ymm0, 768(%r8)\n"
"  vpbroadcastw %eax, %xmm0\n  vmovdqu64 %xmm0, 800(%r8)\n"
"  vzeroupper\n"
"  ret\n.size evex_bcast,.-evex_bcast\n"
);

extern void evex_bcast(void *out, const void *in);

static uint8_t in[64] __attribute__((aligned(64)));
static uint8_t out[832] __attribute__((aligned(64)));

static uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

int main(void) {
    for (int i = 0; i < 64; i++) in[i] = (uint8_t)(i * 37 + 11);
    memset(out, 0, sizeof(out));
    evex_bcast(out, in);
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < (int)sizeof(out); i++) h = mix(h ^ out[i]);
    printf("evexbcast-h=%016llx\n", (unsigned long long)h);
    return (int)(h & 0xff);
}
