// EVEX byte/word + fpclass oracle: bw add/sub/min/max/mul/avg/pack/unpack/sad,
// VFPCLASSPS/PD (masked, broadcast, scalar).
#include <stdint.h>
#include <stdio.h>
#include <string.h>

__asm__(
".text\n.globl evex_int3\n.type evex_int3,@function\n"
"evex_int3:\n"
"  mov %rdi, %r8\n"
"  mov %rsi, %r9\n"
"  mov $0x1f1f, %eax\n  kmovw %eax, %k1\n"
"  mov $0x00ff, %eax\n  kmovw %eax, %k2\n"
"  vmovdqu64 0(%r9), %zmm1\n"
"  vmovdqu64 64(%r9), %zmm2\n"
"  /* byte/word binary */\n"
"  vpaddb %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 0(%r8)\n"
"  vpaddw %zmm2, %zmm1, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 64(%r8)\n"
"  vpsubb %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 128(%r8)\n"
"  vpsubw %zmm2, %zmm1, %zmm0{%k2}\n  vmovdqu64 %zmm0, 192(%r8)\n"
"  vpmullw %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 256(%r8)\n"
"  vpmulhw %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 320(%r8)\n"
"  vpmulhuw %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 384(%r8)\n"
"  vpmulhrsw %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 448(%r8)\n"
"  vpavgb %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 512(%r8)\n"
"  vpavgw %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 576(%r8)\n"
"  /* min/max */\n"
"  vpminub %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 640(%r8)\n"
"  vpminsb %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 704(%r8)\n"
"  vpminsw %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 768(%r8)\n"
"  vpminuw %zmm2, %zmm1, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 832(%r8)\n"
"  vpmaxub %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 896(%r8)\n"
"  vpmaxsb %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 960(%r8)\n"
"  vpmaxsw %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1024(%r8)\n"
"  vpmaxuw %zmm2, %zmm1, %zmm0{%k2}\n  vmovdqu64 %zmm0, 1088(%r8)\n"
"  /* pack/unpack */\n"
"  vpacksswb %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1152(%r8)\n"
"  vpackuswb %zmm2, %zmm1, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 1216(%r8)\n"
"  vpackssdw %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1280(%r8)\n"
"  vpackusdw %zmm2, %zmm1, %zmm0{%k2}\n  vmovdqu64 %zmm0, 1344(%r8)\n"
"  vpunpcklbw %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1408(%r8)\n"
"  vpunpckhbw %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1472(%r8)\n"
"  vpunpcklwd %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1536(%r8)\n"
"  vpunpckhwd %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1600(%r8)\n"
"  vpsadbw %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1664(%r8)\n"
"  /* fpclass */\n"
"  vfpclassps $0x1f, %zmm1, %k2\n  kmovq %k2, %rax\n  mov %rax, 1728(%r8)\n"
"  vfpclassps $0x81, %zmm2, %k2{%k1}\n  kmovq %k2, %rax\n  mov %rax, 1736(%r8)\n"
"  vfpclasspd $0x3c, %zmm1, %k2\n  kmovq %k2, %rax\n  mov %rax, 1744(%r8)\n"
"  vfpclasspd $0xff, %zmm2, %k2{%k1}\n  kmovq %k2, %rax\n  mov %rax, 1752(%r8)\n"
"  vfpclassps $0x20, 0(%r9){1to16}, %k2\n  kmovq %k2, %rax\n  mov %rax, 1760(%r8)\n"
"  vfpclasspd $0x40, 64(%r9){1to8}, %k2{%k1}\n  kmovq %k2, %rax\n  mov %rax, 1768(%r8)\n"
"  vfpclassss $0x01, %xmm1, %k2\n  kmovq %k2, %rax\n  mov %rax, 1776(%r8)\n"
"  vfpclasssd $0x02, %xmm2, %k2{%k1}\n  kmovq %k2, %rax\n  mov %rax, 1784(%r8)\n"
"  /* 256/128 byte forms */\n"
"  vpaddb %ymm2, %ymm1, %ymm0\n  vmovdqu64 %ymm0, 1792(%r8)\n"
"  vpackuswb %ymm2, %ymm1, %ymm0\n  vmovdqu64 %ymm0, 1824(%r8)\n"
"  vpsadbw %xmm2, %xmm1, %xmm0\n  vmovdqu64 %xmm0, 1856(%r8)\n"
"  vfpclassps $0x0f, %ymm1, %k2\n  kmovq %k2, %rax\n  mov %rax, 1872(%r8)\n"
"  /* VDBPSADBW (imm-selected byte SAD) */\n"
"  vdbpsadbw $0x1b, %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1888(%r8)\n"
"  vdbpsadbw $0xe4, %zmm2, %zmm1, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 1952(%r8)\n"
"  vdbpsadbw $0x4e, %ymm2, %ymm1, %ymm0\n  vmovdqu64 %ymm0, 2016(%r8)\n"
"  vzeroupper\n"
"  ret\n.size evex_int3,.-evex_int3\n"
);

extern void evex_int3(uint8_t *out, const uint8_t *in);

static uint8_t in[256] __attribute__((aligned(64)));
static uint8_t out[2048] __attribute__((aligned(64)));

static uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

int main(void) {
    for (int i = 0; i < 256; i++) in[i] = (uint8_t)(i * 37 + 11);
    memset(out, 0, sizeof(out));
    evex_int3(out, in);
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < (int)sizeof(out); i++) h = mix(h ^ out[i]);
    printf("evexint3-h=%016llx\n", (unsigned long long)h);
    return (int)(h & 0xff);
}
