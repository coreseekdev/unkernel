// EVEX move/convert oracle: VPMOVSX/ZX families, VPMOVDB/DW/QB/QW/QD,
// saturating byte narrowing, VPMADDWD/UBSW, VPALIGNR, VPSHUFH/L, VPSADBW.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

__asm__(
".text\n.globl evex_mov2\n.type evex_mov2,@function\n"
"evex_mov2:\n"
"  mov %rdi, %r8\n"
"  mov %rsi, %r9\n"
"  mov $0x1f1f, %eax\n  kmovw %eax, %k1\n"
"  mov $0x00ff, %eax\n  kmovw %eax, %k2\n"
"  vmovdqu64 0(%r9), %zmm1\n"
"  vmovdqu64 64(%r9), %zmm2\n"
"  /* sign/zero extension */\n"
"  vpmovsxbw %ymm1, %zmm0\n  vmovdqu64 %zmm0, 0(%r8)\n"
"  vpmovsxbd %xmm1, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 64(%r8)\n"
"  vpmovsxbq %xmm1, %zmm0\n  vmovdqu64 %zmm0, 128(%r8)\n"
"  vpmovsxwd %ymm1, %zmm0{%k2}\n  vmovdqu64 %zmm0, 192(%r8)\n"
"  vpmovsxwq %xmm1, %zmm0\n  vmovdqu64 %zmm0, 256(%r8)\n"
"  vpmovsxdq %ymm1, %zmm0\n  vmovdqu64 %zmm0, 320(%r8)\n"
"  vpmovzxbw %ymm2, %zmm0\n  vmovdqu64 %zmm0, 384(%r8)\n"
"  vpmovzxbd %xmm2, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 448(%r8)\n"
"  vpmovzxbq %xmm2, %zmm0\n  vmovdqu64 %zmm0, 512(%r8)\n"
"  vpmovzxwd %ymm2, %zmm0{%k2}\n  vmovdqu64 %zmm0, 576(%r8)\n"
"  vpmovzxwq %xmm2, %zmm0\n  vmovdqu64 %zmm0, 640(%r8)\n"
"  vpmovzxdq %ymm2, %zmm0\n  vmovdqu64 %zmm0, 704(%r8)\n"
"  /* memory source (exact size) */\n"
"  vpmovsxbw 0(%r9), %zmm0\n  vmovdqu64 %zmm0, 768(%r8)\n"
"  vpmovzxbd 32(%r9), %zmm0{%k1}\n  vmovdqu64 %zmm0, 832(%r8)\n"
"  /* truncating narrowing */\n"
"  vpmovdb %zmm1, %xmm0\n  vmovdqu64 %zmm0, 896(%r8)\n"
"  vpmovdb %zmm1, %xmm0{%k1}{z}\n  vmovdqu64 %zmm0, 960(%r8)\n"
"  vpmovdw %zmm1, %ymm0{%k2}\n  vmovdqu64 %zmm0, 1024(%r8)\n"
"  vpmovqb %zmm1, %xmm0\n  vmovdqu64 %zmm0, 1088(%r8)\n"
"  vpmovqw %zmm2, %xmm0{%k1}{z}\n  vmovdqu64 %zmm0, 1152(%r8)\n"
"  vpmovqd %zmm2, %ymm0\n  vmovdqu64 %zmm0, 1216(%r8)\n"
"  /* memory destinations (exact size) */\n"
"  vpmovdb %zmm1, 1280(%r8)\n"
"  vpmovdb %zmm1, 1296(%r8){%k1}\n"
"  vpmovdw %zmm1, 1312(%r8){%k2}\n"
"  vpmovqw %zmm2, 1344(%r8)\n"
"  /* saturating byte narrowing */\n"
"  vpmovuswb %zmm1, %ymm0\n  vmovdqu64 %zmm0, 1376(%r8)\n"
"  vpmovusdb %zmm1, %xmm0{%k1}{z}\n  vmovdqu64 %zmm0, 1440(%r8)\n"
"  vpmovusqb %zmm1, %xmm0\n  vmovdqu64 %zmm0, 1504(%r8)\n"
"  vpmovswb %zmm2, %ymm0{%k2}\n  vmovdqu64 %zmm0, 1568(%r8)\n"
"  vpmovsdb %zmm2, %xmm0\n  vmovdqu64 %zmm0, 1632(%r8)\n"
"  vpmovsqb %zmm2, %xmm0\n  vmovdqu64 %zmm0, 1696(%r8)\n"
"  vpmovuswb %zmm1, 1760(%r8){%k1}\n"
"  vpmovswb %zmm2, 1792(%r8){%k2}\n"
"  /* madd */\n"
"  vpmaddwd %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1824(%r8)\n"
"  vpmaddwd %zmm2, %zmm1, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 1888(%r8)\n"
"  vpmaddubsw %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1952(%r8)\n"
"  vpmaddubsw %zmm2, %zmm1, %zmm0{%k2}\n  vmovdqu64 %zmm0, 2016(%r8)\n"
"  /* align/shuf/sad */\n"
"  vpalignr $5, %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 2080(%r8)\n"
"  vpalignr $21, %zmm2, %zmm1, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 2144(%r8)\n"
"  vpshufhw $0x4e, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 2208(%r8)\n"
"  vpshuflw $0x1b, %zmm2, %zmm0{%k2}\n  vmovdqu64 %zmm0, 2272(%r8)\n"
"  vpsadbw %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 2336(%r8)\n"
"  vpsadbw %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 2400(%r8)\n"
"  /* 256/128 forms */\n"
"  vpmovsxbw %xmm1, %ymm0\n  vmovdqu64 %ymm0, 2464(%r8)\n"
"  vpmovdb %ymm1, %xmm0{%k2}\n  vmovdqu64 %xmm0, 2496(%r8)\n"
"  vpmovuswb %xmm2, %xmm0\n  vmovdqu64 %xmm0, 2512(%r8)\n"
"  vpmaddwd %ymm2, %ymm1, %ymm0\n  vmovdqu64 %ymm0, 2528(%r8)\n"
"  vpsadbw %xmm2, %xmm1, %xmm0\n  vmovdqu64 %xmm0, 2560(%r8)\n"
"  vzeroupper\n"
"  ret\n.size evex_mov2,.-evex_mov2\n"
);

extern void evex_mov2(uint8_t *out, const uint8_t *in);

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
    memset(out, 0, sizeof(out));
    evex_mov2(out, in);
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < (int)sizeof(out); i++) h = mix(h ^ out[i]);
    printf("evexmov2-h=%016llx\n", (unsigned long long)h);
    return (int)(h & 0xff);
}
