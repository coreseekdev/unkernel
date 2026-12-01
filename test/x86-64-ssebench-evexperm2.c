// EVEX non-FP permute/compress/expand/mask oracle: VPERMI2/T2 (B/W/D/Q/PS/PD),
// VPERMW, VSHUFF/VSHUFI/VALIGN, VINSERT/VEXTRACT, VSHUFPS/PD,
// VPCOMPRESS/VEXPAND (D/Q/PS/PD reg+mem, merge/zero), VPMOV*2M/M2*,
// VPSHUFB 512 and 128/256 forms.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

__asm__(
".text\n.globl evex_perm2\n.type evex_perm2,@function\n"
"evex_perm2:\n"
"  mov %rdi, %r8\n"
"  mov %rsi, %r9\n"
"  mov $0x1f1f, %eax\n  kmovw %eax, %k1\n"
"  mov $0x00ff, %eax\n  kmovw %eax, %k2\n"
"  vmovdqu64 0(%r9), %zmm0\n"
"  vmovdqu64 64(%r9), %zmm1\n"
"  vmovdqu64 128(%r9), %zmm2\n"
"  vmovdqu64 192(%r9), %zmm3\n"
"  /* VPERMI2B/W/D/Q 512 */\n"
"  vpermi2b %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 0(%r8)\n"
"  vmovdqu64 256(%r9), %zmm4\n  vpermi2w %zmm2, %zmm1, %zmm4\n  vmovdqu64 %zmm4, 64(%r8)\n"
"  vmovdqu64 320(%r9), %zmm5\n  vpermi2d %zmm2, %zmm1, %zmm5\n  vmovdqu64 %zmm5, 128(%r8)\n"
"  vmovdqu64 384(%r9), %zmm6\n  vpermi2q %zmm2, %zmm1, %zmm6\n  vmovdqu64 %zmm6, 192(%r8)\n"
"  /* VPERMT2B/W/D/Q 512: dst is table0, vvvv is index */\n"
"  vmovdqu64 0(%r9), %zmm0\n  vmovdqu64 64(%r9), %zmm7\n"
"  vpermt2b %zmm2, %zmm0, %zmm7\n  vmovdqu64 %zmm7, 256(%r8)\n"
"  vmovdqu64 256(%r9), %zmm4\n  vmovdqu64 128(%r9), %zmm7\n"
"  vpermt2w %zmm2, %zmm4, %zmm7\n  vmovdqu64 %zmm7, 320(%r8)\n"
"  vmovdqu64 320(%r9), %zmm5\n  vmovdqu64 192(%r9), %zmm7\n"
"  vpermt2d %zmm2, %zmm5, %zmm7\n  vmovdqu64 %zmm7, 384(%r8)\n"
"  vmovdqu64 384(%r9), %zmm6\n  vmovdqu64 256(%r9), %zmm7\n"
"  vpermt2q %zmm2, %zmm6, %zmm7\n  vmovdqu64 %zmm7, 448(%r8)\n"
"  /* VPERMI2PS/PD and T2 (float-bit movement) */\n"
"  vmovdqu64 320(%r9), %zmm5\n  vpermi2ps %zmm2, %zmm1, %zmm5\n  vmovdqu64 %zmm5, 512(%r8)\n"
"  vmovdqu64 384(%r9), %zmm6\n  vpermi2pd %zmm2, %zmm1, %zmm6\n  vmovdqu64 %zmm6, 576(%r8)\n"
"  vmovdqu64 320(%r9), %zmm5\n  vmovdqu64 64(%r9), %zmm7\n  vpermt2ps %zmm2, %zmm5, %zmm7\n  vmovdqu64 %zmm7, 640(%r8)\n"
"  vmovdqu64 384(%r9), %zmm6\n  vmovdqu64 128(%r9), %zmm7\n  vpermt2pd %zmm2, %zmm6, %zmm7\n  vmovdqu64 %zmm7, 704(%r8)\n"
"  /* 256-bit VPERMI2D/PS with masking + zero */\n"
"  vmovdqu64 0(%r9), %ymm0\n  vmovdqu64 64(%r9), %ymm1\n  vmovdqu64 128(%r9), %ymm2\n"
"  vpermi2d %ymm2, %ymm1, %ymm0{%k2}{z}\n  vmovdqu64 %ymm0, 768(%r8)\n"
"  vmovdqu64 320(%r9), %ymm5\n  vpermi2ps %ymm2, %ymm1, %ymm5{%k2}\n  vmovdqu64 %ymm5, 800(%r8)\n"
"  /* 128-bit VPERMI2Q */\n"
"  vmovdqu64 384(%r9), %xmm6\n  vmovdqu64 0(%r9), %xmm1\n  vmovdqu64 64(%r9), %xmm2\n"
"  vpermi2q %xmm2, %xmm1, %xmm6\n  vmovdqu64 %xmm6, 832(%r8)\n"
"  /* VPERMW 512 + masked */\n"
"  vmovdqu64 256(%r9), %zmm4\n  vmovdqu64 0(%r9), %zmm1\n  vmovdqu64 64(%r9), %zmm2\n"
"  vpermw %zmm2, %zmm1, %zmm4\n  vmovdqu64 %zmm4, 864(%r8)\n"
"  vmovdqu64 256(%r9), %zmm4\n  vpermw %zmm2, %zmm1, %zmm4{%k1}{z}\n  vmovdqu64 %zmm4, 928(%r8)\n"
"  /* VSHUFF/VSHUFI/VALIGN */\n"
"  vmovdqu64 0(%r9), %zmm1\n  vmovdqu64 64(%r9), %zmm2\n"
"  vshuff32x4 $0x1b, %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 992(%r8)\n"
"  vshufi32x4 $0x4e, %zmm2, %zmm1, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 1056(%r8)\n"
"  vshuff64x2 $0x05, %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1120(%r8)\n"
"  vshufi64x2 $0x0a, %zmm2, %zmm1, %zmm0{%k1}\n  vmovdqu64 %zmm0, 1184(%r8)\n"
"  valignd $5, %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1248(%r8)\n"
"  valignq $3, %zmm2, %zmm1, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 1312(%r8)\n"
"  /* VINSERT/VEXTRACT */\n"
"  vinsertf32x4 $2, %xmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1376(%r8)\n"
"  vinserti64x2 $1, %xmm2, %zmm1, %zmm0{%k1}\n  vmovdqu64 %zmm0, 1440(%r8)\n"
"  vextractf32x4 $3, %zmm1, %xmm0\n  vmovdqu64 %xmm0, 1504(%r8)\n"
"  vextracti64x2 $1, %zmm2, %xmm0\n  vmovdqu64 %xmm0, 1520(%r8)\n"
"  vextractf32x4 $2, %zmm1, 1536(%r8)\n"
"  vextracti64x2 $3, %zmm2, 1552(%r8)\n"
"  /* VSHUFPS/PD 512 */\n"
"  vshufps $0x4e, %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 1568(%r8)\n"
"  vshufpd $0x5, %zmm2, %zmm1, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 1632(%r8)\n"
"  /* VPCOMPRESS/EXPAND D (512, reg merge/zero, mem) */\n"
"  vmovdqu32 0(%r9), %zmm1\n"
"  vpcompressd %zmm1, %zmm0{%k1}\n  vmovdqu32 %zmm0, 1696(%r8)\n"
"  vpcompressd %zmm1, %zmm0{%k1}{z}\n  vmovdqu32 %zmm0, 1760(%r8)\n"
"  vpcompressd %zmm1, 1824(%r8){%k1}\n"
"  vpexpandd 0(%r9), %zmm0{%k1}\n  vmovdqu32 %zmm0, 1888(%r8)\n"
"  vpexpandd %zmm1, %zmm0{%k1}{z}\n  vmovdqu32 %zmm0, 1952(%r8)\n"
"  /* Q variants */\n"
"  vmovdqu64 128(%r9), %zmm1\n"
"  vpcompressq %zmm1, %zmm0{%k2}\n  vmovdqu64 %zmm0, 2016(%r8)\n"
"  vpcompressq %zmm1, %zmm0{%k2}{z}\n  vmovdqu64 %zmm0, 2080(%r8)\n"
"  vpcompressq %zmm1, 2144(%r8){%k2}\n"
"  vpexpandq 128(%r9), %zmm0{%k2}\n  vmovdqu64 %zmm0, 2208(%r8)\n"
"  vpexpandq %zmm1, %zmm0{%k2}{z}\n  vmovdqu64 %zmm0, 2272(%r8)\n"
"  /* PS/PD compress+expand */\n"
"  vmovdqu32 0(%r9), %zmm1\n  vcompressps %zmm1, %zmm0{%k1}{z}\n  vmovdqu32 %zmm0, 2336(%r8)\n"
"  vmovdqu32 0(%r9), %zmm1\n  vexpandps %zmm1, %zmm0{%k1}\n  vmovdqu32 %zmm0, 2400(%r8)\n"
"  vmovdqu64 128(%r9), %zmm1\n  vcompresspd %zmm1, %zmm0{%k2}\n  vmovdqu64 %zmm0, 2464(%r8)\n"
"  vmovdqu64 128(%r9), %zmm1\n  vexpandpd %zmm1, %zmm0{%k2}{z}\n  vmovdqu64 %zmm0, 2528(%r8)\n"
"  /* 128/256 compress/expand */\n"
"  vmovdqu32 0(%r9), %xmm1\n  vpcompressd %xmm1, %xmm0{%k1}{z}\n  vmovdqu32 %xmm0, 2592(%r8)\n"
"  vmovdqu32 0(%r9), %ymm1\n  vpexpandd %ymm1, %ymm0{%k2}\n  vmovdqu32 %ymm0, 2608(%r8)\n"
"  /* VPMOVM2* / VPMOV*2M */\n"
"  vpmovm2b %k1, %zmm0\n  vmovdqu64 %zmm0, 2624(%r8)\n"
"  vpmovm2w %k1, %zmm0\n  vmovdqu64 %zmm0, 2688(%r8)\n"
"  vpmovm2d %k1, %zmm0\n  vmovdqu64 %zmm0, 2752(%r8)\n"
"  vpmovm2q %k1, %zmm0\n  vmovdqu64 %zmm0, 2816(%r8)\n"
"  vmovdqu64 0(%r9), %zmm1\n"
"  vpmovb2m %zmm1, %k2\n  kmovq %k2, %rax\n  mov %rax, 2880(%r8)\n"
"  vpmovw2m %zmm1, %k2\n  kmovq %k2, %rax\n  mov %rax, 2888(%r8)\n"
"  vpmovd2m %zmm1, %k2\n  kmovq %k2, %rax\n  mov %rax, 2896(%r8)\n"
"  vpmovq2m %zmm1, %k2\n  kmovq %k2, %rax\n  mov %rax, 2904(%r8)\n"
"  /* VPSHUFB 512 + 256 */\n"
"  vmovdqu64 0(%r9), %zmm1\n  vmovdqu64 256(%r9), %zmm2\n"
"  vpshufb %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 2912(%r8)\n"
"  vmovdqu64 0(%r9), %ymm1\n  vmovdqu64 256(%r9), %ymm2\n"
"  vpshufb %ymm2, %ymm1, %ymm0{%k2}\n  vmovdqu64 %ymm0, 2976(%r8)\n"
"  vzeroupper\n"
"  ret\n.size evex_perm2,.-evex_perm2\n"
);

extern void evex_perm2(uint8_t *out, const uint8_t *in);

static uint8_t in[512] __attribute__((aligned(64)));
static uint8_t out[3072] __attribute__((aligned(64)));

static uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

int main(void) {
    for (int i = 0; i < 512; i++) in[i] = (uint8_t)(i * 37 + 11);
    /* Keep index patterns bounded where the encoding requires (not needed
       for vector permutes, which mask), but avoid signalling float NaNs. */
    memset(out, 0, sizeof(out));
    evex_perm2(out, in);
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < (int)sizeof(out); i++) h = mix(h ^ out[i]);
    printf("evexperm2-h=%016llx\n", (unsigned long long)h);
    return (int)(h & 0xff);
}
