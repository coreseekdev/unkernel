// Packed VCVT* native oracle: the AVX (VEX) and AVX-512 (EVEX) integer/float
// conversions over normal/denormal/zero/inf/NaN patterns, the four MXCSR.RC
// modes and DAZ/FTZ. Prints the result bytes and final MXCSR so the native,
// interpreter and JIT runs can be diffed.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern void vconv(void *out, const void *in, int op, const uint32_t *mx);
extern void econv(void *out, const void *in, int op, const uint32_t *mx);
extern void lconv(void *out, const void *in, int op, const uint32_t *mx);

__asm__(
".text\n"
".globl vconv\n.type vconv,@function\n"
"vconv:\n"
"  ldmxcsr (%rcx)\n"
"  test %edx,%edx\n  je .Lv0\n"
"  cmp $1,%edx\n  je .Lv1\n"
"  cmp $2,%edx\n  je .Lv2\n"
"  cmp $3,%edx\n  je .Lv3\n"
"  cmp $4,%edx\n  je .Lv4\n"
"  cmp $5,%edx\n  je .Lv5\n"
"  cmp $6,%edx\n  je .Lv6\n"
"  cmp $7,%edx\n  je .Lv7\n"
"  cmp $8,%edx\n  je .Lv8\n"
"  cmp $9,%edx\n  je .Lv9\n"
"  cmp $10,%edx\n  je .Lv10\n"
"  cmp $11,%edx\n  je .Lv11\n"
"  cmp $12,%edx\n  je .Lv12\n"
"  cmp $13,%edx\n  je .Lv13\n"
"  cmp $14,%edx\n  je .Lv14\n"
"  jmp .Lv15\n"
".Lv0:\n  vmovdqu (%rsi),%ymm1\n  vcvtdq2ps %ymm1,%ymm0\n  vmovdqu %ymm0,(%rdi)\n  jmp .Lvout\n"
".Lv1:\n  vmovdqu (%rsi),%ymm1\n  vcvtps2dq %ymm1,%ymm0\n  vmovdqu %ymm0,(%rdi)\n  jmp .Lvout\n"
".Lv2:\n  vmovdqu (%rsi),%ymm1\n  vcvttps2dq %ymm1,%ymm0\n  vmovdqu %ymm0,(%rdi)\n  jmp .Lvout\n"
".Lv3:\n  vmovdqu (%rsi),%xmm1\n  vcvtps2pd %xmm1,%ymm0\n  vmovdqu %ymm0,(%rdi)\n  jmp .Lvout\n"
".Lv4:\n  vmovdqu (%rsi),%ymm1\n  vcvtpd2ps %ymm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Lvout\n"
".Lv5:\n  vmovdqu (%rsi),%xmm1\n  vcvtdq2pd %xmm1,%ymm0\n  vmovdqu %ymm0,(%rdi)\n  jmp .Lvout\n"
".Lv6:\n  vmovdqu (%rsi),%ymm1\n  vcvtpd2dq %ymm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Lvout\n"
".Lv7:\n  vmovdqu (%rsi),%ymm1\n  vcvttpd2dq %ymm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Lvout\n"
".Lv8:\n  vmovdqu (%rsi),%xmm1\n  vcvtdq2ps %xmm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Lvout\n"
".Lv9:\n  vmovdqu (%rsi),%xmm1\n  vcvtps2dq %xmm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Lvout\n"
".Lv10:\n  vmovdqu (%rsi),%xmm1\n  vcvttps2dq %xmm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Lvout\n"
".Lv11:\n  vmovdqu (%rsi),%xmm1\n  vcvtps2pd %xmm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Lvout\n"
".Lv12:\n  vmovdqu (%rsi),%xmm1\n  vcvtpd2ps %xmm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Lvout\n"
".Lv13:\n  vmovdqu (%rsi),%xmm1\n  vcvtdq2pd %xmm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Lvout\n"
".Lv14:\n  vmovdqu (%rsi),%xmm1\n  vcvtpd2dq %xmm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Lvout\n"
".Lv15:\n  vmovdqu (%rsi),%xmm1\n  vcvttpd2dq %xmm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Lvout\n"
".Lvout:\n  stmxcsr 64(%rdi)\n  ret\n.size vconv,.-vconv\n"
".globl econv\n.type econv,@function\n"
"econv:\n"
"  ldmxcsr (%rcx)\n"
"  test %edx,%edx\n  je .Le0\n"
"  cmp $1,%edx\n  je .Le1\n"
"  cmp $2,%edx\n  je .Le2\n"
"  cmp $3,%edx\n  je .Le3\n"
"  cmp $4,%edx\n  je .Le4\n"
"  cmp $5,%edx\n  je .Le5\n"
"  cmp $6,%edx\n  je .Le6\n"
"  cmp $7,%edx\n  je .Le7\n"
"  cmp $8,%edx\n  je .Le8\n"
"  cmp $9,%edx\n  je .Le9\n"
"  cmp $10,%edx\n  je .Le10\n"
"  cmp $11,%edx\n  je .Le11\n"
"  cmp $12,%edx\n  je .Le12\n"
"  cmp $13,%edx\n  je .Le13\n"
"  cmp $14,%edx\n  je .Le14\n"
"  jmp .Le15\n"
".Le0:\n  vmovdqu32 (%rsi),%zmm1\n  vcvtdq2ps %zmm1,%zmm0\n  vmovdqu32 %zmm0,(%rdi)\n  jmp .Leout\n"
".Le1:\n  vmovdqu32 (%rsi),%zmm1\n  vcvtps2dq %zmm1,%zmm0\n  vmovdqu32 %zmm0,(%rdi)\n  jmp .Leout\n"
".Le2:\n  vmovdqu32 (%rsi),%zmm1\n  vcvttps2dq %zmm1,%zmm0\n  vmovdqu32 %zmm0,(%rdi)\n  jmp .Leout\n"
".Le3:\n  vmovdqu (%rsi),%ymm1\n  vcvtps2pd %ymm1,%zmm0\n  vmovdqu64 %zmm0,(%rdi)\n  jmp .Leout\n"
".Le4:\n  vmovdqu64 (%rsi),%zmm1\n  vcvtpd2ps %zmm1,%ymm0\n  vmovdqu %ymm0,(%rdi)\n  jmp .Leout\n"
".Le5:\n  vmovdqu (%rsi),%ymm1\n  vcvtdq2pd %ymm1,%zmm0\n  vmovdqu64 %zmm0,(%rdi)\n  jmp .Leout\n"
".Le6:\n  vmovdqu64 (%rsi),%zmm1\n  vcvtpd2dq %zmm1,%ymm0\n  vmovdqu %ymm0,(%rdi)\n  jmp .Leout\n"
".Le7:\n  vmovdqu64 (%rsi),%zmm1\n  vcvttpd2dq %zmm1,%ymm0\n  vmovdqu %ymm0,(%rdi)\n  jmp .Leout\n"
".Le8:\n  vmovdqu64 (%rsi),%zmm1\n  vcvtqq2ps %zmm1,%ymm0\n  vmovdqu %ymm0,(%rdi)\n  jmp .Leout\n"
".Le9:\n  vmovdqu64 (%rsi),%zmm1\n  vcvtqq2pd %zmm1,%zmm0\n  vmovdqu64 %zmm0,(%rdi)\n  jmp .Leout\n"
".Le10:\n  vmovdqu (%rsi),%ymm1\n  vcvtps2qq %ymm1,%zmm0\n  vmovdqu64 %zmm0,(%rdi)\n  jmp .Leout\n"
".Le11:\n  vmovdqu64 (%rsi),%zmm1\n  vcvtpd2qq %zmm1,%zmm0\n  vmovdqu64 %zmm0,(%rdi)\n  jmp .Leout\n"
".Le12:\n  vmovdqu32 (%rsi),%zmm1\n  vcvtudq2ps %zmm1,%zmm0\n  vmovdqu32 %zmm0,(%rdi)\n  jmp .Leout\n"
".Le13:\n  vmovdqu (%rsi),%ymm1\n  vcvtudq2pd %ymm1,%zmm0\n  vmovdqu64 %zmm0,(%rdi)\n  jmp .Leout\n"
".Le14:\n  vmovdqu32 (%rsi),%zmm1\n  vcvtps2udq %zmm1,%zmm0\n  vmovdqu32 %zmm0,(%rdi)\n  jmp .Leout\n"
".Le15:\n  vmovdqu64 (%rsi),%zmm1\n  vcvtpd2udq %zmm1,%ymm0\n  vmovdqu %ymm0,(%rdi)\n  jmp .Leout\n"
".Leout:\n  stmxcsr 64(%rdi)\n  ret\n.size econv,.-econv\n"
".globl lconv\n.type lconv,@function\n"
"lconv:\n"
"  ldmxcsr (%rcx)\n"
"  test %edx,%edx\n  je .Ll0\n"
"  cmp $1,%edx\n  je .Ll1\n"
"  cmp $2,%edx\n  je .Ll2\n"
"  cmp $3,%edx\n  je .Ll3\n"
"  cmp $4,%edx\n  je .Ll4\n"
"  cmp $5,%edx\n  je .Ll5\n"
"  cmp $6,%edx\n  je .Ll6\n"
"  jmp .Ll7\n"
".Ll0:\n  vmovdqu (%rsi),%xmm1\n  cvtdq2ps %xmm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Llout\n"
".Ll1:\n  vmovdqu (%rsi),%xmm1\n  cvtps2dq %xmm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Llout\n"
".Ll2:\n  vmovdqu (%rsi),%xmm1\n  cvttps2dq %xmm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Llout\n"
".Ll3:\n  vmovdqu (%rsi),%xmm1\n  cvtps2pd %xmm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Llout\n"
".Ll4:\n  vmovdqu (%rsi),%xmm1\n  cvtpd2ps %xmm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Llout\n"
".Ll5:\n  vmovdqu (%rsi),%xmm1\n  cvtdq2pd %xmm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Llout\n"
".Ll6:\n  vmovdqu (%rsi),%xmm1\n  cvtpd2dq %xmm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Llout\n"
".Ll7:\n  vmovdqu (%rsi),%xmm1\n  cvttpd2dq %xmm1,%xmm0\n  vmovdqu %xmm0,(%rdi)\n  jmp .Llout\n"
".Llout:\n  stmxcsr 64(%rdi)\n  ret\n.size lconv,.-lconv\n"
);

static const uint32_t vals32[] = {
    0x00000000, // +0
    0x80000000, // -0
    0x3fc00000, // 1.5
    0xbfa00000, // -1.25
    0x40200000, // 2.5
    0x40400000, // 3.0
    0xc0400000, // -3.0
    0x4b000001, // 2^23 + 1
    0x4b800001, // 2^24 + 1
    0x4f000000, // 2^31
    0xcf000000, // -2^31
    0x4f000080, // 2^31 + 128
    0x7f7fffff, // max finite
    0x00800000, // min normal
    0x007fffff, // max denormal
    0x00000001, // min denormal
    0x7f800000, // +inf
    0xff800000, // -inf
    0x7fc00001, // qNaN
    0x7f800001, // sNaN
    0x7fffffff, // i32 max
    0x80000000, // i32 min
    0x00ffffff, // 2^24 - 1
    0x01000001, // 2^24 + 1
};

static const uint64_t vals64[] = {
    0x0000000000000000ULL, // +0
    0x8000000000000000ULL, // -0
    0x3ff8000000000000ULL, // 1.5
    0xbff4000000000000ULL, // -1.25
    0x4004000000000000ULL, // 2.5
    0x4008000000000000ULL, // 3.0
    0xc008000000000000ULL, // -3.0
    0x4340000000000001ULL, // 2^53 + 1
    0x43e0000000000000ULL, // 2^63
    0x7fefffffffffffffULL, // max finite
    0x0010000000000000ULL, // min normal
    0x000fffffffffffffULL, // max denormal
    0x0000000000000001ULL, // min denormal
    0x7ff0000000000000ULL, // +inf
    0xfff0000000000000ULL, // -inf
    0x7ff8000000000001ULL, // qNaN
    0x7ff0000000000001ULL, // sNaN
    0x7fffffffffffffffULL, // i64 max
    0x8000000000000000ULL, // i64 min
    0xffffffffffffffffULL, // u64 max
    0x0020000000000000ULL, // 2^-1022 * 2
};

static const uint32_t mxvals[] = {
    0x1f80, 0x1f80 | (1 << 13), 0x1f80 | (2 << 13), 0x1f80 | (3 << 13),
    0x1f80 | 0x40, 0x1f80 | 0x8000, 0x1f80 | 0x8040,
    0x1f80 | (1 << 13) | 0x8040, 0x1f80 | (2 << 13) | 0x8040,
    0x1f80 | (3 << 13) | 0x8040,
};

static const int vsrc_e[16] = { 4, 4, 4, 4, 8, 4, 8, 8, 4, 4, 4, 4, 8, 4, 8, 8 };
static const int esrc_e[16] = { 4, 4, 4, 4, 8, 4, 8, 8, 8, 8, 4, 8, 4, 4, 4, 8 };
static const int lsrc_e[8] = { 4, 4, 4, 4, 8, 4, 8, 8 };

static void fill(uint8_t *in, int e, int pat) {
    if (e == 4) {
        const int n = (int)(sizeof(vals32) / sizeof(vals32[0]));
        for (int k = 0; k < 16; k++) {
            uint32_t x = vals32[(pat * 5 + k) % n];
            memcpy(in + 4 * k, &x, 4);
        }
    } else {
        const int n = (int)(sizeof(vals64) / sizeof(vals64[0]));
        for (int k = 0; k < 8; k++) {
            uint64_t x = vals64[(pat * 5 + k) % n];
            memcpy(in + 8 * k, &x, 8);
        }
    }
}

static uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

int main(void) {
    uint8_t in[64], out[80];
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int f = 0; f < 3; f++) {
        const int nops = f == 2 ? 8 : 16;
        for (int op = 0; op < nops; op++) {
            const int se = f == 0 ? vsrc_e[op] : (f == 1 ? esrc_e[op] : lsrc_e[op]);
            for (int pat = 0; pat < 6; pat++) {
                fill(in, se, pat);
                for (int m = 0; m < (int)(sizeof(mxvals) / sizeof(mxvals[0])); m++) {
                    memset(out, 0, sizeof(out));
                    if (f == 1) econv(out, in, op, &mxvals[m]);
                    else if (f == 2) lconv(out, in, op, &mxvals[m]);
                    else vconv(out, in, op, &mxvals[m]);
#ifdef VERBOSE
                    printf("%c %d %d %08x", f == 0 ? 'v' : (f == 1 ? 'e' : 'l'), op, pat, mxvals[m]);
                    for (int k = 0; k < 8; k++) {
                        uint64_t w;
                        memcpy(&w, out + 8 * k, 8);
                        printf(" %016llx", (unsigned long long)w);
                    }
                    uint32_t mo;
                    memcpy(&mo, out + 64, 4);
                    printf(" %08x\n", mo);
#endif
                    for (int k = 0; k < 68; k++) h = mix(h ^ out[k]);
                }
            }
        }
    }
#ifndef VERBOSE
    printf("cvt-h=%016llx\n", (unsigned long long)h);
#endif
    return (int)(h & 0xff);
}
