// x87 arithmetic oracle: FADD/FSUB/FMUL/FDIV across FCW.RC (RNE/RDN/RUP/RTZ),
// normal/denormal/zero/inf/NaN and overflow/underflow boundaries.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct __attribute__((packed)) { uint64_t lo; uint16_t hi; } F80;
typedef struct __attribute__((packed)) { uint64_t lo; uint16_t hi; } F80Out;

extern uint16_t x87op(void *out, const void *a, const void *b, int op, const uint16_t *cw);

__asm__(
".text\n.globl x87op\n.type x87op,@function\n"
"x87op:\n"
"  sub $8, %rsp\n"
"  fldcw (%r8)\n"
"  fnclex\n"
"  test %ecx, %ecx\n  je 1f\n"
"  cmp $1, %ecx\n  je 2f\n"
"  cmp $2, %ecx\n  je 3f\n"
"  fldt (%rsi)\n  fldt (%rdx)\n  fdivp %st, %st(1)\n  jmp 9f\n"
"1: fldt (%rsi)\n  fldt (%rdx)\n  faddp %st, %st(1)\n  jmp 9f\n"
"2: fldt (%rsi)\n  fldt (%rdx)\n  fsubp %st, %st(1)\n  jmp 9f\n"
"3: fldt (%rsi)\n  fldt (%rdx)\n  fmulp %st, %st(1)\n  jmp 9f\n"
"9:\n"
"  fstpt (%rdi)\n"
"  fnstsw %ax\n"
"  add $8, %rsp\n"
"  ret\n.size x87op,.-x87op\n"
);

static uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

static F80 vals[] = {
    {0x8000000000000000ULL, 0x3fff}, // 1.0
    {0xc000000000000000ULL, 0x3fff}, // 1.5
    {0x8000000000000000ULL, 0x4000}, // 2.0
    {0xc000000000000000ULL, 0x4000}, // 3.0
    {0xa000000000000000ULL, 0x4002}, // 10.0
    {0x8000000000000000ULL, 0xbfff}, // -1.0
    {0xc000000000000000ULL, 0xbfff}, // -1.5
    {0xaaaaaaaaaaaaaaabULL, 0x3ffd}, // ~1/3
    {0xffffffffffffffffULL, 0x7ffe}, // max finite
    {0xffffffffffffffffULL, 0xfffe}, // -max finite
    {0x8000000000000000ULL, 0x0001}, // min normal
    {0x0000000000000001ULL, 0x0000}, // min denormal
    {0x0000000000000003ULL, 0x0000}, // 3 * min denormal
    {0x0000000000000000ULL, 0x0000}, // +0
    {0x0000000000000000ULL, 0x8000}, // -0
    {0x8000000000000000ULL, 0x7fff}, // +inf
    {0x8000000000000000ULL, 0xffff}, // -inf
    {0xc000000000000001ULL, 0x7fff}, // qNaN
    {0x8000000000000001ULL, 0x7fff}, // sNaN
    {0x8000000000000000ULL, 0x7ffe}, // 2^16383
    {0x8000000000000001ULL, 0x3fff}, // 1 + ulp
    {0x8000000000000000ULL, 0x3fbf}, // 2^-64
    {0x8000000000000000ULL, 0x3fbe}, // 2^-65
    {0x8000000000000000ULL, 0x3ffe}, // 0.5
};

int main(void) {
    const int n = (int)(sizeof(vals) / sizeof(vals[0]));
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    uint16_t cw;
    F80Out o;
    for (int rc = 0; rc < 4; rc++) {
        cw = (uint16_t)((0x037f & ~0x0c00) | (rc << 10));
        for (int op = 0; op < 4; op++) {
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    memset(&o, 0, sizeof(o));
                    uint16_t sw = x87op(&o, &vals[i], &vals[j], op, &cw);
#ifdef VERBOSE
                    printf("%d %d %d %d %016llx %04x %04x\n", rc, op, i, j,
                        (unsigned long long)o.lo, o.hi, sw);
#endif
                    h = mix(h ^ ((uint64_t)o.lo * 0x100000001b3ULL + o.hi + sw));
                }
            }
        }
    }
#ifndef VERBOSE
    printf("x87arith-h=%016llx\n", (unsigned long long)h);
#endif
    return (int)(h & 0xff);
}
