// Packed-FP NaN payload/sign oracle: qNaN/sNaN payloads in both operand
// orders, sNaN quieting + IE, MIN/MAX second-operand rule, and the
// negative "real indefinite" QNaN for invalid operations.  Results are
// hashed WITHOUT normalizing NaN payload/sign bits.
#include <stdint.h>
#include <stdio.h>

static uint32_t mxs;
static uint64_t hseed = 0x9e3779b97f4a7c15ULL;

static uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

#define DEF32(name, insn) \
static uint32_t name(uint32_t a, uint32_t b) { uint32_t r; \
  __asm__ volatile("movd %2,%%xmm0\n movd %3,%%xmm1\n " insn " %%xmm1,%%xmm0\n movd %%xmm0,%0\n stmxcsr %1" \
    : "=r"(r), "+m"(mxs) : "r"(a), "r"(b) : "xmm0", "xmm1"); return r; }
#define DEF32U(name, insn) \
static uint32_t name(uint32_t a) { uint32_t r; \
  __asm__ volatile("movd %2,%%xmm0\n " insn " %%xmm0,%%xmm0\n movd %%xmm0,%0\n stmxcsr %1" \
    : "=r"(r), "+m"(mxs) : "r"(a) : "xmm0"); return r; }
#define DEF64(name, insn) \
static uint64_t name(uint64_t a, uint64_t b) { uint64_t r; \
  __asm__ volatile("movq %2,%%xmm0\n movq %3,%%xmm1\n " insn " %%xmm1,%%xmm0\n movq %%xmm0,%0\n stmxcsr %1" \
    : "=r"(r), "+m"(mxs) : "r"(a), "r"(b) : "xmm0", "xmm1"); return r; }
#define DEF64U(name, insn) \
static uint64_t name(uint64_t a) { uint64_t r; \
  __asm__ volatile("movq %2,%%xmm0\n " insn " %%xmm0,%%xmm0\n movq %%xmm0,%0\n stmxcsr %1" \
    : "=r"(r), "+m"(mxs) : "r"(a) : "xmm0"); return r; }
#define DEFV32(name, insn) \
static uint32_t name(uint32_t a, uint32_t b) { uint32_t r; \
  __asm__ volatile("movd %2,%%xmm1\n movd %3,%%xmm2\n " insn " %%xmm2,%%xmm1,%%xmm0\n movd %%xmm0,%0\n stmxcsr %1" \
    : "=r"(r), "+m"(mxs) : "r"(a), "r"(b) : "xmm0", "xmm1", "xmm2"); return r; }
#define DEFE32(name, insn) \
static uint32_t name(uint32_t a, uint32_t b) { uint32_t r; \
  __asm__ volatile("vpbroadcastd %2,%%zmm1\n vpbroadcastd %3,%%zmm2\n " insn " %%zmm2,%%zmm1,%%zmm0\n vmovd %%xmm0,%0\n stmxcsr %1" \
    : "=r"(r), "+m"(mxs) : "r"(a), "r"(b) : "zmm0", "zmm1", "zmm2"); return r; }
#define DEFE32U(name, insn) \
static uint32_t name(uint32_t a) { uint32_t r; \
  __asm__ volatile("vpbroadcastd %2,%%zmm1\n " insn " %%zmm1,%%zmm0\n vmovd %%xmm0,%0\n stmxcsr %1" \
    : "=r"(r), "+m"(mxs) : "r"(a) : "zmm0", "zmm1"); return r; }
#define DEFE64(name, insn) \
static uint64_t name(uint64_t a, uint64_t b) { uint64_t r; \
  __asm__ volatile("vpbroadcastq %2,%%zmm1\n vpbroadcastq %3,%%zmm2\n " insn " %%zmm2,%%zmm1,%%zmm0\n vmovq %%xmm0,%0\n stmxcsr %1" \
    : "=r"(r), "+m"(mxs) : "r"(a), "r"(b) : "zmm0", "zmm1", "zmm2"); return r; }
#define DEFE64U(name, insn) \
static uint64_t name(uint64_t a) { uint64_t r; \
  __asm__ volatile("vpbroadcastq %2,%%zmm1\n " insn " %%zmm1,%%zmm0\n vmovq %%xmm0,%0\n stmxcsr %1" \
    : "=r"(r), "+m"(mxs) : "r"(a) : "zmm0", "zmm1"); return r; }

DEF32(s32_add, "addps") DEF32(s32_sub, "subps") DEF32(s32_mul, "mulps")
DEF32(s32_div, "divps") DEF32(s32_min, "minps") DEF32(s32_max, "maxps")
DEF32U(s32_sqrt, "sqrtps")
DEF64(s64_add, "addpd") DEF64(s64_sub, "subpd") DEF64(s64_mul, "mulpd")
DEF64(s64_div, "divpd") DEF64(s64_min, "minpd") DEF64(s64_max, "maxpd")
DEF64U(s64_sqrt, "sqrtpd")
DEFV32(v32_add, "vaddps") DEFV32(v32_min, "vminps") DEFV32(v32_max, "vmaxps")
static uint32_t v32_sqrt(uint32_t a) { uint32_t r;
  __asm__ volatile("movd %2,%%xmm1\n vsqrtps %%xmm1,%%xmm0\n movd %%xmm0,%0\n stmxcsr %1"
    : "=r"(r), "+m"(mxs) : "r"(a) : "xmm0", "xmm1"); return r; }
DEFE32(e32_add, "vaddps") DEFE32(e32_sub, "vsubps") DEFE32(e32_mul, "vmulps")
DEFE32(e32_div, "vdivps") DEFE32(e32_min, "vminps") DEFE32(e32_max, "vmaxps")
DEFE32U(e32_sqrt, "vsqrtps")
DEFE64(e64_add, "vaddpd") DEFE64(e64_min, "vminpd") DEFE64(e64_max, "vmaxpd")
DEFE64U(e64_sqrt, "vsqrtpd")
/* masked EVEX and SAE */
static uint32_t e32_add_mask(uint32_t a, uint32_t b) { uint32_t r; uint32_t k = 0xffff;
  __asm__ volatile("kmovw %4,%%k1\n vpbroadcastd %2,%%zmm1\n vpbroadcastd %3,%%zmm2\n vaddps %%zmm2,%%zmm1,%%zmm0%{%%k1%}%{z%}\n vmovd %%xmm0,%0\n stmxcsr %1"
    : "=r"(r), "+m"(mxs) : "r"(a), "r"(b), "r"(k) : "zmm0", "zmm1", "zmm2", "k1"); return r; }
static uint32_t e32_add_sae(uint32_t a, uint32_t b) { uint32_t r;
  __asm__ volatile("vpbroadcastd %2,%%zmm1\n vpbroadcastd %3,%%zmm2\n vaddps %{rn-sae%}, %%zmm2,%%zmm1,%%zmm0\n vmovd %%xmm0,%0\n stmxcsr %1"
    : "=r"(r), "+m"(mxs) : "r"(a), "r"(b) : "zmm0", "zmm1", "zmm2"); return r; }
static uint32_t e32_mul_sae(uint32_t a, uint32_t b) { uint32_t r;
  __asm__ volatile("vpbroadcastd %2,%%zmm1\n vpbroadcastd %3,%%zmm2\n vmulps %{rn-sae%}, %%zmm2,%%zmm1,%%zmm0\n vmovd %%xmm0,%0\n stmxcsr %1"
    : "=r"(r), "+m"(mxs) : "r"(a), "r"(b) : "zmm0", "zmm1", "zmm2"); return r; }
static uint32_t e32_sqrt_sae(uint32_t a) { uint32_t r;
  __asm__ volatile("vpbroadcastd %2,%%zmm1\n vsqrtps %{rn-sae%}, %%zmm1,%%zmm0\n vmovd %%xmm0,%0\n stmxcsr %1"
    : "=r"(r), "+m"(mxs) : "r"(a) : "zmm0", "zmm1"); return r; }

static void mix32(uint32_t r) { hseed = mix(hseed ^ r); hseed = mix(hseed ^ mxs); }
static void mix64(uint64_t r) { hseed = mix(hseed ^ r); hseed = mix(hseed ^ mxs); }

int main(void) {
    const uint32_t q1 = 0x7fc00001u, q2 = 0x7fc0beefu, q1n = 0xffc00001u;
    const uint32_t s1 = 0x7f800001u, s2 = 0x7fbfffffu, s1n = 0xff800001u;
    const uint32_t inf = 0x7f800000u, ninf = 0xff800000u, zero = 0;
    const uint32_t p32[][2] = {
        {q1,q2},{q2,q1},{s1,q2},{q2,s1},{s1,s2},{s1n,q2},{q1n,q2},
        {q1,s2},{s2,q1},{inf,ninf},{ninf,inf},{inf,zero},{zero,zero},
        {zero,inf},{inf,inf},{0x3f800000u,0xbf800000u},{0xbf800000u,0x3f800000u},{0x7f7fffffu,0x7f7fffffu},
    };
    const uint64_t q1d = 0x7ff8000000000001ULL, q2d = 0x7ff8beefdeadbeefULL;
    const uint64_t s1d = 0x7ff0000000000001ULL, s2d = 0x7ff7ffffffffffffULL;
    const uint64_t s1nd = 0xfff0000000000001ULL;
    const uint64_t infd = 0x7ff0000000000000ULL, ninfd = 0xfff0000000000000ULL;
    const uint64_t p64[][2] = {
        {q1d,q2d},{q2d,q1d},{s1d,q2d},{q2d,s1d},{s1d,s2d},{s1nd,q2d},
        {infd,ninfd},{0,0},{infd,0},{0x3ff0000000000000ULL,0xbff0000000000000ULL},
    };
    for (unsigned i = 0; i < sizeof(p32)/sizeof(p32[0]); i++) {
        uint32_t a = p32[i][0], b = p32[i][1];
        mix32(s32_add(a,b)); mix32(s32_sub(a,b)); mix32(s32_mul(a,b)); mix32(s32_div(a,b));
        mix32(s32_min(a,b)); mix32(s32_max(a,b)); mix32(s32_sqrt(a));
        mix32(v32_add(a,b)); mix32(v32_min(a,b)); mix32(v32_max(a,b)); mix32(v32_sqrt(a));
        mix32(e32_add(a,b)); mix32(e32_sub(a,b)); mix32(e32_mul(a,b)); mix32(e32_div(a,b));
        mix32(e32_min(a,b)); mix32(e32_max(a,b)); mix32(e32_sqrt(a));
        mix32(e32_add_mask(a,b)); mix32(e32_add_sae(a,b)); mix32(e32_mul_sae(a,b));
        mix32(e32_sqrt_sae(a));
    }
    for (unsigned i = 0; i < sizeof(p64)/sizeof(p64[0]); i++) {
        uint64_t a = p64[i][0], b = p64[i][1];
        mix64(s64_add(a,b)); mix64(s64_sub(a,b)); mix64(s64_mul(a,b)); mix64(s64_div(a,b));
        mix64(s64_min(a,b)); mix64(s64_max(a,b)); mix64(s64_sqrt(a));
        mix64(e64_add(a,b)); mix64(e64_min(a,b)); mix64(e64_max(a,b)); mix64(e64_sqrt(a));
    }
    printf("nanpayload-h=%016llx mxs=%08x\n", (unsigned long long)hseed, mxs);
    return (int)(hseed & 0xff);
}
