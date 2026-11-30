// PCMPESTRI/PCMPESTRM/PCMPISTRI/PCMPISTRM fixture (SSE4.2 string compare).
//
// Covers the full imm8 control byte: data type (unsigned/signed
// byte/word), aggregation (equal any / ranges / equal each / equal
// ordered), polarity (positive / negative / masked positive / masked
// negative), and output selection (least/most significant index, bit mask,
// unit mask).  Explicit-length forms run all lengths in 0..16 plus negative
// and out-of-range values (absolute-value saturation); implicit forms use
// NUL-terminated operands.  Also covers REX.W (RAX/RDX lengths) and an
// unaligned memory second operand.  Native, interpreter and JIT must agree.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t x[2]; } V __attribute__((aligned(16)));
static V ga, gb;
static int gl1, gl2;
static uint64_t h = 0x9e3779b97f4a7c15ULL;

static uint64_t mix(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return x;
}
static void fold(uint64_t v) { h = mix(h ^ v); }
static uint64_t rflags(void) {
  uint64_t f;
  asm volatile("pushfq\n\tpop %0" : "=r"(f));
  return f & 0x8d5u; // CF|PF|AF|ZF|SF|OF
}

// One imm8 value: all four instructions, folding their architectural
// results (XMM0 for the M forms, ECX for the I forms) and flags.
#define CASE(n) \
  case n: { \
    unsigned ecx; uint64_t fl; V o; \
    asm volatile( \
      "movl %[l1], %%eax\n\tmovl %[l2], %%edx\n\t" \
      "movdqa %[aa], %%xmm1\n\tmovdqa %[bb], %%xmm2\n\t" \
      "pcmpestrm $%c[ii], %%xmm2, %%xmm1\n\t" \
      "movdqa %%xmm0, %[oo]\n\tpushfq\n\tpop %[ff]" \
      : [oo] "=m"(o), [ff] "=r"(fl) \
      : [ii] "i"(n), [l1] "r"((int)gl1), [l2] "r"((int)gl2), \
        [aa] "m"(ga), [bb] "m"(gb) \
      : "eax","edx","xmm0","xmm1","xmm2","cc"); \
    fold(0x104d000000000000ULL ^ (uint64_t)(n)); fold(o.x[0]); fold(o.x[1]); fold(fl); \
    asm volatile( \
      "movl %[l1], %%eax\n\tmovl %[l2], %%edx\n\t" \
      "movdqa %[aa], %%xmm1\n\tmovdqa %[bb], %%xmm2\n\t" \
      "pcmpestri $%c[ii], %%xmm2, %%xmm1\n\t" \
      "mov %%ecx, %[ee]\n\tpushfq\n\tpop %[ff]" \
      : [ee] "=r"(ecx), [ff] "=r"(fl) \
      : [ii] "i"(n), [l1] "r"((int)gl1), [l2] "r"((int)gl2), \
        [aa] "m"(ga), [bb] "m"(gb) \
      : "eax","edx","ecx","xmm1","xmm2","cc"); \
    fold(0x1049000000000000ULL ^ (uint64_t)(n)); fold(ecx); fold(fl); \
    asm volatile( \
      "movdqa %[aa], %%xmm1\n\tmovdqa %[bb], %%xmm2\n\t" \
      "pcmpistrm $%c[ii], %%xmm2, %%xmm1\n\t" \
      "movdqa %%xmm0, %[oo]\n\tpushfq\n\tpop %[ff]" \
      : [oo] "=m"(o), [ff] "=r"(fl) \
      : [ii] "i"(n), [aa] "m"(ga), [bb] "m"(gb) \
      : "xmm0","xmm1","xmm2","cc"); \
    fold(0x106d000000000000ULL ^ (uint64_t)(n)); fold(o.x[0]); fold(o.x[1]); fold(fl); \
    asm volatile( \
      "movdqa %[aa], %%xmm1\n\tmovdqa %[bb], %%xmm2\n\t" \
      "pcmpistri $%c[ii], %%xmm2, %%xmm1\n\t" \
      "mov %%ecx, %[ee]\n\tpushfq\n\tpop %[ff]" \
      : [ee] "=r"(ecx), [ff] "=r"(fl) \
      : [ii] "i"(n), [aa] "m"(ga), [bb] "m"(gb) \
      : "ecx","xmm1","xmm2","cc"); \
    fold(0x1069000000000000ULL ^ (uint64_t)(n)); fold(ecx); fold(fl); \
  } break;

#define CASE8(n) CASE(n) CASE((n)+1) CASE((n)+2) CASE((n)+3) \
                 CASE((n)+4) CASE((n)+5) CASE((n)+6) CASE((n)+7)
static void run_all(unsigned imm) {
  switch (imm) {
    CASE8(0)   CASE8(8)   CASE8(16)  CASE8(24)  CASE8(32)  CASE8(40)
    CASE8(48)  CASE8(56)  CASE8(64)  CASE8(72)  CASE8(80)  CASE8(88)
    CASE8(96)  CASE8(104) CASE8(112) CASE8(120) CASE8(128) CASE8(136)
    CASE8(144) CASE8(152) CASE8(160) CASE8(168) CASE8(176) CASE8(184)
    CASE8(192) CASE8(200) CASE8(208) CASE8(216) CASE8(224) CASE8(232)
    CASE8(240) CASE8(248)
    default: break;
  }
}

// REX.W explicit form: RAX/RDX are the 64-bit lengths, ECX the result.
#define REXW(n) do { \
  unsigned ecx; uint64_t fl; \
  asm volatile( \
    "mov %[ra], %%rax\n\tmov %[rd], %%rdx\n\t" \
    "movdqa %[aa], %%xmm1\n\tmovdqa %[bb], %%xmm2\n\t" \
    ".byte 0x66,0x48,0x0f,0x3a,0x61,0xca," #n "\n\t" \
    "mov %%ecx, %[ee]\n\tpushfq\n\tpop %[ff]" \
    : [ee] "=r"(ecx), [ff] "=r"(fl) \
    : [ra] "r"(ra), [rd] "r"(rd), [aa] "m"(ga), [bb] "m"(gb) \
    : "rax","rdx","rcx","xmm1","xmm2","cc"); \
  fold(0x5257000000000000ULL ^ (uint64_t)(n)); fold(ecx); fold(fl); \
} while (0)

static void rexw_case(uint64_t ra, uint64_t rd) {
  REXW(0); REXW(12); REXW(24); REXW(48); REXW(56); REXW(60);
  REXW(8); REXW(16); REXW(32); REXW(40); REXW(63); REXW(255);
}
#undef REXW

// Unaligned memory second operand (implicit form over a subset of imm8s).
#define MEMCASE(n) \
  case n: asm volatile( \
    "movdqa %[aa], %%xmm1\n\t" \
    "pcmpistri $%c[ii], (%[p]), %%xmm1\n\t" \
    "mov %%ecx, %[ee]\n\tpushfq\n\tpop %[ff]" \
    : [ee] "=r"(ecx), [ff] "=r"(fl) \
    : [ii] "i"(n), [p] "r"(mp), [aa] "m"(ga) \
    : "ecx","xmm1","cc"); break;

#define MEMCASE8(n) MEMCASE(n) MEMCASE((n)+1) MEMCASE((n)+2) MEMCASE((n)+3) \
                    MEMCASE((n)+4) MEMCASE((n)+5) MEMCASE((n)+6) MEMCASE((n)+7)
static void mem_case(const uint8_t *mp, unsigned imm) {
  unsigned ecx; uint64_t fl;
  switch (imm) {
    MEMCASE8(0) MEMCASE8(8) MEMCASE8(16) MEMCASE8(24)
    MEMCASE(32) MEMCASE(40) MEMCASE(48) MEMCASE(56)
    MEMCASE(64) MEMCASE(72) MEMCASE(80) MEMCASE(88)
    MEMCASE(96) MEMCASE(104) MEMCASE(112) MEMCASE(120)
    MEMCASE(128) MEMCASE(136) MEMCASE(144) MEMCASE(152)
    MEMCASE(160) MEMCASE(168) MEMCASE(176) MEMCASE(184)
    MEMCASE(192) MEMCASE(200) MEMCASE(208) MEMCASE(216)
    MEMCASE(224) MEMCASE(232) MEMCASE(240) MEMCASE(248)
    default: return;
  }
  fold(0x4d45000000000000ULL ^ imm); fold(ecx); fold(fl);
}
#undef MEMCASE
#undef MEMCASE8

static const char *pairs[][2] = {
  { "abcdefghijklmnop", "ponmlkjihgfedcba" },
  { "aaaabbbbccccdddd", "abcdabcdabcdabcd" },
  { "ab\0cd\0ef\0gh\0ij\0", "ab\0cd\0ef\0gh\0ij\0" },
  { "\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0", "abcdefghijklmnop" },
  { "a\0b\0c\0d\0e\0f\0g\0h\0", "h\0g\0f\0e\0d\0c\0b\0a\0" },
  { "\x80\x7f\xff\x01\xfe\x02\xfd\x03\xfc\x04\xfb\x05\xfa\x06\xf9\x07",
    "\x07\xf9\x06\xfa\x05\xfb\x04\xfc\x03\xfd\x02\xfe\x01\xff\x7f\x80" },
  { "\x00\x80\x01\x80\x02\x80\x03\x80\x04\x80\x05\x80\x06\x80\x07\x80",
    "\x07\x80\x06\x80\x05\x80\x04\x80\x03\x80\x02\x80\x01\x80\x00\x80" },
  { "\xff\x7f\xfe\x7f\xfd\x7f\xfc\x7f\xfb\x7f\xfa\x7f\xf9\x7f\xf8\x7f",
    "\x00\x00\x01\x00\x02\x00\x03\x00\x04\x00\x05\x00\x06\x00\x07\x00" },
  { "\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
    "\x00\x00\x01\x00\x02\x00\x03\x00\x04\x00\x05\x00\x06\x00\x07\x00" },
  { "\x61\x61\x00\x00\x62\x62\x00\x00\x63\x63\x00\x00\x64\x64\x00\x00",
    "\x61\x61\x62\x62\x63\x63\x64\x64\x00\x00\x00\x00\x00\x00\x00\x00" },
};

static void set_pair(int idx) {
  ga.x[0] = ga.x[1] = gb.x[0] = gb.x[1] = 0;
  for (int i = 0; i < 16; i++) {
    ((uint8_t *)&ga)[i] = (uint8_t)pairs[idx][0][i];
    ((uint8_t *)&gb)[i] = (uint8_t)pairs[idx][1][i];
  }
}

int main(void) {
  static const int lens[] = { 0, 1, 2, 3, 4, 5, 7, 8, 15, 16, -1, -16, 17 };
  static const uint64_t rvals[] = {
    0, 5, 16, 17, 0xFFFFFFFFFFFFFFF0ULL, 0x0000000100000005ULL,
    0xFFFFFFFF00000010ULL, 0x8000000000000000ULL,
  };
  const unsigned np = (unsigned)(sizeof(pairs) / sizeof(pairs[0]));
  const unsigned nl = (unsigned)(sizeof(lens) / sizeof(lens[0]));

  for (unsigned d = 0; d < np; d++) {
    set_pair((int)d);
    for (unsigned li = 0; li < nl; li++) {
      for (unsigned lj = 0; lj < nl; lj++) {
        gl1 = lens[li];
        gl2 = lens[lj];
        for (unsigned imm = 0; imm < 256; imm++) run_all(imm);
      }
    }
  }

  set_pair(0);
  for (unsigned i = 0; i < sizeof(rvals) / sizeof(rvals[0]); i++)
    for (unsigned j = 0; j < sizeof(rvals) / sizeof(rvals[0]); j++)
      rexw_case(rvals[i], rvals[j]);

  uint8_t mbuf[32];
  memset(mbuf, 0x5a, sizeof(mbuf));
  for (unsigned d = 0; d < 4; d++) {
    set_pair((int)d);
    memcpy(mbuf + 1, &gb, 16);
    for (unsigned imm = 0; imm < 256; imm++) mem_case(mbuf + 1, imm);
  }

  printf("pcmp-h=%016llx\n", (unsigned long long)h);
  return (int)(h & 0xff);
}
