// BMI1/BMI2 fixture: every instruction, 32- and 64-bit forms, edge values,
// memory/register sources and exact defined flags (CF/PF/AF/ZF/SF/OF).
// Native, interpreter and JIT must agree.
#include <stdint.h>
#include <string.h>
#include <stdio.h>

static uint64_t H = 0x9e3779b97f4a7c15ULL;
static uint64_t fl;
static uint64_t mix(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return x;
}
static void fold(uint64_t v) { H = mix(H ^ v); }
static void snap(void) { asm volatile("pushfq; pop %0" : "=r"(fl)); }
static void fflags(void) { fold(fl & 0x8d5u); }
static void setflags(void) { asm volatile("pushq $0x8d5; popfq" ::: "cc"); }

static const uint64_t vals[] = {
  0, 1, 2, 3, 0x8000000000000000ULL, 0xffffffffffffffffULL,
  0x123456789abcdef0ULL, 0x8000000000000001ULL, 0x00000000ffffffffULL,
  0xdeadbeefcafebabeULL,
};
#define NV ((int)(sizeof(vals) / sizeof(vals[0])))
static const uint64_t ctrls[] = { 0, 0x0808, 0x3f01, 0x4040, 0xffff, 0x00010001 };
#define NC ((int)(sizeof(ctrls) / sizeof(ctrls[0])))
static const uint64_t idxs[] = { 0, 1, 31, 32, 63, 64, 65, 0xff };
#define NI ((int)(sizeof(idxs) / sizeof(idxs[0])))

int main(void) {
  for (int i = 0; i < NV; i++) {
    uint64_t a = vals[i];
    uint32_t a32 = (uint32_t)a;
    for (int j = 0; j < NV; j++) {
      uint64_t b = vals[j];
      uint32_t b32 = (uint32_t)b;
      uint64_t d; uint32_t d32, lo32, hi32;
      // ANDN
      setflags(); asm volatile("andnq %2,%1,%0" : "=r"(d) : "r"(a), "r"(b) : "cc"); snap(); fold(d); fflags();
      setflags(); asm volatile("andnl %2,%1,%0" : "=r"(d32) : "r"(a32), "r"(b32) : "cc"); snap(); fold(d32); fflags();
      // PDEP/PEXT
      setflags(); asm volatile("pdepq %2,%1,%0" : "=r"(d) : "r"(a), "r"(b) : "cc"); snap(); fold(d); fflags();
      setflags(); asm volatile("pdepl %2,%1,%0" : "=r"(d32) : "r"(a32), "r"(b32) : "cc"); snap(); fold(d32); fflags();
      setflags(); asm volatile("pextq %2,%1,%0" : "=r"(d) : "r"(a), "r"(b) : "cc"); snap(); fold(d); fflags();
      setflags(); asm volatile("pextl %2,%1,%0" : "=r"(d32) : "r"(a32), "r"(b32) : "cc"); snap(); fold(d32); fflags();
      // MULX (RDX = a, source2 = b)
      { uint64_t mlo, mhi;
        setflags(); asm volatile("mulxq %2,%0,%1" : "=r"(mlo), "=r"(mhi) : "r"(b), "d"(a) : "cc");
        snap(); fold(mlo); fold(mhi); fflags(); }
      { uint32_t mlo, mhi;
        setflags(); asm volatile("mulxl %2,%0,%1" : "=r"(mlo), "=r"(mhi) : "r"(b32), "d"((uint32_t)a) : "cc");
        snap(); fold(mlo); fold(mhi); fflags(); }
    }
    // BLSI/BLSMSK/BLSR
    { uint64_t d; setflags(); asm volatile("blsiq %1,%0" : "=r"(d) : "r"(a) : "cc"); snap(); fold(d); fflags(); }
    { uint64_t d; setflags(); asm volatile("blsmskq %1,%0" : "=r"(d) : "r"(a) : "cc"); snap(); fold(d); fflags(); }
    { uint64_t d; setflags(); asm volatile("blsrq %1,%0" : "=r"(d) : "r"(a) : "cc"); snap(); fold(d); fflags(); }
    { uint32_t d; setflags(); asm volatile("blsil %1,%0" : "=r"(d) : "r"(a32) : "cc"); snap(); fold(d); fflags(); }
    { uint32_t d; setflags(); asm volatile("blsmskl %1,%0" : "=r"(d) : "r"(a32) : "cc"); snap(); fold(d); fflags(); }
    { uint32_t d; setflags(); asm volatile("blsrl %1,%0" : "=r"(d) : "r"(a32) : "cc"); snap(); fold(d); fflags(); }
    // BEXTR
    for (int c = 0; c < NC; c++) {
      uint64_t ctl = ctrls[c];
      uint64_t d; uint32_t d32;
      setflags(); asm volatile("bextrq %2,%1,%0" : "=r"(d) : "r"(a), "r"(ctl) : "cc"); snap(); fold(d); fflags();
      setflags(); asm volatile("bextrl %2,%1,%0" : "=r"(d32) : "r"(a32), "r"((uint32_t)ctl) : "cc"); snap(); fold(d32); fflags();
    }
    // BZHI
    for (int c = 0; c < NI; c++) {
      uint64_t idx = idxs[c];
      uint64_t d; uint32_t d32;
      setflags(); asm volatile("bzhiq %2,%1,%0" : "=r"(d) : "r"(a), "r"(idx) : "cc"); snap(); fold(d); fflags();
      setflags(); asm volatile("bzhi %2,%1,%0" : "=r"(d32) : "r"(a32), "r"((uint32_t)idx) : "cc"); snap(); fold(d32); fflags();
    }
    // RORX
    { uint64_t d; asm volatile("rorxq $0,%1,%0" : "=r"(d) : "r"(a) : "cc"); snap(); fold(d); fflags(); }
    { uint64_t d; asm volatile("rorxq $1,%1,%0" : "=r"(d) : "r"(a) : "cc"); snap(); fold(d); fflags(); }
    { uint64_t d; asm volatile("rorxq $5,%1,%0" : "=r"(d) : "r"(a) : "cc"); snap(); fold(d); fflags(); }
    { uint64_t d; asm volatile("rorxq $31,%1,%0" : "=r"(d) : "r"(a) : "cc"); snap(); fold(d); fflags(); }
    { uint64_t d; asm volatile("rorxq $63,%1,%0" : "=r"(d) : "r"(a) : "cc"); snap(); fold(d); fflags(); }
    { uint32_t d; asm volatile("rorxl $5,%1,%0" : "=r"(d) : "r"(a32) : "cc"); snap(); fold(d); fflags(); }
    // SHLX/SARX/SHRX
    for (int c = 0; c < NI; c++) {
      uint64_t n = idxs[c];
      uint64_t d; uint32_t d32;
      setflags(); asm volatile("shlxq %2,%1,%0" : "=r"(d) : "r"(a), "r"(n) : "cc"); snap(); fold(d); fflags();
      setflags(); asm volatile("sarxq %2,%1,%0" : "=r"(d) : "r"(a), "r"(n) : "cc"); snap(); fold(d); fflags();
      setflags(); asm volatile("shrxq %2,%1,%0" : "=r"(d) : "r"(a), "r"(n) : "cc"); snap(); fold(d); fflags();
      setflags(); asm volatile("shlxl %2,%1,%0" : "=r"(d32) : "r"(a32), "r"((uint32_t)n) : "cc"); snap(); fold(d32); fflags();
      setflags(); asm volatile("sarxl %2,%1,%0" : "=r"(d32) : "r"(a32), "r"((uint32_t)n) : "cc"); snap(); fold(d32); fflags();
      setflags(); asm volatile("shrxl %2,%1,%0" : "=r"(d32) : "r"(a32), "r"((uint32_t)n) : "cc"); snap(); fold(d32); fflags();
    }
  }
  // Memory-source forms (register vs memory must agree).
  uint64_t mem[4] = { 0x123456789abcdef0ULL, 0x8000000000000001ULL, 0, 0xffffffffffffffffULL };
  for (int i = 0; i < 4; i++) {
    uint64_t d;
    setflags(); asm volatile("andnq %2,%1,%0" : "=r"(d) : "r"((uint64_t)(i + 0x1111)), "m"(mem[i]) : "cc"); snap(); fold(d); fflags();
    setflags(); asm volatile("pdepq %2,%1,%0" : "=r"(d) : "r"((uint64_t)(i + 0x1111)), "m"(mem[i]) : "cc"); snap(); fold(d); fflags();
    setflags(); asm volatile("pextq %2,%1,%0" : "=r"(d) : "r"((uint64_t)(i + 0x1111)), "m"(mem[i]) : "cc"); snap(); fold(d); fflags();
  }
  printf("bmi-h=%016llx\n", (unsigned long long)H);
  return (int)(H & 0xff);
}
