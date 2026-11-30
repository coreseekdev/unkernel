// XSAVE/XRSTOR, XSAVEOPT and FXSAVE/FXRSTOR fixture. x87 FIP/FDP/FOP are
// normalized away because they name the saving instruction; everything else
// (legacy x87/SSE, MXCSR, YMM upper halves, the XSAVE header and YMM_Hi128
// component) is compared byte-for-byte with the host. XGETBV is compared for
// the x87|SSE|AVX bits (the host may have more state enabled).
#include <stdint.h>
#include <stdio.h>
#include <string.h>

__asm__(
".text\n"
".globl run_xsave\n"
".type run_xsave,@function\n"
"run_xsave:\n"
"push %rbx\n"
"push %r12\n"
"push %r13\n"
"push %r14\n"
"push %r15\n"
"mov %rdi, %r14\n"        /* out */
"mov %rsi, %r15\n"        /* buf1 */
"mov %rdx, %rbx\n"        /* buf2 */
"mov %rcx, %r12\n"        /* data */
"mov %r8, %r13\n"         /* mxcsr */
"vmovups 0(%r12), %ymm0\n"
"vmovups 32(%r12), %ymm1\n"
"vmovups 64(%r12), %ymm2\n"
"vmovups 96(%r12), %ymm3\n"
"fldpi\n"
"fld1\n"
"ldmxcsr (%r13)\n"
"mov $7, %eax\n"
"xor %edx, %edx\n"
"xsave (%r15)\n"
"movq $0, 8(%r15)\n"
"movq $0, 16(%r15)\n"
"movabs $0x0000ffffffffffff, %rax\n"
"and %rax, 0(%r15)\n"
"mov %r14, %rdi\n"
"mov %r15, %rsi\n"
"mov $832, %ecx\n"
"rep movsb\n"
/* clobber everything, then restore and save again */
"vxorps %ymm0, %ymm0, %ymm0\n"
"vxorps %ymm1, %ymm1, %ymm1\n"
"vxorps %ymm2, %ymm2, %ymm2\n"
"vxorps %ymm3, %ymm3, %ymm3\n"
"fninit\n"
"fldz\n"
"fldz\n"
"xrstor (%r15)\n"
"mov $7, %eax\n"
"xor %edx, %edx\n"
"xsave (%rbx)\n"
"movq $0, 8(%rbx)\n"
"movq $0, 16(%rbx)\n"
"movabs $0x0000ffffffffffff, %rax\n"
"and %rax, 0(%rbx)\n"
"lea 832(%r14), %rdi\n"
"mov %rbx, %rsi\n"
"mov $832, %ecx\n"
"rep movsb\n"
/* FXSAVE: restore the same state, save 512 bytes, clobber, restore, save */
"vmovups 0(%r12), %ymm0\n"
"vmovups 32(%r12), %ymm1\n"
"vmovups 64(%r12), %ymm2\n"
"vmovups 96(%r12), %ymm3\n"
"fldpi\n"
"fld1\n"
"ldmxcsr (%r13)\n"
"fxsave (%r15)\n"
"movq $0, 8(%r15)\n"
"movq $0, 16(%r15)\n"
"movabs $0x0000ffffffffffff, %rax\n"
"and %rax, 0(%r15)\n"
"lea 1664(%r14), %rdi\n"
"mov %r15, %rsi\n"
"mov $512, %ecx\n"
"rep movsb\n"
"vxorps %ymm0, %ymm0, %ymm0\n"
"fninit\n"
"fldz\n"
"fxrstor (%r15)\n"
"fxsave (%rbx)\n"
"movq $0, 8(%rbx)\n"
"movq $0, 16(%rbx)\n"
"movabs $0x0000ffffffffffff, %rax\n"
"and %rax, 0(%rbx)\n"
"lea 2176(%r14), %rdi\n"
"mov %rbx, %rsi\n"
"mov $512, %ecx\n"
"rep movsb\n"
"vmovups %ymm0, 2688(%r14)\n"
/* XSAVEOPT: same state to a fresh buffer */
"vmovups 0(%r12), %ymm0\n"
"vmovups 32(%r12), %ymm1\n"
"vmovups 64(%r12), %ymm2\n"
"vmovups 96(%r12), %ymm3\n"
"fldpi\n"
"fld1\n"
"ldmxcsr (%r13)\n"
"mov $7, %eax\n"
"xor %edx, %edx\n"
"xsaveopt (%rbx)\n"
"movq $0, 8(%rbx)\n"
"movq $0, 16(%rbx)\n"
"movabs $0x0000ffffffffffff, %rax\n"
"and %rax, 0(%rbx)\n"
"lea 2720(%r14), %rdi\n"
"mov %rbx, %rsi\n"
"mov $832, %ecx\n"
"rep movsb\n"
/* xgetbv low bits */
"xor %ecx, %ecx\n"
"xgetbv\n"
"and $7, %eax\n"
"mov %eax, 3552(%r14)\n"
"pop %r15\n"
"pop %r14\n"
"pop %r13\n"
"pop %r12\n"
"pop %rbx\n"
"ret\n"
".size run_xsave, .-run_xsave\n"
);

extern void run_xsave(uint8_t *out, void *b1, void *b2, const void *data, const void *mxcsr);

static uint8_t buf1[4096] __attribute__((aligned(64)));
static uint8_t buf2[4096] __attribute__((aligned(64)));
static uint8_t data[128] __attribute__((aligned(32)));
static uint8_t out[8192] __attribute__((aligned(64)));
static uint32_t mxcsr __attribute__((aligned(4))) = 0x1f80;

static uint64_t h = 0x9e3779b97f4a7c15ULL;
static uint64_t mix(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; return x; }

int main(void) {
  for (int i = 0; i < 128; i++) data[i] = (uint8_t)(i * 37 + 11);
  memset(buf1, 0, sizeof(buf1));
  memset(buf2, 0, sizeof(buf2));
  memset(out, 0, sizeof(out));
  run_xsave(out, buf1, buf2, data, &mxcsr);
  size_t n = 3556;
  for (size_t i = 0; i < n; i++) h = mix(h ^ out[i]);
  printf("xsave-h=%016llx\n", (unsigned long long)h);
  return (int)(h & 0xff);
}
