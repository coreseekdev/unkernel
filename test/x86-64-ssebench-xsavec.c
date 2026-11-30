// XSAVEC compact-format fixture: all components non-init, compact save,
// XRSTOR restore, compact re-save. x87 FIP/FDP/FOP are normalized (they name
// the saving instruction); header, legacy and YMM component bytes are
// compared with the host.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

__asm__(
".text\n"
".globl run_xsavec\n"
".type run_xsavec,@function\n"
"run_xsavec:\n"
"push %rbx\n"
"push %r12\n"
"push %r13\n"
"push %r14\n"
"push %r15\n"
"mov %rdi, %r14\n"
"mov %rsi, %r15\n"
"mov %rdx, %rbx\n"
"mov %rcx, %r12\n"
"mov %r8, %r13\n"
"vmovups 0(%r12), %ymm0\n"
"vmovups 32(%r12), %ymm1\n"
"vmovups 64(%r12), %ymm2\n"
"vmovups 96(%r12), %ymm3\n"
"fldpi\n"
"fld1\n"
"ldmxcsr (%r13)\n"
"mov $7, %eax\n"
"xor %edx, %edx\n"
"xsavec (%r15)\n"
"movq $0, 8(%r15)\n"
"movq $0, 16(%r15)\n"
"movabs $0x0000ffffffffffff, %rax\n"
"and %rax, 0(%r15)\n"
"mov %r14, %rdi\n"
"mov %r15, %rsi\n"
"mov $832, %ecx\n"
"rep movsb\n"
/* clobber, compact restore, re-save */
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
"xsavec (%rbx)\n"
"movq $0, 8(%rbx)\n"
"movq $0, 16(%rbx)\n"
"movabs $0x0000ffffffffffff, %rax\n"
"and %rax, 0(%rbx)\n"
"lea 832(%r14), %rdi\n"
"mov %rbx, %rsi\n"
"mov $832, %ecx\n"
"rep movsb\n"
"xor %ecx, %ecx\n"
"xgetbv\n"
"and $7, %eax\n"
"mov %eax, 1664(%r14)\n"
"add $4, %rdi\n"
"mov %rdi, %rax\n"
"sub %r14, %rax\n"
"pop %r15\n"
"pop %r14\n"
"pop %r13\n"
"pop %r12\n"
"pop %rbx\n"
"ret\n"
".size run_xsavec, .-run_xsavec\n"
);

extern size_t run_xsavec(uint8_t *out, void *b1, void *b2, const void *data, const void *mxcsr);

static uint8_t buf1[4096] __attribute__((aligned(64)));
static uint8_t buf2[4096] __attribute__((aligned(64)));
static uint8_t data[128] __attribute__((aligned(32)));
static uint8_t out[8192] __attribute__((aligned(64)));
static uint32_t mxcsr[1] __attribute__((aligned(4))) = { 0x1f80 };

static uint64_t h = 0x9e3779b97f4a7c15ULL;
static uint64_t mix(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; return x; }

int main(void) {
  for (int i = 0; i < 128; i++) data[i] = (uint8_t)(i * 41 + 3);
  memset(buf1, 0, sizeof(buf1));
  memset(buf2, 0, sizeof(buf2));
  memset(out, 0, sizeof(out));
  size_t n = run_xsavec(out, buf1, buf2, data, mxcsr);
  for (size_t i = 0; i < n; i++) h = mix(h ^ out[i]);
  printf("xsavec-h=%016llx n=%zu\n", (unsigned long long)h, n);
  return (int)(h & 0xff);
}
