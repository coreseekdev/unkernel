// First AVX-512 increment native oracle: VMOVDQU64 (512-bit and extended
// registers), VADDPS/VADDPD, 128/256-bit EVEX upper zeroing, disp8*N scaling,
// and VZEROUPPER/VZEROALL effects on zmm0..15 versus zmm16..31. AVX-512 is
// not advertised; this fixture only exercises the unadvertised subset.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

__asm__(
".text\n"
".globl run_evex\n"
".type run_evex,@function\n"
"run_evex:\n"
"push %rbx\n"
"push %r12\n"
"mov %rdi, %r12\n"
"vmovdqu64 0(%rsi), %zmm0\n"
"vmovdqu64 64(%rsi), %zmm1\n"
"vmovdqu64 128(%rsi), %zmm16\n"
"vmovdqu64 192(%rsi), %zmm17\n"
"vaddps %zmm1, %zmm0, %zmm4\n"
"vmovdqu64 %zmm4, 0(%r12)\n"
"vaddps %zmm17, %zmm16, %zmm18\n"
"vmovdqu64 %zmm18, 64(%r12)\n"
"vmovdqu64 %zmm16, 128(%r12)\n"
/* EVEX LL=0: vaddps zmm5,zmm1,zmm0 -> upper 384 bits zero */
".byte 0x62, 0xf1, 0x74, 0x08, 0x58, 0xe8\n"
"vmovdqu64 %zmm5, 192(%r12)\n"
/* EVEX LL=1: vaddps zmm6,zmm1,zmm0 -> upper 256 bits zero */
".byte 0x62, 0xf1, 0x74, 0x28, 0x58, 0xf0\n"
"vmovdqu64 %zmm6, 256(%r12)\n"
/* disp8*N: store zmm4 at 64(%rax) where rax = rdi+512. */
"lea 512(%r12), %rax\n"
"vmovdqu64 %zmm4, 64(%rax)\n"
/* VZEROUPPER clears the upper 384 bits of zmm0..15; zmm16 unchanged. */
"vzeroupper\n"
"vmovdqu64 %zmm0, 320(%r12)\n"
"vmovdqu64 %zmm16, 384(%r12)\n"
/* Reload and VZEROALL: all of zmm0..15 zero, zmm16 still unchanged. */
"vmovdqu64 0(%rsi), %zmm0\n"
"vzeroall\n"
"vmovdqu64 %zmm0, 448(%r12)\n"
"vmovdqu64 %zmm16, 512(%r12)\n"
"pop %r12\n"
"pop %rbx\n"
"ret\n"
".size run_evex, .-run_evex\n"
);

extern void run_evex(uint8_t *out, const void *in);

static uint8_t in[512] __attribute__((aligned(64)));
static uint8_t out[640] __attribute__((aligned(64)));

static uint64_t mix(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return x;
}

int main(void) {
  for (int i = 0; i < 512; i++) in[i] = (uint8_t)(i * 37 + 11);
  memset(out, 0xcc, sizeof(out));
  run_evex(out, in);
  uint64_t h = 0x9e3779b97f4a7c15ULL;
  for (int i = 0; i < 640; i++) h = mix(h ^ out[i]);
  printf("evex-h=%016llx\n", (unsigned long long)h);
  return (int)(h & 0xff);
}
