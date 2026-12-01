#include <stdint.h>
#include <stdio.h>
static uint32_t in[32] __attribute__((aligned(64)));
static uint8_t out[512] __attribute__((aligned(64)));
__asm__(
".text\n.globl f\n.type f,@function\n"
"f:\n"
"  mov $0x1f1f, %eax\n kmovw %eax, %k1\n"
"  vmovdqu32 0(%rsi), %zmm1\n"
"  vmovdqu32 64(%rsi), %zmm2\n"
"  vrangeps $0x00, %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 0(%rdi)\n"
"  vrangeps $0x01, %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 64(%rdi)\n"
"  vrangeps $0x02, %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 128(%rdi)\n"
"  vrangeps $0x03, %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 192(%rdi)\n"
"  vrangeps $0x04, %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 256(%rdi)\n"
"  vrangeps $0x08, %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 320(%rdi)\n"
"  vrangeps $0x0c, %zmm2, %zmm1, %zmm0{%k1}{z}\n  vmovdqu64 %zmm0, 384(%rdi)\n"
"  vrangeps $0x0f, %zmm2, %zmm1, %zmm0{%k1}\n  vmovdqu64 %zmm0, 448(%rdi)\n"
"  vrangepd $0x02, %zmm2, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 512(%rdi)\n"
"  vrangeps $0x01, 0(%rsi){1to16}, %zmm1, %zmm0\n  vmovdqu64 %zmm0, 576(%rdi)\n"
"  vrangess $0x02, %xmm2, %xmm1, %xmm0\n  vmovdqu64 %xmm0, 640(%rdi)\n"
"  vrangesd $0x0b, %xmm2, %xmm1, %xmm0{%k1}\n  vmovdqu64 %xmm0, 656(%rdi)\n"
"  ret\n.size f,.-f\n");
extern void f(void*,const void*);
int main(){
 uint32_t v[16]={0x00000000,0x80000000,0x7f800000,0xff800000,0x3f800000,0xbf800000,0x40000000,0xc0000000,
                 0x7fc00000,0x7f800001,0x00000001,0x80000001,0x7f7fffff,0xff7fffff,0x3f800000,0x3f800000};
 for(int i=0;i<16;i++)in[i]=v[i];
 for(int i=0;i<16;i++)in[16+i]=v[15-i];
 f(out,in);
 uint64_t h=0x9e3779b97f4a7c15ULL;
 for(int i=0;i<512;i++){h^=out[i];h^=h>>33;h*=0xff51afd7ed558ccdULL;h^=h>>33;}
 printf("evexrange-h=%016llx\n",(unsigned long long)h);
 return (int)(h&0xff);}
