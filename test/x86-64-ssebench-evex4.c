// AVX-512 Stage 2b native oracle (unadvertised): packed conversions
// (VCVTDQ2PS/PD, VCVTPS2DQ/PD/T*, VCVTPD2DQ/PS/T*, VCVTQQ2PS/PD,
// VCVTPS2QQ/PD2QQ, VCVTUDQ2PS/PD, VCVTPS2UDQ/PD2UDQ) with masking and
// embedded rounding/SAE. Packed-softfloat NaN payload/sign is normalized;
// flags and other results are exact.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
__asm__(
".text\n.globl cvt3\n.type cvt3,@function\n"
"cvt3:\n"
"mov %rdi,%r8\n\tmov %rsi,%r9\n\tmov %rdx,%r10\n\tmov %rcx,%r11\n"
"ldmxcsr (%r11)\n"
"vmovdqu32 (%r9),%zmm1\n"
"vcvtdq2ps %zmm1,%zmm2\n\tvmovdqu64 %zmm2,0(%r8)\n"
"vcvtps2dq %zmm1,%zmm2\n\tvmovdqu64 %zmm2,64(%r8)\n"
"vcvttps2dq %zmm1,%zmm2\n\tvmovdqu64 %zmm2,128(%r8)\n"
"vcvtps2udq %zmm1,%zmm2\n\tvmovdqu64 %zmm2,192(%r8)\n"
"vcvtudq2ps %zmm1,%zmm2\n\tvmovdqu64 %zmm2,256(%r8)\n"
"vcvtudq2pd %ymm1,%zmm2\n\tvmovdqu64 %zmm2,320(%r8)\n"
"vcvtps2pd %ymm1,%zmm2\n\tvmovdqu64 %zmm2,384(%r8)\n"
"vcvtps2qq %ymm1,%zmm2\n\tvmovdqu64 %zmm2,448(%r8)\n"
"vmovdqu64 (%r10),%zmm3\n"
"vcvtpd2ps %zmm3,%ymm2\n\tvmovdqu64 %ymm2,512(%r8)\n"
"vcvtpd2dq %zmm3,%ymm2\n\tvmovdqu64 %ymm2,544(%r8)\n"
"vcvttpd2dq %zmm3,%ymm2\n\tvmovdqu64 %ymm2,576(%r8)\n"
"vcvtpd2udq %zmm3,%ymm2\n\tvmovdqu64 %ymm2,608(%r8)\n"
"vcvtpd2qq %zmm3,%zmm2\n\tvmovdqu64 %zmm2,640(%r8)\n"
"vcvtqq2pd %zmm3,%zmm2\n\tvmovdqu64 %zmm2,704(%r8)\n"
"vcvtqq2ps %zmm3,%ymm2\n\tvmovdqu64 %ymm2,768(%r8)\n"
"mov $-1,%rax\n\tkmovq %rax,%k1\n"
"mov $0x5555,%rax\n\tkmovq %rax,%k2\n"
"vcvtdq2ps %zmm1,%zmm2{%k2}{z}\n\tvmovdqu64 %zmm2,800(%r8)\n"
"vcvtps2dq {rd-sae},%zmm1,%zmm2\n\tvmovdqu64 %zmm2,864(%r8)\n"
"vcvtpd2ps {ru-sae},%zmm3,%ymm2\n\tvmovdqu64 %ymm2,928(%r8)\n"
"vcvtpd2dq {rz-sae},%zmm3,%ymm2\n\tvmovdqu64 %ymm2,960(%r8)\n"
"vcvtqq2ps {rn-sae},%zmm3,%ymm2\n\tvmovdqu64 %ymm2,992(%r8)\n"
"stmxcsr 1024(%r8)\n"
"ret\n.size cvt3,.-cvt3\n"
);
extern void cvt3(void*, const void*, const void*, const void*);
static uint32_t in32[32] __attribute__((aligned(64)));
static uint64_t in64[16] __attribute__((aligned(64)));
static uint32_t mx=0x1f80;
static uint8_t out[1200];
static uint64_t h=0x9e3779b97f4a7c15ULL;
static uint64_t mix(uint64_t x){x^=x>>33;x*=0xff51afd7ed558ccdULL;x^=x>>33;return x;}
int main(){
  uint32_t vals32[16]={1,0xffffffff,0x7fffffff,0x80000000,123456789,0x3f800000,0xbf800000,0x3fc00000,0x00000001,0x4f000000,0x4f800000,0x7f800000,0x7fc00000,0x00800000,0x00000000,0x40490fdb};
  uint64_t vals64[8]={0x3ff0000000000000ULL,0xbff0000000000000ULL,0x4008000000000000ULL,0x3ff0000000000001ULL,0x7ff0000000000000ULL,0x7ff8000000000000ULL,0x41dfffffffc00000ULL,0xc1e0000000000000ULL};
  memcpy(in32,vals32,sizeof(vals32)); memcpy(in64,vals64,sizeof(vals64));
  memset(out,0,sizeof(out));
  cvt3(out,in32,in64,&mx);
  /* Normalize NaN payload/sign (documented packed-softfloat deviation). */
  for(int i=0;i<1200/8;i++){
    uint64_t w=((uint64_t*)out)[i];
    if((w&0x7ff0000000000000ULL)==0x7ff0000000000000ULL && (w&0x000fffffffffffffULL)!=0)
      ((uint64_t*)out)[i]=0x7ff8000000000000ULL;
  }
  for(int i=0;i<1200/4;i++){
    uint32_t w=((uint32_t*)out)[i];
    if((w&0x7f800000u)==0x7f800000u && (w&0x007fffffu)!=0) ((uint32_t*)out)[i]=0x7fc00000u;
  }
  for(int i=0;i<1200;i++) h=mix(h^out[i]);
  printf("cvt3-h=%016llx mx=%04x\n",(unsigned long long)h,mx);
  uint32_t* o=(uint32_t*)out;
  printf("c0 %08x %08x %08x c1 %08x c2 %08x c4 %08x\n",o[0],o[1],o[2],o[16],o[32],o[64]);
  printf("discard %u\n",(unsigned)mx);
  return (int)(h&0xff);
}
