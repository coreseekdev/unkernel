// AVX-512 Stage 1 native oracle (unadvertised): opmask instructions, EVEX
// masked moves (DQU8/16/32/64, DQA/APS alignment), packed FP arithmetic with
// masking/broadcast/embedded rounding and MXCSR flags, packed integer
// arithmetic (d/q, 128/256/512), and mask-destination compares. NaN
// payload/sign differences from the packed softfloat are normalized (the
// project's documented deviation); flags and non-NaN results are compared.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

__asm__(
".text\n"
".globl kops\n"
".type kops,@function\n"
"kops:\n"
"push %rbx\n"
"mov %rdi,%r8\n"
/* KUNPCK + logic */
"mov $0x00ff,%rax\n\tkmovq %rax,%k1\n"
"mov $0xa5,%rax\n\tkmovq %rax,%k2\n"
"kunpckbw %k1,%k2,%k3\n\tkmovq %k3,%rax\n\tmov %rax,0(%r8)\n"
"mov $0xff00,%rax\n\tkmovq %rax,%k1\n"
"mov $0x0f0f,%rax\n\tkmovq %rax,%k2\n"
"kandw %k1,%k2,%k3\n\tkmovq %k3,%rax\n\tmov %rax,8(%r8)\n"
"kandnw %k1,%k2,%k3\n\tkmovq %k3,%rax\n\tmov %rax,16(%r8)\n"
"korw %k1,%k2,%k3\n\tkmovq %k3,%rax\n\tmov %rax,24(%r8)\n"
"kxorw %k1,%k2,%k3\n\tkmovq %k3,%rax\n\tmov %rax,32(%r8)\n"
"knotw %k1,%k3\n\tkmovq %k3,%rax\n\tmov %rax,40(%r8)\n"
/* KTEST flags */
"mov $0xf0,%rax\n\tkmovq %rax,%k1\n\tmov $0x0f,%rax\n\tkmovq %rax,%k2\n"
"ktestb %k1,%k2\n\tpushfq\n\tpop %rax\n\tand $0x8d5,%rax\n\tmov %rax,48(%r8)\n"
"mov $0xf0,%rax\n\tkmovq %rax,%k2\n\tktestb %k1,%k2\n\tpushfq\n\tpop %rax\n\tand $0x8d5,%rax\n\tmov %rax,56(%r8)\n"
/* KSHIFT */
"mov $0x8001,%rax\n\tkmovq %rax,%k1\n"
"kshiftlb $3,%k1,%k2\n\tkmovq %k2,%rax\n\tmov %rax,64(%r8)\n"
"kshiftrq $4,%k1,%k2\n\tkmovq %k2,%rax\n\tmov %rax,72(%r8)\n"
/* KMOV widths/GPR */
"mov $-1,%rax\n\tkmovb %eax,%k1\n\tkmovq %k1,%rax\n\tmov %rax,80(%r8)\n"
"mov $-1,%rax\n\tkmovd %eax,%k2\n\tkmovq %k2,%rax\n\tmov %rax,88(%r8)\n"
"mov $0x123456789abcdef0,%rax\n\tkmovq %rax,%k3\n\tkmovq %k3,%rax\n\tmov %rax,96(%r8)\n"
"pop %rbx\nret\n"
".size kops,.-kops\n"

".globl movops\n"
".type movops,@function\n"
"movops:\n"
"mov %rdi,%r8\n"      /* out */
"mov %rsi,%r9\n"      /* in */
"mov %rdx,%r10\n"     /* scratch */
"mov $0x00ff,%rax\n\tkmovq %rax,%k1\n"
"vmovdqu32 (%r9),%zmm1{%k1}{z}\n\tvmovdqu64 %zmm1,0(%r8)\n"
"vmovdqu64 %zmm1,%zmm0\n" /* seed not needed */
"mov $0xaaaa5555,%rax\n\tkmovq %rax,%k2\n"
"vmovdqu32 (%r9),%zmm2{%k2}\n\tvmovdqu64 %zmm2,64(%r8)\n"
"mov $0xffff,%rax\n\tkmovq %rax,%k3\n"
"vmovdqu32 %zmm1,(%r10){%k3}\n\tvmovdqu64 (%r10),%zmm3\n\tvmovdqu64 %zmm3,128(%r8)\n"
"mov $0xaaaaaaaaaaaaaaaa,%rax\n\tkmovq %rax,%k1\n"
"vmovdqu8 (%r9),%zmm4{%k1}{z}\n\tvmovdqu64 %zmm4,192(%r8)\n"
"mov $0x000000000000ffff,%rax\n\tkmovq %rax,%k2\n"
"vmovdqu16 %zmm4,(%r10){%k2}\n\tvmovdqu64 (%r10),%zmm5\n\tvmovdqu64 %zmm5,256(%r8)\n"
"vmovdqa32 (%r9),%zmm6{%k2}{z}\n\tvmovdqu64 %zmm6,320(%r8)\n"
"vmovaps %zmm2,(%r10){%k3}\n\tvmovdqu64 (%r10),%zmm7\n\tvmovdqu64 %zmm7,384(%r8)\n"
"ret\n"
".size movops,.-movops\n"

".globl fpops\n"
".type fpops,@function\n"
"fpops:\n"
"mov %rdi,%r8\n"
"mov %rsi,%r9\n"     /* in: 0=1.0f,16=2.0f,32=3.0f,64=half-ulp */
"mov $0x00ff,%rax\n\tkmovq %rax,%k1\n"
"vmovdqu32 (%r9),%zmm1\n"
"vmovdqu32 16(%r9),%zmm2\n"
"vmovdqu32 32(%r9),%zmm0\n"
"vaddps %zmm2,%zmm1,%zmm0{%k1}\n\tvmovdqu64 %zmm0,0(%r8)\n"
"vsubps %zmm2,%zmm1,%zmm0{%k1}{z}\n\tvmovdqu64 %zmm0,64(%r8)\n"
"vmulps %zmm2,%zmm1,%zmm0{%k1}\n\tvmovdqu64 %zmm0,128(%r8)\n"
"vdivps %zmm2,%zmm1,%zmm0{%k1}{z}\n\tvmovdqu64 %zmm0,192(%r8)\n"
"vminps %zmm2,%zmm1,%zmm0{%k1}\n\tvmovdqu64 %zmm0,256(%r8)\n"
"vmaxps %zmm2,%zmm1,%zmm0{%k1}{z}\n\tvmovdqu64 %zmm0,320(%r8)\n"
"vandps %zmm2,%zmm1,%zmm0{%k1}\n\tvmovdqu64 %zmm0,384(%r8)\n"
"vandnps %zmm2,%zmm1,%zmm0{%k1}\n\tvmovdqu64 %zmm0,448(%r8)\n"
"vorps %zmm2,%zmm1,%zmm0{%k1}\n\tvmovdqu64 %zmm0,512(%r8)\n"
"vxorps %zmm2,%zmm1,%zmm0{%k1}\n\tvmovdqu64 %zmm0,576(%r8)\n"
/* broadcast */
"vaddps 32(%r9){1to16},%zmm1,%zmm0\n\tvmovdqu64 %zmm0,640(%r8)\n"
"vaddpd 32(%r9){1to8},%zmm1,%zmm0\n\tvmovdqu64 %zmm0,704(%r8)\n"
/* 128/256 broadcast */
"vmovdqu32 32(%r9),%xmm1\n\tvaddps 0(%r9){1to4},%xmm1,%xmm0\n\tvmovdqu64 %xmm0,768(%r8)\n"
"vmovdqu32 32(%r9),%ymm1\n\tvaddps 0(%r9){1to8},%ymm1,%ymm0\n\tvmovdqu64 %ymm0,800(%r8)\n"
/* embedded rounding: 1.0 + half-ulp */
"vmovdqu32 0(%r9),%zmm1\n\tvmovdqu32 64(%r9),%zmm2\n"
"vaddps {rn-sae},%zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,832(%r8)\n"
"vaddps {rd-sae},%zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,896(%r8)\n"
"vaddps {ru-sae},%zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,960(%r8)\n"
"vaddps {rz-sae},%zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1024(%r8)\n"
"vaddps %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1088(%r8)\n"
"vmovupd 128(%r9),%zmm1\n\tvmovupd 192(%r9),%zmm2\n"
"vaddpd {ru-sae},%zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1160(%r8)\n"
"stmxcsr 1224(%r8)\n"
"ret\n"
".size fpops,.-fpops\n"

".globl fpflags\n"
".type fpflags,@function\n"
"fpflags:\n"
"mov %rdi,%r8\n\tmov %rsi,%r9\n\tmov %rdx,%r10\n"  /* out, in1, in2, mxin */
"mov %rcx,%r11\n"
"ldmxcsr (%r11)\n"
"vmovdqu32 (%r9),%zmm1\n\tvmovdqu32 (%r10),%zmm2\n"
"mov $1,%rax\n\tkmovq %rax,%k1\n"
"vmulps %zmm2,%zmm1,%zmm0{%k1}{z}\n\tstmxcsr 0(%r8)\n\tvmovdqu64 %zmm0,16(%r8)\n"
"ldmxcsr (%r11)\n\tvmulps %zmm2,%zmm1,%zmm0\n\tstmxcsr 80(%r8)\n\tvmovdqu64 %zmm0,96(%r8)\n"
/* FTZ: 1.0 * 2^-24 -> zero, UE|PE */
"mov (%r11),%eax\n\tor $0x8000,%eax\n\tmov %eax,160(%r8)\n\tldmxcsr 160(%r8)\n\tvmulps %zmm2,%zmm1,%zmm0\n\tstmxcsr 168(%r8)\n\tvmovdqu64 %zmm0,176(%r8)\n"
/* DAZ: denormal + 1.0 -> 1.0, no DE */
"mov (%r11),%eax\n\tor $0x40,%eax\n\tmov %eax,240(%r8)\n\tldmxcsr 240(%r8)\n\tvaddps %zmm2,%zmm1,%zmm0\n\tstmxcsr 248(%r8)\n\tvmovdqu64 %zmm0,256(%r8)\n"
/* min/max NaN sets IE */
"ldmxcsr (%r11)\n\tvminps %zmm2,%zmm1,%zmm0\n\tstmxcsr 320(%r8)\n\tvmovdqu64 %zmm0,336(%r8)\n"
"ret\n"
".size fpflags,.-fpflags\n"

".globl intops\n"
".type intops,@function\n"
"intops:\n"
"mov %rdi,%r8\n\tmov %rsi,%r9\n"
"mov $0x5555,%rax\n\tkmovq %rax,%k1\n"
"vmovdqu32 0(%r9),%zmm1\n\tvmovdqu32 64(%r9),%zmm2\n"
"vpaddd %zmm2,%zmm1,%zmm0{%k1}{z}\n\tvmovdqu64 %zmm0,0(%r8)\n"
"vpsubd %zmm2,%zmm1,%zmm0{%k1}\n\tvmovdqu64 %zmm0,64(%r8)\n"
"vpmulld %zmm2,%zmm1,%zmm0{%k1}{z}\n\tvmovdqu64 %zmm0,128(%r8)\n"
"vpminsd %zmm2,%zmm1,%zmm0{%k1}\n\tvmovdqu64 %zmm0,192(%r8)\n"
"vpmaxud %zmm2,%zmm1,%zmm0{%k1}{z}\n\tvmovdqu64 %zmm0,256(%r8)\n"
"vpandd %zmm2,%zmm1,%zmm0{%k1}\n\tvmovdqu64 %zmm0,320(%r8)\n"
"vpord %zmm2,%zmm1,%zmm0{%k1}{z}\n\tvmovdqu64 %zmm0,384(%r8)\n"
"vpxord %zmm2,%zmm1,%zmm0{%k1}\n\tvmovdqu64 %zmm0,448(%r8)\n"
"vmovdqu64 0(%r9),%zmm3\n\tvmovdqu64 64(%r9),%zmm4\n"
"vpaddq %zmm4,%zmm3,%zmm0{%k1}{z}\n\tvmovdqu64 %zmm0,512(%r8)\n"
"vpsubq %zmm4,%zmm3,%zmm0{%k1}\n\tvmovdqu64 %zmm0,576(%r8)\n"
"vpmullq %zmm4,%zmm3,%zmm0{%k1}{z}\n\tvmovdqu64 %zmm0,640(%r8)\n"
"vpminsq %zmm4,%zmm3,%zmm0{%k1}\n\tvmovdqu64 %zmm0,704(%r8)\n"
"vpmaxuq %zmm4,%zmm3,%zmm0{%k1}{z}\n\tvmovdqu64 %zmm0,768(%r8)\n"
"vpandq %zmm4,%zmm3,%zmm0{%k1}\n\tvmovdqu64 %zmm0,832(%r8)\n"
"vporq %zmm4,%zmm3,%zmm0{%k1}{z}\n\tvmovdqu64 %zmm0,896(%r8)\n"
"vpxorq %zmm4,%zmm3,%zmm0{%k1}\n\tvmovdqu64 %zmm0,960(%r8)\n"
/* broadcast int */
"vpaddd 128(%r9){1to16},%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1024(%r8)\n"
"vpaddq 128(%r9){1to8},%zmm3,%zmm0\n\tvmovdqu64 %zmm0,1088(%r8)\n"
"vmovdqu32 0(%r9),%xmm1\n\tvmovdqu32 64(%r9),%xmm2\n"
"mov $0xf,%rax\n\tkmovq %rax,%k1\n"
"vpaddd %xmm2,%xmm1,%xmm0{%k1}{z}\n\tvmovdqu64 %xmm0,1152(%r8)\n"
"vpmulld %xmm2,%xmm1,%xmm0{%k1}\n\tvmovdqu64 %xmm0,1168(%r8)\n"
"vmovdqu32 0(%r9),%ymm1\n\tvmovdqu32 64(%r9),%ymm2\n"
"mov $0xff,%rax\n\tkmovq %rax,%k1\n"
"vpaddd %ymm2,%ymm1,%ymm0{%k1}{z}\n\tvmovdqu64 %ymm0,1184(%r8)\n"
"vpsubd %ymm2,%ymm1,%ymm0{%k1}\n\tvmovdqu64 %ymm0,1216(%r8)\n"
"vpaddd 128(%r9){1to4},%xmm1,%xmm0{%k1}{z}\n\tvmovdqu64 %xmm0,1248(%r8)\n"
"ret\n"
".size intops,.-intops\n"

".globl cmpops\n"
".type cmpops,@function\n"
"cmpops:\n"
"mov %rdi,%r8\n\tmov %rsi,%r9\n"
"vmovdqu32 0(%r9),%zmm1\n\tvmovdqu32 64(%r9),%zmm2\n"
"vpcmpeqd %zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,0(%r8)\n"
"mov $0x5555,%rax\n\tkmovq %rax,%k2\n"
".byte 0x62,0xf1,0x75,0x4a,0x76,0xca\n\tkmovq %k1,%rax\n\tmov %rax,8(%r8)\n"
"vpcmpgtd %zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,16(%r8)\n"
"vmovdqu64 0(%r9),%zmm3\n\tvmovdqu64 64(%r9),%zmm4\n"
"vpcmpeqq %zmm4,%zmm3,%k1\n\tkmovq %k1,%rax\n\tmov %rax,24(%r8)\n"
"vpcmpgtq %zmm4,%zmm3,%k1\n\tkmovq %k1,%rax\n\tmov %rax,32(%r8)\n"
"vpcmpeqd %xmm2,%xmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,40(%r8)\n"
"vpcmpeqd %ymm2,%ymm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,48(%r8)\n"
"ret\n"
".size cmpops,.-cmpops\n"
);

extern void kops(void*);
extern void movops(void*, const void*, void*);
extern void fpops(void*, const void*);
extern void intops(void*, const void*);
extern void cmpops(void*, const void*);
extern void fpflags(void*, const void*, const void*, const void*);

static uint8_t kin[512], scratch[512];
static uint8_t outk[128], outm[512], outf[1400], outi[1400], outc[64];
static uint32_t fin[192] __attribute__((aligned(64)));
static uint32_t iin[128] __attribute__((aligned(64)));
static uint8_t ff1[64] __attribute__((aligned(64))), ff2[64] __attribute__((aligned(64)));
static uint8_t ffo[512] __attribute__((aligned(64)));
static uint32_t fmx = 0x1f80;
static uint64_t h=0x9e3779b97f4a7c15ULL;
static uint64_t mix(uint64_t x){x^=x>>33;x*=0xff51afd7ed558ccdULL;x^=x>>33;return x;}
int main(){
  for(int i=0;i<512;i++) kin[i]=(uint8_t)(i*37+11);
  memset(scratch,0xcc,sizeof(scratch));
  memset(outk,0,sizeof(outk)); memset(outm,0,sizeof(outm));
  memset(outf,0,sizeof(outf)); memset(outi,0,sizeof(outi)); memset(outc,0,sizeof(outc));
  kops(outk);
  movops(outm,kin,scratch);
  for(int i=0;i<128;i++) fin[i]=0;
  for(int i=0;i<4;i++) fin[i]=0x3f800000;    /* bytes 0: 1.0 */
  for(int i=4;i<8;i++) fin[i]=0x40000000;    /* bytes 16: 2.0 */
  for(int i=8;i<12;i++) fin[i]=0x41100000;   /* bytes 32: 9.0 */
  for(int i=16;i<20;i++) fin[i]=0x33800000;  /* bytes 64: 2^-24 */
  for(int i=16;i<24;i++) ((uint64_t*)fin)[i]=0x3ff0000000000000ULL; /* bytes 128: 1.0 */
  for(int i=24;i<32;i++) ((uint64_t*)fin)[i]=0x3ca0000000000000ULL; /* bytes 192: 2^-53 */
  fpops(outf,fin);
  for(int i=0;i<128;i++) iin[i]=(uint32_t)(0x10000000u + i);
  for(int i=0;i<16;i+=2) iin[16+i]=iin[i];
  iin[32]=0x01010101;
  intops(outi,iin);
  cmpops(outc,iin);
  /* fp flag inputs: ff1 = {0, f1,...}, ff2 = {inf, 1.0, ...}; special lanes */
  memset(ff1,0,sizeof(ff1)); memset(ff2,0,sizeof(ff2)); memset(ffo,0,sizeof(ffo));
  ((uint32_t*)ff1)[0]=0x3f800000; /* 1.0 */
  ((uint32_t*)ff2)[0]=0x3f800000; /* 1.0 */
  ((uint32_t*)ff1)[1]=0;          /* 0.0 (masked off) */
  ((uint32_t*)ff2)[1]=0x7f800000; /* inf -> 0*inf in masked-off lane */
  ((uint32_t*)ff1)[2]=0x00000001; /* min denormal */
  ((uint32_t*)ff2)[2]=0x3f800000; /* 1.0 */
  ((uint32_t*)ff1)[3]=0x7fc00000; /* qNaN */
  ((uint32_t*)ff2)[3]=0x3f800000;
  fpflags(ffo,ff1,ff2,&fmx);
  /* The packed softfloat NaNs may differ in sign/payload (documented); keep
     the flags and non-NaN results comparable. */
  for(int i=0;i<512/4;i++){
    uint32_t w=((uint32_t*)ffo)[i];
    if((w&0x7f800000u)==0x7f800000u && (w&0x007fffffu)!=0) ((uint32_t*)ffo)[i]=0x7fc00000u;
  }
  for(int i=0;i<128;i++) h=mix(h^outk[i]);
  for(int i=0;i<512;i++) h=mix(h^outm[i]);
  for(int i=0;i<1400;i++) h=mix(h^outf[i]);
  for(int i=0;i<1400;i++) h=mix(h^outi[i]);
  for(int i=0;i<64;i++) h=mix(h^outc[i]);
  for(int i=0;i<512;i++) h=mix(h^ffo[i]);
  printf("evex2-h=%016llx\n",(unsigned long long)h);
  printf("k %016llx %016llx %016llx %016llx %016llx %016llx %016llx %016llx\n",
    ((uint64_t*)outk)[0],((uint64_t*)outk)[1],((uint64_t*)outk)[2],((uint64_t*)outk)[3],
    ((uint64_t*)outk)[4],((uint64_t*)outk)[5],((uint64_t*)outk)[6],((uint64_t*)outk)[7]);
  printf("k2 %016llx %016llx %016llx\n",((uint64_t*)outk)[8],((uint64_t*)outk)[9],((uint64_t*)outk)[10]);
  printf("f mx=%04x rn=%08x rd=%08x ru=%08x rz=%08x def=%08x\n",
    *(uint32_t*)(outf+1224), *(uint32_t*)(outf+832), *(uint32_t*)(outf+896),
    *(uint32_t*)(outf+960), *(uint32_t*)(outf+1024), *(uint32_t*)(outf+1088));
  printf("pd %016llx %08x\n",*(uint64_t*)(outf+1160),*(uint32_t*)(outf+1224));
  printf("ff %08x %08x %08x %08x %08x %08x %08x\n",
    *(uint32_t*)(ffo+0),*(uint32_t*)(ffo+80),*(uint32_t*)(ffo+168),
    *(uint32_t*)(ffo+176),*(uint32_t*)(ffo+248),*(uint32_t*)(ffo+320),*(uint32_t*)(ffo+336));
  printf("c %016llx %016llx %016llx %016llx %016llx %016llx %016llx\n",
    ((uint64_t*)outc)[0],((uint64_t*)outc)[1],((uint64_t*)outc)[2],((uint64_t*)outc)[3],
    ((uint64_t*)outc)[4],((uint64_t*)outc)[5],((uint64_t*)outc)[6]);
  return (int)(h&0xff);
}
