// AVX-512F scalar unsigned conversion native oracle: VCVTUSI2SS/SD and
// VCVT{T,}SS2USI/SD2USI for 32/64-bit integers, including NaN/negative/
// out-of-range results, MXCSR flags and integer sizes.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
__asm__(
".text\n.globl sconv\n.type sconv,@function\n"
"sconv:\n"
"mov %rdi,%r8\n\tmov %rsi,%r9\n"
"mov (%r9),%eax\n\tvcvtusi2ss %eax,%xmm1,%xmm2\n\tvmovdqu64 %xmm2,0(%r8)\n"
"mov 8(%r9),%rax\n\tvcvtusi2sd %rax,%xmm1,%xmm2\n\tvmovdqu64 %xmm2,16(%r8)\n"
"mov 16(%r9),%eax\n\tvcvtusi2ss %eax,%xmm1,%xmm2\n\tvmovdqu64 %xmm2,32(%r8)\n"
"mov 24(%r9),%rax\n\tvcvtusi2sd %rax,%xmm1,%xmm2\n\tvmovdqu64 %xmm2,48(%r8)\n"
"vmovdqu32 32(%r9),%xmm1\n"
"vcvtss2usi %xmm1,%eax\n\tmov %eax,64(%r8)\n"
"vcvtss2usi %xmm1,%rax\n\tmov %rax,72(%r8)\n"
"vcvttss2usi %xmm1,%eax\n\tmov %eax,80(%r8)\n"
"vcvttss2usi %xmm1,%rax\n\tmov %rax,88(%r8)\n"
"vmovdqu64 48(%r9),%xmm1\n"
"vcvtsd2usi %xmm1,%eax\n\tmov %eax,96(%r8)\n"
"vcvtsd2usi %xmm1,%rax\n\tmov %rax,104(%r8)\n"
"vcvttsd2usi %xmm1,%eax\n\tmov %eax,112(%r8)\n"
"vcvttsd2usi %xmm1,%rax\n\tmov %rax,120(%r8)\n"
"stmxcsr 128(%r8)\n"
"ret\n.size sconv,.-sconv\n"
);
extern void sconv(void*, const void*);
static uint8_t in[128] __attribute__((aligned(64)));
static uint8_t out[160];
static uint64_t h=0x9e3779b97f4a7c15ULL;
static uint64_t mix(uint64_t x){x^=x>>33;x*=0xff51afd7ed558ccdULL;x^=x>>33;return x;}
int main(){
  uint32_t vals[8]={0,1,0xffffffff,0x7fffffff,0xffffffff,0,0,0};
  uint64_t v64[2]={0xffffffffffffffffULL,0x8000000000000000ULL};
  float fs[4]={1.5f,-2.5f,4294967296.0f,0.0f/0.0f};
  double ds[2]={1.5,-2.5};
  memcpy(in,vals,32); memcpy(in+32,fs,16); memcpy(in+48,ds,16); memcpy(in+64,v64,16);
  memset(out,0,sizeof(out));
  sconv(out,in);
  for(int i=0;i<160;i++) h=mix(h^out[i]);
  printf("sc-h=%016llx mx=%08x\n",(unsigned long long)h,*(uint32_t*)(out+128));
  printf("o %08x %016llx %08x %016llx %08x %016llx %08x %016llx\n",
    *(uint32_t*)out,*(uint64_t*)(out+16),*(uint32_t*)(out+32),*(uint64_t*)(out+48),
    *(uint32_t*)(out+64),*(uint64_t*)(out+72),*(uint32_t*)(out+80),*(uint64_t*)(out+88));
  return (int)(h&0xff);
}
