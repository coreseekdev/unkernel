// AVX-512 XSAVEC compact native oracle: all six XCR0 components modified
// (x87, SSE, AVX, opmask, ZMM_Hi256, Hi16_ZMM), XSAVEC mask 0xE7 into a
// zeroed area. XSTATE_BV/XCOMP_BV and all 2432 compact bytes are compared
// with the host after normalizing the x87 FIP/FDP/FOP fields.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
__asm__(
".text\n.globl xs512c\n.type xs512c,@function\n"
"xs512c:\n"
"mov %rdi,%r8\n\tmov %rsi,%r9\n\tmov %rdx,%r10\n" /* out, data, buf */
"fninit\n\tfldpi\n\tfld1\n"
"vmovdqu64 0(%r9),%zmm0\n\tvmovdqu64 64(%r9),%zmm1\n"
"vmovdqu64 128(%r9),%zmm16\n\tvmovdqu64 192(%r9),%zmm17\n"
"vmovups 0(%r9),%xmm4\n\tldmxcsr 0(%r10)\n"
"mov 8(%r9),%rax\n\tkmovq %rax,%k0\n\tmov 16(%r9),%rax\n\tkmovq %rax,%k1\n"
"mov 24(%r9),%rax\n\tkmovq %rax,%k2\n\tmov 32(%r9),%rax\n\tkmovq %rax,%k3\n"
"mov 40(%r9),%rax\n\tkmovq %rax,%k4\n\tmov 48(%r9),%rax\n\tkmovq %rax,%k5\n"
"mov 56(%r9),%rax\n\tkmovq %rax,%k6\n\tmov 64(%r9),%rax\n\tkmovq %rax,%k7\n"
"mov $0xe7,%eax\n\txor %edx,%edx\n\txsavec 384(%r10)\n"
"lea 384(%r10),%rsi\n"
"movq $0,8(%rsi)\n\tmovq $0,16(%rsi)\n\tmovabs $0x0000ffffffffffff,%rax\n\tand %rax,0(%rsi)\n"
"mov %r8,%rdi\n\tmov $2432,%ecx\n\trep movsb\n"
"ret\n.size xs512c,.-xs512c\n"
);
extern void xs512c(void*, const void*, const void*);
static uint8_t data[512] __attribute__((aligned(64)));
static uint8_t buf[4096] __attribute__((aligned(64)));
static uint8_t out[2432];
static uint32_t mx=0x1f80;
static uint64_t h=0x9e3779b97f4a7c15ULL;
static uint64_t mix(uint64_t x){x^=x>>33;x*=0xff51afd7ed558ccdULL;x^=x>>33;return x;}
int main(){
  for(int i=0;i<512;i++) data[i]=(uint8_t)(i*37+11);
  for(int i=0;i<8;i++) ((uint64_t*)data)[1+i]=0x0123456789abcdefULL+i;
  memset(buf,0,sizeof(buf)); memset(out,0,sizeof(out));
  xs512c(out,data,buf);
  for(int i=0;i<2432;i++) h=mix(h^out[i]);
  printf("xs512c-h=%016llx bv=%016llx cb=%016llx\n",(unsigned long long)h,
    *(uint64_t*)(out+512),*(uint64_t*)(out+520));
  printf("k0=%016llx k5=%016llx z0=%016llx z16=%016llx\n",
    *(uint64_t*)(out+832),*(uint64_t*)(out+872),*(uint64_t*)(out+896),*(uint64_t*)(out+1408));
  return (int)(h&0xff);
}
