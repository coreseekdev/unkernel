// AVX-512DQ native oracle: VFPCLASSPS/PD (all imm8 classes) and
// VRANGEPS/PD (min/max/minabs/maxabs with all sign controls, zero and
// equal-magnitude ties, NaNs) at 512 bits.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
__asm__(
".text\n.globl dqops\n.type dqops,@function\n"
"dqops:\n\tmov %rdi,%r8\n\tmov %rsi,%r9\n"
"vmovdqu32 0(%r9),%zmm1\n"
"vfpclassps $0xff,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,0(%r8)\n"
"vfpclassps $0x55,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,8(%r8)\n"
"vfpclasspd $0xff,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,16(%r8)\n"
"vmovdqu32 64(%r9),%zmm2\n"
"vrangeps $0,%zmm1,%zmm2,%zmm0\n\tvmovdqu64 %zmm0,32(%r8)\n"
"vrangeps $1,%zmm1,%zmm2,%zmm0\n\tvmovdqu64 %zmm0,96(%r8)\n"
"vrangeps $2,%zmm1,%zmm2,%zmm0\n\tvmovdqu64 %zmm0,160(%r8)\n"
"vrangeps $3,%zmm1,%zmm2,%zmm0\n\tvmovdqu64 %zmm0,224(%r8)\n"
"vrangeps $4,%zmm1,%zmm2,%zmm0\n\tvmovdqu64 %zmm0,288(%r8)\n"
"vrangeps $5,%zmm1,%zmm2,%zmm0\n\tvmovdqu64 %zmm0,352(%r8)\n"
"vrangeps $6,%zmm1,%zmm2,%zmm0\n\tvmovdqu64 %zmm0,416(%r8)\n"
"vrangeps $7,%zmm1,%zmm2,%zmm0\n\tvmovdqu64 %zmm0,480(%r8)\n"
"vrangepd $0,%zmm1,%zmm2,%zmm0\n\tvmovdqu64 %zmm0,544(%r8)\n"
"vrangepd $3,%zmm1,%zmm2,%zmm0\n\tvmovdqu64 %zmm0,608(%r8)\n"
"stmxcsr 672(%r8)\n"
"ret\n.size dqops,.-dqops\n"
);
extern void dqops(void*, const void*);
static float a[16] __attribute__((aligned(64)))={1.0f,-2.0f,3.0f,-4.0f,0.0f,-0.0f,1.0f/0.0f,-1.0f/0.0f,0.0f/0.0f,1.0f/0.0f,0.0f/0.0f,0.0f,0.0f,0.0f,0.0f,0.0f};
static float b[16] __attribute__((aligned(64)))={3.0f,5.0f,3.0f,-3.0f,5.0f,-5.0f,3.0f,3.0f,3.0f,3.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f};
static uint8_t in[128] __attribute__((aligned(64))), out[704];
static uint64_t h=0x9e3779b97f4a7c15ULL;
static uint64_t mix(uint64_t x){x^=x>>33;x*=0xff51afd7ed558ccdULL;x^=x>>33;return x;}
int main(){memcpy(in,a,64);memcpy(in+64,b,64);memset(out,0,sizeof(out));dqops(out,in);for(int i=0;i<704;i++)h=mix(h^out[i]);printf("dq-h=%016llx\n",(unsigned long long)h);printf("fc %llx %llx mx=%x\n",*(uint64_t*)out,*(uint64_t*)(out+8),*(uint32_t*)(out+672));printf("r %f %f %f %f\n",*(float*)(out+32),*(float*)(out+96),*(float*)(out+160),*(float*)(out+224));return (int)(h&0xff);}
