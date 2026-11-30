// AVX-512 CD native oracle: VPCONFLICTD/Q and VPLZCNTD/Q at 128/256/512.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
__asm__(
".text\n.globl cdops\n.type cdops,@function\n"
"cdops:\n\tmov %rdi,%r8\n\tmov %rsi,%r9\n"
"vmovdqu32 0(%r9),%zmm1\n\tvpconflictd %zmm1,%zmm0\n\tvmovdqu32 %zmm0,0(%r8)\n"
"vplzcntd %zmm1,%zmm0\n\tvmovdqu32 %zmm0,64(%r8)\n"
"vmovdqu64 0(%r9),%zmm1\n\tvpconflictq %zmm1,%zmm0\n\tvmovdqu64 %zmm0,128(%r8)\n"
"vplzcntq %zmm1,%zmm0\n\tvmovdqu64 %zmm0,192(%r8)\n"
"vmovdqu32 0(%r9),%ymm1\n\tvpconflictd %ymm1,%ymm0\n\tvmovdqu32 %ymm0,256(%r8)\n"
"vplzcntd %ymm1,%ymm0\n\tvmovdqu32 %ymm0,288(%r8)\n"
"vmovdqu32 0(%r9),%xmm1\n\tvpconflictd %xmm1,%xmm0\n\tvmovdqu32 %xmm0,320(%r8)\n"
"vplzcntd %xmm1,%xmm0\n\tvmovdqu32 %xmm0,336(%r8)\n"
"vmovdqu64 0(%r9),%ymm1\n\tvpconflictq %ymm1,%ymm0\n\tvmovdqu64 %ymm0,352(%r8)\n"
"vplzcntq %ymm1,%ymm0\n\tvmovdqu64 %ymm0,384(%r8)\n"
"vmovdqu64 0(%r9),%xmm1\n\tvpconflictq %xmm1,%xmm0\n\tvmovdqu64 %xmm0,416(%r8)\n"
"vplzcntq %xmm1,%xmm0\n\tvmovdqu64 %xmm0,432(%r8)\n"
"ret\n.size cdops,.-cdops\n"
);
extern void cdops(void*, const void*);
static uint8_t in[64] __attribute__((aligned(64))), out[512];
static uint64_t h=0x9e3779b97f4a7c15ULL;
static uint64_t mix(uint64_t x){x^=x>>33;x*=0xff51afd7ed558ccdULL;x^=x>>33;return x;}
int main(){
  uint32_t v[16]={5,7,5,7,9,9,9,9,1,1,1,1,1,1,1,1};
  memcpy(in,v,sizeof(v)); /* remaining zeros */
  memset(out,0,sizeof(out)); cdops(out,in);
  for(int i=0;i<512;i++) h=mix(h^out[i]);
  printf("cd-h=%016llx\n",(unsigned long long)h);
  printf("c %08x %08x %08x %08x\n",*(uint32_t*)out,*(uint32_t*)(out+64),*(uint32_t*)(out+256),*(uint32_t*)(out+320));
  return (int)(h&0xff);
}
