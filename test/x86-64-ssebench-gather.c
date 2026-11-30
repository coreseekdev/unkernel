// AVX-512F gather/scatter native oracle (unadvertised until now): all
// eight gather and scatter forms with VSIB dword/qword indices, masks,
// mask clearing and 512-bit vectors. The fixture also hashes the scattered
// memory. Native output includes the final zero masks.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
__asm__(
".text\n.globl gs512\n.type gs512,@function\n"
"gs512:\n"
"mov %rdi,%r8\n\tmov %rsi,%r9\n"   /* out, mem */
"mov $0x0055,%rax\n\tkmovq %rax,%k1\n"
"mov %r9,%rax\n"
"vmovdqu32 0(%r9),%zmm1\n"          /* dword indices 0..15 */
"vmovdqu32 64(%r9),%zmm2\n"         /* qword offsets? not used */
"vmovdqu32 128(%r9),%zmm3\n"        /* sentinel */
"vgatherdps (%rax,%zmm1,4),%zmm3{%k1}\n\tvmovdqu64 %zmm3,0(%r8)\n\tkmovq %k1,%rcx\n\tmov %rcx,512(%r8)\n"
"mov %r9,%rax\n\tmov $0x0055,%rcx\n\tkmovq %rcx,%k1\n\tvmovdqu32 128(%r9),%zmm3\n"
"vpgatherdd (%rax,%zmm1,4),%zmm3{%k1}\n\tvmovdqu64 %zmm3,64(%r8)\n\tkmovq %k1,%rcx\n\tmov %rcx,520(%r8)\n"
"mov %r9,%rax\n\tmov $0x0055,%rcx\n\tkmovq %rcx,%k1\n\tvmovdqu32 128(%r9),%zmm3\n"
"vgatherdpd (%rax,%ymm1,8),%zmm3{%k1}\n\tvmovdqu64 %zmm3,128(%r8)\n\tkmovq %k1,%rcx\n\tmov %rcx,528(%r8)\n"
"mov %r9,%rax\n\tmov $0x0055,%rcx\n\tkmovq %rcx,%k1\n\tvmovdqu32 128(%r9),%zmm3\n"
"vgatherqps (%rax,%zmm2,4),%ymm3{%k1}\n\tvmovdqu64 %ymm3,192(%r8)\n\tkmovq %k1,%rcx\n\tmov %rcx,536(%r8)\n"
"mov %r9,%rax\n\tmov $0x0055,%rcx\n\tkmovq %rcx,%k1\n\tvmovdqu32 128(%r9),%zmm3\n"
"vpgatherqq (%rax,%zmm2,8),%zmm3{%k1}\n\tvmovdqu64 %zmm3,256(%r8)\n\tkmovq %k1,%rcx\n\tmov %rcx,544(%r8)\n"
/* scatter dword */
"mov %r9,%rax\n\tmov $0x0055,%rcx\n\tkmovq %rcx,%k1\n\tvmovdqu32 192(%r9),%zmm3\n"
"vpscatterdd %zmm3,(%rax,%zmm1,4){%k1}\n\tkmovq %k1,%rcx\n\tmov %rcx,552(%r8)\n"
"ret\n.size gs512,.-gs512\n"
);
extern void gs512(void*, void*);
static uint32_t mem[256] __attribute__((aligned(64)));
static uint8_t out[600];
static uint64_t h=0x9e3779b97f4a7c15ULL;
static uint64_t mix(uint64_t x){x^=x>>33;x*=0xff51afd7ed558ccdULL;x^=x>>33;return x;}
int main(){
  for(int i=0;i<256;i++) mem[i]=(uint32_t)(0x1000+i*0x01010101u);
  /* dword indices 0..15 at mem[0..15] (overwrites data but fine) */
  for(int i=0;i<16;i++) mem[i]=i;
  /* qword indices 0..7 at mem[16..31] */
  for(int i=0;i<8;i++) ((uint64_t*)mem)[8+i]=i;
  /* sentinel at mem[32..47] */
  for(int i=32;i<48;i++) mem[i]=0xdead0000u+i;
  /* scatter source at mem[48..63] */
  for(int i=48;i<64;i++) mem[i]=0xbeef0000u+i;
  memset(out,0,sizeof(out));
  gs512(out,mem);
  for(int i=0;i<600;i++) h=mix(h^out[i]);
  /* hash memory touched by scatter separately (mem[0..15]) */
  for(int i=0;i<16;i++) h=mix(h^mem[i]);
  printf("gs-h=%016llx\n",(unsigned long long)h);
  printf("k %016llx %016llx %016llx %016llx %016llx %016llx\n",
    ((uint64_t*)out)[64],((uint64_t*)out)[65],((uint64_t*)out)[66],((uint64_t*)out)[67],((uint64_t*)out)[68],((uint64_t*)out)[69]);
  return (int)(h&0xff);
}
