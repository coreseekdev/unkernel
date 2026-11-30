// AVX-512 Stage 3 native oracle (unadvertised): VPERMD/Q/PS/PD,
// VPERMILPS/PD (imm/variable), VSHUFF/VSHUFI 32x4/64x2, VALIGND/Q,
// VINSERT/VEXTRACT 32x4/64x2, VPERMI2/T2, VEXPAND/VPCOMPRESS,
// VPBROADCASTB/W/D/Q and MB2Q/MW2D, VPSHUFB and VPSHUFD at 128/256/512.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
__asm__(
".text\n.globl perm3\n.type perm3,@function\n"
"perm3:\n"
"mov %rdi,%r8\n\tmov %rsi,%r9\n"
"vmovdqu32 0(%r9),%zmm1\n\tvmovdqu32 64(%r9),%zmm2\n"
"vpermd %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,0(%r8)\n"
"vpermq %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,64(%r8)\n"
"vpermps %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,128(%r8)\n"
"vpermpd %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,192(%r8)\n"
"vpermilps $0x1b,%zmm2,%zmm0\n\tvmovdqu64 %zmm0,256(%r8)\n"
"vpermilpd $0x5,%zmm2,%zmm0\n\tvmovdqu64 %zmm0,320(%r8)\n"
"vpermilps %zmm1,%zmm2,%zmm0\n\tvmovdqu64 %zmm0,384(%r8)\n"
"vpermilpd %zmm1,%zmm2,%zmm0\n\tvmovdqu64 %zmm0,448(%r8)\n"
"vshuff32x4 $0x1b,%zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,512(%r8)\n"
"vshuff64x2 $0xe4,%zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,576(%r8)\n"
"vshufi32x4 $0xe4,%zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,640(%r8)\n"
"vshufi64x2 $0x1b,%zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,704(%r8)\n"
"valignd $3,%zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,768(%r8)\n"
"valignq $3,%zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,832(%r8)\n"
"vinsertf32x4 $2,%xmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,896(%r8)\n"
"vinserti64x2 $1,%xmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,960(%r8)\n"
"vextractf32x4 $2,%zmm1,%xmm0\n\tvmovdqu64 %xmm0,1024(%r8)\n"
"vextracti64x2 $3,%zmm1,%xmm0\n\tvmovdqu64 %xmm0,1040(%r8)\n"
"vextractf32x4 $1,%zmm1,1056(%r8)\n"
"mov $0x55,%rax\n\tkmovq %rax,%k1\n"
"vpermi2d %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1088(%r8)\n"
"vpermt2d %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1152(%r8)\n"
"vpermi2b %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1216(%r8)\n"
"vpermt2q %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1280(%r8)\n"
"ret\n.size perm3,.-perm3\n"

".globl misc5\n.type misc5,@function\n"
"misc5:\n"
"mov %rdi,%r8\n\tmov %rsi,%r9\n"
"vmovdqu32 0(%r9),%zmm1\n\tvmovdqu32 64(%r9),%zmm2\n"
"mov $0x55,%rax\n\tkmovq %rax,%k1\n"
"vmovdqu32 0(%r9),%zmm0\n"
"vpexpandd %zmm2,%zmm0{%k1}\n\tvmovdqu64 %zmm0,0(%r8)\n"
"vmovdqu32 0(%r9),%zmm0\n"
"vpcompressd %zmm2,%zmm0{%k1}\n\tvmovdqu64 %zmm0,64(%r8)\n"
"mov %r8,%rax\n\tadd $128,%rax\n\tvpcompressd %zmm2,(%rax){%k1}\n"
"vpcompressd %zmm2,192(%r8){%k1}\n"
"vpbroadcastb %eax,%zmm0\n\tvmovdqu64 %zmm0,256(%r8)\n"
"vpbroadcastw %eax,%zmm0\n\tvmovdqu64 %zmm0,320(%r8)\n"
"vpbroadcastd %eax,%zmm0\n\tvmovdqu64 %zmm0,384(%r8)\n"
"vpbroadcastq %rax,%zmm0\n\tvmovdqu64 %zmm0,448(%r8)\n"
"mov $0x55,%rax\n\tkmovq %rax,%k2\n"
"vpbroadcastmb2q %k2,%zmm0\n\tvmovdqu64 %zmm0,512(%r8)\n"
"vpbroadcastmw2d %k2,%zmm0\n\tvmovdqu64 %zmm0,576(%r8)\n"
"vpshufb %zmm1,%zmm2,%zmm0\n\tvmovdqu64 %zmm0,640(%r8)\n"
"vpshufd $0x1b,%zmm2,%zmm0\n\tvmovdqu64 %zmm0,704(%r8)\n"
"ret\n.size misc5,.-misc5\n"
);
extern void perm3(void*, const void*);
extern void misc5(void*, const void*);
static uint32_t in[64] __attribute__((aligned(64)));
static uint8_t op[1344], om[768];
static uint64_t h=0x9e3779b97f4a7c15ULL;
static uint64_t mix(uint64_t x){x^=x>>33;x*=0xff51afd7ed558ccdULL;x^=x>>33;return x;}
int main(){
  for(int i=0;i<64;i++) in[i]=(uint32_t)(i*0x01010101u + 0x40404040u);
  memset(op,0,sizeof(op)); memset(om,0,sizeof(om));
  perm3(op,in); misc5(om,in);
  for(int i=0;i<1344;i++) h=mix(h^op[i]);
  for(int i=0;i<768;i++) h=mix(h^om[i]);
  printf("stage3-h=%016llx\n",(unsigned long long)h);
  printf("p %08x %08x %08x %08x\n",((uint32_t*)op)[0],((uint32_t*)op)[16],((uint32_t*)op)[32],((uint32_t*)op)[48]);
  printf("m %08x %08x %08x %08x %08x\n",((uint32_t*)om)[0],((uint32_t*)om)[16],((uint32_t*)om)[32],((uint32_t*)om)[64],((uint32_t*)om)[160]);
  return (int)(h&0xff);
}
