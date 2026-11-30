// AVX-512BW native oracle: byte/word arithmetic, min/max, average, SAD,
// multiply/high/high-unsigned/mulhrs, packs/unpacks, saturating VPMOVS*/
// VPMOVUS* narrowing, VDBPSADBW, VPALIGNR, VPSHUFHW/LW, VPERMW, masked
// VPADDB and masked narrowing.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
__asm__(
".text\n.globl bwbin\n.type bwbin,@function\n"
"bwbin:\n\tmov %rdi,%r8\n\tmov %rsi,%r9\n"
"vmovdqu64 0(%r9),%zmm1\n\tvmovdqu64 64(%r9),%zmm2\n"
"vpaddb %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,0(%r8)\n"
"vpaddw %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,64(%r8)\n"
"vpsubb %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,128(%r8)\n"
"vpsubw %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,192(%r8)\n"
"vpmullw %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,256(%r8)\n"
"vpmulhw %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,320(%r8)\n"
"vpmulhuw %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,384(%r8)\n"
"vpmulhrsw %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,448(%r8)\n"
"vpavgb %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,512(%r8)\n"
"vpavgw %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,576(%r8)\n"
"vpsadbw %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,640(%r8)\n"
"vpminub %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,704(%r8)\n"
"vpminsb %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,768(%r8)\n"
"vpminuw %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,832(%r8)\n"
"vpminsw %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,896(%r8)\n"
"vpmaxub %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,960(%r8)\n"
"vpmaxsb %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1024(%r8)\n"
"vpmaxuw %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1088(%r8)\n"
"vpmaxsw %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1152(%r8)\n"
"vpacksswb %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1216(%r8)\n"
"vpackuswb %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1280(%r8)\n"
"vpackssdw %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1344(%r8)\n"
"vpackusdw %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1408(%r8)\n"
"vpunpcklbw %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1472(%r8)\n"
"vpunpcklwd %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1536(%r8)\n"
"vpunpckhbw %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1600(%r8)\n"
"vpunpckhwd %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1664(%r8)\n"
"ret\n.size bwbin,.-bwbin\n"
".globl bwuni\n.type bwuni,@function\n"
"bwuni:\n\tmov %rdi,%r8\n\tmov %rsi,%r9\n"
"vmovdqu64 0(%r9),%zmm1\n"
"vpmovswb %zmm1,%ymm2\n\tvmovdqu64 %ymm2,0(%r8)\n"
"vpmovuswb %zmm1,%ymm2\n\tvmovdqu64 %ymm2,32(%r8)\n"
"vpmovsdb %zmm1,%xmm2\n\tvmovdqu64 %xmm2,64(%r8)\n"
"vpmovusdb %zmm1,%xmm2\n\tvmovdqu64 %xmm2,80(%r8)\n"
"vpmovsqb %zmm1,%xmm2\n\tvmovdqu64 %xmm2,96(%r8)\n"
"vpmovusqb %zmm1,%xmm2\n\tvmovdqu64 %xmm2,112(%r8)\n"
"vmovdqu64 64(%r9),%zmm2\n"
"vdbpsadbw $3,%zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,128(%r8)\n"
"vdbpsadbw $0,%zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,192(%r8)\n"
"vpalignr $3,%zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,256(%r8)\n"
"vpshufhw $0x1b,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,320(%r8)\n"
"vpshuflw $0x1b,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,384(%r8)\n"
"vpermw %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,448(%r8)\n"
"mov $0x5555,%rax\n\tkmovq %rax,%k1\n"
"vpaddb %zmm2,%zmm1,%zmm0{%k1}{z}\n\tvmovdqu64 %zmm0,512(%r8)\n"
"mov $0x5555,%rax\n\tkmovq %rax,%k1\n"
"vpmovswb %zmm1,%ymm2{%k1}{z}\n\tvmovdqu64 %ymm2,576(%r8)\n"
"vpshufb %zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,608(%r8)\n"
"ret\n.size bwuni,.-bwuni\n"
);
extern void bwbin(void*, const void*);
extern void bwuni(void*, const void*);
static uint8_t in[128] __attribute__((aligned(64))), out[1792], out2[704];
static uint64_t h=0x9e3779b97f4a7c15ULL;
static uint64_t mix(uint64_t x){x^=x>>33;x*=0xff51afd7ed558ccdULL;x^=x>>33;return x;}
int main(){for(int i=0;i<128;i++)in[i]=(uint8_t)(i*37+11);memset(out,0,sizeof(out));memset(out2,0,sizeof(out2));bwbin(out,in);bwuni(out2,in);for(int i=0;i<1696;i++)h=mix(h^out[i]);for(int i=0;i<704;i++)h=mix(h^out2[i]);printf("bw-h=%016llx\n",(unsigned long long)h);return (int)(h&0xff);}
