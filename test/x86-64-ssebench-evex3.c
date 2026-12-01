// AVX-512 Stage 2 native oracle (unadvertised): remaining compares
// (VCMPPS/PD predicates, VPCMPB/W/UB/UW/D/Q, VPTESTM/NM, VPMOV*2M), blends,
// narrowing/widening moves including VPMOVM2, immediate/register/variable
// shifts and rotates, VPTERNLOG, VPABS, saturating add/sub, VPMADDWD/
// VPMADDUBSW, VSQRTPS/PD and 128/256/512 forms. Packed-softfloat NaN
// sign/payload differences are normalized; flags and other results compare
// exactly.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

__asm__(
".text\n"
".globl cmp3\n.type cmp3,@function\n"
"cmp3:\n"
"mov %rdi,%r8\n\tmov %rsi,%r9\n"
"vmovdqu32 0(%r9),%zmm1\n\tvmovdqu32 64(%r9),%zmm2\n"
"vcmpps $0,%zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,0(%r8)\n"
"vcmpps $1,%zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,8(%r8)\n"
"vcmpps $2,%zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,16(%r8)\n"
"vcmpps $4,%zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,24(%r8)\n"
"vcmpps $7,%zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,32(%r8)\n"
"vcmpps $8,%zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,40(%r8)\n"
"vcmppd $1,%zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,48(%r8)\n"
"mov %r9,%rax\n\t.byte 0x62,0xf1,0x74,0x58,0xc2,0x08,0x01\n\tkmovq %k1,%rax\n\tmov %rax,56(%r8)\n"
"vpcmpd $0,%zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,64(%r8)\n"
"vpcmpd $1,%zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,72(%r8)\n"
"vpcmpd $6,%zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,80(%r8)\n"
"vpcmpud $1,%zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,88(%r8)\n"
"vpcmpq $1,%zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,96(%r8)\n"
"vpcmpuq $4,%zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,104(%r8)\n"
"vpcmpb $0,%zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,112(%r8)\n"
"vpcmpw $1,%zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,120(%r8)\n"
"vpcmpub $2,%zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,128(%r8)\n"
"vpcmpuw $6,%zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,136(%r8)\n"
"vptestmd %zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,144(%r8)\n"
"vptestmq %zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,152(%r8)\n"
"vptestmb %zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,160(%r8)\n"
"vptestmw %zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,168(%r8)\n"
"vptestnmd %zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,176(%r8)\n"
"vptestnmq %zmm2,%zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,184(%r8)\n"
"vpmovb2m %zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,192(%r8)\n"
"vpmovw2m %zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,200(%r8)\n"
"vpmovd2m %zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,208(%r8)\n"
"vpmovq2m %zmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,216(%r8)\n"
"ret\n.size cmp3,.-cmp3\n"

".globl blend3\n.type blend3,@function\n"
"blend3:\n"
"mov %rdi,%r8\n\tmov %rsi,%r9\n"
"vmovdqu32 0(%r9),%zmm1\n\tvmovdqu32 64(%r9),%zmm2\n"
"mov $0x5555,%rax\n\tkmovq %rax,%k1\n"
"vmovdqu32 0(%r9),%zmm0\n"
"vblendmps %zmm2,%zmm1,%zmm0{%k1}\n\tvmovdqu64 %zmm0,0(%r8)\n"
"vblendmpd %zmm2,%zmm1,%zmm0{%k1}{z}\n\tvmovdqu64 %zmm0,64(%r8)\n"
"vpblendmd %zmm2,%zmm1,%zmm0{%k1}\n\tvmovdqu64 %zmm0,128(%r8)\n"
"vpblendmq %zmm2,%zmm1,%zmm0{%k1}{z}\n\tvmovdqu64 %zmm0,192(%r8)\n"
"mov $0xaaaa,%rax\n\tkmovq %rax,%k2\n"
"vpblendmb %zmm2,%zmm1,%zmm0{%k2}\n\tvmovdqu64 %zmm0,256(%r8)\n"
"vpblendmw %zmm2,%zmm1,%zmm0{%k2}{z}\n\tvmovdqu64 %zmm0,320(%r8)\n"
"vblendmps 64(%r9){1to16},%zmm1,%zmm0{%k2}\n\tvmovdqu64 %zmm0,384(%r8)\n"
"ret\n.size blend3,.-blend3\n"

".globl pmov3\n.type pmov3,@function\n"
"pmov3:\n"
"mov %rdi,%r8\n\tmov %rsi,%r9\n"
"vmovdqu64 0(%r9),%zmm1\n"
"vpmovqb %zmm1,%xmm2\n\tvmovdqu64 %xmm2,0(%r8)\n"
"vpmovqw %zmm1,%xmm2\n\tvmovdqu64 %xmm2,32(%r8)\n"
"vpmovqd %zmm1,%ymm2\n\tvmovdqu64 %ymm2,64(%r8)\n"
"vpmovwb %zmm1,%ymm2\n\tvmovdqu64 %ymm2,96(%r8)\n"
"vpmovdw %zmm1,%ymm2\n\tvmovdqu64 %ymm2,128(%r8)\n"
"vpmovdb %zmm1,%xmm2\n\tvmovdqu64 %xmm2,160(%r8)\n"
"mov $0x5555,%rax\n\tkmovq %rax,%k1\n"
"vmovdqu64 0(%r9),%zmm3\n"
"vpmovqd %zmm1,%ymm2{%k1}\n\tvmovdqu64 %ymm2,192(%r8)\n"
"vpmovqb %zmm1,%xmm2{%k1}{z}\n\tvmovdqu64 %xmm2,224(%r8)\n"
"vpmovqb %zmm1,256(%r8){%k1}\n"
"vpmovqd %zmm1,320(%r8){%k1}\n"
"vpmovsxbw %ymm1,%zmm2\n\tvmovdqu64 %zmm2,384(%r8)\n"
"vpmovsxbd %xmm1,%zmm2\n\tvmovdqu64 %zmm2,448(%r8)\n"
"vpmovsxbq %xmm1,%zmm2\n\tvmovdqu64 %zmm2,512(%r8)\n"
"vpmovsxwd %ymm1,%zmm2\n\tvmovdqu64 %zmm2,576(%r8)\n"
"vpmovsxwq %xmm1,%zmm2\n\tvmovdqu64 %zmm2,640(%r8)\n"
"vpmovsxdq %ymm1,%zmm2\n\tvmovdqu64 %zmm2,704(%r8)\n"
"vpmovzxbw %ymm1,%zmm2\n\tvmovdqu64 %zmm2,768(%r8)\n"
"vpmovzxbd %xmm1,%zmm2\n\tvmovdqu64 %zmm2,832(%r8)\n"
"vpmovzxbq %xmm1,%zmm2\n\tvmovdqu64 %zmm2,896(%r8)\n"
"vpmovzxwd %ymm1,%zmm2\n\tvmovdqu64 %zmm2,960(%r8)\n"
"vpmovzxwq %xmm1,%zmm2\n\tvmovdqu64 %zmm2,1024(%r8)\n"
"vpmovzxdq %ymm1,%zmm2\n\tvmovdqu64 %zmm2,1088(%r8)\n"
"vpmovsxbw %ymm1,%zmm2{%k1}{z}\n\tvmovdqu64 %zmm2,1152(%r8)\n"
"mov $0x00ff,%rax\n\tkmovq %rax,%k2\n"
"vpmovm2b %k2,%xmm3\n\tvmovdqu64 %xmm3,1216(%r8)\n"
"vpmovm2w %k2,%ymm3\n\tvmovdqu64 %ymm3,1248(%r8)\n"
"vpmovm2d %k2,%zmm3\n\tvmovdqu64 %zmm3,1280(%r8)\n"
"vpmovm2q %k2,%zmm3\n\tvmovdqu64 %zmm3,1344(%r8)\n"
"ret\n.size pmov3,.-pmov3\n"

".globl shift3\n.type shift3,@function\n"
"shift3:\n"
"mov %rdi,%r8\n\tmov %rsi,%r9\n"
"vmovdqu64 0(%r9),%zmm1\n"
"vpsllw $3,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,0(%r8)\n"
"vpsrlw $3,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,64(%r8)\n"
"vpsraw $3,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,128(%r8)\n"
"vpslld $5,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,192(%r8)\n"
"vpsrld $5,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,256(%r8)\n"
"vpsrad $5,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,320(%r8)\n"
"vpsllq $7,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,384(%r8)\n"
"vpsrlq $7,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,448(%r8)\n"
"vpsllw $100,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,512(%r8)\n"
"vprold $3,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,576(%r8)\n"
"vprolq $3,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,640(%r8)\n"
"vprord $3,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,704(%r8)\n"
"vprorq $3,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,768(%r8)\n"
"vmovdqu64 64(%r9),%xmm3\n"
"vpsllw %xmm3,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,832(%r8)\n"
"vpsrld %xmm3,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,896(%r8)\n"
"vpsraq %xmm3,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,960(%r8)\n"
"vmovdqu64 0(%r9),%zmm4\n"
"vpsllvw %zmm4,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,1024(%r8)\n"
"vpsllvd %zmm4,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,1088(%r8)\n"
"vpsllvq %zmm4,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,1152(%r8)\n"
"vpsrlvd %zmm4,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,1216(%r8)\n"
"vpsravd %zmm4,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,1280(%r8)\n"
"vprolvd %zmm4,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,1344(%r8)\n"
"vprorvq %zmm4,%zmm1,%zmm2\n\tvmovdqu64 %zmm2,1408(%r8)\n"
"ret\n.size shift3,.-shift3\n"

".globl small3\n"
".type small3,@function\n"
"small3:\n"
"mov %rdi,%r8\n\tmov %rsi,%r9\n"
"vmovdqu32 0(%r9),%xmm1\n\tvmovdqu32 16(%r9),%xmm2\n"
"vcmpps $1,%xmm2,%xmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,0(%r8)\n"
"vpcmpgtd %xmm2,%xmm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,8(%r8)\n"
"mov $0x0005,%rax\n\tkmovq %rax,%k1\n"
"vmovdqu32 0(%r9),%xmm0\n"
"vblendmps %xmm2,%xmm1,%xmm0{%k1}{z}\n\tvmovdqu64 %xmm0,16(%r8)\n"
"vpmovsxbd %xmm1,%xmm2{%k1}{z}\n\tvmovdqu64 %xmm2,32(%r8)\n"
"vpmovzxbw %xmm1,%ymm2{%k1}\n\tvmovdqu64 %ymm2,48(%r8)\n"
"vpmovqd %xmm1,%xmm2\n\tvmovdqu64 %xmm2,80(%r8)\n"
"vpmovqb %xmm1,%xmm2\n\tvmovdqu64 %xmm2,96(%r8)\n"
"vpslld $3,%xmm1,%xmm2\n\tvmovdqu64 %xmm2,112(%r8)\n"
"vpsllvd %xmm2,%xmm1,%xmm0\n\tvmovdqu64 %xmm0,128(%r8)\n"
"vprold $5,%xmm1,%xmm2\n\tvmovdqu64 %xmm2,144(%r8)\n"
"vmovdqu32 0(%r9),%xmm0\n"
"vpternlogd $0x96,%xmm2,%xmm1,%xmm0\n\tvmovdqu64 %xmm0,160(%r8)\n"
"vsqrtps %xmm1,%xmm0\n\tvmovdqu64 %xmm0,176(%r8)\n"
"vmovdqu32 0(%r9),%ymm1\n\tvmovdqu32 32(%r9),%ymm2\n"
"vcmpps $4,%ymm2,%ymm1,%k1\n\tkmovq %k1,%rax\n\tmov %rax,192(%r8)\n"
"vpblendmd %ymm2,%ymm1,%ymm0{%k1}\n\tvmovdqu64 %ymm0,200(%r8)\n"
"vpmovzxwd %xmm1,%ymm2{%k1}{z}\n\tvmovdqu64 %ymm2,232(%r8)\n"
"vpsrlvd %ymm2,%ymm1,%ymm0\n\tvmovdqu64 %ymm0,264(%r8)\n"
"vpmovm2d %k1,%ymm2\n\tvmovdqu64 %ymm2,296(%r8)\n"
"ret\n.size small3,.-small3\n"

".globl misc3\n.type misc3,@function\n"
"misc3:\n"
"mov %rdi,%r8\n\tmov %rsi,%r9\n"
"vmovdqu32 0(%r9),%zmm1\n\tvmovdqu32 64(%r9),%zmm2\n"
"vmovdqu32 0(%r9),%zmm0\n"
"vpternlogd $0x96,%zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,0(%r8)\n"
"vpternlogd $0xe8,%zmm2,%zmm1,%zmm0\n\tvmovdqu64 %zmm0,64(%r8)\n"
"vmovdqu64 0(%r9),%zmm3\n\tvmovdqu64 64(%r9),%zmm4\n"
"vpternlogq $0x96,%zmm3,%zmm4,%zmm0\n\tvmovdqu64 %zmm0,128(%r8)\n"
"vpabsb %zmm3,%zmm0\n\tvmovdqu64 %zmm0,192(%r8)\n"
"vpabsw %zmm3,%zmm0\n\tvmovdqu64 %zmm0,256(%r8)\n"
"vpabsd %zmm3,%zmm0\n\tvmovdqu64 %zmm0,320(%r8)\n"
"vpabsq %zmm3,%zmm0\n\tvmovdqu64 %zmm0,384(%r8)\n"
"vpaddsb %zmm4,%zmm3,%zmm0\n\tvmovdqu64 %zmm0,448(%r8)\n"
"vpaddsw %zmm4,%zmm3,%zmm0\n\tvmovdqu64 %zmm0,512(%r8)\n"
"vpaddusb %zmm4,%zmm3,%zmm0\n\tvmovdqu64 %zmm0,576(%r8)\n"
"vpaddusw %zmm4,%zmm3,%zmm0\n\tvmovdqu64 %zmm0,640(%r8)\n"
"vpsubsb %zmm4,%zmm3,%zmm0\n\tvmovdqu64 %zmm0,704(%r8)\n"
"vpsubsw %zmm4,%zmm3,%zmm0\n\tvmovdqu64 %zmm0,768(%r8)\n"
"vpsubusb %zmm4,%zmm3,%zmm0\n\tvmovdqu64 %zmm0,832(%r8)\n"
"vpsubusw %zmm4,%zmm3,%zmm0\n\tvmovdqu64 %zmm0,896(%r8)\n"
"vpmaddwd %zmm4,%zmm3,%zmm0\n\tvmovdqu64 %zmm0,960(%r8)\n"
"vpmaddubsw %zmm4,%zmm3,%zmm0\n\tvmovdqu64 %zmm0,1024(%r8)\n"
"vmovdqu32 0(%r9),%zmm5\n"
"vsqrtps %zmm5,%zmm0\n\tvmovdqu64 %zmm0,1088(%r8)\n"
"vmovupd 0(%r9),%zmm5\n"
"vsqrtpd %zmm5,%zmm0\n\tvmovdqu64 %zmm0,1152(%r8)\n"
"vsqrtps {rn-sae},%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1216(%r8)\n"
"vsqrtps {rz-sae},%zmm1,%zmm0\n\tvmovdqu64 %zmm0,1280(%r8)\n"
"stmxcsr 1344(%r8)\n"
"ret\n.size misc3,.-misc3\n"
);

extern void cmp3(void*, const void*);
extern void blend3(void*, const void*);
extern void pmov3(void*, const void*);
extern void shift3(void*, const void*);
extern void misc3(void*, const void*);
extern void small3(void*, const void*);

static uint32_t in[128] __attribute__((aligned(64)));
static uint8_t oc[256], ob[512], op[1408], os[1472], om[1408], osm[384];
static uint64_t h=0x9e3779b97f4a7c15ULL;
static uint64_t mix(uint64_t x){x^=x>>33;x*=0xff51afd7ed558ccdULL;x^=x>>33;return x;}
int main(){
  for(int i=0;i<128;i++) in[i]=(uint32_t)(i*0x01010101u + 0x80800000u);
  in[0]=0x3f800000; in[4]=0xbf800000; in[8]=0x40000000; in[12]=0x00000001;
  in[16]=0x3f800000; in[20]=0x40000000; in[24]=0xbf800000; in[28]=0x00000001;
  in[32]=0xffffffff; in[36]=0x80000000; in[40]=0x00000001; in[44]=0x7fffffff;
  in[48]=0xffffffff; in[52]=0x80000000; in[56]=0x00000001; in[60]=0x7fffffff;
  for(int i=0;i<16;i++) in[16+i]=in[i];
  in[16]=0x40000000; in[20]=0x40000000;
  memset(oc,0,sizeof(oc)); memset(ob,0,sizeof(ob)); memset(op,0,sizeof(op));
  memset(os,0,sizeof(os)); memset(om,0,sizeof(om)); memset(osm,0,sizeof(osm));
  cmp3(oc,in); blend3(ob,in); pmov3(op,in); shift3(os,in); misc3(om,in); small3(osm,in);
  /* Normalize packed-softfloat NaN sign/payload (documented deviation). */
  for(int i=0;i<1408/4;i++){
    uint32_t w=((uint32_t*)om)[i];
    if((w&0x7f800000u)==0x7f800000u && (w&0x007fffffu)!=0) ((uint32_t*)om)[i]=0x7fc00000u;
  }
  for(int i=0;i<384/4;i++){
    uint32_t w=((uint32_t*)osm)[i];
    if((w&0x7f800000u)==0x7f800000u && (w&0x007fffffu)!=0) ((uint32_t*)osm)[i]=0x7fc00000u;
  }
  uint64_t g[5]={0x9e3779b97f4a7c15ULL,0x9e3779b97f4a7c15ULL,0x9e3779b97f4a7c15ULL,0x9e3779b97f4a7c15ULL,0x9e3779b97f4a7c15ULL};
  for(int i=0;i<256;i++){g[0]=mix(g[0]^oc[i]);h=mix(h^oc[i]);}
  for(int i=0;i<512;i++){g[1]=mix(g[1]^ob[i]);h=mix(h^ob[i]);}
  for(int i=0;i<1408;i++){g[2]=mix(g[2]^op[i]);h=mix(h^op[i]);}
  for(int i=0;i<1472;i++){g[3]=mix(g[3]^os[i]);h=mix(h^os[i]);}
  for(int i=0;i<1408;i++){g[4]=mix(g[4]^om[i]);h=mix(h^om[i]);}
  for(int i=0;i<384;i++) h=mix(h^osm[i]);
  printf("evex3-h=%016llx\n",(unsigned long long)h);
  printf("sm %016llx %016llx %016llx %016llx\n",((uint64_t*)osm)[0],((uint64_t*)osm)[2],((uint64_t*)osm)[4],((uint64_t*)osm)[37]);
  printf("g %016llx %016llx %016llx %016llx %016llx\n",(unsigned long long)g[0],(unsigned long long)g[1],(unsigned long long)g[2],(unsigned long long)g[3],(unsigned long long)g[4]);
  printf("cmp %016llx %016llx %016llx\n",(unsigned long long)((uint64_t*)oc)[0],(unsigned long long)((uint64_t*)oc)[24],(unsigned long long)((uint64_t*)oc)[27]);
  printf("blend %016llx %016llx %016llx\n",((uint64_t*)ob)[0],((uint64_t*)ob)[2],((uint64_t*)ob)[4]);
  printf("pmov %016llx %016llx %016llx\n",((uint64_t*)op)[0],((uint64_t*)op)[10],((uint64_t*)op)[64]);
  printf("misc %016llx %016llx %016llx %016llx\n",((uint64_t*)om)[0],((uint64_t*)om)[24],((uint64_t*)om)[70],((uint64_t*)om)[160]);
  return (int)(h&0xff);
}
