// x87 fixture: arithmetic, conversions (all FCW rounding modes), comparisons,
// stack/tag-word/overflow/underflow, FNSTENV/FLDENV/FNSAVE/FRSTOR, BCD,
// FXTRACT/FPREM/FPREM1/FSCALE/FRNDINT/FSQRT and integer loads.  The native
// binary, the interpreter and the JIT must agree exactly.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

static uint64_t H;
static uint64_t mix(uint64_t x){x^=x>>33;x*=0xff51afd7ed558ccdULL;x^=x>>33;return x;}
static void fold(uint64_t v){H=mix(H^v);}
static void fold16(uint16_t v){fold(v);}
static void fold10(const unsigned char *p){for(int i=0;i<10;i++) fold(p[i]);}
static uint8_t fxs[512] __attribute__((aligned(16)));
static uint8_t env[32] __attribute__((aligned(16)));

static void state(void){
  memset(env,0xcc,sizeof env);
  asm volatile("fnstenv %0":"=m"(*(unsigned char(*)[28])env)::"memory");
  fold16(*(uint16_t*)(env+0));
  fold16(*(uint16_t*)(env+4));
  fold16(*(uint16_t*)(env+8));
}
static void regs(void){
  memset(fxs,0xcc,sizeof fxs);
  asm volatile("fxsave %0":"=m"(*(unsigned char(*)[512])fxs)::"memory");
  for(int i=0;i<8;i++) fold10(fxs+32+i*16);
}
static void st(void){ state(); regs(); }
static void init(void){ asm volatile("fninit"); }
static void push(long double v){ asm volatile("fldt %0"::"m"(v)); }
static long double popv(void){ long double v; asm volatile("fstpt %0":"=m"(v)::"memory"); return v; }
static void foldv(long double v){ unsigned char b[10]; memcpy(b,&v,10); fold10(b); }
static void setcw(uint16_t cw){ asm volatile("fldcw %0"::"m"(cw)); }
static uint16_t getsw(void){ uint16_t s; asm volatile("fnstsw %0":"=m"(s)); return s; }

static long double vals[] = { 0.0L, -0.0L, 1.0L, -1.0L, 1.5L, -2.5L, 3.0L, -4.0L, 0.5L, 2.0L, 0.25L, 8.0L };
#define NV (int)(sizeof(vals)/sizeof(vals[0]))

static void fam_arith(void){
  for(int i=0;i<NV;i++) for(int j=0;j<NV;j++){
    init(); push(vals[j]); push(vals[i]);
    asm volatile("faddp %st, %st(1)");
    foldv(popv()); st();
    init(); push(vals[j]); push(vals[i]);
    asm volatile("fsubp %st, %st(1)");
    foldv(popv()); st();
    init(); push(vals[j]); push(vals[i]);
    asm volatile("fsubrp %st, %st(1)");
    foldv(popv()); st();
    init(); push(vals[j]); push(vals[i]);
    asm volatile("fmulp %st, %st(1)");
    foldv(popv()); st();
    init(); push(vals[j]); push(vals[i]);
    asm volatile("fdivp %st, %st(1)");
    foldv(popv()); st();
    init(); push(vals[j]); push(vals[i]);
    asm volatile("fdivrp %st, %st(1)");
    foldv(popv()); st();
    init(); push(vals[j]); push(vals[i]);
    asm volatile("fcomip %st(1), %st");
    fold(getsw()); st();
  }
}

static void fam_conv(void){
  for(int i=0;i<NV;i++){
    for(int rc=0;rc<4;rc++){
      uint16_t cw=0x037f; cw=(cw&~0x0c00)|(rc<<10);
      init(); setcw(cw); push(vals[i]);
      int16_t w; int32_t d; int64_t q;
      asm volatile("fistps %0":"=m"(w)::"memory");
      fold(w); fold(getsw()); st();
      init(); setcw(cw); push(vals[i]);
      asm volatile("fistpl %0":"=m"(d)::"memory");
      fold(d); fold(getsw()); st();
      init(); setcw(cw); push(vals[i]);
      asm volatile("fistpll %0":"=m"(q)::"memory");
      fold(q); fold(getsw()); st();
      init(); setcw(cw); push(vals[i]);
      asm volatile("fisttpll %0":"=m"(q)::"memory");
      fold(q); fold(getsw()); st();
      init(); setcw(cw); push(vals[i]);
      float f; asm volatile("fstps %0":"=m"(f)::"memory");
      { uint32_t u; memcpy(&u,&f,4); fold(u); } fold(getsw()); st();
      init(); setcw(cw); push(vals[i]);
      double dbl; asm volatile("fstpl %0":"=m"(dbl)::"memory");
      { uint64_t u; memcpy(&u,&dbl,8); fold(u); } fold(getsw()); st();
      init(); setcw(cw); push(vals[i]);
      long double ld; asm volatile("fstpt %0":"=m"(ld)::"memory");
      foldv(ld); fold(getsw()); st();
    }
    init(); push(vals[i]);
    asm volatile("frndint"); foldv(popv()); st();
    init(); push(vals[i]);
    asm volatile("fsqrt"); foldv(popv()); st();
    init(); push(vals[i]);
    asm volatile("fchs"); foldv(popv()); st();
    init(); push(vals[i]);
    asm volatile("fabs"); foldv(popv()); st();
  }
  // integer loads
  int16_t w=-1234; int32_t d=123456789; int64_t q=-1234567890123LL;
  init(); asm volatile("filds %0"::"m"(w)); foldv(popv()); st();
  init(); asm volatile("fildl %0"::"m"(d)); foldv(popv()); st();
  init(); asm volatile("fildll %0"::"m"(q)); foldv(popv()); st();
}

static void fam_unary(void){
  // Transcendentals (FSIN/FCOS/FSINCOS/FPTAN/FPATAN/F2XM1/FYL2X/FYL2XP1)
  // execute (see the no-#UD unit test) but their finite-argument results are
  // the hardware's own approximations, not a correctly rounded function, so
  // they are not part of this bit-exact oracle yet.
  for(int i=0;i<NV;i++){
    init(); push(vals[i]); asm volatile("fsqrt"); foldv(popv()); st();
    init(); push(vals[i]); asm volatile("frndint"); foldv(popv()); st();
    init(); push(vals[i]); asm volatile("fxtract"); { long double a=popv(); foldv(a);} st();
    init(); push(3.0L); push(vals[i]); asm volatile("fprem"); foldv(popv()); st();
    init(); push(3.0L); push(vals[i]); asm volatile("fprem1"); foldv(popv()); st();
    init(); push(2.0L); push(vals[i]); asm volatile("fscale"); foldv(popv()); st();
    init(); push(vals[i]); asm volatile("fchs"); foldv(popv()); st();
    init(); push(vals[i]); asm volatile("fabs"); foldv(popv()); st();
  }
  // integer loads
  int16_t w=-1234; int32_t d=123456789; int64_t q=-1234567890123LL;
  init(); asm volatile("filds %0"::"m"(w)); foldv(popv()); st();
  init(); asm volatile("fildl %0"::"m"(d)); foldv(popv()); st();
  init(); asm volatile("fildll %0"::"m"(q)); foldv(popv()); st();
}

static void fam_cmp(void){
  for(int i=0;i<NV;i++) for(int j=0;j<NV;j++){
    init(); push(vals[j]); push(vals[i]);
    asm volatile("fucomip %st(1), %st"); fold(getsw()); st();
    init(); push(vals[j]); push(vals[i]);
    asm volatile("fcomip %st(1), %st"); fold(getsw()); st();
    init(); push(vals[j]); push(vals[i]);
    asm volatile("fucompp"); fold(getsw()); st();
    init(); push(vals[j]); push(vals[i]);
    asm volatile("fcompp"); fold(getsw()); st();
    init(); push(vals[i]); asm volatile("ftst"); fold(getsw()); st();
    init(); push(vals[i]); asm volatile("fxam"); fold(getsw()); st();
  }
}

static void fam_stack(void){
  // overflow
  init(); for(int i=0;i<10;i++){ long double v=i; push(v);} st();
  // push/pop/ffree/fincstp/fdecstp
  init(); for(int i=1;i<=4;i++){ long double v=i; push(v);} st();
  asm volatile("ffree %st(2)"); st();
  asm volatile("fincstp"); st();
  asm volatile("fdecstp"); st();
  asm volatile("fxch %st(1)"); st();
  for(int i=0;i<4;i++){ asm volatile("fstp %st(0)"); } st();
  // underflow
  init(); {long double v=1; push(v);} asm volatile("fadd %st(1), %st(0)"); st();
  // fcmov
  init(); {long double a=1,b=2; push(a); push(b);} st();
  asm volatile("fnclex");
  asm volatile("fcmovb %st(1), %st(0)"); st();
}

static void fam_env(void){
  uint8_t area[128] __attribute__((aligned(16)));
  init(); {long double a=1.5L,b=2.5L; push(a); push(b);} 
  memset(area,0xcc,sizeof area);
  asm volatile("fnsave %0":"=m"(*(unsigned char(*)[108])area)::"memory");
  fold10(area); fold16(*(uint16_t*)(area+4)); fold16(*(uint16_t*)(area+8));
  for(int i=0;i<8;i++) fold10(area+28+i*10);
  st();
  memset(area,0xcc,sizeof area);
  init(); {long double a=3.5L; push(a);}
  asm volatile("fnstenv %0":"=m"(*(unsigned char(*)[28])area)::"memory");
  memset(area+8,0xff,2); // keep ftw? reload env
  asm volatile("fldenv %0"::"m"(*(unsigned char(*)[28])area));
  st();
  init(); {long double a=4.5L; push(a);}
  asm volatile("frstor %0"::"m"(*(unsigned char(*)[108])area));
  st();
  init(); asm volatile("fnclex"); st();
  init(); asm volatile("fnop"); st();
}

static void fam_bcd(void){
  uint8_t b[10]; 
  for(int t=0;t<6;t++){
    memset(b,0,10);
    b[0]=0x34; b[1]=0x12; b[2]=0x56; b[3]=0x78; b[4]=0x90;
    if(t&1) b[9]=0x80;
    if(t==2) b[4]=0x0a; // invalid digit
    init();
    asm volatile("fbld %0"::"m"(*(unsigned char(*)[10])b));
    foldv(popv()); st();
  }
  long double vals2[]={0.0L,1.0L,-1.0L,1234.5L,-1234.5L,1e17L,-1e17L,1e19L,INFINITY,NAN};
  for(int i=0;i<(int)(sizeof(vals2)/sizeof(vals2[0]));i++){
    memset(b,0xcc,10); init(); push(vals2[i]);
    asm volatile("fbstp %0":"=m"(*(unsigned char(*)[10])b)::"memory");
    fold10(b); fold(getsw()); st();
  }
}

int main(void){
  struct { const char *name; void (*fn)(void); } fam[] = {
    {"arith",fam_arith},{"conv",fam_conv},{"unary",fam_unary},
    {"cmp",fam_cmp},{"stack",fam_stack},{"env",fam_env},{"bcd",fam_bcd},
  };
  uint64_t total = 0x9e3779b97f4a7c15ULL;
  for(unsigned f=0;f<sizeof(fam)/sizeof(fam[0]);f++){
    H=0x9e3779b97f4a7c15ULL; init(); fam[f].fn();
    total = mix(total ^ H);
  }
  printf("x87-h=%016llx\n", (unsigned long long)total);
  return (int)(total & 0xff);
}
