// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! x86-64 instruction decode: legacy and REX prefixes, ModRM/SIB and
//! address-size handling, immediates, and the routing of an opcode to an
//! `Op` (plus, for SSE, its sub-op). The decoder reads exactly the bytes the
//! instruction needs, byte by byte through the MMU, so a fetch fault is
//! reported on the byte that faults and never ahead of the instruction.
//!
//! The decoded form (`Insn`) keeps the architectural operands as ModRM
//! fields; exec.zig reads them (all faulting reads before any
//! architectural write, so a faulting instruction has no effect). An
//! encoding this file does not know sets `op = .invalid` and exec.zig
//! raises KW_EV_ILLEGAL with the raw bytes.

const std = @import("std");
const common = @import("common.zig");
const state = @import("state.zig");

pub const Op = enum(u8) {
    invalid,
    // integer ALU and data movement
    add,
    or_,
    adc,
    sbb,
    and_,
    sub,
    xor_,
    cmp,
    test_,
    mov,
    movzx,
    movsx,
    movsxd,
    lea,
    xchg,
    push,
    pop,
    inc,
    dec,
    neg,
    not,
    mul,
    imul,
    div,
    idiv,
    shl,
    shr,
    sar,
    rol,
    ror,
    rcl,
    rcr,
    shld,
    shrd,
    bt,
    bts,
    btr,
    btc,
    bsf,
    bsr,
    tzcnt,
    lzcnt,
    popcnt,
    jmp,
    jcc,
    call,
    ret,
    loopne,
    loope,
    loop,
    jrcxz,
    cmovcc,
    setcc,
    movs,
    stos,
    lods,
    scas,
    cmps,
    cmpxchg,
    xadd,
    cmpxchg8b,
    cmpxchg16b,
    cbw,
    cwd,
    pushf,
    popf,
    sahf,
    lahf,
    leave,
    enter,
    int3,
    int_n,
    hlt,
    ud2,
    endbr,
    syscall,
    cpuid,
    rdtsc,
    rdtscp,
    xgetbv,
    xsetbv,
    clc,
    stc,
    cmc,
    cld,
    std,
    cli,
    sti,
    nop,
    bswap,
    mfence,
    lfence,
    sfence,
    fxsave,
    fxrstor,
    xsave,
    xrstor,
    xsaveopt,
    pause,
    xlat,
    movnti,
    rdssp,
    sse,
    fpu,
    crc32,
    bmi,
    avx,
    sha,
    gfni,
    adx,
    xsavec,
    xsaves,
    xrstors,
    evex2,
};

/// BMI1/BMI2 sub-ops (VEX-encoded; see vexOp).
/// AVX/AVX2 subset (VEX-encoded; see vexOp).
pub const Avx = enum(u8) {
    vzeroupper,
    vzeroall,
    vmovups_load,
    vmovups_store,
    vmovaps_load,
    vmovaps_store,
    vmovdqu_load,
    vmovdqu_store,
    vmovdqa_load,
    vmovdqa_store,
    vaddps,
    vsubps,
    vmulps,
    vdivps,
    vandps,
    vorps,
    vxorps,
    vpxor,
    vpaddd,
    vshufps,
    vbroadcastss,
    vperm2f128,
    // 128/256-bit integer, shuffle, blend, permute and broadcast subset.
    vpand,
    vpandn,
    vpor,
    vpaddb,
    vpaddw,
    vpaddq,
    vpsubb,
    vpsubw,
    vpsubd,
    vpsubq,
    vpaddsb,
    vpaddsw,
    vpaddusb,
    vpaddusw,
    vpsubsb,
    vpsubsw,
    vpsubusb,
    vpsubusw,
    vpcmpeqb,
    vpcmpeqw,
    vpcmpeqd,
    vpcmpeqq,
    vpcmpgtb,
    vpcmpgtw,
    vpcmpgtd,
    vpcmpgtq,
    vpshufb,
    vpshufd,
    vpshufhw,
    vpshuflw,
    vpunpcklbw,
    vpunpcklwd,
    vpunpckldq,
    vpunpcklqdq,
    vpunpckhbw,
    vpunpckhwd,
    vpunpckhdq,
    vpunpckhqdq,
    vpacksswb,
    vpackssdw,
    vpackuswb,
    vpackusdw,
    vpmullw,
    vpmulld,
    vpmuludq,
    vpmuldq,
    vpmulhw,
    vpmulhuw,
    vpmaddwd,
    vpmaddubsw,
    vpmulhrsw,
    vpsllw,
    vpslld,
    vpsllq,
    vpsrlw,
    vpsrld,
    vpsrlq,
    vpsraw,
    vpsrad,
    vpslldq,
    vpsrldq,
    vblendps,
    vblendpd,
    vpblendw,
    vpblendd,
    vpblendvb,
    vblendvps,
    vblendvpd,
    vinsertf128,
    vextractf128,
    vinserti128,
    vextracti128,
    vpermilps,
    vpermilpd,
    vpermd,
    vpermq,
    vpermpd,
    vpermps,
    vperm2i128,
    vpsignb,
    vpsignw,
    vpsignd,
    vpabsb,
    vpabsw,
    vpabsd,
    vpmovsxbw,
    vpmovsxbd,
    vpmovsxbq,
    vpmovsxwd,
    vpmovsxwq,
    vpmovsxdq,
    vpmovzxbw,
    vpmovzxbd,
    vpmovzxbq,
    vpmovzxwd,
    vpmovzxwq,
    vpmovzxdq,
    vpmovmskb,
    vmaskmovps_load,
    vmaskmovps_store,
    vmaskmovpd_load,
    vmaskmovpd_store,
    vpmaskmovd_load,
    vpmaskmovd_store,
    vpmaskmovq_load,
    vpmaskmovq_store,
    vmaskmovdqu,
    vmovntps,
    vmovntpd,
    vmovntdq,
    vmovntdqa,
    vpbroadcastb,
    vpbroadcastw,
    vpbroadcastd,
    vpbroadcastq,
    vbroadcastsd,
    vbroadcastf128,
    vbroadcasti128,
    vpminub,
    vpminsw,
    vpmaxub,
    vpmaxsw,
    vpminsb,
    vpminsd,
    vpminuw,
    vpminud,
    vpmaxsb,
    vpmaxsd,
    vpmaxuw,
    vpmaxud,
    vphaddw,
    vphaddd,
    vphaddsw,
    vphsubw,
    vphsubd,
    vphsubsw,
    vpalignr,
    vpsadbw,
    vpavgb,
    vpavgw,
    vshufpd,
    vptest,
    // Stage AVX-3: scalar/remaining packed FP, conversions, variable shifts,
    // FMA and gather. Families share a sub-op and carry the variant in
    // `Insn.form`.
    vmovupd_load,
    vmovupd_store,
    vmovapd_load,
    vmovapd_store,
    vmovss_load,
    vmovss_store,
    vmovss_move,
    vmovsd_load,
    vmovsd_store,
    vmovsd_move,
    vmovlps,
    vmovlpd,
    vmovhps,
    vmovhpd,
    vmovhlps,
    vmovlhps,
    vfloat,
    vandnps,
    vandpd,
    vandnpd,
    vorpd,
    vxorpd,
    vscalar,
    vcmp,
    vround,
    vunpcklps,
    vunpckhps,
    vunpcklpd,
    vunpckhpd,
    vinsertps,
    vextractps,
    vdpps,
    vdppd,
    vcvtsi2f,
    vcvtf2si,
    vcvtff,
    vcvtpacked,
    vpsllv,
    vpsrlv,
    vpsrav,
    vfma,
    vgather,
    // Stage AVX-4: remaining AVX instructions and the VEX forms of the
    // advertised SSE/SSE2/SSE3/SSSE3/SSE4/AES/PCLMUL features.
    vlddqu,
    vmovd,
    vmovq,
    vpinsr,
    vpextr,
    vmpsadbw,
    vpcmpistri,
    vpcmpistrm,
    vpcmpestri,
    vpcmpestrm,
    vaesimc,
    vaesenc,
    vaesenclast,
    vaesdec,
    vaesdeclast,
    vaeskeygenassist,
    vpclmulqdq,
    vaddsubps,
    vaddsubpd,
    vhaddps,
    vhaddpd,
    vhsubps,
    vhsubpd,
    vmovsldup,
    vmovshdup,
    vmovddup,
    vmovmskps,
    vmovmskpd,
    vcomiss,
    vucomiss,
    vcomisd,
    vucomisd,
    vtestps,
    vtestpd,
    vphminposuw,
    vldmxcsr,
    vstmxcsr,
    // F16C.
    vcvtph2ps,
    vcvtps2ph,
    // AVX-512 Stage 1 (EVEX; unadvertised): masked moves, packed
    // FP/integer arithmetic, mask-destination compares and opmask ops.
    evex_mov_load,
    evex_mov_store,
    evex_fp,
    evex_int,
    evex_cmpk,
    kmask,
};

/// AVX-512 Stage 2 sub-ops (EVEX; unadvertised).
pub const Evex2 = enum(u8) {
    blendm,
    pmovn,
    pmovext,
    pmovm,
    shifti,
    shiftr,
    shiftv,
    ternlog,
    abs_,
    sat,
    madd,
    sqrt,
    cvt,
    perm,
    permi2,
    expand,
    compress,
    bcast,
    pshufb,
    pshufd,
    gather,
    scatter,
    conflict,
    lzcnt,
    fpclass,
    range,
    bwbin,
    bwimm,
    permw,
    bwnarrow,
    dbpsad,
    shuf,
};

/// SHA1/SHA256 extensions (legacy 0F 38 / 0F 3A encodings).
pub const Sha = enum(u8) {
    sha1rnds4,
    sha1nexte,
    sha1msg1,
    sha1msg2,
    sha256rnds2,
    sha256msg1,
    sha256msg2,
};

/// GFNI (legacy and VEX forms; `Insn.form` distinguishes them).
pub const Gfni = enum(u8) {
    gf2p8mulb,
    gf2p8affineqb,
    gf2p8affineinvqb,
};

pub const Bmi = enum(u8) {
    andn,
    bextr,
    blsi,
    blsmsk,
    blsr,
    bzhi,
    mulx,
    pdep,
    pext,
    rorx,
    sarx,
    shlx,
    shrx,
};

/// SSE/SSE2 sub-ops. `sse` instructions use the ModRM fields of `Insn` too.
pub const Sse = enum(u8) {
    movups,
    movupd,
    movss,
    movsd,
    movaps,
    movapd,
    movdqa,
    movdqu,
    movd,
    movq,
    movlps,
    movhps,
    movhlps,
    movlhps,
    movmskps,
    movmskpd,
    movntps,
    movntpd,
    movntdq,
    movnti,
    movntq,
    maskmovdqu,
    movsldup,
    movshdup,
    movddup,
    lddqu,
    unpcklps,
    unpcklpd,
    unpckhps,
    unpckhpd,
    shufps,
    shufpd,
    pshufd,
    pshufhw,
    pshuflw,
    pshufw,
    addps,
    addpd,
    addss,
    addsd,
    addsubps,
    addsubpd,
    subps,
    subpd,
    subss,
    subsd,
    mulps,
    mulpd,
    mulss,
    mulsd,
    divps,
    divpd,
    divss,
    divsd,
    minps,
    minpd,
    minss,
    minsd,
    maxps,
    maxpd,
    maxss,
    maxsd,
    sqrtps,
    sqrtpd,
    sqrtss,
    sqrtsd,
    rsqrtps,
    rsqrtss,
    rcpps,
    rcpss,
    andps,
    andpd,
    andnps,
    andnpd,
    orps,
    orpd,
    xorps,
    xorpd,
    cmpps,
    cmppd,
    cmpss,
    cmpsd,
    comiss,
    comisd,
    ucomiss,
    ucomisd,
    cvtsi2ss,
    cvtsi2sd,
    cvttss2si,
    cvttsd2si,
    cvtss2si,
    cvtsd2si,
    cvtss2sd,
    cvtsd2ss,
    cvtdq2ps,
    cvtps2dq,
    cvttps2dq,
    cvtps2pd,
    cvtpd2ps,
    cvtdq2pd,
    cvtpd2dq,
    cvttpd2dq,
    ldmxcsr,
    stmxcsr,
    // packed integer (0x66 forms; the MMX forms are not implemented)
    paddb,
    paddw,
    paddd,
    paddq,
    paddsb,
    paddsw,
    paddusb,
    paddusw,
    psubb,
    psubw,
    psubd,
    psubq,
    psubsb,
    psubsw,
    psubusb,
    psubusw,
    pcmpeqb,
    pcmpeqw,
    pcmpeqd,
    pcmpgtb,
    pcmpgtw,
    pcmpgtd,
    pmullw,
    pmulhw,
    pmulhuw,
    pmuludq,
    pmaddwd,
    pand,
    pandn,
    por,
    pxor,
    pavgb,
    pavgw,
    pminub,
    pminsw,
    pmaxub,
    pmaxsw,
    psadbw,
    psllw,
    pslld,
    psllq,
    psrlw,
    psrld,
    psrlq,
    psraw,
    psrad,
    packsswb,
    packssdw,
    packuswb,
    punpcklbw,
    punpcklwd,
    punpckldq,
    punpcklqdq,
    punpckhbw,
    punpckhwd,
    punpckhdq,
    punpckhqdq,
    pmovmskb,
    pinsrw,
    pextrw,
    pslldq,
    psrldq,
    pshufb,
    packusdw,
    // SSSE3/SSE4.1 integer breadth (0x66 0F 38 / 0F 3A)
    phaddw,
    phaddd,
    phaddsw,
    pmaddubsw,
    phsubw,
    phsubd,
    phsubsw,
    psignb,
    psignw,
    psignd,
    pabsb,
    pabsw,
    pabsd,
    palignr,
    pblendvb,
    pblendw,
    ptest,
    pmovsxbw,
    pmovsxbd,
    pmovsxbq,
    pmovsxwd,
    pmovsxwq,
    pmovsxdq,
    pmovzxbw,
    pmovzxbd,
    pmovzxbq,
    pmovzxwd,
    pmovzxwq,
    pmovzxdq,
    pmulld,
    pmuldq,
    pcmpeqq,
    pcmpgtq,
    roundss,
    roundsd,
    pmulhrsw,
    blendvps,
    blendvpd,
    movntdqa,
    pminsb,
    pminsd,
    pminuw,
    pminud,
    pmaxsb,
    pmaxsd,
    pmaxuw,
    pmaxud,
    phminposuw,
    blendps,
    blendpd,
    // SSE3 horizontal add/sub (F2/66 0F 7C/7D)
    haddps,
    haddpd,
    hsubps,
    hsubpd,
    // SSE4.1 0F 3A remainder and 0F 38 gaps
    roundps,
    roundpd,
    pextrb,
    pextrw4,
    pextrd,
    extractps,
    pinsrb,
    insertps,
    pinsrd,
    dpps,
    dppd,
    mpsadbw,
    // AES-NI / PCLMULQDQ (66 0F 38 DB-DF / 66 0F 3A 44,DF)
    aesimc,
    aesenc,
    aesenclast,
    aesdec,
    aesdeclast,
    aeskeygenassist,
    pclmulqdq,
    // SSE4.2 string compare (0F 3A 60-63; PCMPESTRx explicit lengths,
    // PCMPISTRx implicit/NUL-terminated lengths)
    pcmpestrm,
    pcmpestri,
    pcmpistrm,
    pcmpistri,
};

/// x87 sub-ops (the small set long double needs; the rest is #UD).
pub const Fpu = enum(u8) {
    fld,
    fst,
    fstp,
    fild,
    fist,
    fistp,
    fadd,
    fsub,
    fmul,
    fdiv,
    fsubr,
    fdivr,
    fiadd,
    fisub,
    fimul,
    fidiv,
    fisubr,
    fidivr,
    faddp,
    fmulp,
    fsubp,
    fsubrp,
    fdivp,
    fdivrp,
    fcmov,
    fcom,
    fcomp,
    fcompp,
    fucom,
    fucomp,
    fucomi,
    fucomip,
    fcomi,
    fcomip,
    fldcw,
    fnstcw,
    fnstsw,
    fninit,
    fchs,
    fabs,
    fsqrt,
    fxch,
    ftst,
    fxam,
    fld1,
    fldz,
    fldpi,
    fldl2e,
    fldl2t,
    fldln2,
    fldlg2,
    frndint,
    fscale,
    fprem,
    fucompp,
    // remainder / environment / BCD / transcendental completeness
    ffree,
    fnop,
    fnclex,
    fldenv,
    fnstenv,
    fsave,
    frstor,
    fbld,
    fbstp,
    fisttp,
    fxtract,
    fprem1,
    fdecstp,
    fincstp,
    f2xm1,
    fyl2x,
    fyl2xp1,
    fsin,
    fcos,
    fsincos,
    fptan,
    fpatan,
};

/// Prefixes that change how the rest of the instruction decodes.
pub const Prefix = struct {
    opsz16: bool = false,
    addr32: bool = false,
    lock: bool = false,
    /// 0, 0xF2 (repne) or 0xF3 (rep/repe).
    rep: u8 = 0,
    /// Segment override prefix byte, 0 if none.
    seg: u8 = 0,
    rex: u8 = 0,

    pub inline fn w(p: Prefix) bool {
        return p.rex & 8 != 0;
    }
    pub inline fn rexR(p: Prefix) u4 {
        return @intCast((p.rex >> 2) & 1);
    }
    pub inline fn rexX(p: Prefix) u4 {
        return @intCast((p.rex >> 1) & 1);
    }
    pub inline fn rexB(p: Prefix) u4 {
        return @intCast(p.rex & 1);
    }
};

pub const Insn = struct {
    op: Op = .invalid,
    sse: Sse = .movups,
    fpu: Fpu = .fld,
    len: u8 = 0,
    pfx: Prefix = .{},
    /// 1, 2, 4, 8 (operand size; 8 with REX.W, 2 with 0x66, else 4).
    opsz: u8 = 4,
    /// Operand size of a movzx/movsx source.
    src_sz: u8 = 0,
    /// 0x66 was present (SSE packed-integer forms).
    pfx66: bool = false,
    has_modrm: bool = false,
    md: u2 = 0,
    /// The ModRM.reg field, extended with REX.R (a register operand).
    reg: u4 = 0,
    /// The raw ModRM.reg field (an opcode extension in the group opcodes).
    opx: u3 = 0,
    /// The ModRM.rm field, extended with REX.B.
    rm: u4 = 0,
    mem: bool = false,
    addr32: bool = false,
    rip_rel: bool = false,
    has_base: bool = false,
    base: u4 = 0,
    has_index: bool = false,
    index: u4 = 0,
    /// Raw SIB index field (with REX.X), also when it names xmm4/ymm4. Gather
    /// uses this as the VSIB index vector; the normal address path ignores
    /// index 4.
    sib: bool = false,
    sib_index: u4 = 0,
    scale: u3 = 0,
    disp: i64 = 0,
    imm: u64 = 0,
    imm2: u64 = 0,
    /// Condition code (jcc/cmovcc/setcc) or an SSE comparison predicate.
    cc: u8 = 0,
    /// Encoding-form discriminator for the shared handlers (the low opcode
    /// bits of an ALU/mov/test form, or 0x80 for the group-1 form).
    form: u8 = 0,
    /// A few encodings need one more discriminator (fence byte, xgetbv, a
    /// movd/movq direction, ...).
    aux: u8 = 0,
    /// VEX.vvvv (the non-destructive source/destination register).
    vvvv: u4 = 0,
    /// VEX.L: false = 128-bit, true = 256-bit.
    vex_l: bool = false,
    /// EVEX state (AVX-512). The 5-bit register numbers extend the 4-bit
    /// fields above; `evex_ll` is the VL code (0=128, 1=256, 2=512).
    evex: bool = false,
    evex_zero: bool = false,
    evex_b: bool = false,
    evex_mask: u8 = 0,
    evex_ll: u8 = 0,
    evex_reg: u8 = 0,
    evex_rm: u8 = 0,
    evex_v: u8 = 0,
    /// First eight bytes of the instruction, little-endian.
    raw: u64 = 0,
};

const max_insn = 15;

const Dec = struct {
    s: common.St,
    p: u64,
    n: u8 = 0,
    raw: u64 = 0,
    ins: *Insn,

    fn byte(d: *Dec) common.DecodeError!u8 {
        if (d.n >= max_insn) return common.invalid(d.s, d.raw);
        const b = try d.s.m.load(u8, d.p);
        if (d.n < 8) d.raw |= @as(u64, b) << @intCast(8 * @as(u6, @intCast(d.n)));
        d.p +%= 1;
        d.n += 1;
        return b;
    }

    fn immN(d: *Dec, n: u8) common.DecodeError!u64 {
        var v: u64 = 0;
        var i: u8 = 0;
        while (i < n) : (i += 1) v |= @as(u64, try d.byte()) << @intCast(8 * i);
        return v;
    }

    fn imm32(d: *Dec) common.DecodeError!u64 {
        return @bitCast(@as(i64, @as(i32, @bitCast(@as(u32, @truncate(try d.immN(4)))))));
    }

    fn imm8(d: *Dec) common.DecodeError!u64 {
        return @bitCast(@as(i64, @as(i8, @bitCast(@as(u8, @truncate(try d.immN(1)))))));
    }

    fn modrm(d: *Dec) common.DecodeError!void {
        const b = try d.byte();
        const ins = d.ins;
        ins.has_modrm = true;
        ins.md = @intCast(b >> 6);
        ins.opx = @intCast((b >> 3) & 7);
        ins.reg = @as(u4, ins.opx) | (ins.pfx.rexR() << 3);
        ins.rm = @as(u4, @intCast(b & 7)) | (ins.pfx.rexB() << 3);
        if (ins.md == 3) return;
        ins.mem = true;
        ins.addr32 = ins.pfx.addr32;
        if (b & 7 == 4) {
            const sib = try d.byte();
            ins.sib = true;
            ins.scale = @intCast(sib >> 6);
            const idx: u4 = @as(u4, @intCast((sib >> 3) & 7)) | (ins.pfx.rexX() << 3);
            ins.sib_index = idx;
            if (idx != 4) {
                ins.has_index = true;
                ins.index = idx;
            }
            const bs: u4 = @as(u4, @intCast(sib & 7)) | (ins.pfx.rexB() << 3);
            if (bs == 5 and ins.md == 0) {
                ins.disp = @bitCast(@as(i64, @as(i32, @bitCast(@as(u32, @truncate(try d.immN(4)))))));
            } else {
                ins.has_base = true;
                ins.base = bs;
            }
        } else if (b & 7 == 5 and ins.md == 0) {
            ins.rip_rel = true;
            ins.disp = @bitCast(@as(i64, @as(i32, @bitCast(@as(u32, @truncate(try d.immN(4)))))));
        } else {
            ins.has_base = true;
            ins.base = ins.rm;
        }
        switch (ins.md) {
            1 => ins.disp += @bitCast(@as(i64, @as(i8, @bitCast(@as(u8, @truncate(try d.immN(1))))))),
            2 => ins.disp += @bitCast(@as(i64, @as(i32, @bitCast(@as(u32, @truncate(try d.immN(4))))))),
            else => {},
        }
    }

    fn finish(d: *Dec) void {
        d.ins.raw = d.raw;
        d.ins.len = d.n;
    }
};

/// Zero an Insn word by word: a `= .{}` of this size becomes a memset call
/// on wasm, which the kernel does not link.
inline fn zeroInsn(out: *Insn) void {
    comptime std.debug.assert(@sizeOf(Insn) % 8 == 0);
    const p: [*]volatile u64 = @ptrCast(out);
    for (0..@sizeOf(Insn) / 8) |i| p[i] = 0;
}

/// Decode the instruction at `s.r.rip` into `out`. `r.rip` is not
/// modified.
pub fn one(s: common.St, out: *Insn) common.DecodeError!void {
    zeroInsn(out);
    var d: Dec = .{ .s = s, .p = s.r.rip, .ins = out };
    const pfx = &out.pfx;
    while (true) {
        if (d.n >= max_insn) return common.invalid(s, d.raw);
        const b = try d.s.m.load(u8, d.p);
        switch (b) {
            0x66 => pfx.opsz16 = true,
            0x67 => pfx.addr32 = true,
            0xf0 => pfx.lock = true,
            0xf2, 0xf3 => pfx.rep = b,
            0x2e, 0x36, 0x3e, 0x26, 0x64, 0x65 => pfx.seg = b,
            0x40...0x4f => pfx.rex = b,
            else => break,
        }
        if (d.n < 8) d.raw |= @as(u64, b) << @intCast(8 * @as(u6, @intCast(d.n)));
        d.p +%= 1;
        d.n += 1;
    }
    const ins = d.ins;
    ins.pfx66 = pfx.opsz16;
    ins.opsz = if (pfx.w()) 8 else if (pfx.opsz16) 2 else 4;

    const op = try d.byte();
    switch (op) {
        0x00...0x0e, 0x10...0x3d => {
            const grp: u3 = @intCast((op >> 3) & 7);
            switch (op & 7) {
                0, 1, 2, 3 => {
                    try d.modrm();
                    ins.opsz = if (op & 1 == 0) 1 else ins.opsz;
                    ins.op = aluOp(grp);
                    ins.form = op & 7;
                },
                4 => {
                    ins.op = aluOp(grp);
                    ins.opsz = if (op & 1 == 0) 1 else ins.opsz;
                    ins.form = 0x10;
                    ins.imm = if (ins.opsz == 1) (try d.imm8() & 0xff) else if (ins.opsz == 2) @as(u16, @truncate(try d.immN(2))) else (try d.imm32());
                },
                5 => {
                    ins.op = aluOp(grp);
                    ins.form = 0x11;
                    ins.imm = if (ins.opsz == 1 or ins.opsz == 2) @as(u16, @truncate(try d.immN(2))) else (try d.imm32());
                },
                else => {},
            }
        },
        0x50...0x57 => {
            ins.op = .push;
            ins.form = 0x50;
            ins.opsz = if (pfx.opsz16) 2 else 8;
            ins.rm = @as(u4, @intCast(op & 7)) | (pfx.rexB() << 3);
        },
        0x58...0x5f => {
            ins.op = .pop;
            ins.form = 0x58;
            ins.opsz = if (pfx.opsz16) 2 else 8;
            ins.rm = @as(u4, @intCast(op & 7)) | (pfx.rexB() << 3);
        },
        0x63 => {
            try d.modrm();
            ins.op = .movsxd;
            ins.opsz = if (pfx.w()) 8 else 4;
            ins.src_sz = 4;
        },
        0x68 => {
            ins.op = .push;
            ins.form = 0x68;
            ins.opsz = if (pfx.opsz16) 2 else 8;
            if (ins.opsz == 2) {
                ins.imm = try d.immN(2);
            } else {
                ins.imm = try d.imm32();
            }
        },
        0x69 => {
            try d.modrm();
            ins.op = .imul;
            ins.form = 3;
            ins.imm = if (ins.opsz == 2) @as(u16, @truncate(try d.immN(2))) else (try d.imm32());
        },
        0x6a => {
            ins.op = .push;
            ins.form = 0x68;
            ins.opsz = if (pfx.opsz16) 2 else 8;
            ins.imm = try d.imm8();
        },
        0x6b => {
            try d.modrm();
            ins.op = .imul;
            ins.form = 3;
            ins.imm = try d.imm8();
        },
        0x70...0x7f => {
            ins.op = .jcc;
            ins.cc = @intCast(op & 0xf);
            ins.imm = try d.imm8();
        },
        0x80...0x83 => {
            try d.modrm();
            ins.opsz = if (op == 0x80) 1 else ins.opsz;
            ins.op = switch (ins.opx) {
                0 => .add,
                1 => .or_,
                2 => .adc,
                3 => .sbb,
                4 => .and_,
                5 => .sub,
                6 => .xor_,
                7 => .cmp,
            };
            ins.form = 0x10;
            ins.imm = if (op == 0x83) try d.imm8() else if (ins.opsz == 1) (try d.imm8() & 0xff) else if (ins.opsz == 2) @as(u16, @truncate(try d.immN(2))) else (try d.imm32());
        },
        0x84, 0x85 => {
            try d.modrm();
            ins.op = .test_;
            ins.opsz = if (op == 0x84) 1 else ins.opsz;
            ins.form = 0x84;
        },
        0x86, 0x87 => {
            try d.modrm();
            ins.op = .xchg;
            ins.opsz = if (op == 0x86) 1 else ins.opsz;
        },
        0x88...0x8b => {
            try d.modrm();
            ins.op = .mov;
            ins.opsz = if (op & 1 == 0) 1 else ins.opsz;
            ins.form = op & 7;
        },
        0x8c => {
            try d.modrm();
            ins.op = .mov;
            ins.opsz = 2;
            ins.cc = 1; // r/m16 <- selector
        },
        0x8d => {
            try d.modrm();
            ins.op = .lea;
            if (!ins.mem) return common.invalid(s, d.raw);
        },
        0x8e => {
            try d.modrm();
            ins.op = .mov;
            ins.opsz = 2;
            ins.cc = 2; // selector <- r/m16 (ignored)
        },
        0x8f => {
            try d.modrm();
            ins.op = .pop;
            ins.form = 0x8f;
            ins.opsz = if (pfx.opsz16) 2 else 8;
        },
        0x90...0x97 => {
            // 0x90 is NOP only without REX.B; with it the encoding is
            // xchg %rax,%r8 (compilers emit 49 90 for that).
            if (op == 0x90 and pfx.rexB() == 0) {
                ins.op = .nop;
            } else {
                ins.op = .xchg;
                ins.form = 0x90;
                ins.rm = @as(u4, @intCast(op & 7)) | (pfx.rexB() << 3);
            }
        },
        0x98 => ins.op = .cbw,
        0x99 => ins.op = .cwd,
        0x9b => ins.op = .nop,
        0x9c => ins.op = .pushf,
        0x9d => ins.op = .popf,
        0x9e => ins.op = .sahf,
        0x9f => ins.op = .lahf,
        0xa0...0xa3 => {
            ins.op = .mov;
            ins.opsz = if (op & 1 == 0) 1 else ins.opsz;
            ins.form = op & 3;
            ins.cc = 3;
            ins.imm = try d.immN(if (pfx.addr32) 4 else 8);
        },
        0xa4, 0xa5 => {
            ins.op = .movs;
            ins.opsz = if (op == 0xa4) 1 else ins.opsz;
        },
        0xa6, 0xa7 => {
            ins.op = .cmps;
            ins.opsz = if (op == 0xa6) 1 else ins.opsz;
        },
        0xa8, 0xa9 => {
            ins.op = .test_;
            ins.opsz = if (op == 0xa8) 1 else ins.opsz;
            ins.form = 0xa8;
            ins.imm = if (ins.opsz == 1) (try d.imm8() & 0xff) else if (ins.opsz == 2) @as(u16, @truncate(try d.immN(2))) else (try d.imm32());
        },
        0xaa, 0xab => {
            ins.op = .stos;
            ins.opsz = if (op == 0xaa) 1 else ins.opsz;
        },
        0xac, 0xad => {
            ins.op = .lods;
            ins.opsz = if (op == 0xac) 1 else ins.opsz;
        },
        0xae, 0xaf => {
            ins.op = .scas;
            ins.opsz = if (op == 0xae) 1 else ins.opsz;
        },
        0xb0...0xb7 => {
            ins.op = .mov;
            ins.form = 0xb0;
            ins.opsz = 1;
            ins.rm = @as(u4, @intCast(op & 7)) | (pfx.rexB() << 3);
            ins.imm = try d.immN(1);
        },
        0xb8...0xbf => {
            ins.op = .mov;
            ins.form = 0xb8;
            ins.rm = @as(u4, @intCast(op & 7)) | (pfx.rexB() << 3);
            ins.imm = switch (ins.opsz) {
                2 => try d.immN(2),
                4 => try d.immN(4),
                else => try d.immN(8),
            };
        },
        0xc0, 0xc1 => {
            try d.modrm();
            ins.opsz = if (op == 0xc0) 1 else ins.opsz;
            ins.op = shiftOp(ins.opx);
            ins.form = 0;
            ins.imm = (try d.immN(1)) & 0xff;
        },
        0xc2 => {
            ins.op = .ret;
            ins.imm = try d.immN(2);
        },
        0xc3 => ins.op = .ret,
        0xc6, 0xc7 => {
            try d.modrm();
            ins.opsz = if (op == 0xc6) 1 else ins.opsz;
            if (ins.opx != 0) return common.invalid(s, d.raw);
            ins.op = .mov;
            ins.form = 0xc6;
            ins.imm = if (ins.opsz == 1) (try d.imm8() & 0xff) else if (ins.opsz == 2) @as(u16, @truncate(try d.immN(2))) else (try d.imm32());
        },
        0xc8 => {
            ins.op = .enter;
            ins.imm = try d.immN(2);
            ins.imm2 = (try d.immN(1)) & 0x1f;
        },
        0xc9 => ins.op = .leave,
        0xcc => ins.op = .int3,
        0xcd => {
            ins.op = .int_n;
            ins.imm = try d.immN(1);
        },
        0xd0...0xd3 => {
            try d.modrm();
            ins.opsz = if (op & 1 == 0) 1 else ins.opsz;
            ins.op = shiftOp(ins.opx);
            ins.form = if (op == 0xd0 or op == 0xd1) 0 else 1;
            ins.imm = switch (op) {
                0xd0, 0xd1 => 1,
                else => 0x100,
            };
        },
        0xd7 => ins.op = .xlat,
        0xd8...0xdf => try fpuOp(&d, op),
        0xe0...0xe3 => {
            ins.op = switch (op) {
                0xe0 => .loopne,
                0xe1 => .loope,
                0xe2 => .loop,
                else => .jrcxz,
            };
            ins.imm = try d.imm8();
        },
        0xe8 => {
            ins.op = .call;
            ins.imm = try d.imm32();
        },
        0xe9 => {
            ins.op = .jmp;
            ins.imm = try d.imm32();
        },
        0xeb => {
            ins.op = .jmp;
            ins.imm = try d.imm8();
        },
        0xf5 => ins.op = .cmc,
        0xf6, 0xf7 => {
            try d.modrm();
            ins.opsz = if (op == 0xf6) 1 else ins.opsz;
            ins.op = switch (ins.opx) {
                0, 1 => .test_,
                2 => .not,
                3 => .neg,
                4 => .mul,
                5 => .imul,
                6 => .div,
                7 => .idiv,
            };
            ins.form = 1;
            if (ins.opx <= 1) ins.imm = if (ins.opsz == 1) (try d.imm8() & 0xff) else if (ins.opsz == 2) @as(u16, @truncate(try d.immN(2))) else (try d.imm32());
        },
        0xf8 => ins.op = .clc,
        0xf9 => ins.op = .stc,
        0xfa => ins.op = .cli,
        0xfb => ins.op = .sti,
        0xfc => ins.op = .cld,
        0xfd => ins.op = .std,
        0xfe => {
            try d.modrm();
            ins.opsz = 1;
            ins.op = if (ins.opx == 0) .inc else if (ins.opx == 1) .dec else .invalid;
        },
        0xff => {
            try d.modrm();
            ins.op = switch (ins.opx) {
                0 => .inc,
                1 => .dec,
                2 => .call,
                4 => .jmp,
                6 => .push,
                else => .invalid,
            };
            if (ins.op == .push) {
                ins.form = 0xff;
                ins.opsz = if (pfx.opsz16) 2 else 8;
            }
        },
        0x0f => try twoByte(&d),
        0xc4, 0xc5 => try vexOp(&d, op),
        0x62 => try evexOp(&d),
        else => {},
    }
    d.finish();
}

/// EVEX front end (AVX-512 Stage 2; unadvertised). Decodes the prefix,
/// tuple scaling, masking, broadcast and embedded rounding/SAE for moves,
/// packed FP/integer arithmetic, compares (vector and mask destinations),
/// blends, narrowing/widening moves, shifts/rotates, ternary logic and the
/// opmask instructions (VEX).
fn evexOp(d: *Dec) common.DecodeError!void {
    const ins = d.ins;
    if (ins.pfx.opsz16 or ins.pfx.rep != 0 or ins.pfx.rex != 0 or ins.pfx.lock)
        return common.invalid(d.s, d.raw);
    const p0 = try d.byte();
    const p1 = try d.byte();
    const p2 = try d.byte();
    if (p0 & 0x0c != 0) return common.invalid(d.s, d.raw); // reserved
    const r = (p0 & 0x80) == 0;
    const x = (p0 & 0x40) == 0;
    const b = (p0 & 0x20) == 0;
    const rp = (p0 & 0x10) == 0;
    const map = p0 & 3;
    if (map == 0) return common.invalid(d.s, d.raw);
    const w = p1 & 0x80 != 0;
    if (p1 & 0x04 == 0) return common.invalid(d.s, d.raw);
    const v4: u4 = @intCast(~(p1 >> 3) & 0xf);
    const pp = p1 & 3;
    const z = p2 & 0x80 != 0;
    const ll0 = (p2 >> 5) & 3;
    const bb = p2 & 0x10 != 0;
    const vp = (p2 & 0x08) == 0;
    const aaa = p2 & 7;
    const op = try d.byte();
    ins.pfx.rex = (if (w) @as(u8, 8) else 0) | (@as(u8, @intFromBool(r)) << 2) |
        (@as(u8, @intFromBool(x)) << 1) | @as(u8, @intFromBool(b));
    ins.opsz = if (w) 8 else 4;
    try d.modrm();
    ins.evex = true;
    ins.evex_reg = @as(u8, ins.reg) | (@as(u8, @intFromBool(rp)) << 4);
    ins.evex_v = @as(u8, v4) | (@as(u8, @intFromBool(vp)) << 4);
    ins.evex_rm = if (ins.md == 3) @as(u8, ins.rm) | (@as(u8, @intFromBool(x)) << 4) else ins.rm;

    var avx: Avx = undefined;
    var evex2: ?Evex2 = null;
    var form: u8 = 0;
    var is_mov = false;
    var allow_round = false;
    var allow_sae = false;
    var allow_bcast = false;
    var is_cmpk = false;
    var mask_forbidden = false;
    var need_imm = false;
    var bcast_elem: u8 = 0;
    var tuple_bytes: u16 = 0;
    var matched = false;

    if (map == 1) {
        switch (op) {
            0x6f, 0x7f => {
                if (pp == 1) {
                    form = 6 + @as(u8, @intFromBool(w));
                } else if (pp == 2) {
                    form = 2 + @as(u8, @intFromBool(w));
                } else if (pp == 3) {
                    form = 0 + @as(u8, @intFromBool(w));
                } else return common.invalid(d.s, d.raw);
                avx = if (op == 0x6f) .evex_mov_load else .evex_mov_store;
                is_mov = true;
                matched = true;
            },
            0x28, 0x29, 0x10, 0x11 => {
                const aligned = op == 0x28 or op == 0x29;
                const base: u8 = if (aligned) 4 else 2;
                if (pp == 0 and !w) {
                    form = base;
                } else if (pp == 1 and w) {
                    form = base + 1;
                } else return common.invalid(d.s, d.raw);
                avx = if (op == 0x28 or op == 0x10) .evex_mov_load else .evex_mov_store;
                is_mov = true;
                matched = true;
            },
            0x58, 0x59, 0x5c, 0x5e, 0x5d, 0x5f, 0x54, 0x55, 0x56, 0x57 => {
                const pd = pp == 1 and w;
                if (!pd and !(pp == 0 and !w)) return common.invalid(d.s, d.raw);
                const base: u8 = switch (op) {
                    0x58 => 0,
                    0x5c => 2,
                    0x59 => 4,
                    0x5e => 6,
                    0x5d => 8,
                    0x5f => 10,
                    0x54 => 12,
                    0x55 => 14,
                    0x56 => 16,
                    else => 18,
                };
                form = base + @as(u8, @intFromBool(pd));
                avx = .evex_fp;
                allow_round = op == 0x58 or op == 0x59 or op == 0x5c or op == 0x5e;
                allow_bcast = true;
                bcast_elem = if (pd) 8 else 4;
                matched = true;
            },
            0x5a, 0x5b, 0xe6, 0x78, 0x79, 0x7a, 0x7b => {
                var src_e: u8 = 4;
                var dst_e: u8 = 4;
                var f: u8 = 0;
                var round = true;
                var sae = false;
                var no_mask = false;
                var scalar_tuple: u8 = 0;
                var found = true;
                switch (op) {
                    0x5a => {
                        if (pp == 0 and !w) {
                            f = 4; // ps2pd
                            src_e = 4;
                            dst_e = 8;
                            round = false;
                            sae = true;
                        } else if (pp == 1 and w) {
                            f = 3; // pd2ps
                            src_e = 8;
                            dst_e = 4;
                        } else found = false;
                    },
                    0x5b => {
                        if (pp == 0 and !w) {
                            f = 0; // dq2ps
                        } else if (pp == 1 and !w) {
                            f = 1; // ps2dq
                        } else if (pp == 2 and !w) {
                            f = 2; // t tps2dq
                            round = false;
                            sae = true;
                        } else if (pp == 0 and w) {
                            f = 7; // qq2ps
                            src_e = 8;
                            dst_e = 4;
                        } else found = false;
                    },
                    0xe6 => {
                        if (pp == 1 and w) {
                            f = 6; // ttpd2dq
                            src_e = 8;
                            dst_e = 4;
                            round = false;
                            sae = true;
                        } else if (pp == 3 and w) {
                            f = 5; // pd2dq
                            src_e = 8;
                            dst_e = 4;
                        } else if (pp == 2 and w) {
                            f = 8; // qq2pd
                            src_e = 8;
                            dst_e = 8;
                        } else if (pp == 2 and !w) {
                            f = 27; // dq2pd
                            src_e = 4;
                            dst_e = 8;
                        } else found = false;
                    },
                    0x79 => {
                        if (pp == 0 and !w) {
                            f = 13; // ps2udq
                        } else if (pp == 0 and w) {
                            f = 14; // pd2udq
                            src_e = 8;
                            dst_e = 4;
                        } else if (pp == 2 or pp == 3) {
                            const ss = pp == 2;
                            f = if (ss) (if (w) 20 else 19) else (if (w) 22 else 21);
                            src_e = if (ss) 4 else 8;
                            dst_e = if (w) 8 else 4;
                            round = false;
                            no_mask = true;
                            scalar_tuple = src_e;
                        } else found = false;
                    },
                    0x78 => {
                        if (pp == 2 or pp == 3) {
                            const ss = pp == 2;
                            f = if (ss) (if (w) 24 else 23) else (if (w) 26 else 25);
                            src_e = if (ss) 4 else 8;
                            dst_e = if (w) 8 else 4;
                            round = false;
                            no_mask = true;
                            scalar_tuple = src_e;
                        } else found = false;
                    },
                    0x7a => {
                        if (pp == 3 and !w) {
                            f = 11; // udq2ps
                        } else if (pp == 2 and !w) {
                            f = 12; // udq2pd
                            src_e = 4;
                            dst_e = 8;
                        } else found = false;
                    },
                    0x7b => {
                        if (pp == 1 and !w) {
                            f = 9; // ps2qq
                            src_e = 4;
                            dst_e = 8;
                        } else if (pp == 1 and w) {
                            f = 10; // pd2qq
                            src_e = 8;
                            dst_e = 8;
                        } else if (pp == 2 or pp == 3) {
                            const ss = pp == 2;
                            f = if (ss) (if (w) 17 else 15) else (if (w) 18 else 16);
                            src_e = if (w) 8 else 4;
                            dst_e = if (ss) 4 else 8;
                            round = false;
                            no_mask = true;
                            scalar_tuple = src_e;
                        } else found = false;
                    },
                    else => found = false,
                }
                if (!found) return common.invalid(d.s, d.raw);
                form = f;
                evex2 = .cvt;
                const mx: u16 = if (src_e > dst_e) src_e else dst_e;
                tuple_bytes = @intCast(((@as(u16, 16) << @as(u4, @intCast(ll0))) / mx) * src_e);
                allow_round = round;
                allow_sae = sae;
                allow_bcast = !no_mask;
                bcast_elem = src_e;
                if (no_mask) {
                    mask_forbidden = true;
                    tuple_bytes = scalar_tuple;
                }
                matched = true;
            },
            0x51 => {
                if (pp == 0 and !w) {
                    form = 0;
                } else if (pp == 1 and w) {
                    form = 1;
                } else return common.invalid(d.s, d.raw);
                evex2 = .sqrt;
                allow_round = true;
                allow_bcast = true;
                bcast_elem = if (w) 8 else 4;
                matched = true;
            },
            0xc6 => {
                if (pp == 0 and !w) {
                    form = 0; // vshufps
                } else if (pp == 1 and w) {
                    form = 1; // vshufpd
                } else return common.invalid(d.s, d.raw);
                evex2 = .shuf;
                need_imm = true;
                matched = true;
            },
            0xc2 => {
                if (pp == 0 and !w) {
                    form = 4;
                    bcast_elem = 4;
                } else if (pp == 1 and w) {
                    form = 5;
                    bcast_elem = 8;
                } else return common.invalid(d.s, d.raw);
                avx = .evex_cmpk;
                is_cmpk = true;
                allow_sae = true;
                allow_bcast = true;
                need_imm = true;
                matched = true;
            },
            0xfe, 0xd4, 0xfa, 0xfb, 0xdb, 0xeb, 0xef => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                form = switch (op) {
                    0xfe => blk: {
                        if (w) return common.invalid(d.s, d.raw);
                        break :blk 0;
                    },
                    0xd4 => blk: {
                        if (!w) return common.invalid(d.s, d.raw);
                        break :blk 1;
                    },
                    0xfa => blk: {
                        if (w) return common.invalid(d.s, d.raw);
                        break :blk 2;
                    },
                    0xfb => blk: {
                        if (!w) return common.invalid(d.s, d.raw);
                        break :blk 3;
                    },
                    0xdb => 4 + @as(u8, @intFromBool(w)),
                    0xeb => 6 + @as(u8, @intFromBool(w)),
                    else => 8 + @as(u8, @intFromBool(w)),
                };
                avx = .evex_int;
                allow_bcast = true;
                bcast_elem = if (w) 8 else 4;
                matched = true;
            },
            0x76 => if (pp == 1 and !w) {
                avx = .evex_cmpk;
                form = 0;
                is_cmpk = true;
                allow_bcast = true;
                bcast_elem = 4;
                matched = true;
            },
            0x66 => if (pp == 1 and !w) {
                avx = .evex_cmpk;
                form = 2;
                is_cmpk = true;
                allow_bcast = true;
                bcast_elem = 4;
                matched = true;
            },
            0x70 => {
                if (pp == 1) {
                    form = 0;
                    evex2 = .pshufd;
                } else if (pp == 2 or pp == 3) {
                    form = if (pp == 2) 1 else 2; // pshufhw / pshuflw
                    evex2 = .bwimm;
                } else return common.invalid(d.s, d.raw);
                need_imm = true;
                matched = true;
            },
            0x63,
            0x60,
            0x61,
            0x68,
            0x69,
            0x67,
            0x6b,
            0xfc,
            0xfd,
            0xf8,
            0xf9,
            0xd5,
            0xe5,
            0xe4,
            0xe0,
            0xe3,
            0xf6,
            0xda,
            0xea,
            0xde,
            0xee,
            => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                const sub: Avx = switch (op) {
                    0x63 => .vpacksswb,
                    0x60 => .vpunpcklbw,
                    0x61 => .vpunpcklwd,
                    0x68 => .vpunpckhbw,
                    0x69 => .vpunpckhwd,
                    0x67 => .vpackuswb,
                    0x6b => .vpackssdw,
                    0xfc => .vpaddb,
                    0xfd => .vpaddw,
                    0xf8 => .vpsubb,
                    0xf9 => .vpsubw,
                    0xd5 => .vpmullw,
                    0xe5 => .vpmulhw,
                    0xe4 => .vpmulhuw,
                    0xe0 => .vpavgb,
                    0xe3 => .vpavgw,
                    0xf6 => .vpsadbw,
                    0xda => .vpminub,
                    0xea => .vpminsw,
                    0xde => .vpmaxub,
                    else => .vpmaxsw,
                };
                form = @intFromEnum(sub);
                evex2 = .bwbin;
                matched = true;
            },
            0x64, 0x65, 0x74, 0x75 => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                form = switch (op) {
                    0x64 => 28, // gtb
                    0x65 => 29, // gtw
                    0x74 => 26, // eqb
                    else => 27, // eqw
                };
                avx = .evex_cmpk;
                is_cmpk = true;
                matched = true;
            },
            0x71, 0x72, 0x73 => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                const opx = ins.opx;
                if (op == 0x72 and (opx == 0 or opx == 1)) {
                    const o: u8 = if (opx == 1) 3 else 4;
                    const wid: u8 = 2 + @as(u8, @intFromBool(w));
                    form = o | (wid << 4);
                    allow_bcast = true;
                    bcast_elem = if (w) 8 else 4;
                } else {
                    const wid: u8 = switch (op) {
                        0x71 => blk: {
                            if (w) return common.invalid(d.s, d.raw);
                            break :blk 1;
                        },
                        0x72 => blk: {
                            if (w) return common.invalid(d.s, d.raw);
                            break :blk 2;
                        },
                        else => blk: {
                            if (!w) return common.invalid(d.s, d.raw);
                            break :blk 3;
                        },
                    };
                    const o: u8 = switch (opx) {
                        6 => 0,
                        2 => 1,
                        4 => if (op == 0x73 and !w) return common.invalid(d.s, d.raw) else 2,
                        else => return common.invalid(d.s, d.raw),
                    };
                    form = o | (wid << 4);
                    allow_bcast = true;
                    bcast_elem = @as(u8, 1) << @as(u3, @intCast(wid));
                }
                evex2 = .shifti;
                need_imm = true;
                matched = true;
            },
            0xf1, 0xf2, 0xf3, 0xd1, 0xd2, 0xd3, 0xe1, 0xe2 => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                const wid: u8 = switch (op) {
                    0xf1, 0xd1, 0xe1 => 1,
                    0xf2, 0xd2 => 2,
                    0xe2 => if (w) 3 else 2,
                    else => 3,
                };
                if (w != (wid == 3)) return common.invalid(d.s, d.raw);
                const o: u8 = switch (op) {
                    0xf1, 0xf2, 0xf3 => 0,
                    0xd1, 0xd2, 0xd3 => 1,
                    else => 2,
                };
                form = o | (wid << 4);
                evex2 = .shiftr;
                matched = true;
            },
            0xec, 0xed, 0xdc, 0xdd, 0xe8, 0xe9, 0xd8, 0xd9 => {
                if (pp != 1 or w) return common.invalid(d.s, d.raw);
                form = switch (op) {
                    0xec => 0, // addsb
                    0xed => 1, // addsw
                    0xdc => 2, // addusb
                    0xdd => 3, // addusw
                    0xe8 => 4, // subsb
                    0xe9 => 5, // subsw
                    0xd8 => 6, // subusb
                    else => 7, // subusw
                };
                evex2 = .sat;
                matched = true;
            },
            0xf5 => {
                if (pp != 1 or w) return common.invalid(d.s, d.raw);
                form = 0;
                evex2 = .madd;
                matched = true;
            },
            else => {},
        }
    } else if (map == 2) {
        switch (op) {
            0x27, 0x26 => {
                if (pp != 1 and pp != 2) return common.invalid(d.s, d.raw);
                const nm = pp == 2;
                if (op == 0x27) {
                    form = if (w) (if (nm) 19 else 15) else (if (nm) 18 else 14);
                    bcast_elem = if (w) 8 else 4;
                    allow_bcast = true;
                } else {
                    form = if (w) (if (nm) 21 else 17) else (if (nm) 20 else 16);
                    bcast_elem = if (w) 2 else 1;
                }
                avx = .evex_cmpk;
                is_cmpk = true;
                matched = true;
            },
            0x65, 0x64, 0x66 => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                const base: u8 = switch (op) {
                    0x65 => 0, // float blend
                    0x64 => 2, // d/q blend
                    else => 4, // b/w blend
                };
                form = base + @as(u8, @intFromBool(w));
                evex2 = .blendm;
                if (op != 0x66) {
                    allow_bcast = true;
                    bcast_elem = if (w) 8 else 4;
                }
                matched = true;
            },
            0x20, 0x21, 0x22, 0x23, 0x24, 0x25 => {
                if (pp == 2 and !w) {
                    form = op;
                    evex2 = .bwnarrow;
                    const bw_src: u16 = switch (op) {
                        0x20 => 2,
                        0x21 => 4,
                        else => 8,
                    };
                    tuple_bytes = @intCast((@as(u16, 16) << @as(u4, @intCast(ll0))) / bw_src);
                    matched = true;
                } else if (pp == 1 and !w) {
                    form = op - 0x20;
                    const ratio: u16 = switch (form) {
                        0 => 2, // BW
                        1 => 4, // BD
                        2 => 8, // BQ
                        3 => 2, // WD
                        4 => 4, // WQ
                        else => 2, // DQ
                    };
                    tuple_bytes = @intCast((@as(u16, 16) << @as(u4, @intCast(ll0))) / ratio);
                    evex2 = .pmovext;
                    matched = true;
                }
            },
            0x30, 0x31, 0x32, 0x33, 0x34, 0x35 => {
                if (pp == 2 and !w) {
                    form = op - 0x30;
                    const ratio: u16 = switch (form) {
                        0 => 2, // WB
                        1 => 4, // DB
                        2 => 8, // QB
                        3 => 2, // DW
                        4 => 4, // QW
                        else => 2, // QD
                    };
                    tuple_bytes = @intCast((@as(u16, 16) << @as(u4, @intCast(ll0))) / ratio);
                    evex2 = .pmovn;
                    matched = true;
                } else if (pp == 1 and !w) {
                    const base: u8 = if (op >= 0x30) 6 else 0;
                    form = base + (op & 7);
                    const ratio: u16 = switch (form % 6) {
                        0 => 2,
                        1 => 4,
                        2 => 8,
                        3 => 2,
                        4 => 4,
                        else => 2,
                    };
                    tuple_bytes = @intCast((@as(u16, 16) << @as(u4, @intCast(ll0))) / ratio);
                    evex2 = .pmovext;
                    matched = true;
                }
            },
            0x28, 0x38 => {
                if (pp == 2) {
                    if (op == 0x28) {
                        form = if (w) 1 else 0; // B/W
                    } else {
                        form = if (w) 3 else 2; // D/Q
                    }
                    evex2 = .pmovm;
                    mask_forbidden = true;
                    matched = true;
                } else if (pp == 1 and !w and op == 0x38) {
                    form = @intFromEnum(Avx.vpminsb);
                    evex2 = .bwbin;
                    matched = true;
                }
            },
            0x29, 0x39 => {
                if (pp == 2) {
                    if (op == 0x29) {
                        form = if (w) 23 else 22;
                    } else {
                        form = if (w) 25 else 24;
                    }
                    avx = .evex_cmpk;
                    is_cmpk = true;
                    mask_forbidden = true;
                    matched = true;
                } else if (pp == 1 and w and op == 0x29) {
                    avx = .evex_cmpk;
                    form = 1;
                    is_cmpk = true;
                    allow_bcast = true;
                    bcast_elem = 8;
                    matched = true;
                } else if (pp == 1 and op == 0x39) {
                    avx = .evex_int;
                    form = 12 + @as(u8, @intFromBool(w));
                    allow_bcast = true;
                    bcast_elem = if (w) 8 else 4;
                    matched = true;
                }
            },
            0x12, 0x47, 0x10, 0x45, 0x11, 0x46 => {
                if (pp == 2 and !w and (op == 0x10 or op == 0x11 or op == 0x12)) {
                    form = op;
                    evex2 = .bwnarrow;
                    const bw_src: u16 = switch (op) {
                        0x10 => 2,
                        0x11 => 4,
                        else => 8,
                    };
                    tuple_bytes = @intCast((@as(u16, 16) << @as(u4, @intCast(ll0))) / bw_src);
                    matched = true;
                    // fall through to the end of this arm
                } else {
                    if (pp != 1) return common.invalid(d.s, d.raw);
                    const o: u8 = switch (op) {
                        0x12, 0x47 => 0,
                        0x10, 0x45 => 1,
                        else => 2,
                    };
                    var wid: u8 = undefined;
                    if (op == 0x12 or op == 0x10 or op == 0x11) {
                        if (!w) return common.invalid(d.s, d.raw);
                        wid = 1;
                    } else {
                        wid = if (w) 3 else 2;
                    }
                    form = o | (wid << 4);
                    evex2 = .shiftv;
                    if (wid >= 2) {
                        allow_bcast = true;
                        bcast_elem = if (wid == 3) 8 else 4;
                    }
                    matched = true;
                }
            },
            0x15, 0x14 => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                const o: u8 = if (op == 0x15) 3 else 4;
                const wid: u8 = 2 + @as(u8, @intFromBool(w));
                form = o | (wid << 4);
                evex2 = .shiftv;
                allow_bcast = true;
                bcast_elem = if (w) 8 else 4;
                matched = true;
            },
            0x1c, 0x1d, 0x1e, 0x1f => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                const wid: u8 = switch (op) {
                    0x1c => 0,
                    0x1d => 1,
                    0x1e => 2,
                    else => blk: {
                        if (!w) return common.invalid(d.s, d.raw);
                        break :blk 3;
                    },
                };
                form = wid;
                evex2 = .abs_;
                if (wid >= 2) {
                    allow_bcast = true;
                    bcast_elem = if (wid == 3) 8 else 4;
                }
                matched = true;
            },
            0x00 => {
                if (pp != 1 or w) return common.invalid(d.s, d.raw);
                form = 0;
                evex2 = .pshufb;
                matched = true;
            },
            0x36, 0x16, 0x0c, 0x0d, 0x7a, 0x7b, 0x7c => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                if (op == 0x36) {
                    form = 0 + @as(u8, @intFromBool(w)); // vpermd/q
                } else if (op == 0x16) {
                    form = 2 + @as(u8, @intFromBool(w)); // vpermps/pd
                } else if (op == 0x0c or op == 0x0d) {
                    if (w != (op == 0x0d)) return common.invalid(d.s, d.raw);
                    form = if (op == 0x0d) 7 else 6; // vpermilps/pd var
                } else if (op == 0x7a) {
                    if (w) return common.invalid(d.s, d.raw);
                    form = 0; // vpbroadcastb
                } else if (op == 0x7b) {
                    if (w) return common.invalid(d.s, d.raw);
                    form = 1; // vpbroadcastw
                } else {
                    form = 2 + @as(u8, @intFromBool(w)); // vpbroadcastd/q
                }
                evex2 = if (op >= 0x7a) .bcast else .perm;
                if (op == 0x7a) tuple_bytes = 1 else if (op == 0x7b) tuple_bytes = 2 else if (op == 0x7c) tuple_bytes = if (w) 8 else 4;
                matched = true;
            },
            0x75, 0x76, 0x77, 0x7d, 0x7e, 0x7f => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                const base: u8 = switch (op) {
                    0x75 => 0, // i2 b/w
                    0x76 => 2, // i2 d/q
                    0x77 => 4, // i2 ps/pd
                    0x7d => 6, // t2 b/w
                    0x7e => 8, // t2 d/q
                    else => 10, // t2 ps/pd
                };
                form = base + @as(u8, @intFromBool(w));
                evex2 = .permi2;
                matched = true;
            },
            0x2a, 0x3a => {
                if (pp == 2) {
                    if (op == 0x2a) {
                        if (!w) return common.invalid(d.s, d.raw);
                        form = 4; // mb2q
                    } else {
                        if (w) return common.invalid(d.s, d.raw);
                        form = 5; // mw2d
                    }
                    evex2 = .bcast;
                    mask_forbidden = true;
                    matched = true;
                } else if (pp == 1 and !w and op == 0x3a) {
                    form = @intFromEnum(Avx.vpminuw);
                    evex2 = .bwbin;
                    matched = true;
                }
            },
            0x88, 0x89, 0x8a, 0x8b => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                const base: u8 = if (op == 0x88 or op == 0x8a) 0 else 2;
                form = base + @as(u8, @intFromBool(w));
                evex2 = if (op == 0x88 or op == 0x89) .expand else .compress;
                tuple_bytes = if (form == 1 or form == 3) 8 else 4;
                matched = true;
            },
            0x90, 0x91, 0x92, 0x93, 0xa0, 0xa1, 0xa2, 0xa3 => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                if (!ins.mem or !ins.sib or !ins.has_index) return common.invalid(d.s, d.raw);
                if (ins.evex_v != 0) return common.invalid(d.s, d.raw);
                const sc = op >= 0xa0;
                const idx8 = op == 0x93 or op == 0x91 or op == 0xa3 or op == 0xa1;
                form = (@as(u8, @intFromBool(sc)) << 3) |
                    (@as(u8, @intFromBool(w)) << 1) |
                    @as(u8, @intFromBool(idx8));
                if (ins.evex_reg == ins.sib_index) return common.invalid(d.s, d.raw);
                evex2 = if (sc) .scatter else .gather;
                tuple_bytes = if (w) 8 else 4;
                matched = true;
            },
            0xc4, 0x44 => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                form = @as(u8, @intFromBool(w));
                evex2 = if (op == 0xc4) .conflict else .lzcnt;
                allow_bcast = true;
                bcast_elem = if (w) 8 else 4;
                matched = true;
            },
            0x0b, 0x2b, 0x3c, 0x3e => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                const sub: Avx = switch (op) {
                    0x0b => .vpmulhrsw,
                    0x2b => .vpackusdw,
                    0x3c => .vpmaxsb,
                    else => .vpmaxuw,
                };
                form = @intFromEnum(sub);
                evex2 = .bwbin;
                matched = true;
            },
            0x8d => {
                if (pp != 1 or !w) return common.invalid(d.s, d.raw);
                form = 0;
                evex2 = .permw;
                matched = true;
            },
            0x04 => {
                if (pp != 1 or w) return common.invalid(d.s, d.raw);
                form = 1;
                evex2 = .madd;
                matched = true;
            },
            0x40, 0x3b, 0x3d, 0x3f => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                const base: u8 = switch (op) {
                    0x40 => 10,
                    0x3b => 14,
                    0x3d => 16,
                    else => 18,
                };
                form = base + @as(u8, @intFromBool(w));
                avx = .evex_int;
                allow_bcast = true;
                bcast_elem = if (w) 8 else 4;
                matched = true;
            },
            0x37 => if (pp == 1 and w) {
                avx = .evex_cmpk;
                form = 3;
                is_cmpk = true;
                allow_bcast = true;
                bcast_elem = 8;
                matched = true;
            },
            // VPBROADCASTD/Q from xmm/m32 or xmm/m64 (EVEX.66.0F38.W0/W1).
            0x58, 0x59 => {
                if (pp != 1 or w != (op == 0x59)) return common.invalid(d.s, d.raw);
                if (ins.evex_v != 0) return common.invalid(d.s, d.raw);
                form = 6 + @as(u8, @intFromBool(w));
                evex2 = .bcast;
                tuple_bytes = if (w) 8 else 4;
                matched = true;
            },
            // VPBROADCASTB/W from xmm/m8/m16 (the GPR-source forms 7A/7B
            // are handled above).
            0x78, 0x79 => {
                if (pp != 1 or w) return common.invalid(d.s, d.raw);
                if (ins.evex_v != 0) return common.invalid(d.s, d.raw);
                form = if (op == 0x79) 9 else 8;
                evex2 = .bcast;
                tuple_bytes = if (op == 0x79) 2 else 1;
                matched = true;
            },
            else => {},
        }
    } else if (map == 3) {
        switch (op) {
            0x03, 0x04, 0x05, 0x18, 0x19, 0x23, 0x38, 0x39, 0x43 => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                const pd = w;
                switch (op) {
                    0x03 => form = 12 + @as(u8, @intFromBool(pd)), // valign
                    0x04 => {
                        if (pd) return common.invalid(d.s, d.raw);
                        form = 4; // vpermilps imm
                    },
                    0x05 => {
                        if (!pd) return common.invalid(d.s, d.raw);
                        form = 5; // vpermilpd imm
                    },
                    0x18 => form = 14 + @as(u8, @intFromBool(pd)), // insertf
                    0x19 => form = 18 + @as(u8, @intFromBool(pd)), // extractf
                    0x23 => form = 8 + @as(u8, @intFromBool(pd)), // shuff
                    0x38 => form = 16 + @as(u8, @intFromBool(pd)), // inserti
                    0x39 => form = 20 + @as(u8, @intFromBool(pd)), // extracti
                    else => form = 10 + @as(u8, @intFromBool(pd)), // shufi
                }
                evex2 = .perm;
                if (form >= 14 and form <= 21) tuple_bytes = 16;
                need_imm = true;
                matched = true;
            },
            0x0f, 0x42 => {
                if (pp != 1 or w) return common.invalid(d.s, d.raw);
                form = if (op == 0x42) 3 else 0; // dbpsad / palignr
                evex2 = if (op == 0x42) .dbpsad else .bwimm;
                need_imm = true;
                matched = true;
            },
            0x1f, 0x1e, 0x3f, 0x3e => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                if (op == 0x1f or op == 0x1e) {
                    const base: u8 = if (op == 0x1f) 10 else 12;
                    form = base + @as(u8, @intFromBool(w));
                    bcast_elem = if (w) 8 else 4;
                    allow_bcast = true;
                } else {
                    const base: u8 = if (op == 0x3f) 6 else 8;
                    form = base + @as(u8, @intFromBool(w));
                    bcast_elem = if (w) 2 else 1;
                }
                avx = .evex_cmpk;
                is_cmpk = true;
                need_imm = true;
                matched = true;
            },
            0x50, 0x51, 0x66, 0x67 => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                const scalar = op == 0x51 or op == 0x67;
                const cls = op == 0x66 or op == 0x67;
                form = (if (w) @as(u8, 1) else 0) + (if (scalar) @as(u8, 2) else 0);
                evex2 = if (cls) .fpclass else .range;
                need_imm = true;
                if (cls) {
                    is_cmpk = true;
                    if (!scalar) {
                        allow_bcast = true;
                        bcast_elem = if (w) 8 else 4;
                    }
                } else {
                    allow_sae = true;
                    if (!scalar) {
                        allow_bcast = true;
                        bcast_elem = if (w) 8 else 4;
                    }
                }
                matched = true;
            },
            0x25 => {
                if (pp != 1) return common.invalid(d.s, d.raw);
                form = @as(u8, @intFromBool(w));
                evex2 = .ternlog;
                allow_bcast = true;
                bcast_elem = if (w) 8 else 4;
                need_imm = true;
                matched = true;
            },
            else => {},
        }
    } else return common.invalid(d.s, d.raw);
    if (!matched) return common.invalid(d.s, d.raw);

    // EVEX.b: embedded rounding for register-source FP arithmetic/sqrt,
    // SAE for compares, broadcast for a memory source.
    if (bb and !ins.mem and allow_round) {
        ins.cc = ll0;
        ins.evex_ll = 2;
    } else {
        if (ll0 == 3) return common.invalid(d.s, d.raw);
        ins.evex_ll = ll0;
        if (bb and !ins.mem and !allow_sae) return common.invalid(d.s, d.raw);
    }
    ins.vex_l = ins.evex_ll != 0;
    if (bb and ins.mem and !allow_bcast) return common.invalid(d.s, d.raw);
    if (is_mov and ins.evex_v != 0) return common.invalid(d.s, d.raw);
    if (is_cmpk and form >= 22 and ins.evex_v != 0) return common.invalid(d.s, d.raw);
    if (evex2) |e| {
        switch (e) {
            .pmovn, .pmovext, .pmovm, .abs_, .sqrt => {
                if (ins.evex_v != 0) return common.invalid(d.s, d.raw);
            },
            else => {},
        }
        if (e == .pmovm and ins.evex_rm >= 8) return common.invalid(d.s, d.raw);
    }
    if (is_mov and avx == .evex_mov_store and ins.mem and z)
        return common.invalid(d.s, d.raw);
    if (evex2) |e| {
        if (e == .compress and ins.mem and z) return common.invalid(d.s, d.raw);
        if (e == .perm and form >= 18 and form <= 21 and ins.mem and z)
            return common.invalid(d.s, d.raw);
        if ((e == .expand or e == .compress or e == .bcast or e == .pshufd) and ins.evex_v != 0)
            return common.invalid(d.s, d.raw);
        if (e == .perm and (form == 4 or form == 5 or (form >= 18 and form <= 21)) and ins.evex_v != 0)
            return common.invalid(d.s, d.raw);
        if (e == .fpclass and ins.evex_v != 0) return common.invalid(d.s, d.raw);
        if (e == .bwimm and form != 0 and ins.evex_v != 0)
            return common.invalid(d.s, d.raw);
        if ((e == .gather or e == .scatter) and (z or !ins.mem))
            return common.invalid(d.s, d.raw);
    }
    if (mask_forbidden) {
        if (aaa != 0 or z) return common.invalid(d.s, d.raw);
    } else if (is_cmpk) {
        if (z) return common.invalid(d.s, d.raw);
        if (ins.evex_reg >= 8) return common.invalid(d.s, d.raw);
    } else if (z and aaa == 0) {
        return common.invalid(d.s, d.raw);
    }
    if (ins.mem and ins.md == 1) {
        const n: i64 = if (bb)
            bcast_elem
        else if (tuple_bytes != 0)
            tuple_bytes
        else
            @as(i64, 16) << @intCast(ins.evex_ll);
        ins.disp *= n;
    }
    if (need_imm) ins.imm = try d.immN(1);
    ins.evex_mask = aaa;
    ins.evex_zero = z;
    ins.evex_b = bb;
    if (evex2) |e| {
        ins.op = .evex2;
        ins.aux = @intFromEnum(e);
    } else {
        ins.op = .avx;
        ins.aux = @intFromEnum(avx);
    }
    ins.form = form;
}

fn kmaskWidth(pp: u2, w: bool) ?u2 {
    if (pp == 1 and !w) return 0; // B
    if (pp == 0 and !w) return 1; // W
    if (pp == 1 and w) return 2; // D
    if (pp == 0 and w) return 3; // Q
    return null;
}

/// KMOV GPR forms (92/93) use F2 for the 32/64-bit widths instead of 66,
/// because the 2-byte VEX form has no W bit for D.
fn kmaskGprWidth(pp: u2, w: bool) ?u2 {
    if (pp == 1 and !w) return 0; // B
    if (pp == 0 and !w) return 1; // W
    if (pp == 3 and !w) return 2; // D
    if (pp == 3 and w) return 3; // Q
    return null;
}

/// VEX-encoded opmask instructions (KMOV/KAND/KANDN/KOR/KXOR/KXNOR/KNOT/
/// KTEST/KSHIFT/KUNPCK). Returns false for opcodes outside this group.
fn kmaskDecode(d: *Dec, map: u8, op: u8, pp: u2, w: bool, vvvv: u4) common.DecodeError!bool {
    const ins = d.ins;
    const Kind = struct {
        const kmov_rm = 0;
        const kmov_mem = 1;
        const kmov_gpr_in = 2;
        const kmov_gpr_out = 3;
        const kand = 4;
        const kandn = 5;
        const kor = 6;
        const kxor = 7;
        const kxnor = 8;
        const knot = 9;
        const ktest = 10;
        const kshift = 11;
        const kunpck = 12;
    };
    if (map == 1) {
        switch (op) {
            0x90, 0x91, 0x92, 0x93 => {
                const wid = (if (op == 0x92 or op == 0x93)
                    kmaskGprWidth(pp, w)
                else
                    kmaskWidth(pp, w)) orelse return false;
                if (!ins.has_modrm) return false;
                if (op == 0x90) {
                    if (ins.md == 3) {
                        if (ins.reg >= 8 or ins.rm >= 8) return common.invalid(d.s, d.raw);
                    } else if (ins.reg >= 8) return common.invalid(d.s, d.raw);
                    ins.form = @as(u8, Kind.kmov_rm) | (@as(u8, wid) << 4);
                } else if (op == 0x91) {
                    if (ins.md == 3 or ins.reg >= 8) return common.invalid(d.s, d.raw);
                    ins.form = @as(u8, Kind.kmov_mem) | (@as(u8, wid) << 4);
                } else if (op == 0x92) {
                    if (ins.md != 3 or ins.reg >= 8) return common.invalid(d.s, d.raw);
                    ins.form = @as(u8, Kind.kmov_gpr_in) | (@as(u8, wid) << 4);
                } else {
                    if (ins.md != 3 or ins.rm >= 8) return common.invalid(d.s, d.raw);
                    ins.form = @as(u8, Kind.kmov_gpr_out) | (@as(u8, wid) << 4);
                }
                if (vvvv != 0) return common.invalid(d.s, d.raw);
                ins.op = .avx;
                ins.aux = @intFromEnum(Avx.kmask);
                return true;
            },
            0x41, 0x42, 0x45, 0x46, 0x47 => {
                const wid = kmaskWidth(pp, w) orelse return false;
                if (ins.md != 3 or ins.reg >= 8 or ins.rm >= 8 or vvvv >= 8)
                    return common.invalid(d.s, d.raw);
                const kind: u8 = switch (op) {
                    0x41 => Kind.kand,
                    0x42 => Kind.kandn,
                    0x45 => Kind.kor,
                    0x46 => Kind.kxnor,
                    else => Kind.kxor,
                };
                ins.op = .avx;
                ins.aux = @intFromEnum(Avx.kmask);
                ins.form = @as(u8, kind) | (@as(u8, wid) << 4);
                return true;
            },
            0x44 => {
                const wid = kmaskWidth(pp, w) orelse return false;
                if (ins.md != 3 or ins.reg >= 8 or ins.rm >= 8 or vvvv != 0)
                    return common.invalid(d.s, d.raw);
                ins.op = .avx;
                ins.aux = @intFromEnum(Avx.kmask);
                ins.form = @as(u8, Kind.knot) | (@as(u8, wid) << 4);
                return true;
            },
            0x99 => {
                const wid = kmaskWidth(pp, w) orelse return false;
                if (ins.md != 3 or ins.reg >= 8 or ins.rm >= 8 or vvvv != 0)
                    return common.invalid(d.s, d.raw);
                ins.op = .avx;
                ins.aux = @intFromEnum(Avx.kmask);
                ins.form = @as(u8, Kind.ktest) | (@as(u8, wid) << 4);
                return true;
            },
            0x4b => {
                var wid: u2 = undefined;
                if (pp == 1 and !w) {
                    wid = 0;
                } else if (pp == 0 and !w) {
                    wid = 1;
                } else if (pp == 0 and w) {
                    wid = 2;
                } else return false;
                if (ins.md != 3 or ins.reg >= 8 or ins.rm >= 8 or vvvv >= 8)
                    return common.invalid(d.s, d.raw);
                ins.op = .avx;
                ins.aux = @intFromEnum(Avx.kmask);
                ins.form = @as(u8, Kind.kunpck) | (@as(u8, wid) << 4);
                return true;
            },
            else => {},
        }
    } else if (map == 3 and op >= 0x30 and op <= 0x33) {
        if (pp != 1) return false;
        const left = op == 0x32 or op == 0x33;
        const dq = op == 0x31 or op == 0x33;
        const wid: u2 = (if (dq) @as(u2, 2) else 0) + @as(u2, @intFromBool(w));
        if (ins.md != 3 or ins.reg >= 8 or ins.rm >= 8 or vvvv != 0)
            return common.invalid(d.s, d.raw);
        ins.imm = try d.immN(1);
        ins.op = .avx;
        ins.aux = @intFromEnum(Avx.kmask);
        ins.form = @as(u8, Kind.kshift) | (@as(u8, wid) << 4) | (if (left) @as(u8, 0x40) else 0);
        return true;
    }
    return false;
}

/// VEX-encoded BMI1/BMI2 (2-byte C5 or 3-byte C4 prefix). Only the BMI
/// maps/opcodes are accepted here; AVX/AVX2 remain #UD.
fn vexOp(d: *Dec, first: u8) common.DecodeError!void {
    const ins = d.ins;
    if (ins.pfx.opsz16 or ins.pfx.rep != 0 or ins.pfx.rex != 0)
        return common.invalid(d.s, d.raw);
    var map: u8 = 1;
    var pp: u2 = 0;
    var w = false;
    var l = false;
    var vvvv: u4 = 0;
    var r: u1 = 0;
    var x: u1 = 0;
    var b: u1 = 0;
    const b1 = try d.byte();
    if (first == 0xc5) {
        r = if (b1 & 0x80 != 0) 0 else 1;
        vvvv = @intCast(~(b1 >> 3) & 0xf);
        l = b1 & 4 != 0;
        pp = @intCast(b1 & 3);
    } else {
        const b2 = try d.byte();
        r = if (b1 & 0x80 != 0) 0 else 1;
        x = if (b1 & 0x40 != 0) 0 else 1;
        b = if (b1 & 0x20 != 0) 0 else 1;
        map = b1 & 0x1f;
        w = b2 & 0x80 != 0;
        vvvv = @intCast(~(b2 >> 3) & 0xf);
        l = b2 & 4 != 0;
        pp = @intCast(b2 & 3);
    }
    const op = try d.byte();
    ins.pfx.rex = (if (w) @as(u8, 8) else 0) | (@as(u8, r) << 2) | (@as(u8, x) << 1) | b;
    ins.opsz = if (w) 8 else 4;
    ins.vvvv = vvvv;
    ins.vex_l = l;
    // VZEROUPPER / VZEROALL (C5 F8/F C 77): no ModRM, vvvv reserved.
    if (map == 1 and pp == 0 and !w and op == 0x77) {
        if (vvvv != 0) return common.invalid(d.s, d.raw);
        ins.op = .avx;
        ins.aux = @intFromEnum(if (l) Avx.vzeroall else Avx.vzeroupper);
        return;
    }
    try d.modrm();
    if (try kmaskDecode(d, map, op, pp, w, vvvv)) return;
    if (map == 2) {
        switch (op) {
            0xf2 => if (pp == 0) {
                ins.op = .bmi;
                ins.aux = @intFromEnum(Bmi.andn);
                return;
            },
            0xf7 => if (!l) {
                ins.op = .bmi;
                ins.aux = switch (pp) {
                    0 => @intFromEnum(Bmi.bextr),
                    1 => @intFromEnum(Bmi.shlx),
                    2 => @intFromEnum(Bmi.sarx),
                    else => @intFromEnum(Bmi.shrx),
                };
                return;
            },
            0xf3 => if (!l and pp == 0) {
                ins.op = .bmi;
                ins.aux = switch (ins.opx) {
                    1 => @intFromEnum(Bmi.blsr),
                    2 => @intFromEnum(Bmi.blsmsk),
                    3 => @intFromEnum(Bmi.blsi),
                    else => return common.invalid(d.s, d.raw),
                };
                return;
            },
            0xf5 => if (!l) {
                ins.op = .bmi;
                ins.aux = switch (pp) {
                    0 => @intFromEnum(Bmi.bzhi),
                    2 => @intFromEnum(Bmi.pext),
                    3 => @intFromEnum(Bmi.pdep),
                    else => return common.invalid(d.s, d.raw),
                };
                return;
            },
            0xf6 => if (!l and pp == 3) {
                ins.op = .bmi;
                ins.aux = @intFromEnum(Bmi.mulx);
                return;
            },
            // ---- AVX/AVX2 (map 0F38, 66-prefixed) ----
            0x00 => if (pp == 1) {
                avxSet(ins, .vpshufb);
                return;
            },
            0x01 => if (pp == 1) {
                avxSet(ins, .vphaddw);
                return;
            },
            0x02 => if (pp == 1) {
                avxSet(ins, .vphaddd);
                return;
            },
            0x03 => if (pp == 1) {
                avxSet(ins, .vphaddsw);
                return;
            },
            0x04 => if (pp == 1) {
                avxSet(ins, .vpmaddubsw);
                return;
            },
            0x05 => if (pp == 1) {
                avxSet(ins, .vphsubw);
                return;
            },
            0x06 => if (pp == 1) {
                avxSet(ins, .vphsubd);
                return;
            },
            0x07 => if (pp == 1) {
                avxSet(ins, .vphsubsw);
                return;
            },
            0x08 => if (pp == 1) {
                avxSet(ins, .vpsignb);
                return;
            },
            0x09 => if (pp == 1) {
                avxSet(ins, .vpsignw);
                return;
            },
            0x0a => if (pp == 1) {
                avxSet(ins, .vpsignd);
                return;
            },
            0x0b => if (pp == 1) {
                avxSet(ins, .vpmulhrsw);
                return;
            },
            0x0c => if (pp == 1) {
                avxSet(ins, .vpermilps);
                return;
            },
            0x0d => if (pp == 1) {
                avxSet(ins, .vpermilpd);
                return;
            },
            0x13 => if (pp == 1 and !w and vvvv == 0) {
                avxSet(ins, .vcvtph2ps);
                return;
            },
            0x16 => if (pp == 1 and l and !w) {
                avxSet(ins, .vpermps);
                return;
            },
            0x17 => if (pp == 1 and vvvv == 0) {
                avxSet(ins, .vptest);
                return;
            },
            // AVX: VBROADCASTSS (VEX.128/256.66.0F38.W0 18).
            0x18 => if (pp == 1 and !w and vvvv == 0) {
                avxSet(ins, .vbroadcastss);
                return;
            },
            0x19 => if (pp == 1 and l and !w and vvvv == 0) {
                avxSet(ins, .vbroadcastsd);
                return;
            },
            0x1a => if (pp == 1 and l and !w and vvvv == 0 and ins.mem) {
                avxSet(ins, .vbroadcastf128);
                return;
            },
            0x1c => if (pp == 1 and vvvv == 0) {
                avxSet(ins, .vpabsb);
                return;
            },
            0x1d => if (pp == 1 and vvvv == 0) {
                avxSet(ins, .vpabsw);
                return;
            },
            0x1e => if (pp == 1 and vvvv == 0) {
                avxSet(ins, .vpabsd);
                return;
            },
            0x20 => if (pp == 1 and vvvv == 0) {
                avxSet(ins, .vpmovsxbw);
                return;
            },
            0x21 => if (pp == 1 and vvvv == 0) {
                avxSet(ins, .vpmovsxbd);
                return;
            },
            0x22 => if (pp == 1 and vvvv == 0) {
                avxSet(ins, .vpmovsxbq);
                return;
            },
            0x23 => if (pp == 1 and vvvv == 0) {
                avxSet(ins, .vpmovsxwd);
                return;
            },
            0x24 => if (pp == 1 and vvvv == 0) {
                avxSet(ins, .vpmovsxwq);
                return;
            },
            0x25 => if (pp == 1 and vvvv == 0) {
                avxSet(ins, .vpmovsxdq);
                return;
            },
            0x28 => if (pp == 1) {
                avxSet(ins, .vpmuldq);
                return;
            },
            0x29 => if (pp == 1) {
                avxSet(ins, .vpcmpeqq);
                return;
            },
            0x2a => if (pp == 1 and vvvv == 0 and ins.mem) {
                avxSet(ins, .vmovntdqa);
                return;
            },
            0x2b => if (pp == 1) {
                avxSet(ins, .vpackusdw);
                return;
            },
            0x2c => if (pp == 1 and !w and ins.mem) {
                avxSet(ins, .vmaskmovps_load);
                return;
            },
            0x2d => if (pp == 1 and !w and ins.mem) {
                avxSet(ins, .vmaskmovpd_load);
                return;
            },
            0x2e => if (pp == 1 and !w and ins.mem) {
                avxSet(ins, .vmaskmovps_store);
                return;
            },
            0x2f => if (pp == 1 and !w and ins.mem) {
                avxSet(ins, .vmaskmovpd_store);
                return;
            },
            0x30 => if (pp == 1 and vvvv == 0) {
                avxSet(ins, .vpmovzxbw);
                return;
            },
            0x31 => if (pp == 1 and vvvv == 0) {
                avxSet(ins, .vpmovzxbd);
                return;
            },
            0x32 => if (pp == 1 and vvvv == 0) {
                avxSet(ins, .vpmovzxbq);
                return;
            },
            0x33 => if (pp == 1 and vvvv == 0) {
                avxSet(ins, .vpmovzxwd);
                return;
            },
            0x34 => if (pp == 1 and vvvv == 0) {
                avxSet(ins, .vpmovzxwq);
                return;
            },
            0x35 => if (pp == 1 and vvvv == 0) {
                avxSet(ins, .vpmovzxdq);
                return;
            },
            0x36 => if (pp == 1 and l and !w) {
                avxSet(ins, .vpermd);
                return;
            },
            0x37 => if (pp == 1) {
                avxSet(ins, .vpcmpgtq);
                return;
            },
            0x38 => if (pp == 1) {
                avxSet(ins, .vpminsb);
                return;
            },
            0x39 => if (pp == 1) {
                avxSet(ins, .vpminsd);
                return;
            },
            0x3a => if (pp == 1) {
                avxSet(ins, .vpminuw);
                return;
            },
            0x3b => if (pp == 1) {
                avxSet(ins, .vpminud);
                return;
            },
            0x3c => if (pp == 1) {
                avxSet(ins, .vpmaxsb);
                return;
            },
            0x3d => if (pp == 1) {
                avxSet(ins, .vpmaxsd);
                return;
            },
            0x3e => if (pp == 1) {
                avxSet(ins, .vpmaxuw);
                return;
            },
            0x3f => if (pp == 1) {
                avxSet(ins, .vpmaxud);
                return;
            },
            0x40 => if (pp == 1) {
                avxSet(ins, .vpmulld);
                return;
            },
            0x58 => if (pp == 1 and !w and vvvv == 0) {
                avxSet(ins, .vpbroadcastd);
                return;
            },
            0x59 => if (pp == 1 and !w and vvvv == 0) {
                avxSet(ins, .vpbroadcastq);
                return;
            },
            0x5a => if (pp == 1 and l and !w and vvvv == 0 and ins.mem) {
                avxSet(ins, .vbroadcasti128);
                return;
            },
            0x78 => if (pp == 1 and !w and vvvv == 0) {
                avxSet(ins, .vpbroadcastb);
                return;
            },
            0x79 => if (pp == 1 and !w and vvvv == 0) {
                avxSet(ins, .vpbroadcastw);
                return;
            },
            0x8c => if (pp == 1 and ins.mem) {
                avxSet(ins, if (w) .vpmaskmovq_load else .vpmaskmovd_load);
                return;
            },
            0x8e => if (pp == 1 and ins.mem) {
                avxSet(ins, if (w) .vpmaskmovq_store else .vpmaskmovd_store);
                return;
            },
            0x0e => if (pp == 1 and !w and vvvv == 0) {
                avxSet(ins, .vtestps);
                return;
            },
            0x0f => if (pp == 1 and !w and vvvv == 0) {
                avxSet(ins, .vtestpd);
                return;
            },
            0x41 => if (pp == 1 and !w and !l and vvvv == 0) {
                avxSet(ins, .vphminposuw);
                return;
            },
            0xdb => if (pp == 1 and !l and vvvv == 0) {
                avxSet(ins, .vaesimc);
                return;
            },
            0xdc => if (pp == 1 and !l) {
                avxSet(ins, .vaesenc);
                return;
            },
            0xdd => if (pp == 1 and !l) {
                avxSet(ins, .vaesenclast);
                return;
            },
            0xde => if (pp == 1 and !l) {
                avxSet(ins, .vaesdec);
                return;
            },
            0xdf => if (pp == 1 and !l) {
                avxSet(ins, .vaesdeclast);
                return;
            },
            0xcf => if (pp == 1 and !w) {
                ins.op = .gfni;
                ins.aux = @intFromEnum(Gfni.gf2p8mulb);
                ins.form = 1;
                return;
            },
            0x45 => if (pp == 1) {
                avxSet(ins, .vpsrlv);
                return;
            },
            0x46 => if (pp == 1 and !w) {
                avxSet(ins, .vpsrav);
                return;
            },
            0x47 => if (pp == 1) {
                avxSet(ins, .vpsllv);
                return;
            },
            0x90, 0x91, 0x92, 0x93 => if (pp == 1 and ins.sib and
                (l or ((op == 0x91 or op == 0x93) and !w)))
            {
                const idx_q = op == 0x91 or op == 0x93;
                const cnt8 = !w and (op == 0x90 or op == 0x92);
                // The index, mask and destination registers must be distinct.
                if (ins.reg == vvvv or ins.reg == ins.sib_index or vvvv == ins.sib_index)
                    return common.invalid(d.s, d.raw);
                avxSetForm(ins, .vgather, @as(u8, @intFromBool(idx_q)) |
                    (@as(u8, @intFromBool(w)) << 1) |
                    (@as(u8, @intFromBool(cnt8)) << 2));
                return;
            },
            0x98...0x9f, 0xa8...0xaf, 0xb8...0xbf => if (pp == 1) {
                const low: u8 = op & 0x0f;
                const kind: u8 = (low >> 1) - 4;
                const order: u8 = (op >> 4) - 9;
                const scalar: u8 = if (low & 1 != 0) 0x10 else 0;
                avxSetForm(ins, .vfma, kind | (order << 2) | scalar);
                return;
            },
            else => {},
        }
    } else if (map == 3) {
        switch (op) {
            0xf0 => if (!l and pp == 3) {
                ins.op = .bmi;
                ins.aux = @intFromEnum(Bmi.rorx);
                ins.imm = try d.immN(1);
                return;
            },
            // ---- AVX/AVX2 (map 0F3A, 66-prefixed) ----
            0x00 => if (pp == 1 and l and w and vvvv == 0) {
                avxSet(ins, .vpermq);
                ins.imm = try d.immN(1);
                return;
            },
            0x01 => if (pp == 1 and l and w and vvvv == 0) {
                avxSet(ins, .vpermpd);
                ins.imm = try d.immN(1);
                return;
            },
            0x02 => if (pp == 1 and !w) {
                avxSet(ins, .vpblendd);
                ins.imm = try d.immN(1);
                return;
            },
            0x04 => if (pp == 1 and !w and vvvv == 0) {
                avxSet(ins, .vpermilps);
                ins.form = 1;
                ins.imm = try d.immN(1);
                return;
            },
            0x05 => if (pp == 1 and !w and vvvv == 0) {
                avxSet(ins, .vpermilpd);
                ins.form = 1;
                ins.imm = try d.immN(1);
                return;
            },
            // AVX: VPERM2F128 (VEX.256.66.0F3A.W0 06).
            0x06 => if (l and pp == 1 and !w) {
                avxSet(ins, .vperm2f128);
                ins.imm = try d.immN(1);
                return;
            },
            0x0c => if (pp == 1 and !w) {
                avxSet(ins, .vblendps);
                ins.imm = try d.immN(1);
                return;
            },
            0x0d => if (pp == 1 and !w) {
                avxSet(ins, .vblendpd);
                ins.imm = try d.immN(1);
                return;
            },
            0x0e => if (pp == 1 and !w) {
                avxSet(ins, .vpblendw);
                ins.imm = try d.immN(1);
                return;
            },
            0x0f => if (pp == 1 and !w) {
                avxSet(ins, .vpalignr);
                ins.imm = try d.immN(1);
                return;
            },
            0x1d => if (pp == 1 and !w and vvvv == 0) {
                avxSet(ins, .vcvtps2ph);
                ins.imm = try d.immN(1);
                return;
            },
            0x18 => if (pp == 1 and l and !w) {
                avxSet(ins, .vinsertf128);
                ins.imm = try d.immN(1);
                return;
            },
            0x19 => if (pp == 1 and l and !w and vvvv == 0) {
                avxSet(ins, .vextractf128);
                ins.imm = try d.immN(1);
                return;
            },
            0x38 => if (pp == 1 and l and !w) {
                avxSet(ins, .vinserti128);
                ins.imm = try d.immN(1);
                return;
            },
            0x39 => if (pp == 1 and l and !w and vvvv == 0) {
                avxSet(ins, .vextracti128);
                ins.imm = try d.immN(1);
                return;
            },
            0x46 => if (pp == 1 and l and !w) {
                avxSet(ins, .vperm2i128);
                ins.imm = try d.immN(1);
                return;
            },
            0x4a => if (pp == 1 and !w) {
                avxSet(ins, .vblendvps);
                ins.imm = try d.immN(1);
                return;
            },
            0x4b => if (pp == 1 and !w) {
                avxSet(ins, .vblendvpd);
                ins.imm = try d.immN(1);
                return;
            },
            0x4c => if (pp == 1 and !w) {
                avxSet(ins, .vpblendvb);
                ins.imm = try d.immN(1);
                return;
            },
            0x14 => if (pp == 1 and !w and !l and vvvv == 0) {
                avxSetForm(ins, .vpextr, 0);
                ins.imm = try d.immN(1);
                return;
            },
            0x15 => if (pp == 1 and !w and !l and vvvv == 0) {
                avxSetForm(ins, .vpextr, 2);
                ins.imm = try d.immN(1);
                return;
            },
            0x16 => if (pp == 1 and !l and vvvv == 0) {
                avxSetForm(ins, .vpextr, 3);
                ins.imm = try d.immN(1);
                return;
            },
            0x20 => if (pp == 1 and !w and !l) {
                avxSetForm(ins, .vpinsr, 0);
                ins.imm = try d.immN(1);
                return;
            },
            0x22 => if (pp == 1 and !l) {
                avxSetForm(ins, .vpinsr, if (w) 3 else 2);
                ins.imm = try d.immN(1);
                return;
            },
            0x42 => if (pp == 1 and !w and !l) {
                avxSet(ins, .vmpsadbw);
                ins.imm = try d.immN(1);
                return;
            },
            0xce => if (pp == 1 and w) {
                ins.op = .gfni;
                ins.aux = @intFromEnum(Gfni.gf2p8affineqb);
                ins.form = 1;
                ins.imm = try d.immN(1);
                return;
            },
            0xcf => if (pp == 1 and w) {
                ins.op = .gfni;
                ins.aux = @intFromEnum(Gfni.gf2p8affineinvqb);
                ins.form = 1;
                ins.imm = try d.immN(1);
                return;
            },
            0x44 => if (pp == 1 and !w and !l) {
                avxSet(ins, .vpclmulqdq);
                ins.imm = try d.immN(1);
                return;
            },
            0x60 => if (pp == 1 and !w and !l and vvvv == 0) {
                avxSet(ins, .vpcmpestrm);
                ins.imm = try d.immN(1);
                return;
            },
            0x61 => if (pp == 1 and !w and !l and vvvv == 0) {
                avxSet(ins, .vpcmpestri);
                ins.imm = try d.immN(1);
                return;
            },
            0x62 => if (pp == 1 and !w and !l and vvvv == 0) {
                avxSet(ins, .vpcmpistrm);
                ins.imm = try d.immN(1);
                return;
            },
            0x63 => if (pp == 1 and !w and !l and vvvv == 0) {
                avxSet(ins, .vpcmpistri);
                ins.imm = try d.immN(1);
                return;
            },
            0xdf => if (pp == 1 and !w and !l and vvvv == 0) {
                avxSet(ins, .vaeskeygenassist);
                ins.imm = try d.immN(1);
                return;
            },
            0x08 => if (pp == 1 and !w and vvvv == 0) {
                avxSetForm(ins, .vround, 0);
                ins.imm = try d.immN(1);
                return;
            },
            0x09 => if (pp == 1 and !w and vvvv == 0) {
                avxSetForm(ins, .vround, 1);
                ins.imm = try d.immN(1);
                return;
            },
            0x0a => if (pp == 1 and !w) {
                avxSetForm(ins, .vround, 2);
                ins.imm = try d.immN(1);
                return;
            },
            0x0b => if (pp == 1 and !w) {
                avxSetForm(ins, .vround, 3);
                ins.imm = try d.immN(1);
                return;
            },
            0x17 => if (pp == 1 and !w and vvvv == 0) {
                avxSet(ins, .vextractps);
                ins.imm = try d.immN(1);
                return;
            },
            0x21 => if (pp == 1 and !w and !l) {
                avxSet(ins, .vinsertps);
                ins.imm = try d.immN(1);
                return;
            },
            0x40 => if (pp == 1 and !w) {
                avxSet(ins, .vdpps);
                ins.imm = try d.immN(1);
                return;
            },
            0x41 => if (pp == 1 and !w and !l) {
                avxSet(ins, .vdppd);
                ins.imm = try d.immN(1);
                return;
            },
            else => {},
        }
    } else if (map == 1) {
        // VPSHUFD/VPSHUFHW/VPSHUFLW share opcode 0x70 with different 66/F3/F2.
        if (op == 0x70) {
            if (pp == 1) {
                avxSet(ins, .vpshufd);
            } else if (pp == 2) {
                avxSet(ins, .vpshufhw);
            } else if (pp == 3) {
                avxSet(ins, .vpshuflw);
            } else return common.invalid(d.s, d.raw);
            ins.imm = try d.immN(1);
            return;
        }
        if (pp == 0) {
            switch (op) {
                0x10 => {
                    avxMove(ins, .vmovups_load, vvvv);
                    return;
                },
                0x11 => {
                    avxMove(ins, .vmovups_store, vvvv);
                    return;
                },
                0x28 => {
                    avxMove(ins, .vmovaps_load, vvvv);
                    return;
                },
                0x29 => {
                    avxMove(ins, .vmovaps_store, vvvv);
                    return;
                },
                0x2b => if (ins.mem and vvvv == 0) {
                    avxSet(ins, .vmovntps);
                    return;
                },
                0x58 => {
                    avxNds(ins, .vaddps);
                    return;
                },
                0x59 => {
                    avxNds(ins, .vmulps);
                    return;
                },
                0x5c => {
                    avxNds(ins, .vsubps);
                    return;
                },
                0x5e => {
                    avxNds(ins, .vdivps);
                    return;
                },
                0x54 => {
                    avxNds(ins, .vandps);
                    return;
                },
                0x56 => {
                    avxNds(ins, .vorps);
                    return;
                },
                0x57 => {
                    avxNds(ins, .vxorps);
                    return;
                },
                0xc6 => {
                    avxNds(ins, .vshufps);
                    ins.imm = try d.immN(1);
                    return;
                },
                0x12 => if (ins.md == 3) {
                    avxSet(ins, .vmovhlps);
                    return;
                } else {
                    avxSetForm(ins, .vmovlps, 0);
                    return;
                },
                0x13 => if (ins.mem) {
                    avxSetForm(ins, .vmovlps, 1);
                    return;
                },
                0x14 => {
                    avxSet(ins, .vunpcklps);
                    return;
                },
                0x15 => {
                    avxSet(ins, .vunpckhps);
                    return;
                },
                0x16 => if (ins.md == 3) {
                    avxSet(ins, .vmovlhps);
                    return;
                } else {
                    avxSetForm(ins, .vmovhps, 0);
                    return;
                },
                0x17 => if (ins.mem) {
                    avxSetForm(ins, .vmovhps, 1);
                    return;
                },
                0x51 => if (vvvv == 0) {
                    avxSetForm(ins, .vfloat, 6);
                    return;
                },
                0x52 => if (vvvv == 0) {
                    avxSetForm(ins, .vfloat, 8);
                    return;
                },
                0x53 => if (vvvv == 0) {
                    avxSetForm(ins, .vfloat, 7);
                    return;
                },
                0x55 => {
                    avxSet(ins, .vandnps);
                    return;
                },
                0x5a => if (vvvv == 0) {
                    avxSetForm(ins, .vcvtpacked, 3);
                    return;
                },
                0x5b => if (vvvv == 0) {
                    avxSetForm(ins, .vcvtpacked, 0);
                    return;
                },
                0x5d => {
                    avxSetForm(ins, .vfloat, 4);
                    return;
                },
                0x5f => {
                    avxSetForm(ins, .vfloat, 5);
                    return;
                },
                0xc2 => {
                    avxSetForm(ins, .vcmp, 2);
                    ins.imm = try d.immN(1);
                    return;
                },
                0x2e => if (vvvv == 0) {
                    avxSet(ins, .vucomiss);
                    return;
                },
                0x2f => if (vvvv == 0) {
                    avxSet(ins, .vcomiss);
                    return;
                },
                0x50 => if (vvvv == 0 and ins.md == 3) {
                    avxSet(ins, .vmovmskps);
                    return;
                },
                0xae => if (pp == 0 and !l and vvvv == 0 and ins.mem) {
                    ins.op = .avx;
                    ins.aux = switch (ins.opx) {
                        2 => @intFromEnum(Avx.vldmxcsr),
                        3 => @intFromEnum(Avx.vstmxcsr),
                        else => return common.invalid(d.s, d.raw),
                    };
                    return;
                },
                else => {},
            }
        } else if (pp == 1) {
            switch (op) {
                0x6f => {
                    avxMove(ins, .vmovdqa_load, vvvv);
                    return;
                },
                0x7f => {
                    avxMove(ins, .vmovdqa_store, vvvv);
                    return;
                },
                0x10 => {
                    avxMove(ins, .vmovupd_load, vvvv);
                    return;
                },
                0x11 => {
                    avxMove(ins, .vmovupd_store, vvvv);
                    return;
                },
                0x12 => if (ins.mem) {
                    avxSetForm(ins, .vmovlpd, 0);
                    return;
                },
                0x13 => if (ins.mem and vvvv == 0) {
                    avxSetForm(ins, .vmovlpd, 1);
                    return;
                },
                0x14 => {
                    avxSet(ins, .vunpcklpd);
                    return;
                },
                0x15 => {
                    avxSet(ins, .vunpckhpd);
                    return;
                },
                0x16 => if (ins.mem) {
                    avxSetForm(ins, .vmovhpd, 0);
                    return;
                },
                0x17 => if (ins.mem and vvvv == 0) {
                    avxSetForm(ins, .vmovhpd, 1);
                    return;
                },
                0x28 => {
                    avxMove(ins, .vmovapd_load, vvvv);
                    return;
                },
                0x29 => {
                    avxMove(ins, .vmovapd_store, vvvv);
                    return;
                },
                0x51 => if (vvvv == 0) {
                    avxSetForm(ins, .vfloat, 6 | 0x10);
                    return;
                },
                0x54 => {
                    avxSet(ins, .vandpd);
                    return;
                },
                0x55 => {
                    avxSet(ins, .vandnpd);
                    return;
                },
                0x56 => {
                    avxSet(ins, .vorpd);
                    return;
                },
                0x57 => {
                    avxSet(ins, .vxorpd);
                    return;
                },
                0x58 => {
                    avxSetForm(ins, .vfloat, 0 | 0x10);
                    return;
                },
                0x59 => {
                    avxSetForm(ins, .vfloat, 2 | 0x10);
                    return;
                },
                0x5a => if (vvvv == 0) {
                    avxSetForm(ins, .vcvtpacked, 4);
                    return;
                },
                0x5b => if (vvvv == 0) {
                    avxSetForm(ins, .vcvtpacked, 1);
                    return;
                },
                0x5c => {
                    avxSetForm(ins, .vfloat, 1 | 0x10);
                    return;
                },
                0x5d => {
                    avxSetForm(ins, .vfloat, 4 | 0x10);
                    return;
                },
                0x5e => {
                    avxSetForm(ins, .vfloat, 3 | 0x10);
                    return;
                },
                0x5f => {
                    avxSetForm(ins, .vfloat, 5 | 0x10);
                    return;
                },
                0xe6 => if (vvvv == 0) {
                    avxSetForm(ins, .vcvtpacked, 7);
                    return;
                },
                0xc2 => {
                    avxSetForm(ins, .vcmp, 3);
                    ins.imm = try d.immN(1);
                    return;
                },
                0x2b => if (ins.mem and vvvv == 0) {
                    avxSet(ins, .vmovntpd);
                    return;
                },
                0x2e => if (vvvv == 0) {
                    avxSet(ins, .vucomisd);
                    return;
                },
                0x2f => if (vvvv == 0) {
                    avxSet(ins, .vcomisd);
                    return;
                },
                0x50 => if (vvvv == 0 and ins.md == 3) {
                    avxSet(ins, .vmovmskpd);
                    return;
                },
                0x6e => if (!l and vvvv == 0) {
                    avxSetForm(ins, .vmovd, 0);
                    return;
                },
                0x7e => if (!l and vvvv == 0) {
                    avxSetForm(ins, .vmovd, 1);
                    return;
                },
                0x7c => {
                    avxSet(ins, .vhaddpd);
                    return;
                },
                0x7d => {
                    avxSet(ins, .vhsubpd);
                    return;
                },
                0xc4 => if (!l) {
                    avxSetForm(ins, .vpinsr, 1);
                    ins.imm = try d.immN(1);
                    return;
                },
                0xc5 => if (!l and vvvv == 0) {
                    avxSetForm(ins, .vpextr, 1);
                    ins.imm = try d.immN(1);
                    return;
                },
                0xd0 => {
                    avxSet(ins, .vaddsubpd);
                    return;
                },
                0xd6 => if (!l and vvvv == 0) {
                    avxSetForm(ins, .vmovq, 1);
                    return;
                },
                0x60 => {
                    avxSet(ins, .vpunpcklbw);
                    return;
                },
                0x61 => {
                    avxSet(ins, .vpunpcklwd);
                    return;
                },
                0x62 => {
                    avxSet(ins, .vpunpckldq);
                    return;
                },
                0x63 => {
                    avxSet(ins, .vpacksswb);
                    return;
                },
                0x64 => {
                    avxSet(ins, .vpcmpgtb);
                    return;
                },
                0x65 => {
                    avxSet(ins, .vpcmpgtw);
                    return;
                },
                0x66 => {
                    avxSet(ins, .vpcmpgtd);
                    return;
                },
                0x67 => {
                    avxSet(ins, .vpackuswb);
                    return;
                },
                0x68 => {
                    avxSet(ins, .vpunpckhbw);
                    return;
                },
                0x69 => {
                    avxSet(ins, .vpunpckhwd);
                    return;
                },
                0x6a => {
                    avxSet(ins, .vpunpckhdq);
                    return;
                },
                0x6b => {
                    avxSet(ins, .vpackssdw);
                    return;
                },
                0x6c => {
                    avxSet(ins, .vpunpcklqdq);
                    return;
                },
                0x6d => {
                    avxSet(ins, .vpunpckhqdq);
                    return;
                },
                0x71, 0x72, 0x73 => {
                    if (ins.md != 3) return common.invalid(d.s, d.raw);
                    const imm = try d.immN(1);
                    const s = switch (ins.opx) {
                        2 => if (op == 0x71) Avx.vpsrlw else if (op == 0x72) Avx.vpsrld else Avx.vpsrlq,
                        3 => if (op == 0x73) Avx.vpsrldq else return common.invalid(d.s, d.raw),
                        4 => if (op == 0x71) Avx.vpsraw else if (op == 0x72) Avx.vpsrad else return common.invalid(d.s, d.raw),
                        6 => if (op == 0x71) Avx.vpsllw else if (op == 0x72) Avx.vpslld else Avx.vpsllq,
                        7 => if (op == 0x73) Avx.vpslldq else return common.invalid(d.s, d.raw),
                        else => return common.invalid(d.s, d.raw),
                    };
                    avxSet(ins, s);
                    ins.form = 1;
                    ins.imm = imm;
                    return;
                },
                0x74 => {
                    avxSet(ins, .vpcmpeqb);
                    return;
                },
                0x75 => {
                    avxSet(ins, .vpcmpeqw);
                    return;
                },
                0x76 => {
                    avxSet(ins, .vpcmpeqd);
                    return;
                },
                0xc6 => {
                    avxNds(ins, .vshufpd);
                    ins.imm = try d.immN(1);
                    return;
                },
                0xd1 => {
                    avxSet(ins, .vpsrlw);
                    return;
                },
                0xd2 => {
                    avxSet(ins, .vpsrld);
                    return;
                },
                0xd3 => {
                    avxSet(ins, .vpsrlq);
                    return;
                },
                0xd4 => {
                    avxSet(ins, .vpaddq);
                    return;
                },
                0xd5 => {
                    avxSet(ins, .vpmullw);
                    return;
                },
                0xd7 => if (vvvv == 0) {
                    avxSet(ins, .vpmovmskb);
                    return;
                },
                0xd8 => {
                    avxSet(ins, .vpsubusb);
                    return;
                },
                0xd9 => {
                    avxSet(ins, .vpsubusw);
                    return;
                },
                0xda => {
                    avxSet(ins, .vpminub);
                    return;
                },
                0xdb => {
                    avxSet(ins, .vpand);
                    return;
                },
                0xdc => {
                    avxSet(ins, .vpaddusb);
                    return;
                },
                0xdd => {
                    avxSet(ins, .vpaddusw);
                    return;
                },
                0xde => {
                    avxSet(ins, .vpmaxub);
                    return;
                },
                0xdf => {
                    avxSet(ins, .vpandn);
                    return;
                },
                0xe0 => {
                    avxSet(ins, .vpavgb);
                    return;
                },
                0xe1 => {
                    avxSet(ins, .vpsraw);
                    return;
                },
                0xe2 => {
                    avxSet(ins, .vpsrad);
                    return;
                },
                0xe3 => {
                    avxSet(ins, .vpavgw);
                    return;
                },
                0xe4 => {
                    avxSet(ins, .vpmulhuw);
                    return;
                },
                0xe5 => {
                    avxSet(ins, .vpmulhw);
                    return;
                },
                0xe7 => if (ins.mem and vvvv == 0) {
                    avxSet(ins, .vmovntdq);
                    return;
                },
                0xe8 => {
                    avxSet(ins, .vpsubsb);
                    return;
                },
                0xe9 => {
                    avxSet(ins, .vpsubsw);
                    return;
                },
                0xea => {
                    avxSet(ins, .vpminsw);
                    return;
                },
                0xeb => {
                    avxSet(ins, .vpor);
                    return;
                },
                0xec => {
                    avxSet(ins, .vpaddsb);
                    return;
                },
                0xed => {
                    avxSet(ins, .vpaddsw);
                    return;
                },
                0xee => {
                    avxSet(ins, .vpmaxsw);
                    return;
                },
                0xef => {
                    avxSet(ins, .vpxor);
                    return;
                },
                0xf1 => {
                    avxSet(ins, .vpsllw);
                    return;
                },
                0xf2 => {
                    avxSet(ins, .vpslld);
                    return;
                },
                0xf3 => {
                    avxSet(ins, .vpsllq);
                    return;
                },
                0xf4 => {
                    avxSet(ins, .vpmuludq);
                    return;
                },
                0xf5 => {
                    avxSet(ins, .vpmaddwd);
                    return;
                },
                0xf6 => {
                    avxSet(ins, .vpsadbw);
                    return;
                },
                0xf7 => if (!l and vvvv == 0 and ins.md == 3) {
                    avxSet(ins, .vmaskmovdqu);
                    return;
                },
                0xf8 => {
                    avxSet(ins, .vpsubb);
                    return;
                },
                0xf9 => {
                    avxSet(ins, .vpsubw);
                    return;
                },
                0xfa => {
                    avxSet(ins, .vpsubd);
                    return;
                },
                0xfb => {
                    avxSet(ins, .vpsubq);
                    return;
                },
                0xfc => {
                    avxSet(ins, .vpaddb);
                    return;
                },
                0xfd => {
                    avxSet(ins, .vpaddw);
                    return;
                },
                0xfe => {
                    avxSet(ins, .vpaddd);
                    return;
                },
                else => {},
            }
        } else if (pp == 2) {
            switch (op) {
                0x12 => if (vvvv == 0) {
                    avxSet(ins, .vmovsldup);
                    return;
                },
                0x16 => if (vvvv == 0) {
                    avxSet(ins, .vmovshdup);
                    return;
                },
                0x7e => if (!l and vvvv == 0) {
                    avxSetForm(ins, .vmovq, 0);
                    return;
                },
                0x6f => {
                    avxMove(ins, .vmovdqu_load, vvvv);
                    return;
                },
                0x7f => {
                    avxMove(ins, .vmovdqu_store, vvvv);
                    return;
                },
                0x10 => if (ins.md == 3) {
                    avxSetForm(ins, .vmovss_move, 0);
                    return;
                } else if (vvvv == 0) {
                    avxSet(ins, .vmovss_load);
                    return;
                },
                0x11 => if (ins.md == 3) {
                    avxSetForm(ins, .vmovss_move, 1);
                    return;
                } else if (ins.mem and vvvv == 0) {
                    avxSet(ins, .vmovss_store);
                    return;
                },
                0x2a => {
                    avxSetForm(ins, .vcvtsi2f, 0);
                    return;
                },
                0x2c => {
                    avxSetForm(ins, .vcvtf2si, 2);
                    return;
                },
                0x2d => {
                    avxSetForm(ins, .vcvtf2si, 0);
                    return;
                },
                0x51 => {
                    avxSetForm(ins, .vscalar, 6);
                    return;
                },
                0x52 => {
                    avxSetForm(ins, .vscalar, 8);
                    return;
                },
                0x53 => {
                    avxSetForm(ins, .vscalar, 7);
                    return;
                },
                0x58 => {
                    avxSetForm(ins, .vscalar, 0);
                    return;
                },
                0x59 => {
                    avxSetForm(ins, .vscalar, 2);
                    return;
                },
                0x5a => {
                    avxSetForm(ins, .vcvtff, 0);
                    return;
                },
                0x5b => {
                    avxSetForm(ins, .vcvtpacked, 2);
                    return;
                },
                0x5c => {
                    avxSetForm(ins, .vscalar, 1);
                    return;
                },
                0x5d => {
                    avxSetForm(ins, .vscalar, 4);
                    return;
                },
                0x5e => {
                    avxSetForm(ins, .vscalar, 3);
                    return;
                },
                0x5f => {
                    avxSetForm(ins, .vscalar, 5);
                    return;
                },
                0xc2 => {
                    avxSetForm(ins, .vcmp, 0);
                    ins.imm = try d.immN(1);
                    return;
                },
                0xe6 => if (vvvv == 0) {
                    avxSetForm(ins, .vcvtpacked, 5);
                    return;
                },
                else => {},
            }
        } else if (pp == 3) {
            switch (op) {
                0x10 => if (ins.md == 3) {
                    avxSetForm(ins, .vmovsd_move, 0);
                    return;
                } else if (vvvv == 0) {
                    avxSet(ins, .vmovsd_load);
                    return;
                },
                0x11 => if (ins.md == 3) {
                    avxSetForm(ins, .vmovsd_move, 1);
                    return;
                } else if (ins.mem and vvvv == 0) {
                    avxSet(ins, .vmovsd_store);
                    return;
                },
                0x2a => {
                    avxSetForm(ins, .vcvtsi2f, 1);
                    return;
                },
                0x2c => {
                    avxSetForm(ins, .vcvtf2si, 3);
                    return;
                },
                0x2d => {
                    avxSetForm(ins, .vcvtf2si, 1);
                    return;
                },
                0x51 => {
                    avxSetForm(ins, .vscalar, 6 | 0x10);
                    return;
                },
                0x58 => {
                    avxSetForm(ins, .vscalar, 0 | 0x10);
                    return;
                },
                0x59 => {
                    avxSetForm(ins, .vscalar, 2 | 0x10);
                    return;
                },
                0x5a => {
                    avxSetForm(ins, .vcvtff, 1);
                    return;
                },
                0x5c => {
                    avxSetForm(ins, .vscalar, 1 | 0x10);
                    return;
                },
                0x5d => {
                    avxSetForm(ins, .vscalar, 4 | 0x10);
                    return;
                },
                0x5e => {
                    avxSetForm(ins, .vscalar, 3 | 0x10);
                    return;
                },
                0x5f => {
                    avxSetForm(ins, .vscalar, 5 | 0x10);
                    return;
                },
                0xc2 => {
                    avxSetForm(ins, .vcmp, 1);
                    ins.imm = try d.immN(1);
                    return;
                },
                0xe6 => if (vvvv == 0) {
                    avxSetForm(ins, .vcvtpacked, 6);
                    return;
                },
                0x12 => if (vvvv == 0) {
                    avxSet(ins, .vmovddup);
                    return;
                },
                0x7c => {
                    avxSet(ins, .vhaddps);
                    return;
                },
                0x7d => {
                    avxSet(ins, .vhsubps);
                    return;
                },
                0xd0 => {
                    avxSet(ins, .vaddsubps);
                    return;
                },
                0xf0 => if (vvvv == 0 and ins.mem) {
                    avxSet(ins, .vlddqu);
                    return;
                },
                else => {},
            }
        }
    }
    return common.invalid(d.s, d.raw);
}

inline fn avxMove(ins: *Insn, sub: Avx, vvvv: u4) void {
    // Reserved VEX.vvvv is encoded as 1111 (the logical field is 0).
    if (vvvv != 0) return;
    ins.op = .avx;
    ins.aux = @intFromEnum(sub);
}

inline fn avxNds(ins: *Insn, sub: Avx) void {
    ins.op = .avx;
    ins.aux = @intFromEnum(sub);
}

inline fn avxSet(ins: *Insn, sub: Avx) void {
    ins.op = .avx;
    ins.aux = @intFromEnum(sub);
}

inline fn avxSetForm(ins: *Insn, sub: Avx, form: u8) void {
    ins.op = .avx;
    ins.aux = @intFromEnum(sub);
    ins.form = form;
}

fn aluOp(grp: u3) Op {
    return switch (grp) {
        0 => .add,
        1 => .or_,
        2 => .adc,
        3 => .sbb,
        4 => .and_,
        5 => .sub,
        6 => .xor_,
        else => .cmp,
    };
}

fn shiftOp(grp: u3) Op {
    return switch (grp) {
        0 => .rol,
        1 => .ror,
        2 => .rcl,
        3 => .rcr,
        4 => .shl,
        5 => .shr,
        6 => .shl,
        else => .sar,
    };
}

fn twoByte(d: *Dec) common.DecodeError!void {
    const ins = d.ins;
    const op = try d.byte();
    switch (op) {
        0x05 => ins.op = .syscall,
        0x0b => ins.op = .ud2,
        0x0d, 0x18, 0x19, 0x1f => {
            try d.modrm();
            ins.op = .nop;
        },
        0x01 => {
            // ModRM: XGETBV (D0), RDTSCP (F9) and the like; the rest is
            // privileged or unsupported.
            const b = try d.byte();
            ins.aux = b;
            switch (b) {
                0xd0 => ins.op = .xgetbv,
                0xd1 => ins.op = .xsetbv,
                0xf9 => ins.op = .rdtscp,
                else => return common.invalid(d.s, d.raw),
            }
        },
        0x1e => {
            const b = try d.byte();
            if (ins.pfx.rep == 0xf3 and (b == 0xfa or b == 0xfb)) {
                ins.op = .endbr;
                return;
            }
            // RDSSPD/RDSSPQ (CET): there is no shadow stack, so it reads 0.
            if (ins.pfx.rep == 0xf3 and b & 0xf8 == 0xc8) {
                ins.op = .rdssp;
                ins.rm = @as(u4, @intCast(b & 7)) | (ins.pfx.rexB() << 3);
                ins.opsz = if (ins.pfx.w()) 8 else 4;
                return;
            }
            return common.invalid(d.s, d.raw);
        },
        0x31 => ins.op = .rdtsc,
        0x0e, 0x77 => ins.op = .nop,
        0x40...0x4f => {
            try d.modrm();
            ins.op = .cmovcc;
            ins.cc = @intCast(op & 0xf);
        },
        0x80...0x8f => {
            ins.op = .jcc;
            ins.cc = @intCast(op & 0xf);
            ins.imm = try d.imm32();
        },
        0x90...0x9f => {
            try d.modrm();
            ins.op = .setcc;
            ins.opsz = 1;
            ins.cc = @intCast(op & 0xf);
        },
        0xa0 => {
            ins.op = .push;
            ins.opsz = if (ins.pfx.opsz16) 2 else 8;
            ins.cc = 0xf4;
        },
        0xa1 => {
            ins.op = .pop;
            ins.opsz = if (ins.pfx.opsz16) 2 else 8;
            ins.cc = 0xf4;
        },
        0xa8 => {
            ins.op = .push;
            ins.opsz = if (ins.pfx.opsz16) 2 else 8;
            ins.cc = 0xf5;
        },
        0xa9 => {
            ins.op = .pop;
            ins.opsz = if (ins.pfx.opsz16) 2 else 8;
            ins.cc = 0xf5;
        },
        0xa2 => ins.op = .cpuid,
        0xa3 => {
            try d.modrm();
            ins.op = .bt;
            ins.imm = 0x100; // bit index in ModRM.reg
        },
        0xa4 => {
            try d.modrm();
            ins.op = .shld;
            ins.imm = (try d.immN(1)) & 0x3f;
        },
        0xa5 => {
            try d.modrm();
            ins.op = .shld;
            ins.imm = 0x100;
        },
        0xab => {
            try d.modrm();
            ins.op = .bts;
            ins.imm = 0x100; // bit index in ModRM.reg
        },
        0xac => {
            try d.modrm();
            ins.op = .shrd;
            ins.imm = (try d.immN(1)) & 0x3f;
        },
        0xad => {
            try d.modrm();
            ins.op = .shrd;
            ins.imm = 0x100;
        },
        0xae => {
            // LFENCE/MFENCE/SFENCE are the register forms E8/F0/F8;
            // FXSAVE and friends are not implemented. CLFLUSH (memory,
            // /7) is a no-op here: the decoded-code tracking already sees
            // every store, and there is no cache to flush.
            try d.modrm();
            if (ins.md == 3) {
                ins.op = switch (ins.opx) {
                    5 => .lfence,
                    6 => .mfence,
                    7 => .sfence,
                    else => return common.invalid(d.s, d.raw),
                };
            } else if (ins.opx == 7) {
                ins.op = .nop; // clflush
            } else switch (ins.opx) {
                0 => ins.op = .fxsave,
                1 => ins.op = .fxrstor,
                2 => {
                    ins.op = .sse;
                    ins.sse = .ldmxcsr;
                },
                3 => {
                    ins.op = .sse;
                    ins.sse = .stmxcsr;
                },
                4 => ins.op = .xsave,
                5 => ins.op = .xrstor,
                6 => ins.op = .xsaveopt,
                else => return common.invalid(d.s, d.raw),
            }
        },
        0xaf => {
            try d.modrm();
            ins.op = .imul;
            ins.form = 2;
        },
        0xb0, 0xb1 => {
            try d.modrm();
            ins.op = .cmpxchg;
            ins.opsz = if (op == 0xb0) 1 else ins.opsz;
        },
        0xb3 => {
            try d.modrm();
            ins.op = .btr;
            ins.imm = 0x100; // bit index in ModRM.reg
        },
        0xb6, 0xb7 => {
            try d.modrm();
            ins.op = .movzx;
            ins.src_sz = if (op == 0xb6) 1 else 2;
            ins.opsz = if (ins.pfx.w()) 8 else if (ins.pfx.opsz16) 2 else 4;
        },
        0xba => {
            try d.modrm();
            ins.op = switch (ins.opx) {
                4 => .bt,
                5 => .bts,
                6 => .btr,
                7 => .btc,
                else => .invalid,
            };
            ins.imm = (try d.immN(1)) & 0x3f;
            ins.aux = 1; // immediate bit offset (no address adjustment)
        },
        0xbb => {
            try d.modrm();
            ins.op = .btc;
            ins.imm = 0x100; // bit index in ModRM.reg
        },
        0xbc => {
            try d.modrm();
            ins.op = if (ins.pfx.rep == 0xf3) .tzcnt else .bsf;
        },
        0xbd => {
            try d.modrm();
            ins.op = if (ins.pfx.rep == 0xf3) .lzcnt else .bsr;
        },
        0xb8 => {
            try d.modrm();
            ins.op = if (ins.pfx.rep == 0xf3) .popcnt else .invalid;
        },
        0xbe, 0xbf => {
            try d.modrm();
            ins.op = .movsx;
            ins.src_sz = if (op == 0xbe) 1 else 2;
            ins.opsz = if (ins.pfx.w()) 8 else if (ins.pfx.opsz16) 2 else 4;
        },
        0xc0, 0xc1 => {
            try d.modrm();
            ins.op = .xadd;
            ins.opsz = if (op == 0xc0) 1 else ins.opsz;
        },
        0xc3 => {
            try d.modrm();
            ins.op = .movnti;
        },
        0xc7 => {
            try d.modrm();
            ins.aux = @intCast(ins.opx);
            switch (ins.opx) {
                1 => ins.op = if (ins.pfx.w()) .cmpxchg16b else .cmpxchg8b,
                3 => {
                    if (!ins.mem) return common.invalid(d.s, d.raw);
                    ins.op = .xrstors;
                },
                4 => {
                    if (!ins.mem) return common.invalid(d.s, d.raw);
                    ins.op = .xsavec;
                },
                5 => {
                    if (!ins.mem) return common.invalid(d.s, d.raw);
                    ins.op = .xsaves;
                },
                else => return common.invalid(d.s, d.raw),
            }
        },
        0xc8...0xcf => {
            ins.op = .bswap;
            ins.rm = @as(u4, @intCast(op & 7)) | (ins.pfx.rexB() << 3);
        },
        0x38 => try sseOp38(d),
        0x3a => try sseOp3a(d),
        0x10...0x17, 0x28...0x2f, 0x50...0x76, 0x7c...0x7f, 0xc2, 0xc4...0xc6, 0xd0...0xff => try sseOp(d, op),
        else => {},
    }
}

/// Minimal 0F 38 (SSSE3/SSE4) map: only the ops the x86-64 JIT/workload
/// needs. The 66 prefix is mandatory for these forms.
fn sseOp38(d: *Dec) common.DecodeError!void {
    const ins = d.ins;
    const op = try d.byte();
    // CRC32 is F2 0F 38 F0/F1 (r/m8 or r/m16/32/64), not the 66 map.
    if (ins.pfx.rep == 0xf2 and (op == 0xf0 or op == 0xf1)) {
        ins.op = .crc32;
        ins.opsz = if (ins.pfx.w()) 8 else 4;
        ins.src_sz = if (op == 0xf0) 1 else if (ins.pfx.w()) 8 else if (ins.pfx.opsz16) 2 else 4;
        try d.modrm();
        return;
    }
    // SHA1/SHA256 are NP 0F 38 C8..CD.
    if (op >= 0xc8 and op <= 0xcd and !ins.pfx.opsz16 and ins.pfx.rep == 0) {
        ins.op = .sha;
        ins.aux = switch (op) {
            0xc8 => @intFromEnum(Sha.sha1nexte),
            0xc9 => @intFromEnum(Sha.sha1msg1),
            0xca => @intFromEnum(Sha.sha1msg2),
            0xcb => @intFromEnum(Sha.sha256rnds2),
            0xcc => @intFromEnum(Sha.sha256msg1),
            else => @intFromEnum(Sha.sha256msg2),
        };
        try d.modrm();
        return;
    }
    // ADCX (66) / ADOX (F3) 0F 38 F6.
    if (op == 0xf6 and (ins.pfx.opsz16 or ins.pfx.rep == 0xf3)) {
        if (ins.pfx.opsz16 and ins.pfx.rep != 0) return common.invalid(d.s, d.raw);
        ins.op = .adx;
        ins.form = if (ins.pfx.rep == 0xf3) 1 else 0;
        ins.opsz = if (ins.pfx.w()) 8 else 4;
        try d.modrm();
        return;
    }
    if (!ins.pfx.opsz16) return common.invalid(d.s, d.raw);
    ins.op = .sse;
    ins.opsz = 0;
    try d.modrm();
    switch (op) {
        0x00 => ins.sse = .pshufb,
        0x01 => ins.sse = .phaddw,
        0x02 => ins.sse = .phaddd,
        0x03 => ins.sse = .phaddsw,
        0x04 => ins.sse = .pmaddubsw,
        0x05 => ins.sse = .phsubw,
        0x06 => ins.sse = .phsubd,
        0x07 => ins.sse = .phsubsw,
        0x08 => ins.sse = .psignb,
        0x09 => ins.sse = .psignw,
        0x0a => ins.sse = .psignd,
        0x0b => ins.sse = .pmulhrsw,
        0x10 => ins.sse = .pblendvb,
        0x14 => ins.sse = .blendvps,
        0x15 => ins.sse = .blendvpd,
        0x17 => ins.sse = .ptest,
        0x1c => ins.sse = .pabsb,
        0x1d => ins.sse = .pabsw,
        0x1e => ins.sse = .pabsd,
        0x20 => {
            ins.sse = .pmovsxbw;
            ins.aux = 8;
        },
        0x21 => {
            ins.sse = .pmovsxbd;
            ins.aux = 4;
        },
        0x22 => {
            ins.sse = .pmovsxbq;
            ins.aux = 2;
        },
        0x23 => {
            ins.sse = .pmovsxwd;
            ins.aux = 8;
        },
        0x24 => {
            ins.sse = .pmovsxwq;
            ins.aux = 4;
        },
        0x25 => {
            ins.sse = .pmovsxdq;
            ins.aux = 8;
        },
        0x28 => ins.sse = .pmuldq,
        0x29 => ins.sse = .pcmpeqq,
        0x2a => {
            if (!ins.mem) return common.invalid(d.s, d.raw);
            ins.sse = .movntdqa;
        },
        0x2b => ins.sse = .packusdw,
        0x30 => {
            ins.sse = .pmovzxbw;
            ins.aux = 8;
        },
        0x31 => {
            ins.sse = .pmovzxbd;
            ins.aux = 4;
        },
        0x32 => {
            ins.sse = .pmovzxbq;
            ins.aux = 2;
        },
        0x33 => {
            ins.sse = .pmovzxwd;
            ins.aux = 8;
        },
        0x34 => {
            ins.sse = .pmovzxwq;
            ins.aux = 4;
        },
        0x35 => {
            ins.sse = .pmovzxdq;
            ins.aux = 8;
        },
        0x37 => ins.sse = .pcmpgtq,
        0x38 => ins.sse = .pminsb,
        0x39 => ins.sse = .pminsd,
        0x3a => ins.sse = .pminuw,
        0x3b => ins.sse = .pminud,
        0x3c => ins.sse = .pmaxsb,
        0x3d => ins.sse = .pmaxsd,
        0x3e => ins.sse = .pmaxuw,
        0x3f => ins.sse = .pmaxud,
        0x40 => ins.sse = .pmulld,
        0x41 => ins.sse = .phminposuw,
        0xcf => {
            ins.op = .gfni;
            ins.aux = @intFromEnum(Gfni.gf2p8mulb);
            ins.form = 0;
            return;
        },
        0xdb => ins.sse = .aesimc,
        0xdc => ins.sse = .aesenc,
        0xdd => ins.sse = .aesenclast,
        0xde => ins.sse = .aesdec,
        0xdf => ins.sse = .aesdeclast,
        else => return common.invalid(d.s, d.raw),
    }
}

/// Minimal 0F 3A map: PALIGNR and PBLENDW (immediate forms).
fn sseOp3a(d: *Dec) common.DecodeError!void {
    const ins = d.ins;
    const op = try d.byte();
    // SHA1RNDS4 is NP 0F 3A CC.
    if (op == 0xcc and !ins.pfx.opsz16 and ins.pfx.rep == 0) {
        ins.op = .sha;
        ins.aux = @intFromEnum(Sha.sha1rnds4);
        try d.modrm();
        ins.imm = try d.immN(1);
        return;
    }
    if (!ins.pfx.opsz16) return common.invalid(d.s, d.raw);
    ins.op = .sse;
    ins.opsz = 0;
    try d.modrm();
    switch (op) {
        0x0a => {
            ins.sse = .roundss;
            ins.imm = try d.immN(1);
        },
        0x0b => {
            ins.sse = .roundsd;
            ins.imm = try d.immN(1);
        },
        0x0c => {
            ins.sse = .blendps;
            ins.imm = try d.immN(1);
        },
        0x0d => {
            ins.sse = .blendpd;
            ins.imm = try d.immN(1);
        },
        0x60 => {
            ins.sse = .pcmpestrm;
            ins.imm = try d.immN(1);
        },
        0x61 => {
            ins.sse = .pcmpestri;
            ins.imm = try d.immN(1);
        },
        0x62 => {
            ins.sse = .pcmpistrm;
            ins.imm = try d.immN(1);
        },
        0x63 => {
            ins.sse = .pcmpistri;
            ins.imm = try d.immN(1);
        },
        0x08 => {
            ins.sse = .roundps;
            ins.imm = try d.immN(1);
        },
        0x09 => {
            ins.sse = .roundpd;
            ins.imm = try d.immN(1);
        },
        0x14 => {
            ins.sse = .pextrb;
            ins.imm = try d.immN(1);
        },
        0x15 => {
            ins.sse = .pextrw4;
            ins.imm = try d.immN(1);
        },
        0x16 => {
            ins.sse = .pextrd;
            ins.opsz = if (ins.pfx.w()) 8 else 4;
            ins.imm = try d.immN(1);
        },
        0x17 => {
            ins.sse = .extractps;
            ins.imm = try d.immN(1);
        },
        0x20 => {
            ins.sse = .pinsrb;
            ins.imm = try d.immN(1);
        },
        0x21 => {
            ins.sse = .insertps;
            ins.imm = try d.immN(1);
        },
        0x22 => {
            ins.sse = .pinsrd;
            ins.opsz = if (ins.pfx.w()) 8 else 4;
            ins.imm = try d.immN(1);
        },
        0x40 => {
            ins.sse = .dpps;
            ins.imm = try d.immN(1);
        },
        0x41 => {
            ins.sse = .dppd;
            ins.imm = try d.immN(1);
        },
        0x42 => {
            ins.sse = .mpsadbw;
            ins.imm = try d.immN(1);
        },
        0xce => {
            ins.op = .gfni;
            ins.aux = @intFromEnum(Gfni.gf2p8affineqb);
            ins.form = 0;
            ins.imm = try d.immN(1);
        },
        0xcf => {
            ins.op = .gfni;
            ins.aux = @intFromEnum(Gfni.gf2p8affineinvqb);
            ins.form = 0;
            ins.imm = try d.immN(1);
        },
        0x44 => {
            ins.sse = .pclmulqdq;
            ins.imm = try d.immN(1);
        },
        0xdf => {
            ins.sse = .aeskeygenassist;
            ins.imm = try d.immN(1);
        },
        0x0e => {
            ins.sse = .pblendw;
            ins.imm = try d.immN(1);
        },
        0x0f => {
            ins.sse = .palignr;
            ins.imm = try d.immN(1);
        },
        else => return common.invalid(d.s, d.raw),
    }
}

fn sseOp(d: *Dec, op: u8) common.DecodeError!void {
    const ins = d.ins;
    const p66 = ins.pfx.opsz16;
    const rep = ins.pfx.rep;
    ins.op = .sse;
    ins.opsz = 0;
    try d.modrm();
    switch (op) {
        0x10, 0x11 => {
            if (rep == 0xf3) {
                ins.sse = .movss;
            } else if (rep == 0xf2) {
                ins.sse = .movsd;
            } else if (p66) ins.sse = .movupd else ins.sse = .movups;
        },
        0x12 => ins.sse = if (rep == 0xf3) .movsldup else if (rep == 0xf2) .movddup else .movlps,
        0x13 => {
            ins.sse = .movlps;
            ins.aux = 1;
        },
        0x14 => ins.sse = if (p66) .unpcklpd else .unpcklps,
        0x15 => ins.sse = if (p66) .unpckhpd else .unpckhps,
        0x16 => ins.sse = if (rep == 0xf3) .movshdup else .movhps,
        0x17 => {
            ins.sse = .movhps;
            ins.aux = 1;
        },
        0x28 => ins.sse = if (p66) .movapd else .movaps,
        0x29 => {
            ins.sse = if (p66) .movapd else .movaps;
            ins.aux = 1;
        },
        0x2a => {
            if (rep == 0xf3) {
                ins.sse = .cvtsi2ss;
            } else if (rep == 0xf2) {
                ins.sse = .cvtsi2sd;
            } else return common.invalid(d.s, d.raw);
            ins.opsz = if (ins.pfx.w()) 8 else 4;
        },
        0x2b => {
            ins.sse = if (p66) .movntpd else .movntps;
            ins.aux = 1;
        },
        0x2c => {
            if (rep == 0xf3) {
                ins.sse = .cvttss2si;
            } else if (rep == 0xf2) {
                ins.sse = .cvttsd2si;
            } else return common.invalid(d.s, d.raw);
            ins.opsz = if (ins.pfx.w()) 8 else 4;
        },
        0x2d => {
            if (rep == 0xf3) {
                ins.sse = .cvtss2si;
            } else if (rep == 0xf2) {
                ins.sse = .cvtsd2si;
            } else return common.invalid(d.s, d.raw);
            ins.opsz = if (ins.pfx.w()) 8 else 4;
        },
        0x2e => ins.sse = if (p66) .ucomisd else .ucomiss,
        0x2f => ins.sse = if (p66) .comisd else .comiss,
        0x50 => ins.sse = if (p66) .movmskpd else .movmskps,
        0x51 => ins.sse = if (rep == 0xf3) .sqrtss else if (rep == 0xf2) .sqrtsd else if (p66) .sqrtpd else .sqrtps,
        0x52 => ins.sse = if (rep == 0xf3) .rsqrtss else .rsqrtps,
        0x53 => ins.sse = if (rep == 0xf3) .rcpss else .rcpps,
        0x54 => ins.sse = if (p66) .andpd else .andps,
        0x55 => ins.sse = if (p66) .andnpd else .andnps,
        0x56 => ins.sse = if (p66) .orpd else .orps,
        0x57 => ins.sse = if (p66) .xorpd else .xorps,
        0x58 => ins.sse = if (rep == 0xf3) .addss else if (rep == 0xf2) .addsd else if (p66) .addpd else .addps,
        0x59 => ins.sse = if (rep == 0xf3) .mulss else if (rep == 0xf2) .mulsd else if (p66) .mulpd else .mulps,
        0x5a => ins.sse = if (rep == 0xf3) .cvtss2sd else if (rep == 0xf2) .cvtsd2ss else if (p66) .cvtpd2ps else .cvtps2pd,
        0x5b => ins.sse = if (p66) .cvtps2dq else if (rep == 0xf3) .cvttps2dq else .cvtdq2ps,
        0x5c => ins.sse = if (rep == 0xf3) .subss else if (rep == 0xf2) .subsd else if (p66) .subpd else .subps,
        0x5d => ins.sse = if (rep == 0xf3) .minss else if (rep == 0xf2) .minsd else if (p66) .minpd else .minps,
        0x5e => ins.sse = if (rep == 0xf3) .divss else if (rep == 0xf2) .divsd else if (p66) .divpd else .divps,
        0x5f => ins.sse = if (rep == 0xf3) .maxss else if (rep == 0xf2) .maxsd else if (p66) .maxpd else .maxps,
        0x6e => {
            if (!p66) return common.invalid(d.s, d.raw);
            ins.sse = .movd;
            ins.opsz = if (ins.pfx.w()) 8 else 4;
            ins.aux = 0;
        },
        0x6f => {
            if (p66) {
                ins.sse = .movdqa;
            } else if (rep == 0xf3) {
                ins.sse = .movdqu;
            } else return common.invalid(d.s, d.raw);
        },
        0x7e => {
            if (p66) {
                ins.sse = .movd;
                ins.opsz = if (ins.pfx.w()) 8 else 4;
                ins.aux = 1;
            } else if (rep == 0xf3) {
                ins.sse = .movq;
                ins.aux = 0;
            } else return common.invalid(d.s, d.raw);
        },
        0x7f => {
            if (p66) {
                ins.sse = .movdqa;
            } else if (rep == 0xf3) {
                ins.sse = .movdqu;
            } else return common.invalid(d.s, d.raw);
            ins.aux = 1;
        },
        0x7c => {
            if (rep == 0xf2) {
                ins.sse = .haddps;
            } else if (p66) {
                ins.sse = .haddpd;
            } else return common.invalid(d.s, d.raw);
        },
        0x7d => {
            if (rep == 0xf2) {
                ins.sse = .hsubps;
            } else if (p66) {
                ins.sse = .hsubpd;
            } else return common.invalid(d.s, d.raw);
        },
        0x70 => {
            if (p66) {
                ins.sse = .pshufd;
            } else if (rep == 0xf2) {
                ins.sse = .pshuflw;
            } else if (rep == 0xf3) {
                ins.sse = .pshufhw;
            } else return common.invalid(d.s, d.raw); // MMX pshufw
            ins.imm = try d.immN(1);
        },
        0x60...0x6d, 0x71...0x76 => {
            if (!p66) return common.invalid(d.s, d.raw); // MMX forms
            ins.sse = switch (op) {
                0x60 => .punpcklbw,
                0x61 => .punpcklwd,
                0x62 => .punpckldq,
                0x63 => .packsswb,
                0x64 => .pcmpgtb,
                0x65 => .pcmpgtw,
                0x66 => .pcmpgtd,
                0x67 => .packuswb,
                0x68 => .punpckhbw,
                0x69 => .punpckhwd,
                0x6a => .punpckhdq,
                0x6b => .packssdw,
                0x6c => .punpcklqdq,
                0x6d => .punpckhqdq,
                0x71 => .psrlw,
                0x72 => .psrld,
                0x73 => .psrlq,
                0x74 => .pcmpeqb,
                0x75 => .pcmpeqw,
                0x76 => .pcmpeqd,
                else => unreachable,
            };
            if (op == 0x71 or op == 0x72 or op == 0x73) {
                if (ins.md != 3) return common.invalid(d.s, d.raw);
                ins.sse = switch (ins.opx) {
                    2 => if (op == 0x71) .psrlw else if (op == 0x72) .psrld else .psrlq,
                    3 => if (op == 0x73) .psrldq else return common.invalid(d.s, d.raw),
                    4 => if (op == 0x71) .psraw else .psrad,
                    6 => if (op == 0x71) .psllw else if (op == 0x72) .pslld else .psllq,
                    7 => if (op == 0x73) .pslldq else return common.invalid(d.s, d.raw),
                    else => return common.invalid(d.s, d.raw),
                };
                ins.aux = 2;
                ins.imm = try d.immN(1);
                return;
            }
            if (op == 0x70) ins.imm = try d.immN(1);
        },
        0xc2 => {
            ins.sse = if (rep == 0xf3) .cmpss else if (rep == 0xf2) .cmpsd else if (p66) .cmppd else .cmpps;
            ins.imm = (try d.immN(1)) & 0x7;
        },
        0xc4 => {
            if (!p66) return common.invalid(d.s, d.raw);
            ins.sse = .pinsrw;
            ins.imm = try d.immN(1);
        },
        0xc5 => {
            if (!p66) return common.invalid(d.s, d.raw);
            ins.sse = .pextrw;
            ins.imm = try d.immN(1);
        },
        0xc6 => {
            ins.sse = if (p66) .shufpd else .shufps;
            ins.imm = try d.immN(1);
        },
        0xd0 => ins.sse = if (p66) .addsubpd else .addsubps,
        0xd1 => ins.sse = .psrlw,
        0xd2 => ins.sse = .psrld,
        0xd3 => ins.sse = .psrlq,
        0xd4 => ins.sse = .paddq,
        0xd5 => ins.sse = .pmullw,
        0xd6 => {
            ins.sse = .movq;
            ins.aux = 1;
        },
        0xd7 => ins.sse = .pmovmskb,
        0xd8 => ins.sse = .psubusb,
        0xd9 => ins.sse = .psubusw,
        0xda => ins.sse = .pminub,
        0xdb => ins.sse = .pand,
        0xdc => ins.sse = .paddusb,
        0xdd => ins.sse = .paddusw,
        0xde => ins.sse = .pmaxub,
        0xdf => ins.sse = .pandn,
        0xe0 => ins.sse = .pavgb,
        0xe1 => ins.sse = .psraw,
        0xe2 => ins.sse = .psrad,
        0xe3 => ins.sse = .pavgw,
        0xe4 => ins.sse = .pmulhuw,
        0xe5 => ins.sse = .pmulhw,
        0xe6 => ins.sse = if (rep == 0xf2) .cvtpd2dq else if (rep == 0xf3) .cvtdq2pd else .cvttpd2dq,
        0xe7 => {
            if (!p66) return common.invalid(d.s, d.raw);
            ins.sse = .movntdq;
            ins.aux = 1;
        },
        0xe8 => ins.sse = .psubsb,
        0xe9 => ins.sse = .psubsw,
        0xea => ins.sse = .pminsw,
        0xeb => ins.sse = .por,
        0xec => ins.sse = .paddsb,
        0xed => ins.sse = .paddsw,
        0xee => ins.sse = .pmaxsw,
        0xef => ins.sse = .pxor,
        0xf0 => {
            if (rep != 0xf2) return common.invalid(d.s, d.raw);
            ins.sse = .lddqu;
        },
        0xf1 => ins.sse = .psllw,
        0xf2 => ins.sse = .pslld,
        0xf3 => ins.sse = .psllq,
        0xf4 => ins.sse = .pmuludq,
        0xf5 => ins.sse = .pmaddwd,
        0xf6 => ins.sse = .psadbw,
        0xf7 => {
            if (!p66) return common.invalid(d.s, d.raw);
            ins.sse = .maskmovdqu;
            ins.aux = 1;
        },
        0xf8 => ins.sse = .psubb,
        0xf9 => ins.sse = .psubw,
        0xfa => ins.sse = .psubd,
        0xfb => ins.sse = .psubq,
        0xfc => ins.sse = .paddb,
        0xfd => ins.sse = .paddw,
        0xfe => ins.sse = .paddd,
        else => {},
    }
    if (!p66 and rep == 0 and op >= 0xd0 and op != 0xf0) return common.invalid(d.s, d.raw);
    if (op == 0x10 or op == 0x11) {
        ins.aux = if (op == 0x11) 1 else 0;
    }
}

fn fpuOp(d: *Dec, op: u8) common.DecodeError!void {
    const ins = d.ins;
    ins.op = .fpu;
    try d.modrm();
    const m = ins.md != 3;
    // Operand classes and register-form direction live in ins.aux:
    //   0  ST(0) = ST(0) op ST(i)      (D8/DC register, comparisons)
    //   1  ST(i) = ST(i) op ST(0)      (DC register)
    //   2  the pop forms               (DE C0..)
    //   3  real memory, opsz 4/8/10    (m32fp/m64fp/m80fp ALU)
    //   4  integer memory, opsz 2/4    (FI*)
    //   5  integer memory, opsz 2/4/8  (FILD/FIST/FISTP/FISTTP)
    //   6  2-byte control/status word
    //   7  m80fp (FLD/FSTP)
    //   8  m80 BCD (FBLD/FBSTP)
    //   9  environment/state, opsz 28 or 14
    //  10  FNSTSW AX
    //  11  no operands (FNOP/FNCLEX/FNINIT/FDECSTP/FINCSTP)
    //  12  FXCH ST(i)   13 FFREE ST(i)   14 FLD ST(i)
    //  15  FST ST(i)    16 FSTP ST(i)    17 FUCOM ST(i) 18 FUCOMP ST(i)
    const alu: [8]Fpu = .{ .fadd, .fmul, .fcom, .fcomp, .fsub, .fsubr, .fdiv, .fdivr };
    const ialu: [8]Fpu = .{ .fiadd, .fimul, .fcom, .fcomp, .fisub, .fisubr, .fidiv, .fidivr };
    switch (op) {
        0xd8 => {
            ins.fpu = alu[ins.opx];
            if (m) {
                ins.opsz = 4;
                ins.aux = 3; // m32fp
            } else ins.aux = 0;
        },
        0xd9 => {
            if (m) {
                switch (ins.opx) {
                    0 => {
                        ins.fpu = .fld;
                        ins.opsz = 4;
                        ins.aux = 3;
                    },
                    2 => {
                        ins.fpu = .fst;
                        ins.opsz = 4;
                        ins.aux = 3;
                    },
                    3 => {
                        ins.fpu = .fstp;
                        ins.opsz = 4;
                        ins.aux = 3;
                    },
                    4 => {
                        ins.fpu = .fldenv;
                        ins.opsz = if (ins.pfx.opsz16) 14 else 28;
                        ins.aux = 9;
                    },
                    5 => {
                        ins.fpu = .fldcw;
                        ins.opsz = 2;
                        ins.aux = 6;
                    },
                    6 => {
                        ins.fpu = .fnstenv;
                        ins.opsz = if (ins.pfx.opsz16) 14 else 28;
                        ins.aux = 9;
                    },
                    7 => {
                        ins.fpu = .fnstcw;
                        ins.opsz = 2;
                        ins.aux = 6;
                    },
                    else => return common.invalid(d.s, d.raw),
                }
            } else {
                ins.aux = 0;
                switch (ins.opx) {
                    0 => ins.fpu = .fld, // FLD ST(i)
                    1 => {
                        ins.fpu = .fxch;
                        ins.aux = 12;
                    },
                    2 => if (ins.rm & 7 == 0) {
                        ins.fpu = .fnop;
                        ins.aux = 11;
                    } else return common.invalid(d.s, d.raw),
                    3 => return common.invalid(d.s, d.raw),
                    4 => ins.fpu = switch (ins.rm & 7) {
                        0 => .fchs,
                        1 => .fabs,
                        4 => .ftst,
                        5 => .fxam,
                        else => return common.invalid(d.s, d.raw),
                    },
                    5 => ins.fpu = switch (ins.rm & 7) {
                        0 => .fld1,
                        1 => .fldl2t,
                        2 => .fldl2e,
                        3 => .fldpi,
                        4 => .fldlg2,
                        5 => .fldln2,
                        6 => .fldz,
                        else => return common.invalid(d.s, d.raw),
                    },
                    6 => ins.fpu = switch (ins.rm & 7) {
                        0 => .f2xm1,
                        1 => .fyl2x,
                        2 => .fptan,
                        3 => .fpatan,
                        4 => .fxtract,
                        5 => .fprem1,
                        6 => .fdecstp,
                        7 => .fincstp,
                        else => unreachable,
                    },
                    else => ins.fpu = switch (ins.rm & 7) {
                        0 => .fprem,
                        1 => .fyl2xp1,
                        2 => .fsqrt,
                        3 => .fsincos,
                        4 => .frndint,
                        5 => .fscale,
                        6 => .fsin,
                        7 => .fcos,
                        else => unreachable,
                    },
                }
            }
        },
        0xda => {
            if (m) {
                ins.fpu = ialu[ins.opx];
                ins.opsz = 4;
                ins.aux = 4; // m32int
            } else if (ins.opx < 4) {
                ins.aux = 0;
                ins.fpu = .fcmov;
                ins.cc = switch (ins.opx) {
                    0 => 2, // fcmovb, CF
                    1 => 4, // fcmove, ZF
                    2 => 6, // fcmovbe, CF|ZF
                    else => 8, // fcmovu, PF
                };
            } else if (ins.opx == 5 and ins.rm & 7 == 1) {
                ins.aux = 0;
                ins.fpu = .fucompp;
            } else return common.invalid(d.s, d.raw);
        },
        0xdb => {
            if (m) {
                switch (ins.opx) {
                    0 => {
                        ins.fpu = .fild;
                        ins.opsz = 4;
                        ins.aux = 5;
                    },
                    1 => {
                        ins.fpu = .fisttp;
                        ins.opsz = 4;
                        ins.aux = 5;
                    },
                    2 => {
                        ins.fpu = .fist;
                        ins.opsz = 4;
                        ins.aux = 5;
                    },
                    3 => {
                        ins.fpu = .fistp;
                        ins.opsz = 4;
                        ins.aux = 5;
                    },
                    5 => {
                        ins.fpu = .fld;
                        ins.opsz = 10;
                        ins.aux = 7;
                    },
                    7 => {
                        ins.fpu = .fstp;
                        ins.opsz = 10;
                        ins.aux = 7;
                    },
                    else => return common.invalid(d.s, d.raw),
                }
            } else {
                ins.aux = 0;
                if (ins.opx < 4) {
                    ins.fpu = .fcmov;
                    ins.cc = switch (ins.opx) {
                        0 => 3, // fcmovnb, !CF
                        1 => 5, // fcmovne, !ZF
                        2 => 7, // fcmovnbe, !CF && !ZF
                        else => 9, // fcmovnu, !PF
                    };
                } else if (ins.opx == 4) {
                    ins.aux = 11;
                    ins.fpu = switch (ins.rm & 7) {
                        2 => .fnclex,
                        3 => .fninit,
                        else => return common.invalid(d.s, d.raw),
                    };
                } else if (ins.opx == 5) {
                    ins.fpu = .fucomi;
                } else if (ins.opx == 6) {
                    ins.fpu = .fcomi;
                } else return common.invalid(d.s, d.raw);
            }
        },
        0xdc => {
            ins.fpu = alu[ins.opx];
            if (m) {
                ins.opsz = 8;
                ins.aux = 3; // m64fp
            } else ins.aux = 1;
        },
        0xdd => {
            if (m) {
                switch (ins.opx) {
                    0 => {
                        ins.fpu = .fld;
                        ins.opsz = 8;
                        ins.aux = 3;
                    },
                    1 => {
                        ins.fpu = .fisttp;
                        ins.opsz = 8;
                        ins.aux = 5;
                    },
                    2 => {
                        ins.fpu = .fst;
                        ins.opsz = 8;
                        ins.aux = 3;
                    },
                    3 => {
                        ins.fpu = .fstp;
                        ins.opsz = 8;
                        ins.aux = 3;
                    },
                    4 => {
                        ins.fpu = .frstor;
                        ins.opsz = if (ins.pfx.opsz16) 14 else 28;
                        ins.aux = 9;
                    },
                    6 => {
                        ins.fpu = .fsave;
                        ins.opsz = if (ins.pfx.opsz16) 14 else 28;
                        ins.aux = 9;
                    },
                    7 => {
                        ins.fpu = .fnstsw;
                        ins.opsz = 2;
                        ins.aux = 6;
                    },
                    else => return common.invalid(d.s, d.raw),
                }
            } else {
                ins.aux = 0;
                switch (ins.opx) {
                    0 => {
                        ins.fpu = .ffree;
                        ins.aux = 13;
                    },
                    1 => {
                        ins.fpu = .fxch;
                        ins.aux = 12;
                    },
                    2 => {
                        ins.fpu = .fst;
                        ins.aux = 15;
                    },
                    3 => {
                        ins.fpu = .fstp;
                        ins.aux = 16;
                    },
                    4 => {
                        ins.fpu = .fucom;
                        ins.aux = 17;
                    },
                    5 => {
                        ins.fpu = .fucomp;
                        ins.aux = 18;
                    },
                    else => return common.invalid(d.s, d.raw),
                }
            }
        },
        0xde => {
            if (m) {
                ins.fpu = ialu[ins.opx];
                ins.opsz = 2;
                ins.aux = 4; // m16int
            } else {
                ins.aux = 2;
                if (ins.opx == 3 and ins.rm & 7 == 1) {
                    ins.fpu = .fcompp;
                } else {
                    ins.fpu = switch (ins.opx) {
                        0 => .faddp,
                        1 => .fmulp,
                        4 => .fsubrp,
                        5 => .fsubp,
                        6 => .fdivrp,
                        7 => .fdivp,
                        else => return common.invalid(d.s, d.raw),
                    };
                }
            }
        },
        0xdf => {
            if (m) {
                switch (ins.opx) {
                    0 => {
                        ins.fpu = .fild;
                        ins.opsz = 2;
                        ins.aux = 5;
                    },
                    1 => {
                        ins.fpu = .fisttp;
                        ins.opsz = 2;
                        ins.aux = 5;
                    },
                    2 => {
                        ins.fpu = .fist;
                        ins.opsz = 2;
                        ins.aux = 5;
                    },
                    3 => {
                        ins.fpu = .fistp;
                        ins.opsz = 2;
                        ins.aux = 5;
                    },
                    4 => {
                        ins.fpu = .fbld;
                        ins.opsz = 10;
                        ins.aux = 8;
                    },
                    5 => {
                        ins.fpu = .fild;
                        ins.opsz = 8;
                        ins.aux = 5;
                    },
                    6 => {
                        ins.fpu = .fbstp;
                        ins.opsz = 10;
                        ins.aux = 8;
                    },
                    7 => {
                        ins.fpu = .fistp;
                        ins.opsz = 8;
                        ins.aux = 5;
                    },
                }
            } else {
                ins.aux = 0;
                if (ins.opx == 4 and ins.rm & 7 == 0) {
                    ins.fpu = .fnstsw;
                    ins.aux = 10;
                } else if (ins.opx == 5) {
                    ins.fpu = .fucomip;
                } else if (ins.opx == 6) {
                    ins.fpu = .fcomip;
                } else return common.invalid(d.s, d.raw);
            }
        },
        else => return common.invalid(d.s, d.raw),
    }
}
