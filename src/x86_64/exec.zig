// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! x86-64 instruction semantics: the integer baseline a static Linux
//! userland needs, SSE2 (and the x87 operations long double uses), the
//! system instructions user mode may run (SYSCALL, CPUID, RDTSC), and
//! precise traps. The decoded form is decode.Insn; run.zig advances rip
//! past the instruction before calling `one`, so branches and RIP-relative
//! operands use the next-instruction address.

const std = @import("std");
const common = @import("common.zig");
const decode = @import("decode.zig");
comptime {
    _ = @import("x87rt.zig");
}
const state = @import("state.zig");
const fpu = @import("../cpu/fpu.zig");

const Insn = decode.Insn;
const Op = decode.Op;
const Sse = decode.Sse;
const St = common.St;
const Error = common.Error;
const Exit = common.Exit;
const Regs = common.Regs;

pub inline fn one(s: St, ins: *const Insn) Error!Exit {
    return switch (ins.op) {
        .invalid => common.ill(s, ins.raw),
        .nop, .endbr, .pause, .mfence, .lfence, .sfence => .next,
        .add, .or_, .adc, .sbb, .and_, .sub, .xor_, .cmp => try alu(s, ins),
        .test_ => try testOp(s, ins),
        .mov => try movOp(s, ins),
        .movzx, .movsx, .movsxd => try movx(s, ins),
        .lea => blk: {
            common.regWrite(s.r, ins.reg, ins.opsz, ins.pfx.rex != 0, eaOf(s, ins));
            break :blk .next;
        },
        .xchg => try xchg(s, ins),
        .push => try push(s, ins),
        .pop => try pop(s, ins),
        .inc, .dec => try incDec(s, ins),
        .neg, .not => try negNot(s, ins),
        .mul, .imul, .div, .idiv => try mulDiv(s, ins),
        .shl, .shr, .sar, .rol, .ror, .rcl, .rcr => try shift(s, ins),
        .shld, .shrd => try shldShrd(s, ins),
        .bt, .bts, .btr, .btc => try bitTest(s, ins),
        .bsf, .bsr, .tzcnt, .lzcnt, .popcnt => try bitScan(s, ins),
        .jmp => try jmpOp(s, ins),
        .jcc => {
            if (common.cond(s.r, ins.cc)) return common.jump(s, s.r.rip +% ins.imm);
            return .next;
        },
        .call => try callOp(s, ins),
        .ret => try retOp(s, ins),
        .loopne, .loope, .loop, .jrcxz => try loopOp(s, ins),
        .cmovcc => try cmov(s, ins),
        .setcc => blk: {
            try rmWrite(s, ins, 1, @intFromBool(common.cond(s.r, ins.cc)));
            break :blk .next;
        },
        .movs, .stos, .lods, .scas, .cmps => try stringOp(s, ins),
        .cmpxchg => try cmpxchg(s, ins),
        .xadd => try xadd(s, ins),
        .cmpxchg8b, .cmpxchg16b => try cmpxchgxb(s, ins),
        .cbw => try cbw(s, ins),
        .cwd => try cwd(s, ins),
        .pushf => try pushf(s, ins),
        .popf => try popf(s, ins),
        .sahf => {
            const ah = (s.r.rax >> 8) & 0xff;
            var f = s.r.eflags & ~(state.CF | state.PF | state.AF | state.ZF | state.SF);
            if (ah & 0x01 != 0) f |= state.CF;
            if (ah & 0x04 != 0) f |= state.PF;
            if (ah & 0x10 != 0) f |= state.AF;
            if (ah & 0x40 != 0) f |= state.ZF;
            if (ah & 0x80 != 0) f |= state.SF;
            s.r.eflags = f;
            return .next;
        },
        .lahf => {
            const f = s.r.eflags;
            var ah: u64 = 0x02;
            if (f & state.CF != 0) ah |= 0x01;
            if (f & state.PF != 0) ah |= 0x04;
            if (f & state.AF != 0) ah |= 0x10;
            if (f & state.ZF != 0) ah |= 0x40;
            if (f & state.SF != 0) ah |= 0x80;
            s.r.rax = (s.r.rax & ~@as(u64, 0xff00)) | (ah << 8);
            return .next;
        },
        .leave => {
            s.r.rsp = s.r.rbp;
            const v = try s.m.load(u64, s.r.rsp);
            s.r.rsp +%= 8;
            s.r.rbp = v;
            return .next;
        },
        .enter => try enter(s, ins),
        .int3 => common.breakpoint(s, ins.raw),
        .int_n => common.ill(s, ins.raw),
        .hlt, .ud2 => common.ill(s, ins.raw),
        .syscall => {
            s.r.rcx = s.r.rip;
            s.r.r11 = s.r.eflags | state.FLAGS_RESERVED;
            return common.syscall(s);
        },
        .cpuid => try cpuid(s),
        .rdtsc => try rdtsc(s, false),
        .rdtscp => try rdtsc(s, true),
        .xgetbv => {
            const xcr = s.r.rcx;
            const v: u64 = if (xcr == 0) s.priv().xcr0 else 0;
            s.r.rax = @truncate(v);
            s.r.rdx = v >> 32;
            return .next;
        },
        .xsetbv => {
            // Privileged on hardware; the emulator's privilege model is the
            // simplified user-mode one, so accept it and validate the value.
            if (s.r.rcx != 0) return common.misaligned(s, 0);
            const v = (s.r.rdx << 32) | (s.r.rax & 0xffff_ffff);
            if (v & ~@as(u64, 0xe7) != 0 or v & 1 == 0 or
                (v & 2 != 0 and v & 1 == 0) or
                (v & 4 != 0 and v & 3 != 3) or
                (v & 0xe0 != 0 and v & 4 == 0))
                return common.misaligned(s, 0);
            s.priv().xcr0 = v;
            return .next;
        },
        .clc => {
            s.r.eflags &= ~state.CF;
            return .next;
        },
        .stc => {
            s.r.eflags |= state.CF;
            return .next;
        },
        .cmc => {
            s.r.eflags ^= state.CF;
            return .next;
        },
        .cld => {
            s.r.eflags &= ~state.DF;
            return .next;
        },
        .std => {
            s.r.eflags |= state.DF;
            return .next;
        },
        .cli, .sti => .next, // user mode cannot change IF; the kernel owns it
        .bswap => {
            const sz = ins.opsz;
            const v = common.regRead(s.r, ins.rm, sz, ins.pfx.rex != 0);
            const r = switch (sz) {
                4 => @byteSwap(@as(u32, @truncate(v))),
                8 => @byteSwap(v),
                else => unreachable,
            };
            common.regWrite(s.r, ins.rm, sz, ins.pfx.rex != 0, r);
            return .next;
        },
        .movnti => {
            const v = common.regRead(s.r, ins.reg, ins.opsz, ins.pfx.rex != 0);
            try rmWrite(s, ins, ins.opsz, v);
            return .next;
        },
        .rdssp => {
            // No CET shadow stack: the shadow stack pointer reads 0.
            common.regWrite(s.r, ins.rm, ins.opsz, ins.pfx.rex != 0, 0);
            return .next;
        },
        .xlat => {
            const addr = s.r.rbx +% (s.r.rax & 0xff);
            const b = try s.m.load(u8, addr);
            s.r.rax = (s.r.rax & ~@as(u64, 0xff)) | b;
            return .next;
        },
        .fxsave => try fxsave(s, ins),
        .fxrstor => try fxrstor(s, ins),
        .xsave, .xsaveopt => try xsave(s, ins),
        .xsavec, .xsaves => try xsavec(s, ins),
        .xrstor => try xrstorState(s, ins, false),
        .xrstors => try xrstorState(s, ins, true),
        .bmi => try bmiOp(s, ins),
        .avx => try avxOp(s, ins),
        .evex2 => return evex2Op(s, ins),
        .sha => try shaOp(s, ins),
        .gfni => try gfniOp(s, ins),
        .adx => try adxOp(s, ins),
        .sse => try sseOp(s, ins),
        .fpu => try fpuOp(s, ins),
        .crc32 => try crc32Op(s, ins),
    };
}

// ---- operand helpers -------------------------------------------------------------

/// Effective address of a memory operand. `Insn` is stateless: the base and
/// index registers are read now, and rip is the next instruction (run.zig
/// advances it before exec), so a cached Insn can run at any later time.
pub inline fn eaOf(s: St, ins: *const Insn) u64 {
    var ea: u64 = @bitCast(ins.disp);
    if (ins.rip_rel) {
        ea = s.r.rip +% ea;
    } else {
        if (ins.has_base) ea +%= common.gpr(s.r, ins.base).*;
        if (ins.has_index) ea +%= common.gpr(s.r, ins.index).* << ins.scale;
    }
    if (ins.addr32) ea &= 0xffff_ffff;
    return ea;
}

inline fn rmRead(s: St, ins: *const Insn, sz: u8) Error!u64 {
    if (ins.mem) return common.readMem(s, eaOf(s, ins), sz, ins.pfx.seg);
    return common.regRead(s.r, ins.rm, sz, ins.pfx.rex != 0);
}

inline fn rmWrite(s: St, ins: *const Insn, sz: u8, v: u64) Error!void {
    if (ins.mem) return common.writeMem(s, eaOf(s, ins), sz, ins.pfx.seg, v);
    common.regWrite(s.r, ins.rm, sz, ins.pfx.rex != 0, v);
}

/// A memory read-modify-write: the old value and, when `Cpu.rmwHost`
/// translated the whole access once (a writable page, no decoded code), the
/// host address for the store. A store into a decoded code page has already
/// set cpu.priv.smc. A null `host` means the access crosses a page: it is
/// read and written through the per-access path, which translates both
/// before the first byte.
const RmwMem = struct {
    va: u64,
    host: ?u64,
    old: u64,
};

/// Read the destination of a memory read-modify-write, translating once for
/// the store (write access, which a writable PTE makes readable). A
/// read-only page faults here on the write, before any architectural
/// effect: the fault the instruction takes anyway. Specialized on the width
/// so the caller does one size test.
inline fn rmwMemBegin(s: St, va: u64, comptime T: type) Error!RmwMem {
    if (try s.m.rmwHost(va, @sizeOf(T))) |host|
        return .{ .va = va, .host = host, .old = @as(u64, common.Cpu.hostRead(T, host)) };
    // A page-crossing access: a plain read, then the store below (which
    // translates both pages before it writes a byte).
    return .{ .va = va, .host = null, .old = @as(u64, try s.m.load(T, va)) };
}

inline fn rmwMemEnd(s: St, rm: RmwMem, comptime T: type, v: u64) Error!void {
    if (rm.host) |host| {
        common.Cpu.hostWrite(T, host, @truncate(v));
        return;
    }
    try s.m.store(T, rm.va, @truncate(v));
}

// ---- ALU / test ------------------------------------------------------------------

inline fn alu(s: St, ins: *const Insn) Error!Exit {
    const sz = ins.opsz;
    // A memory destination that is also written: compute the effective
    // address once and translate once for the read and the store.
    if (ins.mem and ins.op != .cmp and (ins.form == 0 or ins.form == 1 or ins.form == 0x10)) {
        const va = eaOf(s, ins) +% common.segBase(s.r, ins.pfx.seg);
        if (sz == 8) return aluMem(s, ins, va, u64);
        if (sz == 4) return aluMem(s, ins, va, u32);
        if (sz == 2) return aluMem(s, ins, va, u16);
        return aluMem(s, ins, va, u8);
    }
    var a: u64 = undefined;
    var b: u64 = undefined;
    var dst_rm = false;
    switch (ins.form) {
        0, 1 => {
            dst_rm = true;
            a = try rmRead(s, ins, sz);
            b = common.regRead(s.r, ins.reg, sz, ins.pfx.rex != 0);
        },
        2, 3 => {
            a = common.regRead(s.r, ins.reg, sz, ins.pfx.rex != 0);
            b = try rmRead(s, ins, sz);
        },
        0x10 => {
            dst_rm = true;
            a = try rmRead(s, ins, sz);
            b = ins.imm;
        },
        0x11 => {
            a = common.regRead(s.r, 0, sz, ins.pfx.rex != 0);
            b = ins.imm;
        },
        else => unreachable,
    }
    const m = common.mask(sz);
    const res: u64 = switch (ins.op) {
        .add, .or_, .adc, .sbb, .and_, .sub, .xor_, .cmp => blk: {
            const carry: u1 = @intCast(@intFromBool(s.r.eflags & state.CF != 0));
            switch (ins.op) {
                .add => {
                    common.flagsAdd(s.r, sz, a, b, 0);
                    break :blk (a +% b) & m;
                },
                .adc => {
                    common.flagsAdd(s.r, sz, a, b, carry);
                    break :blk (a +% b +% carry) & m;
                },
                .sub => {
                    common.flagsSub(s.r, sz, a, b, 0);
                    break :blk (a -% b) & m;
                },
                .sbb => {
                    common.flagsSub(s.r, sz, a, b, carry);
                    break :blk (a -% b -% carry) & m;
                },
                .cmp => {
                    common.flagsSub(s.r, sz, a, b, 0);
                    break :blk (a -% b) & m;
                },
                .or_ => {
                    const r = (a | b) & m;
                    common.flagsLogic(s.r, sz, r);
                    break :blk r;
                },
                .and_ => {
                    const r = (a & b) & m;
                    common.flagsLogic(s.r, sz, r);
                    break :blk r;
                },
                else => {
                    const r = (a ^ b) & m;
                    common.flagsLogic(s.r, sz, r);
                    break :blk r;
                },
            }
        },
        else => unreachable,
    };
    if (ins.op == .cmp) return .next;
    if (dst_rm) try rmWrite(s, ins, sz, res) else common.regWrite(s.r, ins.reg, sz, ins.pfx.rex != 0, res);
    return .next;
}

/// `add/or/... [mem], reg/imm`: the store happens before the flags update,
/// so a faulting store leaves RFLAGS as it was.
fn aluMem(s: St, ins: *const Insn, va: u64, comptime T: type) Error!Exit {
    const sz: u8 = @sizeOf(T);
    const m = common.mask(sz);
    const rm = try rmwMemBegin(s, va, T);
    const a = rm.old;
    const b = if (ins.form == 0x10) ins.imm else common.regRead(s.r, ins.reg, sz, ins.pfx.rex != 0);
    const carry: u1 = @intCast(@intFromBool(s.r.eflags & state.CF != 0));
    const res: u64 = switch (ins.op) {
        .add => (a +% b) & m,
        .adc => (a +% b +% carry) & m,
        .sub => (a -% b) & m,
        .sbb => (a -% b -% carry) & m,
        .or_ => (a | b) & m,
        .and_ => (a & b) & m,
        .xor_ => (a ^ b) & m,
        else => unreachable,
    };
    try rmwMemEnd(s, rm, T, res);
    switch (ins.op) {
        .add => common.flagsAdd(s.r, sz, a, b, 0),
        .adc => common.flagsAdd(s.r, sz, a, b, carry),
        .sub => common.flagsSub(s.r, sz, a, b, 0),
        .sbb => common.flagsSub(s.r, sz, a, b, carry),
        .or_, .and_, .xor_ => common.flagsLogic(s.r, sz, res),
        else => unreachable,
    }
    return .next;
}

fn testOp(s: St, ins: *const Insn) Error!Exit {
    var a: u64 = undefined;
    var b: u64 = undefined;
    if (ins.form == 0x84) {
        a = try rmRead(s, ins, ins.opsz);
        b = common.regRead(s.r, ins.reg, ins.opsz, ins.pfx.rex != 0);
    } else if (ins.form == 0xa8) {
        a = common.regRead(s.r, 0, ins.opsz, ins.pfx.rex != 0);
        b = ins.imm;
    } else {
        // F6/F7 /0: r/m with an immediate (the decoder stores it in imm).
        a = try rmRead(s, ins, ins.opsz);
        b = ins.imm;
    }
    common.flagsLogic(s.r, ins.opsz, a & b);
    return .next;
}

// ---- mov -------------------------------------------------------------------------

fn movOp(s: St, ins: *const Insn) Error!Exit {
    if (ins.cc == 1) { // MOV r/m16, Sreg
        try rmWrite(s, ins, 2, 0);
        return .next;
    }
    if (ins.cc == 2) return .next; // MOV Sreg, r/m16: flat, ignored
    if (ins.cc == 3) { // moffs
        const sz = ins.opsz;
        const va = ins.imm;
        if (ins.form == 0 or ins.form == 1) {
            const v = try common.readMem(s, va, sz, 0);
            common.regWrite(s.r, 0, sz, ins.pfx.rex != 0, v);
        } else {
            const v = common.regRead(s.r, 0, sz, ins.pfx.rex != 0);
            try common.writeMem(s, va, sz, 0, v);
        }
        return .next;
    }
    switch (ins.form) {
        0, 1 => { // r/m <- reg
            const v = common.regRead(s.r, ins.reg, ins.opsz, ins.pfx.rex != 0);
            try rmWrite(s, ins, ins.opsz, v);
        },
        2, 3 => { // reg <- r/m
            const v = try rmRead(s, ins, ins.opsz);
            common.regWrite(s.r, ins.reg, ins.opsz, ins.pfx.rex != 0, v);
        },
        0xb0, 0xb8 => { // reg <- imm
            common.regWrite(s.r, ins.rm, ins.opsz, ins.pfx.rex != 0, ins.imm);
        },
        0xc6 => { // r/m <- imm
            try rmWrite(s, ins, ins.opsz, ins.imm);
        },
        else => unreachable,
    }
    return .next;
}

fn movx(s: St, ins: *const Insn) Error!Exit {
    const src_sz: u8 = if (ins.op == .movsxd) 4 else ins.src_sz;
    const v = if (ins.mem) try common.readMem(s, eaOf(s, ins), src_sz, ins.pfx.seg) else common.regRead(s.r, ins.rm, src_sz, ins.pfx.rex != 0);
    const r: u64 = switch (ins.op) {
        .movzx => v,
        .movsx, .movsxd => common.sextR(v, src_sz * 8),
        else => unreachable,
    };
    common.regWrite(s.r, ins.reg, ins.opsz, ins.pfx.rex != 0, r);
    return .next;
}

fn xchg(s: St, ins: *const Insn) Error!Exit {
    const sz = ins.opsz;
    if (ins.form == 0x90) {
        const a = common.regRead(s.r, 0, sz, ins.pfx.rex != 0);
        const b = common.regRead(s.r, ins.rm, sz, ins.pfx.rex != 0);
        common.regWrite(s.r, 0, sz, ins.pfx.rex != 0, b);
        common.regWrite(s.r, ins.rm, sz, ins.pfx.rex != 0, a);
        return .next;
    }
    const a = try rmRead(s, ins, sz);
    const b = common.regRead(s.r, ins.reg, sz, ins.pfx.rex != 0);
    try rmWrite(s, ins, sz, b); // a faulting store leaves the register as it was
    common.regWrite(s.r, ins.reg, sz, ins.pfx.rex != 0, a);
    return .next;
}

// ---- stack -----------------------------------------------------------------------

fn pushValue(s: St, sz: u8, v: u64) Error!void {
    // Store first: a faulting push must leave rsp as it was.
    const sp = s.r.rsp -% sz;
    try common.writeMem(s, sp, sz, 0, v);
    s.r.rsp = sp;
}

fn popValue(s: St, sz: u8) Error!u64 {
    const v = try common.readMem(s, s.r.rsp, sz, 0);
    s.r.rsp +%= sz;
    return v;
}

fn push(s: St, ins: *const Insn) Error!Exit {
    const sz: u8 = if (ins.opsz == 2) 2 else 8;
    const v: u64 = switch (ins.cc) {
        0xf4, 0xf5 => 0,
        else => switch (ins.form) {
            0x50 => common.regRead(s.r, ins.rm, sz, ins.pfx.rex != 0),
            0x68 => ins.imm,
            0xff => try rmRead(s, ins, sz),
            else => 0,
        },
    };
    try pushValue(s, sz, v & common.mask(sz));
    return .next;
}

fn pop(s: St, ins: *const Insn) Error!Exit {
    const sz = if (ins.opsz == 2) @as(u8, 2) else 8;
    if (ins.cc == 0xf4 or ins.cc == 0xf5) { // pop fs/gs: selectors ignored
        _ = try popValue(s, sz);
        return .next;
    }
    // A faulting store to the destination must leave rsp and the
    // destination unchanged: read first, write, then commit rsp.
    const sp = s.r.rsp;
    const v = try common.readMem(s, sp, sz, 0);
    if (ins.has_modrm and ins.mem) {
        // Intel SDM: when rSP is the base of a POP's memory destination,
        // the effective address is computed after rSP is incremented.
        // SpiderMonkey's JIT saves the return address with `push [rsp];
        // mov [rsp+8], 1` and restores it with `pop [rsp]` after
        // `mov rsp, rbp; pop rbp`.
        var ea = eaOf(s, ins);
        if (ins.has_base and ins.base == 4) ea +%= sz;
        if (ins.addr32) ea &= 0xffff_ffff;
        try common.writeMem(s, ea, sz, ins.pfx.seg, v);
    } else {
        common.regWrite(s.r, ins.rm, sz, ins.pfx.rex != 0, v);
        // POP rSP: the loaded value is the new stack pointer, not rSP + size.
        if (ins.rm == 4) return .next;
    }
    s.r.rsp = sp +% sz;
    return .next;
}

// ---- inc/dec/neg/not -------------------------------------------------------------

fn incDec(s: St, ins: *const Insn) Error!Exit {
    const sz = ins.opsz;
    const a = try rmRead(s, ins, sz);
    common.flagsIncDec(s.r, sz, a, ins.op == .dec);
    try rmWrite(s, ins, sz, (if (ins.op == .dec) a -% 1 else a +% 1) & common.mask(sz));
    return .next;
}

fn negNot(s: St, ins: *const Insn) Error!Exit {
    const sz = ins.opsz;
    const a = try rmRead(s, ins, sz);
    if (ins.op == .not) {
        try rmWrite(s, ins, sz, ~a & common.mask(sz));
        return .next;
    }
    // NEG: 0 - a; CF = a != 0, OF/AF/SF/ZF/PF as SUB.
    common.flagsSub(s.r, sz, 0, a, 0);
    try rmWrite(s, ins, sz, (0 -% a) & common.mask(sz));
    return .next;
}

// ---- multiply / divide -----------------------------------------------------------

fn mulDiv(s: St, ins: *const Insn) Error!Exit {
    switch (ins.form) {
        2 => return imulTwo(s, ins),
        3 => return imulThree(s, ins),
        else => {},
    }
    const sz = ins.opsz;
    const bits: u8 = sz * 8;
    const m = common.mask(sz);
    const src = try rmRead(s, ins, sz);
    switch (ins.op) {
        .mul => {
            const a = common.regRead(s.r, 0, sz, ins.pfx.rex != 0);
            const p = mulU64(a & m, src & m);
            if (sz == 1) {
                s.r.rax = (s.r.rax & ~@as(u64, 0xffff)) | (p.lo & 0xffff);
            } else {
                common.regWrite(s.r, 0, sz, ins.pfx.rex != 0, p.lo);
                common.regWrite(s.r, 2, sz, ins.pfx.rex != 0, p.hi);
            }
            const overflow = if (sz == 8) p.hi != 0 else (p.lo >> @intCast(bits)) != 0;
            s.r.eflags = (s.r.eflags & ~(state.CF | state.OF)) | (if (overflow) state.CF | state.OF else 0);
        },
        .imul => {
            const a: i64 = @bitCast(common.sextR(common.regRead(s.r, 0, sz, ins.pfx.rex != 0), bits));
            const b: i64 = @bitCast(common.sextR(src, bits));
            const p = mulI64(a, b);
            if (sz == 1) {
                s.r.rax = (s.r.rax & ~@as(u64, 0xffff)) | (p.lo & 0xffff);
            } else {
                common.regWrite(s.r, 0, sz, ins.pfx.rex != 0, p.lo);
                common.regWrite(s.r, 2, sz, ins.pfx.rex != 0, p.hi);
            }
            const overflow = mulOverflowsI(p, bits);
            s.r.eflags = (s.r.eflags & ~(state.CF | state.OF)) | (if (overflow) state.CF | state.OF else 0);
        },
        .div, .idiv => {
            if (src == 0) return common.divideError(s, ins.raw);
            const a = common.regRead(s.r, 0, sz, ins.pfx.rex != 0);
            const d = common.regRead(s.r, 2, sz, ins.pfx.rex != 0);
            if (sz == 1 and ins.op == .div) {
                // 8-bit DIV/IDIV divide AX, not DX:AX: quotient in AL,
                // remainder in AH (the 16/32-bit forms use DX:AX/EDX:EAX).
                const dividend: u16 = @truncate(s.r.rax);
                const divisor: u16 = @intCast(src & 0xff);
                const q = dividend / divisor;
                const r = dividend % divisor;
                if (q > 0xff) return common.divideError(s, ins.raw);
                s.r.rax = (s.r.rax & ~@as(u64, 0xffff)) | (@as(u64, r) << 8) | q;
            } else if (sz == 1) {
                const dividend: i16 = @bitCast(@as(u16, @truncate(s.r.rax)));
                const divisor: i16 = @bitCast(@as(u16, @truncate(common.sextR(src, 8))));
                const q = @divTrunc(dividend, divisor);
                const r = @rem(dividend, divisor);
                if (q < -128 or q > 127) return common.divideError(s, ins.raw);
                s.r.rax = (s.r.rax & ~@as(u64, 0xffff)) |
                    (@as(u64, @as(u8, @bitCast(@as(i8, @truncate(r))))) << 8) |
                    @as(u8, @bitCast(@as(i8, @truncate(q))));
            } else if (sz == 2 or sz == 4) {
                if (ins.op == .div) {
                    const dividend: u64 = ((d & m) << @intCast(bits)) | (a & m);
                    const divisor: u64 = src & m;
                    const q = dividend / divisor;
                    const r = dividend % divisor;
                    if (q > m) return common.ill(s, ins.raw);
                    common.regWrite(s.r, 0, sz, ins.pfx.rex != 0, q);
                    common.regWrite(s.r, 2, sz, ins.pfx.rex != 0, r);
                } else {
                    // The 2*sz-bit dividend fits in i64 for sz 2 and 4.
                    const hi: i64 = @bitCast(common.sextR(d & m, bits));
                    const lo: i64 = @bitCast(common.sextR(a & m, bits));
                    const wide: i64 = (hi << @intCast(bits)) | (lo & @as(i64, @bitCast(m)));
                    const divisor: i64 = @bitCast(common.sextR(src, bits));
                    const q = @divTrunc(wide, divisor);
                    const r = @rem(wide, divisor);
                    const qm: i64 = (@as(i64, 1) << @intCast(bits - 1)) - 1;
                    if (q > qm or q < -qm - 1) return common.ill(s, ins.raw);
                    common.regWrite(s.r, 0, sz, ins.pfx.rex != 0, @bitCast(q));
                    common.regWrite(s.r, 2, sz, ins.pfx.rex != 0, @bitCast(r));
                }
            } else {
                // 64-bit: a 128-bit dividend over a 64-bit divisor.
                if (ins.op == .div) {
                    if (d >= src) return common.ill(s, ins.raw);
                    const qr = udiv128(d, a, src);
                    common.regWrite(s.r, 0, sz, ins.pfx.rex != 0, qr.q);
                    common.regWrite(s.r, 2, sz, ins.pfx.rex != 0, qr.r);
                } else {
                    const neg_a = d >> 63 != 0;
                    const neg_b = @as(i64, @bitCast(src)) < 0;
                    const dneg: u64 = if (neg_b) 0 -% src else src;
                    var hi = d;
                    var lo = a;
                    if (neg_a) {
                        lo = ~lo +% 1;
                        hi = ~hi +% @intFromBool(lo == 0);
                    }
                    if (hi >= dneg) return common.ill(s, ins.raw);
                    const u = udiv128(hi, lo, dneg);
                    const q: u64 = if (neg_a != neg_b) 0 -% u.q else u.q;
                    const r: u64 = if (neg_a) 0 -% u.r else u.r;
                    if (neg_a != neg_b and q == (@as(u64, 1) << 63) and dneg == 1 and false) return common.ill(s, ins.raw);
                    common.regWrite(s.r, 0, sz, ins.pfx.rex != 0, q);
                    common.regWrite(s.r, 2, sz, ins.pfx.rex != 0, r);
                }
            }
        },
        else => unreachable,
    }
    return .next;
}

/// Unsigned 128-by-64 division (hi < d), shift and subtract: no
/// compiler-rt __udivti3 in the wasm object.
fn udiv128(hi: u64, lo: u64, d: u64) struct { q: u64, r: u64 } {
    var rem = hi;
    var q: u64 = 0;
    var i: u8 = 64;
    while (i > 0) {
        i -= 1;
        const top = rem >> 63;
        rem = (rem << 1) | ((lo >> @intCast(i)) & 1);
        q <<= 1;
        if (top != 0 or rem >= d) {
            rem -%= d;
            q |= 1;
        }
    }
    return .{ .q = q, .r = rem };
}

fn imulThree(s: St, ins: *const Insn) Error!Exit {
    const sz = ins.opsz;
    const bits: u8 = sz * 8;
    const a: i64 = @bitCast(common.sextR(try rmRead(s, ins, sz), bits));
    const b: i64 = @bitCast(common.sextR(ins.imm, bits));
    const p = mulI64(a, b);
    common.regWrite(s.r, ins.reg, sz, ins.pfx.rex != 0, p.lo);
    const overflow = mulOverflowsI(p, bits);
    s.r.eflags = (s.r.eflags & ~(state.CF | state.OF)) | (if (overflow) state.CF | state.OF else 0);
    return .next;
}

fn imulTwo(s: St, ins: *const Insn) Error!Exit {
    const sz = ins.opsz;
    const bits: u8 = sz * 8;
    const x: i64 = @bitCast(common.sextR(common.regRead(s.r, ins.reg, sz, ins.pfx.rex != 0), bits));
    const y: i64 = @bitCast(common.sextR(try rmRead(s, ins, sz), bits));
    const p = mulI64(x, y);
    common.regWrite(s.r, ins.reg, sz, ins.pfx.rex != 0, p.lo);
    const overflow = mulOverflowsI(p, bits);
    s.r.eflags = (s.r.eflags & ~(state.CF | state.OF)) | (if (overflow) state.CF | state.OF else 0);
    return .next;
}

const MulWide = struct { lo: u64, hi: u64 };

/// 64x64 -> 128 unsigned product from 32-bit halves (no __multi3).
fn mulU64(a: u64, b: u64) MulWide {
    const a0: u64 = a & 0xffff_ffff;
    const a1: u64 = a >> 32;
    const b0: u64 = b & 0xffff_ffff;
    const b1: u64 = b >> 32;
    const p00 = a0 * b0;
    const p01 = a0 * b1;
    const p10 = a1 * b0;
    const p11 = a1 * b1;
    const mid = (p00 >> 32) + (p01 & 0xffff_ffff) + (p10 & 0xffff_ffff);
    return .{ .lo = (p00 & 0xffff_ffff) | (mid << 32), .hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32) };
}

fn mulI64(a: i64, b: i64) MulWide {
    const neg = (a < 0) != (b < 0);
    const ua: u64 = if (a < 0) 0 -% @as(u64, @bitCast(a)) else @as(u64, @bitCast(a));
    const ub: u64 = if (b < 0) 0 -% @as(u64, @bitCast(b)) else @as(u64, @bitCast(b));
    var p = mulU64(ua, ub);
    if (neg) {
        p.lo = ~p.lo +% 1;
        p.hi = ~p.hi +% @intFromBool(p.lo == 0);
    }
    return p;
}

fn mulOverflowsI(p: MulWide, bits: u8) bool {
    if (bits == 64) {
        const sign = p.lo >> 63;
        return p.hi != (if (sign != 0) std.math.maxInt(u64) else @as(u64, 0));
    }
    return common.sextR(p.lo, bits) != p.lo;
}

// ---- shifts ----------------------------------------------------------------------

fn shift(s: St, ins: *const Insn) Error!Exit {
    const sz = ins.opsz;
    const bits: u8 = sz * 8;
    const m = common.mask(sz);
    const raw: u64 = if (ins.form == 1) common.regRead(s.r, 1, 1, false) & 0xff else ins.imm & 0xff;
    const count: u8 = if (ins.op == .rcl or ins.op == .rcr)
        @intCast(raw % (@as(u64, bits) + 1))
    else
        @intCast(raw & @as(u64, if (bits == 64) 63 else 31));
    const v = try rmRead(s, ins, sz);
    if (count == 0) return .next;
    const cf_in: u1 = @intCast(@intFromBool(s.r.eflags & state.CF != 0));
    var cf: u1 = cf_in;
    var of: bool = false;
    const res: u64 = switch (ins.op) {
        .shl => blk: {
            if (count >= bits) {
                cf = 0;
                break :blk 0;
            }
            const r = ((v & m) << @intCast(count)) & m;
            cf = @intCast(((v & m) >> @intCast(bits - count)) & 1);
            if (count == 1) of = ((r & common.signbit(sz)) != 0) != (cf != 0);
            break :blk r;
        },
        .shr => blk: {
            if (count >= bits) {
                cf = 0;
                break :blk 0;
            }
            cf = @intCast(((v & m) >> @intCast(count - 1)) & 1);
            const r = (v & m) >> @intCast(count);
            if (count == 1) of = (v & common.signbit(sz)) != 0;
            break :blk r;
        },
        .sar => blk: {
            const sv: i64 = @bitCast(common.sextR(v & m, bits));
            const shifted = sv >> @intCast(@min(count, bits - 1));
            cf = @intCast((@as(u64, @bitCast(sv)) >> @intCast(count - 1)) & 1);
            if (count == 1) of = false;
            break :blk @as(u64, @bitCast(shifted)) & m;
        },
        .rol => blk: {
            const c: u8 = @intCast(count % bits);
            const r = ((v & m) << @intCast(c) | (v & m) >> @intCast(bits - c)) & m;
            cf = @intCast((r & 1));
            if (count == 1) of = ((r & common.signbit(sz)) != 0) != (cf != 0);
            break :blk r;
        },
        .ror => blk: {
            const c: u8 = @intCast(count % bits);
            const r = ((v & m) >> @intCast(c) | (v & m) << @intCast(bits - c)) & m;
            cf = @intCast((r & common.signbit(sz)) >> @intCast(bits - 1));
            if (count == 1) of = ((r & common.signbit(sz)) != 0) != (((r << 1) & common.signbit(sz)) != 0);
            break :blk r;
        },
        .rcl => blk: {
            var val: u64 = v & m;
            var carry: u1 = cf_in;
            var i: u8 = 0;
            while (i < count) : (i += 1) {
                const msb: u1 = @intCast((val >> @intCast(bits - 1)) & 1);
                val = ((val << 1) | carry) & m;
                carry = msb;
            }
            cf = carry;
            break :blk val;
        },
        .rcr => blk: {
            var val: u64 = v & m;
            var carry: u1 = cf_in;
            var i: u8 = 0;
            while (i < count) : (i += 1) {
                const lsb: u1 = @intCast(val & 1);
                val = (val >> 1) | (@as(u64, carry) << @intCast(bits - 1));
                carry = lsb;
            }
            cf = carry;
            break :blk val;
        },
        else => unreachable,
    };
    // CF/OF, then SZP from the result.
    s.r.eflags &= ~(state.CF | state.OF | state.SF | state.ZF | state.PF | state.AF);
    if (cf != 0) s.r.eflags |= state.CF;
    if (of) s.r.eflags |= state.OF;
    if (res == 0) s.r.eflags |= state.ZF;
    if (res & common.signbit(sz) != 0) s.r.eflags |= state.SF;
    if (@popCount(@as(u8, @truncate(res))) & 1 == 0) s.r.eflags |= state.PF;
    try rmWrite(s, ins, sz, res);
    return .next;
}

fn shldShrd(s: St, ins: *const Insn) Error!Exit {
    const sz = ins.opsz;
    const bits: u8 = sz * 8;
    const m = common.mask(sz);
    const raw: u64 = if (ins.imm == 0x100) common.regRead(s.r, 1, 1, false) & 0xff else ins.imm;
    const count: u8 = @intCast(raw & @as(u64, if (bits == 64) 63 else 31));
    if (count == 0) return .next;
    const dst = try rmRead(s, ins, sz);
    const src = common.regRead(s.r, ins.reg, sz, ins.pfx.rex != 0);
    var res: u64 = undefined;
    var cf: u1 = 0;
    var of: bool = false;
    if (ins.op == .shld) {
        cf = @intCast((dst >> @intCast(bits - count)) & 1);
        res = ((dst << @intCast(count)) | (src >> @intCast(bits - count))) & m;
        if (count == 1) of = ((res & common.signbit(sz)) != 0) != (cf != 0);
    } else {
        cf = @intCast((dst >> @intCast(count - 1)) & 1);
        res = ((dst >> @intCast(count)) | (src << @intCast(bits - count))) & m;
        if (count == 1) of = (dst & common.signbit(sz)) != 0;
    }
    s.r.eflags &= ~(state.CF | state.OF | state.SF | state.ZF | state.PF | state.AF);
    if (cf != 0) s.r.eflags |= state.CF;
    if (of) s.r.eflags |= state.OF;
    if (res == 0) s.r.eflags |= state.ZF;
    if (res & common.signbit(sz) != 0) s.r.eflags |= state.SF;
    if (@popCount(@as(u8, @truncate(res))) & 1 == 0) s.r.eflags |= state.PF;
    try rmWrite(s, ins, sz, res);
    return .next;
}

// ---- bit tests and scans ---------------------------------------------------------

fn bitTest(s: St, ins: *const Insn) Error!Exit {
    const sz = ins.opsz;
    const bits: u8 = sz * 8;
    // 0x100 marks the register forms, whose bit index is ModRM.reg (the
    // same sentinel shld/shrd use for CL).
    const idx: u64 = if (ins.imm == 0x100)
        common.regRead(s.r, ins.reg, sz, ins.pfx.rex != 0)
    else
        ins.imm;
    var addr = eaOf(s, ins);
    var width: u8 = sz;
    var v: u64 = undefined;
    var bit: u6 = undefined;
    if (ins.mem) {
        if (ins.aux == 1) {
            // An immediate offset is taken modulo the operand width; the
            // address does not move.
            v = try common.readMem(s, eaOf(s, ins), sz, ins.pfx.seg);
            bit = @intCast(idx % bits);
        } else {
            // A register offset is signed and moves the bit base by bytes.
            const signed: i64 = @bitCast(idx);
            addr +%= @bitCast(@as(i64, @divFloor(signed, 8)));
            bit = @intCast(@mod(signed, 8));
            width = 1;
            v = try common.readMem(s, addr, 1, ins.pfx.seg);
        }
    } else {
        v = try rmRead(s, ins, sz);
        bit = @intCast(idx % bits);
    }
    const on = (v >> bit) & 1 != 0;
    s.r.eflags = (s.r.eflags & ~state.CF) | (if (on) state.CF else 0);
    if (ins.op != .bt) {
        const nv = switch (ins.op) {
            .bts => v | (@as(u64, 1) << bit),
            .btr => v & ~(@as(u64, 1) << bit),
            else => v ^ (@as(u64, 1) << bit),
        };
        if (ins.mem) {
            try common.writeMem(s, addr, width, ins.pfx.seg, nv);
        } else {
            common.regWrite(s.r, ins.rm, sz, ins.pfx.rex != 0, nv & common.mask(sz));
        }
    }
    return .next;
}

fn bitScan(s: St, ins: *const Insn) Error!Exit {
    const sz = ins.opsz;
    const v = try rmRead(s, ins, sz);
    switch (ins.op) {
        .bsf, .bsr => {
            if (v == 0) {
                s.r.eflags |= state.ZF;
                return .next;
            }
            s.r.eflags &= ~state.ZF;
            const r: u64 = if (ins.op == .bsf) @ctz(v) else 63 - @clz(v);
            common.regWrite(s.r, ins.reg, sz, ins.pfx.rex != 0, r);
        },
        .tzcnt, .lzcnt => {
            const width: u64 = sz * 8;
            const r: u64 = if (v == 0) width else if (ins.op == .tzcnt) @ctz(v) else width - 1 - @clz(v);
            common.regWrite(s.r, ins.reg, sz, ins.pfx.rex != 0, r);
            s.r.eflags = (s.r.eflags & ~(state.CF | state.ZF)) | (if (v == 0) state.CF else 0) | (if (r == 0) state.ZF else 0);
        },
        .popcnt => {
            const r: u64 = @popCount(v);
            common.regWrite(s.r, ins.reg, sz, ins.pfx.rex != 0, r);
            s.r.eflags = (s.r.eflags & ~(state.CF | state.ZF)) | (if (r == 0) state.ZF else 0);
        },
        else => unreachable,
    }
    return .next;
}

// ---- control flow ----------------------------------------------------------------

fn jmpOp(s: St, ins: *const Insn) Error!Exit {
    if (ins.has_modrm) {
        const t = try rmRead(s, ins, 8);
        return common.jump(s, t);
    }
    return common.jump(s, s.r.rip +% ins.imm);
}

fn callOp(s: St, ins: *const Insn) Error!Exit {
    var target: u64 = undefined;
    if (ins.has_modrm) {
        target = try rmRead(s, ins, 8);
    } else {
        target = s.r.rip +% ins.imm;
    }
    try pushValue(s, 8, s.r.rip);
    return common.jump(s, target);
}

fn retOp(s: St, ins: *const Insn) Error!Exit {
    const target = try popValue(s, 8);
    if (ins.imm != 0) s.r.rsp +%= ins.imm;
    return common.jump(s, target);
}

fn loopOp(s: St, ins: *const Insn) Error!Exit {
    const addr32 = ins.pfx.addr32;
    const sz: u8 = if (addr32) 4 else 8;
    const c = common.regRead(s.r, 1, sz, false);
    if (ins.op == .jrcxz) {
        if (c == 0) return common.jump(s, s.r.rip +% ins.imm);
        return .next;
    }
    const n = (c -% 1) & common.mask(sz);
    common.regWrite(s.r, 1, sz, false, n);
    const taken = switch (ins.op) {
        .loop => n != 0,
        .loope => n != 0 and s.r.eflags & state.ZF != 0,
        .loopne => n != 0 and s.r.eflags & state.ZF == 0,
        else => false,
    };
    if (taken) return common.jump(s, s.r.rip +% ins.imm);
    return .next;
}

fn cmov(s: St, ins: *const Insn) Error!Exit {
    const v = try rmRead(s, ins, ins.opsz);
    if (common.cond(s.r, ins.cc)) common.regWrite(s.r, ins.reg, ins.opsz, ins.pfx.rex != 0, v);
    return .next;
}

// ---- string instructions ---------------------------------------------------------

fn stringOp(s: St, ins: *const Insn) Error!Exit {
    const sz = ins.opsz;
    const addr32 = ins.pfx.addr32;
    // The subtraction has to be 64-bit: `0 -% sz` with sz: u8 would wrap
    // in 8 bits and make the backward step 0xff instead of -1.
    const step: u64 = if (s.r.eflags & state.DF != 0) 0 -% @as(u64, sz) else sz;
    const rep = ins.pfx.rep;
    const have_rep = (ins.op == .movs and rep == 0xf3) or (ins.op == .stos and rep == 0xf3) or
        (ins.op == .lods and rep == 0xf3) or (ins.op == .scas and rep != 0) or (ins.op == .cmps and rep != 0);
    const count: u64 = if (have_rep) common.regRead(s.r, 1, if (addr32) 4 else 8, false) else 1;
    if (have_rep and count == 0) return .next;
    // REP MOVS/STOS: move/memset up to a page per step while the range stays
    // inside mapped pages (and, for MOVS, without a destination that would
    // overwrite bytes the same step has not read yet). These batches cannot
    // fault, so they keep their progress in locals; the per-element
    // fallback below commits it first and keeps the exact fault semantics.
    if (have_rep) {
        const width: u8 = if (addr32) 4 else 8;
        if (ins.op == .movs) {
            switch (ins.opsz) {
                1 => try repMovs(1, s, ins, count, width),
                2 => try repMovs(2, s, ins, count, width),
                4 => try repMovs(4, s, ins, count, width),
                else => try repMovs(8, s, ins, count, width),
            }
            return .next;
        }
        if (ins.op == .stos) {
            switch (ins.opsz) {
                1 => try repStos(1, s, ins, count, width),
                2 => try repStos(2, s, ins, count, width),
                4 => try repStos(4, s, ins, count, width),
                else => try repStos(8, s, ins, count, width),
            }
            return .next;
        }
    }
    var i: u64 = 0;
    while (i < count) : (i += 1) {
        const si = common.regRead(s.r, 6, if (addr32) 4 else 8, false);
        const di = common.regRead(s.r, 7, if (addr32) 4 else 8, false);
        switch (ins.op) {
            .movs => {
                const v = try common.readMem(s, si, sz, ins.pfx.seg);
                try common.writeMem(s, di, sz, 0, v);
            },
            .stos => {
                const v = common.regRead(s.r, 0, sz, ins.pfx.rex != 0);
                try common.writeMem(s, di, sz, 0, v);
            },
            .lods => {
                const v = try common.readMem(s, si, sz, ins.pfx.seg);
                common.regWrite(s.r, 0, sz, ins.pfx.rex != 0, v);
            },
            .scas => {
                const a = common.regRead(s.r, 0, sz, ins.pfx.rex != 0);
                const v = try common.readMem(s, di, sz, 0);
                common.flagsSub(s.r, sz, a, v, 0);
            },
            .cmps => {
                const a = try common.readMem(s, si, sz, ins.pfx.seg);
                const b = try common.readMem(s, di, sz, 0);
                common.flagsSub(s.r, sz, a, b, 0);
            },
            else => unreachable,
        }
        if (ins.op == .movs or ins.op == .lods or ins.op == .cmps) common.regWrite(s.r, 6, if (addr32) 4 else 8, false, si +% step);
        if (ins.op == .movs or ins.op == .stos or ins.op == .cmps or ins.op == .scas) common.regWrite(s.r, 7, if (addr32) 4 else 8, false, di +% step);
        if (have_rep) {
            const n = (common.regRead(s.r, 1, if (addr32) 4 else 8, false) -% 1) & common.mask(if (addr32) 4 else 8);
            common.regWrite(s.r, 1, if (addr32) 4 else 8, false, n);
            if (ins.op == .scas or ins.op == .cmps) {
                const zf = s.r.eflags & state.ZF != 0;
                if ((rep == 0xf3 and !zf) or (rep == 0xf2 and zf)) break;
            }
            if (n == 0) break;
        }
    }
    return .next;
}

/// A REP MOVS fast step copies up to one page (a multiple of eight bytes and
/// of the element size). The whole step is inside pages the TLBs already map
/// and no store in it can hit decoded code, so it cannot fault and it keeps
/// its progress in locals; the per-element fallback commits `rsi`/`rdi`/`rcx`
/// first and then uses common.readMem/writeMem, which fault and track SMC.
///
/// The destination must not overlap the source of the same step when it is
/// ahead in DF=0 (behind in DF=1): a bulk step reads a word just before it
/// writes it, so any closer overwrite would change the result. Overlap that
/// only reaches a later step is fine: steps still run in program order, so
/// the later step reads what the earlier store wrote, exactly as the
/// per-element instruction would. That step size cap keeps every step exact
/// while overlapping copies keep batching.
fn repMovs(comptime e: u64, s: St, ins: *const Insn, count: u64, width: u8) Error!void {
    const back = s.r.eflags & state.DF != 0;
    const sbase = common.segBase(s.r, ins.pfx.seg);
    const step: u64 = if (back) 0 -% e else e;
    var n = count;
    var si = common.regRead(s.r, 6, width, false);
    var di = common.regRead(s.r, 7, width, false);
    // Set when the destination stays within eight bytes of the source in
    // the direction per-element MOVS reads back: no bulk step can ever be
    // exact (the distance is constant), so stop recomputing one.
    var no_batch = false;
    while (n > 0) {
        if (!no_batch) batch: {
            const sva = si +% sbase;
            // Bytes from the pointer to the edge of its page. With DF=1 the
            // element occupies [si, si+e), so the step grows upward from
            // `si` and the chunk starts e-1 bytes below the last element's
            // start; `si + e` must still be inside the page.
            var bytes: u64 = 0;
            if (back) {
                const so = sva & 4095;
                const doff = di & 4095;
                if (so + e <= 4096 and doff + e <= 4096) bytes = @min(so + e, doff + e);
            } else {
                bytes = @min(4096 - (sva & 4095), 4096 - (di & 4095));
            }
            // Cap at the distance to the source so the step cannot overwrite
            // a byte it has not read (the direction that per-element MOVS
            // reads back). The opposite direction and a gap of at least
            // `bytes` are exact in bulk; see above.
            if (back) {
                if (di < sva) {
                    const d = sva - di;
                    if (d < bytes) bytes = d;
                    if (d < 8) {
                        no_batch = true;
                        break :batch;
                    }
                }
            } else {
                if (di > sva) {
                    const d = di - sva;
                    if (d < bytes) bytes = d;
                    if (d < 8) {
                        no_batch = true;
                        break :batch;
                    }
                }
            }
            bytes &= ~@as(u64, 7);
            const fits = bytes / e;
            if (n < fits) bytes = (n * e) & ~@as(u64, 7);
            if (bytes < 8) break :batch;
            const sb = if (back) sva -% (bytes - e) else sva;
            const db = if (back) di -% (bytes - e) else di;
            if (s.m.readFastLen(sb, bytes)) |sh| {
                if (s.m.writeFastLen(db, bytes)) |dh| {
                    if (back) copyBack(sh, dh, bytes) else copyFwd(sh, dh, bytes);
                    const delta = if (back) 0 -% bytes else bytes;
                    si = stepReg(si, delta, width);
                    di = stepReg(di, delta, width);
                    n -= bytes / e;
                    continue;
                }
            }
        }
        // One element through the exact access path.
        common.regWrite(s.r, 6, width, false, si);
        common.regWrite(s.r, 7, width, false, di);
        common.regWrite(s.r, 1, width, false, n);
        const v = try common.readMem(s, si, e, ins.pfx.seg);
        try common.writeMem(s, di, e, 0, v);
        si = stepReg(si, step, width);
        di = stepReg(di, step, width);
        n -= 1;
    }
    common.regWrite(s.r, 6, width, false, si);
    common.regWrite(s.r, 7, width, false, di);
    common.regWrite(s.r, 1, width, false, n);
}

/// REP STOS: same one-page fast step (only the destination page matters; the
/// store pattern repeats the element, so no cross-element state).
fn repStos(comptime e: u64, s: St, ins: *const Insn, count: u64, width: u8) Error!void {
    const v = common.regRead(s.r, 0, ins.opsz, ins.pfx.rex != 0);
    const pat: u64 = switch (e) {
        1 => v *% 0x0101_0101_0101_0101,
        2 => v *% 0x0001_0001_0001_0001,
        4 => v *% 0x0000_0001_0000_0001,
        else => v,
    };
    const back = s.r.eflags & state.DF != 0;
    const step: u64 = if (back) 0 -% e else e;
    var n = count;
    var di = common.regRead(s.r, 7, width, false);
    while (n > 0) {
        // DF=1 elements span [di, di+e); see repMovs.
        var bytes: u64 = if (back) blk: {
            const off = di & 4095;
            break :blk if (off + e <= 4096) off + e else 0;
        } else 4096 - (di & 4095);
        bytes &= ~@as(u64, 7);
        const fits = bytes / e;
        if (n < fits) bytes = (n * e) & ~@as(u64, 7);
        if (bytes >= 8) {
            const db = if (back) di -% (bytes - e) else di;
            if (s.m.writeFastLen(db, bytes)) |dh| {
                fillQ(dh, bytes, pat);
                di = stepReg(di, if (back) 0 -% bytes else bytes, width);
                n -= bytes / e;
                continue;
            }
        }
        common.regWrite(s.r, 7, width, false, di);
        common.regWrite(s.r, 1, width, false, n);
        try common.writeMem(s, di, e, 0, v);
        di = stepReg(di, step, width);
        n -= 1;
    }
    common.regWrite(s.r, 7, width, false, di);
    common.regWrite(s.r, 1, width, false, n);
}

/// Advance a string-index register, zero-extending a 32-bit (address-size
/// override) register the way common.regWrite does, so the fast loop's
/// locals never lose the wrap at 4 GiB.
inline fn stepReg(v: u64, delta: u64, width: u8) u64 {
    const r = v +% delta;
    return if (width == 4) r & 0xffff_ffff else r;
}

/// Rising-address 32-byte-then-8-byte copy of `bytes` (a multiple of eight,
/// at least eight) between host addresses.
inline fn copyFwd(sh: u64, dh: u64, bytes: u64) void {
    var off: u64 = 0;
    while (off + 32 <= bytes) : (off += 32) {
        common.Cpu.hostWrite(u64, dh + off, common.Cpu.hostRead(u64, sh + off));
        common.Cpu.hostWrite(u64, dh + off + 8, common.Cpu.hostRead(u64, sh + off + 8));
        common.Cpu.hostWrite(u64, dh + off + 16, common.Cpu.hostRead(u64, sh + off + 16));
        common.Cpu.hostWrite(u64, dh + off + 24, common.Cpu.hostRead(u64, sh + off + 24));
    }
    while (off < bytes) : (off += 8) {
        common.Cpu.hostWrite(u64, dh + off, common.Cpu.hostRead(u64, sh + off));
    }
}

/// Falling-address copy for DF=1: the highest word first, matching the
/// per-element order (the guards rule out a step overwriting its own
/// unread source, so only that global order matters).
inline fn copyBack(sh: u64, dh: u64, bytes: u64) void {
    var off = bytes;
    while (off >= 32) {
        off -= 32;
        common.Cpu.hostWrite(u64, dh + off + 24, common.Cpu.hostRead(u64, sh + off + 24));
        common.Cpu.hostWrite(u64, dh + off + 16, common.Cpu.hostRead(u64, sh + off + 16));
        common.Cpu.hostWrite(u64, dh + off + 8, common.Cpu.hostRead(u64, sh + off + 8));
        common.Cpu.hostWrite(u64, dh + off, common.Cpu.hostRead(u64, sh + off));
    }
    while (off >= 8) {
        off -= 8;
        common.Cpu.hostWrite(u64, dh + off, common.Cpu.hostRead(u64, sh + off));
    }
}

/// Fill `bytes` (a multiple of eight) with `pat`, rising addresses.
inline fn fillQ(dh: u64, bytes: u64, pat: u64) void {
    var off: u64 = 0;
    while (off + 32 <= bytes) : (off += 32) {
        common.Cpu.hostWrite(u64, dh + off, pat);
        common.Cpu.hostWrite(u64, dh + off + 8, pat);
        common.Cpu.hostWrite(u64, dh + off + 16, pat);
        common.Cpu.hostWrite(u64, dh + off + 24, pat);
    }
    while (off < bytes) : (off += 8) common.Cpu.hostWrite(u64, dh + off, pat);
}

// ---- compare-exchange / exchange-add --------------------------------------------

fn cmpxchg(s: St, ins: *const Insn) Error!Exit {
    const sz = ins.opsz;
    const acc = common.regRead(s.r, 0, sz, ins.pfx.rex != 0);
    const dst = try rmRead(s, ins, sz);
    if (acc == dst) {
        const src = common.regRead(s.r, ins.reg, sz, ins.pfx.rex != 0);
        try rmWrite(s, ins, sz, src);
        s.r.eflags |= state.ZF;
    } else {
        s.r.eflags &= ~state.ZF;
        common.regWrite(s.r, 0, sz, ins.pfx.rex != 0, dst);
    }
    return .next;
}

fn xadd(s: St, ins: *const Insn) Error!Exit {
    const sz = ins.opsz;
    const dst = try rmRead(s, ins, sz);
    const src = common.regRead(s.r, ins.reg, sz, ins.pfx.rex != 0);
    const sum = (dst +% src) & common.mask(sz);
    // Store first: a faulting store must leave flags and the register as
    // they were.
    try rmWrite(s, ins, sz, sum);
    common.flagsAdd(s.r, sz, dst, src, 0);
    common.regWrite(s.r, ins.reg, sz, ins.pfx.rex != 0, dst);
    return .next;
}

fn cmpxchgxb(s: St, ins: *const Insn) Error!Exit {
    if (ins.op == .cmpxchg16b and eaOf(s, ins) & 15 != 0) return common.misaligned(s, eaOf(s, ins));
    if (ins.op == .cmpxchg8b) {
        const mem = try common.readMem(s, eaOf(s, ins), 8, ins.pfx.seg);
        const expected: u64 = ((s.r.rdx & 0xffff_ffff) << 32) | (s.r.rax & 0xffff_ffff);
        if (mem == expected) {
            s.r.eflags |= state.ZF;
            const nv: u64 = ((s.r.rcx & 0xffff_ffff) << 32) | (s.r.rbx & 0xffff_ffff);
            try common.writeMem(s, eaOf(s, ins), 8, ins.pfx.seg, nv);
        } else {
            s.r.eflags &= ~state.ZF;
            s.r.rax = (s.r.rax & ~@as(u64, 0xffff_ffff)) | (mem & 0xffff_ffff);
            s.r.rdx = (s.r.rdx & ~@as(u64, 0xffff_ffff)) | (mem >> 32);
        }
    } else {
        const lo = try common.readMem(s, eaOf(s, ins), 8, ins.pfx.seg);
        const hi = try common.readMem(s, eaOf(s, ins) + 8, 8, ins.pfx.seg);
        if (lo == s.r.rax and hi == s.r.rdx) {
            s.r.eflags |= state.ZF;
            try common.writeMem(s, eaOf(s, ins), 8, ins.pfx.seg, s.r.rbx);
            try common.writeMem(s, eaOf(s, ins) + 8, 8, ins.pfx.seg, s.r.rcx);
        } else {
            s.r.eflags &= ~state.ZF;
            s.r.rax = lo;
            s.r.rdx = hi;
        }
    }
    return .next;
}

// ---- conversions / flags ---------------------------------------------------------

fn cbw(s: St, ins: *const Insn) Error!Exit {
    switch (ins.opsz) {
        2 => {
            const al = s.r.rax & 0xff;
            s.r.rax = (s.r.rax & ~@as(u64, 0xffff)) | (common.sextR(al, 8) & 0xffff);
        },
        4 => {
            const ax = s.r.rax & 0xffff;
            s.r.rax = (s.r.rax & ~@as(u64, 0xffff_ffff)) | (common.sextR(ax, 16) & 0xffff_ffff);
        },
        else => {
            const eax = s.r.rax & 0xffff_ffff;
            s.r.rax = common.sextR(eax, 32);
        },
    }
    return .next;
}

fn cwd(s: St, ins: *const Insn) Error!Exit {
    switch (ins.opsz) {
        2 => {
            const ax = s.r.rax & 0xffff;
            const hi: u64 = if (ax & 0x8000 != 0) 0xffff else 0;
            s.r.rdx = (s.r.rdx & ~@as(u64, 0xffff)) | hi;
        },
        4 => {
            const eax = s.r.rax & 0xffff_ffff;
            const hi: u64 = if (eax & 0x8000_0000 != 0) 0xffff_ffff else 0;
            s.r.rdx = (s.r.rdx & ~@as(u64, 0xffff_ffff)) | hi;
        },
        else => {
            s.r.rdx = if (s.r.rax & 0x8000_0000_0000_0000 != 0) std.math.maxInt(u64) else 0;
        },
    }
    return .next;
}

fn pushf(s: St, ins: *const Insn) Error!Exit {
    const sz: u8 = if (ins.opsz == 2 or ins.pfx.opsz16) 2 else 8;
    var f = s.r.eflags | state.FLAGS_RESERVED;
    if (sz == 2) f &= 0xffff;
    try pushValue(s, sz, f);
    return .next;
}

fn popf(s: St, ins: *const Insn) Error!Exit {
    const sz: u8 = if (ins.pfx.opsz16) 2 else 8;
    const f = try popValue(s, sz);
    const keep = s.r.eflags & ~@as(u64, 0xffff);
    const set = f & 0xffff;
    s.r.eflags = if (sz == 2) (keep | set) else f;
    s.r.eflags |= state.FLAGS_RESERVED;
    return .next;
}

fn enter(s: St, ins: *const Insn) Error!Exit {
    const size: u64 = ins.imm & 0xffff;
    try pushValue(s, 8, s.r.rbp);
    const frame = s.r.rsp;
    s.r.rbp = frame;
    s.r.rsp -%= size;
    return .next;
}

// ---- system ----------------------------------------------------------------------

fn cpuid(s: St) Error!Exit {
    const leaf: u32 = @truncate(s.r.rax);
    // Diagnostic feature mask (Priv.x86_64.isa, set through kw_set_isa by
    // the test harness): bit0 hides AVX/AVX2/FMA, bit1 hides AVX-512.
    // Default 0 advertises the implemented set. This is not part of the
    // guest ABI; it exists to bisect CPUID-dependent guest dispatch.
    const hide = s.priv().isa;
    var a: u32 = 0;
    var b: u32 = 0;
    var c: u32 = 0;
    var d: u32 = 0;
    switch (leaf) {
        0 => {
            a = 0x0d;
            b = 0x756e_6547; // "Genu"
            d = 0x4965_6e69; // "ineI"
            c = 0x6c65_746e; // "ntel"
        },
        1 => {
            a = 0x0006_06a3; // family 6, model 6, stepping 3
            b = 0;
            // SSE3, SSSE3, CMPXCHG16B, SSE4.1, SSE4.2 and POPCNT are
            // implemented for the XMM/GPR forms. (The MMX-register encodings
            // of SSSE3 are not: MMX itself is not advertised.)
            // SSE3, PCLMULQDQ, SSSE3, FMA, CMPXCHG16B, SSE4.1, SSE4.2,
            // POPCNT, AES-NI, XSAVE, OSXSAVE, AVX and F16C.
            c = (1 << 0) | (1 << 1) | (1 << 9) | (1 << 13) | (1 << 19) |
                (1 << 20) | (1 << 23) | (1 << 25) | (1 << 26) | (1 << 27);
            if (hide & 1 == 0) c |= (1 << 12) | (1 << 28) | (1 << 29);
            // Advertise only what is implemented completely for user mode:
            // TSC, PAE, CX8, PGE, CMOV, CLFSH, FXSR, SSE and SSE2.
            // FPU (x87) decodes every encoding and its add/sub/mul/div are
            // native-exact for all FCW.RC modes and f80 denormal results,
            // but the transcendental finite results, FIP/FDP and the 14-byte
            // env format remain documented gaps; MSR/SEP have no RDMSR/WRMSR
            // or SYSENTER/SYSEXIT and the MMX register forms are not
            // implemented, so those bits stay clear.
            d = (1 << 4) | (1 << 6) | (1 << 8) | (1 << 13) | (1 << 15) |
                (1 << 19) | (1 << 24) | (1 << 25) | (1 << 26);
        },
        7 => {
            // Subleaf 0: BMI1 (EBX bit 3), AVX2 (5), BMI2 (8) and ADX (19),
            // plus SHA (EBX 29) and GFNI (ECX 8). Other leaf-7 extensions
            // stay clear.
            const sub = s.r.rcx;
            a = 0;
            b = 0;
            c = 0;
            d = 0;
            if (sub == 0) {
                b = (1 << 3) | (1 << 8) | (1 << 19) | (1 << 29);
                c = (1 << 8);
                if (hide & 1 == 0) b |= (1 << 5);
                if (hide & 2 == 0) b |= (1 << 16) | (1 << 17) | (1 << 28) | (1 << 30) | (1 << 31);
            }
        },
        0x0d => {
            // XSAVE state components: x87 (0), SSE (1), AVX (2). The area
            // is 576 bytes (legacy 512 + header 64) plus 256 bytes of YMM
            // upper halves at offset 576, for 832 bytes. Only XSAVEOPT is
            // supported among the optional XSAVE subfeatures.
            switch (s.r.rcx) {
                0 => {
                    a = 0xe7;
                    b = 2688;
                    c = 2688;
                    d = 0;
                },
                1 => {
                    a = 1 | 2 | 8; // XSAVEOPT, XSAVEC, XSAVES
                    b = 2688;
                    c = 0;
                    d = 0;
                },
                2 => {
                    a = 256; // YMM_Hi128 component size
                    b = 576; // component offset
                    c = 0;
                    d = 0;
                },
                5 => {
                    a = 64; // opmask
                    b = 1088;
                    c = 0;
                    d = 0;
                },
                6 => {
                    a = 512; // ZMM_Hi256
                    b = 1152;
                    c = 0;
                    d = 0;
                },
                7 => {
                    a = 1024; // Hi16_ZMM
                    b = 1664;
                    c = 0;
                    d = 0;
                },
                else => {},
            }
        },
        0x8000_0000 => a = 0x8000_0008,
        0x8000_0001 => {
            a = 0x0006_06a3;
            c = 1; // LAHF/SAHF in long mode
            d = (1 << 11) | (1 << 20) | (1 << 27) | (1 << 29);
            // SYSCALL, NX, RDTSCP, LM.
        },
        0x8000_0008 => {
            a = 0x3030; // 48-bit physical and virtual addresses
            b = 0;
            c = 0;
            d = 0;
        },
        else => {},
    }
    s.r.rax = a;
    s.r.rbx = b;
    s.r.rcx = c;
    s.r.rdx = d;
    return .next;
}

fn rdtsc(s: St, aux: bool) Error!Exit {
    const t = s.icount *% 3;
    s.r.rax = @truncate(t);
    s.r.rdx = t >> 32;
    if (aux) s.r.rcx = 0;
    return .next;
}

// ---- SSE -------------------------------------------------------------------------
//
// An XMM register is two 64-bit little-endian halves (`Vec`), the same
// memory image as the C header's `uint64_t xmm[16][2]`. Lanes are taken
// with u64 shifts only: a 128-bit shift becomes __lshrti3 on wasm, which
// the kernel does not link (a64/common.zig has the same rule).

pub const Vec = [2]u64;

inline fn u8s(v: Vec) [16]u8 {
    var r: [16]u8 = undefined;
    inline for (0..8) |i| {
        r[i] = @truncate(v[0] >> (8 * i));
        r[8 + i] = @truncate(v[1] >> (8 * i));
    }
    return r;
}
inline fn fromU8s(a: [16]u8) Vec {
    var lo: u64 = 0;
    var hi: u64 = 0;
    inline for (0..8) |i| {
        lo |= @as(u64, a[i]) << (8 * i);
        hi |= @as(u64, a[8 + i]) << (8 * i);
    }
    return .{ lo, hi };
}
inline fn u16s(v: Vec) [8]u16 {
    var r: [8]u16 = undefined;
    inline for (0..4) |i| {
        r[i] = @truncate(v[0] >> (16 * i));
        r[4 + i] = @truncate(v[1] >> (16 * i));
    }
    return r;
}
inline fn fromU16s(a: [8]u16) Vec {
    var lo: u64 = 0;
    var hi: u64 = 0;
    inline for (0..4) |i| {
        lo |= @as(u64, a[i]) << (16 * i);
        hi |= @as(u64, a[4 + i]) << (16 * i);
    }
    return .{ lo, hi };
}
inline fn u32s(v: Vec) [4]u32 {
    return .{ @truncate(v[0]), @truncate(v[0] >> 32), @truncate(v[1]), @truncate(v[1] >> 32) };
}
inline fn fromU32s(a: [4]u32) Vec {
    return .{ @as(u64, a[0]) | (@as(u64, a[1]) << 32), @as(u64, a[2]) | (@as(u64, a[3]) << 32) };
}
inline fn f32s(v: Vec) [4]f32 {
    const a = u32s(v);
    return .{ @bitCast(a[0]), @bitCast(a[1]), @bitCast(a[2]), @bitCast(a[3]) };
}
inline fn fromF32s(a: [4]f32) Vec {
    return fromU32s(.{ @bitCast(a[0]), @bitCast(a[1]), @bitCast(a[2]), @bitCast(a[3]) });
}
inline fn f64s(v: Vec) [2]f64 {
    return .{ @bitCast(v[0]), @bitCast(v[1]) };
}
inline fn fromF64s(a: [2]f64) Vec {
    return .{ @bitCast(a[0]), @bitCast(a[1]) };
}

inline fn sseSrc(s: St, ins: *const Insn) Error!Vec {
    if (ins.mem) return common.readMem128(s, eaOf(s, ins), ins.pfx.seg);
    return s.r.xmm[ins.rm];
}

/// Source of a PMOVSX/PMOVZX: the architectural memory size is 2/4/8 bytes,
/// not 16, so use the exact size for fault/page-straddle ordering.
inline fn sseSrcSized(s: St, ins: *const Insn, sz: u8) Error!Vec {
    if (!ins.mem) return s.r.xmm[ins.rm];
    return .{ try common.readMem(s, eaOf(s, ins), sz, ins.pfx.seg), 0 };
}

inline fn sseStore(s: St, ins: *const Insn, v: Vec) Error!void {
    if (ins.mem) return common.writeMem128(s, eaOf(s, ins), ins.pfx.seg, v);
    s.r.xmm[ins.rm] = v;
}

fn cmpF32(pred: u8, a: f32, b: f32) bool {
    return switch (pred & 7) {
        0 => a == b,
        1 => a < b,
        2 => a <= b,
        3 => std.math.isNan(a) or std.math.isNan(b),
        4 => a != b,
        5 => !(a < b),
        6 => !(a <= b),
        else => !std.math.isNan(a) and !std.math.isNan(b),
    };
}

fn minx(a: f32, b: f32) f32 {
    if (std.math.isNan(a) or std.math.isNan(b)) return b;
    if (a == 0 and b == 0) return b;
    return if (a < b) a else b;
}
fn maxx(a: f32, b: f32) f32 {
    if (std.math.isNan(a) or std.math.isNan(b)) return b;
    if (a == 0 and b == 0) return b;
    return if (a > b) a else b;
}
fn minxD(a: f64, b: f64) f64 {
    if (std.math.isNan(a) or std.math.isNan(b)) return b;
    if (a == 0 and b == 0) return b;
    return if (a < b) a else b;
}
fn maxxD(a: f64, b: f64) f64 {
    if (std.math.isNan(a) or std.math.isNan(b)) return b;
    if (a == 0 and b == 0) return b;
    return if (a > b) a else b;
}

/// Round an integral conversion by MXCSR.RC (CVTSS2SI/CVTSD2SI); the
/// truncating CVTT forms use RTZ directly.
fn roundRm(x: f64, rm: u32) f64 {
    return switch (rm) {
        fpu.RNE => roundEven(x),
        fpu.RDN => @floor(x),
        fpu.RUP => @ceil(x),
        else => @trunc(x),
    };
}

fn roundEven(x: f64) f64 {
    const fl = @floor(x);
    const d = x - fl;
    const r = if (d < 0.5) fl else if (d > 0.5) fl + 1 else if (@mod(fl, 2) == 0) fl else fl + 1;
    if (r == 0 and std.math.signbit(x)) return -0.0;
    return r;
}

/// The SSE rounding mode from MXCSR.RC (bits 13:14).
fn mxcsrRm(r: *const Regs) u32 {
    return switch ((r.mxcsr >> 13) & 3) {
        0 => fpu.RNE,
        1 => fpu.RDN,
        2 => fpu.RUP,
        else => fpu.RTZ,
    };
}

/// Input-denormal predicates for the x86-only DE sticky bit. The shared
/// `fpu` has no DE flag (A64 has a different model), so SSE instructions
/// detect denormal source operands here and OR MXCSR.DE. DAZ/FTZ are not
/// modeled by the tier; this assumes DAZ=0, FTZ=0 (the reset state).
fn denormF32(bits: u32) bool {
    const b = bits & 0x7fff_ffff;
    return b -% 1 < 0x007f_ffff;
}

fn denormF64(bits: u64) bool {
    const b = bits & 0x7fff_ffff_ffff_ffff;
    return b -% 1 < 0x000f_ffff_ffff_ffff;
}

fn nanF32(bits: u32) bool {
    return (bits & 0x7fff_ffff) > 0x7f80_0000;
}

fn nanF64(bits: u64) bool {
    return (bits & 0x7fff_ffff_ffff_ffff) > 0x7ff0_0000_0000_0000;
}

fn snanF32(bits: u32) bool {
    const b = bits & 0x7fff_ffff;
    return b > 0x7f80_0000 and (b & 0x0040_0000) == 0;
}

fn snanF64(bits: u64) bool {
    const b = bits & 0x7fff_ffff_ffff_ffff;
    return b > 0x7ff0_0000_0000_0000 and (b & 0x0008_0000_0000_0000) == 0;
}

fn setDe(r: *Regs, on: bool) void {
    if (on) r.mxcsr |= 0x02;
}

/// DAZ: denormal source operands are treated as signed zero.
fn dazF32(bits: u32, r: *const Regs) u32 {
    if (r.mxcsr & 0x40 != 0 and denormF32(bits)) return bits & 0x8000_0000;
    return bits;
}

fn dazF64(bits: u64, r: *const Regs) u64 {
    if (r.mxcsr & 0x40 != 0 and denormF64(bits)) return bits & 0x8000_0000_0000_0000;
    return bits;
}

/// FTZ: a denormal arithmetic result is flushed to signed zero and both
/// UE and PE are reported (the tier's UF/NX may already be set).
fn ftzF32(bits: u32, r: *Regs) u32 {
    if (r.mxcsr & 0x8000 != 0 and denormF32(bits)) {
        r.mxcsr |= 0x30;
        return bits & 0x8000_0000;
    }
    return bits;
}

fn ftzF64(bits: u64, r: *Regs) u64 {
    if (r.mxcsr & 0x8000 != 0 and denormF64(bits)) {
        r.mxcsr |= 0x30;
        return bits & 0x8000_0000_0000_0000;
    }
    return bits;
}

/// CVTPS2PD: f32 -> f64 with the exact x86 NaN rule (the 23-bit fraction is
/// left-aligned, a signalling NaN is quieted and raises IE).
fn cvtF32ToF64(bits: u32, fl: *u32) u64 {
    const sign = @as(u64, bits >> 31) << 63;
    const exp = (bits >> 23) & 0xff;
    const frac = bits & 0x7f_ffff;
    if (exp == 0xff and frac != 0) {
        var f = @as(u64, frac) << 29;
        if (frac & 0x40_0000 == 0) {
            fl.* |= fpu.NV;
            f |= @as(u64, 1) << 51;
        }
        return sign | (@as(u64, 0x7ff) << 52) | f;
    }
    return fpu.F64.fromOther(u32, bits, fpu.RNE, fl);
}

/// CVTPD2PS: f64 -> f32 with the exact x86 NaN rule (the top 23 fraction
/// bits are kept, a signalling NaN is quieted and raises IE).
fn cvtF64ToF32(bits: u64, rm: u32, fl: *u32) u32 {
    const sign = @as(u32, @truncate(bits >> 63)) << 31;
    const exp = (bits >> 52) & 0x7ff;
    const frac = bits & 0x000f_ffff_ffff_ffff;
    if (exp == 0x7ff and frac != 0) {
        var f = frac;
        if (frac & (@as(u64, 1) << 51) == 0) {
            fl.* |= fpu.NV;
            f |= @as(u64, 1) << 51;
        }
        return sign | 0x7f80_0000 | @as(u32, @truncate(f >> 29));
    }
    return fpu.F32.fromOther(u64, bits, rm, fl);
}

/// Fold the softfloat exception flags into MXCSR's sticky bits
/// (IE DE ZE OE UE PE = bits 0..5).
fn mxcsrFlags(r: *Regs, fl: u32) void {
    if (fl & fpu.NV != 0) r.mxcsr |= 0x01;
    if (fl & fpu.DZ != 0) r.mxcsr |= 0x04;
    if (fl & fpu.OF != 0) r.mxcsr |= 0x08;
    if (fl & fpu.UF != 0) r.mxcsr |= 0x10;
    if (fl & fpu.NX != 0) r.mxcsr |= 0x20;
}

/// CRC32 (SSE4.2) uses the reflected CRC-32C polynomial 0x82f63b78.
/// The destination register holds the incoming CRC (low 32 bits) and the
/// source bytes are consumed little-endian.
fn crc32Op(s: St, ins: *const Insn) Error!Exit {
    const src_sz = ins.src_sz;
    const src = try rmRead(s, ins, src_sz);
    var crc: u32 = @truncate(common.regRead(s.r, ins.reg, 4, ins.pfx.rex != 0));
    var i: u8 = 0;
    while (i < src_sz) : (i += 1) {
        crc ^= @as(u8, @truncate(src >> @intCast(8 * @as(u32, i))));
        var b: u8 = 0;
        while (b < 8) : (b += 1) {
            const mask: u32 = 0 -% (crc & 1);
            crc = (crc >> 1) ^ (0x82f6_3b78 & mask);
        }
    }
    common.regWrite(s.r, ins.reg, ins.opsz, ins.pfx.rex != 0, crc);
    return .next;
}

/// BMI1/BMI2 (VEX-encoded). Flags follow the native hardware: ANDN/BEXTR/
/// BLS*/BZHI clear CF/PF/AF/ZF/SF/OF and then set ZF/SF (and CF where
/// specified); MULX/PDEP/PEXT/RORX/SARX/SHLX/SHRX leave flags unchanged.
fn bmiOp(s: St, ins: *const Insn) Error!Exit {
    const r = s.r;
    const sz = ins.opsz;
    const bits: u8 = if (sz == 8) 64 else 32;
    const opmask: u64 = if (sz == 8) 0xffff_ffff_ffff_ffff else 0xffff_ffff;
    const op: decode.Bmi = @enumFromInt(ins.aux);
    const vreg = struct {
        fn get(rr: *Regs, idx: u4, size: u8) u64 {
            return common.regRead(rr, idx, size, true);
        }
    }.get;
    const bmiFlags = struct {
        fn set(rr: *Regs, v: u64, size: u8, cf: bool, sf: bool) void {
            const sb: u6 = if (size == 8) 63 else 31;
            rr.eflags &= ~(state.CF | state.PF | state.AF | state.ZF | state.SF | state.OF);
            if (cf) rr.eflags |= state.CF;
            if (v == 0) rr.eflags |= state.ZF;
            if (sf and ((v >> sb) & 1 != 0)) rr.eflags |= state.SF;
        }
    }.set;
    switch (op) {
        .andn => {
            const src1 = vreg(r, ins.vvvv, sz);
            const src2 = (try rmRead(s, ins, sz)) & opmask;
            const v = (~src1) & src2 & opmask;
            common.regWrite(r, ins.reg, sz, true, v);
            bmiFlags(r, v, sz, false, true);
        },
        .bextr => {
            const src = (try rmRead(s, ins, sz)) & opmask;
            const control = vreg(r, ins.vvvv, sz);
            const start: u32 = @truncate(control & 0xff);
            const len: u32 = @truncate((control >> 8) & 0xff);
            var v: u64 = 0;
            if (start < @as(u32, bits)) {
                const n = @min(len, @as(u32, bits) - start);
                if (n > 0) {
                    const m: u64 = if (n >= 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(n)) - 1;
                    v = (src >> @intCast(start)) & m;
                }
            }
            common.regWrite(r, ins.reg, sz, true, v & opmask);
            bmiFlags(r, v, sz, false, false);
        },
        .blsi, .blsmsk, .blsr => {
            const src = (try rmRead(s, ins, sz)) & opmask;
            const cf = if (op == .blsi) src != 0 else src == 0;
            const neg = (0 -% src) & opmask;
            const v = switch (op) {
                .blsi => src & neg,
                .blsmsk => (src ^ ((src -% 1) & opmask)) & opmask,
                else => src & ((src -% 1) & opmask),
            };
            common.regWrite(r, ins.vvvv, sz, true, v);
            bmiFlags(r, v, sz, cf, true);
        },
        .bzhi => {
            const src = (try rmRead(s, ins, sz)) & opmask;
            const index = vreg(r, ins.vvvv, sz) & 0xff;
            const cf = index >= @as(u64, bits);
            const v = if (cf) src else src & ((@as(u64, 1) << @intCast(index)) - 1);
            common.regWrite(r, ins.reg, sz, true, v & opmask);
            bmiFlags(r, v, sz, cf, true);
        },
        .mulx => {
            const a = vreg(r, 2, sz);
            const b = (try rmRead(s, ins, sz)) & opmask;
            const p: u128 = @as(u128, a) * @as(u128, b);
            const lo: u64 = @truncate(p);
            const hi: u64 = @truncate(p >> (if (sz == 8) 64 else 32));
            common.regWrite(r, ins.vvvv, sz, true, lo & opmask);
            common.regWrite(r, ins.reg, sz, true, hi & opmask);
        },
        .pdep, .pext => {
            // VEX.vvvv is the source bits; the r/m operand is the mask.
            const src = vreg(r, ins.vvvv, sz) & opmask;
            const maskv = (try rmRead(s, ins, sz)) & opmask;
            var v: u64 = 0;
            var k: u8 = 0;
            var i: u8 = 0;
            while (i < bits) : (i += 1) {
                if ((maskv >> @intCast(i)) & 1 != 0) {
                    if (op == .pdep) {
                        if ((src >> @intCast(k)) & 1 != 0) v |= @as(u64, 1) << @intCast(i);
                    } else {
                        if ((src >> @intCast(i)) & 1 != 0) v |= @as(u64, 1) << @intCast(k);
                    }
                    k += 1;
                }
            }
            common.regWrite(r, ins.reg, sz, true, v & opmask);
        },
        .rorx => {
            const src = (try rmRead(s, ins, sz)) & opmask;
            const n: u8 = @intCast(ins.imm & (bits - 1));
            if (sz == 8) {
                common.regWrite(r, ins.reg, sz, true, std.math.rotr(u64, src, @as(u6, @intCast(n))));
            } else {
                common.regWrite(r, ins.reg, sz, true, std.math.rotr(u32, @truncate(src), @as(u5, @intCast(n))));
            }
        },
        .sarx, .shlx, .shrx => {
            const src = (try rmRead(s, ins, sz)) & opmask;
            const count: u6 = @intCast(vreg(r, ins.vvvv, sz) & @as(u64, bits - 1));
            const v: u64 = switch (op) {
                .shlx => (src << count) & opmask,
                .shrx => src >> count,
                else => blk: {
                    if (sz == 8) {
                        const sv: i64 = @bitCast(src);
                        break :blk @bitCast(sv >> count);
                    }
                    const sv: i32 = @bitCast(@as(u32, @truncate(src)));
                    break :blk @as(u32, @bitCast(sv >> @intCast(count))) & opmask;
                },
            };
            common.regWrite(r, ins.reg, sz, true, v);
        },
    }
    return .next;
}

// ---- AVX / AVX2 subset ----------------------------------------------------------
//
// A YMM register is the low 128 bits in r.xmm[i] and the upper 128 bits in
// r.ymm_hi[i]. Legacy SSE writes only r.xmm (upper preserved); a VEX.128
// instruction writes r.xmm and zeroes r.ymm_hi; VEX.256 writes both.

const Ymm = [4]u64;

inline fn ymmGet(r: *Regs, i: u4) Ymm {
    return .{ r.xmm[i][0], r.xmm[i][1], r.ymm_hi[i][0], r.ymm_hi[i][1] };
}
inline fn ymmPut(r: *Regs, i: u4, v: Ymm, hi: bool) void {
    r.xmm[i] = .{ v[0], v[1] };
    r.ymm_hi[i] = if (hi) .{ v[2], v[3] } else .{ 0, 0 };
}

fn avxReadMem(s: St, ins: *const Insn) Error!Ymm {
    const ea = eaOf(s, ins);
    const seg = ins.pfx.seg;
    const lo = try common.readMem128(s, ea, seg);
    if (!ins.vex_l) return .{ lo[0], lo[1], 0, 0 };
    const hi = try common.readMem128(s, ea + 16, seg);
    return .{ lo[0], lo[1], hi[0], hi[1] };
}

fn avxWriteMem(s: St, ins: *const Insn, v: Ymm) Error!void {
    const ea = eaOf(s, ins);
    const seg = ins.pfx.seg;
    if (!ins.vex_l) {
        try common.writeMem128(s, ea, seg, .{ v[0], v[1] });
        return;
    }
    // Probe all 32 bytes before the first store so a fault leaves memory
    // unchanged (writeMem128 would probe each half separately).
    const va = ea +% common.segBase(s.r, seg);
    var off: u64 = 0;
    while (off < 32) : (off += 8) try s.m.probe(va + off, .write);
    try common.writeMem128(s, ea, seg, .{ v[0], v[1] });
    try common.writeMem128(s, ea + 16, seg, .{ v[2], v[3] });
}

fn psBin(sub: decode.Avx, x: Vec, y: Vec) Vec {
    const a = f32s(x);
    const b = f32s(y);
    var out: [4]u32 = undefined;
    inline for (0..4) |i| {
        const v: f32 = switch (sub) {
            .vaddps => a[i] + b[i],
            .vsubps => a[i] - b[i],
            .vmulps => a[i] * b[i],
            else => a[i] / b[i],
        };
        out[i] = @bitCast(v);
    }
    return fromU32s(out);
}

fn pdAdd(x: Vec, y: Vec) Vec {
    const a = u32s(x);
    const b = u32s(y);
    var out: [4]u32 = undefined;
    inline for (0..4) |i| out[i] = a[i] +% b[i];
    return fromU32s(out);
}

fn shufps(x: Vec, y: Vec, imm: u8) Vec {
    const a = u32s(x);
    const b = u32s(y);
    return fromU32s(.{ a[imm & 3], a[(imm >> 2) & 3], b[(imm >> 4) & 3], b[(imm >> 6) & 3] });
}

// ---- AVX/AVX2 128/256-bit integer subset ---------------------------------------
//
// All lane-wise integer ops operate independently on the two 128-bit lanes of
// a YMM register; the legacy 128-bit helpers below are reused per lane. Only
// the pshufb/pshuf*/blend/align ops are lane-local by definition; VPERM* and
// the broadcasts are explicitly cross-lane.

inline fn avxLane2(sub: decode.Avx, a: Ymm, b: Ymm, hi: bool) Ymm {
    const lo = avxBin128(sub, .{ a[0], a[1] }, .{ b[0], b[1] });
    var out: Ymm = .{ lo[0], lo[1], 0, 0 };
    if (hi) {
        const h = avxBin128(sub, .{ a[2], a[3] }, .{ b[2], b[3] });
        out[2] = h[0];
        out[3] = h[1];
    }
    return out;
}

fn avxBin128(sub: decode.Avx, a: Vec, b: Vec) Vec {
    return switch (sub) {
        .vpand => .{ a[0] & b[0], a[1] & b[1] },
        .vpandn => .{ ~a[0] & b[0], ~a[1] & b[1] },
        .vpor => .{ a[0] | b[0], a[1] | b[1] },
        .vpxor => .{ a[0] ^ b[0], a[1] ^ b[1] },
        .vpaddb => packAddSub(.paddb, a, b),
        .vpaddw => packAddSub(.paddw, a, b),
        .vpaddd => packAddSub(.paddd, a, b),
        .vpaddq => packAddSub(.paddq, a, b),
        .vpsubb => packAddSub(.psubb, a, b),
        .vpsubw => packAddSub(.psubw, a, b),
        .vpsubd => packAddSub(.psubd, a, b),
        .vpsubq => packAddSub(.psubq, a, b),
        .vpaddsb => packAddSub(.paddsb, a, b),
        .vpaddsw => packAddSub(.paddsw, a, b),
        .vpaddusb => packAddSub(.paddusb, a, b),
        .vpaddusw => packAddSub(.paddusw, a, b),
        .vpsubsb => packAddSub(.psubsb, a, b),
        .vpsubsw => packAddSub(.psubsw, a, b),
        .vpsubusb => packAddSub(.psubusb, a, b),
        .vpsubusw => packAddSub(.psubusw, a, b),
        .vpcmpeqb => packCompare(.pcmpeqb, a, b, false),
        .vpcmpeqw => packCompare(.pcmpeqw, a, b, false),
        .vpcmpeqd => packCompare(.pcmpeqd, a, b, false),
        .vpcmpgtb => packCompare(.pcmpgtb, a, b, true),
        .vpcmpgtw => packCompare(.pcmpgtw, a, b, true),
        .vpcmpgtd => packCompare(.pcmpgtd, a, b, true),
        .vpcmpeqq => packExtBin(.pcmpeqq, a, b),
        .vpcmpgtq => packExtBin(.pcmpgtq, a, b),
        .vpshufb => pshufbVec(a, b),
        .vpunpcklbw => packMiscBin(.punpcklbw, a, b),
        .vpunpcklwd => packMiscBin(.punpcklwd, a, b),
        .vpunpckldq => packMiscBin(.punpckldq, a, b),
        .vpunpcklqdq => packMiscBin(.punpcklqdq, a, b),
        .vpunpckhbw => packMiscBin(.punpckhbw, a, b),
        .vpunpckhwd => packMiscBin(.punpckhwd, a, b),
        .vpunpckhdq => packMiscBin(.punpckhdq, a, b),
        .vpunpckhqdq => packMiscBin(.punpckhqdq, a, b),
        .vpacksswb => packMiscBin(.packsswb, a, b),
        .vpackssdw => packMiscBin(.packssdw, a, b),
        .vpackuswb => packMiscBin(.packuswb, a, b),
        .vpackusdw => packMiscBin(.packusdw, a, b),
        .vpmullw => packMiscBin(.pmullw, a, b),
        .vpmulhw => packMiscBin(.pmulhw, a, b),
        .vpmulhuw => packMiscBin(.pmulhuw, a, b),
        .vpmuludq => packMiscBin(.pmuludq, a, b),
        .vpmaddwd => packMiscBin(.pmaddwd, a, b),
        .vpsadbw => packMiscBin(.psadbw, a, b),
        .vpavgb => packMiscBin(.pavgb, a, b),
        .vpavgw => packMiscBin(.pavgw, a, b),
        .vpminub => packMiscBin(.pminub, a, b),
        .vpminsw => packMiscBin(.pminsw, a, b),
        .vpmaxub => packMiscBin(.pmaxub, a, b),
        .vpmaxsw => packMiscBin(.pmaxsw, a, b),
        .vpmulld => packExtBin(.pmulld, a, b),
        .vpmuldq => packExtBin(.pmuldq, a, b),
        .vpmaddubsw => packExtBin(.pmaddubsw, a, b),
        .vphaddw => packExtBin(.phaddw, a, b),
        .vphaddd => packExtBin(.phaddd, a, b),
        .vphaddsw => packExtBin(.phaddsw, a, b),
        .vphsubw => packExtBin(.phsubw, a, b),
        .vphsubd => packExtBin(.phsubd, a, b),
        .vphsubsw => packExtBin(.phsubsw, a, b),
        .vpsignb => packExtBin(.psignb, a, b),
        .vpsignw => packExtBin(.psignw, a, b),
        .vpsignd => packExtBin(.psignd, a, b),
        .vpmulhrsw => packMulhrs(a, b),
        .vpminsb => packMinMax(.pminsb, a, b),
        .vpminsd => packMinMax(.pminsd, a, b),
        .vpminuw => packMinMax(.pminuw, a, b),
        .vpminud => packMinMax(.pminud, a, b),
        .vpmaxsb => packMinMax(.pmaxsb, a, b),
        .vpmaxsd => packMinMax(.pmaxsd, a, b),
        .vpmaxuw => packMinMax(.pmaxuw, a, b),
        .vpmaxud => packMinMax(.pmaxud, a, b),
        else => a,
    };
}

fn pshufbVec(a: Vec, b: Vec) Vec {
    const x = u8s(a);
    const c = u8s(b);
    var r: [16]u8 = undefined;
    inline for (0..16) |i| r[i] = if (c[i] & 0x80 != 0) 0 else x[c[i] & 0x0f];
    return fromU8s(r);
}

fn pshufdVec(a: Vec, imm: u8) Vec {
    const x = u32s(a);
    return fromU32s(.{ x[imm & 3], x[(imm >> 2) & 3], x[(imm >> 4) & 3], x[(imm >> 6) & 3] });
}

fn pshufhwVec(a: Vec, imm: u8) Vec {
    const x = u16s(a);
    return fromU16s(.{ x[0], x[1], x[2], x[3], x[4 + (imm & 3)], x[4 + ((imm >> 2) & 3)], x[4 + ((imm >> 4) & 3)], x[4 + ((imm >> 6) & 3)] });
}

fn pshuflwVec(a: Vec, imm: u8) Vec {
    const x = u16s(a);
    return fromU16s(.{ x[imm & 3], x[(imm >> 2) & 3], x[(imm >> 4) & 3], x[(imm >> 6) & 3], x[4], x[5], x[6], x[7] });
}

fn shufpdVec(a: Vec, b: Vec, imm: u8) Vec {
    return .{ if (imm & 1 != 0) a[1] else a[0], if ((imm >> 1) & 1 != 0) b[1] else b[0] };
}

fn blenddVec(a: Vec, b: Vec, imm: u8) Vec {
    const x = u32s(a);
    const y = u32s(b);
    var r: [4]u32 = undefined;
    inline for (0..4) |i| r[i] = if (imm & (@as(u8, 1) << @intCast(i)) != 0) y[i] else x[i];
    return fromU32s(r);
}

fn blendpdVec(a: Vec, b: Vec, imm: u8) Vec {
    var r: [2]u64 = undefined;
    inline for (0..2) |i| r[i] = if (imm & (@as(u8, 1) << @intCast(i)) != 0) b[i] else a[i];
    return r;
}

fn blendwVec(a: Vec, b: Vec, imm: u8) Vec {
    const x = u16s(a);
    const y = u16s(b);
    var r: [8]u16 = undefined;
    inline for (0..8) |i| r[i] = if (imm & (@as(u8, 1) << @intCast(i)) != 0) y[i] else x[i];
    return fromU16s(r);
}

fn blendvpsVec(a: Vec, b: Vec, mask: Vec) Vec {
    const x = u32s(a);
    const y = u32s(b);
    const m = u32s(mask);
    var r: [4]u32 = undefined;
    inline for (0..4) |i| r[i] = if (m[i] & 0x8000_0000 != 0) y[i] else x[i];
    return fromU32s(r);
}

fn blendvpdVec(a: Vec, b: Vec, mask: Vec) Vec {
    var r: [2]u64 = undefined;
    inline for (0..2) |i| r[i] = if (mask[i] & 0x8000_0000_0000_0000 != 0) b[i] else a[i];
    return r;
}

fn permilpsImmVec(a: Vec, imm: u8) Vec {
    const x = u32s(a);
    return fromU32s(.{ x[imm & 3], x[(imm >> 2) & 3], x[(imm >> 4) & 3], x[(imm >> 6) & 3] });
}

fn permilpdImmVec(a: Vec, imm: u8) Vec {
    return .{ if (imm & 1 != 0) a[1] else a[0], if ((imm >> 1) & 1 != 0) a[1] else a[0] };
}

fn permilpsVarVec(a: Vec, ctrl: Vec) Vec {
    const x = u32s(a);
    const c = u32s(ctrl);
    var r: [4]u32 = undefined;
    inline for (0..4) |i| r[i] = x[c[i] & 3];
    return fromU32s(r);
}

fn permilpdVarVec(a: Vec, ctrl: Vec) Vec {
    var r: [2]u64 = undefined;
    // The per-qword selector is bit 1 of the control element.
    inline for (0..2) |i| r[i] = if (ctrl[i] & 2 != 0) a[1] else a[0];
    return r;
}

fn byteShiftVec(v: Vec, n: u32, left: bool) Vec {
    if (n >= 16) return .{ 0, 0 };
    const b: u32 = n * 8;
    if (b == 0) return v;
    if (left) return if (b < 64)
        .{ v[0] << @intCast(b), (v[1] << @intCast(b)) | (v[0] >> @intCast(64 - b)) }
    else
        .{ 0, v[0] << @intCast(b - 64) };
    return if (b < 64)
        .{ (v[0] >> @intCast(b)) | (v[1] << @intCast(64 - b)), v[1] >> @intCast(b) }
    else
        .{ v[1] >> @intCast(b - 64), 0 };
}

inline fn shiftSseOf(sub: decode.Avx) Sse {
    return switch (sub) {
        .vpsllw => .psllw,
        .vpslld => .pslld,
        .vpsllq => .psllq,
        .vpsrlw => .psrlw,
        .vpsrld => .psrld,
        .vpsrlq => .psrlq,
        .vpsraw => .psraw,
        else => .psrad,
    };
}

inline fn pmovSseOf(sub: decode.Avx) Sse {
    return switch (sub) {
        .vpmovsxbw => .pmovsxbw,
        .vpmovsxbd => .pmovsxbd,
        .vpmovsxbq => .pmovsxbq,
        .vpmovsxwd => .pmovsxwd,
        .vpmovsxwq => .pmovsxwq,
        .vpmovsxdq => .pmovsxdq,
        .vpmovzxbw => .pmovzxbw,
        .vpmovzxbd => .pmovzxbd,
        .vpmovzxbq => .pmovzxbq,
        .vpmovzxwd => .pmovzxwd,
        .vpmovzxwq => .pmovzxwq,
        else => .pmovzxdq,
    };
}

inline fn pmovInBytes(sub: decode.Avx) u32 {
    return switch (sub) {
        .vpmovsxbw, .vpmovzxbw, .vpmovsxwd, .vpmovzxwd, .vpmovsxdq, .vpmovzxdq => 8,
        .vpmovsxbd, .vpmovzxbd, .vpmovsxwq, .vpmovzxwq => 4,
        else => 2,
    };
}

fn avxReadSized(s: St, ins: *const Insn, sz: u8) Error!Vec {
    if (sz == 16) return common.readMem128(s, eaOf(s, ins), ins.pfx.seg);
    return .{ try common.readMem(s, eaOf(s, ins), sz, ins.pfx.seg), 0 };
}

fn vecShiftBytes(v: Vec, off: u32) Vec {
    const b: [16]u8 = @bitCast(v);
    var r: [16]u8 = undefined;
    var i: u32 = 0;
    while (i < 16) : (i += 1) r[i] = if (i + off < 16) b[i + off] else 0;
    return @bitCast(r);
}

// ---- AVX/AVX2 scalar and packed floating point (Stage AVX-3) ----------------

/// Exact packed F32 lane: RC, DAZ, DE, FTZ, and sticky flags, matching
/// the scalar path. `op`: 0 add, 1 sub, 2 mul, 3 div, 4 min, 5 max, 6 sqrt.
/// x86 NaN propagation for packed arithmetic/sqrt: prefer SRC1's quieted
/// NaN, then SRC2's, and use the negative "real indefinite" QNaN for
/// invalid operations that have no NaN operand.
fn f32NanPost(op: u8, ab: u32, bb: u32, res: u32) u32 {
    if (op == 6) {
        if (nanF32(bb)) return bb | 0x0040_0000;
        if (nanF32(res)) return 0xffc0_0000;
        return res;
    }
    if (nanF32(ab)) return ab | 0x0040_0000;
    if (nanF32(bb)) return bb | 0x0040_0000;
    if (nanF32(res)) return 0xffc0_0000;
    return res;
}

fn f64NanPost(op: u8, ab: u64, bb: u64, res: u64) u64 {
    if (op == 6) {
        if (nanF64(bb)) return bb | 0x0008_0000_0000_0000;
        if (nanF64(res)) return 0xfff8_0000_0000_0000;
        return res;
    }
    if (nanF64(ab)) return ab | 0x0008_0000_0000_0000;
    if (nanF64(bb)) return bb | 0x0008_0000_0000_0000;
    if (nanF64(res)) return 0xfff8_0000_0000_0000;
    return res;
}

fn fp32LaneExact(r: *Regs, op: u8, ab: u32, bb: u32) u32 {
    const daz = r.mxcsr & 0x40 != 0;
    const a0 = dazF32(ab, r);
    const b0 = dazF32(bb, r);
    if (op == 4 or op == 5) {
        if (!daz and (denormF32(ab) or denormF32(bb)) and
            !nanF32(ab) and !nanF32(bb)) r.mxcsr |= 0x02;
        const res = if (op == 4)
            @as(u32, @bitCast(minx(@as(f32, @bitCast(a0)), @as(f32, @bitCast(b0)))))
        else
            @as(u32, @bitCast(maxx(@as(f32, @bitCast(a0)), @as(f32, @bitCast(b0)))));
        if (nanF32(ab) or nanF32(bb)) r.mxcsr |= 0x01;
        return res;
    }
    const den = if (op == 6) denormF32(bb) else (denormF32(ab) or denormF32(bb));
    if (!daz and den and !(if (op == 6) nanF32(bb) else (nanF32(ab) or nanF32(bb))) and
        !(op == 3 and (bb & 0x7fff_ffff) == 0)) r.mxcsr |= 0x02;
    var f: u32 = 0;
    const rm = mxcsrRm(r);
    const res = switch (op) {
        0 => fpu.F32.add(a0, b0, rm, &f),
        1 => fpu.F32.sub(a0, b0, rm, &f),
        2 => fpu.F32.mul(a0, b0, rm, &f),
        3 => fpu.F32.div(a0, b0, rm, &f),
        else => fpu.F32.sqrt(b0, rm, &f),
    };
    mxcsrFlags(r, f);
    var out = res;
    if (r.mxcsr & 0x8000 != 0 and denormF32(out)) {
        out &= 0x8000_0000;
        r.mxcsr |= 0x30;
    }
    return f32NanPost(op, ab, bb, out);
}

fn fp64LaneExact(r: *Regs, op: u8, ab: u64, bb: u64) u64 {
    const daz = r.mxcsr & 0x40 != 0;
    const a0 = dazF64(ab, r);
    const b0 = dazF64(bb, r);
    if (op == 4 or op == 5) {
        if (!daz and (denormF64(ab) or denormF64(bb)) and
            !nanF64(ab) and !nanF64(bb)) r.mxcsr |= 0x02;
        const res = if (op == 4)
            @as(u64, @bitCast(minxD(@as(f64, @bitCast(a0)), @as(f64, @bitCast(b0)))))
        else
            @as(u64, @bitCast(maxxD(@as(f64, @bitCast(a0)), @as(f64, @bitCast(b0)))));
        if (nanF64(ab) or nanF64(bb)) r.mxcsr |= 0x01;
        return res;
    }
    const den = if (op == 6) denormF64(bb) else (denormF64(ab) or denormF64(bb));
    if (!daz and den and !(if (op == 6) nanF64(bb) else (nanF64(ab) or nanF64(bb))) and
        !(op == 3 and (bb << 1) == 0)) r.mxcsr |= 0x02;
    var f: u32 = 0;
    const rm = mxcsrRm(r);
    const res = switch (op) {
        0 => fpu.F64.add(a0, b0, rm, &f),
        1 => fpu.F64.sub(a0, b0, rm, &f),
        2 => fpu.F64.mul(a0, b0, rm, &f),
        3 => fpu.F64.div(a0, b0, rm, &f),
        else => fpu.F64.sqrt(b0, rm, &f),
    };
    mxcsrFlags(r, f);
    var out = res;
    if (r.mxcsr & 0x8000 != 0 and denormF64(out)) {
        out &= 0x8000_0000_0000_0000;
        r.mxcsr |= 0x30;
    }
    return f64NanPost(op, ab, bb, out);
}

fn cmp32LaneExact(r: *Regs, pred: u8, ab: u32, bb: u32) bool {
    const daz = r.mxcsr & 0x40 != 0;
    const a0 = dazF32(ab, r);
    const b0 = dazF32(bb, r);
    if (!daz and (denormF32(ab) or denormF32(bb)) and !nanF32(ab) and !nanF32(bb))
        r.mxcsr |= 0x02;
    const p = pred & 7;
    const sig = p == 1 or p == 2 or p == 5 or p == 6;
    if (snanF32(ab) or snanF32(bb) or ((nanF32(ab) or nanF32(bb)) and sig))
        r.mxcsr |= 0x01;
    return cmpF32(pred, @bitCast(a0), @bitCast(b0));
}

fn cmp64LaneExact(r: *Regs, pred: u8, ab: u64, bb: u64) bool {
    const daz = r.mxcsr & 0x40 != 0;
    const a0 = dazF64(ab, r);
    const b0 = dazF64(bb, r);
    if (!daz and (denormF64(ab) or denormF64(bb)) and !nanF64(ab) and !nanF64(bb))
        r.mxcsr |= 0x02;
    const p = pred & 7;
    const sig = p == 1 or p == 2 or p == 5 or p == 6;
    if (snanF64(ab) or snanF64(bb) or ((nanF64(ab) or nanF64(bb)) and sig))
        r.mxcsr |= 0x01;
    return cmpF64(pred, @bitCast(a0), @bitCast(b0)) != 0;
}

fn vf32Op(op: u8, x: f32, y: f32) f32 {
    return switch (op) {
        0 => x + y,
        1 => x - y,
        2 => x * y,
        3 => x / y,
        4 => minx(x, y),
        5 => maxx(x, y),
        6 => @sqrt(y),
        7 => @as(f32, 1.0) / y,
        else => @as(f32, 1.0) / @sqrt(y),
    };
}

fn vf64Op(op: u8, x: f64, y: f64) f64 {
    return switch (op) {
        0 => x + y,
        1 => x - y,
        2 => x * y,
        3 => x / y,
        4 => minxD(x, y),
        5 => maxxD(x, y),
        6 => @sqrt(y),
        else => @as(f64, 1.0) / y,
    };
}

fn vf32Lane(r: *Regs, op: u8, a: Vec, b: Vec) Vec {
    const x = u32s(a);
    const y = u32s(b);
    var out: [4]u32 = undefined;
    inline for (0..4) |i| {
        out[i] = if (op <= 6)
            fp32LaneExact(r, op, x[i], y[i])
        else
            @bitCast(vf32Op(op, @bitCast(x[i]), @bitCast(y[i])));
    }
    return fromU32s(out);
}

fn vf64Lane(r: *Regs, op: u8, a: Vec, b: Vec) Vec {
    var out: [2]u64 = undefined;
    inline for (0..2) |i| {
        out[i] = if (op <= 6)
            fp64LaneExact(r, op, a[i], b[i])
        else
            @bitCast(vf64Op(op, @bitCast(a[i]), @bitCast(b[i])));
    }
    return out;
}

fn avxUnpck(sub: decode.Avx, a: Vec, b: Vec) Vec {
    return switch (sub) {
        .vunpcklps => blk: {
            const x = u32s(a);
            const y = u32s(b);
            break :blk fromU32s(.{ x[0], y[0], x[1], y[1] });
        },
        .vunpckhps => blk: {
            const x = u32s(a);
            const y = u32s(b);
            break :blk fromU32s(.{ x[2], y[2], x[3], y[3] });
        },
        .vunpcklpd => .{ a[0], b[0] },
        else => .{ a[1], b[1] },
    };
}

fn dppsVec(r: *Regs, a: Vec, b: Vec, imm: u8) Vec {
    const x = u32s(a);
    const y = u32s(b);
    var t: [4]u32 = .{ 0, 0, 0, 0 };
    inline for (0..4) |i| {
        if (imm & (@as(u8, 0x10) << @intCast(i)) != 0)
            t[i] = fp32LaneExact(r, 2, x[i], y[i]);
    }
    const s0 = fp32LaneExact(r, 0, t[0], t[1]);
    const s1 = fp32LaneExact(r, 0, t[2], t[3]);
    const sum = fp32LaneExact(r, 0, s0, s1);
    var out: [4]u32 = undefined;
    inline for (0..4) |i| out[i] = if (imm & (@as(u8, 1) << @intCast(i)) != 0) sum else 0;
    return fromU32s(out);
}

fn dppdVec(r: *Regs, a: Vec, b: Vec, imm: u8) Vec {
    const t0: u64 = if (imm & 0x10 != 0) fp64LaneExact(r, 2, a[0], b[0]) else 0;
    const t1: u64 = if (imm & 0x20 != 0) fp64LaneExact(r, 2, a[1], b[1]) else 0;
    const sum = fp64LaneExact(r, 0, t0, t1);
    return .{
        if (imm & 1 != 0) sum else 0,
        if (imm & 2 != 0) sum else 0,
    };
}

fn avxCmpBase(rel: u3, a: f64, b: f64) bool {
    return switch (rel) {
        0 => a == b,
        1 => a < b,
        2 => a <= b,
        3 => false,
        4 => a != b,
        5 => !(a < b),
        6 => !(a <= b),
        else => true,
    };
}

/// True when the predicate's result is true for an unordered (NaN) input.
fn avxCmpUnordered(pred: u8) bool {
    return switch (pred) {
        3, 4, 5, 6, 8, 9, 10, 15, 19, 20, 21, 22, 24, 25, 26, 31 => true,
        else => false,
    };
}

/// True when the predicate signals invalid on any NaN (not just SNaN).
fn avxCmpSignaling(pred: u8) bool {
    return switch (pred) {
        1, 2, 5, 6, 9, 10, 13, 14, 16, 19, 20, 23, 24, 27, 28, 31 => true,
        else => false,
    };
}

fn avxCmpResult(pred: u8, a: f64, b: f64) bool {
    if (std.math.isNan(a) or std.math.isNan(b)) return avxCmpUnordered(pred);
    return avxCmpBase(@intCast(pred & 7), a, b);
}

fn avxScalarCmp(s: St, pred: u8, sd: bool, a: Ymm, bbits: u64) Vec {
    const daz = s.r.mxcsr & 0x40 != 0;
    if (!sd) {
        const ab: u32 = @truncate(a[0]);
        const bb: u32 = @truncate(bbits);
        setDe(s.r, !daz and (denormF32(ab) or denormF32(bb)) and !nanF32(ab) and !nanF32(bb));
        if (snanF32(ab) or snanF32(bb) or
            (avxCmpSignaling(pred) and (nanF32(ab) or nanF32(bb)))) s.r.mxcsr |= 0x01;
        const a0 = dazF32(ab, s.r);
        const b0 = dazF32(bb, s.r);
        const on = avxCmpResult(pred, @as(f64, @as(f32, @bitCast(a0))), @as(f64, @as(f32, @bitCast(b0))));
        const mask: u64 = if (on) 0xffff_ffff else 0;
        return .{ (a[0] & ~@as(u64, 0xffff_ffff)) | mask, a[1] };
    }
    const ab = a[0];
    const bb = bbits;
    setDe(s.r, !daz and (denormF64(ab) or denormF64(bb)) and !nanF64(ab) and !nanF64(bb));
    if (snanF64(ab) or snanF64(bb) or
        (avxCmpSignaling(pred) and (nanF64(ab) or nanF64(bb)))) s.r.mxcsr |= 0x01;
    const a0 = dazF64(ab, s.r);
    const b0 = dazF64(bb, s.r);
    const on = avxCmpResult(pred, @as(f64, @bitCast(a0)), @as(f64, @bitCast(b0)));
    return .{ if (on) ~@as(u64, 0) else 0, a[1] };
}

fn avxPackedCmp32(s: St, pred: u8, a: Vec, b: Vec) Vec {
    const x = u32s(a);
    const y = u32s(b);
    var r: [4]u32 = undefined;
    inline for (0..4) |i| {
        if (snanF32(x[i]) or snanF32(y[i]) or
            (avxCmpSignaling(pred) and (nanF32(x[i]) or nanF32(y[i])))) s.r.mxcsr |= 0x01;
        const xa = dazF32(x[i], s.r);
        const ya = dazF32(y[i], s.r);
        const on = avxCmpResult(pred, @as(f64, @as(f32, @bitCast(xa))), @as(f64, @as(f32, @bitCast(ya))));
        r[i] = if (on) 0xffff_ffff else 0;
    }
    return fromU32s(r);
}

fn avxPackedCmp64(s: St, pred: u8, a: Vec, b: Vec) Vec {
    var r: [2]u64 = undefined;
    inline for (0..2) |i| {
        if (snanF64(a[i]) or snanF64(b[i]) or
            (avxCmpSignaling(pred) and (nanF64(a[i]) or nanF64(b[i])))) s.r.mxcsr |= 0x01;
        const xa = dazF64(a[i], s.r);
        const ya = dazF64(b[i], s.r);
        const on = avxCmpResult(pred, @as(f64, @bitCast(xa)), @as(f64, @bitCast(ya)));
        r[i] = if (on) ~@as(u64, 0) else 0;
    }
    return r;
}

fn avxScalarExec(s: St, op: u8, sd: bool, a: Ymm, bbits: u64) Vec {
    const daz = s.r.mxcsr & 0x40 != 0;
    if (!sd) {
        const ab: u32 = @truncate(a[0]);
        const bb: u32 = @truncate(bbits);
        const a0 = dazF32(ab, s.r);
        const b0 = dazF32(bb, s.r);
        const den = if (op == 6) denormF32(bb) else denormF32(ab) or denormF32(bb);
        setDe(s.r, !daz and den and
            !(if (op == 6) nanF32(bb) else nanF32(ab) or nanF32(bb)) and
            !(op == 3 and (bb & 0x7fff_ffff) == 0));
        var fl: u32 = 0;
        const rm = mxcsrRm(s.r);
        var res: u32 = switch (op) {
            0 => fpu.F32.add(a0, b0, rm, &fl),
            1 => fpu.F32.sub(a0, b0, rm, &fl),
            2 => fpu.F32.mul(a0, b0, rm, &fl),
            3 => fpu.F32.div(a0, b0, rm, &fl),
            4 => @bitCast(minx(@bitCast(a0), @bitCast(b0))),
            5 => @bitCast(maxx(@bitCast(a0), @bitCast(b0))),
            6 => fpu.F32.sqrt(b0, rm, &fl),
            7 => @bitCast(@as(f32, 1.0) / @as(f32, @bitCast(b0))),
            else => @bitCast(@as(f32, 1.0) / @sqrt(@as(f32, @bitCast(b0)))),
        };
        if ((op == 4 or op == 5) and (nanF32(ab) or nanF32(bb))) s.r.mxcsr |= 0x01;
        mxcsrFlags(s.r, fl);
        if (op != 4 and op != 5) res = ftzF32(res, s.r);
        return .{ (a[0] & ~@as(u64, 0xffff_ffff)) | @as(u64, res), a[1] };
    }
    const ab = a[0];
    const bb = bbits;
    const a0 = dazF64(ab, s.r);
    const b0 = dazF64(bb, s.r);
    const den = if (op == 6) denormF64(bb) else denormF64(ab) or denormF64(bb);
    setDe(s.r, !daz and den and
        !(if (op == 6) nanF64(bb) else nanF64(ab) or nanF64(bb)) and
        !(op == 3 and (bb << 1) == 0));
    var fl: u32 = 0;
    const rm = mxcsrRm(s.r);
    var res: u64 = switch (op) {
        0 => fpu.F64.add(a0, b0, rm, &fl),
        1 => fpu.F64.sub(a0, b0, rm, &fl),
        2 => fpu.F64.mul(a0, b0, rm, &fl),
        3 => fpu.F64.div(a0, b0, rm, &fl),
        4 => @bitCast(minxD(@bitCast(a0), @bitCast(b0))),
        5 => @bitCast(maxxD(@bitCast(a0), @bitCast(b0))),
        else => fpu.F64.sqrt(b0, rm, &fl),
    };
    if ((op == 4 or op == 5) and (nanF64(ab) or nanF64(bb))) s.r.mxcsr |= 0x01;
    mxcsrFlags(s.r, fl);
    if (op != 4 and op != 5) res = ftzF64(res, s.r);
    return .{ res, a[1] };
}

fn varShift32(op: u8, v: Vec, c: Vec) Vec {
    const x = u32s(v);
    const n = u32s(c);
    var r: [4]u32 = undefined;
    inline for (0..4) |i| {
        const cnt = n[i];
        r[i] = switch (op) {
            0 => if (cnt >= 32) 0 else x[i] << @intCast(cnt),
            1 => if (cnt >= 32) 0 else x[i] >> @intCast(cnt),
            else => blk: {
                const sx: i32 = @bitCast(x[i]);
                break :blk @bitCast(if (cnt >= 32)
                    (if (sx < 0) @as(i32, -1) else 0)
                else
                    sx >> @intCast(cnt));
            },
        };
    }
    return fromU32s(r);
}

fn varShift64(op: u8, v: Vec, c: Vec) Vec {
    var r: [2]u64 = undefined;
    inline for (0..2) |i| {
        const cnt = c[i];
        r[i] = switch (op) {
            0 => if (cnt >= 64) 0 else v[i] << @intCast(cnt),
            else => if (cnt >= 64) 0 else v[i] >> @intCast(cnt),
        };
    }
    return r;
}

fn fma32(kind: u8, order: u8, d: u32, a: u32, b: u32, rm: u32, fl: *u32) u32 {
    var ma: u32 = undefined;
    var mb: u32 = undefined;
    var add: u32 = undefined;
    switch (order) {
        0 => {
            ma = d;
            mb = b;
            add = a;
        },
        1 => {
            ma = a;
            mb = d;
            add = b;
        },
        else => {
            ma = a;
            mb = b;
            add = d;
        },
    }
    switch (kind) {
        0 => {},
        1 => add ^= 0x8000_0000,
        2 => ma ^= 0x8000_0000,
        else => {
            ma ^= 0x8000_0000;
            add ^= 0x8000_0000;
        },
    }
    return fpu.F32.fma(ma, mb, add, rm, fl);
}

fn fma64(kind: u8, order: u8, d: u64, a: u64, b: u64, rm: u32, fl: *u32) u64 {
    var ma: u64 = undefined;
    var mb: u64 = undefined;
    var add: u64 = undefined;
    switch (order) {
        0 => {
            ma = d;
            mb = b;
            add = a;
        },
        1 => {
            ma = a;
            mb = d;
            add = b;
        },
        else => {
            ma = a;
            mb = b;
            add = d;
        },
    }
    switch (kind) {
        0 => {},
        1 => add ^= 0x8000_0000_0000_0000,
        2 => ma ^= 0x8000_0000_0000_0000,
        else => {
            ma ^= 0x8000_0000_0000_0000;
            add ^= 0x8000_0000_0000_0000;
        },
    }
    return fpu.F64.fma(ma, mb, add, rm, fl);
}

fn fma32Lane(kind: u8, order: u8, d: Vec, a: Vec, b: Vec, s: St, fl: *u32) Vec {
    const dd = u32s(d);
    const aa = u32s(a);
    const bb = u32s(b);
    const rm = mxcsrRm(s.r);
    const daz = s.r.mxcsr & 0x40 != 0;
    _ = daz;
    var r: [4]u32 = undefined;
    inline for (0..4) |i| {
        var f: u32 = 0;
        const res = fma32(kind, order, dazF32(dd[i], s.r), dazF32(aa[i], s.r), dazF32(bb[i], s.r), rm, &f);
        fl.* |= f;
        r[i] = ftzF32(res, s.r);
    }
    return fromU32s(r);
}

fn fma64Lane(kind: u8, order: u8, d: Vec, a: Vec, b: Vec, s: St, fl: *u32) Vec {
    const dd = u64s2(d);
    const aa = u64s2(a);
    const bb = u64s2(b);
    const rm = mxcsrRm(s.r);
    var r: [2]u64 = undefined;
    inline for (0..2) |i| {
        var f: u32 = 0;
        const res = fma64(kind, order, dazF64(dd[i], s.r), dazF64(aa[i], s.r), dazF64(bb[i], s.r), rm, &f);
        fl.* |= f;
        r[i] = ftzF64(res, s.r);
    }
    return r;
}

inline fn u64s2(v: Vec) [2]u64 {
    return .{ v[0], v[1] };
}

const CvtRes = struct { out: Ymm, whi: bool };

fn avxCvtPackedCompute(s: St, form: u8, hi: bool, src: Ymm, fl: *u32) CvtRes {
    // VEX form -> the shared packed-conversion form used by evex2Cvt.
    const cf: u8 = switch (form) {
        0 => 0, // VCVTDQ2PS
        1 => 1, // VCVTPS2DQ
        2 => 2, // VCVTTPS2DQ
        3 => 4, // VCVTPS2PD
        4 => 3, // VCVTPD2PS
        5 => 27, // VCVTDQ2PD
        6 => 5, // VCVTPD2DQ
        else => 6, // VCVTTPD2DQ
    };
    const src_e = cvtSrcElem(cf);
    const dst_e = cvtDstElem(cf);
    const mx: u8 = if (src_e > dst_e) src_e else dst_e;
    const n: u32 = (@as(u32, 16) << @intFromBool(hi)) / mx;
    const rm = if (cf == 2 or cf == 6) fpu.RTZ else mxcsrRm(s.r);
    const sd: [8]u64 = .{ src[0], src[1], src[2], src[3], 0, 0, 0, 0 };
    var out: [8]u64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        lanePut(&out, i, dst_e, cvtLane(s, cf, laneGet(sd, i, src_e), rm, false, fl));
    }
    // Forms whose destination is the low xmm never write the upper half.
    const whi = if (form == 4 or form == 6 or form == 7) false else hi;
    return .{ .out = .{ out[0], out[1], out[2], out[3] }, .whi = whi };
}

fn mpsadbwVec(a: Vec, b: Vec, imm: u8) Vec {
    const x = u8s(a);
    const y = u8s(b);
    const src_off: u32 = @as(u32, imm & 3) * 4;
    const dst_off: u32 = @as(u32, (imm >> 2) & 1) * 4;
    var r: [8]u16 = undefined;
    inline for (0..8) |i| {
        var sum: u16 = 0;
        inline for (0..4) |j| {
            const av: i16 = x[dst_off + i + j];
            const bv: i16 = y[src_off + j];
            sum += @intCast(@abs(av - bv));
        }
        r[i] = sum;
    }
    return fromU16s(r);
}

fn avxHoriz(sub: decode.Avx, a: Vec, b: Vec) Vec {
    if (sub == .vaddsubps) {
        const x = f32s(a);
        const y = f32s(b);
        return fromF32s(.{ x[0] - y[0], x[1] + y[1], x[2] - y[2], x[3] + y[3] });
    }
    if (sub == .vaddsubpd) {
        const x = f64s(a);
        const y = f64s(b);
        return fromF64s(.{ x[0] - y[0], x[1] + y[1] });
    }
    const ps = sub == .vhaddps or sub == .vhsubps;
    const add = sub == .vhaddps or sub == .vhaddpd;
    if (ps) {
        const x = f32s(a);
        const y = f32s(b);
        var r: [4]f32 = undefined;
        r[0] = if (add) x[0] + x[1] else x[0] - x[1];
        r[1] = if (add) x[2] + x[3] else x[2] - x[3];
        r[2] = if (add) y[0] + y[1] else y[0] - y[1];
        r[3] = if (add) y[2] + y[3] else y[2] - y[3];
        return fromF32s(r);
    }
    const x = f64s(a);
    const y = f64s(b);
    return fromF64s(.{
        if (add) x[0] + x[1] else x[0] - x[1],
        if (add) y[0] + y[1] else y[0] - y[1],
    });
}

fn avxMovDup(sub: decode.Avx, v: Vec) Vec {
    if (sub == .vmovsldup) {
        const x = u32s(v);
        return fromU32s(.{ x[0], x[0], x[2], x[2] });
    }
    if (sub == .vmovshdup) {
        const x = u32s(v);
        return fromU32s(.{ x[1], x[1], x[3], x[3] });
    }
    return .{ v[0], v[0] };
}

// ---- SHA1/SHA256 extensions ------------------------------------------------------

inline fn ror32(x: u32, n: u5) u32 {
    return (x >> n) | (x << @intCast(32 - @as(u32, n)));
}
inline fn rol32(x: u32, n: u5) u32 {
    return (x << n) | (x >> @intCast(32 - @as(u32, n)));
}

fn sha1F(round: u2, b: u32, c: u32, d: u32) u32 {
    return switch (round) {
        0 => (b & c) | (~b & d),
        1 => b ^ c ^ d,
        2 => (b & c) | (b & d) | (c & d),
        else => b ^ c ^ d,
    };
}
fn sha1K(round: u2) u32 {
    return switch (round) {
        0 => 0x5a82_7999,
        1 => 0x6ed9_eba1,
        2 => 0x8f1b_bcdc,
        else => 0xca62_c1d6,
    };
}
fn sha256Ch(x: u32, y: u32, z: u32) u32 {
    return (x & y) ^ (~x & z);
}
fn sha256Maj(x: u32, y: u32, z: u32) u32 {
    return (x & y) ^ (x & z) ^ (y & z);
}
fn sha256Sig0(x: u32) u32 {
    return ror32(x, 2) ^ ror32(x, 13) ^ ror32(x, 22);
}
fn sha256Sig1(x: u32) u32 {
    return ror32(x, 6) ^ ror32(x, 11) ^ ror32(x, 25);
}
fn sha256Small0(x: u32) u32 {
    return ror32(x, 7) ^ ror32(x, 18) ^ (x >> 3);
}
fn sha256Small1(x: u32) u32 {
    return ror32(x, 17) ^ ror32(x, 19) ^ (x >> 10);
}

fn shaOp(s: St, ins: *const Insn) Error!Exit {
    const r = s.r;
    const dst = &r.xmm[ins.reg];
    const src = if (ins.mem) try common.readMem128(s, eaOf(s, ins), ins.pfx.seg) else r.xmm[ins.rm];
    const x = u32s(dst.*);
    const y = u32s(src);
    const sub: decode.Sha = @enumFromInt(ins.aux);
    switch (sub) {
        .sha1rnds4 => {
            const round: u2 = @intCast(ins.imm & 3);
            const k = sha1K(round);
            const w = [4]u32{ y[3], y[2], y[1], y[0] };
            var a = x[3];
            var b = x[2];
            var c = x[1];
            var d = x[0];
            var e: u32 = 0;
            inline for (0..4) |i| {
                const t = sha1F(round, b, c, d) +% rol32(a, 5) +% w[i] +% e +% k;
                e = d;
                d = c;
                c = rol32(b, 30);
                b = a;
                a = t;
            }
            dst.* = fromU32s(.{ d, c, b, a });
        },
        .sha1nexte => {
            const t = rol32(x[3], 30);
            dst.* = fromU32s(.{ y[0], y[1], y[2], y[3] +% t });
        },
        .sha1msg1 => {
            dst.* = fromU32s(.{ y[2] ^ x[0], y[3] ^ x[1], x[0] ^ x[2], x[1] ^ x[3] });
        },
        .sha1msg2 => {
            const w16 = rol32(x[3] ^ y[2], 1);
            const w17 = rol32(x[2] ^ y[1], 1);
            const w18 = rol32(x[1] ^ y[0], 1);
            const w19 = rol32(x[0] ^ w16, 1);
            dst.* = fromU32s(.{ w19, w18, w17, w16 });
        },
        .sha256msg1 => {
            dst.* = fromU32s(.{
                x[0] +% sha256Small0(x[1]),
                x[1] +% sha256Small0(x[2]),
                x[2] +% sha256Small0(x[3]),
                x[3] +% sha256Small0(y[0]),
            });
        },
        .sha256msg2 => {
            const w16 = x[0] +% sha256Small1(y[2]);
            const w17 = x[1] +% sha256Small1(y[3]);
            const w18 = x[2] +% sha256Small1(w16);
            const w19 = x[3] +% sha256Small1(w17);
            dst.* = fromU32s(.{ w16, w17, w18, w19 });
        },
        .sha256rnds2 => {
            const z = u32s(r.xmm[0]);
            var a = y[3];
            var b = y[2];
            var c = x[3];
            var d = x[2];
            var e = y[1];
            var f = y[0];
            var g = x[1];
            var h = x[0];
            inline for (0..2) |i| {
                const t1 = h +% sha256Sig1(e) +% sha256Ch(e, f, g) +% z[i];
                const t2 = sha256Sig0(a) +% sha256Maj(a, b, c);
                const na = t1 +% t2;
                const ne = d +% t1;
                h = g;
                g = f;
                f = e;
                e = ne;
                d = c;
                c = b;
                b = a;
                a = na;
            }
            dst.* = fromU32s(.{ f, e, b, a });
        },
    }
    return .next;
}

// ---- GFNI ------------------------------------------------------------------------

fn gfMul(a: u8, b: u8) u8 {
    var x = a;
    var y = b;
    var p: u8 = 0;
    var i: u4 = 0;
    while (i < 8) : (i += 1) {
        if (y & 1 != 0) p ^= x;
        const hi = x & 0x80;
        x <<= 1;
        if (hi != 0) x ^= 0x1b;
        y >>= 1;
    }
    return p;
}

fn gfInv(a: u8) u8 {
    if (a == 0) return 0;
    var r: u8 = 1;
    var base = a;
    var e: u8 = 254;
    while (e != 0) : (e >>= 1) {
        if (e & 1 != 0) r = gfMul(r, base);
        base = gfMul(base, base);
    }
    return r;
}

inline fn parity8(v: u8) u8 {
    return @intCast(@popCount(v) & 1);
}

fn gfAffine(q: u64, x: u8, imm: u8) u8 {
    var out: u8 = 0;
    inline for (0..8) |i| {
        const mb: u8 = @truncate(q >> @intCast(8 * (7 - i)));
        out |= parity8(mb & x) << @intCast(i);
    }
    return out ^ imm;
}

fn gfniLane(sub: decode.Gfni, x: Vec, mat: Vec, imm: u8) Vec {
    var out: [2]u64 = undefined;
    inline for (0..2) |j| {
        const mq = mat[j];
        var oq: u64 = 0;
        inline for (0..8) |b| {
            const xb: u8 = @truncate(x[j] >> @intCast(8 * b));
            const rb: u8 = switch (sub) {
                .gf2p8mulb => gfMul(xb, @truncate(mq >> @intCast(8 * b))),
                .gf2p8affineqb => gfAffine(mq, xb, imm),
                else => gfAffine(mq, gfInv(xb), imm),
            };
            oq |= @as(u64, rb) << @intCast(8 * b);
        }
        out[j] = oq;
    }
    return out;
}

fn gfniOp(s: St, ins: *const Insn) Error!Exit {
    const r = s.r;
    const sub: decode.Gfni = @enumFromInt(ins.aux);
    const imm: u8 = @truncate(ins.imm);
    if (ins.form == 0) {
        // Legacy SSE form: x is the destination, the matrix is r/m. The SSE
        // forms require a 16-byte aligned memory operand.
        if (ins.mem and eaOf(s, ins) & 15 != 0) return common.misaligned(s, eaOf(s, ins));
        const dst = &r.xmm[ins.reg];
        const src = if (ins.mem) try common.readMem128(s, eaOf(s, ins), ins.pfx.seg) else r.xmm[ins.rm];
        dst.* = gfniLane(sub, dst.*, src, imm);
        return .next;
    }
    const hi = ins.vex_l;
    const a = ymmGet(r, ins.vvvv);
    const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
    const lo = gfniLane(sub, .{ a[0], a[1] }, .{ b[0], b[1] }, imm);
    var out: Ymm = .{ lo[0], lo[1], 0, 0 };
    if (hi) {
        const h = gfniLane(sub, .{ a[2], a[3] }, .{ b[2], b[3] }, imm);
        out[2] = h[0];
        out[3] = h[1];
    }
    ymmPut(r, ins.reg, out, hi);
    return .next;
}

// ---- ADX (ADCX/ADOX) -------------------------------------------------------------

fn adxOp(s: St, ins: *const Insn) Error!Exit {
    const sz = ins.opsz;
    const araw = common.regRead(s.r, ins.reg, sz, ins.pfx.rex != 0);
    const braw = try rmRead(s, ins, sz);
    if (sz == 4) {
        const a: u32 = @truncate(araw);
        const b: u32 = @truncate(braw);
        const carry: u32 = if (ins.form == 0)
            @intFromBool(s.r.eflags & state.CF != 0)
        else
            @intFromBool(s.r.eflags & state.OF != 0);
        const s1 = @addWithOverflow(a, b);
        const s2 = @addWithOverflow(s1[0], carry);
        const res = s2[0];
        if (ins.form == 0) {
            const co = s1[1] | s2[1];
            s.r.eflags = (s.r.eflags & ~state.CF) | (if (co != 0) state.CF else 0);
        } else {
            const ov = ((a ^ res) & (b ^ res) & 0x8000_0000) != 0;
            s.r.eflags = (s.r.eflags & ~state.OF) | (if (ov) state.OF else 0);
        }
        common.regWrite(s.r, ins.reg, 4, ins.pfx.rex != 0, res);
    } else {
        const a = araw;
        const b = braw;
        const carry: u64 = if (ins.form == 0)
            @intFromBool(s.r.eflags & state.CF != 0)
        else
            @intFromBool(s.r.eflags & state.OF != 0);
        const s1 = @addWithOverflow(a, b);
        const s2 = @addWithOverflow(s1[0], carry);
        const res = s2[0];
        if (ins.form == 0) {
            const co = s1[1] | s2[1];
            s.r.eflags = (s.r.eflags & ~state.CF) | (if (co != 0) state.CF else 0);
        } else {
            const ov = ((a ^ res) & (b ^ res) & 0x8000_0000_0000_0000) != 0;
            s.r.eflags = (s.r.eflags & ~state.OF) | (if (ov) state.OF else 0);
        }
        common.regWrite(s.r, ins.reg, 8, ins.pfx.rex != 0, res);
    }
    return .next;
}

// ---- F16C ------------------------------------------------------------------------

fn f16ToF32(h: u16, fl: *u32) u32 {
    const sign: u32 = @as(u32, h & 0x8000) << 16;
    const exp: u32 = (h >> 10) & 0x1f;
    const mant: u32 = h & 0x3ff;
    if (exp == 0) {
        if (mant == 0) return sign;
        var m = mant;
        var e: i32 = -14;
        while (m & 0x400 == 0) {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3ff;
        return sign | (@as(u32, @intCast(e + 127)) << 23) | (m << 13);
    }
    if (exp == 0x1f) {
        if (mant == 0) return sign | 0x7f80_0000;
        if (mant & 0x200 == 0) fl.* |= 0x01; // signaling NaN
        return sign | 0x7fc0_0000 | (mant << 13);
    }
    return sign | ((exp + 112) << 23) | (mant << 13);
}

fn f16RoundUp(rc: u2, neg: bool, rem: u64, half: u64, m: u32) bool {
    if (rem == 0) return false;
    return switch (rc) {
        0 => rem > half or (rem == half and (m & 1) != 0),
        1 => neg,
        2 => !neg,
        else => false,
    };
}

fn f16Overflow(sign: u16, rc: u2) u16 {
    const neg = sign != 0;
    return switch (rc) {
        0 => sign | 0x7c00,
        1 => if (neg) sign | 0x7c00 else sign | 0x7bff,
        2 => if (neg) sign | 0x7bff else sign | 0x7c00,
        else => sign | 0x7bff,
    };
}

fn f32ToF16(bits: u32, rc: u2, daz: bool, fl: *u32) u16 {
    const sign: u16 = @intCast((bits >> 16) & 0x8000);
    const exp: u32 = (bits >> 23) & 0xff;
    const mant: u32 = bits & 0x7fff_ff;
    if (exp == 0xff) {
        if (mant == 0) return sign | 0x7c00;
        if (mant & 0x40_0000 == 0) fl.* |= 0x01;
        return sign | 0x7e00;
    }
    if (exp == 0 and mant == 0) return sign;
    if (exp == 0) {
        if (daz) return sign;
        fl.* |= 0x02; // DE
        var lead: u5 = 22;
        while (mant & (@as(u32, 1) << lead) == 0) lead -= 1;
        const e: i32 = @as(i32, @intCast(lead)) - 149;
        const sig: u32 = mant << @intCast(23 - lead);
        return roundHalf(sign, e, sig, rc, fl);
    }
    const e: i32 = @as(i32, @intCast(exp)) - 127;
    const sig: u32 = mant | 0x80_0000;
    return roundHalf(sign, e, sig, rc, fl);
}

fn roundHalf(sign: u16, e: i32, sig: u32, rc: u2, fl: *u32) u16 {
    const neg = sign != 0;
    if (e >= -14) {
        var ee = e;
        var m = (sig >> 13) & 0x3ff;
        const rem: u64 = sig & 0x1fff;
        if (f16RoundUp(rc, neg, rem, 0x1000, m)) m += 1;
        if (rem != 0) fl.* |= 0x20;
        if (m >= 0x400) {
            m -= 0x400;
            ee += 1;
        }
        if (ee > 15) {
            fl.* |= 0x08 | 0x20;
            return f16Overflow(sign, rc);
        }
        return sign | (@as(u16, @intCast(ee + 15)) << 10) | @as(u16, @truncate(m));
    }
    const sh: i32 = -1 - e;
    var m: u32 = 0;
    var rem: u64 = 0;
    var half: u64 = 0;
    if (sh >= 32) {
        rem = sig;
        half = @as(u64, 1) << 40;
    } else {
        const shu: u5 = @intCast(sh);
        m = sig >> shu;
        rem = sig & ((@as(u32, 1) << shu) - 1);
        half = @as(u64, 1) << (shu - 1);
    }
    if (f16RoundUp(rc, neg, rem, half, m)) m += 1;
    if (rem != 0) fl.* |= 0x20;
    if (m >= 0x400) return sign | 0x0400;
    if (rem != 0) fl.* |= 0x10; // UE
    return sign | @as(u16, @truncate(m));
}

// ---- AVX-512 state helpers (first increment; unadvertised) -----------------------

fn zmmGet(r: *Regs, i: u5) [8]u64 {
    var v: [8]u64 = undefined;
    if (i < 16) {
        v[0] = r.xmm[i][0];
        v[1] = r.xmm[i][1];
        v[2] = r.ymm_hi[i][0];
        v[3] = r.ymm_hi[i][1];
    } else {
        const j: usize = @intCast(i - 16);
        v[0] = r.zmm16_lo[j][0];
        v[1] = r.zmm16_lo[j][1];
        v[2] = r.zmm16_hi[j][0];
        v[3] = r.zmm16_hi[j][1];
    }
    v[4] = r.zmm_hi256[i][0];
    v[5] = r.zmm_hi256[i][1];
    v[6] = r.zmm_hi384[i][0];
    v[7] = r.zmm_hi384[i][1];
    return v;
}

fn zmmPut(r: *Regs, i: u5, v: [8]u64) void {
    if (i < 16) {
        r.xmm[i] = .{ v[0], v[1] };
        r.ymm_hi[i] = .{ v[2], v[3] };
    } else {
        const j: usize = @intCast(i - 16);
        r.zmm16_lo[j] = .{ v[0], v[1] };
        r.zmm16_hi[j] = .{ v[2], v[3] };
    }
    r.zmm_hi256[i] = .{ v[4], v[5] };
    r.zmm_hi384[i] = .{ v[6], v[7] };
}

/// EVEX writes zero everything above the vector length.
fn zmmPutVl(r: *Regs, i: u5, v0: [8]u64, ll: u2) void {
    var v = v0;
    switch (ll) {
        0 => {
            for (2..8) |j| v[j] = 0;
        },
        1 => {
            for (4..8) |j| v[j] = 0;
        },
        else => {},
    }
    zmmPut(r, i, v);
}

fn evexReadZmm(s: St, ins: *const Insn) Error![8]u64 {
    const ll: u2 = @intCast(ins.evex_ll);
    if (!ins.mem) return zmmGet(s.r, @intCast(ins.evex_rm));
    const ea = eaOf(s, ins);
    const seg = ins.pfx.seg;
    var v: [8]u64 = @splat(0);
    const a = try common.readMem128(s, ea, seg);
    v[0] = a[0];
    v[1] = a[1];
    if (ll >= 1) {
        const b = try common.readMem128(s, ea + 16, seg);
        v[2] = b[0];
        v[3] = b[1];
    }
    if (ll == 2) {
        const c = try common.readMem128(s, ea + 32, seg);
        const d = try common.readMem128(s, ea + 48, seg);
        v[4] = c[0];
        v[5] = c[1];
        v[6] = d[0];
        v[7] = d[1];
    }
    return v;
}

fn evexWriteZmm(s: St, ins: *const Insn, v: [8]u64) Error!void {
    const ll: u2 = @intCast(ins.evex_ll);
    if (!ins.mem) {
        zmmPutVl(s.r, @intCast(ins.evex_rm), v, ll);
        return;
    }
    const ea = eaOf(s, ins);
    const seg = ins.pfx.seg;
    const size: u64 = switch (ll) {
        0 => 16,
        1 => 32,
        else => 64,
    };
    const va = ea +% common.segBase(s.r, seg);
    var off: u64 = 0;
    while (off < size) : (off += 8) try s.m.probe(va + off, .write);
    try common.writeMem128(s, ea, seg, .{ v[0], v[1] });
    if (ll >= 1) try common.writeMem128(s, ea + 16, seg, .{ v[2], v[3] });
    if (ll == 2) {
        try common.writeMem128(s, ea + 32, seg, .{ v[4], v[5] });
        try common.writeMem128(s, ea + 48, seg, .{ v[6], v[7] });
    }
}

fn evexVlBytes(ins: *const Insn) u32 {
    return @as(u32, 16) << @as(u5, @intCast(ins.evex_ll));
}

fn evexLanes(ins: *const Insn, elem: u8) u32 {
    return evexVlBytes(ins) / elem;
}

fn laneGet(v: [8]u64, i: u32, elem: u8) u64 {
    const per: u32 = 8 / elem;
    const sh: u6 = @intCast((i % per) * elem * 8);
    const x = v[@intCast(i / per)] >> sh;
    return switch (elem) {
        1 => x & 0xff,
        2 => x & 0xffff,
        4 => x & 0xffff_ffff,
        else => x,
    };
}

fn lanePut(v: *[8]u64, i: u32, elem: u8, x: u64) void {
    const per: u32 = 8 / elem;
    const sh: u6 = @intCast((i % per) * elem * 8);
    const m: u64 = if (elem == 8) ~@as(u64, 0) else (@as(u64, 1) << @intCast(elem * 8)) - 1;
    const idx: usize = @intCast(i / per);
    v[idx] = (v[idx] & ~(m << sh)) | ((x & m) << sh);
}

fn evexOn(r: *Regs, mask: u8, i: u32) bool {
    return mask == 0 or ((r.k[mask] >> @intCast(i)) & 1) != 0;
}

fn evexAnyOn(r: *Regs, mask: u8, n: u32) bool {
    if (mask == 0) return true;
    const m: u64 = if (n == 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(n)) - 1;
    return (r.k[mask] & m) != 0;
}

fn rmFromCode(code: u8) u32 {
    return switch (code & 3) {
        0 => fpu.RNE,
        1 => fpu.RDN,
        2 => fpu.RUP,
        else => fpu.RTZ,
    };
}

fn evexMoveExec(s: St, ins: *const Insn, load: bool) Error!Exit {
    const form = ins.form;
    const elem: u8 = switch (form) {
        0 => 1,
        1 => 2,
        2, 4, 6 => 4,
        else => 8,
    };
    const aligned = form >= 4;
    const ll: u2 = @intCast(ins.evex_ll);
    const vl = evexVlBytes(ins);
    const n = vl / elem;
    const mask = ins.evex_mask;
    const zero = ins.evex_zero;
    // Alignment is only checked when at least one element is active: a fully
    // masked access is suppressed entirely (fault suppression).
    if (aligned and ins.mem and evexAnyOn(s.r, mask, n) and
        (eaOf(s, ins) & (vl - 1)) != 0)
        return common.misaligned(s, eaOf(s, ins));
    if (load) {
        const dst: u5 = @intCast(ins.evex_reg);
        var out = zmmGet(s.r, dst);
        if (!ins.mem) {
            const src = zmmGet(s.r, @intCast(ins.evex_rm));
            if (mask == 0) {
                out = src;
            } else {
                var i: u32 = 0;
                while (i < n) : (i += 1) {
                    if (evexOn(s.r, mask, i)) {
                        lanePut(&out, i, elem, laneGet(src, i, elem));
                    } else if (zero) lanePut(&out, i, elem, 0);
                }
            }
        } else if (mask == 0) {
            out = try evexReadZmm(s, ins);
        } else {
            const ea = eaOf(s, ins);
            const seg = ins.pfx.seg;
            var i: u32 = 0;
            while (i < n) : (i += 1) {
                if (evexOn(s.r, mask, i)) {
                    lanePut(&out, i, elem, try common.readMem(s, ea +% i * elem, elem, seg));
                } else if (zero) lanePut(&out, i, elem, 0);
            }
        }
        zmmPutVl(s.r, dst, out, ll);
    } else {
        const src = zmmGet(s.r, @intCast(ins.evex_reg));
        if (!ins.mem) {
            const dst: u5 = @intCast(ins.evex_rm);
            if (mask == 0) {
                zmmPutVl(s.r, dst, src, ll);
            } else {
                var out = zmmGet(s.r, dst);
                var i: u32 = 0;
                while (i < n) : (i += 1) {
                    if (evexOn(s.r, mask, i)) {
                        lanePut(&out, i, elem, laneGet(src, i, elem));
                    } else if (zero) lanePut(&out, i, elem, 0);
                }
                zmmPutVl(s.r, dst, out, ll);
            }
        } else if (mask == 0) {
            try evexWriteZmm(s, ins, src);
        } else {
            const ea = eaOf(s, ins);
            const seg = ins.pfx.seg;
            const va = ea +% common.segBase(s.r, seg);
            // Probe every active element first so a fault leaves memory
            // unchanged; masked-off elements are never touched.
            var i: u32 = 0;
            while (i < n) : (i += 1) {
                if (evexOn(s.r, mask, i)) try s.m.probe(va +% i * elem, .write);
            }
            i = 0;
            while (i < n) : (i += 1) {
                if (evexOn(s.r, mask, i)) {
                    try common.writeMem(s, ea +% i * elem, elem, seg, laneGet(src, i, elem));
                }
            }
        }
    }
    return .next;
}

fn evexReadOperand(s: St, ins: *const Insn, elem: u8, n: u32) Error![8]u64 {
    if (!ins.mem) return zmmGet(s.r, @intCast(ins.evex_rm));
    if (ins.evex_b) {
        var v: [8]u64 = @splat(0);
        if (evexAnyOn(s.r, ins.evex_mask, n)) {
            const q = try common.readMem(s, eaOf(s, ins), elem, ins.pfx.seg);
            var i: u32 = 0;
            while (i < n) : (i += 1) lanePut(&v, i, elem, q);
        }
        return v;
    }
    if (ins.evex_mask == 0) return evexReadZmm(s, ins);
    var v: [8]u64 = @splat(0);
    const ea = eaOf(s, ins);
    const seg = ins.pfx.seg;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (evexOn(s.r, ins.evex_mask, i)) {
            lanePut(&v, i, elem, try common.readMem(s, ea +% i * elem, elem, seg));
        }
    }
    return v;
}

fn evexFpLane(s: St, form: u8, ab: u64, bb: u64, rm: u32, sae: bool, fl: *u32) u64 {
    const pd = form & 1 != 0;
    const op = form >> 1;
    if (op >= 6) { // bitwise: and, andn, or, xor
        return switch (op) {
            6 => ab & bb,
            7 => ~ab & bb,
            8 => ab | bb,
            else => ab ^ bb,
        };
    }
    const r = s.r;
    const daz = r.mxcsr & 0x40 != 0;
    if (!pd) {
        const a: u32 = @truncate(ab);
        const b: u32 = @truncate(bb);
        const a0 = dazF32(a, r);
        const b0 = dazF32(b, r);
        if (op >= 4) {
            if (!sae and !daz and (denormF32(a) or denormF32(b))) r.mxcsr |= 0x02;
            const res = if (op == 4)
                @as(u32, @bitCast(minx(@as(f32, @bitCast(a0)), @as(f32, @bitCast(b0)))))
            else
                @as(u32, @bitCast(maxx(@as(f32, @bitCast(a0)), @as(f32, @bitCast(b0)))));
            if (!sae and (nanF32(a) or nanF32(b))) r.mxcsr |= 0x01;
            return res;
        }
        if (!sae and !daz and (denormF32(a) or denormF32(b)) and
            !(nanF32(a) or nanF32(b)) and !(op == 3 and (b & 0x7fff_ffff) == 0))
            r.mxcsr |= 0x02;
        var f: u32 = 0;
        const res = switch (op) {
            0 => fpu.F32.add(a0, b0, rm, &f),
            1 => fpu.F32.sub(a0, b0, rm, &f),
            2 => fpu.F32.mul(a0, b0, rm, &f),
            else => fpu.F32.div(a0, b0, rm, &f),
        };
        fl.* |= f;
        var out = res;
        if (r.mxcsr & 0x8000 != 0 and denormF32(out)) {
            out &= 0x8000_0000;
            if (!sae) r.mxcsr |= 0x30;
        }
        return f32NanPost(op, a, b, out);
    }
    const a = ab;
    const b = bb;
    const a0 = dazF64(a, r);
    const b0 = dazF64(b, r);
    if (op >= 4) {
        if (!sae and !daz and (denormF64(a) or denormF64(b))) r.mxcsr |= 0x02;
        const res = if (op == 4)
            @as(u64, @bitCast(minxD(@as(f64, @bitCast(a0)), @as(f64, @bitCast(b0)))))
        else
            @as(u64, @bitCast(maxxD(@as(f64, @bitCast(a0)), @as(f64, @bitCast(b0)))));
        if (!sae and (nanF64(a) or nanF64(b))) r.mxcsr |= 0x01;
        return res;
    }
    if (!sae and !daz and (denormF64(a) or denormF64(b)) and
        !(nanF64(a) or nanF64(b)) and !(op == 3 and (b << 1) == 0))
        r.mxcsr |= 0x02;
    var f: u32 = 0;
    const res = switch (op) {
        0 => fpu.F64.add(a0, b0, rm, &f),
        1 => fpu.F64.sub(a0, b0, rm, &f),
        2 => fpu.F64.mul(a0, b0, rm, &f),
        else => fpu.F64.div(a0, b0, rm, &f),
    };
    fl.* |= f;
    var out = res;
    if (r.mxcsr & 0x8000 != 0 and denormF64(out)) {
        out &= 0x8000_0000_0000_0000;
        if (!sae) r.mxcsr |= 0x30;
    }
    return f64NanPost(op, a, b, out);
}

fn evexFpExec(s: St, ins: *const Insn) Error!Exit {
    const form = ins.form;
    const pd = form & 1 != 0;
    const elem: u8 = if (pd) 8 else 4;
    const n = evexLanes(ins, elem);
    const a = zmmGet(s.r, @intCast(ins.evex_v));
    const b = try evexReadOperand(s, ins, elem, n);
    const dst: u5 = @intCast(ins.evex_reg);
    var out = zmmGet(s.r, dst);
    const sae = ins.evex_b and !ins.mem;
    const rm = if (sae) rmFromCode(ins.cc) else mxcsrRm(s.r);
    var fl: u32 = 0;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, elem, 0);
            continue;
        }
        const res = evexFpLane(s, form, laneGet(a, i, elem), laneGet(b, i, elem), rm, sae, &fl);
        lanePut(&out, i, elem, res);
    }
    if (!sae) mxcsrFlags(s.r, fl);
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evexIntLane(form: u8, a: u64, b: u64, elem: u8) u64 {
    const d = elem == 4;
    return switch (form) {
        0 => @as(u32, @truncate(a)) +% @as(u32, @truncate(b)),
        1 => a +% b,
        2 => @as(u32, @truncate(a)) -% @as(u32, @truncate(b)),
        3 => a -% b,
        4 => @as(u32, @truncate(a)) & @as(u32, @truncate(b)),
        5 => a & b,
        6 => @as(u32, @truncate(a)) | @as(u32, @truncate(b)),
        7 => a | b,
        8 => @as(u32, @truncate(a)) ^ @as(u32, @truncate(b)),
        9 => a ^ b,
        10 => @as(u32, @truncate(a)) *% @as(u32, @truncate(b)),
        11 => a *% b,
        12, 13 => if (d)
            @as(u32, @bitCast(@min(@as(i32, @bitCast(@as(u32, @truncate(a)))), @as(i32, @bitCast(@as(u32, @truncate(b)))))))
        else
            @as(u64, @bitCast(@min(@as(i64, @bitCast(a)), @as(i64, @bitCast(b))))),
        14, 15 => if (d) @min(@as(u32, @truncate(a)), @as(u32, @truncate(b))) else @min(a, b),
        16, 17 => if (d)
            @as(u32, @bitCast(@max(@as(i32, @bitCast(@as(u32, @truncate(a)))), @as(i32, @bitCast(@as(u32, @truncate(b)))))))
        else
            @as(u64, @bitCast(@max(@as(i64, @bitCast(a)), @as(i64, @bitCast(b))))),
        else => if (d) @max(@as(u32, @truncate(a)), @as(u32, @truncate(b))) else @max(a, b),
    };
}

fn evexIntExec(s: St, ins: *const Insn) Error!Exit {
    const form = ins.form;
    const elem: u8 = if (form & 1 != 0) 8 else 4;
    const n = evexLanes(ins, elem);
    const a = zmmGet(s.r, @intCast(ins.evex_v));
    const b = try evexReadOperand(s, ins, elem, n);
    const dst: u5 = @intCast(ins.evex_reg);
    var out = zmmGet(s.r, dst);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, elem, 0);
            continue;
        }
        lanePut(&out, i, elem, evexIntLane(form, laneGet(a, i, elem), laneGet(b, i, elem), elem));
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evexCmpLane(form: u8, a: u64, b: u64) bool {
    return switch (form) {
        0 => @as(u32, @truncate(a)) == @as(u32, @truncate(b)),
        1 => a == b,
        2 => @as(i32, @bitCast(@as(u32, @truncate(a)))) > @as(i32, @bitCast(@as(u32, @truncate(b)))),
        else => @as(i64, @bitCast(a)) > @as(i64, @bitCast(b)),
    };
}

fn evexCmpExec(s: St, ins: *const Insn) Error!Exit {
    const form = ins.form;
    const elem: u8 = switch (form) {
        1, 3, 5, 11, 13, 15, 19, 25 => 8,
        6, 8, 16, 20, 22 => 1,
        7, 9, 17, 21, 23 => 2,
        else => 4,
    };
    const n = evexLanes(ins, elem);
    if (form >= 22) {
        const src = if (ins.mem) try evexReadZmm(s, ins) else zmmGet(s.r, @intCast(ins.evex_rm));
        var result: u64 = 0;
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if ((laneGet(src, i, elem) & signMask(elem)) != 0)
                result |= @as(u64, 1) << @intCast(i);
        }
        s.r.k[ins.evex_reg & 7] = result;
        return .next;
    }
    const a = zmmGet(s.r, @intCast(ins.evex_v));
    const b = try evexReadOperand(s, ins, elem, n);
    var result: u64 = 0;
    const sae = ins.evex_b and !ins.mem;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) continue;
        const av = laneGet(a, i, elem);
        const bv = laneGet(b, i, elem);
        const on: bool = switch (form) {
            0 => @as(u32, @truncate(av)) == @as(u32, @truncate(bv)),
            1 => av == bv,
            2 => @as(i32, @bitCast(@as(u32, @truncate(av)))) > @as(i32, @bitCast(@as(u32, @truncate(bv)))),
            3 => @as(i64, @bitCast(av)) > @as(i64, @bitCast(bv)),
            4, 5 => cmpFpLane(s, av, bv, @truncate(ins.imm & 0x1f), elem == 8, sae),
            6 => cmpInt(av, bv, 1, false, @as(u8, @truncate(ins.imm & 7))),
            7 => cmpInt(av, bv, 2, false, @as(u8, @truncate(ins.imm & 7))),
            8 => cmpInt(av, bv, 1, true, @as(u8, @truncate(ins.imm & 7))),
            9 => cmpInt(av, bv, 2, true, @as(u8, @truncate(ins.imm & 7))),
            10 => cmpInt(av, bv, 4, false, @as(u8, @truncate(ins.imm & 7))),
            11 => cmpInt(av, bv, 8, false, @as(u8, @truncate(ins.imm & 7))),
            12 => cmpInt(av, bv, 4, true, @as(u8, @truncate(ins.imm & 7))),
            13 => cmpInt(av, bv, 8, true, @as(u8, @truncate(ins.imm & 7))),
            14, 15, 16, 17 => (av & bv & elemMask(elem)) != 0,
            18, 19, 20, 21 => (av & bv & elemMask(elem)) == 0,
            22, 23, 24, 25 => (av & signMask(elem)) != 0,
            else => false,
        };
        if (on) result |= @as(u64, 1) << @intCast(i);
    }
    s.r.k[ins.evex_reg & 7] = result;
    return .next;
}

fn elemMask(elem: u8) u64 {
    return if (elem == 8) ~@as(u64, 0) else (@as(u64, 1) << @intCast(elem * 8)) - 1;
}

fn signMask(elem: u8) u64 {
    return @as(u64, 1) << @intCast(elem * 8 - 1);
}

fn cmpFpLane(s: St, av: u64, bv: u64, pred: u8, pd: bool, sae: bool) bool {
    const r = s.r;
    if (!pd) {
        const a: u32 = @truncate(av);
        const b: u32 = @truncate(bv);
        if (!sae) {
            if (!(r.mxcsr & 0x40 != 0) and (denormF32(a) or denormF32(b)) and
                !(nanF32(a) or nanF32(b))) r.mxcsr |= 0x02;
            if (snanF32(a) or snanF32(b) or
                (avxCmpSignaling(pred) and (nanF32(a) or nanF32(b)))) r.mxcsr |= 0x01;
        }
        const a0 = dazF32(a, r);
        const b0 = dazF32(b, r);
        return avxCmpResult(pred, @as(f64, @as(f32, @bitCast(a0))), @as(f64, @as(f32, @bitCast(b0))));
    }
    if (!sae) {
        if (!(r.mxcsr & 0x40 != 0) and (denormF64(av) or denormF64(bv)) and
            !(nanF64(av) or nanF64(bv))) r.mxcsr |= 0x02;
        if (snanF64(av) or snanF64(bv) or
            (avxCmpSignaling(pred) and (nanF64(av) or nanF64(bv)))) r.mxcsr |= 0x01;
    }
    const a0 = dazF64(av, r);
    const b0 = dazF64(bv, r);
    return avxCmpResult(pred, @as(f64, @bitCast(a0)), @as(f64, @bitCast(b0)));
}

fn cmpInt(av: u64, bv: u64, sz: u8, unsigned: bool, pred: u8) bool {
    if (unsigned) {
        const a = if (sz == 1) @as(u64, @as(u8, @truncate(av))) else if (sz == 2) @as(u64, @as(u16, @truncate(av))) else if (sz == 4) @as(u64, @as(u32, @truncate(av))) else av;
        const b = if (sz == 1) @as(u64, @as(u8, @truncate(bv))) else if (sz == 2) @as(u64, @as(u16, @truncate(bv))) else if (sz == 4) @as(u64, @as(u32, @truncate(bv))) else bv;
        return switch (pred) {
            0 => a == b,
            1 => a < b,
            2 => a <= b,
            3 => false,
            4 => a != b,
            5 => a >= b,
            6 => a > b,
            else => true,
        };
    }
    const a: i64 = if (sz == 1) @as(i8, @bitCast(@as(u8, @truncate(av)))) else if (sz == 2) @as(i16, @bitCast(@as(u16, @truncate(av)))) else if (sz == 4) @as(i32, @bitCast(@as(u32, @truncate(av)))) else @bitCast(av);
    const b: i64 = if (sz == 1) @as(i8, @bitCast(@as(u8, @truncate(bv)))) else if (sz == 2) @as(i16, @bitCast(@as(u16, @truncate(bv)))) else if (sz == 4) @as(i32, @bitCast(@as(u32, @truncate(bv)))) else @bitCast(bv);
    return switch (pred) {
        0 => a == b,
        1 => a < b,
        2 => a <= b,
        3 => false,
        4 => a != b,
        5 => a >= b,
        6 => a > b,
        else => true,
    };
}

fn kmaskExec(s: St, ins: *const Insn) Error!Exit {
    const form = ins.form;
    const kind = form & 0x0f;
    const wid = (form >> 4) & 3;
    const bits: u7 = @as(u7, 8) << @as(u3, @intCast(wid));
    const mask: u64 = if (bits == 64) ~@as(u64, 0) else (@as(u64, 1) << @as(u6, @intCast(bits))) - 1;
    const r = s.r;
    const K = struct {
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
    switch (kind) {
        K.kmov_rm => {
            const dst: usize = ins.reg & 7;
            if (ins.mem) {
                const sz: u8 = @as(u8, 1) << @as(u3, @intCast(wid));
                r.k[dst] = (try common.readMem(s, eaOf(s, ins), sz, ins.pfx.seg)) & mask;
            } else {
                r.k[dst] = r.k[ins.rm & 7] & mask;
            }
        },
        K.kmov_mem => {
            const sz: u8 = @as(u8, 1) << @as(u3, @intCast(wid));
            try common.writeMem(s, eaOf(s, ins), sz, ins.pfx.seg, r.k[ins.reg & 7] & mask);
        },
        K.kmov_gpr_in => {
            const sz: u8 = if (wid == 3) 8 else 4;
            r.k[ins.reg & 7] = common.regRead(r, ins.rm, sz, true) & mask;
        },
        K.kmov_gpr_out => {
            const sz: u8 = if (wid == 3) 8 else 4;
            common.regWrite(r, ins.reg, sz, true, r.k[ins.rm & 7] & mask);
        },
        K.kand, K.kandn, K.kor, K.kxor, K.kxnor => {
            const a = r.k[ins.vvvv & 7];
            const b = r.k[ins.rm & 7];
            const v = switch (kind) {
                K.kand => a & b,
                K.kandn => ~a & b,
                K.kor => a | b,
                K.kxor => a ^ b,
                else => ~(a ^ b),
            };
            r.k[ins.reg & 7] = v & mask;
        },
        K.knot => r.k[ins.reg & 7] = ~r.k[ins.rm & 7] & mask,
        K.ktest => {
            const a = r.k[ins.reg & 7];
            const b = r.k[ins.rm & 7];
            r.eflags &= ~(state.CF | state.PF | state.AF | state.ZF | state.SF | state.OF);
            if (((a & b) & mask) == 0) r.eflags |= state.ZF;
            if (((a & ~b) & mask) == 0) r.eflags |= state.CF;
        },
        K.kshift => {
            const left = form & 0x40 != 0;
            const cnt = ins.imm;
            var v: u64 = 0;
            if (cnt < bits) {
                v = if (left)
                    r.k[ins.rm & 7] << @intCast(cnt)
                else
                    r.k[ins.rm & 7] >> @intCast(cnt);
            }
            r.k[ins.reg & 7] = v & mask;
        },
        K.kunpck => {
            const srcbits: u7 = @as(u7, 8) << @as(u3, @intCast(wid));
            const srcmask: u64 = (@as(u64, 1) << @as(u6, @intCast(srcbits))) - 1;
            const lo = r.k[ins.rm & 7] & srcmask;
            const hi = (r.k[ins.vvvv & 7] & srcmask) << @as(u6, @intCast(srcbits));
            r.k[ins.reg & 7] = lo | hi;
        },
        else => return common.ill(s, ins.raw),
    }
    return .next;
}

fn shiftLane(op: u8, val: u64, cnt64: u64, elem: u8) u64 {
    const bits: u7 = @intCast(@as(u16, elem) * 8);
    const mask = elemMask(elem);
    const v = val & mask;
    const cnt: u6 = @intCast(cnt64 % 64);
    return switch (op) {
        0 => if (cnt64 >= bits) 0 else (v << cnt) & mask,
        1 => if (cnt64 >= bits) 0 else v >> cnt,
        2 => blk: {
            const sx: i64 = switch (elem) {
                1 => @as(i8, @bitCast(@as(u8, @truncate(v)))),
                2 => @as(i16, @bitCast(@as(u16, @truncate(v)))),
                4 => @as(i32, @bitCast(@as(u32, @truncate(v)))),
                else => @bitCast(v),
            };
            if (cnt64 >= bits) break :blk if (sx < 0) mask else 0;
            break :blk @as(u64, @bitCast(sx >> cnt)) & mask;
        },
        3 => blk: {
            const c: u6 = @intCast(cnt64 % bits);
            break :blk if (c == 0) v else ((v << c) | (v >> @as(u6, @intCast(bits - c)))) & mask;
        },
        else => blk: {
            const c: u6 = @intCast(cnt64 % bits);
            break :blk if (c == 0) v else ((v >> c) | (v << @as(u6, @intCast(bits - c)))) & mask;
        },
    };
}

fn evex2Blend(s: St, ins: *const Insn) Error!Exit {
    const form = ins.form;
    const elem: u8 = switch (form) {
        0, 2 => 4,
        1, 3 => 8,
        4 => 1,
        else => 2,
    };
    const n = evexLanes(ins, elem);
    const a = zmmGet(s.r, @intCast(ins.evex_v));
    const b = try evexReadOperand(s, ins, elem, n);
    const dst: u5 = @intCast(ins.evex_reg);
    var out = zmmGet(s.r, dst);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (evexOn(s.r, ins.evex_mask, i)) {
            lanePut(&out, i, elem, laneGet(b, i, elem));
        } else if (ins.evex_zero) {
            lanePut(&out, i, elem, 0);
        } else {
            lanePut(&out, i, elem, laneGet(a, i, elem));
        }
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2PmovN(s: St, ins: *const Insn) Error!Exit {
    const form = ins.form;
    const src_elem: u8 = switch (form) {
        0 => 2,
        1 => 4,
        2 => 8,
        3 => 4,
        4 => 8,
        else => 8,
    };
    const dst_elem: u8 = switch (form) {
        0, 1, 2 => 1,
        3, 4 => 2,
        else => 4,
    };
    const vl = evexVlBytes(ins);
    const n = vl / src_elem;
    const src = zmmGet(s.r, @intCast(ins.evex_reg));
    const mask = ins.evex_mask;
    if (!ins.mem) {
        const dst: u5 = @intCast(ins.evex_rm);
        const old = zmmGet(s.r, dst);
        var out: [8]u64 = @splat(0);
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if (evexOn(s.r, mask, i)) {
                lanePut(&out, i, dst_elem, laneGet(src, i, src_elem));
            } else if (!ins.evex_zero) {
                lanePut(&out, i, dst_elem, laneGet(old, i, dst_elem));
            }
        }
        zmmPut(s.r, dst, out);
    } else {
        const ea = eaOf(s, ins);
        const seg = ins.pfx.seg;
        const va = ea +% common.segBase(s.r, seg);
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if (evexOn(s.r, mask, i)) try s.m.probe(va +% i * dst_elem, .write);
        }
        i = 0;
        while (i < n) : (i += 1) {
            if (evexOn(s.r, mask, i)) {
                try common.writeMem(s, ea +% i * dst_elem, dst_elem, seg, laneGet(src, i, src_elem));
            }
        }
    }
    return .next;
}

fn evex2PmovExt(s: St, ins: *const Insn) Error!Exit {
    const form = ins.form;
    const base = form % 6;
    const src_elem: u8 = switch (base) {
        0 => 1,
        1, 2 => 1,
        3 => 2,
        4 => 2,
        else => 4,
    };
    const dst_elem: u8 = switch (base) {
        0 => 2,
        1 => 4,
        2 => 8,
        3 => 4,
        4 => 8,
        else => 8,
    };
    const signed = form < 6;
    const vl = evexVlBytes(ins);
    const n = vl / dst_elem;
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    const ea = eaOf(s, ins);
    const seg = ins.pfx.seg;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, dst_elem, 0);
            continue;
        }
        const raw: u64 = if (ins.mem)
            try common.readMem(s, ea +% i * src_elem, src_elem, seg)
        else
            laneGet(zmmGet(s.r, @intCast(ins.evex_rm)), i, src_elem);
        const v: u64 = if (signed) blk: {
            const sx: i64 = switch (src_elem) {
                1 => @as(i8, @bitCast(@as(u8, @truncate(raw)))),
                2 => @as(i16, @bitCast(@as(u16, @truncate(raw)))),
                else => @as(i32, @bitCast(@as(u32, @truncate(raw)))),
            };
            break :blk @as(u64, @bitCast(sx));
        } else raw;
        lanePut(&out, i, dst_elem, v & elemMask(dst_elem));
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2PmovM(s: St, ins: *const Insn) Error!Exit {
    const elem: u8 = switch (ins.form) {
        0 => 1,
        1 => 2,
        2 => 4,
        else => 8,
    };
    const n = evexLanes(ins, elem);
    const k = s.r.k[ins.evex_rm & 7];
    const dst: u5 = @intCast(ins.evex_reg);
    var out: [8]u64 = @splat(0);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if ((k >> @intCast(i)) & 1 != 0) lanePut(&out, i, elem, elemMask(elem));
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2ShiftI(s: St, ins: *const Insn) Error!Exit {
    const op = ins.form & 0x0f;
    const wid = ins.form >> 4;
    const elem: u8 = @as(u8, 1) << @as(u3, @intCast(wid));
    const n = evexLanes(ins, elem);
    const src = try evexReadOperand(s, ins, elem, n);
    const dst: u5 = @intCast(ins.evex_v);
    const old = zmmGet(s.r, dst);
    var out = old;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, elem, 0);
            continue;
        }
        lanePut(&out, i, elem, shiftLane(op, laneGet(src, i, elem), ins.imm, elem));
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2ShiftR(s: St, ins: *const Insn) Error!Exit {
    const op = ins.form & 0x0f;
    const wid = ins.form >> 4;
    const elem: u8 = @as(u8, 1) << @as(u3, @intCast(wid));
    const n = evexLanes(ins, elem);
    const cnt: u64 = if (ins.mem)
        (try common.readMem128(s, eaOf(s, ins), ins.pfx.seg))[0]
    else
        zmmGet(s.r, @intCast(ins.evex_rm))[0];
    const a = zmmGet(s.r, @intCast(ins.evex_v));
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, elem, 0);
            continue;
        }
        lanePut(&out, i, elem, shiftLane(op, laneGet(a, i, elem), cnt, elem));
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2ShiftV(s: St, ins: *const Insn) Error!Exit {
    const op = ins.form & 0x0f;
    const wid = ins.form >> 4;
    const elem: u8 = @as(u8, 1) << @as(u3, @intCast(wid));
    const n = evexLanes(ins, elem);
    const a = zmmGet(s.r, @intCast(ins.evex_v));
    const c = try evexReadOperand(s, ins, elem, n);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, elem, 0);
            continue;
        }
        lanePut(&out, i, elem, shiftLane(op, laneGet(a, i, elem), laneGet(c, i, elem), elem));
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2Ternlog(s: St, ins: *const Insn) Error!Exit {
    const elem: u8 = if (ins.form != 0) 8 else 4;
    const n = evexLanes(ins, elem);
    const a = zmmGet(s.r, @intCast(ins.evex_v));
    const b = try evexReadOperand(s, ins, elem, n);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, elem, 0);
            continue;
        }
        const av = laneGet(a, i, elem);
        const bv = laneGet(b, i, elem);
        const dv = laneGet(old, i, elem);
        var res: u64 = 0;
        var bit: u8 = 0;
        while (bit < @as(u8, elem) * 8) : (bit += 1) {
            const sh: u6 = @intCast(bit);
            const idx: u3 = @intCast((((dv >> sh) & 1) << 2) |
                (((av >> sh) & 1) << 1) | ((bv >> sh) & 1));
            if ((ins.imm >> idx) & 1 != 0) res |= @as(u64, 1) << sh;
        }
        lanePut(&out, i, elem, res);
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2Abs(s: St, ins: *const Insn) Error!Exit {
    const elem: u8 = @as(u8, 1) << @as(u3, @intCast(ins.form));
    const n = evexLanes(ins, elem);
    const src = try evexReadOperand(s, ins, elem, n);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, elem, 0);
            continue;
        }
        var v = laneGet(src, i, elem);
        if (v & signMask(elem) != 0) v = (0 -% v) & elemMask(elem);
        lanePut(&out, i, elem, v);
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn satS(av: u64, bv: u64, elem: u8, sub: bool) u64 {
    if (elem == 1) {
        const a: i16 = @as(i8, @bitCast(@as(u8, @truncate(av))));
        const b: i16 = @as(i8, @bitCast(@as(u8, @truncate(bv))));
        const s = if (sub) a - b else a + b;
        return @as(u8, @bitCast(@as(i8, @intCast(std.math.clamp(s, -128, 127)))));
    }
    const a: i32 = @as(i16, @bitCast(@as(u16, @truncate(av))));
    const b: i32 = @as(i16, @bitCast(@as(u16, @truncate(bv))));
    const s = if (sub) a - b else a + b;
    return @as(u16, @bitCast(@as(i16, @intCast(std.math.clamp(s, -32768, 32767)))));
}

fn satU(av: u64, bv: u64, elem: u8, sub: bool) u64 {
    if (elem == 1) {
        const a: i32 = @as(u8, @truncate(av));
        const b: i32 = @as(u8, @truncate(bv));
        const s = if (sub) a - b else a + b;
        return @intCast(std.math.clamp(s, 0, 255));
    }
    const a: i32 = @as(u16, @truncate(av));
    const b: i32 = @as(u16, @truncate(bv));
    const s = if (sub) a - b else a + b;
    return @intCast(std.math.clamp(s, 0, 65535));
}

fn evex2Sat(s: St, ins: *const Insn) Error!Exit {
    const form = ins.form;
    const elem: u8 = if (form & 1 == 0) 1 else 2;
    const n = evexLanes(ins, elem);
    const a = zmmGet(s.r, @intCast(ins.evex_v));
    const b = try evexReadOperand(s, ins, elem, n);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    const sub = form >= 4;
    const unsigned = form == 2 or form == 3 or form == 6 or form == 7;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, elem, 0);
            continue;
        }
        const av = laneGet(a, i, elem);
        const bv = laneGet(b, i, elem);
        lanePut(&out, i, elem, if (unsigned) satU(av, bv, elem, sub) else satS(av, bv, elem, sub));
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2Madd(s: St, ins: *const Insn) Error!Exit {
    const form = ins.form;
    const dst_elem: u8 = if (form == 0) 4 else 2;
    const n = evexLanes(ins, dst_elem);
    const a = zmmGet(s.r, @intCast(ins.evex_v));
    const b = try evexReadOperand(s, ins, dst_elem, n);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, dst_elem, 0);
            continue;
        }
        var res: u64 = undefined;
        if (form == 0) {
            const a0: i32 = @as(i16, @bitCast(@as(u16, @truncate(laneGet(a, 2 * i, 2)))));
            const a1: i32 = @as(i16, @bitCast(@as(u16, @truncate(laneGet(a, 2 * i + 1, 2)))));
            const b0: i32 = @as(i16, @bitCast(@as(u16, @truncate(laneGet(b, 2 * i, 2)))));
            const b1: i32 = @as(i16, @bitCast(@as(u16, @truncate(laneGet(b, 2 * i + 1, 2)))));
            res = @as(u32, @bitCast(a0 * b0 +% a1 * b1));
        } else {
            const a0: i32 = @as(u8, @truncate(laneGet(a, 2 * i, 1)));
            const a1: i32 = @as(u8, @truncate(laneGet(a, 2 * i + 1, 1)));
            const b0: i32 = @as(i8, @bitCast(@as(u8, @truncate(laneGet(b, 2 * i, 1)))));
            const b1: i32 = @as(i8, @bitCast(@as(u8, @truncate(laneGet(b, 2 * i + 1, 1)))));
            const sum = a0 * b0 + a1 * b1;
            res = @as(u16, @bitCast(@as(i16, @intCast(std.math.clamp(sum, -32768, 32767)))));
        }
        lanePut(&out, i, dst_elem, res);
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2Sqrt(s: St, ins: *const Insn) Error!Exit {
    const pd = ins.form != 0;
    const elem: u8 = if (pd) 8 else 4;
    const n = evexLanes(ins, elem);
    const src = try evexReadOperand(s, ins, elem, n);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    const sae = ins.evex_b and !ins.mem;
    const rm = if (sae) rmFromCode(ins.cc) else mxcsrRm(s.r);
    var out = old;
    var fl: u32 = 0;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, elem, 0);
            continue;
        }
        const raw = laneGet(src, i, elem);
        var res: u64 = undefined;
        if (!pd) {
            const a: u32 = @truncate(raw);
            if (!sae and !(s.r.mxcsr & 0x40 != 0) and denormF32(a) and !nanF32(a))
                s.r.mxcsr |= 0x02;
            var f: u32 = 0;
            res = fpu.F32.sqrt(dazF32(a, s.r), rm, &f);
            fl |= f;
            if (s.r.mxcsr & 0x8000 != 0 and denormF32(@truncate(res))) {
                res &= 0x8000_0000;
                if (!sae) s.r.mxcsr |= 0x30;
            }
            res = f32NanPost(6, 0, a, @truncate(res));
        } else {
            if (!sae and !(s.r.mxcsr & 0x40 != 0) and denormF64(raw) and !nanF64(raw))
                s.r.mxcsr |= 0x02;
            var f: u32 = 0;
            res = fpu.F64.sqrt(dazF64(raw, s.r), rm, &f);
            fl |= f;
            if (s.r.mxcsr & 0x8000 != 0 and denormF64(res)) {
                res &= 0x8000_0000_0000_0000;
                if (!sae) s.r.mxcsr |= 0x30;
            }
            res = f64NanPost(6, 0, raw, res);
        }
        lanePut(&out, i, elem, res);
    }
    if (!sae) mxcsrFlags(s.r, fl);
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2ScalarCvt(s: St, ins: *const Insn) Error!Exit {
    const f = ins.form;
    if (f <= 18) {
        const sd = f == 16 or f == 18;
        const src_sz: u8 = if (f == 15 or f == 16) 4 else 8;
        const raw = if (ins.mem)
            try common.readMem(s, eaOf(s, ins), src_sz, ins.pfx.seg)
        else
            common.regRead(s.r, ins.rm, src_sz, true);
        var fl: u32 = 0;
        const a = zmmGet(s.r, @intCast(ins.evex_v));
        const dst: u5 = @intCast(ins.evex_reg);
        if (sd) {
            const x = fpu.F64.fromInt(false, raw, mxcsrRm(s.r), &fl);
            mxcsrFlags(s.r, fl);
            zmmPutVl(s.r, dst, .{ x, a[1], 0, 0, 0, 0, 0, 0 }, 0);
        } else {
            const x = fpu.F32.fromInt(false, raw & 0xffff_ffff, mxcsrRm(s.r), &fl);
            mxcsrFlags(s.r, fl);
            zmmPutVl(s.r, dst, .{ (a[0] & ~@as(u64, 0xffff_ffff)) | @as(u64, x), a[1], 0, 0, 0, 0, 0, 0 }, 0);
        }
        return .next;
    }
    const ss = f == 19 or f == 20 or f == 23 or f == 24;
    const trunc = f >= 23;
    const sz: u8 = ins.opsz;
    const bits: u64 = if (ins.mem)
        try common.readMem(s, eaOf(s, ins), if (ss) 4 else 8, ins.pfx.seg)
    else
        zmmGet(s.r, @intCast(ins.evex_rm))[0];
    const rm = if (trunc) fpu.RTZ else mxcsrRm(s.r);
    var lf: u32 = 0;
    var res: u64 = undefined;
    if (ss) {
        const a: u32 = @truncate(bits);
        const av = dazF32(a, s.r);
        res = if (sz == 8) fpu.F32.toInt(av, rm, false, 64, &lf) else fpu.F32.toInt(av, rm, false, 32, &lf);
    } else {
        const av = dazF64(bits, s.r);
        res = if (sz == 8) fpu.F64.toInt(av, rm, false, 64, &lf) else fpu.F64.toInt(av, rm, false, 32, &lf);
    }
    if (lf & fpu.NV != 0) res = if (sz == 8) ~@as(u64, 0) else 0xffff_ffff;
    mxcsrFlags(s.r, lf);
    common.regWrite(s.r, ins.reg, sz, ins.pfx.rex != 0, res);
    return .next;
}

fn cvtSrcElem(f: u8) u8 {
    return if (f == 3 or f == 5 or f == 6 or f == 7 or f == 8 or f == 10 or f == 14) 8 else 4;
}

fn cvtDstElem(f: u8) u8 {
    return if (f == 4 or f == 8 or f == 9 or f == 10 or f == 12 or f == 27) 8 else 4;
}

fn cvtFloatSrc(f: u8) bool {
    return f == 1 or f == 2 or f == 3 or f == 4 or f == 5 or f == 6 or f == 9 or f == 10 or f == 13 or f == 14;
}

fn cvtFloatDst(f: u8) bool {
    return f == 0 or f == 3 or f == 4 or f == 7 or f == 8 or f == 11 or f == 12 or f == 27;
}

/// One VCVT lane: `f` is the packed-conversion form shared by evex2Cvt's
/// table (0 dq2ps, 1 ps2dq, 2 ttps2dq, 3 pd2ps, 4 ps2pd, 5 pd2dq,
/// 6 ttpd2dq, 7 qq2ps, 8 qq2pd, 9 ps2qq, 10 pd2qq, 11 udq2ps, 12 udq2pd,
/// 13 ps2udq, 14 pd2udq, 27 dq2pd). It applies DAZ to the source, the DE
/// sticky bit, the integer-indefinite invalid result and FTZ to the result.
fn cvtLane(s: St, f: u8, raw: u64, rm: u32, sae: bool, fl: *u32) u64 {
    const src_e = cvtSrcElem(f);
    const dst_e = cvtDstElem(f);
    // x86 signals DE for a denormal float source only when the destination
    // is floating point; float-to-integer conversions never set it.
    if (cvtFloatSrc(f) and cvtFloatDst(f) and !sae and !(s.r.mxcsr & 0x40 != 0)) {
        if (src_e == 4) {
            const a: u32 = @truncate(raw);
            if (denormF32(a) and !nanF32(a)) s.r.mxcsr |= 0x02;
        } else {
            if (denormF64(raw) and !nanF64(raw)) s.r.mxcsr |= 0x02;
        }
    }
    var res: u64 = 0;
    switch (f) {
        0 => { // i32 -> f32
            const a: u32 = @truncate(raw);
            const neg = a >> 31 != 0;
            res = fpu.F32.fromInt(neg, if (neg) @as(u64, 0 -% a) else a, rm, fl);
        },
        1, 2 => { // f32 -> i32 (round / truncate)
            const a: u32 = @truncate(raw);
            var lf: u32 = 0;
            res = @as(u32, @truncate(fpu.F32.toInt(dazF32(a, s.r), rm, true, 32, &lf)));
            if (lf & fpu.NV != 0) res = 0x8000_0000;
            fl.* |= lf;
        },
        3 => { // f64 -> f32
            res = cvtF64ToF32(dazF64(raw, s.r), rm, fl);
        },
        4 => { // f32 -> f64
            res = cvtF32ToF64(dazF32(@truncate(raw), s.r), fl);
        },
        5, 6 => { // f64 -> i32 (round / truncate)
            var lf: u32 = 0;
            res = @as(u32, @truncate(fpu.F64.toInt(dazF64(raw, s.r), rm, true, 32, &lf)));
            if (lf & fpu.NV != 0) res = 0x8000_0000;
            fl.* |= lf;
        },
        7 => { // i64 -> f32
            const neg = raw >> 63 != 0;
            res = fpu.F32.fromInt(neg, if (neg) 0 -% raw else raw, rm, fl);
        },
        8 => { // i64 -> f64
            const neg = raw >> 63 != 0;
            res = fpu.F64.fromInt(neg, if (neg) 0 -% raw else raw, rm, fl);
        },
        9 => { // f32 -> i64
            var lf: u32 = 0;
            res = fpu.F32.toInt(dazF32(@truncate(raw), s.r), rm, true, 64, &lf);
            if (lf & fpu.NV != 0) res = 0x8000_0000_0000_0000;
            fl.* |= lf;
        },
        10 => { // f64 -> i64
            var lf: u32 = 0;
            res = fpu.F64.toInt(dazF64(raw, s.r), rm, true, 64, &lf);
            if (lf & fpu.NV != 0) res = 0x8000_0000_0000_0000;
            fl.* |= lf;
        },
        11 => { // u32 -> f32
            res = fpu.F32.fromInt(false, @as(u32, @truncate(raw)), rm, fl);
        },
        12 => { // u32 -> f64
            res = fpu.F64.fromInt(false, @as(u32, @truncate(raw)), rm, fl);
        },
        13 => { // f32 -> u32
            var lf: u32 = 0;
            res = @as(u32, @truncate(fpu.F32.toInt(dazF32(@truncate(raw), s.r), rm, false, 32, &lf)));
            if (lf & fpu.NV != 0) res = 0xffff_ffff;
            fl.* |= lf;
        },
        14 => { // f64 -> u32
            var lf: u32 = 0;
            res = @as(u32, @truncate(fpu.F64.toInt(dazF64(raw, s.r), rm, false, 32, &lf)));
            if (lf & fpu.NV != 0) res = 0xffff_ffff;
            fl.* |= lf;
        },
        27 => { // i32 -> f64
            const a: u32 = @truncate(raw);
            const neg = a >> 31 != 0;
            res = fpu.F64.fromInt(neg, if (neg) @as(u64, 0 -% a) else a, rm, fl);
        },
        else => {},
    }
    if (cvtFloatDst(f)) {
        if (dst_e == 4) {
            var r: u32 = @truncate(res);
            if (s.r.mxcsr & 0x8000 != 0 and denormF32(r)) {
                r &= 0x8000_0000;
                if (!sae) s.r.mxcsr |= 0x30;
                res = r;
            }
        } else {
            if (s.r.mxcsr & 0x8000 != 0 and denormF64(res)) {
                res &= 0x8000_0000_0000_0000;
                if (!sae) s.r.mxcsr |= 0x30;
            }
        }
    }
    return res;
}

fn sseCvtPacked(s: St, cf: u8, src: Vec, n: u32) Vec {
    const src_e = cvtSrcElem(cf);
    const dst_e = cvtDstElem(cf);
    const rm = if (cf == 2 or cf == 6) fpu.RTZ else mxcsrRm(s.r);
    const sd: [8]u64 = .{ src[0], src[1], 0, 0, 0, 0, 0, 0 };
    var out: [8]u64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var fl: u32 = 0;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        lanePut(&out, i, dst_e, cvtLane(s, cf, laneGet(sd, i, src_e), rm, false, &fl));
    }
    mxcsrFlags(s.r, fl);
    return .{ out[0], out[1] };
}

fn evex2Cvt(s: St, ins: *const Insn) Error!Exit {
    const f = ins.form;
    if (f >= 15 and f <= 26) return evex2ScalarCvt(s, ins);
    const src_e: u8 = cvtSrcElem(f);
    const dst_e: u8 = cvtDstElem(f);
    const mx: u8 = if (src_e > dst_e) src_e else dst_e;
    const n: u32 = ((@as(u32, 16) << @as(u5, @intCast(ins.evex_ll))) / mx);
    const dst: u5 = @intCast(ins.evex_reg);
    var out = zmmGet(s.r, dst);
    const trunc = f == 2 or f == 6;
    const sae = ins.evex_b and !ins.mem;
    const rcap = f != 4 and !trunc;
    const rm = if (trunc) fpu.RTZ else if (rcap and sae) rmFromCode(ins.cc) else mxcsrRm(s.r);
    const ea = eaOf(s, ins);
    const seg = ins.pfx.seg;
    var bcache: u64 = 0;
    var have_b = false;
    if (ins.mem and ins.evex_b) {
        if (evexAnyOn(s.r, ins.evex_mask, n)) {
            bcache = try common.readMem(s, ea, src_e, seg);
            have_b = true;
        }
    }
    var fl: u32 = 0;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, dst_e, 0);
            continue;
        }
        const raw: u64 = if (ins.mem)
            (if (ins.evex_b) bcache else try common.readMem(s, ea +% i * src_e, src_e, seg))
        else
            laneGet(zmmGet(s.r, @intCast(ins.evex_rm)), i, src_e);
        lanePut(&out, i, dst_e, cvtLane(s, f, raw, rm, sae, &fl));
    }
    if (!sae) mxcsrFlags(s.r, fl);
    var j = n;
    const maxl: u32 = 64 / dst_e;
    while (j < maxl) : (j += 1) lanePut(&out, j, dst_e, 0);
    zmmPut(s.r, dst, out);
    return .next;
}

fn evex2Perm(s: St, ins: *const Insn) Error!Exit {
    const form = ins.form;
    const elem: u8 = if (form & 1 != 0) 8 else 4;
    const n = evexLanes(ins, elem);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    if (form <= 3) {
        const idx = zmmGet(s.r, @intCast(ins.evex_v));
        const data = try evexReadOperand(s, ins, elem, n);
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
                if (ins.evex_zero) lanePut(&out, i, elem, 0);
                continue;
            }
            const sel: u32 = @intCast(laneGet(idx, i, elem) & (n - 1));
            lanePut(&out, i, elem, laneGet(data, sel, elem));
        }
    } else if (form == 4 or form == 5) {
        const src = try evexReadOperand(s, ins, elem, n);
        const lanes = evexVlBytes(ins) / 16;
        var l: u32 = 0;
        while (l < lanes) : (l += 1) {
            const per: u8 = 16 / elem;
            var j: u32 = 0;
            while (j < per) : (j += 1) {
                const i = l * per + j;
                const sel: u32 = if (elem == 4)
                    @intCast((ins.imm >> @intCast(2 * j)) & 3)
                else
                    @intCast((ins.imm >> @intCast(2 * l + j)) & 1);
                if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
                    if (ins.evex_zero) lanePut(&out, i, elem, 0);
                    continue;
                }
                lanePut(&out, i, elem, laneGet(src, i - j + sel, elem));
            }
        }
    } else if (form == 6 or form == 7) {
        const ctl = try evexReadOperand(s, ins, elem, n);
        const src = zmmGet(s.r, @intCast(ins.evex_v));
        const lanes = evexVlBytes(ins) / 16;
        var l: u32 = 0;
        while (l < lanes) : (l += 1) {
            const per: u8 = 16 / elem;
            var j: u32 = 0;
            while (j < per) : (j += 1) {
                const i = l * per + j;
                if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
                    if (ins.evex_zero) lanePut(&out, i, elem, 0);
                    continue;
                }
                const raw = laneGet(ctl, i, elem);
                const sel: u32 = if (elem == 4) @intCast(raw & 3) else @intCast((raw >> 1) & 1);
                lanePut(&out, i, elem, laneGet(src, i - j + sel, elem));
            }
        }
    } else if (form >= 8 and form <= 11) {
        const a = zmmGet(s.r, @intCast(ins.evex_v));
        const b = try evexReadOperand(s, ins, elem, n);
        const lanes = evexVlBytes(ins) / 16;
        var l: u32 = 0;
        while (l < lanes) : (l += 1) {
            const sel: u32 = @intCast((ins.imm >> @intCast(2 * l)) & 3);
            const use_a = if (lanes == 1) true else l * 2 < lanes;
            const src = if (use_a) a else b;
            const per: u8 = 16 / elem;
            var j: u32 = 0;
            while (j < per) : (j += 1) {
                const i = l * per + j;
                if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
                    if (ins.evex_zero) lanePut(&out, i, elem, 0);
                    continue;
                }
                lanePut(&out, i, elem, laneGet(src, sel * per + j, elem));
            }
        }
    } else if (form == 12 or form == 13) {
        const a = zmmGet(s.r, @intCast(ins.evex_v));
        const b = try evexReadOperand(s, ins, elem, n);
        const sh: u32 = @intCast(ins.imm);
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
                if (ins.evex_zero) lanePut(&out, i, elem, 0);
                continue;
            }
            const k = (i + sh) % n;
            lanePut(&out, i, elem, if (i + sh < n) laneGet(b, k, elem) else laneGet(a, k, elem));
        }
    } else if (form >= 14 and form <= 17) {
        const a = zmmGet(s.r, @intCast(ins.evex_v));
        // Merge masking reads the old destination register, not SRC1;
        // every element follows the mask, not just the inserted lane.
        if (ins.evex_zero) {
            out = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
        } else out = zmmGet(s.r, dst);
        const lanes = evexVlBytes(ins) / 16;
        const lane_sel: u32 = if (lanes == 1) 0 else @intCast(ins.imm & (lanes - 1));
        const per: u8 = 16 / elem;
        const b = if (ins.mem) null else zmmGet(s.r, @intCast(ins.evex_rm));
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) continue;
            const v: u64 = if (i / per == lane_sel)
                (if (b) |bb| laneGet(bb, i % per, elem) else try common.readMem(s, eaOf(s, ins) +% (i % per) * elem, elem, ins.pfx.seg))
            else
                laneGet(a, i, elem);
            lanePut(&out, i, elem, v);
        }
    } else if (form >= 18 and form <= 21) {
        const src = zmmGet(s.r, @intCast(ins.evex_reg));
        const lanes = evexVlBytes(ins) / 16;
        const lane_sel: u32 = if (lanes == 1) 0 else @intCast(ins.imm & (lanes - 1));
        const per: u8 = 16 / elem;
        if (!ins.mem) {
            const dd: u5 = @intCast(ins.evex_rm);
            var d = zmmGet(s.r, dd);
            var j: u32 = 0;
            while (j < per) : (j += 1) {
                if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, j)) {
                    if (ins.evex_zero) lanePut(&d, j, elem, 0);
                    continue;
                }
                lanePut(&d, j, elem, laneGet(src, lane_sel * per + j, elem));
            }
            var z = per;
            while (z < 64 / elem) : (z += 1) lanePut(&d, z, elem, 0);
            zmmPut(s.r, dd, d);
        } else {
            const ea = eaOf(s, ins);
            const seg = ins.pfx.seg;
            const va = ea +% common.segBase(s.r, seg);
            var j: u32 = 0;
            while (j < per) : (j += 1) {
                if (evexOn(s.r, ins.evex_mask, j)) try s.m.probe(va +% j * elem, .write);
            }
            j = 0;
            while (j < per) : (j += 1) {
                if (evexOn(s.r, ins.evex_mask, j)) {
                    try common.writeMem(s, ea +% j * elem, elem, seg, laneGet(src, lane_sel * per + j, elem));
                }
            }
        }
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2PermI2(s: St, ins: *const Insn) Error!Exit {
    const form = ins.form;
    const elem: u8 = switch (form) {
        0, 6 => 1,
        1, 7 => 2,
        2, 4, 8, 10 => 4,
        else => 8,
    };
    const n = evexLanes(ins, elem);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    const b = try evexReadOperand(s, ins, elem, n);
    const a = zmmGet(s.r, @intCast(ins.evex_v));
    const t2 = form >= 6;
    var out = old;
    const idx = if (t2) a else old;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, elem, 0);
            continue;
        }
        const sel: u32 = @intCast(laneGet(idx, i, elem) & (2 * n - 1));
        const v = if (sel < n) laneGet(if (t2) old else a, sel, elem) else laneGet(b, sel - n, elem);
        lanePut(&out, i, elem, v);
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2Expand(s: St, ins: *const Insn) Error!Exit {
    const elem: u8 = switch (ins.form) {
        0, 2 => 4,
        else => 8,
    };
    const n = evexLanes(ins, elem);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    const ea = eaOf(s, ins);
    const seg = ins.pfx.seg;
    const src = if (ins.mem) null else zmmGet(s.r, @intCast(ins.evex_rm));
    var cnt: u32 = 0;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, elem, 0);
            continue;
        }
        const v: u64 = if (ins.mem)
            try common.readMem(s, ea +% cnt * elem, elem, seg)
        else
            laneGet(src.?, cnt, elem);
        cnt += 1;
        lanePut(&out, i, elem, v);
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2Compress(s: St, ins: *const Insn) Error!Exit {
    const elem: u8 = switch (ins.form) {
        0, 2 => 4,
        else => 8,
    };
    const n = evexLanes(ins, elem);
    const src = zmmGet(s.r, @intCast(ins.evex_reg));
    if (!ins.mem) {
        const dd: u5 = @intCast(ins.evex_rm);
        var out = zmmGet(s.r, dd);
        var cnt: u32 = 0;
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if (evexOn(s.r, ins.evex_mask, i)) {
                lanePut(&out, cnt, elem, laneGet(src, i, elem));
                cnt += 1;
            }
        }
        if (ins.evex_zero) {
            while (cnt < n) : (cnt += 1) lanePut(&out, cnt, elem, 0);
        }
        zmmPutVl(s.r, dd, out, @intCast(ins.evex_ll));
    } else {
        const ea = eaOf(s, ins);
        const seg = ins.pfx.seg;
        const va = ea +% common.segBase(s.r, seg);
        var cnt: u32 = 0;
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if (evexOn(s.r, ins.evex_mask, i)) {
                try s.m.probe(va +% cnt * elem, .write);
                cnt += 1;
            }
        }
        cnt = 0;
        i = 0;
        while (i < n) : (i += 1) {
            if (evexOn(s.r, ins.evex_mask, i)) {
                try common.writeMem(s, ea +% cnt * elem, elem, seg, laneGet(src, i, elem));
                cnt += 1;
            }
        }
    }
    return .next;
}

fn evex2Bcast(s: St, ins: *const Insn) Error!Exit {
    const form = ins.form;
    if (form >= 6) {
        // VPBROADCASTB/W/D/Q from xmm/m8/m16/m32/m64.
        const elem: u8 = switch (form) {
            6 => 4,
            7 => 8,
            8 => 1,
            else => 2,
        };
        const n = evexLanes(ins, elem);
        const q: u64 = if (ins.mem)
            try common.readMem(s, eaOf(s, ins), elem, ins.pfx.seg)
        else blk: {
            const rr = ins.evex_rm;
            const lo = if (rr < 16) s.r.xmm[rr][0] else s.r.zmm16_lo[rr - 16][0];
            break :blk switch (elem) {
                1 => lo & 0xff,
                2 => lo & 0xffff,
                4 => lo & 0xffff_ffff,
                else => lo,
            };
        };
        const dst: u5 = @intCast(ins.evex_reg);
        const old = zmmGet(s.r, dst);
        var out = old;
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
                if (ins.evex_zero) lanePut(&out, i, elem, 0);
                continue;
            }
            lanePut(&out, i, elem, q);
        }
        zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
        return .next;
    }
    if (form >= 4) {
        const elem: u8 = if (form == 4) 8 else 4;
        const n = evexLanes(ins, elem);
        const k = s.r.k[ins.evex_rm & 7];
        const val: u64 = if (form == 4) (k & 0xff) else (k & 0xffff);
        const dst: u5 = @intCast(ins.evex_reg);
        var out: [8]u64 = @splat(0);
        var i: u32 = 0;
        while (i < n) : (i += 1) lanePut(&out, i, elem, val);
        zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
        return .next;
    }
    const elem: u8 = switch (form) {
        0 => 1,
        1 => 2,
        2 => 4,
        else => 8,
    };
    const n = evexLanes(ins, elem);
    const q: u64 = if (ins.mem)
        try common.readMem(s, eaOf(s, ins), elem, ins.pfx.seg)
    else
        common.regRead(s.r, ins.rm, elem, true);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, elem, 0);
            continue;
        }
        lanePut(&out, i, elem, q);
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2Shuf(s: St, ins: *const Insn) Error!Exit {
    const pd = ins.form == 1;
    const elem: u8 = if (pd) 8 else 4;
    const per: u32 = 16 / elem;
    const n = evexLanes(ins, elem);
    const a = zmmGet(s.r, @intCast(ins.evex_v));
    const b = try evexReadOperand(s, ins, elem, n);
    const dst: u5 = @intCast(ins.evex_reg);
    var out = zmmGet(s.r, dst);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, elem, 0);
            continue;
        }
        const lane = i / per;
        const j = i % per;
        const v: u64 = if (pd) blk: {
            if (j == 0) {
                const idx: u32 = @intCast((ins.imm >> @intCast(2 * lane)) & 1);
                break :blk laneGet(a, lane * per + idx, 8);
            } else {
                const idx: u32 = @intCast((ins.imm >> @intCast(2 * lane + 1)) & 1);
                break :blk laneGet(b, lane * per + idx, 8);
            }
        } else blk: {
            // dword j: 0,1 from a (imm bits 2j); 2,3 from b.
            const src = if (j < 2) a else b;
            const idx: u32 = @intCast((ins.imm >> @intCast(2 * j)) & 3);
            break :blk laneGet(src, lane * per + idx, 4);
        };
        lanePut(&out, i, elem, v);
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2PshufB(s: St, ins: *const Insn) Error!Exit {
    const n = evexLanes(ins, 1);
    const a = zmmGet(s.r, @intCast(ins.evex_v));
    const b = try evexReadOperand(s, ins, 1, n);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    var lane: u32 = 0;
    while (lane < n / 16) : (lane += 1) {
        var j: u32 = 0;
        while (j < 16) : (j += 1) {
            const i = lane * 16 + j;
            if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
                if (ins.evex_zero) lanePut(&out, i, 1, 0);
                continue;
            }
            const c = laneGet(b, i, 1);
            const v: u64 = if (c & 0x80 != 0) 0 else laneGet(a, lane * 16 + @as(u32, @intCast(c & 15)), 1);
            lanePut(&out, i, 1, v);
        }
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2PshufD(s: St, ins: *const Insn) Error!Exit {
    const n = evexLanes(ins, 4);
    const src = try evexReadOperand(s, ins, 4, n);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    var lane: u32 = 0;
    while (lane < n / 4) : (lane += 1) {
        var j: u32 = 0;
        while (j < 4) : (j += 1) {
            const i = lane * 4 + j;
            if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
                if (ins.evex_zero) lanePut(&out, i, 4, 0);
                continue;
            }
            const sel: u32 = @intCast((ins.imm >> @intCast(2 * j)) & 3);
            lanePut(&out, i, 4, laneGet(src, lane * 4 + sel, 4));
        }
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2GatherScatter(s: St, ins: *const Insn, scatter: bool) Error!Exit {
    const form = ins.form;
    const data_e: u8 = if (form & 2 != 0) 8 else 4;
    const idx_e: u8 = if (form & 1 != 0) 8 else 4;
    const mx: u8 = if (data_e > idx_e) data_e else idx_e;
    const n: u32 = (@as(u32, 16) << @as(u5, @intCast(ins.evex_ll))) / mx;
    const dst: u5 = @intCast(ins.evex_reg);
    var out = zmmGet(s.r, dst);
    const idxv = zmmGet(s.r, @intCast(ins.sib_index));
    const base: u64 = if (ins.has_base) common.regRead(s.r, ins.base, 8, true) else 0;
    const disp: u64 = @bitCast(ins.disp);
    const scale: u64 = @as(u64, 1) << ins.scale;
    const seg = ins.pfx.seg;
    const mask_reg = ins.evex_mask;
    var mask: u64 = if (mask_reg == 0) 0 else s.r.k[mask_reg];
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        const bit = @as(u64, 1) << @intCast(i);
        if (mask & bit == 0) continue;
        const raw = laneGet(idxv, i, idx_e);
        const idx: i64 = if (idx_e == 4)
            @as(i32, @bitCast(@as(u32, @truncate(raw))))
        else
            @bitCast(raw);
        const addr = base +% (@as(u64, @bitCast(idx)) *% scale) +% disp;
        if (scatter) {
            try common.writeMem(s, addr, data_e, seg, laneGet(out, i, data_e));
        } else {
            lanePut(&out, i, data_e, try common.readMem(s, addr, data_e, seg));
        }
        mask &= ~bit;
        if (mask_reg != 0) s.r.k[mask_reg] = mask;
    }
    if (!scatter) {
        // The destination register is zeroed above the gathered element
        // count, even when that count is narrower than VL (VPGATHERQD).
        var z = n;
        while (z < 64 / data_e) : (z += 1) lanePut(&out, z, data_e, 0);
        zmmPut(s.r, dst, out);
    }
    return .next;
}

fn evex2Conflict(s: St, ins: *const Insn) Error!Exit {
    const elem: u8 = if (ins.form != 0) 8 else 4;
    const n = evexLanes(ins, elem);
    const src = try evexReadOperand(s, ins, elem, n);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, elem, 0);
            continue;
        }
        const v = laneGet(src, i, elem);
        var maskv: u64 = 0;
        var j: u32 = 0;
        while (j < i) : (j += 1) {
            if (laneGet(src, j, elem) == v) maskv |= @as(u64, 1) << @intCast(j);
        }
        lanePut(&out, i, elem, maskv);
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2Lzcnt(s: St, ins: *const Insn) Error!Exit {
    const elem: u8 = if (ins.form != 0) 8 else 4;
    const n = evexLanes(ins, elem);
    const src = try evexReadOperand(s, ins, elem, n);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, elem, 0);
            continue;
        }
        const v = laneGet(src, i, elem);
        const c: u64 = if (elem == 8) @clz(v) else @clz(@as(u32, @truncate(v)));
        lanePut(&out, i, elem, c);
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2FpClass(s: St, ins: *const Insn) Error!Exit {
    const form = ins.form;
    const scalar = form >= 2;
    const elem: u8 = if (form & 1 != 0) 8 else 4;
    const n: u32 = if (scalar) 1 else evexLanes(ins, elem);
    const src = try evexReadOperand(s, ins, elem, n);
    var res: u64 = 0;
    const imm = ins.imm;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) continue;
        const v = laneGet(src, i, elem);
        var hit = false;
        if (elem == 4) {
            const b: u32 = @truncate(v);
            const neg = b >> 31 != 0;
            const exp = (b >> 23) & 0xff;
            const mant = b & 0x7f_ffff;
            const exp0 = exp == 0;
            const exp1 = exp == 0xff;
            const mant0 = mant == 0 or (exp0 and (s.r.mxcsr & 0x40 != 0));
            const zero = exp0 and mant0;
            const snan = exp1 and !mant0 and (mant & 0x40_0000) == 0;
            const qnan = exp1 and !mant0 and (mant & 0x40_0000) != 0;
            const pz = !neg and zero;
            const nz = neg and zero;
            const pinf = !neg and exp1 and mant0;
            const ninf = neg and exp1 and mant0;
            const den = exp0 and !mant0;
            const fneg = neg and !exp1 and !zero;
            hit = ((imm & 0x01) != 0 and qnan) or ((imm & 0x02) != 0 and pz) or
                ((imm & 0x04) != 0 and nz) or ((imm & 0x08) != 0 and pinf) or
                ((imm & 0x10) != 0 and ninf) or ((imm & 0x20) != 0 and den) or
                ((imm & 0x40) != 0 and fneg) or ((imm & 0x80) != 0 and snan);
        } else {
            const b: u64 = v;
            const neg = b >> 63 != 0;
            const exp = (b >> 52) & 0x7ff;
            const mant = b & 0xf_ffff_ffff_ffff;
            const exp0 = exp == 0;
            const exp1 = exp == 0x7ff;
            const mant0 = mant == 0 or (exp0 and (s.r.mxcsr & 0x40 != 0));
            const zero = exp0 and mant0;
            const snan = exp1 and !mant0 and (mant & 0x8_0000_0000_0000) == 0;
            const qnan = exp1 and !mant0 and (mant & 0x8_0000_0000_0000) != 0;
            const pz = !neg and zero;
            const nz = neg and zero;
            const pinf = !neg and exp1 and mant0;
            const ninf = neg and exp1 and mant0;
            const den = exp0 and !mant0;
            const fneg = neg and !exp1 and !zero;
            hit = ((imm & 0x01) != 0 and qnan) or ((imm & 0x02) != 0 and pz) or
                ((imm & 0x04) != 0 and nz) or ((imm & 0x08) != 0 and pinf) or
                ((imm & 0x10) != 0 and ninf) or ((imm & 0x20) != 0 and den) or
                ((imm & 0x40) != 0 and fneg) or ((imm & 0x80) != 0 and snan);
        }
        if (hit) res |= @as(u64, 1) << @intCast(i);
    }
    s.r.k[ins.evex_reg & 7] = res;
    return .next;
}

fn rangeLane(s: St, a: u64, b: u64, elem: u8, imm: u8, sae: bool) u64 {
    const signbit: u64 = if (elem == 4) 0x8000_0000 else 0x8000_0000_0000_0000;
    const absmask: u64 = signbit - 1;
    const cmp = imm & 3;
    const signctl = (imm >> 2) & 3;
    var tmp: u64 = undefined;
    if (elem == 4) {
        const aa: u32 = @truncate(a);
        const bb: u32 = @truncate(b);
        const sa = snanF32(aa);
        const sb = snanF32(bb);
        if (sa or sb) {
            if (!sae) s.r.mxcsr |= 0x01;
            const q = if (sa) aa | 0x0040_0000 else bb | 0x0040_0000;
            return @as(u32, q);
        }
        const na = nanF32(aa);
        const nb = nanF32(bb);
        if (na or nb) {
            tmp = if (nb) aa else bb;
        } else {
            if (!(s.r.mxcsr & 0x40 != 0) and !sae) {
                if (denormF32(aa) and !nanF32(bb)) s.r.mxcsr |= 0x02;
                if (denormF32(bb) and !nanF32(aa)) s.r.mxcsr |= 0x02;
            }
            const a0 = dazF32(aa, s.r);
            const b0 = dazF32(bb, s.r);
            const aabs = a0 & 0x7fff_ffff;
            const babs = b0 & 0x7fff_ffff;
            const zero_pair = aabs == 0 and babs == 0 and (a0 ^ b0) & 0x8000_0000 != 0;
            const eqmag = aabs == babs and (a0 ^ b0) & 0x8000_0000 != 0;
            if (zero_pair) {
                tmp = if (cmp & 1 != 0) a0 else b0;
            } else if (eqmag and cmp >= 2) {
                tmp = if (cmp == 2) b0 else a0;
            } else {
                const a_f: f32 = @bitCast(a0);
                const b_f: f32 = @bitCast(b0);
                tmp = switch (cmp) {
                    0 => if (a_f <= b_f) @as(u64, a0) else b0,
                    1 => if (a_f <= b_f) @as(u64, b0) else a0,
                    2 => if ((a0 & 0x7fff_ffff) <= (b0 & 0x7fff_ffff)) @as(u64, a0) else b0,
                    else => if ((a0 & 0x7fff_ffff) <= (b0 & 0x7fff_ffff)) @as(u64, b0) else a0,
                };
            }
        }
    } else {
        const sa = snanF64(a);
        const sb = snanF64(b);
        if (sa or sb) {
            if (!sae) s.r.mxcsr |= 0x01;
            return if (sa) a | 0x0008_0000_0000_0000 else b | 0x0008_0000_0000_0000;
        }
        const na = nanF64(a);
        const nb = nanF64(b);
        if (na or nb) {
            tmp = if (nb) a else b;
        } else {
            if (!(s.r.mxcsr & 0x40 != 0) and !sae) {
                if (denormF64(a) and !nanF64(b)) s.r.mxcsr |= 0x02;
                if (denormF64(b) and !nanF64(a)) s.r.mxcsr |= 0x02;
            }
            const a0 = dazF64(a, s.r);
            const b0 = dazF64(b, s.r);
            const aabs = a0 & 0x7fff_ffff_ffff_ffff;
            const babs = b0 & 0x7fff_ffff_ffff_ffff;
            const zero_pair = aabs == 0 and babs == 0 and (a0 ^ b0) & 0x8000_0000_0000_0000 != 0;
            const eqmag = aabs == babs and (a0 ^ b0) & 0x8000_0000_0000_0000 != 0;
            if (zero_pair) {
                tmp = if (cmp & 1 != 0) a0 else b0;
            } else if (eqmag and cmp >= 2) {
                tmp = if (cmp == 2) b0 else a0;
            } else {
                const a_f: f64 = @bitCast(a0);
                const b_f: f64 = @bitCast(b0);
                tmp = switch (cmp) {
                    0 => if (a_f <= b_f) a0 else b0,
                    1 => if (a_f <= b_f) b0 else a0,
                    2 => if (aabs <= babs) a0 else b0,
                    else => if (aabs <= babs) b0 else a0,
                };
            }
        }
    }
    return switch (signctl) {
        0 => (a & signbit) | (tmp & absmask),
        1 => tmp,
        2 => tmp & absmask,
        else => tmp | signbit,
    };
}

fn evex2Range(s: St, ins: *const Insn) Error!Exit {
    const scalar = ins.form >= 2;
    const elem: u8 = if (ins.form & 1 != 0) 8 else 4;
    const n: u32 = if (scalar) 1 else evexLanes(ins, elem);
    const a = zmmGet(s.r, @intCast(ins.evex_v));
    const b = try evexReadOperand(s, ins, elem, n);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    const sae = ins.evex_b and !ins.mem;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, elem, 0);
            continue;
        }
        lanePut(&out, i, elem, rangeLane(s, laneGet(a, i, elem), laneGet(b, i, elem), elem, @truncate(ins.imm), sae));
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn bwElemSize(sub: decode.Avx) u8 {
    return switch (sub) {
        .vpaddb, .vpsubb, .vpavgb, .vpminub, .vpminsb, .vpmaxub, .vpmaxsb, .vpacksswb, .vpackuswb, .vpunpcklbw, .vpunpckhbw => 1,
        else => 2,
    };
}

fn evex2BwBin(s: St, ins: *const Insn) Error!Exit {
    const sub: decode.Avx = @enumFromInt(ins.form);
    const elem = bwElemSize(sub);
    const n = evexLanes(ins, elem);
    const a = zmmGet(s.r, @intCast(ins.evex_v));
    const b = try evexReadOperand(s, ins, elem, n);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    var lane: u32 = 0;
    while (lane < n * elem / 16) : (lane += 1) {
        const av: Vec = .{ a[2 * lane], a[2 * lane + 1] };
        const bv: Vec = .{ b[2 * lane], b[2 * lane + 1] };
        const rv = avxBin128(sub, av, bv);
        const full: [16]u8 = @bitCast(rv);
        const per: u32 = 16 / elem;
        var j: u32 = 0;
        while (j < per) : (j += 1) {
            const i = lane * per + j;
            if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
                if (ins.evex_zero) lanePut(&out, i, elem, 0);
                continue;
            }
            const v: u64 = switch (elem) {
                1 => full[j],
                else => @as(u16, @bitCast([2]u8{ full[2 * j], full[2 * j + 1] })),
            };
            lanePut(&out, i, elem, v);
        }
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2BwImm(s: St, ins: *const Insn) Error!Exit {
    const form = ins.form;
    const elem: u8 = if (form == 0) 1 else 2;
    const n = evexLanes(ins, elem);
    const a = zmmGet(s.r, @intCast(ins.evex_v));
    const b = try evexReadOperand(s, ins, elem, n);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    var lane: u32 = 0;
    while (lane < n * elem / 16) : (lane += 1) {
        const av: Vec = .{ a[2 * lane], a[2 * lane + 1] };
        const bv: Vec = .{ b[2 * lane], b[2 * lane + 1] };
        const rv = switch (form) {
            0 => palignr(av, bv, @truncate(ins.imm)),
            1 => pshufhwVec(bv, @truncate(ins.imm)),
            else => pshuflwVec(bv, @truncate(ins.imm)),
        };
        const full: [16]u8 = @bitCast(rv);
        const per: u32 = 16 / elem;
        var j: u32 = 0;
        while (j < per) : (j += 1) {
            const i = lane * per + j;
            if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
                if (ins.evex_zero) lanePut(&out, i, elem, 0);
                continue;
            }
            const v: u64 = switch (elem) {
                1 => full[j],
                else => @as(u16, @bitCast([2]u8{ full[2 * j], full[2 * j + 1] })),
            };
            lanePut(&out, i, elem, v);
        }
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2PermW(s: St, ins: *const Insn) Error!Exit {
    const n = evexLanes(ins, 2);
    const idx = zmmGet(s.r, @intCast(ins.evex_v));
    const data = try evexReadOperand(s, ins, 2, n);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, i)) {
            if (ins.evex_zero) lanePut(&out, i, 2, 0);
            continue;
        }
        const sel: u32 = @intCast(laneGet(idx, i, 2) & (n - 1));
        lanePut(&out, i, 2, laneGet(data, sel, 2));
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn satToByte(v: i64, signed: bool) u64 {
    if (signed) {
        return @as(u8, @bitCast(@as(i8, @intCast(std.math.clamp(v, -128, 127)))));
    }
    return @intCast(std.math.clamp(v, 0, 255));
}

fn evex2BwNarrow(s: St, ins: *const Insn) Error!Exit {
    const op = ins.form;
    const src_e: u8 = switch (op) {
        0x10, 0x20 => 2,
        0x11, 0x21 => 4,
        else => 8,
    };
    const signed = op >= 0x20;
    const vl = evexVlBytes(ins);
    const n = vl / src_e;
    const src = zmmGet(s.r, @intCast(ins.evex_reg));
    const mask = ins.evex_mask;
    if (!ins.mem) {
        const dd: u5 = @intCast(ins.evex_rm);
        const old = zmmGet(s.r, dd);
        var out: [8]u64 = @splat(0);
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if (evexOn(s.r, mask, i)) {
                const raw = laneGet(src, i, src_e);
                const v: i64 = if (signed) switch (src_e) {
                    2 => @as(i64, @as(i16, @bitCast(@as(u16, @truncate(raw))))),
                    4 => @as(i64, @as(i32, @bitCast(@as(u32, @truncate(raw))))),
                    else => @bitCast(raw),
                } else switch (src_e) {
                    2 => @as(i64, @as(u16, @truncate(raw))),
                    4 => @as(i64, @as(u32, @truncate(raw))),
                    else => @as(i64, @intCast(raw)),
                };
                lanePut(&out, i, 1, satToByte(v, signed));
            } else if (!ins.evex_zero) {
                lanePut(&out, i, 1, laneGet(old, i, 1));
            }
        }
        zmmPut(s.r, dd, out);
    } else {
        const ea = eaOf(s, ins);
        const seg = ins.pfx.seg;
        const va = ea +% common.segBase(s.r, seg);
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if (evexOn(s.r, mask, i)) try s.m.probe(va +% i, .write);
        }
        i = 0;
        while (i < n) : (i += 1) {
            if (evexOn(s.r, mask, i)) {
                const raw = laneGet(src, i, src_e);
                const v: i64 = if (signed) switch (src_e) {
                    2 => @as(i64, @as(i16, @bitCast(@as(u16, @truncate(raw))))),
                    4 => @as(i64, @as(i32, @bitCast(@as(u32, @truncate(raw))))),
                    else => @bitCast(raw),
                } else switch (src_e) {
                    2 => @as(i64, @as(u16, @truncate(raw))),
                    4 => @as(i64, @as(u32, @truncate(raw))),
                    else => @as(i64, @intCast(raw)),
                };
                try common.writeMem(s, ea +% i, 1, seg, satToByte(v, signed));
            }
        }
    }
    return .next;
}

fn evex2Dbpsad(s: St, ins: *const Insn) Error!Exit {
    const n = evexLanes(ins, 2);
    const a = zmmGet(s.r, @intCast(ins.evex_v));
    const b = try evexReadOperand(s, ins, 2, n);
    const dst: u5 = @intCast(ins.evex_reg);
    const old = zmmGet(s.r, dst);
    var out = old;
    var lane: u32 = 0;
    while (lane < n / 8) : (lane += 1) {
        var tmp: [16]u8 = undefined;
        const base = lane * 16;
        var d: u32 = 0;
        while (d < 4) : (d += 1) {
            const sel: u32 = @intCast((ins.imm >> @intCast(2 * d)) & 3);
            var k: u32 = 0;
            while (k < 4) : (k += 1) tmp[4 * d + k] = @truncate(laneGet(b, base + (sel * 4 + k), 1));
        }
        var s1: [16]u8 = undefined;
        var k: u32 = 0;
        while (k < 16) : (k += 1) s1[k] = @truncate(laneGet(a, base + k, 1));
        var sb: u32 = 0;
        while (sb < 2) : (sb += 1) {
            const so = sb * 8;
            var wi: u32 = 0;
            while (wi < 4) : (wi += 1) {
                const src_off: u32 = so + (if (wi < 2) @as(u32, 0) else 4);
                const tmp_off: u32 = so + wi;
                var sum: u32 = 0;
                var q: u32 = 0;
                while (q < 4) : (q += 1) {
                    const av: u32 = s1[src_off + q];
                    const bv: u32 = tmp[tmp_off + q];
                    sum += if (av > bv) av - bv else bv - av;
                }
                const idx = (base + so) / 2 + wi;
                if (ins.evex_mask != 0 and !evexOn(s.r, ins.evex_mask, idx)) {
                    if (ins.evex_zero) lanePut(&out, idx, 2, 0);
                    continue;
                }
                lanePut(&out, idx, 2, sum);
            }
        }
    }
    zmmPutVl(s.r, dst, out, @intCast(ins.evex_ll));
    return .next;
}

fn evex2Op(s: St, ins: *const Insn) Error!Exit {
    const sub: decode.Evex2 = @enumFromInt(ins.aux);
    return switch (sub) {
        .blendm => evex2Blend(s, ins),
        .pmovn => evex2PmovN(s, ins),
        .pmovext => evex2PmovExt(s, ins),
        .pmovm => evex2PmovM(s, ins),
        .shifti => evex2ShiftI(s, ins),
        .shiftr => evex2ShiftR(s, ins),
        .shiftv => evex2ShiftV(s, ins),
        .ternlog => evex2Ternlog(s, ins),
        .abs_ => evex2Abs(s, ins),
        .sat => evex2Sat(s, ins),
        .madd => evex2Madd(s, ins),
        .sqrt => evex2Sqrt(s, ins),
        .cvt => evex2Cvt(s, ins),
        .perm => evex2Perm(s, ins),
        .permi2 => evex2PermI2(s, ins),
        .expand => evex2Expand(s, ins),
        .compress => evex2Compress(s, ins),
        .bcast => evex2Bcast(s, ins),
        .pshufb => evex2PshufB(s, ins),
        .shuf => evex2Shuf(s, ins),
        .pshufd => evex2PshufD(s, ins),
        .gather => evex2GatherScatter(s, ins, false),
        .scatter => evex2GatherScatter(s, ins, true),
        .conflict => evex2Conflict(s, ins),
        .lzcnt => evex2Lzcnt(s, ins),
        .fpclass => evex2FpClass(s, ins),
        .range => evex2Range(s, ins),
        .bwbin => evex2BwBin(s, ins),
        .bwimm => evex2BwImm(s, ins),
        .permw => evex2PermW(s, ins),
        .bwnarrow => evex2BwNarrow(s, ins),
        .dbpsad => evex2Dbpsad(s, ins),
    };
}

fn avxOp(s: St, ins: *const Insn) Error!Exit {
    const r = s.r;
    const sub: decode.Avx = @enumFromInt(ins.aux);
    const hi = ins.vex_l;
    switch (sub) {
        .vzeroupper => {
            for (0..16) |i| {
                r.ymm_hi[i] = .{ 0, 0 };
                r.zmm_hi256[i] = .{ 0, 0 };
                r.zmm_hi384[i] = .{ 0, 0 };
            }
        },
        .vzeroall => {
            for (0..16) |i| {
                r.xmm[i] = .{ 0, 0 };
                r.ymm_hi[i] = .{ 0, 0 };
                r.zmm_hi256[i] = .{ 0, 0 };
                r.zmm_hi384[i] = .{ 0, 0 };
            }
        },
        .vmovups_load, .vmovupd_load, .vmovdqu_load => {
            const v = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            ymmPut(r, ins.reg, v, hi);
        },
        .vmovaps_load, .vmovapd_load, .vmovdqa_load => {
            if (ins.mem and eaOf(s, ins) & @as(u64, if (hi) 31 else 15) != 0)
                return common.misaligned(s, eaOf(s, ins));
            const v = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            ymmPut(r, ins.reg, v, hi);
        },
        .vmovups_store, .vmovupd_store, .vmovdqu_store => {
            const v = ymmGet(r, ins.reg);
            if (ins.mem) try avxWriteMem(s, ins, v) else ymmPut(r, ins.rm, v, hi);
        },
        .vmovaps_store, .vmovapd_store, .vmovdqa_store => {
            if (ins.mem and eaOf(s, ins) & @as(u64, if (hi) 31 else 15) != 0)
                return common.misaligned(s, eaOf(s, ins));
            const v = ymmGet(r, ins.reg);
            if (ins.mem) try avxWriteMem(s, ins, v) else ymmPut(r, ins.rm, v, hi);
        },
        .vaddps, .vsubps, .vmulps, .vdivps => {
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const op: u8 = switch (sub) {
                .vaddps => 0,
                .vsubps => 1,
                .vmulps => 2,
                else => 3,
            };
            var out: Ymm = .{ 0, 0, 0, 0 };
            const al = u32s(.{ a[0], a[1] });
            const bl = u32s(.{ b[0], b[1] });
            const r0 = fp32LaneExact(r, op, al[0], bl[0]);
            const r1 = fp32LaneExact(r, op, al[1], bl[1]);
            const r2 = fp32LaneExact(r, op, al[2], bl[2]);
            const r3 = fp32LaneExact(r, op, al[3], bl[3]);
            out[0] = @as(u64, r0) | (@as(u64, r1) << 32);
            out[1] = @as(u64, r2) | (@as(u64, r3) << 32);
            if (hi) {
                const ah = u32s(.{ a[2], a[3] });
                const bh = u32s(.{ b[2], b[3] });
                const h0 = fp32LaneExact(r, op, ah[0], bh[0]);
                const h1 = fp32LaneExact(r, op, ah[1], bh[1]);
                const h2 = fp32LaneExact(r, op, ah[2], bh[2]);
                const h3 = fp32LaneExact(r, op, ah[3], bh[3]);
                out[2] = @as(u64, h0) | (@as(u64, h1) << 32);
                out[3] = @as(u64, h2) | (@as(u64, h3) << 32);
            }
            ymmPut(r, ins.reg, out, hi);
        },
        .vxorps, .vandps, .vorps, .vxorpd, .vandpd, .vorpd, .vandnps, .vandnpd => {
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const op = struct {
                fn f(kind: decode.Avx, x: u64, y: u64) u64 {
                    return switch (kind) {
                        .vxorps, .vxorpd => x ^ y,
                        .vandps, .vandpd => x & y,
                        .vorps, .vorpd => x | y,
                        else => ~x & y,
                    };
                }
            }.f;
            var out: Ymm = .{ op(sub, a[0], b[0]), op(sub, a[1], b[1]), 0, 0 };
            if (hi) {
                out[2] = op(sub, a[2], b[2]);
                out[3] = op(sub, a[3], b[3]);
            }
            ymmPut(r, ins.reg, out, hi);
        },
        .vshufps => {
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const imm: u8 = @truncate(ins.imm);
            const lo = shufps(.{ a[0], a[1] }, .{ b[0], b[1] }, imm);
            var out: Ymm = .{ lo[0], lo[1], 0, 0 };
            if (hi) {
                const h = shufps(.{ a[2], a[3] }, .{ b[2], b[3] }, imm);
                out[2] = h[0];
                out[3] = h[1];
            }
            ymmPut(r, ins.reg, out, hi);
        },
        .vbroadcastss => {
            const bits: u32 = if (ins.mem)
                @truncate(try common.readMem(s, eaOf(s, ins), 4, ins.pfx.seg))
            else
                @truncate(s.r.xmm[ins.rm][0]);
            const b64: u64 = @as(u64, bits) | (@as(u64, bits) << 32);
            ymmPut(r, ins.reg, .{ b64, b64, if (hi) b64 else 0, if (hi) b64 else 0 }, hi);
        },
        .vbroadcastsd => {
            const q: u64 = if (ins.mem)
                try common.readMem(s, eaOf(s, ins), 8, ins.pfx.seg)
            else
                s.r.xmm[ins.rm][0];
            ymmPut(r, ins.reg, .{ q, q, q, q }, true);
        },
        .vbroadcastf128, .vbroadcasti128 => {
            if (!ins.mem) return common.ill(s, ins.raw);
            const v = try common.readMem128(s, eaOf(s, ins), ins.pfx.seg);
            ymmPut(r, ins.reg, .{ v[0], v[1], v[0], v[1] }, true);
        },
        .vperm2f128, .vperm2i128 => {
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const imm: u8 = @truncate(ins.imm);
            const pick = struct {
                fn f(x: Ymm, y: Ymm, sel: u2) Vec {
                    return switch (sel) {
                        0 => .{ x[0], x[1] },
                        1 => .{ x[2], x[3] },
                        2 => .{ y[0], y[1] },
                        else => .{ y[2], y[3] },
                    };
                }
            }.f;
            const lo = if (imm & 0x08 != 0) Vec{ 0, 0 } else pick(a, b, @intCast(imm & 3));
            const h = if (imm & 0x80 != 0) Vec{ 0, 0 } else pick(a, b, @intCast((imm >> 4) & 3));
            ymmPut(r, ins.reg, .{ lo[0], lo[1], h[0], h[1] }, true);
        },
        // ---- lane-wise binary integer ops ----------------------------------
        .vpand,
        .vpandn,
        .vpor,
        .vpxor,
        .vpaddb,
        .vpaddw,
        .vpaddd,
        .vpaddq,
        .vpsubb,
        .vpsubw,
        .vpsubd,
        .vpsubq,
        .vpaddsb,
        .vpaddsw,
        .vpaddusb,
        .vpaddusw,
        .vpsubsb,
        .vpsubsw,
        .vpsubusb,
        .vpsubusw,
        .vpcmpeqb,
        .vpcmpeqw,
        .vpcmpeqd,
        .vpcmpeqq,
        .vpcmpgtb,
        .vpcmpgtw,
        .vpcmpgtd,
        .vpcmpgtq,
        .vpshufb,
        .vpunpcklbw,
        .vpunpcklwd,
        .vpunpckldq,
        .vpunpcklqdq,
        .vpunpckhbw,
        .vpunpckhwd,
        .vpunpckhdq,
        .vpunpckhqdq,
        .vpacksswb,
        .vpackssdw,
        .vpackuswb,
        .vpackusdw,
        .vpmullw,
        .vpmulld,
        .vpmuludq,
        .vpmuldq,
        .vpmulhw,
        .vpmulhuw,
        .vpmaddwd,
        .vpmaddubsw,
        .vpmulhrsw,
        .vpsignb,
        .vpsignw,
        .vpsignd,
        .vpminub,
        .vpminsw,
        .vpmaxub,
        .vpmaxsw,
        .vpminsb,
        .vpminsd,
        .vpminuw,
        .vpminud,
        .vpmaxsb,
        .vpmaxsd,
        .vpmaxuw,
        .vpmaxud,
        .vphaddw,
        .vphaddd,
        .vphaddsw,
        .vphsubw,
        .vphsubd,
        .vphsubsw,
        .vpsadbw,
        .vpavgb,
        .vpavgw,
        => {
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            ymmPut(r, ins.reg, avxLane2(sub, a, b, hi), hi);
        },
        // ---- lane-wise unary ------------------------------------------------
        .vpabsb, .vpabsw, .vpabsd => {
            const src = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const op: Sse = switch (sub) {
                .vpabsb => .pabsb,
                .vpabsw => .pabsw,
                else => .pabsd,
            };
            const lo = packExtUn(op, .{ src[0], src[1] });
            var out: Ymm = .{ lo[0], lo[1], 0, 0 };
            if (hi) {
                const h = packExtUn(op, .{ src[2], src[3] });
                out[2] = h[0];
                out[3] = h[1];
            }
            ymmPut(r, ins.reg, out, hi);
        },
        .vpmovsxbw,
        .vpmovsxbd,
        .vpmovsxbq,
        .vpmovsxwd,
        .vpmovsxwq,
        .vpmovsxdq,
        .vpmovzxbw,
        .vpmovzxbd,
        .vpmovzxbq,
        .vpmovzxwd,
        .vpmovzxwq,
        .vpmovzxdq,
        => {
            const n = pmovInBytes(sub);
            const src: Vec = if (ins.mem) try avxReadSized(s, ins, @intCast(if (hi) n * 2 else n)) else r.xmm[ins.rm];
            const op = pmovSseOf(sub);
            const lo = packExtUn(op, src);
            var out: Ymm = .{ lo[0], lo[1], 0, 0 };
            if (hi) {
                const h = packExtUn(op, vecShiftBytes(src, n));
                out[2] = h[0];
                out[3] = h[1];
            }
            ymmPut(r, ins.reg, out, hi);
        },
        // ---- lane-wise ps(p)huf with immediate -----------------------------
        .vpshufd, .vpshufhw, .vpshuflw => {
            const src = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const imm: u8 = @truncate(ins.imm);
            const f = struct {
                fn g(kind: decode.Avx, v: Vec, i: u8) Vec {
                    return switch (kind) {
                        .vpshufd => pshufdVec(v, i),
                        .vpshufhw => pshufhwVec(v, i),
                        else => pshuflwVec(v, i),
                    };
                }
            }.g;
            const lo = f(sub, .{ src[0], src[1] }, imm);
            var out: Ymm = .{ lo[0], lo[1], 0, 0 };
            if (hi) {
                const h = f(sub, .{ src[2], src[3] }, imm);
                out[2] = h[0];
                out[3] = h[1];
            }
            ymmPut(r, ins.reg, out, hi);
        },
        // ---- immediate shifts (destination is VEX.vvvv) --------------------
        .vpsllw, .vpslld, .vpsllq, .vpsrlw, .vpsrld, .vpsrlq, .vpsraw, .vpsrad => {
            const src = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const op = shiftSseOf(sub);
            if (ins.form == 1) {
                const cnt: u32 = @truncate(ins.imm);
                const lo = packShift(op, .{ src[0], src[1] }, cnt);
                var out: Ymm = .{ lo[0], lo[1], 0, 0 };
                if (hi) {
                    const h = packShift(op, .{ src[2], src[3] }, cnt);
                    out[2] = h[0];
                    out[3] = h[1];
                }
                ymmPut(r, ins.vvvv, out, hi);
            } else {
                // Count comes from the low 64 bits of an xmm/m128 operand,
                // independent of VEX.L.
                const cntv: u64 = if (ins.mem)
                    (try common.readMem128(s, eaOf(s, ins), ins.pfx.seg))[0]
                else
                    r.xmm[ins.rm][0];
                const cnt: u32 = @truncate(cntv);
                const a = ymmGet(r, ins.vvvv);
                const lo = packShift(op, .{ a[0], a[1] }, cnt);
                var out: Ymm = .{ lo[0], lo[1], 0, 0 };
                if (hi) {
                    const h = packShift(op, .{ a[2], a[3] }, cnt);
                    out[2] = h[0];
                    out[3] = h[1];
                }
                ymmPut(r, ins.reg, out, hi);
            }
        },
        .vpslldq, .vpsrldq => {
            const src = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const n: u32 = @truncate(ins.imm);
            const left = sub == .vpslldq;
            const lo = byteShiftVec(.{ src[0], src[1] }, n, left);
            var out: Ymm = .{ lo[0], lo[1], 0, 0 };
            if (hi) {
                const h = byteShiftVec(.{ src[2], src[3] }, n, left);
                out[2] = h[0];
                out[3] = h[1];
            }
            ymmPut(r, ins.vvvv, out, hi);
        },
        // ---- lane-wise immediate align/shuffle -----------------------------
        .vpalignr => {
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const imm: u8 = @truncate(ins.imm);
            const lo = palignr(.{ a[0], a[1] }, .{ b[0], b[1] }, imm);
            var out: Ymm = .{ lo[0], lo[1], 0, 0 };
            if (hi) {
                const h = palignr(.{ a[2], a[3] }, .{ b[2], b[3] }, imm);
                out[2] = h[0];
                out[3] = h[1];
            }
            ymmPut(r, ins.reg, out, hi);
        },
        .vshufpd => {
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const imm: u8 = @truncate(ins.imm);
            const lo = shufpdVec(.{ a[0], a[1] }, .{ b[0], b[1] }, imm & 3);
            var out: Ymm = .{ lo[0], lo[1], 0, 0 };
            if (hi) {
                const h = shufpdVec(.{ a[2], a[3] }, .{ b[2], b[3] }, (imm >> 2) & 3);
                out[2] = h[0];
                out[3] = h[1];
            }
            ymmPut(r, ins.reg, out, hi);
        },
        // ---- blends ---------------------------------------------------------
        .vblendps, .vpblendd, .vblendpd => {
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const imm: u8 = @truncate(ins.imm);
            const lo = switch (sub) {
                .vblendpd => blendpdVec(.{ a[0], a[1] }, .{ b[0], b[1] }, imm & 3),
                else => blenddVec(.{ a[0], a[1] }, .{ b[0], b[1] }, imm & 0x0f),
            };
            var out: Ymm = .{ lo[0], lo[1], 0, 0 };
            if (hi) {
                const h = switch (sub) {
                    .vblendpd => blendpdVec(.{ a[2], a[3] }, .{ b[2], b[3] }, (imm >> 2) & 3),
                    else => blenddVec(.{ a[2], a[3] }, .{ b[2], b[3] }, (imm >> 4) & 0x0f),
                };
                out[2] = h[0];
                out[3] = h[1];
            }
            ymmPut(r, ins.reg, out, hi);
        },
        .vpblendw => {
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const imm: u8 = @truncate(ins.imm);
            const lo = blendwVec(.{ a[0], a[1] }, .{ b[0], b[1] }, imm);
            var out: Ymm = .{ lo[0], lo[1], 0, 0 };
            if (hi) {
                const h = blendwVec(.{ a[2], a[3] }, .{ b[2], b[3] }, imm);
                out[2] = h[0];
                out[3] = h[1];
            }
            ymmPut(r, ins.reg, out, hi);
        },
        .vpblendvb, .vblendvps, .vblendvpd => {
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const m = ymmGet(r, @truncate((ins.imm >> 4) & 0xf));
            const lo = switch (sub) {
                .vpblendvb => pblendvb(.{ a[0], a[1] }, .{ b[0], b[1] }, .{ m[0], m[1] }),
                .vblendvpd => blendvpdVec(.{ a[0], a[1] }, .{ b[0], b[1] }, .{ m[0], m[1] }),
                else => blendvpsVec(.{ a[0], a[1] }, .{ b[0], b[1] }, .{ m[0], m[1] }),
            };
            var out: Ymm = .{ lo[0], lo[1], 0, 0 };
            if (hi) {
                const h = switch (sub) {
                    .vpblendvb => pblendvb(.{ a[2], a[3] }, .{ b[2], b[3] }, .{ m[2], m[3] }),
                    .vblendvpd => blendvpdVec(.{ a[2], a[3] }, .{ b[2], b[3] }, .{ m[2], m[3] }),
                    else => blendvpsVec(.{ a[2], a[3] }, .{ b[2], b[3] }, .{ m[2], m[3] }),
                };
                out[2] = h[0];
                out[3] = h[1];
            }
            ymmPut(r, ins.reg, out, hi);
        },
        // ---- insert/extract 128-bit lanes ----------------------------------
        .vinsertf128, .vinserti128 => {
            const src1 = ymmGet(r, ins.vvvv);
            const src2: Vec = if (ins.mem) try common.readMem128(s, eaOf(s, ins), ins.pfx.seg) else r.xmm[ins.rm];
            var out: Ymm = .{ src1[0], src1[1], src1[2], src1[3] };
            if (ins.imm & 1 == 0) {
                out[0] = src2[0];
                out[1] = src2[1];
            } else {
                out[2] = src2[0];
                out[3] = src2[1];
            }
            ymmPut(r, ins.reg, out, true);
        },
        .vextractf128, .vextracti128 => {
            const src = ymmGet(r, ins.reg);
            const lane: Vec = if (ins.imm & 1 == 0) .{ src[0], src[1] } else .{ src[2], src[3] };
            if (ins.mem) {
                try common.writeMem128(s, eaOf(s, ins), ins.pfx.seg, lane);
            } else {
                ymmPut(r, ins.rm, .{ lane[0], lane[1], 0, 0 }, false);
            }
        },
        // ---- permutes -------------------------------------------------------
        .vpermilps, .vpermilpd => {
            if (ins.form == 1) {
                // Immediate form: one source.
                const src = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
                const imm: u8 = @truncate(ins.imm);
                const lo = if (sub == .vpermilps) permilpsImmVec(.{ src[0], src[1] }, imm) else permilpdImmVec(.{ src[0], src[1] }, imm);
                var out: Ymm = .{ lo[0], lo[1], 0, 0 };
                if (hi) {
                    const h = if (sub == .vpermilps) permilpsImmVec(.{ src[2], src[3] }, imm) else permilpdImmVec(.{ src[2], src[3] }, (imm >> 2) & 3);
                    out[2] = h[0];
                    out[3] = h[1];
                }
                ymmPut(r, ins.reg, out, hi);
            } else {
                const a = ymmGet(r, ins.vvvv);
                const c = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
                const lo = if (sub == .vpermilps) permilpsVarVec(.{ a[0], a[1] }, .{ c[0], c[1] }) else permilpdVarVec(.{ a[0], a[1] }, .{ c[0], c[1] });
                var out: Ymm = .{ lo[0], lo[1], 0, 0 };
                if (hi) {
                    const h = if (sub == .vpermilps) permilpsVarVec(.{ a[2], a[3] }, .{ c[2], c[3] }) else permilpdVarVec(.{ a[2], a[3] }, .{ c[2], c[3] });
                    out[2] = h[0];
                    out[3] = h[1];
                }
                ymmPut(r, ins.reg, out, hi);
            }
        },
        .vpermd, .vpermps => {
            // Indices are in VEX.vvvv; the data being permuted is the r/m
            // operand (Intel operand order: dst, indices, data).
            const c = ymmGet(r, ins.vvvv);
            const a = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            var da: [8]u32 = undefined;
            var ca: [8]u32 = undefined;
            const al = u32s(.{ a[0], a[1] });
            const ah = u32s(.{ a[2], a[3] });
            const cl = u32s(.{ c[0], c[1] });
            const ch = u32s(.{ c[2], c[3] });
            inline for (0..4) |i| {
                da[i] = al[i];
                da[4 + i] = ah[i];
                ca[i] = cl[i];
                ca[4 + i] = ch[i];
            }
            var rl: [4]u32 = undefined;
            var rh: [4]u32 = undefined;
            inline for (0..4) |i| {
                rl[i] = da[ca[i] & 7];
                rh[i] = da[ca[4 + i] & 7];
            }
            ymmPut(r, ins.reg, .{ fromU32s(rl)[0], fromU32s(rl)[1], fromU32s(rh)[0], fromU32s(rh)[1] }, true);
        },
        .vpermq, .vpermpd => {
            const src = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const imm: u8 = @truncate(ins.imm);
            var rl: [2]u64 = undefined;
            var rh: [2]u64 = undefined;
            inline for (0..2) |i| {
                rl[i] = src[(imm >> @intCast(2 * i)) & 3];
                rh[i] = src[(imm >> @intCast(2 * (i + 2))) & 3];
            }
            ymmPut(r, ins.reg, .{ rl[0], rl[1], rh[0], rh[1] }, true);
        },
        // ---- broadcasts -----------------------------------------------------
        .vpbroadcastb, .vpbroadcastw, .vpbroadcastd, .vpbroadcastq => {
            const esz: u8 = switch (sub) {
                .vpbroadcastb => 1,
                .vpbroadcastw => 2,
                .vpbroadcastd => 4,
                else => 8,
            };
            const bits: u64 = if (ins.mem)
                try common.readMem(s, eaOf(s, ins), esz, ins.pfx.seg)
            else
                r.xmm[ins.rm][0];
            var word: u64 = bits;
            switch (sub) {
                .vpbroadcastb => word = (bits & 0xff) * 0x0101_0101_0101_0101,
                .vpbroadcastw => word = (bits & 0xffff) * 0x0001_0001_0001_0001,
                .vpbroadcastd => {
                    const d: u64 = bits & 0xffff_ffff;
                    word = d | (d << 32);
                },
                else => word = bits,
            }
            ymmPut(r, ins.reg, .{ word, word, if (hi) word else 0, if (hi) word else 0 }, hi);
        },
        // ---- movnt ----------------------------------------------------------
        .vmovntps, .vmovntpd, .vmovntdq => {
            if (!ins.mem) return common.ill(s, ins.raw);
            if (sub == .vmovntdq and eaOf(s, ins) & @as(u64, if (hi) 31 else 15) != 0)
                return common.misaligned(s, eaOf(s, ins));
            try avxWriteMem(s, ins, ymmGet(r, ins.reg));
        },
        .vmovntdqa => {
            if (!ins.mem) return common.ill(s, ins.raw);
            if (eaOf(s, ins) & @as(u64, if (hi) 31 else 15) != 0)
                return common.misaligned(s, eaOf(s, ins));
            ymmPut(r, ins.reg, try avxReadMem(s, ins), hi);
        },
        // ---- movmskb --------------------------------------------------------
        .vpmovmskb => {
            if (ins.md != 3) return common.ill(s, ins.raw);
            const v = ymmGet(r, ins.rm);
            const l = u8s(.{ v[0], v[1] });
            const h = u8s(.{ v[2], v[3] });
            var res: u64 = 0;
            inline for (0..16) |i| res |= @as(u64, l[i] >> 7) << @intCast(i);
            if (hi) {
                inline for (0..16) |i| res |= @as(u64, h[i] >> 7) << @intCast(16 + i);
            }
            common.regWrite(s.r, ins.reg, 4, false, res);
        },
        // ---- maskmov --------------------------------------------------------
        .vmaskmovps_load, .vmaskmovpd_load, .vpmaskmovd_load, .vpmaskmovq_load => {
            if (!ins.mem) return common.ill(s, ins.raw);
            const esz: u32 = switch (sub) {
                .vmaskmovps_load, .vpmaskmovd_load => 4,
                else => 8,
            };
            const mask = ymmGet(r, ins.vvvv);
            const ea = eaOf(s, ins);
            const total: u32 = if (hi) (if (esz == 4) 8 else 4) else (if (esz == 4) 4 else 2);
            var out: Ymm = .{ 0, 0, 0, 0 };
            var i: u32 = 0;
            while (i < total) : (i += 1) {
                const mbits: u64 = if (esz == 4)
                    mask[i / 2] >> @intCast((i % 2) * 32)
                else
                    mask[i];
                const on = if (esz == 4) (mbits & 0x8000_0000) != 0 else (mbits & 0x8000_0000_0000_0000) != 0;
                if (!on) continue;
                const v = try common.readMem(s, ea +% i * esz, @intCast(esz), ins.pfx.seg);
                if (esz == 4) {
                    out[i / 2] |= (v & 0xffff_ffff) << @intCast((i % 2) * 32);
                } else {
                    out[i] = v;
                }
            }
            ymmPut(r, ins.reg, out, hi);
        },
        .vmaskmovps_store, .vmaskmovpd_store, .vpmaskmovd_store, .vpmaskmovq_store => {
            if (!ins.mem) return common.ill(s, ins.raw);
            const esz: u32 = switch (sub) {
                .vmaskmovps_store, .vpmaskmovd_store => 4,
                else => 8,
            };
            const data = ymmGet(r, ins.reg);
            const mask = ymmGet(r, ins.vvvv);
            const ea = eaOf(s, ins);
            const total: u32 = if (hi) (if (esz == 4) 8 else 4) else (if (esz == 4) 4 else 2);
            var i: u32 = 0;
            while (i < total) : (i += 1) {
                const mbits: u64 = if (esz == 4)
                    mask[i / 2] >> @intCast((i % 2) * 32)
                else
                    mask[i];
                const on = if (esz == 4) (mbits & 0x8000_0000) != 0 else (mbits & 0x8000_0000_0000_0000) != 0;
                if (!on) continue;
                const v: u64 = if (esz == 4)
                    data[i / 2] >> @intCast((i % 2) * 32)
                else
                    data[i];
                try common.writeMem(s, ea +% i * esz, @intCast(esz), ins.pfx.seg, v);
            }
        },
        .vmaskmovdqu => {
            // ModRM.reg is the data source and ModRM.rm is the mask.
            const data = u8s(.{ r.xmm[ins.reg][0], r.xmm[ins.reg][1] });
            const mask = u8s(.{ r.xmm[ins.rm][0], r.xmm[ins.rm][1] });
            var i: usize = 0;
            while (i < 16) : (i += 1) {
                if (mask[i] & 0x80 != 0) try common.writeMem(s, r.rdi +% i, 1, 0, data[i]);
            }
        },
        // ---- Stage AVX-3: scalar / remaining packed FP ---------------------
        .vmovss_load => {
            const bits: u32 = @truncate(try common.readMem(s, eaOf(s, ins), 4, ins.pfx.seg));
            ymmPut(r, ins.reg, .{ bits, 0, 0, 0 }, false);
        },
        .vmovss_store => try common.writeMem(s, eaOf(s, ins), 4, ins.pfx.seg, r.xmm[ins.reg][0]),
        .vmovss_move => {
            const d = if (ins.form == 0) ins.reg else ins.rm;
            const s2 = if (ins.form == 0) ins.rm else ins.reg;
            const a = ymmGet(r, ins.vvvv);
            const lo = (a[0] & ~@as(u64, 0xffff_ffff)) | (r.xmm[s2][0] & 0xffff_ffff);
            ymmPut(r, d, .{ lo, a[1], 0, 0 }, false);
        },
        .vmovsd_load => {
            const bits = try common.readMem(s, eaOf(s, ins), 8, ins.pfx.seg);
            ymmPut(r, ins.reg, .{ bits, 0, 0, 0 }, false);
        },
        .vmovsd_store => try common.writeMem(s, eaOf(s, ins), 8, ins.pfx.seg, r.xmm[ins.reg][0]),
        .vmovsd_move => {
            const d = if (ins.form == 0) ins.reg else ins.rm;
            const s2 = if (ins.form == 0) ins.rm else ins.reg;
            const a = ymmGet(r, ins.vvvv);
            ymmPut(r, d, .{ r.xmm[s2][0], a[1], 0, 0 }, false);
        },
        .vmovlps, .vmovlpd => {
            if (ins.form == 1) {
                try common.writeMem(s, eaOf(s, ins), 8, ins.pfx.seg, r.xmm[ins.reg][0]);
            } else {
                const a = ymmGet(r, ins.vvvv);
                const v = try common.readMem(s, eaOf(s, ins), 8, ins.pfx.seg);
                ymmPut(r, ins.reg, .{ v, a[1], 0, 0 }, false);
            }
        },
        .vmovhps, .vmovhpd => {
            if (ins.form == 1) {
                try common.writeMem(s, eaOf(s, ins), 8, ins.pfx.seg, r.xmm[ins.reg][1]);
            } else {
                const a = ymmGet(r, ins.vvvv);
                const v = try common.readMem(s, eaOf(s, ins), 8, ins.pfx.seg);
                ymmPut(r, ins.reg, .{ a[0], v, 0, 0 }, false);
            }
        },
        .vmovhlps => {
            const a = ymmGet(r, ins.vvvv);
            ymmPut(r, ins.reg, .{ r.xmm[ins.rm][1], a[1], 0, 0 }, false);
        },
        .vmovlhps => {
            const a = ymmGet(r, ins.vvvv);
            ymmPut(r, ins.reg, .{ a[0], r.xmm[ins.rm][0], 0, 0 }, false);
        },
        .vunpcklps, .vunpckhps, .vunpcklpd, .vunpckhpd => {
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const lo = avxUnpck(sub, .{ a[0], a[1] }, .{ b[0], b[1] });
            var out: Ymm = .{ lo[0], lo[1], 0, 0 };
            if (hi) {
                const h = avxUnpck(sub, .{ a[2], a[3] }, .{ b[2], b[3] });
                out[2] = h[0];
                out[3] = h[1];
            }
            ymmPut(r, ins.reg, out, hi);
        },
        .vfloat => {
            const fop = ins.form & 0x0f;
            const pd = ins.form & 0x10 != 0;
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            var out: Ymm = .{ 0, 0, 0, 0 };
            if (pd) {
                const lo = vf64Lane(s.r, fop, .{ a[0], a[1] }, .{ b[0], b[1] });
                out[0] = lo[0];
                out[1] = lo[1];
                if (hi) {
                    const h = vf64Lane(s.r, fop, .{ a[2], a[3] }, .{ b[2], b[3] });
                    out[2] = h[0];
                    out[3] = h[1];
                }
            } else {
                const lo = vf32Lane(s.r, fop, .{ a[0], a[1] }, .{ b[0], b[1] });
                out[0] = lo[0];
                out[1] = lo[1];
                if (hi) {
                    const h = vf32Lane(s.r, fop, .{ a[2], a[3] }, .{ b[2], b[3] });
                    out[2] = h[0];
                    out[3] = h[1];
                }
            }
            ymmPut(r, ins.reg, out, hi);
        },
        .vscalar => {
            const sd = ins.form & 0x10 != 0;
            const a = ymmGet(r, ins.vvvv);
            const bbits: u64 = if (ins.mem)
                try common.readMem(s, eaOf(s, ins), if (sd) 8 else 4, ins.pfx.seg)
            else if (sd)
                r.xmm[ins.rm][0]
            else
                r.xmm[ins.rm][0] & 0xffff_ffff;
            const low = avxScalarExec(s, ins.form & 0x0f, sd, a, bbits);
            ymmPut(r, ins.reg, .{ low[0], low[1], 0, 0 }, false);
        },
        .vcmp => {
            const shape = ins.form & 3;
            const pred: u8 = @truncate(ins.imm & 0x1f);
            if (shape < 2) {
                const sd = shape == 1;
                const a = ymmGet(r, ins.vvvv);
                const bbits: u64 = if (ins.mem)
                    try common.readMem(s, eaOf(s, ins), if (sd) 8 else 4, ins.pfx.seg)
                else if (sd)
                    r.xmm[ins.rm][0]
                else
                    r.xmm[ins.rm][0] & 0xffff_ffff;
                const low = avxScalarCmp(s, pred, sd, a, bbits);
                ymmPut(r, ins.reg, .{ low[0], low[1], 0, 0 }, false);
            } else {
                const pd = shape == 3;
                const a = ymmGet(r, ins.vvvv);
                const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
                var out: Ymm = .{ 0, 0, 0, 0 };
                if (pd) {
                    const lo = avxPackedCmp64(s, pred, .{ a[0], a[1] }, .{ b[0], b[1] });
                    out[0] = lo[0];
                    out[1] = lo[1];
                    if (hi) {
                        const h = avxPackedCmp64(s, pred, .{ a[2], a[3] }, .{ b[2], b[3] });
                        out[2] = h[0];
                        out[3] = h[1];
                    }
                } else {
                    const lo = avxPackedCmp32(s, pred, .{ a[0], a[1] }, .{ b[0], b[1] });
                    out[0] = lo[0];
                    out[1] = lo[1];
                    if (hi) {
                        const h = avxPackedCmp32(s, pred, .{ a[2], a[3] }, .{ b[2], b[3] });
                        out[2] = h[0];
                        out[3] = h[1];
                    }
                }
                ymmPut(r, ins.reg, out, hi);
            }
        },
        .vround => {
            const shape = ins.form & 3;
            const imm: u8 = @truncate(ins.imm);
            if (shape < 2) {
                const pd = shape == 1;
                const src = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
                var out: Ymm = .{ 0, 0, 0, 0 };
                if (pd) {
                    const lo = Vec{ roundsdOp(s.r, src[0], imm), roundsdOp(s.r, src[1], imm) };
                    out[0] = lo[0];
                    out[1] = lo[1];
                    if (hi) {
                        const h = Vec{ roundsdOp(s.r, src[2], imm), roundsdOp(s.r, src[3], imm) };
                        out[2] = h[0];
                        out[3] = h[1];
                    }
                } else {
                    const l = u32s(.{ src[0], src[1] });
                    const lo = fromU32s(.{ roundssOp(s.r, l[0], imm), roundssOp(s.r, l[1], imm), roundssOp(s.r, l[2], imm), roundssOp(s.r, l[3], imm) });
                    out[0] = lo[0];
                    out[1] = lo[1];
                    if (hi) {
                        const hw = u32s(.{ src[2], src[3] });
                        const h = fromU32s(.{ roundssOp(s.r, hw[0], imm), roundssOp(s.r, hw[1], imm), roundssOp(s.r, hw[2], imm), roundssOp(s.r, hw[3], imm) });
                        out[2] = h[0];
                        out[3] = h[1];
                    }
                }
                ymmPut(r, ins.reg, out, hi);
            } else {
                const sd = shape == 3;
                const a = ymmGet(r, ins.vvvv);
                const bbits: u64 = if (ins.mem)
                    try common.readMem(s, eaOf(s, ins), if (sd) 8 else 4, ins.pfx.seg)
                else if (sd)
                    r.xmm[ins.rm][0]
                else
                    r.xmm[ins.rm][0] & 0xffff_ffff;
                if (sd) {
                    ymmPut(r, ins.reg, .{ roundsdOp(s.r, bbits, imm), a[1], 0, 0 }, false);
                } else {
                    const rv = roundssOp(s.r, @truncate(bbits), imm);
                    const lo = (a[0] & ~@as(u64, 0xffff_ffff)) | @as(u64, rv);
                    ymmPut(r, ins.reg, .{ lo, a[1], 0, 0 }, false);
                }
            }
        },
        .vinsertps => {
            const av = ymmGet(r, ins.vvvv);
            var res = u32s(.{ av[0], av[1] });
            const dl: u2 = @intCast((ins.imm >> 4) & 3);
            if (ins.mem) {
                res[dl] = @truncate(try common.readMem(s, eaOf(s, ins), 4, ins.pfx.seg));
            } else {
                const src = u32s(r.xmm[ins.rm]);
                const sl: u2 = @intCast((ins.imm >> 6) & 3);
                res[dl] = src[sl];
            }
            const z: u8 = @truncate(ins.imm & 0x0f);
            inline for (0..4) |i| {
                if (z & (@as(u8, 1) << @intCast(i)) != 0) res[i] = 0;
            }
            const out = fromU32s(res);
            ymmPut(r, ins.reg, .{ out[0], out[1], 0, 0 }, false);
        },
        .vextractps => {
            const v = u32s(r.xmm[ins.reg])[ins.imm & 3];
            if (ins.mem) {
                try common.writeMem(s, eaOf(s, ins), 4, ins.pfx.seg, v);
            } else common.regWrite(s.r, ins.rm, 4, ins.pfx.rex != 0, v);
        },
        .vdpps => {
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const imm: u8 = @truncate(ins.imm);
            const lo = dppsVec(s.r, .{ a[0], a[1] }, .{ b[0], b[1] }, imm);
            var out: Ymm = .{ lo[0], lo[1], 0, 0 };
            if (hi) {
                const h = dppsVec(s.r, .{ a[2], a[3] }, .{ b[2], b[3] }, imm);
                out[2] = h[0];
                out[3] = h[1];
            }
            ymmPut(r, ins.reg, out, hi);
        },
        .vdppd => {
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const lo = dppdVec(s.r, .{ a[0], a[1] }, .{ b[0], b[1] }, @truncate(ins.imm));
            ymmPut(r, ins.reg, .{ lo[0], lo[1], 0, 0 }, false);
        },
        .vcvtsi2f => {
            const sd = ins.form == 1;
            const iv = try rmRead(s, ins, ins.opsz);
            const sv = common.sextR(iv, ins.opsz * 8);
            var fl: u32 = 0;
            const a = ymmGet(r, ins.vvvv);
            if (sd) {
                const x = fpu.F64.fromInt(sv >> 63 != 0, if (sv >> 63 != 0) 0 -% sv else sv, mxcsrRm(s.r), &fl);
                mxcsrFlags(s.r, fl);
                ymmPut(r, ins.reg, .{ x, a[1], 0, 0 }, false);
            } else {
                const x = fpu.F32.fromInt(sv >> 63 != 0, if (sv >> 63 != 0) 0 -% sv else sv, mxcsrRm(s.r), &fl);
                mxcsrFlags(s.r, fl);
                const lo = (a[0] & ~@as(u64, 0xffff_ffff)) | @as(u64, x);
                ymmPut(r, ins.reg, .{ lo, a[1], 0, 0 }, false);
            }
        },
        .vcvtf2si => {
            const sd = ins.form & 1 != 0;
            const trunc = ins.form & 2 != 0;
            const sz: u8 = if (ins.opsz == 8) 8 else 4;
            const bits: u64 = if (ins.mem)
                try common.readMem(s, eaOf(s, ins), if (sd) 8 else 4, ins.pfx.seg)
            else
                r.xmm[ins.rm][0];
            var f: f64 = undefined;
            if (sd) {
                f = @bitCast(dazF64(bits, s.r));
            } else {
                f = @as(f32, @bitCast(dazF32(@truncate(bits), s.r)));
            }
            var iv: i64 = undefined;
            if (std.math.isNan(f)) {
                iv = if (sz == 8) std.math.minInt(i64) else std.math.minInt(i32);
                s.r.mxcsr |= 0x01;
            } else {
                const rr = if (trunc) @trunc(f) else roundRm(f, mxcsrRm(s.r));
                const limit: f64 = if (sz == 8) 9.2233720368547758e18 else 2147483648.0;
                if (rr >= limit or rr < -limit) {
                    iv = if (sz == 8) std.math.minInt(i64) else std.math.minInt(i32);
                    s.r.mxcsr |= 0x01;
                } else iv = @intFromFloat(rr);
                if (rr != f) s.r.mxcsr |= 0x20;
            }
            common.regWrite(s.r, ins.reg, sz, ins.pfx.rex != 0, @bitCast(iv));
        },
        .vcvtff => {
            const a = ymmGet(r, ins.vvvv);
            if (ins.form == 0) {
                const bits: u32 = @truncate(if (ins.mem)
                    try common.readMem(s, eaOf(s, ins), 4, ins.pfx.seg)
                else
                    r.xmm[ins.rm][0]);
                setDe(s.r, (s.r.mxcsr & 0x40) == 0 and denormF32(bits));
                var fl: u32 = 0;
                const d = fpu.F64.fromOther(u32, dazF32(bits, s.r), mxcsrRm(s.r), &fl);
                mxcsrFlags(s.r, fl);
                ymmPut(r, ins.reg, .{ d, a[1], 0, 0 }, false);
            } else {
                const bits: u64 = if (ins.mem)
                    try common.readMem(s, eaOf(s, ins), 8, ins.pfx.seg)
                else
                    r.xmm[ins.rm][0];
                setDe(s.r, (s.r.mxcsr & 0x40) == 0 and denormF64(bits));
                var fl: u32 = 0;
                const sb = fpu.F32.fromOther(u64, dazF64(bits, s.r), mxcsrRm(s.r), &fl);
                mxcsrFlags(s.r, fl);
                const lo = (a[0] & ~@as(u64, 0xffff_ffff)) | @as(u64, ftzF32(@as(u32, @bitCast(sb)), s.r));
                ymmPut(r, ins.reg, .{ lo, a[1], 0, 0 }, false);
            }
        },
        .vcvtpacked => {
            const form = ins.form;
            const sz: u8 = switch (form) {
                0, 1, 2 => if (hi) 32 else 16,
                3, 5 => if (hi) 16 else 8,
                4, 6, 7 => if (hi) 32 else 16,
                else => 16,
            };
            var src: Ymm = .{ 0, 0, 0, 0 };
            if (ins.mem) {
                if (sz == 32) {
                    src = try avxReadMem(s, ins);
                } else if (sz == 16) {
                    const v = try common.readMem128(s, eaOf(s, ins), ins.pfx.seg);
                    src = .{ v[0], v[1], 0, 0 };
                } else {
                    src = .{ try common.readMem(s, eaOf(s, ins), 8, ins.pfx.seg), 0, 0, 0 };
                }
            } else src = ymmGet(r, ins.rm);
            var fl: u32 = 0;
            const res = avxCvtPackedCompute(s, form, hi, src, &fl);
            mxcsrFlags(s.r, fl);
            ymmPut(r, ins.reg, res.out, res.whi);
        },
        .vpsllv, .vpsrlv, .vpsrav => {
            const a = ymmGet(r, ins.vvvv);
            const c = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const q = (sub == .vpsllv or sub == .vpsrlv) and ins.opsz == 8;
            const op: u8 = if (sub == .vpsllv) 0 else if (sub == .vpsrlv) 1 else 2;
            var out: Ymm = .{ 0, 0, 0, 0 };
            if (q) {
                const lo = varShift64(op, .{ a[0], a[1] }, .{ c[0], c[1] });
                out[0] = lo[0];
                out[1] = lo[1];
                if (hi) {
                    const h = varShift64(op, .{ a[2], a[3] }, .{ c[2], c[3] });
                    out[2] = h[0];
                    out[3] = h[1];
                }
            } else {
                const lo = varShift32(op, .{ a[0], a[1] }, .{ c[0], c[1] });
                out[0] = lo[0];
                out[1] = lo[1];
                if (hi) {
                    const h = varShift32(op, .{ a[2], a[3] }, .{ c[2], c[3] });
                    out[2] = h[0];
                    out[3] = h[1];
                }
            }
            ymmPut(r, ins.reg, out, hi);
        },
        .vfma => {
            const kind = ins.form & 3;
            const order = (ins.form >> 2) & 3;
            const scalar = ins.form & 0x10 != 0;
            const is_d = ins.opsz == 8;
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const d = ymmGet(r, ins.reg);
            const rm = mxcsrRm(s.r);
            var fl: u32 = 0;
            if (scalar) {
                if (is_d) {
                    const res = fma64(kind, order, dazF64(d[0], s.r), dazF64(a[0], s.r), dazF64(b[0], s.r), rm, &fl);
                    mxcsrFlags(s.r, fl);
                    ymmPut(r, ins.reg, .{ ftzF64(res, s.r), d[1], 0, 0 }, false);
                } else {
                    const res = fma32(kind, order, dazF32(@truncate(d[0]), s.r), dazF32(@truncate(a[0]), s.r), dazF32(@truncate(b[0]), s.r), rm, &fl);
                    mxcsrFlags(s.r, fl);
                    const lo = (d[0] & ~@as(u64, 0xffff_ffff)) | @as(u64, ftzF32(res, s.r));
                    ymmPut(r, ins.reg, .{ lo, d[1], 0, 0 }, false);
                }
            } else {
                var out: Ymm = .{ 0, 0, 0, 0 };
                if (is_d) {
                    const lo = fma64Lane(kind, order, .{ d[0], d[1] }, .{ a[0], a[1] }, .{ b[0], b[1] }, s, &fl);
                    out[0] = lo[0];
                    out[1] = lo[1];
                    if (hi) {
                        const h = fma64Lane(kind, order, .{ d[2], d[3] }, .{ a[2], a[3] }, .{ b[2], b[3] }, s, &fl);
                        out[2] = h[0];
                        out[3] = h[1];
                    }
                } else {
                    const lo = fma32Lane(kind, order, .{ d[0], d[1] }, .{ a[0], a[1] }, .{ b[0], b[1] }, s, &fl);
                    out[0] = lo[0];
                    out[1] = lo[1];
                    if (hi) {
                        const h = fma32Lane(kind, order, .{ d[2], d[3] }, .{ a[2], a[3] }, .{ b[2], b[3] }, s, &fl);
                        out[2] = h[0];
                        out[3] = h[1];
                    }
                }
                mxcsrFlags(s.r, fl);
                ymmPut(r, ins.reg, out, hi);
            }
        },
        .vgather => {
            const idx_q = ins.form & 1 != 0;
            const data_q = ins.form & 2 != 0;
            const cnt8 = ins.form & 4 != 0;
            // The 128-bit VGATHERQPS/VPGATHERQD forms gather two elements.
            const count: u32 = if (!hi) 2 else if (cnt8) 8 else 4;
            const esz: u32 = if (data_q) 8 else 4;
            const wide = count * esz == 32;
            const base: u64 = if (ins.has_base) common.regRead(r, ins.base, 8, true) else 0;
            const idxv = ymmGet(r, ins.sib_index);
            const dst_reg: u4 = ins.reg;
            const mask_reg: u4 = ins.vvvv;
            var dst = ymmGet(r, dst_reg);
            var mask = ymmGet(r, mask_reg);
            if (!hi) {
                dst[1] = 0;
                mask[1] = 0;
            }
            const disp: u64 = @bitCast(ins.disp);
            var i: u32 = 0;
            while (i < count) : (i += 1) {
                const mbits: u64 = if (esz == 4) mask[i / 2] >> @intCast((i % 2) * 32) else mask[i];
                const on = if (esz == 4) (mbits & 0x8000_0000) != 0 else (mbits & 0x8000_0000_0000_0000) != 0;
                if (!on) continue;
                const ibits: u64 = if (idx_q)
                    idxv[i]
                else
                    @as(u32, @truncate(idxv[i / 2] >> @intCast((i % 2) * 32)));
                const idx: u64 = if (idx_q)
                    ibits
                else
                    @bitCast(@as(i64, @as(i32, @bitCast(@as(u32, @truncate(ibits))))));
                const ea = base +% disp +% (idx *% (@as(u64, 1) << @intCast(ins.scale)));
                const v = common.readMem(s, ea, @intCast(esz), ins.pfx.seg) catch |e| {
                    ymmPut(r, dst_reg, dst, wide);
                    ymmPut(r, mask_reg, mask, wide);
                    return e;
                };
                if (esz == 4) {
                    const sh: u6 = @intCast((i % 2) * 32);
                    dst[i / 2] = (dst[i / 2] & ~(@as(u64, 0xffff_ffff) << sh)) | ((v & 0xffff_ffff) << sh);
                    mask[i / 2] &= ~(@as(u64, 0xffff_ffff) << sh);
                } else {
                    dst[i] = v;
                    mask[i] = 0;
                }
            }
            ymmPut(r, dst_reg, dst, wide);
            ymmPut(r, mask_reg, mask, wide);
        },
        // ---- F16C -----------------------------------------------------------
        .vcvtph2ps => {
            const n: u32 = if (hi) 8 else 4;
            var src_bits: [8]u16 = @splat(0);
            if (ins.mem) {
                if (hi) {
                    const v = try common.readMem128(s, eaOf(s, ins), ins.pfx.seg);
                    const w = u16s(v);
                    for (0..8) |i| src_bits[i] = w[i];
                } else {
                    const v = try common.readMem(s, eaOf(s, ins), 8, ins.pfx.seg);
                    for (0..4) |i| src_bits[i] = @truncate(v >> @intCast(i * 16));
                }
            } else {
                const w = u16s(r.xmm[ins.rm]);
                for (0..8) |i| src_bits[i] = w[i];
            }
            var fl: u32 = 0;
            var r32: [8]u32 = @splat(0);
            for (0..n) |i| r32[i] = f16ToF32(src_bits[i], &fl);
            s.r.mxcsr |= fl;
            const lo = fromU32s(.{ r32[0], r32[1], r32[2], r32[3] });
            var out: Ymm = .{ lo[0], lo[1], 0, 0 };
            if (hi) {
                const h = fromU32s(.{ r32[4], r32[5], r32[6], r32[7] });
                out[2] = h[0];
                out[3] = h[1];
            }
            ymmPut(r, ins.reg, out, hi);
        },
        .vcvtps2ph => {
            const src = ymmGet(r, ins.reg);
            const imm: u8 = @truncate(ins.imm);
            const rc: u2 = if (imm & 4 != 0)
                @intCast((r.mxcsr >> 13) & 3)
            else
                @intCast(imm & 3);
            const daz = r.mxcsr & 0x40 != 0;
            const n: u32 = if (hi) 8 else 4;
            const sl = u32s(.{ src[0], src[1] });
            const sh = u32s(.{ src[2], src[3] });
            var fl: u32 = 0;
            var halves: [8]u16 = @splat(0);
            for (0..n) |i| {
                const bits = if (i < 4) sl[i] else sh[i - 4];
                halves[i] = f32ToF16(bits, rc, daz, &fl);
            }
            const v = fromU16s(halves);
            if (ins.mem) {
                if (hi) {
                    try common.writeMem128(s, eaOf(s, ins), ins.pfx.seg, v);
                } else {
                    try common.writeMem(s, eaOf(s, ins), 8, ins.pfx.seg, v[0]);
                }
            } else {
                ymmPut(r, ins.rm, .{ v[0], v[1], 0, 0 }, false);
            }
            s.r.mxcsr |= fl;
        },
        // ---- Stage AVX-4: remaining AVX and VEX forms of advertised SSE ----
        .vlddqu => {
            if (!ins.mem) return common.ill(s, ins.raw);
            ymmPut(r, ins.reg, try avxReadMem(s, ins), hi);
        },
        .vmovd => {
            if (ins.form == 0) {
                const v = try rmRead(s, ins, ins.opsz);
                ymmPut(r, ins.reg, .{ v, 0, 0, 0 }, false);
            } else {
                const v = if (ins.opsz == 8) r.xmm[ins.reg][0] else r.xmm[ins.reg][0] & 0xffff_ffff;
                try rmWrite(s, ins, ins.opsz, v);
            }
        },
        .vmovq => {
            if (ins.form == 0) {
                const v: u64 = if (ins.mem)
                    try common.readMem(s, eaOf(s, ins), 8, ins.pfx.seg)
                else
                    r.xmm[ins.rm][0];
                ymmPut(r, ins.reg, .{ v, 0, 0, 0 }, false);
            } else {
                if (ins.mem) {
                    try common.writeMem(s, eaOf(s, ins), 8, ins.pfx.seg, r.xmm[ins.reg][0]);
                } else {
                    ymmPut(r, ins.rm, .{ r.xmm[ins.reg][0], 0, 0, 0 }, false);
                }
            }
        },
        .vpinsr => {
            const a = ymmGet(r, ins.vvvv);
            const form = ins.form;
            const size: u8 = switch (form) {
                0 => 1,
                1 => 2,
                2 => 4,
                else => 8,
            };
            const v = try rmRead(s, ins, size);
            var lo = Vec{ a[0], a[1] };
            switch (form) {
                0 => {
                    const idx: u4 = @intCast(ins.imm & 0x0f);
                    const sh: u6 = @intCast(@as(u32, idx & 7) * 8);
                    const half: usize = idx >> 3;
                    lo[half] = (lo[half] & ~(@as(u64, 0xff) << sh)) | ((v & 0xff) << sh);
                },
                1 => {
                    const idx: u3 = @intCast(@as(u8, @truncate(ins.imm & 7)));
                    const sh: u6 = @intCast(@as(u32, idx & 3) * 16);
                    const half: usize = idx >> 2;
                    lo[half] = (lo[half] & ~(@as(u64, 0xffff) << sh)) | ((v & 0xffff) << sh);
                },
                2 => {
                    const idx: u2 = @intCast(ins.imm & 3);
                    const sh: u6 = @intCast(@as(u32, idx & 1) * 32);
                    const half: usize = idx >> 1;
                    lo[half] = (lo[half] & ~(@as(u64, 0xffff_ffff) << sh)) | ((v & 0xffff_ffff) << sh);
                },
                else => {
                    const half: usize = @intCast(ins.imm & 1);
                    lo[half] = v;
                },
            }
            ymmPut(r, ins.reg, .{ lo[0], lo[1], 0, 0 }, false);
        },
        .vpextr => {
            var tmp = ins.*;
            tmp.op = .sse;
            switch (ins.form) {
                0 => tmp.sse = .pextrb,
                1 => tmp.sse = .pextrw,
                2 => tmp.sse = .pextrw4,
                else => {
                    tmp.sse = .pextrd;
                    tmp.opsz = if (ins.opsz == 8) 8 else 4;
                },
            }
            return sseOp(s, &tmp);
        },
        .vmpsadbw => {
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const lo = mpsadbwVec(.{ a[0], a[1] }, .{ b[0], b[1] }, @truncate(ins.imm));
            ymmPut(r, ins.reg, .{ lo[0], lo[1], 0, 0 }, false);
        },
        .vpcmpistri, .vpcmpistrm, .vpcmpestri, .vpcmpestrm => {
            var tmp = ins.*;
            tmp.op = .sse;
            tmp.sse = switch (sub) {
                .vpcmpistri => .pcmpistri,
                .vpcmpistrm => .pcmpistrm,
                .vpcmpestri => .pcmpestri,
                else => .pcmpestrm,
            };
            const e = try sseOp(s, &tmp);
            if (sub == .vpcmpistrm or sub == .vpcmpestrm) s.r.ymm_hi[0] = .{ 0, 0 };
            return e;
        },
        .vaesimc => {
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            var st = u8s(.{ b[0], b[1] });
            aesInvMixColumns(&st);
            const out = fromU8s(st);
            ymmPut(r, ins.reg, .{ out[0], out[1], 0, 0 }, false);
        },
        .vaesenc, .vaesenclast, .vaesdec, .vaesdeclast => {
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const dec = sub == .vaesdec or sub == .vaesdeclast;
            const last = sub == .vaesenclast or sub == .vaesdeclast;
            const out = if (dec)
                (if (last) aesRound(.{ a[0], a[1] }, .{ b[0], b[1] }, true, true) else aesRound(.{ a[0], a[1] }, .{ b[0], b[1] }, true, false))
            else
                (if (last) aesRound(.{ a[0], a[1] }, .{ b[0], b[1] }, false, true) else aesRound(.{ a[0], a[1] }, .{ b[0], b[1] }, false, false));
            ymmPut(r, ins.reg, .{ out[0], out[1], 0, 0 }, false);
        },
        .vaeskeygenassist => {
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const w = u32s(.{ b[0], b[1] });
            const rcon: u32 = @as(u8, @truncate(ins.imm));
            const s1 = aesSubWord(w[1]);
            const s3 = aesSubWord(w[3]);
            const out = fromU32s(.{ s1, aesRotWord(s1) ^ rcon, s3, aesRotWord(s3) ^ rcon });
            ymmPut(r, ins.reg, .{ out[0], out[1], 0, 0 }, false);
        },
        .vpclmulqdq => {
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const q1: u64 = if (ins.imm & 1 != 0) a[1] else a[0];
            const q2: u64 = if (ins.imm & 0x10 != 0) b[1] else b[0];
            const p = clmul64(q1, q2);
            ymmPut(r, ins.reg, .{ @truncate(p), @truncate(p >> 64), 0, 0 }, false);
        },
        .vaddsubps, .vaddsubpd, .vhaddps, .vhaddpd, .vhsubps, .vhsubpd => {
            const a = ymmGet(r, ins.vvvv);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const lo = avxHoriz(sub, .{ a[0], a[1] }, .{ b[0], b[1] });
            var out: Ymm = .{ lo[0], lo[1], 0, 0 };
            if (hi) {
                const h = avxHoriz(sub, .{ a[2], a[3] }, .{ b[2], b[3] });
                out[2] = h[0];
                out[3] = h[1];
            }
            ymmPut(r, ins.reg, out, hi);
        },
        .vmovsldup, .vmovshdup, .vmovddup => {
            const src = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const lo = avxMovDup(sub, .{ src[0], src[1] });
            var out: Ymm = .{ lo[0], lo[1], 0, 0 };
            if (hi) {
                const h = avxMovDup(sub, .{ src[2], src[3] });
                out[2] = h[0];
                out[3] = h[1];
            }
            ymmPut(r, ins.reg, out, hi);
        },
        .vmovmskps => {
            if (ins.md != 3) return common.ill(s, ins.raw);
            const v = ymmGet(r, ins.rm);
            const l = u32s(.{ v[0], v[1] });
            const h = u32s(.{ v[2], v[3] });
            var res: u64 = 0;
            inline for (0..4) |i| res |= @as(u64, l[i] >> 31) << @intCast(i);
            if (hi) {
                inline for (0..4) |i| res |= @as(u64, h[i] >> 31) << @intCast(4 + i);
            }
            common.regWrite(s.r, ins.reg, 4, false, res);
        },
        .vmovmskpd => {
            if (ins.md != 3) return common.ill(s, ins.raw);
            const v = ymmGet(r, ins.rm);
            var res: u64 = 0;
            inline for (0..2) |i| res |= ((v[i] >> 63) & 1) << @intCast(i);
            if (hi) {
                inline for (0..2) |i| res |= ((v[2 + i] >> 63) & 1) << @intCast(2 + i);
            }
            common.regWrite(s.r, ins.reg, 4, false, res);
        },
        .vcomiss, .vucomiss, .vcomisd, .vucomisd => {
            var tmp = ins.*;
            tmp.op = .sse;
            tmp.sse = switch (sub) {
                .vcomiss => .comiss,
                .vucomiss => .ucomiss,
                .vcomisd => .comisd,
                else => .ucomisd,
            };
            return sseOp(s, &tmp);
        },
        .vtestps, .vtestpd => {
            const a = ymmGet(r, ins.reg);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            const pd = sub == .vtestpd;
            const sign: u64 = if (pd) 0x8000_0000_0000_0000 else 0x8000_0000_8000_0000;
            const n: usize = if (hi) 4 else 2;
            var andv: u64 = 0;
            var andn: u64 = 0;
            var i: usize = 0;
            while (i < n) : (i += 1) {
                andv |= a[i] & b[i] & sign;
                andn |= ~a[i] & b[i] & sign;
            }
            s.r.eflags &= ~(state.ZF | state.CF | state.OF | state.SF | state.AF | state.PF);
            if (andv == 0) s.r.eflags |= state.ZF;
            if (andn == 0) s.r.eflags |= state.CF;
        },
        .vphminposuw => {
            var tmp = ins.*;
            tmp.op = .sse;
            tmp.sse = .phminposuw;
            const e = try sseOp(s, &tmp);
            s.r.ymm_hi[ins.reg] = .{ 0, 0 };
            return e;
        },
        .vldmxcsr, .vstmxcsr => {
            var tmp = ins.*;
            tmp.op = .sse;
            tmp.sse = if (sub == .vldmxcsr) .ldmxcsr else .stmxcsr;
            return sseOp(s, &tmp);
        },
        // ---- AVX-512 Stage 1 (unadvertised) ---------------------------------
        .evex_mov_load => return evexMoveExec(s, ins, true),
        .evex_mov_store => return evexMoveExec(s, ins, false),
        .evex_fp => return evexFpExec(s, ins),
        .evex_int => return evexIntExec(s, ins),
        .evex_cmpk => return evexCmpExec(s, ins),
        .kmask => return kmaskExec(s, ins),
        // ---- vptest ---------------------------------------------------------
        .vptest => {
            const a = ymmGet(r, ins.reg);
            const b = if (ins.mem) try avxReadMem(s, ins) else ymmGet(r, ins.rm);
            var andv: u64 = 0;
            var andn: u64 = 0;
            inline for (0..4) |i| {
                andv |= a[i] & b[i];
                andn |= ~a[i] & b[i];
            }
            s.r.eflags &= ~(state.ZF | state.CF | state.OF | state.SF | state.AF | state.PF);
            if (andv == 0) s.r.eflags |= state.ZF;
            if (andn == 0) s.r.eflags |= state.CF;
        },
    }
    return .next;
}

/// ROUNDSS: integral rounding of the source with imm8 bits 1:0
/// (or MXCSR.RC when bit 2 is set); bit 3 suppresses PE. NaN quieting is
/// hardware-exact for this new op; existing NaN-payload behavior is
/// untouched.
fn roundssOp(r: *Regs, bits: u32, imm8: u8) u32 {
    const daz = r.mxcsr & 0x40 != 0;
    const src = if (daz and denormF32(bits)) bits & 0x8000_0000 else bits;
    const imm: u8 = imm8 & 0x0f;
    const mode: u32 = if (imm & 4 != 0) mxcsrRm(r) else switch (imm & 3) {
        0 => fpu.RNE,
        1 => fpu.RDN,
        2 => fpu.RUP,
        else => fpu.RTZ,
    };
    const f: f32 = @bitCast(src);
    var out: u32 = src;
    if (std.math.isNan(f)) {
        if (snanF32(src)) {
            out = src | 0x0040_0000;
            r.mxcsr |= 0x01;
        }
    } else if (!std.math.isInf(f) and f != 0) {
        const rr = roundRm(@as(f64, f), mode);
        out = @bitCast(@as(f32, @floatCast(rr)));
        if (imm & 8 == 0 and rr != @as(f64, f)) r.mxcsr |= 0x20;
    }
    return out;
}

// ---- PCMPESTRI/PCMPESTRM/PCMPISTRI/PCMPISTRM (SSE4.2 string compare) --------
//
// The first operand (ModRM.reg, xmm1) is the needle/set; the second
// (ModRM.rm, xmm2/m128) is the haystack. IntRes2 is bit-indexed by the
// haystack element. Explicit forms take their lengths from the absolute
// value of EAX/EDX (RAX/RDX with REX.W), saturating at 16 (8); implicit
// forms stop at the first NUL element. The aggregation, validity override,
// polarity, flag, index and mask rules mirror the Intel SDM (Section 4.1)
// and are differential-tested against the host.

fn pcmpElem(v: Vec, i: u32, word: bool) u16 {
    return if (word) u16s(v)[i] else u8s(v)[i];
}

fn pcmpEq(a: Vec, i: u32, b: Vec, j: u32, word: bool) bool {
    return pcmpElem(a, i, word) == pcmpElem(b, j, word);
}

/// A range bound comparison: even needle elements are lower bounds
/// (`a[i] <= b[j]`), odd elements are upper bounds (`a[i] >= b[j]`).
fn pcmpRange(a: Vec, i: u32, b: Vec, j: u32, word: bool, signed: bool, lower: bool) bool {
    if (word) {
        const av = pcmpElem(a, i, true);
        const bv = pcmpElem(b, j, true);
        if (signed) {
            const as: i16 = @bitCast(av);
            const bs: i16 = @bitCast(bv);
            return if (lower) as <= bs else as >= bs;
        }
        return if (lower) av <= bv else av >= bv;
    }
    const av: u8 = @truncate(pcmpElem(a, i, false));
    const bv: u8 = @truncate(pcmpElem(b, j, false));
    if (signed) {
        const as: i8 = @bitCast(av);
        const bs: i8 = @bitCast(bv);
        return if (lower) as <= bs else as >= bs;
    }
    return if (lower) av <= bv else av >= bv;
}

/// Explicit length: |value| saturated to 16 (byte mode) or 8 (word mode).
fn pcmpFindEosExplicit(r: i64, word: bool) u32 {
    const limit: i64 = if (word) 8 else 16;
    if (r > limit or r < -limit) return @intCast(limit);
    return @intCast(if (r < 0) -r else r);
}

/// Implicit length: index of the first NUL element, or the element count.
fn pcmpFindEosImplicit(v: Vec, word: bool) u32 {
    const n: u32 = if (word) 8 else 16;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (pcmpElem(v, i, word) == 0) return i;
    }
    return n;
}

/// Out-of-range elements: equal any/ranges require both valid; equal each
/// treats two invalid elements as equal; equal ordered succeeds once the
/// needle is exhausted and fails on an invalid haystack element.
fn pcmpOverride(val: bool, i_valid: bool, j_valid: bool, agg: u2) bool {
    return switch (agg) {
        0, 1 => if (!i_valid or !j_valid) false else val,
        2 => if (!i_valid) !j_valid else if (!j_valid) false else val,
        3 => if (!i_valid) true else if (!j_valid) false else val,
    };
}

fn pcmpstrOp(s: St, ins: *const Insn) Error!Exit {
    const a = s.r.xmm[ins.reg];
    const b = try sseSrc(s, ins);
    const imm = @as(u8, @truncate(ins.imm));
    const word = imm & 1 != 0;
    const is_signed = imm & 2 != 0;
    const agg: u2 = @intCast((imm >> 2) & 3);
    const pol: u2 = @intCast((imm >> 4) & 3);
    const n: u32 = if (word) 8 else 16;
    const explicit = ins.sse == .pcmpestrm or ins.sse == .pcmpestri;

    const len1: u32 = if (explicit) blk: {
        const r: i64 = if (ins.pfx.w()) @as(i64, @bitCast(s.r.rax)) else @as(i64, @as(i32, @bitCast(@as(u32, @truncate(s.r.rax)))));
        break :blk pcmpFindEosExplicit(r, word);
    } else pcmpFindEosImplicit(a, word);
    const len2: u32 = if (explicit) blk: {
        const r: i64 = if (ins.pfx.w()) @as(i64, @bitCast(s.r.rdx)) else @as(i64, @as(i32, @bitCast(@as(u32, @truncate(s.r.rdx)))));
        break :blk pcmpFindEosExplicit(r, word);
    } else pcmpFindEosImplicit(b, word);

    var result: u32 = 0;
    switch (agg) {
        0 => { // equal any
            var j: u32 = 0;
            while (j < n) : (j += 1) {
                var i: u32 = 0;
                while (i < n) : (i += 1) {
                    if (pcmpOverride(pcmpEq(a, i, b, j, word), i < len1, j < len2, agg)) {
                        result |= @as(u32, 1) << @intCast(j);
                        break;
                    }
                }
            }
        },
        1 => { // ranges (needle pairs: even = lower bound, odd = upper)
            var j: u32 = 0;
            while (j < n) : (j += 1) {
                var i: u32 = 0;
                while (i < n) : (i += 2) {
                    const lo = pcmpRange(a, i, b, j, word, is_signed, true);
                    const hi = pcmpRange(a, i + 1, b, j, word, is_signed, false);
                    if (pcmpOverride(lo, i < len1, j < len2, agg) and
                        pcmpOverride(hi, i + 1 < len1, j < len2, agg))
                    {
                        result |= @as(u32, 1) << @intCast(j);
                        break;
                    }
                }
            }
        },
        2 => { // equal each
            var j: u32 = 0;
            while (j < n) : (j += 1) {
                if (pcmpOverride(pcmpEq(a, j, b, j, word), j < len1, j < len2, agg)) {
                    result |= @as(u32, 1) << @intCast(j);
                }
            }
        },
        else => { // equal ordered (needle a at each haystack position)
            var j: u32 = 0;
            while (j < n) : (j += 1) {
                var res = true;
                var i: u32 = 0;
                while (i < n - j) : (i += 1) {
                    const k = j + i;
                    if (!pcmpOverride(pcmpEq(a, i, b, k, word), i < len1, k < len2, agg)) {
                        res = false;
                        break;
                    }
                }
                if (res) result |= @as(u32, 1) << @intCast(j);
            }
        },
    }

    // Polarity: 0/2 leave the result; 1 complements every element; 3
    // flips only the valid haystack elements.
    switch (pol) {
        0, 2 => {},
        1 => result ^= if (word) 0xff else 0xffff,
        else => {
            var j: u32 = 0;
            while (j < n) : (j += 1) {
                if (j < len2) result ^= @as(u32, 1) << @intCast(j);
            }
        },
    }

    // Flags: CF = any match, SF = operand 1 shorter, ZF = operand 2
    // shorter, OF = IntRes2[0]; AF and PF are cleared.
    s.r.eflags &= ~(state.CF | state.PF | state.AF | state.ZF | state.SF | state.OF);
    if (result != 0) s.r.eflags |= state.CF;
    if (len1 < n) s.r.eflags |= state.SF;
    if (len2 < n) s.r.eflags |= state.ZF;
    if (result & 1 != 0) s.r.eflags |= state.OF;

    if (ins.sse == .pcmpestri or ins.sse == .pcmpistri) {
        var idx: u32 = n;
        if (imm & 0x40 != 0) {
            var j: i32 = @as(i32, @intCast(n)) - 1;
            while (j >= 0) : (j -= 1) {
                if (result & (@as(u32, 1) << @intCast(j)) != 0) {
                    idx = @intCast(j);
                    break;
                }
            }
        } else {
            var j: u32 = 0;
            while (j < n) : (j += 1) {
                if (result & (@as(u32, 1) << @intCast(j)) != 0) {
                    idx = j;
                    break;
                }
            }
        }
        s.r.rcx = idx;
    } else if (imm & 0x40 != 0) {
        // Unit mask: one all-ones element per set bit.
        if (word) {
            var r: [8]u16 = undefined;
            for (0..8) |i| r[i] = if (result & (@as(u32, 1) << @intCast(i)) != 0) 0xffff else 0;
            s.r.xmm[0] = fromU16s(r);
        } else {
            var r: [16]u8 = undefined;
            for (0..16) |i| r[i] = if (result & (@as(u32, 1) << @intCast(i)) != 0) 0xff else 0;
            s.r.xmm[0] = fromU8s(r);
        }
    } else {
        // Bit mask: the low element bits, zero-extended to 128.
        s.r.xmm[0] = .{ result, 0 };
    }
    return .next;
}

/// ROUNDSD: the f64 sibling of ROUNDSS (same imm8 control bits, NaN
/// quieting, DAZ and PE rules).
fn roundsdOp(r: *Regs, bits: u64, imm8: u8) u64 {
    const daz = r.mxcsr & 0x40 != 0;
    const src = if (daz and denormF64(bits)) bits & 0x8000_0000_0000_0000 else bits;
    const imm: u8 = imm8 & 0x0f;
    const mode: u32 = if (imm & 4 != 0) mxcsrRm(r) else switch (imm & 3) {
        0 => fpu.RNE,
        1 => fpu.RDN,
        2 => fpu.RUP,
        else => fpu.RTZ,
    };
    const f: f64 = @bitCast(src);
    var out: u64 = src;
    if (std.math.isNan(f)) {
        if (snanF64(src)) {
            out = src | 0x0008_0000_0000_0000;
            r.mxcsr |= 0x01;
        }
    } else if (!std.math.isInf(f) and f != 0) {
        const rr = roundRm(f, mode);
        out = @bitCast(rr);
        if (imm & 8 == 0 and rr != f) r.mxcsr |= 0x20;
    }
    return out;
}

fn packMinMax(op: Sse, a: Vec, b: Vec) Vec {
    switch (op) {
        .pminsb, .pmaxsb => {
            const x: [16]i8 = @bitCast(a);
            const y: [16]i8 = @bitCast(b);
            var r: [16]u8 = undefined;
            inline for (0..16) |i| r[i] = @bitCast(if (op == .pminsb) @min(x[i], y[i]) else @max(x[i], y[i]));
            return fromU8s(r);
        },
        .pminuw, .pmaxuw => {
            const x = u16s(a);
            const y = u16s(b);
            var r: [8]u16 = undefined;
            inline for (0..8) |i| r[i] = if (op == .pminuw) @min(x[i], y[i]) else @max(x[i], y[i]);
            return fromU16s(r);
        },
        .pminsd, .pmaxsd => {
            const x: [4]i32 = @bitCast(a);
            const y: [4]i32 = @bitCast(b);
            var r: [4]u32 = undefined;
            inline for (0..4) |i| r[i] = @bitCast(if (op == .pminsd) @min(x[i], y[i]) else @max(x[i], y[i]));
            return fromU32s(r);
        },
        else => {
            const x = u32s(a);
            const y = u32s(b);
            var r: [4]u32 = undefined;
            inline for (0..4) |i| r[i] = if (op == .pminud) @min(x[i], y[i]) else @max(x[i], y[i]);
            return fromU32s(r);
        },
    }
}

/// PMULHRSW: signed 16-bit multiply with rounding and a 15-bit shift.
fn packMulhrs(a: Vec, b: Vec) Vec {
    const x: [8]i16 = @bitCast(a);
    const y: [8]i16 = @bitCast(b);
    var r: [8]u16 = undefined;
    inline for (0..8) |i| {
        const p: i32 = @as(i32, x[i]) * @as(i32, y[i]);
        const s = (p + 0x4000) >> 15;
        r[i] = @bitCast(@as(i16, @truncate(s)));
    }
    return fromU16s(r);
}

// ---- AES-NI / PCLMULQDQ ---------------------------------------------------------

const aes_sbox = [256]u8{
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
};

const aes_inv_sbox = [256]u8{
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d,
};

inline fn aesXtime(a: u8) u8 {
    return (a << 1) ^ (if (a & 0x80 != 0) @as(u8, 0x1b) else 0);
}

fn aesMixColumns(st: *[16]u8) void {
    var c: usize = 0;
    while (c < 4) : (c += 1) {
        const a0 = st[c * 4 + 0];
        const a1 = st[c * 4 + 1];
        const a2 = st[c * 4 + 2];
        const a3 = st[c * 4 + 3];
        const x0 = aesXtime(a0);
        const x1 = aesXtime(a1);
        const x2 = aesXtime(a2);
        const x3 = aesXtime(a3);
        st[c * 4 + 0] = x0 ^ (x1 ^ a1) ^ a2 ^ a3;
        st[c * 4 + 1] = a0 ^ x1 ^ (x2 ^ a2) ^ a3;
        st[c * 4 + 2] = a0 ^ a1 ^ x2 ^ (x3 ^ a3);
        st[c * 4 + 3] = (x0 ^ a0) ^ a1 ^ a2 ^ x3;
    }
}

fn aesInvMixColumns(st: *[16]u8) void {
    var c: usize = 0;
    while (c < 4) : (c += 1) {
        const a0 = st[c * 4 + 0];
        const a1 = st[c * 4 + 1];
        const a2 = st[c * 4 + 2];
        const a3 = st[c * 4 + 3];
        const x2_0 = aesXtime(a0);
        const x4_0 = aesXtime(x2_0);
        const x8_0 = aesXtime(x4_0);
        const x2_1 = aesXtime(a1);
        const x4_1 = aesXtime(x2_1);
        const x8_1 = aesXtime(x4_1);
        const x2_2 = aesXtime(a2);
        const x4_2 = aesXtime(x2_2);
        const x8_2 = aesXtime(x4_2);
        const x2_3 = aesXtime(a3);
        const x4_3 = aesXtime(x2_3);
        const x8_3 = aesXtime(x4_3);
        st[c * 4 + 0] = (x8_0 ^ x4_0 ^ x2_0) ^ (x8_1 ^ x2_1) ^ a1 ^ (x8_2 ^ x4_2 ^ a2) ^ (x8_3 ^ a3);
        st[c * 4 + 1] = (x8_0 ^ a0) ^ (x8_1 ^ x4_1 ^ x2_1) ^ (x8_2 ^ x2_2) ^ a2 ^ (x8_3 ^ x4_3 ^ a3);
        st[c * 4 + 2] = (x8_0 ^ x4_0 ^ a0) ^ (x8_1 ^ a1) ^ (x8_2 ^ x4_2 ^ x2_2) ^ (x8_3 ^ x2_3) ^ a3;
        st[c * 4 + 3] = (x8_0 ^ x2_0) ^ a0 ^ (x8_1 ^ x4_1 ^ a1) ^ (x8_2 ^ a2) ^ (x8_3 ^ x4_3 ^ x2_3);
    }
}

fn aesSubBytes(st: *[16]u8) void {
    for (st) |*b| b.* = aes_sbox[b.*];
}
fn aesInvSubBytes(st: *[16]u8) void {
    for (st) |*b| b.* = aes_inv_sbox[b.*];
}
fn aesShiftRows(s: [16]u8) [16]u8 {
    return .{ s[0], s[5], s[10], s[15], s[4], s[9], s[14], s[3], s[8], s[13], s[2], s[7], s[12], s[1], s[6], s[11] };
}
fn aesInvShiftRows(s: [16]u8) [16]u8 {
    return .{ s[0], s[13], s[10], s[7], s[4], s[1], s[14], s[11], s[8], s[5], s[2], s[15], s[12], s[9], s[6], s[3] };
}

fn aesRound(v: Vec, key: Vec, comptime dec: bool, comptime last: bool) Vec {
    var st = u8s(v);
    if (dec) {
        st = aesInvShiftRows(st);
        aesInvSubBytes(&st);
        if (!last) aesInvMixColumns(&st);
    } else {
        aesSubBytes(&st);
        st = aesShiftRows(st);
        if (!last) aesMixColumns(&st);
    }
    const k = u8s(key);
    for (0..16) |i| st[i] ^= k[i];
    return fromU8s(st);
}

fn aesSubWord(w: u32) u32 {
    const b0: u8 = @truncate(w);
    const b1: u8 = @truncate(w >> 8);
    const b2: u8 = @truncate(w >> 16);
    const b3: u8 = @truncate(w >> 24);
    return @as(u32, aes_sbox[b0]) |
        (@as(u32, aes_sbox[b1]) << 8) |
        (@as(u32, aes_sbox[b2]) << 16) |
        (@as(u32, aes_sbox[b3]) << 24);
}
inline fn aesRotWord(w: u32) u32 {
    return (w >> 8) | (w << 24);
}

fn clmul64(a: u64, b: u64) u128 {
    var r: u128 = 0;
    var i: u8 = 0;
    while (i < 64) : (i += 1) {
        if ((a >> @intCast(i)) & 1 != 0) r ^= @as(u128, b) << @intCast(i);
    }
    return r;
}

fn sseOp(s: St, ins: *const Insn) Error!Exit {
    @setEvalBranchQuota(100000);
    const dst = &s.r.xmm[ins.reg];
    const imm = @as(u8, @truncate(ins.imm));
    switch (ins.sse) {
        .movups, .movupd, .movdqu, .lddqu => {
            if (ins.aux == 1) {
                const v = dst.*;
                try sseStore(s, ins, v);
            } else {
                dst.* = try sseSrc(s, ins);
            }
        },
        .movaps, .movapd, .movdqa => {
            if (ins.mem and eaOf(s, ins) & 15 != 0) return common.misaligned(s, eaOf(s, ins));
            if (ins.aux == 1) {
                const v = dst.*;
                try sseStore(s, ins, v);
            } else {
                dst.* = try sseSrc(s, ins);
            }
        },
        .movss => {
            if (ins.aux == 1) {
                const v = dst[0];
                if (ins.mem) {
                    try common.writeMem(s, eaOf(s, ins), 4, ins.pfx.seg, @truncate(v));
                } else {
                    var cur = s.r.xmm[ins.rm];
                    cur[0] = (cur[0] & ~@as(u64, 0xffff_ffff)) | (v & 0xffff_ffff);
                    s.r.xmm[ins.rm] = cur;
                }
            } else {
                const x: u64 = if (ins.mem) try common.readMem(s, eaOf(s, ins), 4, ins.pfx.seg) else s.r.xmm[ins.rm][0];
                if (ins.mem) {
                    dst.* = .{ x & 0xffff_ffff, 0 };
                } else {
                    dst[0] = (dst[0] & ~@as(u64, 0xffff_ffff)) | (x & 0xffff_ffff);
                }
            }
        },
        .movsd => {
            if (ins.aux == 1) {
                const v = dst[0];
                if (ins.mem) {
                    try common.writeMem(s, eaOf(s, ins), 8, ins.pfx.seg, v);
                } else {
                    s.r.xmm[ins.rm][0] = v;
                }
            } else {
                const x: u64 = if (ins.mem) try common.readMem(s, eaOf(s, ins), 8, ins.pfx.seg) else s.r.xmm[ins.rm][0];
                if (ins.mem) {
                    dst.* = .{ x, 0 };
                } else {
                    dst[0] = x;
                }
            }
        },
        .movd => {
            if (ins.aux == 1) {
                const v = dst[0];
                if (ins.mem) {
                    try common.writeMem(s, eaOf(s, ins), ins.opsz, ins.pfx.seg, v);
                } else common.regWrite(s.r, ins.rm, ins.opsz, ins.pfx.rex != 0, v);
            } else {
                const v = try rmRead(s, ins, ins.opsz);
                dst.* = .{ v, 0 };
            }
        },
        .movq => {
            if (ins.aux == 1) { // 66 0F D6: m64/xmm <- xmm low
                const v = dst[0];
                if (ins.mem) {
                    try common.writeMem(s, eaOf(s, ins), 8, ins.pfx.seg, v);
                } else s.r.xmm[ins.rm] = .{ v, 0 };
            } else { // F3 0F 7E: xmm <- m64/xmm low
                const v: u64 = if (ins.mem) try common.readMem(s, eaOf(s, ins), 8, ins.pfx.seg) else s.r.xmm[ins.rm][0];
                dst.* = .{ v, 0 };
            }
        },
        .movlps => {
            if (ins.aux == 1) {
                if (!ins.mem) return common.ill(s, ins.raw);
                try common.writeMem(s, eaOf(s, ins), 8, ins.pfx.seg, dst[0]);
            } else if (ins.md == 3) { // MOVHLPS
                dst[0] = s.r.xmm[ins.rm][1];
            } else {
                dst[0] = try common.readMem(s, eaOf(s, ins), 8, ins.pfx.seg);
            }
        },
        .movhps => {
            if (ins.aux == 1) {
                if (!ins.mem) return common.ill(s, ins.raw);
                try common.writeMem(s, eaOf(s, ins), 8, ins.pfx.seg, dst[1]);
            } else if (ins.md == 3) { // MOVLHPS
                dst[1] = s.r.xmm[ins.rm][0];
            } else {
                dst[1] = try common.readMem(s, eaOf(s, ins), 8, ins.pfx.seg);
            }
        },
        .addsubps => {
            const b = f32s(try sseSrc(s, ins));
            const a = f32s(dst.*);
            dst.* = fromF32s(.{ a[0] - b[0], a[1] + b[1], a[2] - b[2], a[3] + b[3] });
        },
        .addsubpd => {
            const b = f64s(try sseSrc(s, ins));
            const a = f64s(dst.*);
            dst.* = fromF64s(.{ a[0] - b[0], a[1] + b[1] });
        },
        .rcpps, .rsqrtps => {
            const b = f32s(try sseSrc(s, ins));
            var r: [4]f32 = undefined;
            inline for (0..4) |i| {
                r[i] = if (ins.sse == .rcpps) 1.0 / b[i] else 1.0 / @sqrt(b[i]);
            }
            dst.* = fromF32s(r);
        },
        .rcpss, .rsqrtss => {
            const b = try sseSrcSized(s, ins, 4);
            const x: f32 = @bitCast(@as(u32, @truncate(b[0])));
            var r = f32s(dst.*);
            r[0] = if (ins.sse == .rcpss) 1.0 / x else 1.0 / @sqrt(x);
            dst.* = fromF32s(r);
        },
        .aesimc => {
            var st = u8s(try sseSrc(s, ins));
            aesInvMixColumns(&st);
            dst.* = fromU8s(st);
        },
        .aesenc => dst.* = aesRound(dst.*, try sseSrc(s, ins), false, false),
        .aesenclast => dst.* = aesRound(dst.*, try sseSrc(s, ins), false, true),
        .aesdec => dst.* = aesRound(dst.*, try sseSrc(s, ins), true, false),
        .aesdeclast => dst.* = aesRound(dst.*, try sseSrc(s, ins), true, true),
        .aeskeygenassist => {
            const w = u32s(try sseSrc(s, ins));
            const rcon: u32 = @as(u8, @truncate(ins.imm));
            const s1 = aesSubWord(w[1]);
            const s3 = aesSubWord(w[3]);
            dst.* = fromU32s(.{ s1, aesRotWord(s1) ^ rcon, s3, aesRotWord(s3) ^ rcon });
        },
        .pclmulqdq => {
            const b = try sseSrc(s, ins);
            const q1: u64 = if (imm & 1 != 0) dst[1] else dst[0];
            const q2: u64 = if (imm & 0x10 != 0) b[1] else b[0];
            const p = clmul64(q1, q2);
            dst.* = .{ @truncate(p), @truncate(p >> 64) };
        },
        .movsldup => {
            const a = u32s(s.r.xmm[ins.rm]);
            dst.* = fromU32s(.{ a[0], a[0], a[2], a[2] });
        },
        .movshdup => {
            const a = u32s(s.r.xmm[ins.rm]);
            dst.* = fromU32s(.{ a[1], a[1], a[3], a[3] });
        },
        .movddup => {
            const a = s.r.xmm[ins.rm][0];
            dst.* = .{ a, a };
        },
        .movmskps => {
            const a = u32s(s.r.xmm[ins.rm]);
            var r: u64 = 0;
            inline for (0..4) |i| r |= @as(u64, a[i] >> 31) << i;
            common.regWrite(s.r, ins.reg, 4, ins.pfx.rex != 0, r);
        },
        .movmskpd => {
            const a = s.r.xmm[ins.rm];
            var r: u64 = 0;
            inline for (0..2) |i| r |= (a[i] >> 63) << i;
            common.regWrite(s.r, ins.reg, 4, ins.pfx.rex != 0, r);
        },
        .movntps, .movntpd, .movntdq => try sseStore(s, ins, dst.*),
        .maskmovdqu => {
            const data = u8s(s.r.xmm[ins.reg]);
            const mask = u8s(s.r.xmm[ins.rm]);
            var i: usize = 0;
            while (i < 16) : (i += 1) {
                if (mask[i] & 0x80 != 0) try common.writeMem(s, s.r.rdi +% i, 1, 0, data[i]);
            }
        },
        .unpcklps => {
            const a = u32s(dst.*);
            const b = u32s(try sseSrc(s, ins));
            dst.* = fromU32s(.{ a[0], b[0], a[1], b[1] });
        },
        .unpckhps => {
            const a = u32s(dst.*);
            const b = u32s(try sseSrc(s, ins));
            dst.* = fromU32s(.{ a[2], b[2], a[3], b[3] });
        },
        .unpcklpd => {
            dst.* = .{ dst[0], (try sseSrc(s, ins))[0] };
        },
        .unpckhpd => {
            dst.* = .{ dst[1], (try sseSrc(s, ins))[1] };
        },
        .shufps => {
            const a = u32s(dst.*);
            const b = u32s(try sseSrc(s, ins));
            dst.* = fromU32s(.{ a[imm & 3], a[(imm >> 2) & 3], b[(imm >> 4) & 3], b[(imm >> 6) & 3] });
        },
        .shufpd => {
            const a = dst.*;
            const b = try sseSrc(s, ins);
            dst.* = .{ a[imm & 1], b[(imm >> 1) & 1] };
        },
        .pshufd => {
            const a = u32s(try sseSrc(s, ins));
            dst.* = fromU32s(.{ a[imm & 3], a[(imm >> 2) & 3], a[(imm >> 4) & 3], a[(imm >> 6) & 3] });
        },
        .pshufhw => {
            const a = u16s(try sseSrc(s, ins));
            dst.* = fromU16s(.{ a[0], a[1], a[2], a[3], a[4 + (imm & 3)], a[4 + ((imm >> 2) & 3)], a[4 + ((imm >> 4) & 3)], a[4 + ((imm >> 6) & 3)] });
        },
        .pshuflw => {
            const a = u16s(try sseSrc(s, ins));
            dst.* = fromU16s(.{ a[imm & 3], a[(imm >> 2) & 3], a[(imm >> 4) & 3], a[(imm >> 6) & 3], a[4], a[5], a[6], a[7] });
        },
        .pshufw => {
            const a = u16s(try sseSrc(s, ins));
            dst.* = fromU16s(.{ a[imm & 3], a[(imm >> 2) & 3], a[(imm >> 4) & 3], a[(imm >> 6) & 3], 0, 0, 0, 0 });
        },
        .addps, .subps, .mulps, .divps, .minps, .maxps, .sqrtps, .cmpps => {
            const ab = u32s(dst.*);
            const bb = u32s(try sseSrc(s, ins));
            const op: u8 = switch (ins.sse) {
                .addps => 0,
                .subps => 1,
                .mulps => 2,
                .divps => 3,
                .minps => 4,
                .maxps => 5,
                else => 6,
            };
            if (ins.sse == .cmpps) {
                var rb: [4]u32 = undefined;
                inline for (0..4) |i| rb[i] = if (cmp32LaneExact(s.r, imm, ab[i], bb[i])) 0xffff_ffff else 0;
                dst.* = fromU32s(rb);
                return .next;
            }
            var r: [4]u32 = undefined;
            inline for (0..4) |i| r[i] = fp32LaneExact(s.r, op, ab[i], bb[i]);
            dst.* = fromU32s(r);
        },
        .addpd, .subpd, .mulpd, .divpd, .minpd, .maxpd, .sqrtpd, .cmppd => {
            const ab = dst.*;
            const bb = try sseSrc(s, ins);
            const op: u8 = switch (ins.sse) {
                .addpd => 0,
                .subpd => 1,
                .mulpd => 2,
                .divpd => 3,
                .minpd => 4,
                .maxpd => 5,
                else => 6,
            };
            if (ins.sse == .cmppd) {
                var rb: [2]u64 = undefined;
                inline for (0..2) |i| rb[i] = if (cmp64LaneExact(s.r, imm, ab[i], bb[i])) ~@as(u64, 0) else 0;
                dst.* = rb;
                return .next;
            }
            var r: [2]u64 = undefined;
            inline for (0..2) |i| r[i] = fp64LaneExact(s.r, op, ab[i], bb[i]);
            dst.* = r;
        },
        .addss, .subss, .mulss, .divss, .minss, .maxss, .sqrtss, .cmpss => {
            const a = f32s(dst.*);
            const b = f32s(try sseSrc(s, ins));
            const ab: u32 = @bitCast(a[0]);
            const bb: u32 = @bitCast(b[0]);
            const daz = s.r.mxcsr & 0x40 != 0;
            const a0 = dazF32(ab, s.r);
            const b0 = dazF32(bb, s.r);
            {
                const den = if (ins.sse == .sqrtss) denormF32(bb) else denormF32(ab) or denormF32(bb);
                setDe(s.r, !daz and den and
                    !(if (ins.sse == .sqrtss) nanF32(bb) else nanF32(ab) or nanF32(bb)) and
                    !(ins.sse == .divss and (bb & 0x7fff_ffff) == 0));
            }
            if (ins.sse == .cmpss) {
                const p = imm & 7;
                const sig = p == 1 or p == 2 or p == 5 or p == 6;
                if (snanF32(ab) or snanF32(bb) or
                    ((nanF32(ab) or nanF32(bb)) and sig)) s.r.mxcsr |= 0x01;
                const cur = u32s(dst.*);
                var r = cur;
                r[0] = if (cmpF32(imm, @bitCast(a0), @bitCast(b0))) 0xffff_ffff else 0;
                dst.* = fromU32s(r);
                return .next;
            }
            var r = a;
            var fl: u32 = 0;
            const rm = mxcsrRm(s.r);
            r[0] = switch (ins.sse) {
                .addss => @bitCast(fpu.F32.add(@bitCast(a0), @bitCast(b0), rm, &fl)),
                .subss => @bitCast(fpu.F32.sub(@bitCast(a0), @bitCast(b0), rm, &fl)),
                .mulss => @bitCast(fpu.F32.mul(@bitCast(a0), @bitCast(b0), rm, &fl)),
                .divss => @bitCast(fpu.F32.div(@bitCast(a0), @bitCast(b0), rm, &fl)),
                .minss => minx(@bitCast(a0), @bitCast(b0)),
                .maxss => maxx(@bitCast(a0), @bitCast(b0)),
                else => @bitCast(fpu.F32.sqrt(@bitCast(b0), rm, &fl)),
            };
            if ((ins.sse == .minss or ins.sse == .maxss) and
                (std.math.isNan(a[0]) or std.math.isNan(b[0]))) s.r.mxcsr |= 0x01;
            mxcsrFlags(s.r, fl);
            if (ins.sse != .minss and ins.sse != .maxss)
                r[0] = @bitCast(ftzF32(@as(u32, @bitCast(r[0])), s.r));
            dst.* = fromF32s(r);
        },
        .addsd, .subsd, .mulsd, .divsd, .minsd, .maxsd, .sqrtsd, .cmpsd => {
            var a = f64s(dst.*);
            const b = f64s(try sseSrc(s, ins));
            const ab: u64 = @bitCast(a[0]);
            const bb: u64 = @bitCast(b[0]);
            const daz = s.r.mxcsr & 0x40 != 0;
            const a0 = dazF64(ab, s.r);
            const b0 = dazF64(bb, s.r);
            {
                const den = if (ins.sse == .sqrtsd) denormF64(bb) else denormF64(ab) or denormF64(bb);
                setDe(s.r, !daz and den and
                    !(if (ins.sse == .sqrtsd) nanF64(bb) else nanF64(ab) or nanF64(bb)) and
                    !(ins.sse == .divsd and (bb << 1) == 0));
            }
            if (ins.sse == .cmpsd) {
                const p = imm & 7;
                const sig = p == 1 or p == 2 or p == 5 or p == 6;
                if (snanF64(ab) or snanF64(bb) or
                    ((nanF64(ab) or nanF64(bb)) and sig)) s.r.mxcsr |= 0x01;
                const cur = dst.*;
                dst.* = .{ if (cmpF64(imm, @bitCast(a0), @bitCast(b0)) != 0) 0xffff_ffff_ffff_ffff else 0, cur[1] };
                return .next;
            }
            const a_nan = std.math.isNan(a[0]);
            const b_nan = std.math.isNan(b[0]);
            var fl: u32 = 0;
            const rm = mxcsrRm(s.r);
            a[0] = switch (ins.sse) {
                .addsd => @bitCast(fpu.F64.add(@bitCast(a0), @bitCast(b0), rm, &fl)),
                .subsd => @bitCast(fpu.F64.sub(@bitCast(a0), @bitCast(b0), rm, &fl)),
                .mulsd => @bitCast(fpu.F64.mul(@bitCast(a0), @bitCast(b0), rm, &fl)),
                .divsd => @bitCast(fpu.F64.div(@bitCast(a0), @bitCast(b0), rm, &fl)),
                .minsd => minxD(@bitCast(a0), @bitCast(b0)),
                .maxsd => maxxD(@bitCast(a0), @bitCast(b0)),
                else => @bitCast(fpu.F64.sqrt(@bitCast(b0), rm, &fl)),
            };
            if ((ins.sse == .minsd or ins.sse == .maxsd) and
                (a_nan or b_nan)) s.r.mxcsr |= 0x01;
            mxcsrFlags(s.r, fl);
            if (ins.sse != .minsd and ins.sse != .maxsd)
                a[0] = @bitCast(ftzF64(@as(u64, @bitCast(a[0])), s.r));
            dst.* = fromF64s(a);
        },
        .andps, .andpd => {
            const v = try sseSrc(s, ins);
            dst[0] &= v[0];
            dst[1] &= v[1];
        },
        .andnps, .andnpd => {
            const v = try sseSrc(s, ins);
            dst.* = .{ ~dst[0] & v[0], ~dst[1] & v[1] };
        },
        .orps, .orpd => {
            const v = try sseSrc(s, ins);
            dst[0] |= v[0];
            dst[1] |= v[1];
        },
        .xorps, .xorpd => {
            const v = try sseSrc(s, ins);
            dst[0] ^= v[0];
            dst[1] ^= v[1];
        },
        .comiss, .ucomiss, .comisd, .ucomisd => {
            const is_d = ins.sse == .comisd or ins.sse == .ucomisd;
            const daz = s.r.mxcsr & 0x40 != 0;
            var a: f64 = undefined;
            var b: f64 = undefined;
            if (is_d) {
                const av = f64s(dst.*)[0];
                const bv = f64s(try sseSrc(s, ins))[0];
                const ab: u64 = @bitCast(av);
                const bb: u64 = @bitCast(bv);
                setDe(s.r, !daz and (denormF64(ab) or denormF64(bb)) and
                    !nanF64(ab) and !nanF64(bb));
                const signaling = ins.sse == .comisd;
                if (snanF64(ab) or snanF64(bb) or
                    (signaling and (nanF64(ab) or nanF64(bb)))) s.r.mxcsr |= 0x01;
                a = @bitCast(dazF64(ab, s.r));
                b = @bitCast(dazF64(bb, s.r));
            } else {
                const av = f32s(dst.*)[0];
                const bv = f32s(try sseSrc(s, ins))[0];
                const ab: u32 = @bitCast(av);
                const bb: u32 = @bitCast(bv);
                setDe(s.r, !daz and (denormF32(ab) or denormF32(bb)) and
                    !nanF32(ab) and !nanF32(bb));
                const signaling = ins.sse == .comiss;
                if (snanF32(ab) or snanF32(bb) or
                    (signaling and (nanF32(ab) or nanF32(bb)))) s.r.mxcsr |= 0x01;
                a = @as(f64, @as(f32, @bitCast(dazF32(ab, s.r))));
                b = @as(f64, @as(f32, @bitCast(dazF32(bb, s.r))));
            }
            s.r.eflags &= ~(state.ZF | state.PF | state.CF | state.OF | state.AF | state.SF);
            if (std.math.isNan(a) or std.math.isNan(b)) {
                s.r.eflags |= state.ZF | state.PF | state.CF;
            } else if (a < b) {
                s.r.eflags |= state.CF;
            } else if (a == b) {
                s.r.eflags |= state.ZF;
            }
        },
        .cvtsi2ss => {
            const iv = try rmRead(s, ins, ins.opsz);
            const sv = common.sextR(iv, ins.opsz * 8);
            var fl: u32 = 0;
            const x = fpu.F32.fromInt(sv >> 63 != 0, if (sv >> 63 != 0) 0 -% sv else sv, mxcsrRm(s.r), &fl);
            mxcsrFlags(s.r, fl);
            var r = f32s(dst.*);
            r[0] = @bitCast(x);
            dst.* = fromF32s(r);
        },
        .cvtsi2sd => {
            const iv = try rmRead(s, ins, ins.opsz);
            const sv = common.sextR(iv, ins.opsz * 8);
            var fl: u32 = 0;
            const x = fpu.F64.fromInt(sv >> 63 != 0, if (sv >> 63 != 0) 0 -% sv else sv, mxcsrRm(s.r), &fl);
            mxcsrFlags(s.r, fl);
            var r = f64s(dst.*);
            r[0] = @bitCast(x);
            dst.* = fromF64s(r);
        },
        .cvttss2si, .cvtss2si, .cvttsd2si, .cvtsd2si => {
            const is_d = ins.sse == .cvttsd2si or ins.sse == .cvtsd2si;
            const trunc = ins.sse == .cvttss2si or ins.sse == .cvttsd2si;
            const sz: u8 = if (ins.pfx.w()) 8 else 4;
            const src = try sseSrc(s, ins);
            var f: f64 = undefined;
            if (is_d) {
                f = @bitCast(dazF64(@as(u64, @bitCast(f64s(src)[0])), s.r));
            } else {
                f = @as(f32, @bitCast(dazF32(@as(u32, @bitCast(f32s(src)[0])), s.r)));
            }
            var iv: i64 = undefined;
            if (std.math.isNan(f)) {
                iv = if (sz == 8) std.math.minInt(i64) else std.math.minInt(i32);
                s.r.mxcsr |= 0x01;
            } else {
                const r = if (trunc) @trunc(f) else roundRm(f, mxcsrRm(s.r));
                const limit: f64 = if (sz == 8) 9.2233720368547758e18 else 2147483648.0;
                if (r >= limit or r < -limit) {
                    iv = if (sz == 8) std.math.minInt(i64) else std.math.minInt(i32);
                    s.r.mxcsr |= 0x01;
                } else iv = @intFromFloat(r);
                if (r != f) s.r.mxcsr |= 0x20;
            }
            common.regWrite(s.r, ins.reg, sz, ins.pfx.rex != 0, @bitCast(iv));
        },
        .cvtss2sd => {
            const fb: u32 = @bitCast(f32s(try sseSrc(s, ins))[0]);
            setDe(s.r, (s.r.mxcsr & 0x40) == 0 and denormF32(fb));
            var fl: u32 = 0;
            const d = fpu.F64.fromOther(u32, dazF32(fb, s.r), mxcsrRm(s.r), &fl);
            mxcsrFlags(s.r, fl);
            var r = f64s(dst.*);
            r[0] = @bitCast(d);
            dst.* = fromF64s(r);
        },
        .cvtsd2ss => {
            const fb: u64 = @bitCast(f64s(try sseSrc(s, ins))[0]);
            setDe(s.r, (s.r.mxcsr & 0x40) == 0 and denormF64(fb));
            var fl: u32 = 0;
            const sb = fpu.F32.fromOther(u64, dazF64(fb, s.r), mxcsrRm(s.r), &fl);
            mxcsrFlags(s.r, fl);
            var r = f32s(dst.*);
            r[0] = @bitCast(ftzF32(@as(u32, @bitCast(sb)), s.r));
            dst.* = fromF32s(r);
        },
        .cvtdq2ps => dst.* = sseCvtPacked(s, 0, try sseSrc(s, ins), 4),
        .cvtps2dq, .cvttps2dq => {
            const cf: u8 = if (ins.sse == .cvttps2dq) 2 else 1;
            dst.* = sseCvtPacked(s, cf, try sseSrc(s, ins), 4);
        },
        .cvtps2pd => dst.* = sseCvtPacked(s, 4, try sseSrc(s, ins), 2),
        .cvtpd2ps => dst.* = sseCvtPacked(s, 3, try sseSrc(s, ins), 2),
        .cvtdq2pd => dst.* = sseCvtPacked(s, 27, try sseSrc(s, ins), 2),
        .cvtpd2dq, .cvttpd2dq => {
            const cf: u8 = if (ins.sse == .cvttpd2dq) 6 else 5;
            dst.* = sseCvtPacked(s, cf, try sseSrc(s, ins), 2);
        },
        .ldmxcsr => {
            const v = try common.readMem(s, eaOf(s, ins), 4, ins.pfx.seg);
            s.r.mxcsr = @truncate(v);
        },
        .stmxcsr => try common.writeMem(s, eaOf(s, ins), 4, ins.pfx.seg, s.r.mxcsr),
        .paddb, .paddw, .paddd, .paddq, .paddsb, .paddsw, .paddusb, .paddusw, .psubb, .psubw, .psubd, .psubq, .psubsb, .psubsw, .psubusb, .psubusw => {
            dst.* = packAddSub(ins.sse, dst.*, try sseSrc(s, ins));
        },
        .pcmpeqb, .pcmpeqw, .pcmpeqd => {
            dst.* = packCompare(ins.sse, dst.*, try sseSrc(s, ins), false);
        },
        .pcmpgtb, .pcmpgtw, .pcmpgtd => {
            dst.* = packCompare(ins.sse, dst.*, try sseSrc(s, ins), true);
        },
        .pmullw, .pmulhw, .pmulhuw, .pmuludq, .pmaddwd, .psadbw, .pavgb, .pavgw, .pminub, .pminsw, .pmaxub, .pmaxsw, .packsswb, .packssdw, .packuswb, .packusdw, .punpcklbw, .punpcklwd, .punpckldq, .punpcklqdq, .punpckhbw, .punpckhwd, .punpckhdq, .punpckhqdq, .psllw, .pslld, .psllq, .psrlw, .psrld, .psrlq, .psraw, .psrad => {
            const v = try packMisc(s, ins, dst.*);
            // The shift-by-immediate forms (0x71..0x73) name their register
            // in ModRM.rm and use reg as the opcode extension: packMisc has
            // written it already, and writing reg here would clobber it.
            if (ins.aux != 2) dst.* = v;
        },
        .pshufb => {
            const a = u8s(dst.*);
            const b = u8s(try sseSrc(s, ins));
            var r: [16]u8 = undefined;
            inline for (0..16) |i| r[i] = if (b[i] & 0x80 != 0) 0 else a[b[i] & 0x0f];
            dst.* = fromU8s(r);
        },
        .phaddw,
        .phaddd,
        .phaddsw,
        .pmaddubsw,
        .phsubw,
        .phsubd,
        .phsubsw,
        .psignb,
        .psignw,
        .psignd,
        .pmulld,
        .pmuldq,
        .pcmpeqq,
        .pcmpgtq,
        => dst.* = packExtBin(ins.sse, dst.*, try sseSrc(s, ins)),
        .pabsb, .pabsw, .pabsd => dst.* = packExtUn(ins.sse, try sseSrc(s, ins)),
        .roundss => {
            const b = try sseSrc(s, ins);
            var r = f32s(dst.*);
            r[0] = @bitCast(roundssOp(s.r, @truncate(b[0]), @truncate(ins.imm)));
            dst.* = fromF32s(r);
        },
        .roundsd => {
            const b = try sseSrc(s, ins);
            dst.* = .{ roundsdOp(s.r, b[0], @truncate(ins.imm)), dst[1] };
        },
        .blendvps => {
            const b = u32s(try sseSrc(s, ins));
            const x = u32s(dst.*);
            const m = u32s(s.r.xmm[0]);
            var r: [4]u32 = undefined;
            inline for (0..4) |i| r[i] = if (m[i] & 0x8000_0000 != 0) b[i] else x[i];
            dst.* = fromU32s(r);
        },
        .blendvpd => {
            const b = try sseSrc(s, ins);
            const x = dst.*;
            const m = s.r.xmm[0];
            dst.* = .{
                if (m[0] & 0x8000_0000_0000_0000 != 0) b[0] else x[0],
                if (m[1] & 0x8000_0000_0000_0000 != 0) b[1] else x[1],
            };
        },
        .blendps => {
            const b = u32s(try sseSrc(s, ins));
            const x = u32s(dst.*);
            var r: [4]u32 = undefined;
            inline for (0..4) |i| r[i] = if (imm & (@as(u8, 1) << @intCast(i)) != 0) b[i] else x[i];
            dst.* = fromU32s(r);
        },
        .blendpd => {
            const b = try sseSrc(s, ins);
            const x = dst.*;
            dst.* = .{
                if (imm & 1 != 0) b[0] else x[0],
                if (imm & 2 != 0) b[1] else x[1],
            };
        },
        .haddps, .hsubps => {
            const b = try sseSrc(s, ins);
            const x = f32s(dst.*);
            const y = f32s(b);
            const sub = ins.sse == .hsubps;
            var r: [4]f32 = undefined;
            r[0] = if (sub) x[0] - x[1] else x[0] + x[1];
            r[1] = if (sub) x[2] - x[3] else x[2] + x[3];
            r[2] = if (sub) y[0] - y[1] else y[0] + y[1];
            r[3] = if (sub) y[2] - y[3] else y[2] + y[3];
            dst.* = fromF32s(r);
        },
        .haddpd, .hsubpd => {
            const b = try sseSrc(s, ins);
            const x = f64s(dst.*);
            const y = f64s(b);
            const sub = ins.sse == .hsubpd;
            dst.* = fromF64s(.{
                if (sub) x[0] - x[1] else x[0] + x[1],
                if (sub) y[0] - y[1] else y[0] + y[1],
            });
        },
        .roundps => {
            const b = u32s(try sseSrc(s, ins));
            var r: [4]u32 = undefined;
            inline for (0..4) |i| r[i] = roundssOp(s.r, b[i], imm);
            dst.* = fromU32s(r);
        },
        .roundpd => {
            const b = try sseSrc(s, ins);
            dst.* = .{ roundsdOp(s.r, b[0], imm), roundsdOp(s.r, b[1], imm) };
        },
        .pextrb => {
            const v = u8s(s.r.xmm[ins.reg])[imm & 0x0f];
            if (ins.mem) {
                try common.writeMem(s, eaOf(s, ins), 1, ins.pfx.seg, v);
            } else common.regWrite(s.r, ins.rm, 4, ins.pfx.rex != 0, v);
        },
        .pextrw4 => {
            const v = u16s(s.r.xmm[ins.reg])[imm & 7];
            if (ins.mem) {
                try common.writeMem(s, eaOf(s, ins), 2, ins.pfx.seg, v);
            } else common.regWrite(s.r, ins.rm, 4, ins.pfx.rex != 0, v);
        },
        .pextrd => {
            const src = s.r.xmm[ins.reg];
            if (ins.opsz == 8) {
                const v = if (imm & 1 != 0) src[1] else src[0];
                if (ins.mem) {
                    try common.writeMem(s, eaOf(s, ins), 8, ins.pfx.seg, v);
                } else common.regWrite(s.r, ins.rm, 8, ins.pfx.rex != 0, v);
            } else {
                const v = u32s(src)[imm & 3];
                if (ins.mem) {
                    try common.writeMem(s, eaOf(s, ins), 4, ins.pfx.seg, v);
                } else common.regWrite(s.r, ins.rm, 4, ins.pfx.rex != 0, v);
            }
        },
        .extractps => {
            const v = u32s(s.r.xmm[ins.reg])[imm & 3];
            if (ins.mem) {
                try common.writeMem(s, eaOf(s, ins), 4, ins.pfx.seg, v);
            } else common.regWrite(s.r, ins.rm, 4, ins.pfx.rex != 0, v);
        },
        .pinsrb => {
            const v = try rmRead(s, ins, 1);
            const idx: u4 = @intCast(imm & 0x0f);
            var a = u8s(dst.*);
            a[idx] = @truncate(v);
            dst.* = fromU8s(a);
        },
        .insertps => {
            var r = u32s(dst.*);
            const dl: u2 = @intCast((imm >> 4) & 3);
            if (ins.mem) {
                r[dl] = @truncate(try common.readMem(s, eaOf(s, ins), 4, ins.pfx.seg));
            } else {
                const src = u32s(s.r.xmm[ins.rm]);
                const sl: u2 = @intCast((imm >> 6) & 3);
                r[dl] = src[sl];
            }
            const z: u8 = imm & 0x0f;
            inline for (0..4) |i| {
                if (z & (@as(u8, 1) << @intCast(i)) != 0) r[i] = 0;
            }
            dst.* = fromU32s(r);
        },
        .pinsrd => {
            if (ins.opsz == 8) {
                const v = try rmRead(s, ins, 8);
                if (imm & 1 != 0) dst[1] = v else dst[0] = v;
            } else {
                const v = try rmRead(s, ins, 4);
                var a = u32s(dst.*);
                a[imm & 3] = @truncate(v);
                dst.* = fromU32s(a);
            }
        },
        .mpsadbw => {
            const b = u8s(try sseSrc(s, ins));
            const a = u8s(dst.*);
            const src_off: u32 = @as(u32, imm & 3) * 4;
            const dst_off: u32 = @as(u32, (imm >> 2) & 1) * 4;
            var r: [8]u16 = undefined;
            inline for (0..8) |i| {
                var sum: u16 = 0;
                inline for (0..4) |j| {
                    const av: i16 = a[dst_off + i + j];
                    const bv: i16 = b[src_off + j];
                    sum += @intCast(@abs(av - bv));
                }
                r[i] = sum;
            }
            dst.* = fromU16s(r);
        },
        .dpps => dst.* = dppsVec(s.r, dst.*, try sseSrc(s, ins), imm),
        .dppd => dst.* = dppdVec(s.r, dst.*, try sseSrc(s, ins), imm),
        .pminsb, .pminsd, .pminuw, .pminud, .pmaxsb, .pmaxsd, .pmaxuw, .pmaxud => {
            dst.* = packMinMax(ins.sse, dst.*, try sseSrc(s, ins));
        },
        .pmulhrsw => dst.* = packMulhrs(dst.*, try sseSrc(s, ins)),
        .phminposuw => {
            const a = u16s(try sseSrc(s, ins));
            var minv: u16 = 0xffff;
            var idx: u64 = 0;
            inline for (0..8) |i| {
                if (a[i] < minv) {
                    minv = a[i];
                    idx = i;
                }
            }
            dst.* = .{ @as(u64, minv) | (idx << 16), 0 };
        },
        .movntdqa => {
            if (eaOf(s, ins) & 15 != 0) return common.misaligned(s, eaOf(s, ins));
            dst.* = try sseSrc(s, ins);
        },
        .pcmpestrm, .pcmpestri, .pcmpistrm, .pcmpistri => return pcmpstrOp(s, ins),
        .pmovsxbw,
        .pmovsxbd,
        .pmovsxbq,
        .pmovsxwd,
        .pmovsxwq,
        .pmovsxdq,
        .pmovzxbw,
        .pmovzxbd,
        .pmovzxbq,
        .pmovzxwd,
        .pmovzxwq,
        .pmovzxdq,
        => dst.* = packExtUn(ins.sse, try sseSrcSized(s, ins, ins.aux)),
        .palignr => dst.* = palignr(dst.*, try sseSrc(s, ins), @truncate(ins.imm)),
        .pblendvb => dst.* = pblendvb(dst.*, try sseSrc(s, ins), s.r.xmm[0]),
        .pblendw => dst.* = pblendw(dst.*, try sseSrc(s, ins), @truncate(ins.imm)),
        .ptest => {
            const b = try sseSrc(s, ins);
            const x = dst.*;
            const andv: Vec = .{ x[0] & b[0], x[1] & b[1] };
            const andn: Vec = .{ ~x[0] & b[0], ~x[1] & b[1] };
            s.r.eflags &= ~(state.ZF | state.CF | state.OF | state.SF | state.AF | state.PF);
            if (andv[0] == 0 and andv[1] == 0) s.r.eflags |= state.ZF;
            if (andn[0] == 0 and andn[1] == 0) s.r.eflags |= state.CF;
        },
        .pand => {
            const b = try sseSrc(s, ins);
            dst.* = .{ dst[0] & b[0], dst[1] & b[1] };
        },
        .pandn => {
            const b = try sseSrc(s, ins);
            dst.* = .{ ~dst[0] & b[0], ~dst[1] & b[1] };
        },
        .por => {
            const b = try sseSrc(s, ins);
            dst.* = .{ dst[0] | b[0], dst[1] | b[1] };
        },
        .pxor => {
            const b = try sseSrc(s, ins);
            dst.* = .{ dst[0] ^ b[0], dst[1] ^ b[1] };
        },
        .pmovmskb => {
            const a = u8s(s.r.xmm[ins.rm]);
            var r: u64 = 0;
            inline for (0..16) |i| r |= @as(u64, a[i] >> 7) << i;
            common.regWrite(s.r, ins.reg, 4, ins.pfx.rex != 0, r);
        },
        .pslldq, .psrldq => {
            // Byte shifts on the two halves: an array shift here becomes a
            // memcpy call, which the kernel does not link. These forms name
            // their register in ModRM.rm (ModRM.reg is the opcode
            // extension), so `dst` (xmm[reg]) is not the operand.
            const d = &s.r.xmm[ins.rm];
            const n: u32 = imm & 0xff;
            const b: u32 = n * 8;
            const v = d.*;
            if (n >= 16) {
                d.* = .{ 0, 0 };
            } else if (b == 0) {
                // unchanged
            } else if (ins.sse == .pslldq) {
                d.* = if (b < 64)
                    .{ v[0] << @intCast(b), (v[1] << @intCast(b)) | (v[0] >> @intCast(64 - b)) }
                else
                    .{ 0, v[0] << @intCast(b - 64) };
            } else {
                d.* = if (b < 64)
                    .{ (v[0] >> @intCast(b)) | (v[1] << @intCast(64 - b)), v[1] >> @intCast(b) }
                else
                    .{ v[1] >> @intCast(b - 64), 0 };
            }
        },
        .pinsrw => {
            const src = try rmRead(s, ins, 2);
            // PINSRW's imm8 selects one of the eight 16-bit words; dst is
            // two u64 halves, so the low two bits pick the word within a
            // half. (Writing the low word of the half for every imm lost
            // GCC's vectorized ct_data packing in zlib.)
            const idx: u3 = @intCast(imm & 7);
            const sh: u6 = @intCast(@as(u32, idx & 3) * 16);
            dst[idx >> 2] = (dst[idx >> 2] & ~(@as(u64, 0xffff) << sh)) |
                ((src & 0xffff) << sh);
        },
        .pextrw => {
            if (ins.md != 3) return common.ill(s, ins.raw);
            const w = u16s(s.r.xmm[ins.rm])[imm & 7];
            common.regWrite(s.r, ins.reg, 4, ins.pfx.rex != 0, w);
        },
        else => unreachable,
    }
    return .next;
}

fn cmpF64(pred: u8, a: f64, b: f64) f64 {
    const on = switch (pred & 7) {
        0 => a == b,
        1 => a < b,
        2 => a <= b,
        3 => std.math.isNan(a) or std.math.isNan(b),
        4 => a != b,
        5 => !(a < b),
        6 => !(a <= b),
        else => !std.math.isNan(a) and !std.math.isNan(b),
    };
    return if (on) 1.0 else 0.0;
}

fn packAddSub(op: Sse, a: Vec, b: Vec) Vec {
    switch (op) {
        .paddb, .psubb => {
            const x = u8s(a);
            const y = u8s(b);
            var r: [16]u8 = undefined;
            inline for (0..16) |i| r[i] = if (op == .paddb) x[i] +% y[i] else x[i] -% y[i];
            return fromU8s(r);
        },
        .paddw, .psubw => {
            const x = u16s(a);
            const y = u16s(b);
            var r: [8]u16 = undefined;
            inline for (0..8) |i| r[i] = if (op == .paddw) x[i] +% y[i] else x[i] -% y[i];
            return fromU16s(r);
        },
        .paddd, .psubd => {
            const x = u32s(a);
            const y = u32s(b);
            var r: [4]u32 = undefined;
            inline for (0..4) |i| r[i] = if (op == .paddd) x[i] +% y[i] else x[i] -% y[i];
            return fromU32s(r);
        },
        .paddq, .psubq => {
            return .{ if (op == .paddq) a[0] +% b[0] else a[0] -% b[0], if (op == .paddq) a[1] +% b[1] else a[1] -% b[1] };
        },
        .paddsb, .psubsb => {
            const x: [16]i8 = @bitCast(a);
            const y: [16]i8 = @bitCast(b);
            var r: [16]i8 = undefined;
            inline for (0..16) |i| r[i] = if (op == .paddsb) satI8(@as(i16, x[i]) + y[i]) else satI8(@as(i16, x[i]) - y[i]);
            return @bitCast(r);
        },
        .paddsw, .psubsw => {
            const x: [8]i16 = @bitCast(a);
            const y: [8]i16 = @bitCast(b);
            var r: [8]i16 = undefined;
            inline for (0..8) |i| r[i] = if (op == .paddsw) satI16(@as(i32, x[i]) + y[i]) else satI16(@as(i32, x[i]) - y[i]);
            return @bitCast(r);
        },
        .paddusb, .psubusb => {
            const x = u8s(a);
            const y = u8s(b);
            var r: [16]u8 = undefined;
            inline for (0..16) |i| r[i] = if (op == .paddusb) @intCast(@min(@as(u16, x[i]) + y[i], 255)) else (if (x[i] > y[i]) x[i] - y[i] else 0);
            return fromU8s(r);
        },
        .paddusw, .psubusw => {
            const x = u16s(a);
            const y = u16s(b);
            var r: [8]u16 = undefined;
            inline for (0..8) |i| r[i] = if (op == .paddusw) @intCast(@min(@as(u32, x[i]) + y[i], 65535)) else (if (x[i] > y[i]) x[i] - y[i] else 0);
            return fromU16s(r);
        },
        else => unreachable,
    }
}

fn satI8(v: i16) i8 {
    return @intCast(std.math.clamp(v, -128, 127));
}
fn satI16(v: i32) i16 {
    return @intCast(std.math.clamp(v, -32768, 32767));
}

fn packExtBin(op: Sse, a: Vec, b: Vec) Vec {
    switch (op) {
        .phaddw, .phsubw, .phaddsw, .phsubsw => {
            const x: [8]i16 = @bitCast(a);
            const y: [8]i16 = @bitCast(b);
            var r: [8]i16 = undefined;
            inline for (0..4) |i| {
                const add = op == .phaddw or op == .phaddsw;
                const sx = @as(i32, x[2 * i]) + (if (add) @as(i32, x[2 * i + 1]) else -@as(i32, x[2 * i + 1]));
                const sy = @as(i32, y[2 * i]) + (if (add) @as(i32, y[2 * i + 1]) else -@as(i32, y[2 * i + 1]));
                if (op == .phaddw or op == .phsubw) {
                    r[i] = @truncate(sx);
                    r[4 + i] = @truncate(sy);
                } else {
                    r[i] = satI16(sx);
                    r[4 + i] = satI16(sy);
                }
            }
            return @bitCast(r);
        },
        .phaddd, .phsubd => {
            const x = u32s(a);
            const y = u32s(b);
            if (op == .phaddd) {
                return fromU32s(.{ x[0] +% x[1], x[2] +% x[3], y[0] +% y[1], y[2] +% y[3] });
            }
            return fromU32s(.{ x[0] -% x[1], x[2] -% x[3], y[0] -% y[1], y[2] -% y[3] });
        },
        .pmaddubsw => {
            const x = u8s(a);
            const y: [16]i8 = @bitCast(b);
            var r: [8]i16 = undefined;
            inline for (0..8) |i| {
                const s = @as(i32, x[2 * i]) * @as(i32, y[2 * i]) +
                    @as(i32, x[2 * i + 1]) * @as(i32, y[2 * i + 1]);
                r[i] = satI16(s);
            }
            return @bitCast(r);
        },
        .psignb => {
            const x = u8s(a);
            const y: [16]i8 = @bitCast(b);
            var r: [16]u8 = undefined;
            inline for (0..16) |i| r[i] = if (y[i] < 0) 0 -% x[i] else if (y[i] == 0) 0 else x[i];
            return fromU8s(r);
        },
        .psignw => {
            const x = u16s(a);
            const y: [8]i16 = @bitCast(b);
            var r: [8]u16 = undefined;
            inline for (0..8) |i| r[i] = if (y[i] < 0) 0 -% x[i] else if (y[i] == 0) 0 else x[i];
            return fromU16s(r);
        },
        .psignd => {
            const x = u32s(a);
            const y: [4]i32 = @bitCast(b);
            var r: [4]u32 = undefined;
            inline for (0..4) |i| r[i] = if (y[i] < 0) 0 -% x[i] else if (y[i] == 0) 0 else x[i];
            return fromU32s(r);
        },
        .pmulld => {
            const x = u32s(a);
            const y = u32s(b);
            var r: [4]u32 = undefined;
            inline for (0..4) |i| r[i] = x[i] *% y[i];
            return fromU32s(r);
        },
        .pmuldq => {
            const x: [4]i32 = @bitCast(a);
            const y: [4]i32 = @bitCast(b);
            return .{ @bitCast(@as(i64, x[0]) * @as(i64, y[0])), @bitCast(@as(i64, x[2]) * @as(i64, y[2])) };
        },
        .pcmpeqq => {
            return .{
                if (a[0] == b[0]) ~@as(u64, 0) else 0,
                if (a[1] == b[1]) ~@as(u64, 0) else 0,
            };
        },
        .pcmpgtq => {
            const x0: i64 = @bitCast(a[0]);
            const x1: i64 = @bitCast(a[1]);
            const y0: i64 = @bitCast(b[0]);
            const y1: i64 = @bitCast(b[1]);
            return .{
                if (x0 > y0) ~@as(u64, 0) else 0,
                if (x1 > y1) ~@as(u64, 0) else 0,
            };
        },
        else => return a,
    }
}

fn packExtUn(op: Sse, a: Vec) Vec {
    switch (op) {
        .pabsb => {
            const x = u8s(a);
            var r: [16]u8 = undefined;
            inline for (0..16) |i| r[i] = if (x[i] & 0x80 != 0) 0 -% x[i] else x[i];
            return fromU8s(r);
        },
        .pabsw => {
            const x = u16s(a);
            var r: [8]u16 = undefined;
            inline for (0..8) |i| r[i] = if (x[i] & 0x8000 != 0) 0 -% x[i] else x[i];
            return fromU16s(r);
        },
        .pabsd => {
            const x = u32s(a);
            var r: [4]u32 = undefined;
            inline for (0..4) |i| r[i] = if (x[i] & 0x80000000 != 0) 0 -% x[i] else x[i];
            return fromU32s(r);
        },
        .pmovsxbw => {
            const x = u8s(a);
            var r: [8]i16 = undefined;
            inline for (0..8) |i| r[i] = @as(i16, @as(i8, @bitCast(x[i])));
            return @bitCast(r);
        },
        .pmovsxbd => {
            const x = u8s(a);
            var r: [4]i32 = undefined;
            inline for (0..4) |i| r[i] = @as(i32, @as(i8, @bitCast(x[i])));
            return @bitCast(r);
        },
        .pmovsxbq => {
            const x = u8s(a);
            return .{
                @bitCast(@as(i64, @as(i8, @bitCast(x[0])))),
                @bitCast(@as(i64, @as(i8, @bitCast(x[1])))),
            };
        },
        .pmovsxwd => {
            const x = u16s(a);
            var r: [4]i32 = undefined;
            inline for (0..4) |i| r[i] = @as(i32, @as(i16, @bitCast(x[i])));
            return @bitCast(r);
        },
        .pmovsxwq => {
            const x = u16s(a);
            return .{
                @bitCast(@as(i64, @as(i16, @bitCast(x[0])))),
                @bitCast(@as(i64, @as(i16, @bitCast(x[1])))),
            };
        },
        .pmovsxdq => {
            const x = u32s(a);
            return .{
                @bitCast(@as(i64, @as(i32, @bitCast(x[0])))),
                @bitCast(@as(i64, @as(i32, @bitCast(x[1])))),
            };
        },
        .pmovzxbw => {
            const x = u8s(a);
            var r: [8]u16 = undefined;
            inline for (0..8) |i| r[i] = x[i];
            return fromU16s(r);
        },
        .pmovzxbd => {
            const x = u8s(a);
            var r: [4]u32 = undefined;
            inline for (0..4) |i| r[i] = x[i];
            return fromU32s(r);
        },
        .pmovzxbq => {
            const x = u8s(a);
            return .{ x[0], x[1] };
        },
        .pmovzxwd => {
            const x = u16s(a);
            var r: [4]u32 = undefined;
            inline for (0..4) |i| r[i] = x[i];
            return fromU32s(r);
        },
        .pmovzxwq => {
            const x = u16s(a);
            return .{ x[0], x[1] };
        },
        .pmovzxdq => {
            const x = u32s(a);
            return .{ x[0], x[1] };
        },
        else => return a,
    }
}

fn palignr(a: Vec, b: Vec, imm: u8) Vec {
    if (imm >= 32) return .{ 0, 0 };
    const x = u8s(a);
    const y = u8s(b);
    var r: [16]u8 = undefined;
    inline for (0..16) |i| {
        const k = @as(u16, imm) + i;
        // Concatenate a (high) and b (low); imm >= 16 reaches into `a`,
        // and anything at or past byte 32 is zero.
        r[i] = if (k < 16) y[k] else if (k < 32) x[k - 16] else 0;
    }
    return fromU8s(r);
}

fn pblendvb(a: Vec, b: Vec, mask: Vec) Vec {
    const x = u8s(a);
    const y = u8s(b);
    const m = u8s(mask);
    var r: [16]u8 = undefined;
    inline for (0..16) |i| r[i] = if (m[i] & 0x80 != 0) y[i] else x[i];
    return fromU8s(r);
}

fn pblendw(a: Vec, b: Vec, imm: u8) Vec {
    const x = u16s(a);
    const y = u16s(b);
    var r: [8]u16 = undefined;
    inline for (0..8) |i| r[i] = if (imm & (@as(u8, 1) << @intCast(i)) != 0) y[i] else x[i];
    return fromU16s(r);
}

fn packCompare(op: Sse, a: Vec, b: Vec, gt: bool) Vec {
    switch (op) {
        .pcmpeqb, .pcmpgtb => {
            const x: [16]i8 = @bitCast(a);
            const y: [16]i8 = @bitCast(b);
            var r: [16]u8 = undefined;
            inline for (0..16) |i| r[i] = if (if (gt) x[i] > y[i] else x[i] == y[i]) 0xff else 0;
            return fromU8s(r);
        },
        .pcmpeqw, .pcmpgtw => {
            const x: [8]i16 = @bitCast(a);
            const y: [8]i16 = @bitCast(b);
            var r: [8]u16 = undefined;
            inline for (0..8) |i| r[i] = if (if (gt) x[i] > y[i] else x[i] == y[i]) 0xffff else 0;
            return fromU16s(r);
        },
        else => {
            const x: [4]i32 = @bitCast(a);
            const y: [4]i32 = @bitCast(b);
            var r: [4]u32 = undefined;
            inline for (0..4) |i| r[i] = if (if (gt) x[i] > y[i] else x[i] == y[i]) 0xffff_ffff else 0;
            return fromU32s(r);
        },
    }
}

fn packMisc(s: St, ins: *const Insn, a: Vec) Error!Vec {
    if (ins.sse == .psllw or ins.sse == .pslld or ins.sse == .psllq or
        ins.sse == .psrlw or ins.sse == .psrld or ins.sse == .psrlq or
        ins.sse == .psraw or ins.sse == .psrad)
    {
        if (ins.aux == 2) {
            const dst = &s.r.xmm[ins.rm];
            dst.* = packShift(ins.sse, dst.*, @truncate(ins.imm));
            return dst.*;
        }
        const b = try sseSrc(s, ins);
        return packShift(ins.sse, a, @truncate(b[0]));
    }
    return packMiscBin(ins.sse, a, try sseSrc(s, ins));
}

/// The pure binary part of `packMisc`: everything except the variable-count
/// shifts, which the caller resolves before calling this.
fn packMiscBin(op: Sse, a: Vec, b: Vec) Vec {
    switch (op) {
        .pmullw => {
            const x = u16s(a);
            const y = u16s(b);
            var r: [8]u16 = undefined;
            inline for (0..8) |i| r[i] = x[i] *% y[i];
            return fromU16s(r);
        },
        .pmulhw => {
            const x: [8]i16 = @bitCast(a);
            const y: [8]i16 = @bitCast(b);
            var r: [8]i16 = undefined;
            inline for (0..8) |i| r[i] = @truncate((@as(i32, x[i]) * y[i]) >> 16);
            return @bitCast(r);
        },
        .pmulhuw => {
            const x = u16s(a);
            const y = u16s(b);
            var r: [8]u16 = undefined;
            inline for (0..8) |i| r[i] = @truncate((@as(u32, x[i]) * y[i]) >> 16);
            return fromU16s(r);
        },
        .pmuludq => {
            const x = u32s(a);
            const y = u32s(b);
            return .{ @as(u64, x[0]) * y[0], @as(u64, x[2]) * y[2] };
        },
        .pmaddwd => {
            const x: [8]i16 = @bitCast(a);
            const y: [8]i16 = @bitCast(b);
            var r: [4]i32 = undefined;
            inline for (0..4) |i| r[i] = @as(i32, x[2 * i]) *% y[2 * i] +% @as(i32, x[2 * i + 1]) *% y[2 * i + 1];
            return @bitCast(r);
        },
        .psadbw => {
            const x = u8s(a);
            const y = u8s(b);
            var r0: u64 = 0;
            var r1: u64 = 0;
            inline for (0..8) |i| r0 += @abs(@as(i16, x[i]) - @as(i16, y[i]));
            inline for (0..8) |i| r1 += @abs(@as(i16, x[8 + i]) - @as(i16, y[8 + i]));
            return .{ r0, r1 };
        },
        .pavgb => {
            const x = u8s(a);
            const y = u8s(b);
            var r: [16]u8 = undefined;
            inline for (0..16) |i| r[i] = @intCast((@as(u16, x[i]) + y[i] + 1) >> 1);
            return fromU8s(r);
        },
        .pavgw => {
            const x = u16s(a);
            const y = u16s(b);
            var r: [8]u16 = undefined;
            inline for (0..8) |i| r[i] = @intCast((@as(u32, x[i]) + y[i] + 1) >> 1);
            return fromU16s(r);
        },
        .pminub, .pmaxub => {
            const x = u8s(a);
            const y = u8s(b);
            var r: [16]u8 = undefined;
            inline for (0..16) |i| r[i] = if (op == .pminub) @min(x[i], y[i]) else @max(x[i], y[i]);
            return fromU8s(r);
        },
        .pminsw, .pmaxsw => {
            const x: [8]i16 = @bitCast(a);
            const y: [8]i16 = @bitCast(b);
            var r: [8]i16 = undefined;
            inline for (0..8) |i| r[i] = if (op == .pminsw) @min(x[i], y[i]) else @max(x[i], y[i]);
            return @bitCast(r);
        },
        .packsswb => {
            const x: [8]i16 = @bitCast(a);
            const y: [8]i16 = @bitCast(b);
            var r: [16]i8 = undefined;
            inline for (0..8) |i| r[i] = satI8(x[i]);
            inline for (0..8) |i| r[8 + i] = satI8(y[i]);
            return @bitCast(r);
        },
        .packssdw => {
            const x: [4]i32 = @bitCast(a);
            const y: [4]i32 = @bitCast(b);
            var r: [8]i16 = undefined;
            inline for (0..4) |i| r[i] = satI16(x[i]);
            inline for (0..4) |i| r[4 + i] = satI16(y[i]);
            return @bitCast(r);
        },
        .packusdw => {
            const x: [4]i32 = @bitCast(a);
            const y: [4]i32 = @bitCast(b);
            var r: [8]u16 = undefined;
            inline for (0..4) |i| {
                r[i] = @intCast(std.math.clamp(x[i], 0, 65535));
                r[4 + i] = @intCast(std.math.clamp(y[i], 0, 65535));
            }
            return fromU16s(r);
        },
        .packuswb => {
            const x: [8]i16 = @bitCast(a);
            const y: [8]i16 = @bitCast(b);
            var r: [16]u8 = undefined;
            inline for (0..8) |i| r[i] = @intCast(std.math.clamp(x[i], 0, 255));
            inline for (0..8) |i| r[8 + i] = @intCast(std.math.clamp(y[i], 0, 255));
            return fromU8s(r);
        },
        .punpcklbw, .punpckhbw => {
            const x = u8s(a);
            const y = u8s(b);
            var r: [16]u8 = undefined;
            const base: usize = if (op == .punpcklbw) 0 else 8;
            inline for (0..8) |i| {
                r[2 * i] = x[base + i];
                r[2 * i + 1] = y[base + i];
            }
            return fromU8s(r);
        },
        .punpcklwd, .punpckhwd => {
            const x = u16s(a);
            const y = u16s(b);
            var r: [8]u16 = undefined;
            const base: usize = if (op == .punpcklwd) 0 else 4;
            inline for (0..4) |i| {
                r[2 * i] = x[base + i];
                r[2 * i + 1] = y[base + i];
            }
            return fromU16s(r);
        },
        .punpckldq, .punpckhdq => {
            const x = u32s(a);
            const y = u32s(b);
            const base: usize = if (op == .punpckldq) 0 else 2;
            return fromU32s(.{ x[base], y[base], x[base + 1], y[base + 1] });
        },
        .punpcklqdq, .punpckhqdq => {
            return if (op == .punpcklqdq) .{ a[0], b[0] } else .{ a[1], b[1] };
        },
        else => return a,
    }
}

fn packShift(op: Sse, v: Vec, count: u32) Vec {
    switch (op) {
        .psllw, .psrlw, .psraw => {
            const x = u16s(v);
            var r: [8]u16 = undefined;
            inline for (0..8) |i| {
                r[i] = switch (op) {
                    .psllw => if (count >= 16) 0 else x[i] << @intCast(count),
                    .psrlw => if (count >= 16) 0 else x[i] >> @intCast(count),
                    else => blk: {
                        const sx: i16 = @bitCast(x[i]);
                        break :blk @bitCast(if (count >= 16) (if (sx < 0) @as(i16, -1) else 0) else sx >> @intCast(count));
                    },
                };
            }
            return fromU16s(r);
        },
        .pslld, .psrld, .psrad => {
            const x = u32s(v);
            var r: [4]u32 = undefined;
            inline for (0..4) |i| {
                r[i] = switch (op) {
                    .pslld => if (count >= 32) 0 else x[i] << @intCast(count),
                    .psrld => if (count >= 32) 0 else x[i] >> @intCast(count),
                    else => blk: {
                        const sx: i32 = @bitCast(x[i]);
                        break :blk @bitCast(if (count >= 32) (if (sx < 0) @as(i32, -1) else 0) else sx >> @intCast(count));
                    },
                };
            }
            return fromU32s(r);
        },
        else => {
            var r: [2]u64 = undefined;
            inline for (0..2) |i| {
                r[i] = if (op == .psllq) (if (count >= 64) 0 else v[i] << @intCast(count)) else (if (count >= 64) 0 else v[i] >> @intCast(count));
            }
            return r;
        },
    }
}

// ---- FXSAVE/FXRSTOR/XSAVE/XRSTOR -------------------------------------------------

fn xsaveWrite(s: St, ins: *const Insn, off: u64, v: u64) Error!void {
    try common.writeMem(s, eaOf(s, ins) + off, 8, ins.pfx.seg, v);
}
fn xsaveRead(s: St, ins: *const Insn, off: u64) Error!u64 {
    return common.readMem(s, eaOf(s, ins) + off, 8, ins.pfx.seg);
}

fn x87AbridgedFtw(r: *Regs) u8 {
    const top = x87Top(r);
    var b: u8 = 0;
    for (0..8) |i| {
        const phys = (top +% @as(u3, @intCast(i))) & 7;
        if (((r.ftw >> @intCast(@as(u32, phys) * 2)) & 3) != 3) b |= (@as(u8, 1) << @intCast(phys));
    }
    return b;
}

/// Write the 512-byte legacy FXSAVE image (bytes 0..415; the reserved tail is
/// left alone, as FXSAVE/XSAVE do).
fn fxsaveX87(s: St, ins: *const Insn) Error!void {
    const r = s.r;
    const ab = x87AbridgedFtw(r);
    try xsaveWrite(s, ins, 0, (@as(u64, r.fop) << 48) | (@as(u64, ab) << 32) |
        (@as(u64, r.fsw) << 16) | r.fcw);
    try xsaveWrite(s, ins, 8, r.fip);
    try xsaveWrite(s, ins, 16, r.fdp);
    for (0..8) |i| {
        const u: u80 = @bitCast(x87Get(r, @intCast(i)));
        try xsaveWrite(s, ins, 32 + i * 16, @truncate(u));
        try xsaveWrite(s, ins, 40 + i * 16, @as(u64, @truncate(u >> 64)) & 0xffff);
    }
}

fn fxsaveSSE(s: St, ins: *const Insn) Error!void {
    const r = s.r;
    try xsaveWrite(s, ins, 24, (@as(u64, 0xffff) << 32) | r.mxcsr);
    for (0..16) |i| {
        try xsaveWrite(s, ins, 160 + i * 16, r.xmm[i][0]);
        try xsaveWrite(s, ins, 168 + i * 16, r.xmm[i][1]);
    }
}

fn fxsaveLegacy(s: St, ins: *const Insn) Error!void {
    try fxsaveX87(s, ins);
    try fxsaveSSE(s, ins);
}

/// Architectural init-state predicates used by the compact (XSAVEC/XSAVES)
/// format.
fn x87IsInit(r: *const Regs) bool {
    if (r.fcw != 0x037f or r.fsw != 0 or r.ftw != 0xffff or
        r.fop != 0 or r.fip != 0 or r.fdp != 0) return false;
    // The architectural init template also has all eight data registers
    // zero; empty tags alone are not enough (FSTP leaves the value behind).
    for (r.x87) |p| {
        if (p[0] != 0 or p[1] != 0) return false;
    }
    return true;
}
fn sseIsInit(r: *const Regs) bool {
    if (r.mxcsr != 0x1f80) return false;
    for (0..16) |i| {
        if (r.xmm[i][0] != 0 or r.xmm[i][1] != 0) return false;
    }
    return true;
}
fn avxIsInit(r: *const Regs) bool {
    for (0..16) |i| {
        if (r.ymm_hi[i][0] != 0 or r.ymm_hi[i][1] != 0) return false;
    }
    return true;
}
fn setX87Init(r: *Regs) void {
    r.fcw = 0x037f;
    r.fsw = 0;
    r.ftw = 0xffff;
    r.fop = 0;
    r.fip = 0;
    r.fdp = 0;
    for (&r.x87) |*p| p.* = .{ 0, 0 };
}
fn setSseInit(r: *Regs) void {
    r.mxcsr = 0x1f80;
    for (&r.xmm) |*p| p.* = .{ 0, 0 };
}
fn setAvxInit(r: *Regs) void {
    for (&r.ymm_hi) |*p| p.* = .{ 0, 0 };
}

/// Restore selected legacy components from the 52 qwords (416 bytes) that
/// cover the used FXSAVE fields. Components whose XSTATE_BV bit is clear are
/// left untouched.
fn fxrstorFields(r: *Regs, q: *const [52]u64, load_x87: bool, load_sse: bool) void {
    if (load_x87) {
        const w = q[0];
        r.fcw = @truncate(w);
        r.fsw = @truncate(w >> 16);
        const ab: u8 = @truncate(w >> 32);
        r.fop = @truncate(w >> 48);
        r.fip = q[1];
        r.fdp = q[2];
        const top = x87Top(r);
        for (0..8) |i| {
            const phys = (top +% @as(u3, @intCast(i))) & 7;
            r.x87[phys][0] = q[4 + 2 * i];
            r.x87[phys][1] = q[5 + 2 * i] & 0xffff;
        }
        for (0..8) |p| {
            const u: u80 = (@as(u80, r.x87[p][1] & 0xffff) << 64) | r.x87[p][0];
            if ((ab >> @intCast(p)) & 1 != 0) {
                x87SetTag(r, @intCast(p), x87TagOf(@bitCast(u)));
            } else {
                x87SetTag(r, @intCast(p), 3);
            }
        }
    }
    if (load_sse) {
        r.mxcsr = @truncate(q[3]);
        for (0..16) |i| {
            r.xmm[i][0] = q[20 + 2 * i];
            r.xmm[i][1] = q[21 + 2 * i];
        }
    }
}

fn fxsave(s: St, ins: *const Insn) Error!Exit {
    if (eaOf(s, ins) & 15 != 0) return common.misaligned(s, eaOf(s, ins));
    try fxsaveLegacy(s, ins);
    return .next;
}

fn fxrstor(s: St, ins: *const Insn) Error!Exit {
    if (eaOf(s, ins) & 15 != 0) return common.misaligned(s, eaOf(s, ins));
    // Read all used fields first: a fault must not leave partial state.
    var q: [52]u64 = undefined;
    for (0..52) |i| q[i] = try xsaveRead(s, ins, @as(u64, i) * 8);
    fxrstorFields(s.r, &q, true, true);
    return .next;
}

fn xsaveCompSize(bit: u6) u64 {
    return switch (bit) {
        2 => 256,
        5 => 64,
        6 => 512,
        7 => 1024,
        else => 0,
    };
}

fn xsaveStdOff(bit: u6) u64 {
    return switch (bit) {
        2 => 576,
        5 => 1088,
        6 => 1152,
        7 => 1664,
        else => 0,
    };
}

fn opmaskIsInit(r: *const Regs) bool {
    for (r.k) |v| if (v != 0) return false;
    return true;
}
fn zmmHiIsInit(r: *const Regs) bool {
    for (0..16) |i| {
        if (r.zmm_hi256[i][0] != 0 or r.zmm_hi256[i][1] != 0) return false;
        if (r.zmm_hi384[i][0] != 0 or r.zmm_hi384[i][1] != 0) return false;
    }
    return true;
}
fn hi16IsInit(r: *const Regs) bool {
    for (0..16) |i| {
        if (r.zmm16_lo[i][0] != 0 or r.zmm16_lo[i][1] != 0) return false;
        if (r.zmm16_hi[i][0] != 0 or r.zmm16_hi[i][1] != 0) return false;
        if (r.zmm_hi256[16 + i][0] != 0 or r.zmm_hi256[16 + i][1] != 0) return false;
        if (r.zmm_hi384[16 + i][0] != 0 or r.zmm_hi384[16 + i][1] != 0) return false;
    }
    return true;
}
fn setOpmaskInit(r: *Regs) void {
    r.k = @splat(0);
}
fn setZmmHiInit(r: *Regs) void {
    for (0..16) |i| {
        r.zmm_hi256[i] = .{ 0, 0 };
        r.zmm_hi384[i] = .{ 0, 0 };
    }
}
fn setHi16Init(r: *Regs) void {
    for (0..16) |i| {
        r.zmm16_lo[i] = .{ 0, 0 };
        r.zmm16_hi[i] = .{ 0, 0 };
        r.zmm_hi256[16 + i] = .{ 0, 0 };
        r.zmm_hi384[16 + i] = .{ 0, 0 };
    }
}

fn xsaveComp(s: St, ins: *const Insn, bit: u6, off: u64) Error!void {
    const r = s.r;
    switch (bit) {
        2 => for (0..16) |i| {
            try xsaveWrite(s, ins, off + @as(u64, i) * 16, r.ymm_hi[i][0]);
            try xsaveWrite(s, ins, off + @as(u64, i) * 16 + 8, r.ymm_hi[i][1]);
        },
        5 => for (0..8) |i| try xsaveWrite(s, ins, off + @as(u64, i) * 8, r.k[i]),
        6 => for (0..16) |i| {
            try xsaveWrite(s, ins, off + @as(u64, i) * 32, r.zmm_hi256[i][0]);
            try xsaveWrite(s, ins, off + @as(u64, i) * 32 + 8, r.zmm_hi256[i][1]);
            try xsaveWrite(s, ins, off + @as(u64, i) * 32 + 16, r.zmm_hi384[i][0]);
            try xsaveWrite(s, ins, off + @as(u64, i) * 32 + 24, r.zmm_hi384[i][1]);
        },
        7 => for (0..16) |i| {
            const b = off + @as(u64, i) * 64;
            try xsaveWrite(s, ins, b, r.zmm16_lo[i][0]);
            try xsaveWrite(s, ins, b + 8, r.zmm16_lo[i][1]);
            try xsaveWrite(s, ins, b + 16, r.zmm16_hi[i][0]);
            try xsaveWrite(s, ins, b + 24, r.zmm16_hi[i][1]);
            try xsaveWrite(s, ins, b + 32, r.zmm_hi256[16 + i][0]);
            try xsaveWrite(s, ins, b + 40, r.zmm_hi256[16 + i][1]);
            try xsaveWrite(s, ins, b + 48, r.zmm_hi384[16 + i][0]);
            try xsaveWrite(s, ins, b + 56, r.zmm_hi384[16 + i][1]);
        },
        else => {},
    }
}

fn xsaveCompRead(s: St, ins: *const Insn, bit: u6, off: u64, buf: *[128]u64) Error!void {
    const n: u64 = xsaveCompSize(bit) / 8;
    var i: u64 = 0;
    while (i < n) : (i += 1) buf[i] = try xsaveRead(s, ins, off + i * 8);
}

fn xsaveCompPut(s: *Regs, bit: u6, buf: *const [128]u64) void {
    switch (bit) {
        2 => {
            for (0..16) |i| s.ymm_hi[i] = .{ buf[2 * i], buf[2 * i + 1] };
        },
        5 => {
            for (0..8) |i| s.k[i] = buf[i];
        },
        6 => for (0..16) |i| {
            s.zmm_hi256[i] = .{ buf[4 * i], buf[4 * i + 1] };
            s.zmm_hi384[i] = .{ buf[4 * i + 2], buf[4 * i + 3] };
        },
        7 => for (0..16) |i| {
            s.zmm16_lo[i] = .{ buf[8 * i], buf[8 * i + 1] };
            s.zmm16_hi[i] = .{ buf[8 * i + 2], buf[8 * i + 3] };
            s.zmm_hi256[16 + i] = .{ buf[8 * i + 4], buf[8 * i + 5] };
            s.zmm_hi384[16 + i] = .{ buf[8 * i + 6], buf[8 * i + 7] };
        },
        else => {},
    }
}

fn xsave(s: St, ins: *const Insn) Error!Exit {
    const ea = eaOf(s, ins);
    if (ea & 63 != 0) return common.misaligned(s, ea);
    const mask = (s.r.rdx << 32) | (s.r.rax & 0xffff_ffff);
    const xcr0 = s.priv().xcr0;
    if (mask & ~xcr0 != 0) return common.misaligned(s, ea);
    const sel = mask & xcr0;
    const va = ea +% common.segBase(s.r, ins.pfx.seg);
    // Probe only the regions this save touches: legacy/header and each
    // selected standard component.
    if (sel & 3 != 0 or true) {
        var off: u64 = 0;
        while (off < 576) : (off += 8) try s.m.probe(va + off, .write);
    }
    inline for (.{ 2, 5, 6, 7 }) |bit| {
        if (sel & (@as(u64, 1) << bit) != 0) {
            const sz = xsaveCompSize(bit);
            var off: u64 = 0;
            while (off < sz) : (off += 8) try s.m.probe(va + xsaveStdOff(bit) + off, .write);
        }
    }
    if (sel & 3 != 0) try fxsaveLegacy(s, ins);
    try xsaveWrite(s, ins, 512, sel);
    try xsaveWrite(s, ins, 520, 0);
    inline for (.{ 2, 5, 6, 7 }) |bit| {
        if (sel & (@as(u64, 1) << bit) != 0) try xsaveComp(s, ins, bit, xsaveStdOff(bit));
    }
    return .next;
}

/// XSAVEC/XSAVES: compact format with the architectural init-state
/// optimization. XSTATE_BV holds only the non-init components; XCOMP_BV has
/// bit 63 set and lists every selected component (their space is allocated).
fn xsavec(s: St, ins: *const Insn) Error!Exit {
    const ea = eaOf(s, ins);
    if (ea & 63 != 0) return common.misaligned(s, ea);
    const mask = (s.r.rdx << 32) | (s.r.rax & 0xffff_ffff);
    const xcr0 = s.priv().xcr0;
    if (mask & ~xcr0 != 0) return common.misaligned(s, ea);
    const sel = mask & xcr0;
    var bv: u64 = 0;
    if (sel & 1 != 0 and !x87IsInit(s.r)) bv |= 1;
    if (sel & 2 != 0 and !sseIsInit(s.r)) bv |= 2;
    inline for (.{ 2, 5, 6, 7 }) |bit| {
        if (sel & (@as(u64, 1) << bit) != 0) {
            const init = switch (bit) {
                2 => avxIsInit(s.r),
                5 => opmaskIsInit(s.r),
                6 => zmmHiIsInit(s.r),
                else => hi16IsInit(s.r),
            };
            if (!init) bv |= @as(u64, 1) << bit;
        }
    }
    var area: u64 = 576;
    inline for (.{ 2, 5, 6, 7 }) |bit| {
        if (sel & (@as(u64, 1) << bit) != 0) area += xsaveCompSize(bit);
    }
    const va = ea +% common.segBase(s.r, ins.pfx.seg);
    var off: u64 = 0;
    while (off < area) : (off += 8) try s.m.probe(va + off, .write);

    try xsaveWrite(s, ins, 512, bv);
    try xsaveWrite(s, ins, 520, 0x8000_0000_0000_0000 | sel);
    if (sel & 1 != 0 and bv & 1 != 0) try fxsaveX87(s, ins);
    if (sel & 2 != 0 and bv & 2 != 0) try fxsaveSSE(s, ins);
    var comp_off: u64 = 576;
    inline for (.{ 2, 5, 6, 7 }) |bit| {
        if (sel & (@as(u64, 1) << bit) != 0) {
            if (bv & (@as(u64, 1) << bit) != 0) try xsaveComp(s, ins, bit, comp_off);
            comp_off += xsaveCompSize(bit);
        }
    }
    return .next;
}

/// XRSTOR/XRSTORS. The compact form (XCOMP_BV bit 63) initializes components
/// that are present in the compacted area but absent from XSTATE_BV;
/// components absent from XCOMP_BV are left alone. XRSTORS requires the
/// compact form.
fn xrstorState(s: St, ins: *const Insn, rstors: bool) Error!Exit {
    const ea = eaOf(s, ins);
    if (ea & 63 != 0) return common.misaligned(s, ea);
    const xstate = try xsaveRead(s, ins, 512);
    const xcomp = try xsaveRead(s, ins, 520);
    var h: u64 = 528;
    while (h < 576) : (h += 8) {
        if (try xsaveRead(s, ins, h) != 0) return common.misaligned(s, ea);
    }
    const xcr0 = s.priv().xcr0;
    if (xcomp & (0x8000_0000_0000_0000) != 0) {
        const comp = xcomp & ~@as(u64, 0x8000_0000_0000_0000);
        if (comp & ~xcr0 != 0 or xstate & ~comp != 0) return common.misaligned(s, ea);
        var area: u64 = 576;
        inline for (.{ 2, 5, 6, 7 }) |bit| {
            if (comp & (@as(u64, 1) << bit) != 0) area += xsaveCompSize(bit);
        }
        const va = ea +% common.segBase(s.r, ins.pfx.seg);
        var off: u64 = 0;
        while (off < area) : (off += 8) try s.m.probe(va + off, .read);
        var q: [52]u64 = undefined;
        if (comp & 3 != 0) {
            for (0..52) |i| q[i] = try xsaveRead(s, ins, @as(u64, i) * 8);
        }
        var bufs: [4][128]u64 = @splat(@splat(0));
        var comp_off: u64 = 576;
        inline for (.{ 2, 5, 6, 7 }, 0..) |bit, bi| {
            if (comp & (@as(u64, 1) << bit) != 0) {
                if (xstate & (@as(u64, 1) << bit) != 0)
                    try xsaveCompRead(s, ins, bit, comp_off, &bufs[bi]);
                comp_off += xsaveCompSize(bit);
            }
        }
        if (comp & 1 != 0) {
            if (xstate & 1 != 0) fxrstorFields(s.r, &q, true, false) else setX87Init(s.r);
        }
        if (comp & 2 != 0) {
            if (xstate & 2 != 0) fxrstorFields(s.r, &q, false, true) else setSseInit(s.r);
        }
        inline for (.{ 2, 5, 6, 7 }, 0..) |bit, bi| {
            if (comp & (@as(u64, 1) << bit) != 0) {
                if (xstate & (@as(u64, 1) << bit) != 0) {
                    xsaveCompPut(s.r, bit, &bufs[bi]);
                } else switch (bit) {
                    2 => setAvxInit(s.r),
                    5 => setOpmaskInit(s.r),
                    6 => setZmmHiInit(s.r),
                    else => setHi16Init(s.r),
                }
            }
        }
        return .next;
    }
    if (rstors) return common.misaligned(s, ea);
    if (xcomp != 0 or xstate & ~xcr0 != 0) return common.misaligned(s, ea);
    var q: [52]u64 = undefined;
    if (xstate & 3 != 0) {
        for (0..52) |i| q[i] = try xsaveRead(s, ins, @as(u64, i) * 8);
    }
    var bufs: [4][128]u64 = @splat(@splat(0));
    inline for (.{ 2, 5, 6, 7 }, 0..) |bit, bi| {
        if (xstate & (@as(u64, 1) << bit) != 0)
            try xsaveCompRead(s, ins, bit, xsaveStdOff(bit), &bufs[bi]);
    }
    if (xstate & 3 != 0) fxrstorFields(s.r, &q, xstate & 1 != 0, xstate & 2 != 0);
    inline for (.{ 2, 5, 6, 7 }, 0..) |bit, bi| {
        if (xstate & (@as(u64, 1) << bit) != 0) xsaveCompPut(s.r, bit, &bufs[bi]);
    }
    return .next;
}

// ---- x87 -------------------------------------------------------------------------

// ---- x87 (FPU) -------------------------------------------------------------------
//
// ST(0)..ST(7) are eight physical 80-bit slots; fsw bits 11..13 hold TOP.
// ftw keeps the hardware tag word (2 bits per physical register: 00 valid,
// 01 zero, 10 special, 11 empty) and is updated on every write/pop. The
// arithmetic core uses the exact f80 representation (vendored x87rt
// soft-float) and rounds to nearest-even, the x87 reset mode and the mode
// baseline userland runs in. FRNDINT, FIST/FISTP/FISTTP and FST/FSTP honour
// FCW.RC exactly through the shared f32/f64 soft-float rounder.

const X87_IE: u16 = 1 << 0;
const X87_DE: u16 = 1 << 1;
const X87_ZE: u16 = 1 << 2;
const X87_OE: u16 = 1 << 3;
const X87_UE: u16 = 1 << 4;
const X87_PE: u16 = 1 << 5;
const X87_SF: u16 = 1 << 6;
const X87_ES: u16 = 1 << 7;
const X87_C0: u16 = 1 << 8;
const X87_C1: u16 = 1 << 9;
const X87_C2: u16 = 1 << 10;
const X87_C3: u16 = 1 << 14;

const x87_ln2: f80 = 0.693147180559945309417232121458176568;
const x87_pi: f80 = 3.141592653589793238462643383279502884;
const x87_pi_2: f80 = 1.570796326794896619231321691639751442;

inline fn x87Top(r: *Regs) u3 {
    return @intCast((r.fsw >> 11) & 7);
}
inline fn x87SetTop(r: *Regs, t: u3) void {
    r.fsw = (r.fsw & ~@as(u16, 7 << 11)) | (@as(u16, t) << 11);
}
inline fn x87Phys(r: *Regs, i: u3) u3 {
    return (x87Top(r) +% i) & 7;
}
inline fn x87Get(r: *Regs, i: u3) f80 {
    const p = r.x87[x87Phys(r, i)];
    const u: u80 = (@as(u80, p[1] & 0xffff) << 64) | p[0];
    return @bitCast(u);
}
fn x87Indefinite() f80 {
    return @bitCast(@as(u80, 0xffff_c000_0000_0000_0000));
}
inline fn x87Sign(v: f80) bool {
    return (@as(u80, @bitCast(v)) >> 79) & 1 != 0;
}
fn x87IsNan(v: f80) bool {
    const u: u80 = @bitCast(v);
    const e: u16 = @as(u16, @truncate(u >> 64)) & 0x7fff;
    const sig: u64 = @truncate(u);
    return e == 0x7fff and (sig & 0x7fff_ffff_ffff_ffff) != 0;
}
fn x87IsSnan(v: f80) bool {
    const u: u80 = @bitCast(v);
    const e: u16 = @as(u16, @truncate(u >> 64)) & 0x7fff;
    const sig: u64 = @truncate(u);
    return e == 0x7fff and (sig & 0x7fff_ffff_ffff_ffff) != 0 and (sig & (@as(u64, 1) << 62)) == 0;
}
fn x87IsDenorm(v: f80) bool {
    const u: u80 = @bitCast(v);
    const e: u16 = @as(u16, @truncate(u >> 64)) & 0x7fff;
    const sig: u64 = @truncate(u);
    return e == 0 and (sig & 0x7fff_ffff_ffff_ffff) != 0;
}
fn x87Quiet(v: f80) f80 {
    const u: u80 = @bitCast(v);
    const sig: u64 = @truncate(u);
    return @bitCast((u & ~@as(u80, 0xffff_ffff_ffff_ffff)) |
        @as(u80, sig | 0xc000_0000_0000_0000));
}
fn x87TagOf(v: f80) u2 {
    const u: u80 = @bitCast(v);
    const e: u16 = @as(u16, @truncate(u >> 64)) & 0x7fff;
    const sig: u64 = @truncate(u);
    if (e == 0 and sig == 0) return 1; // zero
    if (e == 0 or e == 0x7fff) return 2; // denormal or NaN/inf
    return 0;
}
fn x87SetTag(r: *Regs, phys: u3, tag: u2) void {
    const sh: u4 = @intCast(@as(u32, phys) * 2);
    r.ftw = (r.ftw & ~(@as(u16, 3) << sh)) | (@as(u16, tag) << sh);
}
fn x87SetPhy(r: *Regs, phys: u3, v: f80) void {
    const u: u80 = @bitCast(v);
    r.x87[phys][0] = @truncate(u);
    r.x87[phys][1] = @as(u64, @truncate(u >> 64)) & 0xffff;
    x87SetTag(r, phys, x87TagOf(v));
}
inline fn x87Set(r: *Regs, i: u3, v: f80) void {
    x87SetPhy(r, x87Phys(r, i), v);
}
fn x87GetSrc(s: St, i: u3) f80 {
    const r = s.r;
    const phys = x87Phys(r, i);
    if ((r.ftw >> @intCast(@as(u32, phys) * 2)) & 3 == 3) {
        x87Exc(r, X87_IE | X87_SF);
        return x87Indefinite();
    }
    return x87Get(r, i);
}
fn x87Push(s: St, v: f80) void {
    const r = s.r;
    const nt = (x87Top(r) -% 1) & 7;
    x87SetTop(r, nt);
    if ((r.ftw >> @intCast(@as(u32, nt) * 2)) & 3 != 3) {
        // Stack overflow: hardware pushes the QNaN indefinite, not the value.
        r.fsw |= X87_C1;
        x87Exc(r, X87_IE | X87_SF);
        x87SetPhy(r, nt, x87Indefinite());
        return;
    }
    x87SetPhy(r, nt, v);
}
inline fn x87Pop(r: *Regs) void {
    const t = x87Top(r);
    x87SetTag(r, t, 3);
    x87SetTop(r, (t +% 1) & 7);
}
fn x87UpdateES(r: *Regs) void {
    const mask: u16 = r.fcw & 0x3f;
    if ((r.fsw & 0x3f & ~mask) != 0) r.fsw |= X87_ES else r.fsw &= ~X87_ES;
}
fn x87Exc(r: *Regs, bits: u16) void {
    r.fsw |= bits;
    x87UpdateES(r);
}
fn x87ClearExc(r: *Regs) void {
    r.fsw &= ~@as(u16, 0xff);
}
fn x87SetC1(r: *Regs, on: bool) void {
    r.fsw = (r.fsw & ~X87_C1) | (if (on) X87_C1 else 0);
}
fn x87Invalid(r: *Regs) f80 {
    x87Exc(r, X87_IE);
    return x87Indefinite();
}

// ---- exactness predicates (RNE path) ---------------------------------------------
//
// The vendored f80 soft-float rounds correctly but does not expose the inexact
// flag. These predicates compute, from the integer significands, whether the
// exact result is representable in 64 significand bits; the caller ORs PE.

const X87Un = struct { e: i32, sig: u64 };

fn x87Unpack(v: f80) X87Un {
    const u: u80 = @bitCast(v);
    const exp: u16 = @as(u16, @truncate(u >> 64)) & 0x7fff;
    const sig: u64 = @truncate(u);
    const e: i32 = if (exp == 0) 1 - 16383 else @as(i32, exp) - 16383;
    return .{ .e = e, .sig = sig };
}

fn x87Neg(v: f80) f80 {
    var u: u80 = @bitCast(v);
    u ^= @as(u80, 1) << 79;
    return @bitCast(u);
}

fn x87SqrtInexact(v: f80) bool {
    if (v == 0 or std.math.isInf(v)) return false;
    const r = @sqrt(v);
    const ur = x87Unpack(r);
    const uv = x87Unpack(v);
    const p = fpu.mul64(ur.sig, ur.sig);
    const ep: i32 = 2 * ur.e - 63;
    const d: i32 = ep - uv.e;
    if (d == 0) return !(p.hi == 0 and p.lo == uv.sig);
    if (d > 0) {
        if (d > 64 or p.hi != 0) return true;
        const shifted = p.lo << @intCast(d);
        return shifted != uv.sig;
    }
    const need = -d;
    if (need > 127) return true;
    const s: u128 = @as(u128, uv.sig) << @intCast(need);
    return !(s == (@as(u128, p.hi) << 64 | @as(u128, p.lo)));
}

const X87Arith = enum { add, sub, mul, div };

// ---- exact binary80 arithmetic (x87 only; FCW.RC and denormal results) ----
//
// The vendored f80 compiler-rt helpers round to nearest and flush denormal
// results. x87 needs all four FCW rounding modes and exact denormal results,
// so the four arithmetic operations are implemented here on the integer
// significand/exponent representation. fpu/A64 are untouched.

const X87Dec = struct { s: bool, e: i32, m: u64 };

fn x87Decode(v: f80) X87Dec {
    const u: u80 = @bitCast(v);
    const E: u16 = @as(u16, @truncate(u >> 64)) & 0x7fff;
    const sig: u64 = @truncate(u);
    const s = (u >> 79) & 1 != 0;
    const e: i32 = @as(i32, if (E == 0) @as(u16, 1) else E) - 16383 - 63;
    return .{ .s = s, .e = e, .m = sig };
}

fn x87ZeroSign(s: bool) f80 {
    return @bitCast(@as(u80, if (s) 0x8000_0000_0000_0000_0000 else 0));
}

fn x87InfSign(s: bool) f80 {
    return @bitCast((if (s) @as(u80, 1) << 79 else 0) |
        (@as(u80, 0x7fff) << 64) | @as(u80, 0x8000_0000_0000_0000));
}

fn x87MaxFinite(s: bool) f80 {
    var u: u80 = (@as(u80, 0x7ffe) << 64) | @as(u80, 0xffff_ffff_ffff_ffff);
    if (s) u |= @as(u80, 1) << 79;
    return @bitCast(u);
}

fn x87Bits(s: bool, E: u16, sig: u64) f80 {
    return @bitCast((if (s) @as(u80, 1) << 79 else 0) |
        (@as(u80, E) << 64) | @as(u80, sig));
}

fn x87Overflow(s: bool, rm: u32, fl: *u32) f80 {
    fl.* |= fpu.OF | fpu.NX;
    const to_inf = switch (rm) {
        fpu.RNE, fpu.RMM => true,
        fpu.RUP => !s,
        fpu.RDN => s,
        else => false,
    };
    return if (to_inf) x87InfSign(s) else x87MaxFinite(s);
}

fn x87RoundInc(rm: u32, s: bool, lsb: u64, rem: u64, half: u64) bool {
    return switch (rm) {
        fpu.RNE => rem > half or (rem == half and lsb & 1 != 0),
        fpu.RTZ => false,
        fpu.RDN => s and rem != 0,
        fpu.RUP => !s and rem != 0,
        else => rem >= half,
    };
}

/// Round the integer/guard value `m * 2^e` (plus a sticky bit below bit 0 of
/// m) to an 80-bit result. `m` may have any width up to 128 bits.
fn x87RoundPack(s: bool, e0: i32, m0: u128, sticky: bool, rm: u32, fl: *u32) f80 {
    var m = m0;
    var e = e0;
    if (m == 0) {
        if (!sticky) return x87ZeroSign(s);
        // A value strictly between zero and the smallest representable
        // magnitude: directed modes may round to the minimum denormal.
        fl.* |= fpu.NX | fpu.UF;
        return switch (rm) {
            fpu.RUP => if (s) x87ZeroSign(s) else x87Bits(false, 0, 1),
            fpu.RDN => if (s) x87Bits(true, 0, 1) else x87ZeroSign(s),
            else => x87ZeroSign(s),
        };
    }
    const lz: u32 = @intCast(@clz(m));
    m <<= @intCast(lz);
    e -= @as(i32, @intCast(lz));
    var q: u64 = @truncate(m >> 64);
    var rem: u64 = @truncate(m);
    if (sticky) rem |= 1;
    var exr: i32 = e + 127; // unbiased exponent of q's leading bit (q bit63 = 1)
    const half: u64 = @as(u64, 1) << 63;
    if (exr >= -16382) {
        // Normal result (or overflow).
        const inc = x87RoundInc(rm, s, q, rem, half);
        if (inc) {
            q +%= 1;
            if (q == 0) {
                q = half;
                exr += 1;
            }
        }
        if (rem != 0) fl.* |= fpu.NX;
        if (exr + 16383 >= 0x7fff) return x87Overflow(s, rm, fl);
        return x87Bits(s, @intCast(exr + 16383), q);
    }
    // Denormal result: sig = round(q * 2^(exr+16382)) in units of 2^-16445.
    const dsh: i32 = -(exr + 16382); // >= 1
    var sig: u64 = 0;
    var inexact = false;
    if (dsh >= 64) {
        if (dsh == 64) {
            inexact = q != 0 or rem != 0;
            const qj: u64 = q | @intFromBool(rem != 0);
            const inc = x87RoundInc(rm, s, 0, qj, half);
            if (inc) sig = 1;
        } else {
            inexact = q != 0 or rem != 0;
            const inc = switch (rm) {
                fpu.RUP => !s and inexact,
                fpu.RDN => s and inexact,
                else => false,
            };
            if (inc) sig = 1;
        }
    } else {
        const sh: u6 = @intCast(dsh);
        sig = q >> sh;
        const lost: u64 = q << @intCast(64 - dsh);
        const remq: u64 = (rem >> sh) | @intFromBool((rem & ((@as(u64, 1) << sh) - 1)) != 0);
        const rr: u64 = lost | remq;
        inexact = rr != 0;
        const inc = x87RoundInc(rm, s, sig, rr, half);
        sig +%= @intFromBool(inc);
    }
    if (inexact) {
        fl.* |= fpu.NX | fpu.UF;
    }
    if (sig & (@as(u64, 1) << 63) != 0) return x87Bits(s, 1, sig);
    return x87Bits(s, 0, sig);
}

fn x87CmpAbs(a: X87Dec, b: X87Dec) i2 {
    if (a.m == 0) return if (b.m == 0) 0 else -1;
    if (b.m == 0) return 1;
    const ta = a.e + 63 - @as(i32, @clz(a.m));
    const tb = b.e + 63 - @as(i32, @clz(b.m));
    if (ta != tb) return if (ta > tb) 1 else -1;
    const d = a.e - b.e;
    if (d == 0) return if (a.m > b.m) 1 else if (a.m < b.m) -1 else 0;
    if (d > 0) {
        const va = @as(u128, a.m) << @intCast(d);
        return if (va > b.m) 1 else if (va < b.m) -1 else 0;
    }
    const vb = @as(u128, b.m) << @intCast(-d);
    return if (a.m > vb) 1 else if (a.m < vb) -1 else 0;
}

/// a + b (b already has the sign required by the instruction).
fn x87CoreAdd(a: f80, b: f80, rm: u32, fl: *u32) f80 {
    const ua = x87Decode(a);
    const ub = x87Decode(b);
    if (ua.m == 0 and ub.m == 0) {
        if (ua.s != ub.s) return x87ZeroSign(rm == fpu.RDN);
        return x87ZeroSign(ua.s);
    }
    if (ua.m == 0) return b;
    if (ub.m == 0) return a;
    var big = ua;
    var small = ub;
    if (x87CmpAbs(ua, ub) < 0) {
        big = ub;
        small = ua;
    }
    const s = big.s;
    const same = big.s == small.s;
    const d: i32 = big.e - small.e;
    const A = @as(u128, big.m) << 64;
    var B: u128 = 0;
    if (d <= 64) {
        B = @as(u128, small.m) << @intCast(64 - d);
    } else {
        const rs: i32 = d - 64;
        if (rs >= 64) {
            B = 1;
        } else {
            const lost = (small.m & ((@as(u64, 1) << @intCast(rs)) - 1)) != 0;
            B = (@as(u128, small.m) >> @intCast(rs)) | @intFromBool(lost);
        }
    }
    var ex: i32 = big.e - 64;
    var M: u128 = 0;
    if (same) {
        const sum = A +% B;
        if (sum < A) {
            const st = sum & 1 != 0;
            M = (sum >> 1) | (@as(u128, 1) << 127) | @intFromBool(st);
            ex += 1;
        } else M = sum;
    } else {
        M = A -% B;
        if (M == 0) return x87ZeroSign(rm == fpu.RDN);
    }
    return x87RoundPack(s, ex, M, false, rm, fl);
}

fn x87CoreMul(a: f80, b: f80, rm: u32, fl: *u32) f80 {
    const ua = x87Decode(a);
    const ub = x87Decode(b);
    const s = ua.s != ub.s;
    if (ua.m == 0 or ub.m == 0) return x87ZeroSign(s);
    const p = fpu.mul64(ua.m, ub.m);
    const M = (@as(u128, p.hi) << 64) | @as(u128, p.lo);
    return x87RoundPack(s, ua.e + ub.e, M, false, rm, fl);
}

fn x87CoreDiv(a: f80, b: f80, rm: u32, fl: *u32) f80 {
    const ua = x87Decode(a);
    const ub = x87Decode(b);
    const s = ua.s != ub.s;
    if (ua.m == 0) return x87ZeroSign(s);
    var x: u128 = ua.m;
    var d: u128 = ub.m;
    var e: i32 = ua.e - ub.e;
    const sx: u32 = @clz(ua.m);
    const sd: u32 = @clz(ub.m);
    x <<= @intCast(sx);
    d <<= @intCast(sd);
    e -= @as(i32, @intCast(sx));
    e += @as(i32, @intCast(sd));
    if (x < d) {
        x <<= 1;
        e -= 1;
    }
    // Generate 128 quotient bits: the top 64 form the significand and the
    // low 64 the guard/round/sticky field.
    var q: u128 = 0;
    var i: u32 = 0;
    while (i < 128) : (i += 1) {
        q <<= 1;
        if (x >= d) {
            x -= d;
            q |= 1;
        }
        x <<= 1;
    }
    if (x != 0) q |= 1;
    return x87RoundPack(s, e - 127, q, false, rm, fl);
}

fn x87CoreExc(r: *Regs, fl: u32) void {
    var x: u16 = 0;
    if (fl & fpu.NX != 0) x |= X87_PE;
    if (fl & fpu.UF != 0) x |= X87_UE;
    if (fl & fpu.OF != 0) x |= X87_OE;
    if (fl & fpu.DZ != 0) x |= X87_ZE;
    if (fl & fpu.NV != 0) x |= X87_IE;
    if (x != 0) x87Exc(r, x);
}

fn x87Bin(r: *Regs, a: f80, b: f80, op: X87Arith) f80 {
    if (x87IsSnan(a) or x87IsSnan(b)) x87Exc(r, X87_IE);
    if (x87IsNan(a)) return x87Quiet(a);
    if (x87IsNan(b)) return x87Quiet(b);
    if ((x87IsDenorm(a) or x87IsDenorm(b)) and !(op == .div and b == 0))
        x87Exc(r, X87_DE);
    const rm = x87Rm(r);
    var fl: u32 = 0;
    const res: f80 = switch (op) {
        .add, .sub => blk: {
            const bb = if (op == .sub) x87Neg(b) else b;
            const ainf = std.math.isInf(a);
            const binf = std.math.isInf(bb);
            if (ainf or binf) {
                if (ainf and binf) {
                    if (x87Sign(a) != x87Sign(bb)) break :blk x87Invalid(r);
                    break :blk a;
                }
                break :blk if (ainf) a else bb;
            }
            break :blk x87CoreAdd(a, bb, rm, &fl);
        },
        .mul => blk: {
            const ainf = std.math.isInf(a);
            const binf = std.math.isInf(b);
            if ((ainf and b == 0) or (binf and a == 0)) break :blk x87Invalid(r);
            if (ainf or binf) {
                const s = x87Sign(a) != x87Sign(b);
                break :blk x87InfSign(s);
            }
            break :blk x87CoreMul(a, b, rm, &fl);
        },
        .div => blk: {
            const ainf = std.math.isInf(a);
            const binf = std.math.isInf(b);
            if (ainf and binf) break :blk x87Invalid(r);
            if (binf) {
                const s = x87Sign(a) != x87Sign(b);
                break :blk x87ZeroSign(s);
            }
            if (ainf) {
                const s = x87Sign(a) != x87Sign(b);
                break :blk x87InfSign(s);
            }
            if (b == 0) {
                if (a == 0) break :blk x87Invalid(r);
                x87Exc(r, X87_ZE);
                const s = x87Sign(a) != x87Sign(b);
                break :blk x87InfSign(s);
            }
            break :blk x87CoreDiv(a, b, rm, &fl);
        },
    };
    x87CoreExc(r, fl);
    return res;
}

fn x87RoundEven(v: f80) f80 {
    if (std.math.isNan(v) or std.math.isInf(v) or v == 0) return v;
    const t = @trunc(v);
    const d = v - t;
    if (d == 0.5) return if (@mod(t, 2) != 0) t + 1 else t;
    if (d == -0.5) return if (@mod(t, 2) != 0) t - 1 else t;
    if (d > 0.5) return t + 1;
    if (d < -0.5) return t - 1;
    return t;
}

fn x87RoundMode(r: *Regs, v: f80) f80 {
    if (std.math.isNan(v) or std.math.isInf(v) or v == 0) return v;
    return switch ((r.fcw >> 10) & 3) {
        0 => x87RoundEven(v),
        1 => @floor(v),
        2 => @ceil(v),
        else => @trunc(v),
    };
}

fn x87RoundC1(r: *Regs, exact: f80, rounded: f80) void {
    x87SetC1(r, @abs(rounded) > @abs(exact));
}

fn x87IntIndefinite(bits: u8) u64 {
    return switch (bits) {
        16 => 0x8000,
        32 => 0x8000_0000,
        else => 0x8000_0000_0000_0000,
    };
}

fn x87ToInt(r: *Regs, v: f80, bits: u8, trunc_only: bool) u64 {
    if (std.math.isNan(v) or std.math.isInf(v)) {
        x87Exc(r, X87_IE);
        x87SetC1(r, false);
        return x87IntIndefinite(bits);
    }
    const rounded = if (trunc_only) @trunc(v) else x87RoundMode(r, v);
    const lim: f80 = switch (bits) {
        16 => 0x1p15,
        32 => 0x1p31,
        else => 0x1p63,
    };
    if (rounded >= lim or rounded < -lim) {
        x87Exc(r, X87_IE);
        x87SetC1(r, false);
        return x87IntIndefinite(bits);
    }
    const iv: i64 = @intFromFloat(rounded);
    if (rounded != v) {
        if (!trunc_only) x87RoundC1(r, v, rounded);
        x87Exc(r, X87_PE);
    } else {
        x87SetC1(r, false);
    }
    return @bitCast(iv);
}

fn x87Rm(r: *const Regs) u32 {
    return switch ((r.fcw >> 10) & 3) {
        0 => fpu.RNE,
        1 => fpu.RDN,
        2 => fpu.RUP,
        else => fpu.RTZ,
    };
}

fn x87ToFloatBits(r: *Regs, v: f80, comptime T: type) u64 {
    const F = if (T == f32) fpu.F32 else fpu.F64;
    const u: u80 = @bitCast(v);
    const sign = (u >> 79) & 1 != 0;
    const e: u16 = @as(u16, @truncate(u >> 64)) & 0x7fff;
    const sig: u64 = @truncate(u);
    if (e == 0x7fff) {
        if ((sig & 0x7fff_ffff_ffff_ffff) == 0)
            return if (T == f32)
                (if (sign) 0xff80_0000 else 0x7f80_0000)
            else
                (if (sign) 0xfff0_0000_0000_0000 else 0x7ff0_0000_0000_0000);
        const m = sig | 0xc000_0000_0000_0000;
        return if (T == f32)
            (if (sign) @as(u32, 0x8000_0000) else 0) | 0x7f80_0000 | (@as(u32, @truncate(m >> 40)) & 0x007f_ffff)
        else
            (if (sign) @as(u64, 0x8000_0000_0000_0000) else 0) | 0x7ff0_0000_0000_0000 | ((m >> 11) & 0x000f_ffff_ffff_ffff);
    }
    if (e == 0) {
        if (sig == 0) return if (T == f32)
            (if (sign) 0x8000_0000 else 0)
        else
            (if (sign) 0x8000_0000_0000_0000 else 0);
        x87Exc(r, X87_UE | X87_PE);
        return if (T == f32)
            (if (sign) 0x8000_0000 else 0)
        else
            (if (sign) 0x8000_0000_0000_0000 else 0);
    }
    const ex: i32 = @as(i32, e) - 16383;
    const m: u64 = (sig >> 1) | (sig & 1);
    var fl: u32 = 0;
    const bits = F.roundPack(sign, ex, m, x87Rm(r), &fl);
    if (fl & fpu.NX != 0) x87Exc(r, X87_PE);
    if (fl & fpu.UF != 0) x87Exc(r, X87_UE);
    if (fl & fpu.OF != 0) x87Exc(r, X87_OE);
    const back: f80 = if (T == f32)
        @floatCast(@as(f32, @bitCast(@as(u32, @truncate(bits)))))
    else
        @floatCast(@as(f64, @bitCast(bits)));
    x87RoundC1(r, v, back);
    return bits;
}

fn x87LoadMem(s: St, ins: *const Insn) Error!f80 {
    return switch (ins.aux) {
        3 => switch (ins.opsz) {
            4 => @floatCast(@as(f32, @bitCast(@as(u32, @truncate(try common.readMem(s, eaOf(s, ins), 4, ins.pfx.seg)))))),
            8 => @floatCast(@as(f64, @bitCast(try common.readMem(s, eaOf(s, ins), 8, ins.pfx.seg)))),
            10 => blk: {
                const lo = try common.readMem(s, eaOf(s, ins), 8, ins.pfx.seg);
                const hi = try common.readMem(s, eaOf(s, ins) + 8, 2, ins.pfx.seg);
                break :blk @bitCast((@as(u80, @truncate(hi)) << 64) | lo);
            },
            else => unreachable,
        },
        4 => blk: {
            const x = try common.readMem(s, eaOf(s, ins), ins.opsz, ins.pfx.seg);
            const iv: i64 = if (ins.opsz == 2)
                @as(i16, @bitCast(@as(u16, @truncate(x))))
            else
                @as(i32, @bitCast(@as(u32, @truncate(x))));
            break :blk @floatFromInt(iv);
        },
        5 => blk: {
            const x = try common.readMem(s, eaOf(s, ins), ins.opsz, ins.pfx.seg);
            const iv: i64 = switch (ins.opsz) {
                2 => @as(i16, @bitCast(@as(u16, @truncate(x)))),
                4 => @as(i32, @bitCast(@as(u32, @truncate(x)))),
                8 => @bitCast(x),
                else => unreachable,
            };
            break :blk @floatFromInt(iv);
        },
        7 => blk: {
            const lo = try common.readMem(s, eaOf(s, ins), 8, ins.pfx.seg);
            const hi = try common.readMem(s, eaOf(s, ins) + 8, 2, ins.pfx.seg);
            break :blk @bitCast((@as(u80, @truncate(hi)) << 64) | lo);
        },
        else => unreachable,
    };
}

fn x87StoreMem(s: St, ins: *const Insn, v: f80) Error!void {
    switch (ins.aux) {
        3 => switch (ins.opsz) {
            4 => try common.writeMem(s, eaOf(s, ins), 4, ins.pfx.seg, @as(u32, @truncate(x87ToFloatBits(s.r, v, f32)))),
            8 => try common.writeMem(s, eaOf(s, ins), 8, ins.pfx.seg, x87ToFloatBits(s.r, v, f64)),
            10 => {
                const u: u80 = @bitCast(v);
                try common.writeMem(s, eaOf(s, ins), 8, ins.pfx.seg, @truncate(u));
                try common.writeMem(s, eaOf(s, ins) + 8, 2, ins.pfx.seg, @truncate(u >> 64));
                x87SetC1(s.r, false);
            },
            else => unreachable,
        },
        5 => {
            const iv = x87ToInt(s.r, v, ins.opsz * 8, false);
            try common.writeMem(s, eaOf(s, ins), ins.opsz, ins.pfx.seg, iv);
        },
        7 => {
            const u: u80 = @bitCast(v);
            try common.writeMem(s, eaOf(s, ins), 8, ins.pfx.seg, @truncate(u));
            try common.writeMem(s, eaOf(s, ins) + 8, 2, ins.pfx.seg, @truncate(u >> 64));
            x87SetC1(s.r, false);
        },
        else => unreachable,
    }
}

fn x87Cond(r: *Regs, cc: u8) bool {
    return switch (cc) {
        2 => r.eflags & state.CF != 0,
        3 => r.eflags & state.CF == 0,
        4 => r.eflags & state.ZF != 0,
        5 => r.eflags & state.ZF == 0,
        6 => r.eflags & (state.CF | state.ZF) != 0,
        7 => r.eflags & (state.CF | state.ZF) == 0,
        8 => r.eflags & state.PF != 0,
        9 => r.eflags & state.PF == 0,
        else => false,
    };
}

fn x87SetCC(r: *Regs, c0: bool, c1: bool, c2: bool, c3: bool) void {
    r.fsw = (r.fsw & ~@as(u16, (1 << 8) | (1 << 9) | (1 << 10) | (1 << 14))) |
        (if (c0) X87_C0 else 0) | (if (c1) X87_C1 else 0) |
        (if (c2) X87_C2 else 0) | (if (c3) X87_C3 else 0);
}

fn x87Compare(r: *Regs, a: f80, b: f80) void {
    if (x87IsNan(a) or x87IsNan(b)) {
        x87SetCC(r, true, false, true, true);
    } else if (a > b) {
        x87SetCC(r, false, false, false, false);
    } else if (a < b) {
        x87SetCC(r, true, false, false, false);
    } else {
        x87SetCC(r, false, false, false, true);
    }
}

fn x87CompareOp(r: *Regs, a: f80, b: f80, signaling: bool) void {
    if ((signaling and (x87IsNan(a) or x87IsNan(b))) or x87IsSnan(a) or x87IsSnan(b))
        x87Exc(r, X87_IE);
    if (!x87IsNan(a) and !x87IsNan(b) and (x87IsDenorm(a) or x87IsDenorm(b))) x87Exc(r, X87_DE);
    x87Compare(r, a, b);
}

fn x87CompareFlags(r: *Regs, a: f80, b: f80, signaling: bool) void {
    // FCOMI/FUCOMI only write EFLAGS; the x87 C0-C3 bits are not affected
    // (C1 is cleared).
    if ((signaling and (x87IsNan(a) or x87IsNan(b))) or x87IsSnan(a) or x87IsSnan(b))
        x87Exc(r, X87_IE);
    if (!x87IsNan(a) and !x87IsNan(b) and (x87IsDenorm(a) or x87IsDenorm(b))) x87Exc(r, X87_DE);
    x87SetC1(r, false);
    var f = r.eflags & ~(state.CF | state.PF | state.ZF | state.OF | state.SF | state.AF);
    if (x87IsNan(a) or x87IsNan(b)) {
        f |= state.CF | state.PF | state.ZF;
    } else if (a < b) {
        f |= state.CF;
    } else if (a == b) {
        f |= state.ZF;
    }
    r.eflags = f;
}

fn x87Exam(r: *Regs, v: f80) void {
    const u: u80 = @bitCast(v);
    const sign = (u >> 79) & 1 != 0;
    const e: u16 = @as(u16, @truncate(u >> 64)) & 0x7fff;
    const sig: u64 = @truncate(u);
    const frac = sig & 0x7fff_ffff_ffff_ffff;
    var c0 = false;
    var c2 = false;
    var c3 = false;
    if (e == 0x7fff) {
        if (frac == 0) {
            c0 = true; // infinity
            c2 = true;
        } else {
            c0 = true; // NaN
        }
    } else if (e == 0) {
        if (frac == 0) {
            c3 = true; // zero
        } else {
            c3 = true; // denormal
            c2 = true;
        }
    } else {
        c2 = true; // normal
    }
    x87SetCC(r, c0, sign, c2, c3);
}

fn x87Init(r: *Regs) void {
    r.fcw = 0x037f;
    r.fsw = 0;
    r.ftw = 0xffff;
    r.fop = 0;
    r.fip = 0;
    r.fdp = 0;
}

fn x87WriteEnv(s: St, ins: *const Insn) Error!void {
    const r = s.r;
    const ea = eaOf(s, ins);
    var i: u64 = 0;
    while (i < ins.opsz) : (i += 1) try common.writeMem(s, ea + i, 1, ins.pfx.seg, 0);
    try common.writeMem(s, ea, 2, ins.pfx.seg, r.fcw);
    try common.writeMem(s, ea + 4, 2, ins.pfx.seg, r.fsw);
    try common.writeMem(s, ea + 8, 2, ins.pfx.seg, r.ftw);
    try common.writeMem(s, ea + 2, 2, ins.pfx.seg, 0xffff);
    try common.writeMem(s, ea + 6, 2, ins.pfx.seg, 0xffff);
    try common.writeMem(s, ea + 10, 2, ins.pfx.seg, 0xffff);
    if (ins.opsz == 28) {
        try common.writeMem(s, ea + 12, 4, ins.pfx.seg, @truncate(r.fip));
        try common.writeMem(s, ea + 16, 2, ins.pfx.seg, 0);
        try common.writeMem(s, ea + 18, 2, ins.pfx.seg, r.fop);
        try common.writeMem(s, ea + 20, 4, ins.pfx.seg, @truncate(r.fdp));
        try common.writeMem(s, ea + 24, 2, ins.pfx.seg, 0);
        try common.writeMem(s, ea + 26, 2, ins.pfx.seg, 0xffff);
    } else {
        try common.writeMem(s, ea + 6, 2, ins.pfx.seg, @truncate(r.fip));
        try common.writeMem(s, ea + 8, 2, ins.pfx.seg, 0);
        try common.writeMem(s, ea + 10, 2, ins.pfx.seg, r.fop);
        try common.writeMem(s, ea + 12, 2, ins.pfx.seg, @truncate(r.fdp));
    }
}

fn x87ReadEnv(s: St, ins: *const Insn) Error!void {
    const r = s.r;
    const ea = eaOf(s, ins);
    r.fcw = @truncate(try common.readMem(s, ea, 2, ins.pfx.seg));
    r.fsw = @truncate(try common.readMem(s, ea + 4, 2, ins.pfx.seg));
    r.ftw = @truncate(try common.readMem(s, ea + 8, 2, ins.pfx.seg));
    if (ins.opsz == 28) {
        r.fip = try common.readMem(s, ea + 12, 4, ins.pfx.seg);
        r.fop = @truncate(try common.readMem(s, ea + 18, 2, ins.pfx.seg));
        r.fdp = try common.readMem(s, ea + 20, 4, ins.pfx.seg);
    } else {
        r.fip = try common.readMem(s, ea + 6, 2, ins.pfx.seg);
        r.fop = @truncate(try common.readMem(s, ea + 10, 2, ins.pfx.seg));
        r.fdp = try common.readMem(s, ea + 12, 2, ins.pfx.seg);
    }
}

fn x87Log2(x: f80) f80 {
    if (x87IsNan(x)) return x;
    if (x == 0) return -std.math.inf(f80);
    if (x < 0) return std.math.nan(f80);
    if (std.math.isInf(x)) return std.math.inf(f80);
    const u: u80 = @bitCast(x);
    var e: i32 = @as(i32, @as(u16, @truncate(u >> 64)) & 0x7fff) - 16383;
    var sig: u64 = @truncate(u);
    if (sig == 0) return -std.math.inf(f80);
    if (sig & (@as(u64, 1) << 63) == 0) {
        const sh: u6 = @intCast(@clz(sig));
        sig <<= sh;
        e -= @as(i32, sh);
    }
    const m: f80 = @bitCast(@as(u80, sig) | (@as(u80, 16383) << 64));
    const t = (m - 1) / (m + 1);
    const t2 = t * t;
    var sum: f80 = 0;
    var tp: f80 = t;
    var k: u32 = 1;
    while (k < 100) : (k += 2) {
        sum += tp / @as(f80, @floatFromInt(k));
        tp *= t2;
    }
    return @as(f80, @floatFromInt(e)) + (2 * sum) / x87_ln2;
}

fn x87Exp2(x: f80) f80 {
    if (x87IsNan(x)) return x;
    if (x >= 16384) return std.math.inf(f80);
    if (x <= -16450) return 0;
    const n = @floor(x);
    const f = x - n;
    const y = f * x87_ln2;
    var term: f80 = 1;
    var sum: f80 = 1;
    var k: u32 = 1;
    while (k < 44) : (k += 1) {
        term *= y / @as(f80, @floatFromInt(k));
        sum += term;
    }
    return std.math.scalbn(sum, @intFromFloat(n));
}

const X87SinCos = struct { sin: f80, cos: f80 };

fn x87SinCos(x: f80) X87SinCos {
    const k = @round(x / x87_pi_2);
    const r = x - k * x87_pi_2;
    var s: f80 = r;
    var term: f80 = r;
    var kk: u32 = 1;
    while (kk < 40) : (kk += 1) {
        term *= -(r * r) / @as(f80, @floatFromInt((2 * kk) * (2 * kk + 1)));
        s += term;
    }
    var c: f80 = 1;
    term = 1;
    kk = 1;
    while (kk < 40) : (kk += 1) {
        term *= -(r * r) / @as(f80, @floatFromInt((2 * kk - 1) * (2 * kk)));
        c += term;
    }
    const q: i32 = @intFromFloat(@mod(k, 4));
    return switch (@mod(q, 4)) {
        0 => .{ .sin = s, .cos = c },
        1 => .{ .sin = c, .cos = -s },
        2 => .{ .sin = -s, .cos = -c },
        else => .{ .sin = -c, .cos = s },
    };
}

fn x87Atan2(y: f80, x: f80) f80 {
    if (x87IsNan(y) or x87IsNan(x)) return x87Quiet(if (x87IsNan(y)) y else x);
    if (std.math.isInf(y) and std.math.isInf(x)) {
        if (x > 0) return if (y > 0) x87_pi / 4 else -x87_pi / 4;
        return if (y > 0) 3 * x87_pi / 4 else -3 * x87_pi / 4;
    }
    if (std.math.isInf(y)) return if (y > 0) x87_pi_2 else -x87_pi_2;
    if (std.math.isInf(x)) {
        if (x > 0) return std.math.copysign(@as(f80, 0), y);
        return if (y < 0) -x87_pi else x87_pi;
    }
    if (x > 0) return std.math.atan(y / x);
    if (x < 0) return std.math.atan(y / x) + (if (y < 0) -x87_pi else x87_pi);
    if (y > 0) return x87_pi_2;
    if (y < 0) return -x87_pi_2;
    return y;
}

fn x87BcdToF80(s: St, ins: *const Insn) Error!f80 {
    const ea = eaOf(s, ins);
    var v: u64 = 0;
    var mul: u64 = 1;
    for (0..9) |bi| {
        const b = try common.readMem(s, ea + bi, 1, ins.pfx.seg);
        v +%= (@as(u64, b & 0xf)) *% mul;
        mul *%= 10;
        v +%= (@as(u64, b >> 4)) *% mul;
        mul *%= 10;
    }
    const sign = try common.readMem(s, ea + 9, 1, ins.pfx.seg);
    const f: f80 = @floatFromInt(v);
    return if (sign & 0x80 != 0) -f else f;
}

fn x87F80ToBcd(s: St, ins: *const Insn) Error!void {
    const r = s.r;
    const v = x87GetSrc(s, 0);
    const ea = eaOf(s, ins);
    var out: [10]u8 = @splat(0);
    if (std.math.isNan(v) or std.math.isInf(v)) {
        x87Exc(r, X87_IE);
        out = .{ 0, 0, 0, 0, 0, 0, 0, 0xc0, 0xff, 0xff }; // indefinite (QNaN pattern)
    } else {
        const rv = x87RoundMode(r, v);
        if (@abs(rv) >= 1e18) {
            x87Exc(r, X87_IE);
            out = .{ 0, 0, 0, 0, 0, 0, 0, 0xc0, 0xff, 0xff };
        } else {
            var iv: u64 = @intFromFloat(@abs(rv));
            for (0..9) |bi| {
                const lo: u8 = @intCast(iv % 10);
                iv /= 10;
                const hi: u8 = @intCast(iv % 10);
                iv /= 10;
                out[bi] = lo | (hi << 4);
            }
            if (x87Sign(v)) out[9] = 0x80;
            if (rv != v) {
                x87RoundC1(r, v, rv);
                x87Exc(r, X87_PE);
            }
        }
    }
    for (0..10) |i| try common.writeMem(s, ea + i, 1, ins.pfx.seg, out[i]);
    x87Pop(s.r);
}

fn x87Fprem(s: St, ieee: bool) void {
    const r = s.r;
    const a = x87GetSrc(s, 0);
    const b = x87GetSrc(s, 1);
    if (x87IsNan(a) or x87IsNan(b)) {
        if (x87IsSnan(a) or x87IsSnan(b)) x87Exc(r, X87_IE);
        x87Set(r, 0, x87Indefinite());
        return;
    }
    if (b == 0 or std.math.isInf(a) or std.math.isInf(b)) {
        x87Set(r, 0, x87Invalid(r));
        return;
    }
    if (if (ieee) @abs(a) < @abs(b) / 2 else @abs(a) < @abs(b)) {
        x87SetCC(r, false, false, false, false);
        x87Set(r, 0, a);
        return;
    }
    const q = if (ieee) x87RoundEven(a / b) else @trunc(a / b);
    if (@abs(q) >= 0x1p63) {
        // Incomplete reduction: C2=1, leave the dividend unchanged.
        x87SetCC(r, false, false, true, false);
        return;
    }
    const qf: f80 = q;
    const res = a - qf * b;
    const qi: i64 = @intFromFloat(q);
    const aq: u64 = @bitCast(if (qi < 0) -qi else qi);
    x87SetCC(r, (aq & 4) != 0, (aq & 1) != 0, false, (aq & 2) != 0);
    x87Set(r, 0, res);
}

fn x87Fxtract(s: St) void {
    const r = s.r;
    const v = x87GetSrc(s, 0);
    if (x87IsNan(v) or std.math.isInf(v)) {
        x87Push(s, v);
        x87Set(r, 1, v);
        return;
    }
    if (v == 0) {
        x87Exc(r, X87_ZE);
        x87Push(s, v);
        x87Set(r, 1, -std.math.inf(f80));
        return;
    }
    const u: u80 = @bitCast(v);
    var e: i32 = @as(i32, @as(u16, @truncate(u >> 64)) & 0x7fff) - 16383;
    var sig: u64 = @as(u64, @truncate(u));
    if (sig & (@as(u64, 1) << 63) == 0) {
        const sh: u6 = @intCast(@clz(sig));
        sig <<= sh;
        e -= @as(i32, sh);
    }
    const frac_bits = u & (@as(u80, 1) << 79);
    const mant: f80 = @bitCast(frac_bits | @as(u80, 16383) << 64 | @as(u80, sig));
    x87Push(s, mant);
    x87Set(r, 1, @floatFromInt(e));
}

fn fpuOp(s: St, ins: *const Insn) Error!Exit {
    const r = s.r;
    // Instruction/data pointers for FNSTENV/FSAVE (best effort: the exact
    // values are addresses, so tests do not compare them across hosts).
    r.fip = (s.r.rip -% ins.len) & 0xffff_ffff;
    r.fop = @truncate(ins.raw & 0x7ff);
    r.fdp = if (ins.mem) eaOf(s, ins) & 0xffff_ffff else 0;
    switch (ins.fpu) {
        .fld => {
            const v = if (ins.mem) try x87LoadMem(s, ins) else x87GetSrc(s, @intCast(ins.rm & 7));
            x87Push(s, v);
        },
        .fst => {
            const v = x87GetSrc(s, 0);
            if (ins.mem) try x87StoreMem(s, ins, v) else x87Set(r, @intCast(ins.rm & 7), v);
        },
        .fstp => {
            const v = x87GetSrc(s, 0);
            if (ins.mem) try x87StoreMem(s, ins, v) else x87Set(r, @intCast(ins.rm & 7), v);
            x87Pop(r);
        },
        .fild => {
            const v = try x87LoadMem(s, ins);
            x87Push(s, v);
        },
        .fist, .fistp, .fisttp => {
            if (!ins.mem) return common.ill(s, ins.raw);
            const v = x87GetSrc(s, 0);
            const iv = x87ToInt(r, v, ins.opsz * 8, ins.fpu == .fisttp);
            try common.writeMem(s, eaOf(s, ins), ins.opsz, ins.pfx.seg, iv);
            if (ins.fpu != .fist) x87Pop(r);
        },
        .fadd, .fsub, .fsubr, .fmul, .fdiv, .fdivr => {
            const other = if (ins.mem) try x87LoadMem(s, ins) else x87GetSrc(s, @intCast(ins.rm & 7));
            const a = x87GetSrc(s, 0);
            if (ins.aux == 1) {
                const dst: u3 = @intCast(ins.rm & 7);
                const b = x87GetSrc(s, dst);
                const z = switch (ins.fpu) {
                    .fadd => x87Bin(r, b, a, .add),
                    .fsub => x87Bin(r, b, a, .sub),
                    .fsubr => x87Bin(r, a, b, .sub),
                    .fmul => x87Bin(r, b, a, .mul),
                    .fdiv => x87Bin(r, b, a, .div),
                    .fdivr => x87Bin(r, a, b, .div),
                    else => unreachable,
                };
                x87Set(r, dst, z);
            } else {
                const z = switch (ins.fpu) {
                    .fadd => x87Bin(r, a, other, .add),
                    .fsub => x87Bin(r, a, other, .sub),
                    .fsubr => x87Bin(r, other, a, .sub),
                    .fmul => x87Bin(r, a, other, .mul),
                    .fdiv => x87Bin(r, a, other, .div),
                    .fdivr => x87Bin(r, other, a, .div),
                    else => unreachable,
                };
                x87Set(r, 0, z);
            }
        },
        .fiadd, .fisub, .fisubr, .fimul, .fidiv, .fidivr => {
            if (!ins.mem) return common.ill(s, ins.raw);
            const other = try x87LoadMem(s, ins);
            const a = x87GetSrc(s, 0);
            const z = switch (ins.fpu) {
                .fiadd => x87Bin(r, a, other, .add),
                .fisub => x87Bin(r, a, other, .sub),
                .fisubr => x87Bin(r, other, a, .sub),
                .fimul => x87Bin(r, a, other, .mul),
                .fidiv => x87Bin(r, a, other, .div),
                .fidivr => x87Bin(r, other, a, .div),
                else => unreachable,
            };
            x87Set(r, 0, z);
        },
        .faddp, .fmulp, .fsubp, .fsubrp, .fdivp, .fdivrp => {
            const dst: u3 = @intCast(ins.rm & 7);
            const b = x87GetSrc(s, dst);
            const a = x87GetSrc(s, 0);
            const z = switch (ins.fpu) {
                .faddp => x87Bin(r, b, a, .add),
                .fmulp => x87Bin(r, b, a, .mul),
                .fsubp => x87Bin(r, b, a, .sub),
                .fsubrp => x87Bin(r, a, b, .sub),
                .fdivp => x87Bin(r, b, a, .div),
                .fdivrp => x87Bin(r, a, b, .div),
                else => unreachable,
            };
            x87Set(r, dst, z);
            x87Pop(r);
        },
        .fcmov => {
            if (x87Cond(r, ins.cc)) x87Set(r, 0, x87GetSrc(s, @intCast(ins.rm & 7)));
        },
        .fcom, .fcomp, .fucom, .fucomp => {
            const other = if (ins.mem) try x87LoadMem(s, ins) else x87GetSrc(s, @intCast(ins.rm & 7));
            const a = x87GetSrc(s, 0);
            x87CompareOp(r, a, other, ins.fpu == .fcom or ins.fpu == .fcomp);
            if (ins.fpu == .fcomp or ins.fpu == .fucomp) x87Pop(r);
        },
        .fcompp, .fucompp => {
            const a = x87GetSrc(s, 0);
            const b = x87GetSrc(s, 1);
            x87CompareOp(r, a, b, ins.fpu == .fcompp);
            x87Pop(r);
            x87Pop(r);
        },
        .fucomi, .fcomi, .fucomip, .fcomip => {
            const other = if (ins.mem) try x87LoadMem(s, ins) else x87GetSrc(s, @intCast(ins.rm & 7));
            const a = x87GetSrc(s, 0);
            x87CompareFlags(r, a, other, ins.fpu == .fcomi or ins.fpu == .fcomip);
            if (ins.fpu == .fucomip or ins.fpu == .fcomip) x87Pop(r);
        },
        .ftst => x87CompareOp(r, x87GetSrc(s, 0), 0, true),
        .fxam => {
            if ((r.ftw >> @intCast(@as(u32, x87Phys(r, 0)) * 2)) & 3 == 3)
                x87SetCC(r, false, false, false, true)
            else
                x87Exam(r, x87Get(r, 0));
        },
        .fldcw => {
            if (!ins.mem) return common.ill(s, ins.raw);
            r.fcw = @truncate(try common.readMem(s, eaOf(s, ins), 2, ins.pfx.seg));
            x87UpdateES(r);
        },
        .fnstcw => {
            if (!ins.mem) return common.ill(s, ins.raw);
            try common.writeMem(s, eaOf(s, ins), 2, ins.pfx.seg, r.fcw);
        },
        .fnstsw => {
            if (ins.mem) {
                try common.writeMem(s, eaOf(s, ins), 2, ins.pfx.seg, r.fsw);
            } else {
                common.regWrite(r, 0, 2, ins.pfx.rex != 0, r.fsw);
            }
        },
        .fninit => x87Init(r),
        .fnclex => x87ClearExc(r),
        .fchs, .fabs => {
            var u: u80 = @bitCast(x87GetSrc(s, 0));
            if (ins.fpu == .fchs) u ^= @as(u80, 1) << 79 else u &= ~(@as(u80, 1) << 79);
            x87SetPhy(r, x87Phys(r, 0), @bitCast(u));
        },
        .fsqrt => {
            const v = x87GetSrc(s, 0);
            var res: f80 = undefined;
            if (x87IsNan(v)) {
                if (x87IsSnan(v)) x87Exc(r, X87_IE);
                res = x87Quiet(v);
            } else if (v < 0) {
                res = x87Invalid(r);
            } else {
                if (x87IsDenorm(v)) x87Exc(r, X87_DE);
                res = @sqrt(v);
                x87SetC1(r, false);
                if (x87SqrtInexact(v)) x87Exc(r, X87_PE);
            }
            x87Set(r, 0, res);
        },
        .frndint => {
            const v = x87GetSrc(s, 0);
            if (x87IsDenorm(v)) x87Exc(r, X87_DE);
            const res = x87RoundMode(r, v);
            if (!std.math.isNan(v) and !std.math.isInf(v)) {
                x87SetC1(r, @abs(res) > @abs(v));
                if (res != v) x87Exc(r, X87_PE);
            }
            x87Set(r, 0, res);
        },
        .fscale => {
            const v = x87GetSrc(s, 0);
            const e = x87GetSrc(s, 1);
            var n: i32 = 0;
            if (!std.math.isNan(e) and !std.math.isInf(e)) {
                const t = @trunc(e);
                if (t > 32767) n = 32767 else if (t < -32768) n = -32768 else n = @intFromFloat(t);
            }
            const res = std.math.scalbn(v, n);
            if (std.math.isInf(res) and !std.math.isInf(v)) {
                x87Exc(r, X87_OE | X87_PE);
                x87SetC1(r, true);
            } else if (x87IsDenorm(res)) {
                x87Exc(r, X87_UE | X87_PE);
                x87SetC1(r, true);
            }
            x87Set(r, 0, res);
        },
        .fxch => {
            const i: u3 = @intCast(ins.rm & 7);
            const a = x87GetSrc(s, 0);
            const b = x87GetSrc(s, i);
            x87Set(r, 0, b);
            x87Set(r, i, a);
        },
        .ffree => x87SetTag(r, x87Phys(r, @intCast(ins.rm & 7)), 3),
        .fnop => {},
        .fdecstp => x87SetTop(r, (x87Top(r) -% 1) & 7),
        .fincstp => x87SetTop(r, (x87Top(r) +% 1) & 7),
        .fld1 => x87Push(s, 1),
        .fldz => x87Push(s, 0),
        .fldpi => x87Push(s, x87_pi),
        .fldl2e => x87Push(s, @as(f80, 1.442695040888963407359924681001892137)),
        .fldl2t => x87Push(s, @as(f80, 3.321928094887362347870319429489390176)),
        .fldln2 => x87Push(s, x87_ln2),
        .fldlg2 => x87Push(s, @as(f80, 0.301029995663981195213738894724493027)),
        .fprem => x87Fprem(s, false),
        .fprem1 => x87Fprem(s, true),
        .fxtract => x87Fxtract(s),
        .fbld => {
            if (!ins.mem) return common.ill(s, ins.raw);
            x87Push(s, try x87BcdToF80(s, ins));
        },
        .fbstp => {
            if (!ins.mem) return common.ill(s, ins.raw);
            try x87F80ToBcd(s, ins);
        },
        .fldenv => {
            if (!ins.mem) return common.ill(s, ins.raw);
            try x87ReadEnv(s, ins);
        },
        .fnstenv => {
            if (!ins.mem) return common.ill(s, ins.raw);
            try x87WriteEnv(s, ins);
        },
        .fsave => {
            if (!ins.mem) return common.ill(s, ins.raw);
            try x87WriteEnv(s, ins);
            const base = eaOf(s, ins) + ins.opsz;
            for (0..8) |i| {
                const u: u80 = @bitCast(x87Get(r, @intCast(i)));
                try common.writeMem(s, base + i * 10, 8, ins.pfx.seg, @truncate(u));
                try common.writeMem(s, base + i * 10 + 8, 2, ins.pfx.seg, @truncate(u >> 64));
            }
            x87Init(r);
        },
        .frstor => {
            if (!ins.mem) return common.ill(s, ins.raw);
            try x87ReadEnv(s, ins);
            const base = eaOf(s, ins) + ins.opsz;
            const top = x87Top(r);
            for (0..8) |i| {
                const phys = (top +% @as(u3, @intCast(i))) & 7;
                r.x87[phys][0] = try common.readMem(s, base + i * 10, 8, ins.pfx.seg);
                r.x87[phys][1] = (try common.readMem(s, base + i * 10 + 8, 2, ins.pfx.seg)) & 0xffff;
            }
            r.ftw = @truncate(try common.readMem(s, eaOf(s, ins) + 8, 2, ins.pfx.seg));
        },
        .f2xm1 => {
            const v = x87GetSrc(s, 0);
            if (x87IsNan(v)) {
                if (x87IsSnan(v)) x87Exc(r, X87_IE);
                x87Set(r, 0, x87Quiet(v));
            } else if (std.math.isInf(v)) {
                x87Set(r, 0, x87Invalid(r));
            } else {
                const res = x87Exp2(v) - 1;
                if (res != 0 and @abs(v) <= 1 and x87Exp2(v) != 1) x87Exc(r, X87_PE);
                x87Set(r, 0, res);
            }
        },
        .fyl2x, .fyl2xp1 => {
            const y = x87GetSrc(s, 1);
            const x = x87GetSrc(s, 0);
            const arg = if (ins.fpu == .fyl2xp1) 1 + x else x;
            var res: f80 = undefined;
            if (x87IsNan(y) or x87IsNan(arg)) {
                if (x87IsSnan(y) or x87IsSnan(arg)) x87Exc(r, X87_IE);
                res = x87Quiet(if (x87IsNan(y)) y else arg);
            } else if (arg < 0) {
                res = x87Invalid(r);
            } else if (arg == 0) {
                res = if (y == 0) x87Invalid(r) else if (x87Sign(y)) std.math.inf(f80) else -std.math.inf(f80);
            } else {
                res = y * x87Log2(arg);
                x87Exc(r, X87_PE);
            }
            x87Set(r, 1, res);
            x87Pop(r);
        },
        .fsin, .fcos, .fsincos => {
            const v = x87GetSrc(s, 0);
            if (std.math.isInf(v)) {
                x87Set(r, 0, x87Invalid(r));
                return .next;
            }
            if (x87IsNan(v)) {
                if (x87IsSnan(v)) x87Exc(r, X87_IE);
                x87Set(r, 0, x87Quiet(v));
                return .next;
            }
            const sc = x87SinCos(v);
            x87Exc(r, X87_PE);
            if (ins.fpu == .fsin) {
                x87Set(r, 0, sc.sin);
                x87SetC1(r, v != 0);
            } else if (ins.fpu == .fcos) {
                x87Set(r, 0, sc.cos);
                x87SetC1(r, v != 0);
            } else {
                x87Push(s, sc.cos);
                x87Set(r, 1, sc.sin);
                x87SetC1(r, false);
            }
        },
        .fptan => {
            const v = x87GetSrc(s, 0);
            if (std.math.isInf(v)) {
                x87Set(r, 0, x87Invalid(r));
                return .next;
            }
            if (x87IsNan(v)) {
                if (x87IsSnan(v)) x87Exc(r, X87_IE);
                x87Set(r, 0, x87Quiet(v));
                return .next;
            }
            const sc = x87SinCos(v);
            const t = sc.sin / sc.cos;
            x87Exc(r, X87_PE);
            x87Push(s, 1);
            x87Set(r, 1, t);
            x87SetC1(r, false);
        },
        .fpatan => {
            const y = x87GetSrc(s, 1);
            const x = x87GetSrc(s, 0);
            if (x87IsNan(y) or x87IsNan(x) or std.math.isInf(y) or std.math.isInf(x)) {
                if (x87IsSnan(y) or x87IsSnan(x)) x87Exc(r, X87_IE);
            }
            const res = x87Atan2(y, x);
            x87Set(r, 1, res);
            x87Pop(r);
            x87SetC1(r, true);
            x87Exc(r, X87_PE);
        },
    }
    return .next;
}
