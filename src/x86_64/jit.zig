// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! A narrow, experimental wasm64 JIT for the x86-64 decoded-block tier
//! (`runDecoded` in run.zig). Off by default: `-Dx86-64-jit` (wasm64 only,
//! needs the `unkernel.kw_host_jit_{caps,compile,free}` host imports and an
//! exported function table).
//!
//! This is deliberately not the ISA-neutral core (src/emu/jitcore.zig):
//! that core is built around kwemu's 16-byte op slots and its tenured op
//! ring, while an x86-64 `decode.Insn` is far larger and the x86-64 tier has
//! its own `bcache` (`BEntry`). A full port would either grow the op arena
//! past the 9 MiB kw_cpu budget or rewrite the decoded tier; the prototype
//! instead compiles a straight-line prefix of a cached `BEntry` directly,
//! with a small self-contained emitter. See `.agents/x86_64-jit.md`.
//!
//! Supported subset: mov (register/immediate, 32/64-bit), add/sub/cmp
//! (register/register and register/immediate, 32/64-bit), jmp/jcc (direct),
//! ret, and 64-bit load/store with a base register or RIP-relative address.
//! Everything else ends the compiled prefix and is handed back to the
//! interpreter before it, so the tier is always exact.
//!
//! Generated function: f(x, cpu, irqp, jl) -> i64, x = &struct kw_regs,
//! irqp = *irq_pending (or a zero word), jl = the remaining budget in
//! instructions. It returns (retired << 8) | kind:
//!   0  the compiled prefix finished (pc in x[rip]); retired instructions
//!   1  handed back before an op (pc in x[rip] = that op, retired before it)
//!   2  stopped at the block start (interrupt or budget; pc in x[rip])
//! Registers and RFLAGS are written back at every exit.

const std = @import("std");
const builtin = @import("builtin");
const options = @import("kwemu_options");
const kwemu = @import("../emu/kwemu.zig");
const jc = @import("../emu/jitcore.zig");
const decode = @import("decode.zig");
const state = @import("state.zig");
const Cpu = kwemu.Cpu;
const Regs = state.Regs;
const Insn = decode.Insn;
const W = jc.W;

pub const enabled = options.x86_64_jit and builtin.cpu.arch == .wasm64;

pub const kind_done: u64 = 0;
pub const kind_handback: u64 = 1;
pub const kind_stop: u64 = 2;

const buf_size = 32 * 1024;
const npool = 64;
const reg_rip = @offsetOf(Regs, "rip");
const reg_eflags = @offsetOf(Regs, "eflags");
const tlb_r_off = jc.priv_off + @offsetOf(@FieldType(Cpu, "priv"), "tlb_r");
const tlb_w_off = jc.priv_off + @offsetOf(@FieldType(Cpu, "priv"), "tlb_w");
const dtlb_mask: u64 = (@typeInfo(@FieldType(@FieldType(Cpu, "priv"), "tlb_r")).array.len - 1) << 4;
/// Write-TLB tag flag: the page holds decoded code (kwemu.zig `code_flag`).
const code_flag: u64 = 1 << 63;

const JitFn = *const fn (x: u64, cpu: u64, irqp: u64, jl: u64) callconv(.c) u64;

/// Per-block JIT metadata, embedded in run.zig's `BEntry` as `jx`. Kept
/// here so that this file does not import the block cache (run.zig imports
/// this file).
pub const Meta = extern struct {
    /// Pool entry + 1, 0 = not compiled.
    slot: u32 = 0,
    /// Translated prefix length (instructions).
    len: u8 = 0,
    _pad: u8 = 0,
    /// Compile countdown; 0 = never compile again.
    warm: u16 = 0,
};

// Locals of the generated function.
const l_x = 0;
const l_cpu = 1;
const l_irq = 2;
const l_jl = 3;
const l_npc = 4;
const l_ret = 5;
const l_kind = 6;
const l_va = 7;
const l_e = 8;
const l_flags = 9;
const l_a = 10;
const l_b = 11;
const l_res = 12;
const l_t0 = 13;
const l_t1 = 14;
const l_idx = 32; // i32
const n_i64_locals = 28; // locals 4..31

extern "unkernel" fn kw_host_jit_caps() u32;
extern "unkernel" fn kw_host_jit_compile(ptr: [*]const u8, len: usize, slot: u32, flags: u32) i32;
extern "unkernel" fn kw_host_jit_free(slot: u32) void;

// ---- host state ------------------------------------------------------------------

var caps: u32 = 0;
var available: bool = false;
var threshold: u16 = 64;
var buf: [buf_size]u8 = undefined;
var owner: [npool]usize = @splat(0);
var hand: usize = 0;
/// One-shot interpreter step after a hand-back at the block start.
var skip_pc: u64 = 0;
var skip_once: bool = false;
var zero_irq: u32 = 0;

/// The stubs must stay distinct functions: the module's table slot is
/// `@intFromPtr(pool[i])`, and identical bodies may be folded into one
/// function by the backend (which would make every slot the same).
var stub_marker: u32 = 0;
var slots_ok: bool = true;

fn Stub(comptime id: u32) type {
    return struct {
        fn f(x: u64, cpu: u64, irqp: u64, jl: u64) callconv(.c) u64 {
            _ = .{ x, cpu, irqp, jl };
            const p: *volatile u32 = &stub_marker;
            p.* = id;
            return kind_stop; // never installed while entered
        }
    };
}

const pool: [npool]JitFn = blk: {
    @setEvalBranchQuota(20 * npool);
    var p: [npool]JitFn = undefined;
    for (0..npool) |i| p[i] = &Stub(i).f;
    break :blk p;
};

inline fn tableSlot(i: usize) u32 {
    return @intCast(@intFromPtr(pool[i]));
}

pub fn init() void {
    if (!enabled) return;
    caps = kw_host_jit_caps();
    // bit 0 available, bit 1 memory32 (not supported by this emitter),
    // bit 2 eager (compile on the first entry).
    available = caps & 1 != 0 and caps & 2 == 0;
    threshold = if (caps & 4 != 0) 1 else 64;
    for (0..npool) |i| {
        for (i + 1..npool) |j| {
            if (tableSlot(i) == tableSlot(j)) slots_ok = false;
        }
    }
    if (!slots_ok) available = false;
}

pub fn warmStart() u16 {
    return if (enabled and available) threshold else 0;
}

/// Give every module of this CPU back to the host (cache reset).
pub fn releaseAll() void {
    if (!enabled) return;
    for (0..npool) |i| {
        if (owner[i] == 0) continue;
        const m: *Meta = @ptrFromInt(owner[i]);
        m.slot = 0;
        owner[i] = 0;
        kw_host_jit_free(tableSlot(i));
    }
    skip_once = false;
}

fn freeSlot(i: usize) void {
    if (owner[i] != 0) {
        const m: *Meta = @ptrFromInt(owner[i]);
        m.slot = 0;
        owner[i] = 0;
        kw_host_jit_free(tableSlot(i));
    }
}

fn allocSlot(m: *Meta) usize {
    for (0..npool) |_| {
        const i = hand;
        hand = (hand + 1) % npool;
        if (owner[i] == 0) {
            owner[i] = @intFromPtr(m);
            return i;
        }
    }
    // One module per block is enough for the prototype: reuse the next slot
    // in the clock order.
    const i = hand;
    hand = (hand + 1) % npool;
    freeSlot(i);
    owner[i] = @intFromPtr(m);
    return i;
}

/// Drop the module of a block that is about to be overwritten.
pub fn drop(m: *Meta) void {
    if (!enabled) return;
    if (m.slot == 0) return;
    const i = m.slot - 1;
    if (i < npool and owner[i] == @intFromPtr(m)) {
        owner[i] = 0;
        kw_host_jit_free(tableSlot(i));
    }
    m.slot = 0;
}

// ---- integration with run.zig ----------------------------------------------------

/// Try to run `e`'s compiled code. Null: not compiled yet (or just
/// compiled), run the interpreter. Otherwise (retired << 8) | kind, with the
/// registers and pc already written back.
pub fn maybeEnter(cpu: *Cpu, regs: *Regs, e: anytype, left: u64) ?u64 {
    if (!enabled or !available) return null;
    const m = &e.jx;
    if (m.slot == 0) {
        if (m.warm == 0) return null;
        if (m.warm > 1) {
            m.warm -= 1;
            return null;
        }
        if (!compile(e, m, cpu)) return null;
    }
    const u: u64 = m.len;
    if (left < u) return null;
    if (skip_once) {
        skip_once = false;
        if (e.pc == skip_pc) return null;
    }
    const slot = m.slot - 1;
    const irqp: u64 = if (cpu.irq_pending) |p| @intFromPtr(p) else @intFromPtr(&zero_irq);
    return pool[slot](@intFromPtr(regs), @intFromPtr(cpu), irqp, left);
}

pub fn handback(pc: u64) void {
    skip_pc = pc;
    skip_once = true;
}

// ---- wasm emitter ----------------------------------------------------------------

const Emit = struct {
    pos: usize = 0,
    ok: bool = true,
    nest: u32 = 0,
    loop_nest: u32 = 0,
    exit_nest: u32 = 0,
    block_nest: [32]u32 = @splat(0),

    fn op(e: *Emit, b: u8) void {
        if (e.pos < buf_size) {
            buf[e.pos] = b;
            e.pos += 1;
        } else e.ok = false;
    }
    fn ops(e: *Emit, bs: []const u8) void {
        for (bs) |b| e.op(b);
    }
    fn uleb(e: *Emit, v0: u64) void {
        var v = v0;
        while (true) {
            const b: u8 = @truncate(v & 0x7f);
            v >>= 7;
            if (v == 0) return e.op(b);
            e.op(b | 0x80);
        }
    }
    fn sleb(e: *Emit, v0: i64) void {
        var v = v0;
        while (true) {
            const b: u8 = @truncate(@as(u64, @bitCast(v)) & 0x7f);
            v >>= 7;
            if ((v == 0 and b & 0x40 == 0) or (v == -1 and b & 0x40 != 0)) return e.op(b);
            e.op(b | 0x80);
        }
    }
    fn reserve(e: *Emit) usize {
        const at = e.pos;
        e.ops(&.{ 0x80, 0x80, 0x80, 0x80, 0x00 });
        return at;
    }
    fn patch(e: *Emit, at: usize) void {
        if (!e.ok) return;
        var v: u32 = @intCast(e.pos - at - 5);
        for (0..5) |i| {
            buf[at + i] = @as(u8, @truncate(v & 0x7f)) | (if (i < 4) @as(u8, 0x80) else 0);
            v >>= 7;
        }
    }
    fn k64(e: *Emit, v: u64) void {
        e.op(W.i64_const);
        e.sleb(@bitCast(v));
    }
    fn k32(e: *Emit, v: i32) void {
        e.op(W.i32_const);
        e.sleb(v);
    }
    fn get(e: *Emit, l: u32) void {
        e.op(W.local_get);
        e.uleb(l);
    }
    fn set(e: *Emit, l: u32) void {
        e.op(W.local_set);
        e.uleb(l);
    }
    fn tee(e: *Emit, l: u32) void {
        e.op(W.local_tee);
        e.uleb(l);
    }
    fn mem(e: *Emit, opc: u8, alignment: u8, off: u64) void {
        e.op(opc);
        e.uleb(alignment);
        e.uleb(off);
    }
    fn open(e: *Emit, kind: u8, bt: u8) void {
        e.op(kind);
        e.op(bt);
        e.nest += 1;
    }
    fn close(e: *Emit) void {
        e.op(W.end);
        e.nest -= 1;
    }
    /// Branch to the label opened at nesting level `label`.
    fn brTo(e: *Emit, label: u32) void {
        std.debug.assert(label < e.nest);
        e.op(W.br);
        e.uleb(e.nest - label);
    }
    fn brExit(e: *Emit) void {
        e.brTo(e.exit_nest);
    }
};

fn gprLocal(r: u4) u32 {
    return 16 + @as(u32, r);
}

inline fn gprOff(r: u4) u64 {
    return switch (r) {
        0 => @offsetOf(Regs, "rax"),
        1 => @offsetOf(Regs, "rcx"),
        2 => @offsetOf(Regs, "rdx"),
        3 => @offsetOf(Regs, "rbx"),
        4 => @offsetOf(Regs, "rsp"),
        5 => @offsetOf(Regs, "rbp"),
        6 => @offsetOf(Regs, "rsi"),
        7 => @offsetOf(Regs, "rdi"),
        8 => @offsetOf(Regs, "r8"),
        9 => @offsetOf(Regs, "r9"),
        10 => @offsetOf(Regs, "r10"),
        11 => @offsetOf(Regs, "r11"),
        12 => @offsetOf(Regs, "r12"),
        13 => @offsetOf(Regs, "r13"),
        14 => @offsetOf(Regs, "r14"),
        else => @offsetOf(Regs, "r15"),
    };
}

inline fn sizeMask(sz: u8) u64 {
    return if (sz == 4) 0xffff_ffff else 0xffff_ffff_ffff_ffff;
}

inline fn signBit(sz: u8) u64 {
    return if (sz == 4) 0x8000_0000 else 0x8000_0000_0000_0000;
}

const arith_mask: u64 = state.CF | state.PF | state.AF | state.ZF | state.SF | state.OF;

fn getReg(e: *Emit, r: u4, sz: u8) void {
    e.get(gprLocal(r));
    if (sz == 4) {
        e.k64(0xffff_ffff);
        e.op(W.i64_and);
    }
}

fn setReg(e: *Emit, r: u4, sz: u8) void {
    // Values are already masked by the caller.
    _ = sz;
    e.set(gprLocal(r));
}

// ---- supported subset ------------------------------------------------------------

fn memOk(ins: *const Insn) bool {
    if (!ins.mem) return false;
    if (ins.pfx.seg != 0) return false;
    if (ins.addr32) return false;
    if (ins.has_index) return false;
    return true;
}

fn regOk(ins: *const Insn) bool {
    return ins.opsz == 4 or ins.opsz == 8;
}

/// Whether the instruction is translated. Conservative: anything not in the
/// subset keeps the block (or the rest of it) interpreted.
pub fn supported(ins: *const Insn) bool {
    return switch (ins.op) {
        .nop => true,
        .mov => blk: {
            if (ins.cc != 0) break :blk false;
            if (ins.mem) {
                if (ins.opsz != 8 or !memOk(ins)) break :blk false;
                // 0x89 form 1: r/m <- reg (store); 0x8b form 3: reg <- r/m.
                break :blk ins.form == 1 or ins.form == 3;
            }
            switch (ins.form) {
                0, 1, 2, 3 => break :blk regOk(ins),
                0xb8 => break :blk regOk(ins),
                0xc6 => break :blk regOk(ins),
                else => break :blk false,
            }
        },
        .add, .sub, .cmp => blk: {
            if (!regOk(ins)) break :blk false;
            if (ins.mem) break :blk false; // register forms only in the prototype
            switch (ins.form) {
                0, 1, 2, 3, 0x10 => break :blk true,
                0x11 => break :blk true,
                else => break :blk false,
            }
        },
        .jmp => !ins.has_modrm,
        .jcc => true,
        .ret => ins.imm == 0,
        else => false,
    };
}

// ---- flag helpers ----------------------------------------------------------------

/// Push an i64 with the flag bit selected by the i32 condition on the stack.
fn flagOr(e: *Emit, bit: u64) void {
    e.op(W.i64_ext_u);
    e.k64(bit);
    e.op(W.i64_mul); // cond is 0 or 1
    e.get(l_t0);
    e.op(W.i64_or);
    e.set(l_t0);
}

fn emitFlags(e: *Emit, sz: u8, add: bool) void {
    const m = sizeMask(sz);
    const sb = signBit(sz);
    e.k64(0);
    e.set(l_t0);
    // CF
    if (add) {
        if (sz == 8) {
            e.get(l_res);
            e.get(l_a);
            e.op(W.i64_lt_u);
        } else {
            e.get(l_t1);
            e.k64(m);
            e.op(W.i64_gt_u);
        }
    } else {
        e.get(l_a);
        e.get(l_b);
        e.op(W.i64_lt_u);
    }
    flagOr(e, state.CF);
    // PF
    e.get(l_res);
    e.k64(0xff);
    e.op(W.i64_and);
    e.op(W.i64_popcnt);
    e.k64(1);
    e.op(W.i64_and);
    e.op(W.i64_eqz);
    flagOr(e, state.PF);
    // AF
    e.get(l_a);
    e.get(l_b);
    e.op(W.i64_xor);
    e.get(l_res);
    e.op(W.i64_xor);
    e.k64(0x10);
    e.op(W.i64_and);
    e.op(W.i64_eqz);
    e.op(W.i32_eqz);
    flagOr(e, state.AF);
    // ZF
    e.get(l_res);
    e.op(W.i64_eqz);
    flagOr(e, state.ZF);
    // SF
    e.get(l_res);
    e.k64(sb);
    e.op(W.i64_and);
    e.op(W.i64_eqz);
    e.op(W.i32_eqz);
    flagOr(e, state.SF);
    // OF
    if (add) {
        e.get(l_a);
        e.get(l_res);
        e.op(W.i64_xor);
        e.get(l_b);
        e.get(l_res);
        e.op(W.i64_xor);
        e.op(W.i64_and);
    } else {
        e.get(l_a);
        e.get(l_b);
        e.op(W.i64_xor);
        e.get(l_a);
        e.get(l_res);
        e.op(W.i64_xor);
        e.op(W.i64_and);
    }
    e.k64(sb);
    e.op(W.i64_and);
    e.op(W.i64_eqz);
    e.op(W.i32_eqz);
    flagOr(e, state.OF);
    // flags = (flags & ~arith) | bits
    e.get(l_flags);
    e.k64(~arith_mask);
    e.op(W.i64_and);
    e.get(l_t0);
    e.op(W.i64_or);
    e.set(l_flags);
}

/// Push an i32 for condition `cc` from l_flags.
fn emitCond(e: *Emit, cc: u8) void {
    switch (cc & 0xf) {
        0x0 => {
            e.get(l_flags);
            e.k64(state.OF);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
        },
        0x1 => {
            e.get(l_flags);
            e.k64(state.OF);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
        },
        0x2 => {
            e.get(l_flags);
            e.k64(state.CF);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
        },
        0x3 => {
            e.get(l_flags);
            e.k64(state.CF);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
        },
        0x4 => {
            e.get(l_flags);
            e.k64(state.ZF);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
        },
        0x5 => {
            e.get(l_flags);
            e.k64(state.ZF);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
        },
        0x6 => {
            e.get(l_flags);
            e.k64(state.CF | state.ZF);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
        },
        0x7 => {
            e.get(l_flags);
            e.k64(state.CF | state.ZF);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
        },
        0x8 => {
            e.get(l_flags);
            e.k64(state.SF);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
        },
        0x9 => {
            e.get(l_flags);
            e.k64(state.SF);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
        },
        0xa => {
            e.get(l_flags);
            e.k64(state.PF);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
        },
        0xb => {
            e.get(l_flags);
            e.k64(state.PF);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
        },
        0xc, 0xd, 0xe, 0xf => {
            // sf != of / sf == of, plus zf for le/ge.
            e.get(l_flags);
            e.k64(state.SF);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz); // sf as i32
            e.get(l_flags);
            e.k64(state.OF);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz); // of as i32
            switch (cc & 0xf) {
                0xc => e.op(W.i32_ne), // l
                0xd => e.op(W.i32_eq), // ge
                0xe => {
                    e.op(W.i32_ne); // sf != of
                    e.get(l_flags);
                    e.k64(state.ZF);
                    e.op(W.i64_and);
                    e.op(W.i64_eqz);
                    e.op(W.i32_eqz); // zf
                    e.op(W.i32_or); // le
                },
                else => {
                    e.op(W.i32_eq); // sf == of
                    e.get(l_flags);
                    e.k64(state.ZF);
                    e.op(W.i64_and);
                    e.op(W.i64_eqz); // zf == 0
                    e.op(W.i32_and); // g
                },
            }
        },
        else => unreachable,
    }
}

// ---- memory ----------------------------------------------------------------------

fn handBack(e: *Emit, pc: u64) void {
    e.k64(pc);
    e.set(l_npc);
    e.k64(kind_handback);
    e.set(l_kind);
    e.brExit();
}

fn tlbRead(e: *Emit, pc: u64, size: u64) void {
    e.get(l_cpu);
    e.get(l_va);
    e.k64(8);
    e.op(W.i64_shr_u);
    e.k64(dtlb_mask);
    e.op(W.i64_and);
    e.op(W.i64_add);
    e.tee(l_e);
    e.mem(W.i64_load, 3, tlb_r_off);
    e.get(l_va);
    if (size > 1) {
        e.k64(size - 1);
        e.op(W.i64_add);
    }
    e.k64(12);
    e.op(W.i64_shr_u);
    e.op(W.i64_ne);
    e.open(W.@"if", W.void_t);
    handBack(e, pc);
    e.close();
}

fn tlbWrite(e: *Emit, pc: u64, size: u64) void {
    e.get(l_cpu);
    e.get(l_va);
    e.k64(8);
    e.op(W.i64_shr_u);
    e.k64(dtlb_mask);
    e.op(W.i64_and);
    e.op(W.i64_add);
    e.tee(l_e);
    e.mem(W.i64_load, 3, tlb_w_off);
    e.tee(l_t0);
    e.get(l_va);
    if (size > 1) {
        e.k64(size - 1);
        e.op(W.i64_add);
    }
    e.k64(12);
    e.op(W.i64_shr_u);
    e.op(W.i64_ne);
    e.open(W.@"if", W.void_t);
    handBack(e, pc);
    e.close();
    // tag & code_flag != 0: the page holds decoded code, take the slow path.
    e.get(l_t0);
    e.k64(code_flag);
    e.op(W.i64_and);
    e.op(W.i64_eqz);
    e.op(W.i32_eqz);
    e.open(W.@"if", W.void_t);
    handBack(e, pc);
    e.close();
}

fn emitEa(e: *Emit, ins: *const Insn, next: u64) void {
    if (ins.rip_rel) {
        e.k64(next +% @as(u64, @bitCast(ins.disp)));
        return;
    }
    if (ins.has_base) {
        e.get(gprLocal(ins.base));
    } else e.k64(0);
    if (ins.disp != 0) {
        e.k64(@bitCast(ins.disp));
        e.op(W.i64_add);
    }
}

fn emitLoad(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    emitEa(e, ins, next);
    e.set(l_va);
    tlbRead(e, pc, 8);
    e.get(l_e);
    e.mem(W.i64_load, 3, tlb_r_off + 8);
    e.get(l_va);
    e.op(W.i64_add);
    e.mem(W.i64_load, 3, 0);
    setReg(e, ins.reg, 8);
    bump(e);
}

fn emitStore(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    emitEa(e, ins, next);
    e.set(l_va);
    tlbWrite(e, pc, 8);
    e.get(l_e);
    e.mem(W.i64_load, 3, tlb_w_off + 8);
    e.get(l_va);
    e.op(W.i64_add);
    e.get(gprLocal(ins.reg));
    e.mem(W.i64_store, 3, 0);
    bump(e);
}

fn bump(e: *Emit) void {
    e.get(l_ret);
    e.k64(1);
    e.op(W.i64_add);
    e.set(l_ret);
}

// ---- branch ----------------------------------------------------------------------

fn findInsn(entry: anytype, u: usize, target: u64) ?usize {
    var i: usize = 0;
    while (i < u) : (i += 1) {
        const pc = entry.pc +% entry.ins[i].off;
        if (pc == target) return i;
    }
    return null;
}

fn stopAtBlock(e: *Emit, entry: anytype) void {
    e.k64(entry.pc);
    e.set(l_npc);
    e.k64(kind_stop);
    e.set(l_kind);
    e.brExit();
}

fn backEdgeCheck(e: *Emit, entry: anytype, u: u64) void {
    // jl -= u; if jl < u stop. jl is the mutable parameter.
    e.get(l_jl);
    e.k64(u);
    e.op(W.i64_sub);
    e.tee(l_jl);
    e.k64(u);
    e.op(W.i64_lt_u);
    e.open(W.@"if", W.void_t);
    stopAtBlock(e, entry);
    e.close();
    // An interrupt pending at the back edge stops at the block start.
    e.get(l_irq);
    e.mem(W.i32_load, 2, 0);
    e.open(W.@"if", W.void_t);
    stopAtBlock(e, entry);
    e.close();
}

fn emitBranch(e: *Emit, entry: anytype, u: usize, k: usize, target: u64, next: u64) void {
    if (target == next) return;
    if (findInsn(entry, u, target)) |t| {
        if (t > k) {
            e.brTo(e.block_nest[t]);
        } else {
            backEdgeCheck(e, entry, u);
            e.k32(@intCast(t));
            e.set(l_idx);
            e.brTo(e.loop_nest);
        }
    } else {
        e.k64(target);
        e.set(l_npc);
        e.k64(kind_done);
        e.set(l_kind);
        e.brExit();
    }
}

// ---- instruction emission --------------------------------------------------------

fn emitAlu(e: *Emit, ins: *const Insn) void {
    const sz = ins.opsz;
    const m = sizeMask(sz);
    var dst_reg: u4 = 0;
    switch (ins.form) {
        0, 1 => { // r/m op reg: destination is r/m (register only)
            dst_reg = ins.rm;
            getReg(e, ins.rm, sz);
            e.set(l_a);
            getReg(e, ins.reg, sz);
            e.set(l_b);
        },
        2, 3 => { // reg op r/m
            dst_reg = ins.reg;
            getReg(e, ins.reg, sz);
            e.set(l_a);
            getReg(e, ins.rm, sz);
            e.set(l_b);
        },
        0x10 => { // r/m op imm
            dst_reg = ins.rm;
            getReg(e, ins.rm, sz);
            e.set(l_a);
            e.k64(ins.imm & m);
            e.set(l_b);
        },
        0x11 => { // accumulator op imm
            dst_reg = 0;
            getReg(e, 0, sz);
            e.set(l_a);
            e.k64(ins.imm & m);
            e.set(l_b);
        },
        else => unreachable,
    }
    // t1 = a +/- b; res = t1 & m
    e.get(l_a);
    e.get(l_b);
    e.op(if (ins.op == .add) W.i64_add else W.i64_sub);
    e.tee(l_t1);
    e.k64(m);
    e.op(W.i64_and);
    e.set(l_res);
    emitFlags(e, sz, ins.op == .add);
    if (ins.op != .cmp) {
        e.get(l_res);
        setReg(e, dst_reg, sz);
    }
    bump(e);
}

fn emitInsn(e: *Emit, entry: anytype, u: usize, k: usize) void {
    const bi = &entry.ins[k];
    const ins = &bi.ins;
    const pc = entry.pc +% bi.off;
    const next = pc +% bi.len;
    switch (ins.op) {
        .nop => bump(e),
        .mov => {
            if (ins.mem) {
                if (ins.form == 3) emitLoad(e, ins, pc, next) else emitStore(e, ins, pc, next);
                return;
            }
            const sz = ins.opsz;
            const m = sizeMask(sz);
            switch (ins.form) {
                0, 1 => { // r/m <- reg
                    getReg(e, ins.reg, sz);
                    setReg(e, ins.rm, sz);
                },
                2, 3 => { // reg <- r/m
                    getReg(e, ins.rm, sz);
                    setReg(e, ins.reg, sz);
                },
                0xb8, 0xc6 => {
                    e.k64(ins.imm & m);
                    setReg(e, ins.rm, sz);
                },
                else => unreachable,
            }
            bump(e);
        },
        .add, .sub, .cmp => emitAlu(e, ins),
        .jmp => {
            const target = next +% ins.imm;
            bump(e);
            emitBranch(e, entry, u, k, target, next);
        },
        .jcc => {
            const target = next +% ins.imm;
            bump(e);
            if (target == next) return; // not taken and taken are the same
            emitCond(e, ins.cc);
            e.open(W.@"if", W.void_t);
            emitBranch(e, entry, u, k, target, next);
            e.close();
        },
        .ret => {
            // pop the return address from [rsp]
            e.get(gprLocal(4));
            e.set(l_va);
            tlbRead(e, pc, 8);
            e.get(l_e);
            e.mem(W.i64_load, 3, tlb_r_off + 8);
            e.get(l_va);
            e.op(W.i64_add);
            e.mem(W.i64_load, 3, 0);
            e.set(l_npc);
            e.get(gprLocal(4));
            e.k64(8);
            e.op(W.i64_add);
            e.set(gprLocal(4));
            bump(e);
            e.k64(kind_done);
            e.set(l_kind);
            e.brExit();
        },
        else => unreachable,
    }
}

// ---- module ----------------------------------------------------------------------

fn emitModule(entry: anytype, u: usize) ?usize {
    var e: Emit = .{};
    e.ops(&.{ 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 });
    // type 0: (i64 i64 i64 i64) -> i64
    e.ops(&.{ 0x01, 0x09, 0x01, 0x60, 0x04, W.i64_t, W.i64_t, W.i64_t, W.i64_t, 0x01, W.i64_t });
    // import env.memory, memory64, min 0
    e.ops(&.{ 0x02, 0x0f, 0x01, 0x03, 'e', 'n', 'v', 0x06, 'm', 'e', 'm', 'o', 'r', 'y', 0x02, 0x04, 0x00 });
    // one function of type 0
    e.ops(&.{ 0x03, 0x02, 0x01, 0x00 });
    // export "f"
    e.ops(&.{ 0x07, 0x05, 0x01, 0x01, 'f', 0x00, 0x00 });
    e.op(0x0a);
    const code_sec = e.reserve();
    e.uleb(1);
    const body = e.reserve();
    // locals: 28 i64 (4..31), 1 i32 (32)
    e.ops(&.{ 0x02, n_i64_locals, W.i64_t, 0x01, W.i32_t });

    // f(..., cpu = 0): return 0 at once (the host's warm-up call).
    e.get(l_cpu);
    e.op(W.i64_eqz);
    e.open(W.@"if", W.void_t);
    e.k64(0);
    e.op(W.@"return");
    e.close();

    // prologue: registers and RFLAGS
    for (0..16) |i| {
        e.get(l_x);
        e.mem(W.i64_load, 3, gprOff(@intCast(i)));
        e.set(gprLocal(@intCast(i)));
    }
    e.get(l_x);
    e.mem(W.i64_load32_u, 2, reg_eflags);
    e.set(l_flags);
    e.k64(0);
    e.set(l_ret);
    e.k64(kind_done);
    e.set(l_kind);
    e.k32(0);
    e.set(l_idx);

    e.open(W.block, W.void_t);
    e.exit_nest = e.nest;
    e.open(W.loop, W.void_t);
    e.loop_nest = e.nest;
    var kk: usize = u;
    while (kk > 0) {
        kk -= 1;
        e.open(W.block, W.void_t);
        e.block_nest[kk] = e.nest;
    }
    // dispatch: depth k is block k (block 0 is innermost)
    e.get(l_idx);
    e.op(W.br_table);
    e.uleb(u);
    for (0..u) |k| e.uleb(k);
    e.uleb(u - 1);

    for (0..u) |k| {
        e.close(); // end of block k
        emitInsn(&e, entry, u, k);
    }
    e.close(); // loop (fallthrough from the last case leaves it)
    // After the last case: the prefix ended at u (or the block at u == n).
    if (u < entry.n) {
        handBack(&e, entry.pc +% entry.ins[u].off);
    } else {
        e.k64(entry.pc +% entry.ins[u - 1].off +% entry.ins[u - 1].len);
        e.set(l_npc);
        e.k64(kind_done);
        e.set(l_kind);
        e.brExit();
    }
    e.close(); // exit block

    for (0..16) |i| {
        e.get(l_x);
        e.get(gprLocal(@intCast(i)));
        e.mem(W.i64_store, 3, gprOff(@intCast(i)));
    }
    e.get(l_x);
    e.get(l_flags);
    e.op(W.i32_wrap);
    e.mem(W.i32_store, 2, reg_eflags);
    e.get(l_x);
    e.get(l_npc);
    e.mem(W.i64_store, 3, reg_rip);
    e.get(l_ret);
    e.k64(8);
    e.op(W.i64_shl);
    e.get(l_kind);
    e.op(W.i64_or);
    e.op(W.end);
    e.patch(body);
    e.patch(code_sec);
    if (!e.ok) return null;
    return e.pos;
}

fn compile(entry: anytype, m: *Meta, cpu: *Cpu) bool {
    _ = cpu;
    if (!available) return false;
    var u: usize = 0;
    while (u < entry.n and supported(&entry.ins[u].ins)) u += 1;
    if (u == 0) {
        m.warm = 0;
        return false;
    }
    const len = emitModule(entry, u) orelse {
        m.warm = 0;
        return false;
    };
    const slot = allocSlot(m);
    if (kw_host_jit_compile(&buf, len, tableSlot(slot), 1) < 0) {
        owner[slot] = 0;
        m.slot = 0;
        m.warm = 0;
        return false;
    }
    m.slot = @intCast(slot + 1);
    m.len = @intCast(u);
    m.warm = 0;
    return true;
}
