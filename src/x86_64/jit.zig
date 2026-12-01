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
//! Supported subset: mov/add/sub/and/or/xor/cmp/test/inc/dec/neg/not/lea,
//! movzx/movsx/movsxd, shifts by an immediate, cmovcc/setcc, push/pop,
//! direct call/ret/leave, and direct jmp/jcc, with 8/16/32/64-bit
//! register and memory operands where the encoding allows them, plus a
//! narrow SSE and VEX/AVX2 group (lane-wise moves, bitwise, B/W/D/Q
//! add/sub, compares, shuffles, 128-bit lane insert/extract, broadcasts,
//! VZEROUPPER/VZEROALL) behind `simd_ok`. Everything else ends the
//! compiled prefix and is handed back to the interpreter before it, so
//! the tier is always exact. No x87 or system instructions, no
//! multiply/divide and no indirect branches.
//!
//! Generated function: f(x, cpu, irqp, jl) -> i64, x = &struct kw_regs,
//! irqp = *irq_pending (or a zero word), jl = the remaining budget in
//! instructions. It returns (retired << 8) | kind:
//!   0  the compiled prefix finished (pc in x[rip]); retired instructions
//!   1  handed back at the end of the translated prefix
//!   2  stopped before the next iteration (interrupt or budget)
//!   3  handed back before a load (data-TLB miss or page straddle)
//!   4  handed back before a store (write-TLB miss or page straddle)
//!   5  handed back before a store into a page holding decoded code
//! Registers and RFLAGS are written back at every exit. `x86_jit_stats`
//! reports modules, compiled/interpreted instructions and hand-back
//! reasons (see `Stats`).

const std = @import("std");
const builtin = @import("builtin");
const options = @import("kwemu_options");
const kwemu = @import("../emu/kwemu.zig");
const jc = @import("../emu/jitcore.zig");
const decode = @import("decode.zig");
const exec = @import("exec.zig");
const common = @import("common.zig");
const fpu = @import("../cpu/fpu.zig");
const state = @import("state.zig");
const Cpu = kwemu.Cpu;
const Regs = state.Regs;
const Insn = decode.Insn;
const W = jc.W;

pub const enabled = options.x86_64_jit and builtin.cpu.arch == .wasm64;

/// Exact one-instruction scalar-SSE helper, called from compiled code
/// through env.table. It decodes and executes the instruction with the
/// reference interpreter (softfloat/MXCSR, faults, NaN). Returns 0 when it
/// retired, 1 when the interpreter must re-run it (fault/trap).
pub export fn kw_x86_jit_sse(x: u64, cpu: u64, pc: u64, aux: u64) callconv(.c) u64 {
    _ = aux;
    const regs: *Regs = @ptrFromInt(x);
    const c: *Cpu = @ptrFromInt(cpu);
    regs.rip = pc;
    var ins: Insn = undefined;
    const st: common.St = .{ .r = regs, .h = &c.priv.hart, .m = c };
    decode.one(st, &ins) catch return 1;
    if (ins.op != .sse) return 1;
    regs.rip = pc +% @as(u64, ins.len);
    const ex = exec.one(st, &ins) catch return 1;
    return if (ex == .trap) 1 else 0;
}

/// Narrow scalar-float op selectors for `kw_x86_f32op`.
const NF = struct {
    const add = 0;
    const sub = 1;
    const mul = 2;
    const div = 3;
    const sqrt = 4;
    const min = 5;
    const max = 6;
    const si2ss = 7;
    const ss2si_t32 = 8;
    const ss2si_t64 = 9;
    const ss2si_r32 = 10;
    const ss2si_r64 = 11;
    const ss2sd = 12;
    const sd2ss = 13;
    const roundss = 14;
};

fn f32Rm(r: *const Regs) u32 {
    return switch ((r.mxcsr >> 13) & 3) {
        0 => fpu.RNE,
        1 => fpu.RDN,
        2 => fpu.RUP,
        else => fpu.RTZ,
    };
}

fn denormF32N(bits: u32) bool {
    const b = bits & 0x7fff_ffff;
    return b -% 1 < 0x007f_ffff;
}

fn denormF64N(bits: u64) bool {
    const b = bits & 0x7fff_ffff_ffff_ffff;
    return b -% 1 < 0x000f_ffff_ffff_ffff;
}

fn nanF32N(bits: u32) bool {
    return (bits & 0x7fff_ffff) > 0x7f80_0000;
}

fn nanF64N(bits: u64) bool {
    return (bits & 0x7fff_ffff_ffff_ffff) > 0x7ff0_0000_0000_0000;
}

fn snanF32N(bits: u32) bool {
    const b = bits & 0x7fff_ffff;
    return b > 0x7f80_0000 and (b & 0x0040_0000) == 0;
}

fn f32MinNarrow(a: f32, b: f32) f32 {
    if (std.math.isNan(a) or std.math.isNan(b)) return b;
    if (a == 0 and b == 0) return b;
    return if (a < b) a else b;
}

fn f32MaxNarrow(a: f32, b: f32) f32 {
    if (std.math.isNan(a) or std.math.isNan(b)) return b;
    if (a == 0 and b == 0) return b;
    return if (a > b) a else b;
}

fn roundRmN(x: f64, rm: u32) f64 {
    return switch (rm) {
        fpu.RNE => roundEvenN(x),
        fpu.RDN => @floor(x),
        fpu.RUP => @ceil(x),
        else => @trunc(x),
    };
}

fn roundEvenN(x: f64) f64 {
    const fl = @floor(x);
    const d = x - fl;
    const r = if (d < 0.5) fl else if (d > 0.5) fl + 1 else if (@mod(fl, 2) == 0) fl else fl + 1;
    if (r == 0 and std.math.signbit(x)) return -0.0;
    return r;
}

/// Narrow exact scalar-float helper, called through env.table: one softfloat
/// operation per call with the operand bits passed directly. MXCSR rounding
/// is read from `Regs` and the sticky exception flags are folded back into
/// it in place, so compiled code neither spills nor reloads XMM/GPR state.
/// The low 32 bits hold an f32 result (or an f64 result for `ss2sd`), the
/// full i64 holds a converted integer. Retries are not needed: these ops do
/// not fault.
inline fn f32opCore(r: *Regs, op: u64, a: u64, b: u64, mx: u32, comptime plain: bool) u64 {
    const rm = switch ((mx >> 13) & 3) {
        0 => fpu.RNE,
        1 => fpu.RDN,
        2 => fpu.RUP,
        else => fpu.RTZ,
    };
    const daz = if (plain) false else mx & 0x40 != 0;
    const ftz = if (plain) false else mx & 0x8000 != 0;
    var fl: u32 = 0;
    const av0: u32 = @truncate(a);
    const bv0: u32 = @truncate(b);
    // DAZ: denormal sources are signed zero; DE is suppressed.
    const av = if (daz and denormF32N(av0)) av0 & 0x8000_0000 else av0;
    const bv = if (daz and denormF32N(bv0)) bv0 & 0x8000_0000 else bv0;
    const a64 = if (daz and denormF64N(a)) a & 0x8000_0000_0000_0000 else a;
    var out: u64 = 0;
    var newmx = mx;
    // x86-only input-denormal sticky bit; the shared fpu has no DE flag.
    const de = !daz and switch (op) {
        NF.add, NF.sub, NF.mul, NF.min, NF.max => (denormF32N(av0) or denormF32N(bv0)) and !nanF32N(av0) and !nanF32N(bv0),
        NF.div => (denormF32N(av0) or denormF32N(bv0)) and (bv0 & 0x7fff_ffff) != 0 and
            !nanF32N(av0) and !nanF32N(bv0),
        NF.sqrt, NF.ss2sd => denormF32N(av0),
        NF.sd2ss => denormF64N(a),
        else => false,
    };
    if (de) newmx |= 0x02;
    switch (op) {
        NF.add => out = @as(u64, @as(u32, @bitCast(fpu.F32.add(@bitCast(av), @bitCast(bv), rm, &fl)))),
        NF.sub => out = @as(u64, @as(u32, @bitCast(fpu.F32.sub(@bitCast(av), @bitCast(bv), rm, &fl)))),
        NF.mul => out = @as(u64, @as(u32, @bitCast(fpu.F32.mul(@bitCast(av), @bitCast(bv), rm, &fl)))),
        NF.div => out = @as(u64, @as(u32, @bitCast(fpu.F32.div(@bitCast(av), @bitCast(bv), rm, &fl)))),
        NF.sqrt => out = @as(u64, @as(u32, @bitCast(fpu.F32.sqrt(@bitCast(av), rm, &fl)))),
        NF.min => {
            out = @as(u64, @as(u32, @bitCast(f32MinNarrow(@bitCast(av), @bitCast(bv)))));
            if (nanF32N(av0) or nanF32N(bv0)) newmx |= 0x01;
        },
        NF.max => {
            out = @as(u64, @as(u32, @bitCast(f32MaxNarrow(@bitCast(av), @bitCast(bv)))));
            if (nanF32N(av0) or nanF32N(bv0)) newmx |= 0x01;
        },
        NF.si2ss => {
            const sv = a;
            out = @as(u64, @as(u32, @bitCast(fpu.F32.fromInt(sv >> 63 != 0, if (sv >> 63 != 0) 0 -% sv else sv, rm, &fl))));
        },
        NF.ss2si_t32, NF.ss2si_t64, NF.ss2si_r32, NF.ss2si_r64 => {
            const trunc = op == NF.ss2si_t32 or op == NF.ss2si_t64;
            const wide = op == NF.ss2si_t64 or op == NF.ss2si_r64;
            const f: f64 = @as(f32, @bitCast(av));
            var iv: i64 = undefined;
            if (std.math.isNan(f)) {
                iv = if (wide) std.math.minInt(i64) else std.math.minInt(i32);
                newmx |= 0x01;
            } else {
                const rv = if (trunc) @trunc(f) else roundRmN(f, rm);
                const limit: f64 = if (wide) 9.2233720368547758e18 else 2147483648.0;
                if (rv >= limit or rv < -limit) {
                    iv = if (wide) std.math.minInt(i64) else std.math.minInt(i32);
                    newmx |= 0x01;
                } else iv = @intFromFloat(rv);
                if (rv != f) newmx |= 0x20;
            }
            out = @bitCast(iv);
        },
        NF.ss2sd => out = @bitCast(fpu.F64.fromOther(u32, av, rm, &fl)),
        NF.sd2ss => out = @as(u64, @as(u32, @bitCast(fpu.F32.fromOther(u64, a64, rm, &fl)))),
        NF.roundss => {
            const imm: u8 = @truncate(bv0);
            const imm4: u8 = imm & 0x0f;
            const mode: u32 = if (imm4 & 4 != 0) rm else switch (imm4 & 3) {
                0 => fpu.RNE,
                1 => fpu.RDN,
                2 => fpu.RUP,
                else => fpu.RTZ,
            };
            const x: f32 = @bitCast(av);
            var rb: u32 = av;
            if (nanF32N(av)) {
                if (snanF32N(av)) {
                    rb = av | 0x0040_0000;
                    newmx |= 0x01;
                }
            } else if (!std.math.isInf(x) and x != 0) {
                const rr = roundRmN(@as(f64, x), mode);
                rb = @bitCast(@as(f32, @floatCast(rr)));
                if (imm4 & 8 == 0 and rr != @as(f64, x)) newmx |= 0x20;
            }
            out = rb;
        },
        else => return 0,
    }
    // FTZ: flush denormal arithmetic results to signed zero and report
    // UE|PE. MIN/MAX and the conversions that cannot produce a denormal
    // result are excluded (native behavior).
    if (ftz) {
        const f32_result = switch (op) {
            NF.add, NF.sub, NF.mul, NF.div, NF.sqrt, NF.sd2ss => true,
            else => false,
        };
        if (f32_result) {
            const rb: u32 = @truncate(out);
            if (denormF32N(rb)) {
                out = rb & 0x8000_0000;
                newmx |= 0x30;
            }
        }
    }
    if (fl & fpu.NV != 0) newmx |= 0x01;
    if (fl & fpu.DZ != 0) newmx |= 0x04;
    if (fl & fpu.OF != 0) newmx |= 0x08;
    if (fl & fpu.UF != 0) newmx |= 0x10;
    if (fl & fpu.NX != 0) newmx |= 0x20;
    r.mxcsr = newmx;
    return out;
}

/// The common DAZ=FTZ=0 path is monomorphised without the mode checks;
/// only a guest that sets DAZ/FTZ takes the dynamic path.
noinline fn f32opMode(r: *Regs, op: u64, a: u64, b: u64, mx: u32) u64 {
    return f32opCore(r, op, a, b, mx, false);
}

pub export fn kw_x86_f32op(x: u64, op: u64, a: u64, b: u64) callconv(.c) u64 {
    const r: *Regs = @ptrFromInt(x);
    const mx = r.mxcsr;
    if (mx & 0x8040 == 0) return f32opCore(r, op, a, b, mx, true);
    return f32opMode(r, op, a, b, mx);
}

pub const kind_done: u64 = 0;
/// Handed back at the end of the translated prefix (the next op is not
/// translated, or is a call/indirect branch the module leaves to `run`).
pub const kind_prefix: u64 = 1;
pub const kind_stop: u64 = 2;
/// Handed back before a load (data-TLB miss or page straddle).
pub const kind_hb_read: u64 = 3;
/// Handed back before a store (write-TLB miss or page straddle).
pub const kind_hb_write: u64 = 4;
/// Handed back before a store into a page that holds decoded code (SMC).
pub const kind_hb_code: u64 = 5;

/// Coverage counters (`-Dx86-64-jit`; exported as x86_jit_stats).
pub const Stats = extern struct {
    modules: u64 = 0,
    compile_fails: u64 = 0,
    /// Static instructions in all compiled prefixes (recompiles included).
    translated_insns: u64 = 0,
    /// Calls into compiled code and instructions they retired.
    entries: u64 = 0,
    compiled_insns: u64 = 0,
    /// Instructions executed by the interpreter (runDecoded).
    interpreted_insns: u64 = 0,
    /// Hand-backs by reason (kind_prefix, kind_hb_read/write/code).
    hb_prefix: u64 = 0,
    hb_read: u64 = 0,
    hb_write: u64 = 0,
    hb_code: u64 = 0,
    stops_irq: u64 = 0,
    stops_budget: u64 = 0,
    links: u64 = 0,
    /// Per-member hotness sample (first `hit_sample` entries/exits of each
    /// block). Instrumentation only; it does not change emitted code.
    sample_blocks: u64 = 0,
    sample_hits: u64 = 0,
    sample_exits: u64 = 0,
    edge2_sample_exits: u64 = 0,
    edge2_ge32: u64 = 0,
    edge2_half: u64 = 0,
    edge2_80: u64 = 0,
    sample_done: u64 = 0,
    sample_pro_bytes: u64 = 0,
    sample_epi_bytes: u64 = 0,
    sample_gpr_loads: u64 = 0,
    sample_gpr_stores: u64 = 0,
    sample_xmm_loads: u64 = 0,
    sample_xmm_stores: u64 = 0,
    sample_store_save: u64 = 0,
    sample_flags_load: u64 = 0,
    sample_flags_store: u64 = 0,
    sample_fs: u64 = 0,
    sample_gs: u64 = 0,
};

var stats: Stats = .{};

/// Dynamic prefix hand-backs by the first untranslated op (decode.Op).
const op_count = @typeInfo(decode.Op).@"enum".fields.len;
var hb_hist: [op_count]u64 = @splat(0);
var interp_hist: [op_count]u64 = @splat(0);
/// Emitted wasm bytes and instruction count by guest op (compile-time).
var op_bytes: [op_count]u64 = @splat(0);
var op_emit: [op_count]u64 = @splat(0);

pub inline fn noteOpSize(op: decode.Op, bytes: usize) void {
    op_bytes[@intFromEnum(op)] += bytes;
    op_emit[@intFromEnum(op)] += 1;
}

fn opSizeExport(out: [*]u64, n: u32, which: u32) callconv(.c) u32 {
    const src = if (which == 0) &op_bytes else &op_emit;
    const len = @min(@as(usize, n), op_count);
    for (0..len) |i| out[i] = src[i];
    return @intCast(len);
}
/// Blocks whose first op has no translatable prefix (`compile` u == 0):
/// entries, distinct decoded blocks, and interpreted instructions, by the
/// first op. The last is what the block parks in the interpreter.
/// Why a block ran in the interpreter, counted once per block entry with
/// the number of instructions that entry executed: 0 warm/cold
/// (slot==0, warm>0), 1 parked (slot==0, warm==0), 2 lead (u==0, a
/// subset of parked), 3 budget/skip (slot!=0 but not entered), 4 the
/// one-instruction fallback path (no cached block).
var why_ins: [5]u64 = @splat(0);
var why_ent: [5]u64 = @splat(0);
var dbg_decode: u64 = 0;
var dbg_warm0: u64 = 0;
var dbg_warm0_hits: u64 = 0;
var dbg_compile_try: u64 = 0;
var dbg_compile_false: u64 = 0;

pub inline fn noteDecode(w: u16) void {
    dbg_decode += 1;
    if (w == 0) dbg_warm0 += 1;
}

fn dbgExport(out: [*]u64, n: u32) callconv(.c) u32 {
    const a = [_]u64{ dbg_decode, dbg_warm0, dbg_warm0_hits, dbg_compile_try, dbg_compile_false };
    const len = @min(@as(usize, n), a.len);
    for (0..len) |i| out[i] = a[i];
    return @intCast(len);
}

pub inline fn noteWhy(why: u8, n: u64) void {
    why_ent[why] += 1;
    why_ins[why] += n;
}

fn whyExport(out: [*]u64, n: u32, which: u32) callconv(.c) u32 {
    const src = if (which == 0) &why_ent else &why_ins;
    const len = @min(@as(usize, n), src.len);
    for (0..len) |i| out[i] = src[i];
    return @intCast(len);
}

/// Test/measurement knob: interpreted entries before compiling (default
/// 64). The host calls x86_jit_threshold before kwh_run.
fn thresholdExport(t: u32) callconv(.c) void {
    threshold_override = @intCast(@max(1, @min(t, 65535)));
    threshold = threshold_override;
}

var lead_entry: [op_count]u64 = @splat(0);
var lead_block: [op_count]u64 = @splat(0);
var lead_ins: [op_count]u64 = @splat(0);

pub inline fn noteLeadEntry(op: decode.Op) void {
    lead_entry[@intFromEnum(op)] += 1;
}
pub inline fn noteLeadBlock(op: decode.Op) void {
    lead_block[@intFromEnum(op)] += 1;
}
pub inline fn noteLeadInsn(op: decode.Op) void {
    lead_ins[@intFromEnum(op)] += 1;
}

const sse_count = @typeInfo(decode.Sse).@"enum".fields.len;
var lead_sse_block: [sse_count]u64 = @splat(0);
var lead_sse_ins: [sse_count]u64 = @splat(0);
pub inline fn noteLeadSseBlock(sse: decode.Sse) void {
    lead_sse_block[@intFromEnum(sse)] += 1;
}
pub inline fn noteLeadSseInsn(sse: decode.Sse) void {
    lead_sse_ins[@intFromEnum(sse)] += 1;
}

pub inline fn noteInterp(op: decode.Op) void {
    interp_hist[@intFromEnum(op)] += 1;
}

fn interpHistExport(out: [*]u64, n: u32) callconv(.c) u32 {
    const len = @min(@as(usize, n), op_count);
    for (0..len) |i| out[i] = interp_hist[i];
    return @intCast(len);
}

/// which: 0 = entries, 1 = distinct blocks, 2 = interpreted instructions.
fn leadHistExport(out: [*]u64, n: u32, which: u32) callconv(.c) u32 {
    const src = switch (which) {
        0 => &lead_entry,
        1 => &lead_block,
        else => &lead_ins,
    };
    const len = @min(@as(usize, n), op_count);
    for (0..len) |i| out[i] = src[i];
    return @intCast(len);
}

/// which: 0 = distinct blocks, 1 = interpreted instructions; by SSE subtype.
fn leadSseHistExport(out: [*]u64, n: u32, which: u32) callconv(.c) u32 {
    const src = if (which == 0) &lead_sse_block else &lead_sse_ins;
    const len = @min(@as(usize, n), sse_count);
    for (0..len) |i| out[i] = src[i];
    return @intCast(len);
}

fn sseNameExport(idx: u32, out: [*]u8, cap: u32) callconv(.c) u32 {
    if (idx >= sse_count) return 0;
    const name = @tagName(@as(decode.Sse, @enumFromInt(idx)));
    const len = @min(name.len, @as(usize, cap));
    for (0..len) |i| out[i] = name[i];
    return @intCast(len);
}

pub fn notePrefix(e: anytype) void {
    const u: usize = e.jx.len;
    if (u < e.n) hb_hist[@intFromEnum(e.ins[u].ins.op)] += 1;
}

fn histExport(out: [*]u64, n: u32) callconv(.c) u32 {
    const len = @min(@as(usize, n), op_count);
    for (0..len) |i| out[i] = hb_hist[i];
    return @intCast(len);
}

pub fn noteCompiled(n: u64) void {
    stats.compiled_insns += n;
}

pub fn noteHandback(reason: u8) void {
    switch (reason) {
        kind_prefix => stats.hb_prefix += 1,
        kind_hb_read => stats.hb_read += 1,
        kind_hb_write => stats.hb_write += 1,
        kind_hb_code => stats.hb_code += 1,
        else => {},
    }
}

pub fn noteStop(irq: bool) void {
    if (irq) stats.stops_irq += 1 else stats.stops_budget += 1;
}

/// Per-member hotness instrumentation. Each block is sampled for its first
/// `hit_sample` module entries and exits; after that the counters freeze so
/// the cost stays bounded. It never changes the emitted module.
pub const hit_sample: u32 = 256;
pub const edge2_probe: u32 = 32;

pub fn noteSampleEntry(e: anytype) void {
    if (!enabled) return;
    if (e.hits >= hit_sample) return;
    e.hits +%= 1;
    if (!e.sampled) {
        e.sampled = true;
        stats.sample_blocks += 1;
    }
    stats.sample_hits += 1;
    const m = &e.jx;
    stats.sample_pro_bytes += m.pro_bytes;
    stats.sample_epi_bytes += m.epi_bytes;
    stats.sample_gpr_loads += m.gpr_load;
    stats.sample_gpr_stores += m.gpr_store;
    stats.sample_xmm_loads += m.xmm_load;
    stats.sample_xmm_stores += m.xmm_store;
    stats.sample_store_save += m.store_save;
    if (m.cost_flags & 1 != 0) stats.sample_flags_load += 1;
    if (m.cost_flags & 2 != 0) stats.sample_flags_store += 1;
    if (m.cost_flags & 4 != 0) stats.sample_fs += 1;
    if (m.cost_flags & 8 != 0) stats.sample_gs += 1;
}

pub fn noteSampleExit(e: anytype, kind: u8, rip: u64) void {
    if (!enabled) return;
    if (e.exits >= hit_sample) return;
    e.exits +%= 1;
    stats.sample_exits += 1;
    // A module exit exactly at the first link's target means a second edge
    // would have been taken.
    if (kind == kind_done and e.link_t2 != 0 and rip == e.link_t2) {
        e.edge2 +%= 1;
        stats.edge2_sample_exits += 1;
        if (e.edge2 == edge2_probe and !e.edge2_hot) {
            e.edge2_hot = true;
            stats.edge2_ge32 += 1;
            if (edge2_probe * 2 >= e.exits) stats.edge2_half += 1;
            if (edge2_probe * 5 >= e.exits * 4) stats.edge2_80 += 1;
        }
    }
    if (e.exits == hit_sample) stats.sample_done += 1;
}

pub fn endRun(executed: u64, compiled: u64) void {
    if (executed > compiled) stats.interpreted_insns += executed - compiled;
}

fn statsExport(out: [*]u64) callconv(.c) u32 {
    const fields = [_]*const u64{
        &stats.modules,            &stats.compile_fails,      &stats.translated_insns,  &stats.entries,
        &stats.compiled_insns,     &stats.interpreted_insns,  &stats.hb_prefix,         &stats.hb_read,
        &stats.hb_write,           &stats.hb_code,            &stats.stops_irq,         &stats.stops_budget,
        &stats.links,              &stats.sample_blocks,      &stats.sample_hits,       &stats.sample_exits,
        &stats.edge2_sample_exits, &stats.edge2_ge32,         &stats.edge2_half,        &stats.edge2_80,
        &stats.sample_done,        &stats.sample_pro_bytes,   &stats.sample_epi_bytes,  &stats.sample_gpr_loads,
        &stats.sample_gpr_stores,  &stats.sample_xmm_loads,   &stats.sample_xmm_stores, &stats.sample_store_save,
        &stats.sample_flags_load,  &stats.sample_flags_store, &stats.sample_fs,         &stats.sample_gs,
    };
    for (fields, 0..) |p, i| out[i] = p.*;
    return fields.len;
}

comptime {
    if (enabled) {
        @export(&statsExport, .{ .name = "x86_jit_stats" });
        @export(&histExport, .{ .name = "x86_jit_handback_hist" });
        @export(&interpHistExport, .{ .name = "x86_jit_interp_hist" });
        @export(&leadHistExport, .{ .name = "x86_jit_lead_hist" });
        @export(&leadSseHistExport, .{ .name = "x86_jit_lead_sse_hist" });
        @export(&sseNameExport, .{ .name = "x86_jit_sse_name" });
        @export(&whyExport, .{ .name = "x86_jit_why" });
        @export(&opSizeExport, .{ .name = "x86_jit_op_size" });
        @export(&thresholdExport, .{ .name = "x86_jit_threshold" });
        @export(&dbgExport, .{ .name = "x86_jit_dbg" });
        @export(&simdProbeExport, .{ .name = "x86_jit_simd_probe" });
        @export(&scalarEnableExport, .{ .name = "x86_jit_scalar" });
    }
}

const buf_size = 128 * 1024;
const npool = 4096;
const reg_rip = @offsetOf(Regs, "rip");
const reg_eflags = @offsetOf(Regs, "eflags");
const tlb_r_off = jc.priv_off + @offsetOf(@FieldType(Cpu, "priv"), "tlb_r");
const tlb_w_off = jc.priv_off + @offsetOf(@FieldType(Cpu, "priv"), "tlb_w");
const dtlb_mask: u64 = (@typeInfo(@FieldType(@FieldType(Cpu, "priv"), "tlb_r")).array.len - 1) << 4;
/// Write-TLB tag flag: the page holds decoded code (kwemu.zig `code_flag`).
const code_flag: u64 = 1 << 63;

const JitFn = *const fn (x: u64, cpu: u64, irqp: u64, jl: u64) callconv(.c) u64;

/// Per-block JIT metadata, embedded in run.zig's `BEntry` as `jx`.
pub const Meta = extern struct {
    /// Pool entry + 1, 0 = not compiled.
    slot: u32 = 0,
    /// Translated prefix length (instructions, link included).
    len: u8 = 0,
    /// Linked block prefix length.
    link_len: u8 = 0,
    /// Compile countdown; 0 = never compile again.
    warm: u16 = 0,
    /// Linked BEntry pointer and its decode id (0 = no link).
    link: usize = 0,
    link_jid: u32 = 0,
    _pad2: u32 = 0,
    /// x86_64.state.code_epoch when the link was validated.
    link_epoch: u64 = 0,
    /// Per-module state-mask cost (architecture measurement; not codegen).
    pro_bytes: u16 = 0,
    epi_bytes: u16 = 0,
    gpr_load: u8 = 0,
    gpr_store: u8 = 0,
    xmm_load: u8 = 0,
    xmm_store: u8 = 0,
    store_save: u8 = 0,
    /// bit0 flags load, bit1 flags store, bit2 fs, bit3 gs.
    cost_flags: u8 = 0,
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
const l_val = 15;
const l_fs = 16;
const l_gs = 17;
const l_t2 = 18;
const l_pcf = 19;
/// XMM0..15: v128 locals, appended after the i32 local so the integer ABI
/// (0..36) is unchanged. The memory image is Regs.xmm[16][2] (16 bytes).
const l_xmm0 = 37;
const n_xmm = 16;
/// YMM upper 128 bits of XMM0..15, appended after the XMM locals.
const l_ymm0 = l_xmm0 + n_xmm;
/// Scratch v128 used by shuffle-self emitters (not guest state).
const l_vtmp = l_ymm0 + n_xmm;
const l_vtmp2 = l_vtmp + 1;
const l_vtmp3 = l_vtmp2 + 1;
const l_vtmp4 = l_vtmp3 + 1;
const l_vtmp5 = l_vtmp4 + 1;
const l_vtmp6 = l_vtmp5 + 1;
/// Extra v128 scratch for snapshotting a destination table (VPERMT2).
const l_vtmp7 = l_vtmp6 + 1;
const l_vtmp8 = l_vtmp7 + 1;
const l_vtmp9 = l_vtmp8 + 1;
const l_vtmp10 = l_vtmp9 + 1;
/// Opmask k0..k7 as i64 locals, appended after the v128 group.
const l_k0 = l_vtmp10 + 1;
const l_idx = 36; // i32
const n_i64_locals = 32; // locals 4..35

extern "unkernel" fn kw_host_jit_caps() u32;
extern "unkernel" fn kw_host_jit_compile(ptr: [*]const u8, len: usize, slot: u32, flags: u32) i32;
extern "unkernel" fn kw_host_jit_free(slot: u32) void;

var caps: u32 = 0;
var available: bool = false;
/// Host compiles fixed-width SIMD (cap bit 5): v128 locals/instructions may
/// be emitted and Regs.xmm is the backing store.
var simd_ok: bool = false;
/// Host offers env.table; the exact scalar-float helper is called through it.
var table_ok: bool = false;
/// Scalar float via the narrow exact helper (on by default): paired
/// scalar-interpreted -> helper median 0.190 (5.3x). x86_jit_scalar(0)
/// disables it; x86_jit_scalar(1) is the explicit test enabler.
var scalar_float_jit: bool = true;
var threshold: u16 = 16;
/// Set by x86_jit_threshold before kwh_run; init() re-applies it.
var threshold_override: u16 = 0;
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
    threshold = if (threshold_override != 0) threshold_override else if (caps & 4 != 0) 1 else 16;
    for (0..npool) |i| {
        for (i + 1..npool) |j| {
            if (tableSlot(i) == tableSlot(j)) slots_ok = false;
        }
    }
    if (!slots_ok) available = false;
    simd_ok = available and caps & 32 != 0;
    table_ok = available and caps & 16 != 0;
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
        // The pool is smaller than the module working set. This is a live
        // block losing its slot to a newer compile, not the block being
        // retired: arm it so the next entry recompiles instead of parking
        // it at warm == 0 forever (which left it interpreted permanently).
        m.warm = 1;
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
        if (m.warm == 0) {
            dbg_warm0_hits += 1;
            return null;
        }
        if (m.warm > 1) {
            m.warm -= 1;
            return null;
        }
        dbg_compile_try += 1;
        if (!compile(e, m, cpu)) {
            dbg_compile_false += 1;
            return null;
        }
    }
    const u: u64 = m.len;
    if (left < u) return null;
    if (skip_once) {
        skip_once = false;
        if (e.pc == skip_pc) return null;
    }
    const slot = m.slot - 1;
    noteSampleEntry(e);
    stats.entries += 1;
    const irqp: u64 = if (cpu.irq_pending) |p| @intFromPtr(p) else @intFromPtr(&zero_irq);
    return pool[slot](@intFromPtr(regs), @intFromPtr(cpu), irqp, left);
}

pub fn handback(pc: u64) void {
    skip_pc = pc;
    skip_once = true;
}

// ---- wasm emitter ----------------------------------------------------------------

const FlagKind = enum { none, add, sub, logic, shift };

const Emit = struct {
    pos: usize = 0,
    ok: bool = true,
    nest: u32 = 0,
    loop_nest: u32 = 0,
    exit_nest: u32 = 0,
    block_nest: [64]u32 = @splat(0),
    /// Lazy RFLAGS: the last full-flag register ALU op, whose flags are
    /// materialised before a consumer, a partial writer, a hand-back or an
    /// exit. Operands live in l_a/l_b/l_res (no intervening op clobbers
    /// them; see deferFlags).
    pending: FlagKind = .none,
    pending_sz: u8 = 0,
    /// Emitting the caller's last direct call of a linked module: push and
    /// fall through into the linked callee instead of exiting.
    link_call: bool = false,
    /// Instructions retired on the current fallthrough path since the last
    /// exit charge. Charged in bulk at exits instead of once per op.
    ret_pending: u32 = 0,
    /// The current case can fall through to the next case.
    falls: bool = true,
    /// This module imports env.table for the exact scalar-SSE helper, and
    /// the XMM locals that the helper spill/reload must cover.
    table: bool = false,
    xmm_rd: u16 = 0,
    xmm_wr: u16 = 0,
    gpr_rd: u16 = 0,
    gpr_wr: u16 = 0,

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
    /// Fixed-width SIMD opcode: 0xfd prefix + uleb subopcode.
    fn simd(e: *Emit, sub: u32) void {
        e.op(0xfd);
        e.uleb(sub);
    }
    /// Call a kwemu helper (type 0: four i64 args -> i64) through env.table.
    fn callTable(e: *Emit, f: u64) void {
        std.debug.assert(e.table);
        e.k64(f);
        e.op(0x11); // call_indirect
        e.uleb(0); // type 0
        e.uleb(0); // table 0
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
    return 20 + @as(u32, r);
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
    return switch (sz) {
        1 => 0xff,
        2 => 0xffff,
        4 => 0xffff_ffff,
        else => 0xffff_ffff_ffff_ffff,
    };
}

inline fn signBit(sz: u8) u64 {
    return switch (sz) {
        1 => 0x80,
        2 => 0x8000,
        4 => 0x8000_0000,
        else => 0x8000_0000_0000_0000,
    };
}

inline fn sizeAlign(sz: u8) u8 {
    return switch (sz) {
        1 => 0,
        2 => 1,
        4 => 2,
        else => 3,
    };
}

fn loadOp(sz: u8) u8 {
    return switch (sz) {
        1 => W.i64_load8_u,
        2 => W.i64_load16_u,
        4 => W.i64_load32_u,
        else => W.i64_load,
    };
}

fn storeOp(sz: u8) u8 {
    return switch (sz) {
        1 => W.i64_store8,
        2 => W.i64_store16,
        4 => W.i64_store32,
        else => W.i64_store,
    };
}

const arith_mask: u64 = state.CF | state.PF | state.AF | state.ZF | state.SF | state.OF;

inline fn isAh(sz: u8, rex: bool, r: u4) bool {
    return sz == 1 and !rex and r >= 4 and r < 8;
}

/// Push the `sz`-byte value of register `r` (AH/CH/DH/BH included).
fn getReg(e: *Emit, r: u4, sz: u8, rex: bool) void {
    if (isAh(sz, rex, r)) {
        e.get(gprLocal(r - 4));
        e.k64(8);
        e.op(W.i64_shr_u);
        e.k64(0xff);
        e.op(W.i64_and);
        return;
    }
    e.get(gprLocal(r));
    if (sz != 8) {
        e.k64(sizeMask(sz));
        e.op(W.i64_and);
    }
}

/// While emitting the upper 128-bit half of a 256-bit VEX instruction,
/// `xmmLocal` addresses the ymm_hi v128 locals instead of the XMM locals.
/// Reset to false outside that emission.
var lane_hi: bool = false;

/// XMM0..15 live in v128 locals 37..52; the memory image is
/// Regs.xmm[16][2]u64 (16 bytes per register). In high-lane mode the same
/// index names the ymm_hi local.
inline fn xmmLocal(i: u4) u32 {
    const base: u32 = if (lane_hi) l_ymm0 else l_xmm0;
    return base + @as(u32, i);
}

inline fn xmmOff(i: u4) u64 {
    return @offsetOf(Regs, "xmm") + @as(u64, i) * 16;
}

fn getXmm(e: *Emit, i: u4) void {
    e.get(l_x);
    e.op(0xfd);
    e.uleb(0x00); // v128.load
    e.uleb(0);
    e.uleb(xmmOff(i));
    e.set(xmmLocal(i));
}

fn setXmm(e: *Emit, i: u4) void {
    e.get(l_x);
    e.get(xmmLocal(i));
    e.op(0xfd);
    e.uleb(0x0b); // v128.store
    e.uleb(0);
    e.uleb(xmmOff(i));
}

inline fn ymmLocal(i: u4) u32 {
    return @as(u32, l_ymm0) + @as(u32, i);
}

inline fn ymmOff(i: u4) u64 {
    return @offsetOf(Regs, "ymm_hi") + @as(u64, i) * 16;
}

fn getYmm(e: *Emit, i: u4) void {
    e.get(l_x);
    e.op(0xfd);
    e.uleb(0x00);
    e.uleb(0);
    e.uleb(ymmOff(i));
    e.set(ymmLocal(i));
}

fn setYmm(e: *Emit, i: u4) void {
    e.get(l_x);
    e.get(ymmLocal(i));
    e.op(0xfd);
    e.uleb(0x0b);
    e.uleb(0);
    e.uleb(ymmOff(i));
}

inline fn kLocal(i: u3) u32 {
    return @as(u32, l_k0) + @as(u32, i);
}

inline fn kOff(i: u3) u64 {
    return @offsetOf(Regs, "k") + @as(u64, i) * 8;
}

fn getK(e: *Emit, i: u3) void {
    e.get(l_x);
    e.mem(W.i64_load, 3, kOff(i));
    e.set(kLocal(i));
}

fn setK(e: *Emit, i: u3) void {
    e.get(l_x);
    e.get(kLocal(i));
    e.mem(W.i64_store, 3, kOff(i));
}

fn zeroV128Local(e: *Emit, local: u32) void {
    e.op(0xfd);
    e.uleb(0x0c);
    e.ops(&zero16);
    e.set(local);
}

/// Pop the value on the stack into register `r` with x86 write semantics
/// (8/16-bit partial writes keep the rest, 32-bit writes zero-extend).
fn setReg(e: *Emit, r: u4, sz: u8, rex: bool) void {
    if (sz == 8) {
        e.set(gprLocal(r));
        return;
    }
    if (sz == 4) {
        e.k64(0xffff_ffff);
        e.op(W.i64_and);
        e.set(gprLocal(r));
        return;
    }
    const m = sizeMask(sz);
    if (isAh(sz, rex, r)) {
        e.k64(0xff);
        e.op(W.i64_and);
        e.k64(8);
        e.op(W.i64_shl);
        const base = gprLocal(r - 4);
        e.get(base);
        e.k64(~@as(u64, 0xff00));
        e.op(W.i64_and);
        e.op(W.i64_or);
        e.set(base);
        return;
    }
    e.k64(m);
    e.op(W.i64_and);
    e.get(gprLocal(r));
    e.k64(~m);
    e.op(W.i64_and);
    e.op(W.i64_or);
    e.set(gprLocal(r));
}

// ---- supported subset ------------------------------------------------------------

/// EVEX instruction the experimental JIT can translate: 128/256/512,
/// registers 0..15 only (the XMM/YMM locals cover the low two 128-bit
/// quarters; quarters 2/3 use the ABI's zmm_hi256/zmm_hi384 words), no
/// memory broadcast/SAE.
fn evexJitOk(ins: *const Insn) bool {
    // Vector registers 0..31 are supported (0..15 use XMM/YMM locals,
    // 16..31 the ABI's zmm16_lo/hi + zmm_hi256/384 words). GPR-source
    // forms check their own rm separately.
    if (!ins.evex or ins.evex_ll > 2) return false;
    // {1toN} broadcast is only translated for the memory form.
    if (ins.evex_b and !ins.mem) return false;
    return true;
}

fn idOk(ins: *const Insn) bool {
    return ins.opsz == 1 or ins.opsz == 2 or ins.opsz == 4 or ins.opsz == 8;
}

/// Whether the instruction is translated. Conservative: anything not in the
/// subset keeps the block (or the rest of it) interpreted.
pub fn supported(ins: *const Insn) bool {
    return switch (ins.op) {
        .nop, .endbr, .pause => true,
        .bswap => (ins.opsz == 4 or ins.opsz == 8) and !ins.mem,
        .mov => blk: {
            if (ins.cc != 0 or !idOk(ins)) break :blk false;
            if (ins.mem) break :blk ins.form == 0 or ins.form == 1 or ins.form == 2 or ins.form == 3 or ins.form == 0xc6;
            switch (ins.form) {
                0, 1, 2, 3, 0xb0, 0xb8, 0xc6 => break :blk true,
                else => break :blk false,
            }
        },
        .lea => (ins.opsz == 4 or ins.opsz == 8) and ins.mem and !(ins.addr32 and ins.rip_rel),
        .movzx, .movsx, .movsxd => blk: {
            const ssz: u8 = if (ins.op == .movsxd) 4 else ins.src_sz;
            if (ins.op != .movsxd and ssz != 1 and ssz != 2 and ssz != 4) break :blk false;
            break :blk (ins.opsz == 4 or ins.opsz == 8) and !isAh(ins.opsz, ins.pfx.rex != 0, ins.reg);
        },
        .add, .sub, .adc, .sbb, .and_, .or_, .xor_, .cmp => idOk(ins) and switch (ins.form) {
            0, 1, 2, 3, 0x10, 0x11 => true,
            else => false,
        },
        .test_ => idOk(ins),
        .inc, .dec, .neg, .not => idOk(ins),
        .imul => (ins.opsz == 4 or ins.opsz == 8) and (ins.form == 2 or ins.form == 3),
        .cmpxchg => idOk(ins),
        .bsf, .bsr, .tzcnt, .lzcnt, .popcnt => ins.opsz == 4 or ins.opsz == 8,
        .shl, .shr, .sar => blk: {
            if (ins.opsz == 4 or ins.opsz == 8) break :blk ins.form == 0 or ins.form == 1;
            if (ins.opsz != 1 and ins.opsz != 2) break :blk false;
            // 8/16-bit: only an immediate count below the width (the
            // runtime count >= width paths are handed back).
            const bits: u8 = ins.opsz * 8;
            if (ins.form != 0) break :blk false;
            break :blk (ins.imm & 31) < bits;
        },
        .rol, .ror => (ins.opsz == 4 or ins.opsz == 8) and (ins.form == 0 or ins.form == 1),
        .cmovcc => (ins.opsz == 4 or ins.opsz == 8) and !isAh(ins.opsz, ins.pfx.rex != 0, ins.reg),
        .setcc => ins.opsz == 1,
        .jmp => !ins.pfx.opsz16,
        .jcc => true,
        .call => !ins.pfx.opsz16,
        .ret => ins.imm == 0,
        .leave => true,
        .push => ins.opsz == 8 and switch (ins.form) {
            0x50, 0x68 => true,
            0xff => !ins.mem,
            else => false,
        },
        .pop => ins.opsz == 8 and ins.form == 0x58 and !ins.mem,
        .crc32 => true,
        .sse => blk: {
            if (!simd_ok) break :blk false;
            break :blk switch (ins.sse) {
                .movups, .movupd, .movdqu, .movaps, .movapd, .movdqa, .pxor, .movss, .movsd, .paddb, .paddw, .paddd, .paddq, .psubb, .psubw, .psubd, .psubq, .pand, .por, .pcmpeqb, .pcmpeqw, .pcmpeqd, .pcmpgtb, .pcmpgtw, .pcmpgtd, .punpcklbw, .punpcklwd, .punpckldq, .punpcklqdq, .punpckhbw, .punpckhwd, .punpckhdq, .punpckhqdq, .pshufd, .pshuflw, .pshufhw, .pshufb, .pminub, .pmaxub, .pminsw, .pmaxsw, .paddusb, .paddsw, .psubusb, .psubsw, .packsswb, .packuswb, .packssdw, .packusdw, .pmullw, .pmuludq, .pmaddwd, .shufps => true,
                .psllw, .pslld, .psllq, .psrlw, .psrld, .psrlq, .psraw, .psrad => true,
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
                .pabsb,
                .pabsw,
                .pabsd,
                .palignr,
                .pblendvb,
                .pblendw,
                .ptest,
                .pmulld,
                .pmuldq,
                .pcmpeqq,
                .pcmpgtq,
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
                => true,
                .addss, .subss, .mulss, .divss, .sqrtss, .minss, .maxss, .roundss, .cvtsi2ss, .cvttss2si, .cvtss2si, .cvtss2sd, .cvtsd2ss => table_ok and scalar_float_jit,
                .andps, .andnps, .orps, .xorps => true,
                .lddqu => ins.mem,
                else => false,
            };
        },
        .avx => blk: {
            if (!simd_ok) break :blk false;
            const sub: decode.Avx = @enumFromInt(ins.aux);
            break :blk switch (sub) {
                .vzeroupper,
                .vzeroall,
                .vmovups_load,
                .vmovups_store,
                .vmovupd_load,
                .vmovupd_store,
                .vmovaps_load,
                .vmovaps_store,
                .vmovapd_load,
                .vmovapd_store,
                .vmovdqu_load,
                .vmovdqu_store,
                .vmovdqa_load,
                .vmovdqa_store,
                .vpaddb,
                .vpaddw,
                .vpaddd,
                .vpaddq,
                .vpsubb,
                .vpsubw,
                .vpsubd,
                .vpsubq,
                .vpshufb,
                .vpshufd,
                .vperm2i128,
                .vinsertf128,
                .vinserti128,
                .vextractf128,
                .vextracti128,
                .vbroadcastss,
                .vpbroadcastb,
                .vpand,
                .vpor,
                .vpxor,
                .vpandn,
                .vandps,
                .vandnps,
                .vorps,
                .vxorps,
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
                .vpminub,
                .vpminsb,
                .vpminsw,
                .vpminuw,
                .vpminsd,
                .vpminud,
                .vpmaxub,
                .vpmaxsb,
                .vpmaxsw,
                .vpmaxuw,
                .vpmaxsd,
                .vpmaxud,
                .vpavgb,
                .vpavgw,
                .vpmullw,
                .vpmulld,
                .vpmuludq,
                .vpmuldq,
                .vpmaddwd,
                .vpmaddubsw,
                .vpabsb,
                .vpabsw,
                .vpabsd,
                .vpacksswb,
                .vpackuswb,
                .vpackssdw,
                .vpackusdw,
                .vpunpcklbw,
                .vpunpckhbw,
                .vpunpcklwd,
                .vpunpckhwd,
                .vpunpckldq,
                .vpunpckhdq,
                .vpunpcklqdq,
                .vpunpckhqdq,
                .vpsllw,
                .vpsrlw,
                .vpsraw,
                .vpslld,
                .vpsrld,
                .vpsrad,
                .vpsllq,
                .vpsrlq,
                .vpslldq,
                .vpsrldq,
                .vpbroadcastw,
                .vpbroadcastd,
                .vpbroadcastq,
                .vbroadcastsd,
                .vbroadcastf128,
                .vbroadcasti128,
                .vblendps,
                .vblendpd,
                .vpblendd,
                .vpblendvb,
                .vblendvps,
                .vblendvpd,
                .vshufpd,
                .vpermilps,
                .vpermilpd,
                .vpermq,
                .vpermpd,
                .vperm2f128,
                .vmovntps,
                .vmovntpd,
                .vmovntdq,
                .vmovntdqa,
                .vptest,
                .vpmovmskb,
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
                .vpermd,
                .vpermps,
                .vpmulhw,
                .vpmulhuw,
                .vpmulhrsw,
                .vpsadbw,
                .vmaskmovps_load,
                .vmaskmovps_store,
                .vmaskmovpd_load,
                .vmaskmovpd_store,
                .vpmaskmovd_load,
                .vpmaskmovd_store,
                .vpmaskmovq_load,
                .vpmaskmovq_store,
                .vmaskmovdqu,
                .vpshufhw,
                .vpshuflw,
                .vpalignr,
                .vpblendw,
                .vphaddw,
                .vphaddd,
                .vphaddsw,
                .vphsubw,
                .vphsubd,
                .vphsubsw,
                .vpsignb,
                .vpsignw,
                .vpsignd,
                .vshufps,
                => true,
                .evex_int => evexJitOk(ins) and ins.form <= 9,
                .evex_fp => evexJitOk(ins) and ins.form >= 12 and ins.form <= 19,
                .evex_cmpk => evexJitOk(ins) and
                    (ins.form <= 3 or (ins.form >= 10 and ins.form <= 14) or
                        (ins.form >= 15 and ins.form <= 21) or
                        (ins.form >= 22 and ins.form <= 25)),
                .evex_mov_load, .evex_mov_store => evexJitOk(ins) and ins.form <= 7 and !ins.evex_b,
                else => false,
            };
        },
        .evex2 => blk: {
            if (!simd_ok) break :blk false;
            const sub: decode.Evex2 = @enumFromInt(ins.aux);
            break :blk switch (sub) {
                .bcast => evexJitOk(ins) and
                    (ins.form <= 3 or
                        ((ins.form == 4 or ins.form == 5) and ins.evex_rm < 8) or
                        (ins.form >= 6 and (ins.mem or ins.evex_rm < 16))),
                .perm => evexJitOk(ins) and ins.form <= 21,
                .permi2 => evexJitOk(ins) and ins.form <= 11,
                .permw => evexJitOk(ins) and ins.form == 0,
                .pshufb => evexJitOk(ins) and ins.form == 0,
                .pmovm => evexJitOk(ins) and ins.evex_rm < 8 and ins.form <= 3,
                .fpclass => evexJitOk(ins) and ins.evex_reg < 8,
                .range => evexJitOk(ins),
                .gather, .scatter => evexJitOk(ins) and ins.evex_mask != 0,
                .blendm => evexJitOk(ins) and
                    (ins.evex_mask != 0 or ins.evex_zero == false) and
                    (!ins.mem or ins.form <= 3 or !ins.evex_b),
                .shuf => evexJitOk(ins) and ins.form <= 1,
                .expand, .compress => evexJitOk(ins) and ins.form <= 3,
                .shifti => evexJitOk(ins),
                .shiftr => evexJitOk(ins),
                .shiftv => evexJitOk(ins),
                .ternlog => evexJitOk(ins),
                .abs_ => evexJitOk(ins),
                .sat => evexJitOk(ins),
                .lzcnt => evexJitOk(ins),
                .conflict => evexJitOk(ins),
                .pshufd => evexJitOk(ins),
                .pmovext, .pmovn, .bwnarrow, .madd, .bwimm, .bwbin, .dbpsad => evexJitOk(ins),
                else => false,
            };
        },
        else => false,
    };
}

/// Mark the GPR a decoded register operand names. AH/CH/DH/BH are encoded
/// as 4..7 without REX; the actual register is the low byte of RAX..RBX.
fn markGpr(gprs: *u16, ins: *const Insn, r: u4, src8: bool) void {
    var rr = r;
    if (ins.pfx.rex == 0) {
        if (ins.opsz == 1 and r >= 4) {
            rr = r - 4;
        } else if (src8 and ins.src_sz == 1 and r >= 4) {
            rr = r - 4;
        }
    }
    gprs.* |= @as(u16, 1) << rr;
}

/// Conservative set of GPRs the instruction writes. Over-approximating is
/// safe (a redundant store); under-approximating is not. Used for the
/// per-entry cost measurement and a future store-mask split.
fn markWritten(w: *u16, ins: *const Insn) void {
    var mark_rm = false;
    var mark_reg = false;
    var mark_rax = false;
    switch (ins.op) {
        .mov => switch (ins.form) {
            0, 1 => mark_rm = true,
            2, 3 => mark_reg = true,
            0xb0, 0xb8 => mark_rm = true,
            0xc6 => mark_rm = true,
            else => {
                mark_reg = true;
                mark_rm = true;
            },
        },
        .movzx, .movsx, .movsxd, .lea, .crc32 => mark_reg = true,
        .add, .sub, .and_, .or_, .xor_, .adc, .sbb => {
            if (ins.form == 0x11) {
                mark_rax = true;
            } else if (ins.form == 2 or ins.form == 3) {
                mark_reg = true;
            } else {
                mark_rm = true;
            }
        },
        .cmp, .test_ => {},
        .inc, .dec, .neg, .not => mark_rm = true,
        .imul, .bsf, .bsr, .tzcnt, .lzcnt, .popcnt, .cmovcc => mark_reg = true,
        .shl, .shr, .sar, .rol, .ror => mark_rm = true,
        .setcc, .bswap => mark_rm = true,
        .cmpxchg => {
            mark_reg = true;
            mark_rax = true;
        },
        .pop => mark_rm = true,
        .push, .leave, .call, .ret, .jmp, .jcc, .nop, .endbr, .pause, .sse => {},
        else => {
            if (ins.has_modrm) {
                mark_reg = true;
                mark_rm = true;
            }
        },
    }
    if (mark_reg) markGpr(w, ins, ins.reg, false);
    if (mark_rm and !ins.mem) markGpr(w, ins, ins.rm, false);
    if (mark_rax) markGpr(w, ins, 0, false);
    switch (ins.op) {
        .push, .pop, .call, .ret, .leave => markGpr(w, ins, 4, false),
        else => {},
    }
    if (ins.op == .leave) markGpr(w, ins, 5, false);
}

/// Target pc of a block whose last instruction is a direct call or jmp.
pub fn linkTarget(e: anytype) ?u64 {
    if (e.n == 0) return null;
    const k: usize = e.n - 1;
    const ins = &e.ins[k].ins;
    if (ins.has_modrm or ins.pfx.opsz16) return null;
    switch (ins.op) {
        .call, .jmp => return e.pc +% e.ins[k].off +% e.ins[k].len +% ins.imm,
        else => return null,
    }
}

/// Prefix length of a linked successor: its supported prefix (which may
/// branch, loop or call), or null if it starts unsupported.
pub fn linkPrefix(p: anytype) ?usize {
    var i: usize = 0;
    while (i < p.n and supported(&p.ins[i].ins)) i += 1;
    return if (i == 0) null else i;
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

fn updateFlags(e: *Emit, mask: u64) void {
    e.get(l_flags);
    e.k64(~mask);
    e.op(W.i64_and);
    e.get(l_t0);
    e.op(W.i64_or);
    e.set(l_flags);
}

/// ADC/SBB: result and flags with the incoming CF. l_a/l_b are the
/// operands; l_res is written.
fn emitFlagsCarry(e: *Emit, sz: u8, add: bool) void {
    const m = sizeMask(sz);
    const sb = signBit(sz);
    // incoming carry in l_t0 (0 or 1)
    e.get(l_flags);
    e.k64(state.CF);
    e.op(W.i64_and);
    e.set(l_t0);
    if (add) {
        e.get(l_a);
        e.get(l_b);
        e.op(W.i64_add);
        e.set(l_t1);
        if (sz == 8) {
            e.get(l_t1);
            e.get(l_a);
            e.op(W.i64_lt_u);
        } else {
            e.get(l_t1);
            e.k64(m);
            e.op(W.i64_gt_u);
        }
        e.op(W.i64_ext_u);
        e.set(l_t2);
        e.get(l_t1);
        e.get(l_t0);
        e.op(W.i64_add);
        e.set(l_res);
        // second carry: s2 < s1
        e.get(l_res);
        e.get(l_t1);
        e.op(W.i64_lt_u);
        e.op(W.i64_ext_u);
        e.get(l_t2);
        e.op(W.i64_or);
        e.set(l_t2);
        e.get(l_res);
        e.k64(m);
        e.op(W.i64_and);
        e.set(l_res);
    } else {
        e.get(l_a);
        e.get(l_b);
        e.op(W.i64_sub);
        e.set(l_t1);
        e.get(l_a);
        e.get(l_b);
        e.op(W.i64_lt_u);
        e.op(W.i64_ext_u);
        e.set(l_t2);
        e.get(l_t1);
        e.get(l_t0);
        e.op(W.i64_sub);
        e.set(l_res);
        e.get(l_t1);
        e.get(l_t0);
        e.op(W.i64_lt_u);
        e.op(W.i64_ext_u);
        e.get(l_t2);
        e.op(W.i64_or);
        e.set(l_t2);
        e.get(l_res);
        e.k64(m);
        e.op(W.i64_and);
        e.set(l_res);
    }
    e.k64(0);
    e.set(l_t0);
    e.get(l_t2);
    e.op(W.i64_eqz);
    e.op(W.i32_eqz);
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
    updateFlags(e, arith_mask);
}

/// Materialise deferred RFLAGS for the pending full-flag register op.
fn materialize(e: *Emit) void {
    switch (e.pending) {
        .none => {},
        .add => emitFlags(e, e.pending_sz, true),
        .sub => emitFlags(e, e.pending_sz, false),
        .logic => emitFlagsLogic(e, e.pending_sz),
        .shift => {
            e.k64(0);
            e.set(l_t0);
            e.get(l_pcf);
            e.op(W.i32_wrap);
            flagOr(e, state.CF);
            e.get(l_t2);
            e.op(W.i32_wrap);
            flagOr(e, state.OF);
            e.get(l_res);
            e.k64(0xff);
            e.op(W.i64_and);
            e.op(W.i64_popcnt);
            e.k64(1);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            flagOr(e, state.PF);
            e.get(l_res);
            e.op(W.i64_eqz);
            flagOr(e, state.ZF);
            e.get(l_res);
            e.k64(signBit(e.pending_sz));
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
            flagOr(e, state.SF);
            updateFlags(e, arith_mask);
        },
    }
    e.pending = .none;
}

/// Materialise only the incoming CF from the pending full-flag op. Used
/// before register-only ADC/SBB/INC/DEC, which overwrite every other flag;
/// a memory form keeps the full materialisation so a fault/hand-back sees
/// the exact pre-instruction flags.
fn materializeCF(e: *Emit) void {
    switch (e.pending) {
        .none => return,
        .add => {
            if (e.pending_sz == 8) {
                e.get(l_res);
                e.get(l_a);
                e.op(W.i64_lt_u);
            } else {
                e.get(l_t1);
                e.k64(sizeMask(e.pending_sz));
                e.op(W.i64_gt_u);
            }
        },
        .sub => {
            e.get(l_a);
            e.get(l_b);
            e.op(W.i64_lt_u);
        },
        .logic => e.k32(0),
        .shift => {
            e.get(l_pcf);
            e.op(W.i32_wrap);
        },
    }
    e.k64(0);
    e.set(l_t0);
    flagOr(e, state.CF);
    updateFlags(e, state.CF);
    e.pending = .none;
}

/// CF = OF = AF = 0; ZF, SF, PF from l_res (logical ops and TEST).
fn emitFlagsLogic(e: *Emit, sz: u8) void {
    e.k64(0);
    e.set(l_t0);
    e.get(l_res);
    e.k64(0xff);
    e.op(W.i64_and);
    e.op(W.i64_popcnt);
    e.k64(1);
    e.op(W.i64_and);
    e.op(W.i64_eqz);
    flagOr(e, state.PF);
    e.get(l_res);
    e.op(W.i64_eqz);
    flagOr(e, state.ZF);
    e.get(l_res);
    e.k64(signBit(sz));
    e.op(W.i64_and);
    e.op(W.i64_eqz);
    e.op(W.i32_eqz);
    flagOr(e, state.SF);
    updateFlags(e, arith_mask);
}

/// INC/DEC: CF is preserved; OF, AF, SF, ZF, PF from l_a/l_res.
fn emitFlagsIncDec(e: *Emit, sz: u8, dec: bool) void {
    const sb = signBit(sz);
    e.k64(0);
    e.set(l_t0);
    e.get(l_res);
    e.k64(0xff);
    e.op(W.i64_and);
    e.op(W.i64_popcnt);
    e.k64(1);
    e.op(W.i64_and);
    e.op(W.i64_eqz);
    flagOr(e, state.PF);
    e.get(l_a);
    e.k64(1);
    e.op(W.i64_xor);
    e.get(l_res);
    e.op(W.i64_xor);
    e.k64(0x10);
    e.op(W.i64_and);
    e.op(W.i64_eqz);
    e.op(W.i32_eqz);
    flagOr(e, state.AF);
    e.get(l_res);
    e.op(W.i64_eqz);
    flagOr(e, state.ZF);
    e.get(l_res);
    e.k64(sb);
    e.op(W.i64_and);
    e.op(W.i64_eqz);
    e.op(W.i32_eqz);
    flagOr(e, state.SF);
    if (dec) {
        e.get(l_a);
        e.k64(sb);
        e.op(W.i64_and);
        e.k64(sb);
        e.op(W.i64_eq);
    } else {
        e.get(l_res);
        e.k64(sb);
        e.op(W.i64_and);
        e.k64(sb);
        e.op(W.i64_eq);
    }
    flagOr(e, state.OF);
    updateFlags(e, state.OF | state.AF | state.ZF | state.SF | state.PF);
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

fn handBack(e: *Emit, pc: u64, reason: u64) void {
    materialize(e);
    charge(e, @as(u64, e.ret_pending));
    e.k64(pc);
    e.set(l_npc);
    e.k64(reason);
    e.set(l_kind);
    e.brExit();
}

/// Data-TLB read fast path for `size` bytes at the address in l_va.
fn tlbRead(e: *Emit, pc: u64, size: u8) void {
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
    handBack(e, pc, kind_hb_read);
    e.close();
}

/// Write-TLB fast path for `size` bytes at l_va; also rejects pages holding
/// decoded code. No store happens here, so it can run before flags/value
/// updates (fault-before-write).
fn tlbWriteCheck(e: *Emit, pc: u64, size: u8) void {
    e.get(l_cpu);
    e.get(l_va);
    e.k64(8);
    e.op(W.i64_shr_u);
    e.k64(dtlb_mask);
    e.op(W.i64_and);
    e.op(W.i64_add);
    e.tee(l_e);
    e.mem(W.i64_load, 3, tlb_w_off);
    e.get(l_va);
    if (size > 1) {
        e.k64(size - 1);
        e.op(W.i64_add);
    }
    e.k64(12);
    e.op(W.i64_shr_u);
    e.op(W.i64_ne);
    e.open(W.@"if", W.void_t);
    // A code page's tag is vpn | code_flag, so this one compare also sends
    // stores into decoded code to the interpreter/SMC slow path.
    handBack(e, pc, kind_hb_write);
    e.close();
}

/// Push the effective address of an instruction's memory operand.
fn emitEa(e: *Emit, ins: *const Insn, next: u64, with_seg: bool) void {
    if (ins.rip_rel) {
        e.k64(next +% @as(u64, @bitCast(ins.disp)));
    } else {
        if (ins.has_base) e.get(gprLocal(ins.base)) else e.k64(0);
        if (ins.has_index) {
            e.get(gprLocal(ins.index));
            if (ins.scale != 0) {
                e.k64(ins.scale);
                e.op(W.i64_shl);
            }
            e.op(W.i64_add);
        }
        if (ins.disp != 0) {
            e.k64(@bitCast(ins.disp));
            e.op(W.i64_add);
        }
    }
    if (ins.addr32) {
        e.k64(0xffff_ffff);
        e.op(W.i64_and);
    }
    if (with_seg and ins.pfx.seg == 0x64) {
        e.get(l_fs);
        e.op(W.i64_add);
    } else if (with_seg and ins.pfx.seg == 0x65) {
        e.get(l_gs);
        e.op(W.i64_add);
    }
}

/// Load `size` bytes at l_va (after tlbRead); leaves the value on the stack.
fn memLoad(e: *Emit, size: u8) void {
    e.get(l_e);
    e.mem(W.i64_load, 3, tlb_r_off + 8);
    e.get(l_va);
    e.op(W.i64_add);
    e.mem(loadOp(size), sizeAlign(size), 0);
}

/// 16-byte fast-path load: 0xfd 0x00 v128.load, unaligned-safe.
fn memLoad128(e: *Emit) void {
    e.get(l_e);
    e.mem(W.i64_load, 3, tlb_r_off + 8);
    e.get(l_va);
    e.op(W.i64_add);
    e.op(0xfd);
    e.uleb(0x00);
    e.uleb(0);
    e.uleb(0);
}

/// 16-byte fast-path store of the v128 local `src` to l_va (after
/// tlbWriteCheck).
fn memStore128L(e: *Emit, src: u32) void {
    e.get(l_e);
    e.mem(W.i64_load, 3, tlb_w_off + 8);
    e.get(l_va);
    e.op(W.i64_add);
    e.get(src);
    e.op(0xfd);
    e.uleb(0x0b);
    e.uleb(0);
    e.uleb(0);
}

/// 16-byte fast-path store of XMM `src` to l_va (after tlbWriteCheck).
fn memStore128(e: *Emit, src: u4) void {
    memStore128L(e, xmmLocal(src));
}

/// Store l_val to l_va (after tlbWriteCheck).
fn memStore(e: *Emit, size: u8) void {
    e.get(l_e);
    e.mem(W.i64_load, 3, tlb_w_off + 8);
    e.get(l_va);
    e.op(W.i64_add);
    e.get(l_val);
    e.mem(storeOp(size), sizeAlign(size), 0);
}

/// Add n retired instructions to the module's count. Used at exits (and on
/// the fallthrough edge into a branch-target join) instead of per op.
fn charge(e: *Emit, n: u64) void {
    if (n == 0) return;
    e.get(l_ret);
    e.k64(n);
    e.op(W.i64_add);
    e.set(l_ret);
}

// ---- branch ----------------------------------------------------------------------

/// Stop before the next iteration at `pc`: a backward branch may target an
/// instruction after the block's first one (a prologue outside the loop),
/// so re-entering the block start would re-execute instructions that are
/// not part of the loop.
fn stopAt(e: *Emit, pc: u64) void {
    e.k64(pc);
    e.set(l_npc);
    e.k64(kind_stop);
    e.set(l_kind);
    e.brExit();
}

fn backEdgeCheck(e: *Emit, pc: u64, u: u64) void {
    // jl -= u; if jl < u stop. jl is the mutable parameter.
    e.get(l_jl);
    e.k64(u);
    e.op(W.i64_sub);
    e.tee(l_jl);
    e.k64(u);
    e.op(W.i64_lt_u);
    e.open(W.@"if", W.void_t);
    stopAt(e, pc);
    e.close();
    // An interrupt pending at the back edge stops before the next iteration.
    e.get(l_irq);
    e.mem(W.i32_load, 2, 0);
    e.open(W.@"if", W.void_t);
    stopAt(e, pc);
    e.close();
}

fn emitBranch(e: *Emit, ctx: anytype, k: usize, target: u64, next: u64) void {
    if (target == next) return;
    charge(e, @as(u64, e.ret_pending) + 1);
    if (ctx.find(target)) |t| {
        if (t > k) {
            e.brTo(e.block_nest[t]);
        } else {
            backEdgeCheck(e, target, ctx.n);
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

fn readRm(e: *Emit, ins: *const Insn, pc: u64, next: u64, sz: u8) void {
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, sz);
        memLoad(e, sz);
    } else {
        getReg(e, ins.rm, sz, ins.pfx.rex != 0);
    }
}

fn signExtend(e: *Emit, bits: u8) void {
    const sh = 64 - @as(u32, bits);
    e.k64(sh);
    e.op(W.i64_shl);
    e.k64(sh);
    e.op(W.i64_shr_s);
}

/// MOVAPS/MOVAPD/MOVDQA memory forms require 16-byte alignment. A
/// misaligned address hands back before any state change; the interpreter
/// re-executes the op and raises the exact #GP. The kind only selects the
/// hand-back bucket (load vs store).
fn sseAlignCheck(e: *Emit, pc: u64, is_store: bool) void {
    e.get(l_va);
    e.k64(15);
    e.op(W.i64_and);
    e.k64(0);
    e.op(W.i64_ne);
    e.open(W.@"if", W.void_t);
    handBack(e, pc, if (is_store) kind_hb_write else kind_hb_read);
    e.close();
}

const zero16 = [16]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };

fn emitSseBinary(e: *Emit, ins: *const Insn, pc: u64, next: u64, sub: u32) void {
    e.get(xmmLocal(ins.reg));
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
    } else e.get(xmmLocal(ins.rm));
    e.op(0xfd);
    e.uleb(sub);
    e.set(xmmLocal(ins.reg));
}

/// SSE ANDNPS/ANDNPD: dst = ~dst & src. Wasm `v128.andnot` is a & ~b, so
/// push the source first and the destination second.
fn emitSseAndn(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
    } else e.get(xmmLocal(ins.rm));
    e.get(xmmLocal(ins.reg));
    e.op(0xfd);
    e.uleb(0x4f);
    e.set(xmmLocal(ins.reg));
}

fn emitSseShuffle(e: *Emit, ins: *const Insn, pc: u64, next: u64, mask: [16]u8) void {
    e.get(xmmLocal(ins.reg));
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
    } else e.get(xmmLocal(ins.rm));
    e.op(0xfd);
    e.uleb(0x0d); // i8x16.shuffle
    e.ops(&mask);
    e.set(xmmLocal(ins.reg));
}

fn emitSseShuffleSelf(e: *Emit, ins: *const Insn, pc: u64, next: u64, mask: [16]u8) void {
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
        e.tee(l_vtmp);
        e.get(l_vtmp);
    } else {
        e.get(xmmLocal(ins.rm));
        e.get(xmmLocal(ins.rm));
    }
    e.op(0xfd);
    e.uleb(0x0d);
    e.ops(&mask);
    e.set(xmmLocal(ins.reg));
}

fn emitSseShiftImm(e: *Emit, ins: *const Insn, width: u8, sub: u32, sar_sub: u32, sar: bool) void {
    const dst = ins.rm;
    const count: u8 = @truncate(ins.imm & 0x7f);
    if (count >= width) {
        if (sar) {
            e.get(xmmLocal(dst));
            e.k32(@intCast(width - 1));
            e.op(0xfd);
            e.uleb(sar_sub);
        } else {
            e.op(0xfd);
            e.uleb(0x0c); // v128.const zero
            e.ops(&zero16);
        }
        e.set(xmmLocal(dst));
    } else {
        e.get(xmmLocal(dst));
        e.k32(count);
        e.op(0xfd);
        e.uleb(if (sar) sar_sub else sub);
        e.set(xmmLocal(dst));
    }
}

fn pshufdMask(imm: u8) [16]u8 {
    var m: [16]u8 = undefined;
    for (0..4) |i| {
        const sel = (imm >> @intCast(2 * i)) & 3;
        for (0..4) |k| m[4 * i + k] = @intCast(4 * sel + k);
    }
    return m;
}

fn pshuflwMask(imm: u8) [16]u8 {
    var m: [16]u8 = undefined;
    for (0..4) |i| {
        const sel = (imm >> @intCast(2 * i)) & 3;
        m[2 * i] = @intCast(2 * sel);
        m[2 * i + 1] = @intCast(2 * sel + 1);
    }
    for (0..8) |i| m[8 + i] = @intCast(8 + i);
    return m;
}

fn pshufhwMask(imm: u8) [16]u8 {
    var m: [16]u8 = undefined;
    for (0..8) |i| m[i] = @intCast(i);
    for (0..4) |i| {
        const sel = (imm >> @intCast(2 * i)) & 3;
        m[8 + 2 * i] = @intCast(8 + 2 * sel);
        m[8 + 2 * i + 1] = @intCast(8 + 2 * sel + 1);
    }
    return m;
}

fn unpackMask(sse: @TypeOf(@as(Insn, undefined).sse)) [16]u8 {
    return switch (sse) {
        .punpcklbw => .{ 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23 },
        .punpckhbw => .{ 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31 },
        .punpcklwd => .{ 0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23 },
        .punpckhwd => .{ 8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31 },
        .punpckldq => .{ 0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23 },
        .punpckhdq => .{ 8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31 },
        .punpcklqdq => .{ 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23 },
        else => .{ 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31 },
    };
}

fn emitSseMovScalar(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const sz: u8 = if (ins.sse == .movss) 4 else 8;
    if (ins.aux == 1) {
        // store: source = XMM[reg]
        if (ins.mem) {
            emitEa(e, ins, next, true);
            e.set(l_va);
            tlbWriteCheck(e, pc, sz);
            e.get(xmmLocal(ins.reg));
            if (sz == 4) {
                e.op(0xfd);
                e.uleb(0x1b); // i32x4.extract_lane
                e.op(0);
                e.op(W.i64_ext_u);
            } else {
                e.op(0xfd);
                e.uleb(0x1d); // i64x2.extract_lane
                e.op(0);
            }
            e.set(l_val);
            memStore(e, sz);
        } else {
            e.get(xmmLocal(ins.rm));
            e.get(xmmLocal(ins.reg));
            if (sz == 4) {
                e.op(0xfd);
                e.uleb(0x1b);
                e.op(0);
                e.op(0xfd);
                e.uleb(0x1c);
                e.op(0); // replace i32 lane 0
            } else {
                e.op(0xfd);
                e.uleb(0x1d);
                e.op(0);
                e.op(0xfd);
                e.uleb(0x1e);
                e.op(0); // replace i64 lane 0
            }
            e.set(xmmLocal(ins.rm));
        }
    } else {
        // load: destination = XMM[reg]
        if (ins.mem) {
            emitEa(e, ins, next, true);
            e.set(l_va);
            tlbRead(e, pc, sz);
            e.op(0xfd);
            e.uleb(0x0c);
            e.ops(&zero16);
            memLoad(e, sz);
            if (sz == 4) {
                e.op(W.i32_wrap);
                e.op(0xfd);
                e.uleb(0x1c);
                e.op(0);
            } else {
                e.op(0xfd);
                e.uleb(0x1e);
                e.op(0);
            }
            e.set(xmmLocal(ins.reg));
        } else {
            e.get(xmmLocal(ins.reg));
            e.get(xmmLocal(ins.rm));
            if (sz == 4) {
                e.op(0xfd);
                e.uleb(0x1b);
                e.op(0);
                e.op(0xfd);
                e.uleb(0x1c);
                e.op(0);
            } else {
                e.op(0xfd);
                e.uleb(0x1d);
                e.op(0);
                e.op(0xfd);
                e.uleb(0x1e);
                e.op(0);
            }
            e.set(xmmLocal(ins.reg));
        }
    }
}

const mask8f = [16]u8{ 0x8f, 0x8f, 0x8f, 0x8f, 0x8f, 0x8f, 0x8f, 0x8f, 0x8f, 0x8f, 0x8f, 0x8f, 0x8f, 0x8f, 0x8f, 0x8f };

fn emitSsePshufb(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const dst = ins.reg;
    e.get(xmmLocal(dst));
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
    } else e.get(xmmLocal(ins.rm));
    e.op(0xfd);
    e.uleb(0x0c);
    e.ops(&mask8f);
    e.op(0xfd);
    e.uleb(0x4e); // v128.and
    e.op(0xfd);
    e.uleb(0x0e); // i8x16.swizzle
    e.set(xmmLocal(dst));
}

fn emitSsePmuludq(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const dst = ins.reg;
    const src = ins.rm;
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
        e.set(l_vtmp);
    }
    // prod0 = (u64)(u32)dst[0] * (u64)(u32)src[0]
    e.get(xmmLocal(dst));
    e.op(0xfd);
    e.uleb(0x1b); // i32x4.extract_lane
    e.op(0);
    e.op(W.i64_ext_u);
    e.set(l_t0);
    if (ins.mem) e.get(l_vtmp) else e.get(xmmLocal(src));
    e.op(0xfd);
    e.uleb(0x1b);
    e.op(0);
    e.op(W.i64_ext_u);
    e.get(l_t0);
    e.op(W.i64_mul);
    e.set(l_t1);
    // prod1 = dst[2] * src[2]
    e.get(xmmLocal(dst));
    e.op(0xfd);
    e.uleb(0x1b);
    e.op(2);
    e.op(W.i64_ext_u);
    e.set(l_t0);
    if (ins.mem) e.get(l_vtmp) else e.get(xmmLocal(src));
    e.op(0xfd);
    e.uleb(0x1b);
    e.op(2);
    e.op(W.i64_ext_u);
    e.get(l_t0);
    e.op(W.i64_mul);
    e.set(l_t0);
    e.op(0xfd);
    e.uleb(0x0c);
    e.ops(&zero16);
    e.get(l_t1);
    e.op(0xfd);
    e.uleb(0x1e); // i64x2.replace_lane
    e.op(0);
    e.get(l_t0);
    e.op(0xfd);
    e.uleb(0x1e);
    e.op(1);
    e.set(xmmLocal(dst));
}

fn emitSseShiftReg(e: *Emit, ins: *const Insn, pc: u64, next: u64, width: u8, sub: u32, sar_sub: u32, sar: bool) void {
    const dst = ins.reg;
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
    } else e.get(xmmLocal(ins.rm));
    e.op(0xfd);
    e.uleb(0x1b); // i32x4.extract_lane 0 (interpreter truncates b[0] to u32)
    e.op(0);
    e.op(W.i64_ext_u);
    e.set(l_t0);
    e.get(l_t0);
    e.k64(width);
    e.op(W.i64_lt_u);
    e.open(W.@"if", W.void_t);
    e.get(xmmLocal(dst));
    e.get(l_t0);
    e.op(W.i32_wrap);
    e.op(0xfd);
    e.uleb(if (sar) sar_sub else sub);
    e.set(xmmLocal(dst));
    e.op(W.@"else");
    if (sar) {
        e.get(xmmLocal(dst));
        e.k32(@intCast(width - 1));
        e.op(0xfd);
        e.uleb(sar_sub);
    } else {
        e.op(0xfd);
        e.uleb(0x0c);
        e.ops(&zero16);
    }
    e.set(xmmLocal(dst));
    e.close();
}

/// PACKUSWB: x86 clamps the signed words to [0,255]; wasm narrow_u is
/// unsigned, so clamp negatives to zero first.
fn emitSsePackUsWb(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    e.get(xmmLocal(ins.reg));
    e.op(0xfd);
    e.uleb(0x0c);
    e.ops(&zero16);
    e.op(0xfd);
    e.uleb(0x98); // i16x8.max_s
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
    } else e.get(xmmLocal(ins.rm));
    e.op(0xfd);
    e.uleb(0x0c);
    e.ops(&zero16);
    e.op(0xfd);
    e.uleb(0x98);
    e.op(0xfd);
    e.uleb(0x66); // i8x16.narrow_i16x8_u
    e.set(xmmLocal(ins.reg));
}

/// PACKUSDW: signed dwords clamp to [0,65535] before the unsigned narrow.
fn emitSsePackUsDw(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    e.get(xmmLocal(ins.reg));
    e.op(0xfd);
    e.uleb(0x0c);
    e.ops(&zero16);
    e.op(0xfd);
    e.uleb(0xb8); // i32x4.max_s
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
    } else e.get(xmmLocal(ins.rm));
    e.op(0xfd);
    e.uleb(0x0c);
    e.ops(&zero16);
    e.op(0xfd);
    e.uleb(0xb8);
    e.op(0xfd);
    e.uleb(0x86); // i16x8.narrow_i32x4_u
    e.set(xmmLocal(ins.reg));
}

/// MINPS/MAXPS match the interpreter's minx/maxx (return the source on
/// NaN or equal zeros); wasm pmin/pmax with the source first do the same.
fn emitSseMinMax(e: *Emit, ins: *const Insn, pc: u64, next: u64, sub: u32) void {
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
    } else e.get(xmmLocal(ins.rm));
    e.get(xmmLocal(ins.reg));
    e.op(0xfd);
    e.uleb(sub);
    e.set(xmmLocal(ins.reg));
}

fn emitSseSqrt(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
    } else e.get(xmmLocal(ins.rm));
    e.op(0xfd);
    e.uleb(0xe3); // f32x4.sqrt
    e.set(xmmLocal(ins.reg));
}

fn shufpsMask(imm: u8) [16]u8 {
    var m: [16]u8 = undefined;
    for (0..4) |k| {
        const sel = (imm >> @intCast(2 * k)) & 3;
        const base: u8 = if (k < 2) @intCast(4 * sel) else @intCast(16 + 4 * sel);
        for (0..4) |j| m[4 * k + j] = base + @as(u8, @intCast(j));
    }
    return m;
}

/// Exact scalar SSE: spill the loaded XMMs, run the reference helper
/// through env.table (softfloat/MXCSR/faults), reload, hand back on fault.
fn emitHelperCall(e: *Emit, ins: *const Insn, pc: u64) void {
    var i: usize = 0;
    while (i < 16) : (i += 1) {
        if (e.gpr_rd & (@as(u16, 1) << @intCast(i)) != 0) {
            e.get(l_x);
            e.get(gprLocal(@intCast(i)));
            e.mem(W.i64_store, 3, gprOff(@intCast(i)));
        }
    }
    i = 0;
    while (i < 16) : (i += 1) {
        if (e.xmm_rd & (@as(u16, 1) << @intCast(i)) != 0) setXmm(e, @intCast(i));
    }
    e.get(l_x);
    e.get(l_cpu);
    e.k64(pc);
    e.k64(ins.len);
    e.callTable(@intFromPtr(&kw_x86_jit_sse));
    e.set(l_t0);
    i = 0;
    while (i < 16) : (i += 1) {
        if ((e.gpr_rd | e.gpr_wr) & (@as(u16, 1) << @intCast(i)) != 0) {
            e.get(l_x);
            e.mem(W.i64_load, 3, gprOff(@intCast(i)));
            e.set(gprLocal(@intCast(i)));
        }
    }
    i = 0;
    while (i < 16) : (i += 1) {
        if ((e.xmm_rd | e.xmm_wr) & (@as(u16, 1) << @intCast(i)) != 0) getXmm(e, @intCast(i));
    }
    e.get(l_t0);
    e.k64(0);
    e.op(W.i64_ne);
    e.open(W.@"if", W.void_t);
    handBack(e, pc, kind_hb_read);
    e.close();
}

/// Push lane 0 of XMM `i` as an i64 zero-extended bit pattern.
fn sseLane0(e: *Emit, i: u4) void {
    e.get(xmmLocal(i));
    e.op(0xfd);
    e.uleb(0x1b); // i32x4.extract_lane
    e.op(0);
    e.op(W.i64_ext_u);
}

/// Push lane 0 of XMM `i` as an i64 (the low f64 for scalar doubles).
fn sseLane0_64(e: *Emit, i: u4) void {
    e.get(xmmLocal(i));
    e.op(0xfd);
    e.uleb(0x1d); // i64x2.extract_lane
    e.op(0);
}

/// Replace lane 0 of XMM `i` with the low 32 bits of local `v`, keeping the
/// other lanes (the interpreter leaves them untouched for scalar ops).
fn ssePutLane0(e: *Emit, i: u4, v: u32) void {
    e.get(xmmLocal(i));
    e.get(v);
    e.op(W.i32_wrap);
    e.op(0xfd);
    e.uleb(0x1c); // i32x4.replace_lane
    e.op(0);
    e.set(xmmLocal(i));
}

fn ssePutLane0_64(e: *Emit, i: u4, v: u32) void {
    e.get(xmmLocal(i));
    e.get(v);
    e.op(0xfd);
    e.uleb(0x1e); // i64x2.replace_lane
    e.op(0);
    e.set(xmmLocal(i));
}

/// Call kw_x86_f32op(x, op, a, b) and leave the result in l_t0.
fn sseCallF32(e: *Emit, op: u64, a: u32, b: u32) void {
    e.get(l_x);
    e.k64(op);
    e.get(a);
    e.get(b);
    e.callTable(@intFromPtr(&kw_x86_f32op));
    e.set(l_t0);
}

/// Scalar ADDSS/SUBSS/MULSS/DIVSS/MINSS/MAXSS: one narrow helper call with
/// the destination lane and the source operand; MXCSR is updated in Regs.
fn emitSseScalarBin(e: *Emit, ins: *const Insn, pc: u64, next: u64, op: u64) void {
    sseLane0(e, ins.reg);
    e.set(l_a);
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 4);
        memLoad(e, 4);
    } else sseLane0(e, ins.rm);
    e.set(l_b);
    sseCallF32(e, op, l_a, l_b);
    ssePutLane0(e, ins.reg, l_t0);
}

fn emitSseScalarSqrt(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 4);
        memLoad(e, 4);
    } else sseLane0(e, ins.rm);
    e.set(l_a);
    sseCallF32(e, NF.sqrt, l_a, 0);
    ssePutLane0(e, ins.reg, l_t0);
}

fn emitSseCvtSi2ss(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const sz = ins.opsz;
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, sz);
        memLoad(e, sz);
        if (sz == 4) signExtend(e, 32);
    } else {
        getReg(e, ins.rm, sz, ins.pfx.rex != 0);
        if (sz == 4) signExtend(e, 32);
    }
    e.set(l_a);
    sseCallF32(e, NF.si2ss, l_a, 0);
    ssePutLane0(e, ins.reg, l_t0);
}

fn emitSseCvtSs2si(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const sz: u8 = if (ins.pfx.w()) 8 else 4;
    const trunc = ins.sse == .cvttss2si;
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 4);
        memLoad(e, 4);
    } else sseLane0(e, ins.rm);
    e.set(l_a);
    const op: u64 = if (trunc) (if (sz == 8) NF.ss2si_t64 else NF.ss2si_t32) else (if (sz == 8) NF.ss2si_r64 else NF.ss2si_r32);
    sseCallF32(e, op, l_a, 0);
    e.get(l_t0);
    setReg(e, ins.reg, sz, ins.pfx.rex != 0);
}

fn emitSseCvtSs2sd(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 4);
        memLoad(e, 4);
    } else sseLane0(e, ins.rm);
    e.set(l_a);
    sseCallF32(e, NF.ss2sd, l_a, 0);
    ssePutLane0_64(e, ins.reg, l_t0);
}

fn emitSseCvtSd2ss(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 8);
        memLoad(e, 8);
    } else sseLane0_64(e, ins.rm);
    e.set(l_a);
    sseCallF32(e, NF.sd2ss, l_a, 0);
    ssePutLane0(e, ins.reg, l_t0);
}

const ph16_even = [16]u8{ 0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29 };
const ph16_odd = [16]u8{ 2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31 };
const ph32_even = [16]u8{ 0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27 };
const ph32_odd = [16]u8{ 4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31 };
const pmuldq_sel = [16]u8{ 0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 12, 13, 14, 15 };

fn emitSseUnary(e: *Emit, ins: *const Insn, pc: u64, next: u64, sub: u32) void {
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
    } else e.get(xmmLocal(ins.rm));
    e.simd(sub);
    e.set(xmmLocal(ins.reg));
}

fn emitSsePmov(e: *Emit, ins: *const Insn, pc: u64, next: u64, seq: []const u32) void {
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, ins.aux);
        memLoad(e, ins.aux);
        e.set(l_t0);
        e.simd(0x0c);
        e.ops(&zero16);
        e.get(l_t0);
        e.simd(0x1e); // i64x2.replace_lane
        e.op(0);
    } else e.get(xmmLocal(ins.rm));
    for (seq) |sub| e.simd(sub);
    e.set(xmmLocal(ins.reg));
}

fn emitSsePh(e: *Emit, ins: *const Insn, pc: u64, next: u64, even: *const [16]u8, odd: *const [16]u8, sub: u32) void {
    const src_local = if (ins.mem) blk: {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
        e.set(l_vtmp);
        break :blk l_vtmp;
    } else xmmLocal(ins.rm);
    e.get(xmmLocal(ins.reg));
    e.get(src_local);
    e.simd(0x0d);
    e.ops(even);
    e.get(xmmLocal(ins.reg));
    e.get(src_local);
    e.simd(0x0d);
    e.ops(odd);
    e.simd(sub);
    e.set(xmmLocal(ins.reg));
}

fn emitSsePmaddubsw(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const src_local = if (ins.mem) blk: {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
        e.set(l_vtmp);
        break :blk l_vtmp;
    } else xmmLocal(ins.rm);
    const dst = xmmLocal(ins.reg);
    // low u8 * low s8
    e.get(dst);
    e.simd(0x89); // i16x8.extend_low_i8x16_u
    e.get(src_local);
    e.simd(0x87); // i16x8.extend_low_i8x16_s
    e.simd(0x95); // i16x8.mul
    // high u8 * high s8
    e.get(dst);
    e.simd(0x8a);
    e.get(src_local);
    e.simd(0x88);
    e.simd(0x95);
    e.set(dst); // prod_high
    e.set(l_vtmp); // prod_low (may overwrite the memory source)
    e.get(l_vtmp);
    e.get(dst);
    e.simd(0x0d);
    e.ops(&ph16_even);
    e.get(l_vtmp);
    e.get(dst);
    e.simd(0x0d);
    e.ops(&ph16_odd);
    e.simd(0x8f); // i16x8.add_sat_s
    e.set(xmmLocal(ins.reg));
}

fn emitSsePsign(e: *Emit, ins: *const Insn, pc: u64, next: u64, neg: u32, lt: u32, gt: u32) void {
    const dst = ins.reg;
    e.get(xmmLocal(dst));
    e.simd(neg);
    e.set(l_vtmp);
    const src_local = if (ins.mem) blk: {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
        e.set(xmmLocal(dst));
        break :blk xmmLocal(dst);
    } else xmmLocal(ins.rm);
    e.get(src_local);
    e.simd(0x0c);
    e.ops(&zero16);
    e.simd(lt);
    e.set(l_vtmp2);
    e.get(l_vtmp);
    e.get(l_vtmp2);
    e.simd(0x4e); // and
    e.get(l_vtmp);
    e.simd(neg);
    e.get(src_local);
    e.simd(0x0c);
    e.ops(&zero16);
    e.simd(gt);
    e.simd(0x4e); // and
    e.simd(0x50); // or
    e.set(xmmLocal(dst));
}

fn emitSsePblendvb(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const dst = ins.reg;
    e.get(xmmLocal(0));
    e.simd(0x0c);
    e.ops(&zero16);
    e.simd(0x25); // i8x16.lt_s
    e.set(l_vtmp2);
    const src_local = if (ins.mem) blk: {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
        e.set(l_vtmp);
        break :blk l_vtmp;
    } else xmmLocal(ins.rm);
    e.get(src_local);
    e.get(xmmLocal(dst));
    e.get(l_vtmp2);
    e.simd(0x52); // v128.bitselect
    e.set(xmmLocal(dst));
}

fn emitSsePblendw(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const imm: u8 = @truncate(ins.imm);
    var mask: [16]u8 = undefined;
    inline for (0..8) |i| {
        const on = imm & (@as(u8, 1) << @intCast(i)) != 0;
        mask[2 * i] = if (on) 0xff else 0;
        mask[2 * i + 1] = if (on) 0xff else 0;
    }
    const src_local = if (ins.mem) blk: {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
        e.set(l_vtmp);
        break :blk l_vtmp;
    } else xmmLocal(ins.rm);
    e.get(src_local);
    e.get(xmmLocal(ins.reg));
    e.simd(0x0c);
    e.ops(&mask);
    e.simd(0x52);
    e.set(xmmLocal(ins.reg));
}

fn emitSsePalignr(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const imm: u8 = @truncate(ins.imm);
    if (imm >= 32) {
        e.simd(0x0c);
        e.ops(&zero16);
        e.set(xmmLocal(ins.reg));
        return;
    }
    var mask: [16]u8 = undefined;
    if (imm >= 32) {
        e.simd(0x0c);
        e.ops(&zero16);
        e.set(xmmLocal(ins.reg));
        return;
    }
    if (imm < 16) {
        inline for (0..16) |i| {
            const k = @as(u16, imm) + i;
            mask[i] = if (k < 16) @intCast(16 + k) else @intCast(k - 16);
        }
        const src_local = if (ins.mem) blk: {
            emitEa(e, ins, next, true);
            e.set(l_va);
            tlbRead(e, pc, 16);
            memLoad128(e);
            e.set(l_vtmp);
            break :blk l_vtmp;
        } else xmmLocal(ins.rm);
        e.get(xmmLocal(ins.reg));
        e.get(src_local);
        e.simd(0x0d);
        e.ops(&mask);
        e.set(xmmLocal(ins.reg));
    } else {
        // imm 16..31: result is dst shifted right by (imm-16), zero-filled.
        inline for (0..16) |i| {
            const k = imm - 16 + i;
            mask[i] = if (k < 16) @intCast(k) else 16;
        }
        e.get(xmmLocal(ins.reg));
        e.simd(0x0c);
        e.ops(&zero16);
        e.simd(0x0d);
        e.ops(&mask);
        e.set(xmmLocal(ins.reg));
    }
}

fn emitSsePmuldq(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const dst = xmmLocal(ins.reg);
    e.get(dst);
    e.get(dst);
    e.simd(0x0d);
    e.ops(&pmuldq_sel);
    e.set(l_vtmp);
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
        e.set(l_vtmp2);
        e.get(l_vtmp2);
        e.get(l_vtmp2);
        e.simd(0x0d);
        e.ops(&pmuldq_sel);
    } else {
        e.get(xmmLocal(ins.rm));
        e.get(xmmLocal(ins.rm));
        e.simd(0x0d);
        e.ops(&pmuldq_sel);
    }
    e.get(l_vtmp);
    e.simd(0xdc); // i64x2.extmul_low_i32x4_s
    e.set(xmmLocal(ins.reg));
}

fn emitSsePtest(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const src_local = if (ins.mem) blk: {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
        e.set(l_vtmp);
        break :blk l_vtmp;
    } else xmmLocal(ins.rm);
    e.k64(0);
    e.set(l_t0);
    // ZF = (dst & src) == 0
    e.get(xmmLocal(ins.reg));
    e.get(src_local);
    e.simd(0x4e);
    e.simd(0x53); // v128.any_true
    e.op(W.i32_eqz);
    flagOr(e, state.ZF);
    // CF = (~dst & src) == 0
    e.get(xmmLocal(ins.reg));
    e.simd(0x4d); // v128.not
    e.get(src_local);
    e.simd(0x4e);
    e.simd(0x53);
    e.op(W.i32_eqz);
    flagOr(e, state.CF);
    updateFlags(e, arith_mask);
}

/// Inline CRC-32C. The 8-bit table step is unrolled as 8 shift/xor
/// rounds per source byte; the destination is the running CRC.
fn emitCrc32(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const rex = ins.pfx.rex != 0;
    getReg(e, ins.reg, 4, rex);
    e.k64(0xffff_ffff);
    e.op(W.i64_and);
    e.set(l_a);
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, ins.src_sz);
        memLoad(e, ins.src_sz);
    } else getReg(e, ins.rm, ins.src_sz, rex);
    e.set(l_b);
    var bi: u8 = 0;
    while (bi < ins.src_sz) : (bi += 1) {
        e.get(l_a);
        e.get(l_b);
        e.k64(8 * @as(u64, bi));
        e.op(W.i64_shr_u);
        e.k64(0xff);
        e.op(W.i64_and);
        e.op(W.i64_xor);
        e.k64(0xffff_ffff);
        e.op(W.i64_and);
        e.set(l_a);
        var k: u8 = 0;
        while (k < 8) : (k += 1) {
            e.get(l_a);
            e.k64(1);
            e.op(W.i64_shr_u);
            e.get(l_a);
            e.k64(1);
            e.op(W.i64_and);
            e.k64(0x82f6_3b78);
            e.op(W.i64_mul);
            e.op(W.i64_xor);
            e.k64(0xffff_ffff);
            e.op(W.i64_and);
            e.set(l_a);
        }
    }
    e.get(l_a);
    setReg(e, ins.reg, ins.opsz, rex);
}

fn emitSseRoundSs(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 4);
        memLoad(e, 4);
    } else sseLane0(e, ins.rm);
    e.set(l_a);
    e.k64(@truncate(ins.imm));
    e.set(l_b);
    sseCallF32(e, NF.roundss, l_a, l_b);
    ssePutLane0(e, ins.reg, l_t0);
}

// ---- AVX / AVX2 (VEX) ------------------------------------------------------------
//
// A YMM register is XMM low (v128 local) + ymm_hi (v128 local). VEX.128
// writes the low half and zeroes the upper; VEX.256 writes both. The
// translated subset is lane-wise, so 256-bit ops are two v128 ops.

fn avxAlignCheck(e: *Emit, pc: u64, is_store: bool, mask: u64) void {
    e.get(l_va);
    e.k64(mask);
    e.op(W.i64_and);
    e.k64(0);
    e.op(W.i64_ne);
    e.open(W.@"if", W.void_t);
    handBack(e, pc, if (is_store) kind_hb_write else kind_hb_read);
    e.close();
}

/// Load the r/m operand (16 or 32 bytes) into the given v128 locals. Memory
/// straddles and TLB misses hand back before any state change.
fn avxRmLocals(e: *Emit, ins: *const Insn, pc: u64, next: u64, hi: bool, lo: u32, hi_loc: u32, aligned: bool) void {
    if (!ins.mem) {
        e.get(xmmLocal(ins.rm));
        e.set(lo);
        if (hi) {
            e.get(ymmLocal(ins.rm));
            e.set(hi_loc);
        }
        return;
    }
    emitEa(e, ins, next, true);
    e.set(l_va);
    const bytes: u8 = if (hi) 32 else 16;
    if (aligned) avxAlignCheck(e, pc, false, bytes - 1);
    tlbRead(e, pc, bytes);
    memLoad128(e);
    e.set(lo);
    if (hi) {
        e.get(l_va);
        e.k64(16);
        e.op(W.i64_add);
        e.set(l_va);
        memLoad128(e);
        e.set(hi_loc);
    }
}

/// Store the given v128 locals to the r/m operand.
fn avxStoreRm(e: *Emit, ins: *const Insn, pc: u64, next: u64, hi: bool, lo: u32, hi_loc: u32, aligned: bool) void {
    if (!ins.mem) {
        e.get(lo);
        e.set(xmmLocal(ins.rm));
        if (hi) {
            e.get(hi_loc);
            e.set(ymmLocal(ins.rm));
        } else zeroV128Local(e, ymmLocal(ins.rm));
        return;
    }
    emitEa(e, ins, next, true);
    e.set(l_va);
    const bytes: u8 = if (hi) 32 else 16;
    if (aligned) avxAlignCheck(e, pc, true, bytes - 1);
    tlbWriteCheck(e, pc, bytes);
    memStore128L(e, lo);
    if (hi) {
        e.get(l_va);
        e.k64(16);
        e.op(W.i64_add);
        e.set(l_va);
        memStore128L(e, hi_loc);
    }
}

/// Lane-wise binary op: dst = vvvv OP r/m, with an exact upper-zero for
/// VEX.128. `op` is the wasm SIMD subopcode.
/// Lane-wise binary op with the operand order reversed for wasm's
/// `v128.andnot` (which is a & ~b, while x86 ANDN is ~a & b).
fn emitAvxLaneBinSwap(e: *Emit, ins: *const Insn, pc: u64, next: u64, op: u32) void {
    const hi = ins.vex_l;
    const dst = ins.reg;
    var b_lo: u32 = xmmLocal(ins.rm);
    var b_hi: u32 = ymmLocal(ins.rm);
    if (ins.mem) {
        avxRmLocals(e, ins, pc, next, hi, l_vtmp, l_vtmp2, false);
        b_lo = l_vtmp;
        b_hi = l_vtmp2;
    }
    e.get(b_lo);
    e.get(xmmLocal(ins.vvvv));
    e.op(0xfd);
    e.uleb(op);
    e.set(xmmLocal(dst));
    if (hi) {
        e.get(b_hi);
        e.get(ymmLocal(ins.vvvv));
        e.op(0xfd);
        e.uleb(op);
        e.set(ymmLocal(dst));
    } else zeroV128Local(e, ymmLocal(dst));
}

fn emitAvxLaneBin(e: *Emit, ins: *const Insn, pc: u64, next: u64, op: u32) void {
    const hi = ins.vex_l;
    const dst = ins.reg;
    var b_lo: u32 = xmmLocal(ins.rm);
    var b_hi: u32 = ymmLocal(ins.rm);
    if (ins.mem) {
        avxRmLocals(e, ins, pc, next, hi, l_vtmp, l_vtmp2, false);
        b_lo = l_vtmp;
        b_hi = l_vtmp2;
    }
    e.get(xmmLocal(ins.vvvv));
    e.get(b_lo);
    e.op(0xfd);
    e.uleb(op);
    e.set(xmmLocal(dst));
    if (hi) {
        e.get(ymmLocal(ins.vvvv));
        e.get(b_hi);
        e.op(0xfd);
        e.uleb(op);
        e.set(ymmLocal(dst));
    } else zeroV128Local(e, ymmLocal(dst));
}

fn avxSwizzle(e: *Emit) void {
    e.op(0xfd);
    e.uleb(0x0c);
    e.ops(&mask8f);
    e.op(0xfd);
    e.uleb(0x4e); // v128.and
    e.op(0xfd);
    e.uleb(0x0e); // i8x16.swizzle
}

/// VPShufB: dst = vvvv shuffled by the r/m byte indices, per 128-bit lane.
/// Load the low 64 bits of the r/m shift-count operand into l_idx (i32).
fn avxShiftCount(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
    } else e.get(xmmLocal(ins.rm));
    e.op(0xfd);
    e.uleb(0x1d); // i64x2.extract_lane
    e.uleb(0);
    e.op(W.i32_wrap);
    e.set(l_idx);
}

/// Clamp an immediate shift to x86 semantics: count >= width clears the
/// lane (logical) or fills it with the sign (arithmetic). Wasm shifts
/// mask the count modulo the width, so the >=width case is special.
fn avxShiftLaneImm(e: *Emit, data: u32, dst: u32, width: u8, sub: u32, sar_sub: u32, sar: bool, imm: u8) void {
    const cnt = imm & 0x7f;
    if (cnt >= width) {
        if (sar) {
            e.get(data);
            e.k32(@intCast(width - 1));
            e.op(0xfd);
            e.uleb(sar_sub);
        } else {
            e.op(0xfd);
            e.uleb(0x0c);
            e.ops(&zero16);
        }
    } else {
        e.get(data);
        e.k32(cnt);
        e.op(0xfd);
        e.uleb(if (sar) sar_sub else sub);
    }
    e.set(dst);
}

/// Runtime-count shift: l_idx holds the count. Use a wasm if/else so a
/// count >= width clears (logical) or sign-fills (arithmetic).
fn avxShiftLaneVar(e: *Emit, data: u32, dst: u32, width: u8, sub: u32, sar_sub: u32, sar: bool) void {
    e.get(l_idx);
    e.k32(width);
    e.op(0x4f); // i32.ge_u
    e.open(0x04, W.v128_t);
    if (sar) {
        e.get(data);
        e.k32(@intCast(width - 1));
        e.op(0xfd);
        e.uleb(sar_sub);
    } else {
        e.op(0xfd);
        e.uleb(0x0c);
        e.ops(&zero16);
    }
    e.op(0x05); // else
    e.get(data);
    e.get(l_idx);
    e.op(0xfd);
    e.uleb(if (sar) sar_sub else sub);
    e.close();
    e.set(dst);
}

fn avxByteShiftLane(e: *Emit, src: u32, dst: u32, left: bool, imm: u8) void {
    if (imm >= 16) {
        zeroV128Local(e, dst);
        return;
    }
    var mask: [16]u8 = undefined;
    for (0..16) |i| {
        mask[i] = if (left)
            (if (i >= imm) @as(u8, @intCast(i - imm)) else 16)
        else
            (if (i + imm < 16) @as(u8, @intCast(i + imm)) else 16);
    }
    e.get(src);
    e.op(0xfd);
    e.uleb(0x0c);
    e.ops(&zero16);
    e.op(0xfd);
    e.uleb(0x0d);
    e.ops(&mask);
    e.set(dst);
}

fn emitAvxShift(e: *Emit, ins: *const Insn, pc: u64, next: u64, width: u8, sub: u32, sar_sub: u32, sar: bool) void {
    const hi = ins.vex_l;
    const bp = avxRmPair(e, ins, pc, next, hi);
    if (ins.form == 1) {
        // Immediate: destination is VEX.vvvv, source is r/m.
        avxShiftLaneImm(e, bp.lo, xmmLocal(ins.vvvv), width, sub, sar_sub, sar, @truncate(ins.imm));
        if (hi) {
            avxShiftLaneImm(e, bp.hi, ymmLocal(ins.vvvv), width, sub, sar_sub, sar, @truncate(ins.imm));
        } else zeroV128Local(e, ymmLocal(ins.vvvv));
    } else {
        avxShiftCount(e, ins, pc, next);
        avxShiftLaneVar(e, xmmLocal(ins.vvvv), xmmLocal(ins.reg), width, sub, sar_sub, sar);
        if (hi) {
            avxShiftLaneVar(e, ymmLocal(ins.vvvv), ymmLocal(ins.reg), width, sub, sar_sub, sar);
        } else zeroV128Local(e, ymmLocal(ins.reg));
    }
}

fn emitAvxByteShift(e: *Emit, ins: *const Insn, pc: u64, next: u64, left: bool) void {
    const hi = ins.vex_l;
    const bp = avxRmPair(e, ins, pc, next, hi);
    const imm: u8 = @truncate(ins.imm);
    avxByteShiftLane(e, bp.lo, xmmLocal(ins.vvvv), left, imm);
    if (hi) {
        avxByteShiftLane(e, bp.hi, ymmLocal(ins.vvvv), left, imm);
    } else zeroV128Local(e, ymmLocal(ins.vvvv));
}

fn avxConst(e: *Emit, bytes: [16]u8) void {
    e.op(0xfd);
    e.uleb(0x0c);
    e.ops(&bytes);
}

/// x86-style blend: choose `b` where `mask` is all ones, `a` elsewhere.
/// Wasm `v128.bitselect` is (a & c) | (b & ~c), i.e. it chooses its first
/// operand where the mask is set, so push b before a.
fn avxBitselect(e: *Emit, a: u32, b: u32, mask: [16]u8, dst: u32) void {
    e.get(b);
    e.get(a);
    avxConst(e, mask);
    e.op(0xfd);
    e.uleb(0x52); // v128.bitselect(a=b, b=a, c=mask)
    e.set(dst);
}

fn avxSplatRm(e: *Emit, ins: *const Insn, pc: u64, next: u64, elem: u8, splat: u32, hi: bool) void {
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, elem);
        memLoad(e, elem);
        if (elem != 8) e.op(W.i32_wrap);
    } else {
        e.get(xmmLocal(ins.rm));
        e.op(0xfd);
        e.uleb(switch (elem) {
            2 => 0x19, // i16x8.extract_lane_u
            4 => 0x1b, // i32x4.extract_lane
            else => 0x1d, // i64x2.extract_lane
        });
        e.uleb(0);
    }
    e.op(0xfd);
    e.uleb(splat);
    e.set(l_vtmp3);
    e.get(l_vtmp3);
    e.set(xmmLocal(ins.reg));
    if (hi) {
        e.get(l_vtmp3);
        e.set(ymmLocal(ins.reg));
    } else zeroV128Local(e, ymmLocal(ins.reg));
}

fn avxBcast128(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    emitEa(e, ins, next, true);
    e.set(l_va);
    tlbRead(e, pc, 16);
    memLoad128(e);
    e.set(l_vtmp3);
    e.get(l_vtmp3);
    e.set(xmmLocal(ins.reg));
    e.get(l_vtmp3);
    e.set(ymmLocal(ins.reg));
}

fn blendMaskDword(bits: u8) [16]u8 {
    var m: [16]u8 = @splat(0);
    for (0..4) |i| if (bits >> @intCast(i) & 1 != 0) {
        for (0..4) |k| m[4 * i + k] = 0xff;
    };
    return m;
}

fn blendMaskQword(bits: u8) [16]u8 {
    var m: [16]u8 = @splat(0);
    for (0..2) |i| if (bits >> @intCast(i) & 1 != 0) {
        for (0..8) |k| m[8 * i + k] = 0xff;
    };
    return m;
}

fn blendMaskWord(bits: u8) [16]u8 {
    var m: [16]u8 = @splat(0);
    for (0..8) |i| if (bits >> @intCast(i) & 1 != 0) {
        m[2 * i] = 0xff;
        m[2 * i + 1] = 0xff;
    };
    return m;
}

fn emitAvxBlendImm(e: *Emit, ins: *const Insn, pc: u64, next: u64, kind: u8) void {
    const hi = ins.vex_l;
    const bp = avxRmPair(e, ins, pc, next, hi);
    const imm: u8 = @truncate(ins.imm);
    const m0: [16]u8 = switch (kind) {
        0 => blendMaskDword(imm & 0x0f),
        1 => blendMaskQword(imm & 0x03),
        else => blendMaskWord(imm),
    };
    avxBitselect(e, xmmLocal(ins.vvvv), bp.lo, m0, xmmLocal(ins.reg));
    if (hi) {
        const m1: [16]u8 = switch (kind) {
            0 => blendMaskDword((imm >> 4) & 0x0f),
            1 => blendMaskQword((imm >> 2) & 0x03),
            else => blendMaskWord(imm),
        };
        avxBitselect(e, ymmLocal(ins.vvvv), bp.hi, m1, ymmLocal(ins.reg));
    } else zeroV128Local(e, ymmLocal(ins.reg));
}

fn avxExpandSignMask(e: *Emit, mask_local: u32, kind: u8) void {
    e.get(mask_local);
    avxConst(e, [_]u8{0} ** 16);
    e.op(0xfd);
    e.uleb(switch (kind) {
        0 => 0x25, // i8x16.lt_s
        1 => 0x39, // i32x4.lt_s
        else => 0xd8, // i64x2.lt_s
    });
}

fn emitAvxBlendVar(e: *Emit, ins: *const Insn, pc: u64, next: u64, kind: u8) void {
    const hi = ins.vex_l;
    const bp = avxRmPair(e, ins, pc, next, hi);
    const mr: u4 = @truncate((ins.imm >> 4) & 0xf);
    e.get(bp.lo);
    e.get(xmmLocal(ins.vvvv));
    avxExpandSignMask(e, xmmLocal(mr), kind);
    e.op(0xfd);
    e.uleb(0x52);
    e.set(xmmLocal(ins.reg));
    if (hi) {
        e.get(bp.hi);
        e.get(ymmLocal(ins.vvvv));
        avxExpandSignMask(e, ymmLocal(mr), kind);
        e.op(0xfd);
        e.uleb(0x52);
        e.set(ymmLocal(ins.reg));
    } else zeroV128Local(e, ymmLocal(ins.reg));
}

fn shufpdMask(bits: u8) [16]u8 {
    // SHUFPD: result qword 0 selects src1[bit0], qword 1 selects src2[bit1].
    var m: [16]u8 = undefined;
    const b0: u8 = if (bits & 1 != 0) 8 else 0;
    const b1: u8 = 16 + (if (bits & 2 != 0) @as(u8, 8) else 0);
    for (0..8) |k| m[k] = b0 + @as(u8, @intCast(k));
    for (0..8) |k| m[8 + k] = b1 + @as(u8, @intCast(k));
    return m;
}

fn permilpsMask(imm: u8) [16]u8 {
    var m: [16]u8 = undefined;
    for (0..4) |i| {
        const sel = (imm >> @intCast(2 * i)) & 3;
        for (0..4) |k| m[4 * i + k] = @intCast(4 * sel + k);
    }
    return m;
}

fn permilpdMask(imm: u8) [16]u8 {
    var m: [16]u8 = undefined;
    for (0..2) |i| {
        const sel = (imm >> @intCast(i)) & 1;
        for (0..8) |k| m[8 * i + k] = @intCast(8 * sel + k);
    }
    return m;
}

fn avxSwizzleIndices(e: *Emit, ctrl: u32, elem: u8) void {
    // Broadcast the low byte of each dword/qword to all its bytes.
    const bmask: [16]u8 = if (elem == 4)
        .{ 0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12 }
    else
        .{ 0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8 };
    e.get(ctrl);
    e.get(ctrl);
    e.op(0xfd);
    e.uleb(0x0d);
    e.ops(&bmask);
    // VPERMILPS uses control bits 1:0; VPERMILPD uses bit 1 (not bit 0).
    const andv: [16]u8 = @splat(if (elem == 4) 0x03 else 0x02);
    avxConst(e, andv);
    e.op(0xfd);
    e.uleb(0x4e); // and
    e.k32(2); // *4 -> (PS sel)*4, (PD bit1)*8
    e.op(0xfd);
    e.uleb(0x6b); // i8x16.shl
    const addv: [16]u8 = if (elem == 4)
        .{ 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3 }
    else
        .{ 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7 };
    avxConst(e, addv);
    e.op(0xfd);
    e.uleb(0x6e); // i8x16.add
}

fn avxPermilLane(e: *Emit, data: u32, ctrl: u32, dst: u32, is_pd: bool) void {
    e.get(data);
    avxSwizzleIndices(e, ctrl, if (is_pd) 8 else 4);
    e.op(0xfd);
    e.uleb(0x0e); // i8x16.swizzle
    e.set(dst);
}

fn emitAvxPermilVar(e: *Emit, ins: *const Insn, pc: u64, next: u64, is_pd: bool) void {
    const hi = ins.vex_l;
    const bp = avxRmPair(e, ins, pc, next, hi);
    avxPermilLane(e, xmmLocal(ins.vvvv), bp.lo, xmmLocal(ins.reg), is_pd);
    if (hi) {
        avxPermilLane(e, ymmLocal(ins.vvvv), bp.hi, ymmLocal(ins.reg), is_pd);
    } else zeroV128Local(e, ymmLocal(ins.reg));
}

fn emitAvxPmovmskb(e: *Emit, ins: *const Insn) void {
    const hi = ins.vex_l;
    e.get(xmmLocal(ins.rm));
    e.op(0xfd);
    e.uleb(0x64); // i8x16.bitmask
    e.op(W.i64_ext_u);
    e.set(l_t0);
    if (hi) {
        e.get(ymmLocal(ins.rm));
        e.op(0xfd);
        e.uleb(0x64);
        e.op(W.i64_ext_u);
        e.k64(16);
        e.op(W.i64_shl);
        e.get(l_t0);
        e.op(W.i64_or);
    } else e.get(l_t0);
    setReg(e, ins.reg, 4, false);
}

fn emitAvxPtest(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const hi = ins.vex_l;
    var b_lo: u32 = xmmLocal(ins.rm);
    var b_hi: u32 = ymmLocal(ins.rm);
    if (ins.mem) {
        avxRmLocals(e, ins, pc, next, hi, l_vtmp, l_vtmp2, false);
        b_lo = l_vtmp;
        b_hi = l_vtmp2;
    }
    e.k64(0);
    e.set(l_t0);
    e.get(xmmLocal(ins.reg));
    e.get(b_lo);
    e.op(0xfd);
    e.uleb(0x4e);
    if (hi) {
        e.get(ymmLocal(ins.reg));
        e.get(b_hi);
        e.op(0xfd);
        e.uleb(0x4e);
        e.op(0xfd);
        e.uleb(0x50);
    }
    e.op(0xfd);
    e.uleb(0x53);
    e.op(W.i32_eqz);
    flagOr(e, state.ZF);
    e.get(xmmLocal(ins.reg));
    e.op(0xfd);
    e.uleb(0x4d);
    e.get(b_lo);
    e.op(0xfd);
    e.uleb(0x4e);
    if (hi) {
        e.get(ymmLocal(ins.reg));
        e.op(0xfd);
        e.uleb(0x4d);
        e.get(b_hi);
        e.op(0xfd);
        e.uleb(0x4e);
        e.op(0xfd);
        e.uleb(0x50);
    }
    e.op(0xfd);
    e.uleb(0x53);
    e.op(W.i32_eqz);
    flagOr(e, state.CF);
    updateFlags(e, arith_mask);
}

fn emitAvxPermQ(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const bp = avxRmPair(e, ins, pc, next, true);
    const imm: u8 = @truncate(ins.imm);
    var m_lo: [16]u8 = undefined;
    var m_hi: [16]u8 = undefined;
    for (0..2) |j| {
        const q0 = (imm >> @intCast(2 * j)) & 3;
        const q1 = (imm >> @intCast(2 * (j + 2))) & 3;
        const base0: u8 = @intCast(8 * q0);
        const base1: u8 = @intCast(8 * q1);
        for (0..8) |k| m_lo[8 * j + k] = base0 + @as(u8, @intCast(k));
        for (0..8) |k| m_hi[8 * j + k] = base1 + @as(u8, @intCast(k));
    }
    e.get(bp.lo);
    e.get(bp.hi);
    e.op(0xfd);
    e.uleb(0x0d);
    e.ops(&m_lo);
    e.set(xmmLocal(ins.reg));
    e.get(bp.lo);
    e.get(bp.hi);
    e.op(0xfd);
    e.uleb(0x0d);
    e.ops(&m_hi);
    e.set(ymmLocal(ins.reg));
}

fn emitAvxShufpd(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const hi = ins.vex_l;
    const bp = avxRmPair(e, ins, pc, next, hi);
    const imm: u8 = @truncate(ins.imm);
    e.get(xmmLocal(ins.vvvv));
    e.get(bp.lo);
    e.op(0xfd);
    e.uleb(0x0d);
    e.ops(&shufpdMask(imm & 3));
    e.set(xmmLocal(ins.reg));
    if (hi) {
        e.get(ymmLocal(ins.vvvv));
        e.get(bp.hi);
        e.op(0xfd);
        e.uleb(0x0d);
        e.ops(&shufpdMask((imm >> 2) & 3));
        e.set(ymmLocal(ins.reg));
    } else zeroV128Local(e, ymmLocal(ins.reg));
}

fn avxLoadExact(e: *Emit, ins: *const Insn, pc: u64, next: u64, total: u8, out: u32) void {
    if (total == 16) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
        e.set(out);
        return;
    }
    emitEa(e, ins, next, true);
    e.set(l_va);
    tlbRead(e, pc, total);
    memLoad(e, total);
    e.set(l_t0);
    e.op(0xfd);
    e.uleb(0x0c);
    e.ops(&zero16);
    e.get(l_t0);
    e.op(0xfd);
    e.uleb(0x1e); // i64x2.replace_lane
    e.uleb(0);
    e.set(out);
}

fn pmovApply(e: *Emit, src: u32, out: u32, seq: []const u32) void {
    e.get(src);
    for (seq) |sub| e.simd(sub);
    e.set(out);
}

/// VPMOVSX*/VPMOVZX*: the 128-bit form reads `size` source bytes; the
/// 256-bit form reads 2*size bytes and widens the upper half into the high
/// result lane. Memory is read exactly (no over-read).
fn emitAvxPmov(e: *Emit, ins: *const Insn, pc: u64, next: u64, size: u8, seq: []const u32) void {
    const hi = ins.vex_l;
    if (ins.mem) {
        avxLoadExact(e, ins, pc, next, if (hi) size * 2 else size, l_vtmp);
    } else {
        e.get(xmmLocal(ins.rm));
        e.set(l_vtmp);
    }
    pmovApply(e, l_vtmp, xmmLocal(ins.reg), seq);
    if (hi) {
        var mask: [16]u8 = undefined;
        for (0..16) |i| mask[i] = if (i < size) @intCast(size + i) else 0;
        e.get(l_vtmp);
        e.get(l_vtmp);
        e.op(0xfd);
        e.uleb(0x0d);
        e.ops(&mask);
        e.set(l_vtmp2);
        pmovApply(e, l_vtmp2, ymmLocal(ins.reg), seq);
    } else zeroV128Local(e, ymmLocal(ins.reg));
}

fn avxBitselectV(e: *Emit, a: u32, b: u32, mask: u32, dst: u32) void {
    e.get(b);
    e.get(a);
    e.get(mask);
    e.op(0xfd);
    e.uleb(0x52);
    e.set(dst);
}

/// Build per-byte swizzle indices for VPERMD/VPERMPS: each output dword
/// takes data dword (ctrl & 7), selected across the two 128-bit data
/// halves. Leaves idx bytes in `idx` and the half-select mask in `mask`.
fn avxDwordIdxAndMask(e: *Emit, ctrl: u32, idx: u32, mask: u32) void {
    const bmask: [16]u8 = .{ 0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12 };
    e.get(ctrl);
    e.get(ctrl);
    e.op(0xfd);
    e.uleb(0x0d);
    e.ops(&bmask);
    e.set(l_vtmp5);
    // (idx & 3) * 4 + {0,1,2,3}
    e.get(l_vtmp5);
    const and3: [16]u8 = @splat(0x03);
    avxConst(e, and3);
    e.op(0xfd);
    e.uleb(0x4e);
    e.k32(2);
    e.op(0xfd);
    e.uleb(0x6b);
    const addv: [16]u8 = .{ 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3 };
    avxConst(e, addv);
    e.op(0xfd);
    e.uleb(0x6e);
    e.set(idx);
    // mask = (idx & 4) != 0, i.e. bit 2 of the low index byte. Using
    // >=4 would treat unrelated high bytes as a half select.
    e.get(l_vtmp5);
    const four: [16]u8 = @splat(0x04);
    avxConst(e, four);
    e.op(0xfd);
    e.uleb(0x4e); // and
    avxConst(e, [_]u8{0} ** 16);
    e.op(0xfd);
    e.uleb(0x24); // i8x16.ne
    e.set(mask);
}

fn emitAvxPermD(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    // Indices in VEX.vvvv, data in r/m (256-bit only).
    const bp = avxRmPair(e, ins, pc, next, true);
    const a_lo = xmmLocal(ins.vvvv);
    const a_hi = ymmLocal(ins.vvvv);
    // Low output lane.
    avxDwordIdxAndMask(e, a_lo, l_vtmp3, l_vtmp4);
    e.get(bp.lo);
    e.get(l_vtmp3);
    e.op(0xfd);
    e.uleb(0x0e);
    e.set(l_vtmp5);
    e.get(bp.hi);
    e.get(l_vtmp3);
    e.op(0xfd);
    e.uleb(0x0e);
    e.set(l_vtmp6);
    avxBitselectV(e, l_vtmp5, l_vtmp6, l_vtmp4, xmmLocal(ins.reg));
    // High output lane.
    avxDwordIdxAndMask(e, a_hi, l_vtmp3, l_vtmp4);
    e.get(bp.lo);
    e.get(l_vtmp3);
    e.op(0xfd);
    e.uleb(0x0e);
    e.set(l_vtmp5);
    e.get(bp.hi);
    e.get(l_vtmp3);
    e.op(0xfd);
    e.uleb(0x0e);
    e.set(l_vtmp6);
    avxBitselectV(e, l_vtmp5, l_vtmp6, l_vtmp4, ymmLocal(ins.reg));
}

fn avxMulHLane(e: *Emit, a: u32, b: u32, dst: u32, kind: u8) void {
    const ext_lo: u32 = if (kind == 2) 0xbc else if (kind == 0) 0xbc else 0xbe; // signed/unsigned
    const ext_hi: u32 = if (kind == 2) 0xbd else if (kind == 0) 0xbd else 0xbf;
    e.get(a);
    e.get(b);
    e.simd(ext_lo);
    if (kind == 2) {
        const c: [16]u8 = .{ 0, 0x40, 0, 0, 0, 0x40, 0, 0, 0, 0x40, 0, 0, 0, 0x40, 0, 0 };
        avxConst(e, c);
        e.op(0xfd);
        e.uleb(0xae); // i32x4.add
    }
    e.k32(if (kind == 2) 15 else 16);
    e.op(0xfd);
    e.uleb(if (kind == 2) 0xac else 0xad); // i32x4.shr_s / shr_u
    e.set(l_vtmp5);
    e.get(a);
    e.get(b);
    e.simd(ext_hi);
    if (kind == 2) {
        const c: [16]u8 = .{ 0, 0x40, 0, 0, 0, 0x40, 0, 0, 0, 0x40, 0, 0, 0, 0x40, 0, 0 };
        avxConst(e, c);
        e.op(0xfd);
        e.uleb(0xae);
    }
    e.k32(if (kind == 2) 15 else 16);
    e.op(0xfd);
    e.uleb(if (kind == 2) 0xac else 0xad);
    e.set(l_vtmp6);
    e.get(l_vtmp5);
    e.get(l_vtmp6);
    e.op(0xfd);
    e.uleb(if (kind == 2) 0x85 else 0x86); // narrow s / u
    e.set(dst);
}

fn emitAvxMulH(e: *Emit, ins: *const Insn, pc: u64, next: u64, kind: u8) void {
    const hi = ins.vex_l;
    const bp = avxRmPair(e, ins, pc, next, hi);
    avxMulHLane(e, xmmLocal(ins.vvvv), bp.lo, xmmLocal(ins.reg), kind);
    if (hi) {
        avxMulHLane(e, ymmLocal(ins.vvvv), bp.hi, ymmLocal(ins.reg), kind);
    } else zeroV128Local(e, ymmLocal(ins.reg));
}

fn avxSadLane(e: *Emit, a: u32, b: u32, dst: u32) void {
    e.get(a);
    e.get(b);
    e.op(0xfd);
    e.uleb(0x79); // i8x16.max_u
    e.get(a);
    e.get(b);
    e.op(0xfd);
    e.uleb(0x77); // i8x16.min_u
    e.op(0xfd);
    e.uleb(0x71); // i8x16.sub
    e.set(l_vtmp5);
    // sum group 0 into l_t0, group 1 into l_t1
    inline for (0..2) |g| {
        e.k32(0);
        for (0..8) |k| {
            e.get(l_vtmp5);
            e.op(0xfd);
            e.uleb(0x16);
            e.uleb(g * 8 + k);
            e.op(0x6a);
        }
        e.op(W.i64_ext_u);
        e.set(if (g == 0) l_t0 else l_t1);
    }
    e.op(0xfd);
    e.uleb(0x0c);
    e.ops(&zero16);
    e.set(l_vtmp3);
    inline for (0..2) |g| {
        e.get(l_vtmp3);
        e.get(if (g == 0) l_t0 else l_t1);
        e.op(W.i32_wrap);
        e.op(0xfd);
        e.uleb(0x1a); // i16x8.replace_lane
        e.uleb(g * 4); // qword g, word 0
        e.set(l_vtmp3);
    }
    e.get(l_vtmp3);
    e.set(dst);
}

fn emitAvxSad(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const hi = ins.vex_l;
    const bp = avxRmPair(e, ins, pc, next, hi);
    avxSadLane(e, xmmLocal(ins.vvvv), bp.lo, xmmLocal(ins.reg));
    if (hi) {
        avxSadLane(e, ymmLocal(ins.vvvv), bp.hi, ymmLocal(ins.reg));
    } else zeroV128Local(e, ymmLocal(ins.reg));
}

fn emitAvxPalignr(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const hi = ins.vex_l;
    const bp = avxRmPair(e, ins, pc, next, hi);
    const imm: u8 = @truncate(ins.imm);
    inline for (0..2) |lane| {
        if (lane == 0 or hi) {
            const a: u32 = if (lane == 0) xmmLocal(ins.vvvv) else ymmLocal(ins.vvvv);
            const b: u32 = if (lane == 0) bp.lo else bp.hi;
            const d: u32 = if (lane == 0) xmmLocal(ins.reg) else ymmLocal(ins.reg);
            var mask: [16]u8 = undefined;
            if (imm >= 32) {
                zeroV128Local(e, d);
            } else if (imm < 16) {
                inline for (0..16) |i| {
                    const k = @as(u16, imm) + i;
                    mask[i] = if (k < 16) @intCast(16 + k) else @intCast(k - 16);
                }
                e.get(a);
                e.get(b);
                e.op(0xfd);
                e.uleb(0x0d);
                e.ops(&mask);
                e.set(d);
            } else {
                inline for (0..16) |i| {
                    const k = imm - 16 + i;
                    mask[i] = if (k < 16) @intCast(k) else 16;
                }
                e.get(a);
                e.op(0xfd);
                e.uleb(0x0c);
                e.ops(&zero16);
                e.op(0xfd);
                e.uleb(0x0d);
                e.ops(&mask);
                e.set(d);
            }
        }
    }
    if (!hi) zeroV128Local(e, ymmLocal(ins.reg));
}

/// Leave an i32 condition on the stack: the mask element's sign bit.
/// `esz` is the element size (1/4/8); the mask register is `mask_reg`.
fn avxMaskOn(e: *Emit, mask_reg: u4, esz: u8, i: u32) void {
    const per: u32 = 16 / esz;
    const lane = i / per;
    const idx = i % per;
    e.get(if (lane == 0) xmmLocal(mask_reg) else ymmLocal(mask_reg));
    e.op(0xfd);
    e.uleb(switch (esz) {
        4 => 0x1b, // i32x4.extract_lane
        8 => 0x1d, // i64x2.extract_lane
        else => 0x15, // i8x16.extract_lane_s
    });
    e.uleb(idx);
    if (esz == 8) {
        e.k64(0);
        e.op(W.i64_lt_s);
    } else {
        e.k32(0);
        e.op(0x48); // i32.lt_s
    }
}

fn avxElementAddr(e: *Emit, base: u32, i: u32, esz: u8) void {
    e.get(base);
    if (i != 0) {
        e.k64(@as(u64, i) * esz);
        e.op(W.i64_add);
    }
    e.set(l_va);
}

/// VMASKMOVPS/PD, VPMASKMOVD/Q load: only masked-in elements are read and
/// all others (including the upper VL lanes) are zero. A masked-in element
/// that hits a bad/absent page hands back before any guest write.
fn avxMaskedLoad(e: *Emit, ins: *const Insn, pc: u64, next: u64, esz: u8) void {
    const hi = ins.vex_l;
    const total: u32 = if (hi) (if (esz == 4) 8 else 4) else (if (esz == 4) 4 else 2);
    emitEa(e, ins, next, true);
    e.set(l_t0); // EA base
    zeroV128Local(e, l_vtmp3);
    if (hi) zeroV128Local(e, l_vtmp4);
    var i: u32 = 0;
    while (i < total) : (i += 1) {
        avxMaskOn(e, ins.vvvv, esz, i);
        e.open(0x04, W.void_t);
        avxElementAddr(e, l_t0, i, esz);
        tlbRead(e, pc, esz);
        memLoad(e, esz);
        e.set(l_t1);
        const per: u32 = 16 / esz;
        const lane = i / per;
        const idx = i % per;
        const dst: u32 = if (lane == 0) l_vtmp3 else l_vtmp4;
        e.get(dst);
        e.get(l_t1);
        if (esz != 8) e.op(W.i32_wrap);
        e.simd(switch (esz) {
            4 => 0x1c, // i32x4.replace_lane
            8 => 0x1e, // i64x2.replace_lane
            else => 0x17, // i8x16.replace_lane
        });
        e.uleb(idx);
        e.set(dst);
        e.close();
    }
    e.get(l_vtmp3);
    e.set(xmmLocal(ins.reg));
    if (hi) {
        e.get(l_vtmp4);
        e.set(ymmLocal(ins.reg));
    } else zeroV128Local(e, ymmLocal(ins.reg));
}

/// VMASKMOVPS/PD, VPMASKMOVD/Q store. All masked-in elements are checked
/// for write access before the first store so a faulting instruction never
/// leaves a partial write that the interpreter would repeat.
fn avxMaskedStore(e: *Emit, ins: *const Insn, pc: u64, next: u64, esz: u8) void {
    const hi = ins.vex_l;
    const total: u32 = if (hi) (if (esz == 4) 8 else 4) else (if (esz == 4) 4 else 2);
    emitEa(e, ins, next, true);
    e.set(l_t0); // EA base
    var i: u32 = 0;
    while (i < total) : (i += 1) {
        avxMaskOn(e, ins.vvvv, esz, i);
        e.open(0x04, W.void_t);
        avxElementAddr(e, l_t0, i, esz);
        tlbWriteCheck(e, pc, esz);
        e.close();
    }
    i = 0;
    while (i < total) : (i += 1) {
        avxMaskOn(e, ins.vvvv, esz, i);
        e.open(0x04, W.void_t);
        avxElementAddr(e, l_t0, i, esz);
        tlbWriteCheck(e, pc, esz);
        const per: u32 = 16 / esz;
        const lane = i / per;
        const idx = i % per;
        e.get(if (lane == 0) xmmLocal(ins.reg) else ymmLocal(ins.reg));
        e.op(0xfd);
        e.uleb(switch (esz) {
            4 => 0x1b,
            8 => 0x1d,
            else => 0x16, // i8x16.extract_lane_u
        });
        e.uleb(idx);
        if (esz != 8) e.op(W.i64_ext_u);
        e.set(l_val);
        memStore(e, esz);
        e.close();
    }
}

/// VMASKMOVDQU: byte store to [rdi], data in ModRM.reg, mask in ModRM.rm.
fn avxMaskmovdqu(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    _ = next;
    e.get(gprLocal(7));
    e.set(l_t0);
    var i: u32 = 0;
    while (i < 16) : (i += 1) {
        avxMaskOn(e, ins.rm, 1, i);
        e.open(0x04, W.void_t);
        avxElementAddr(e, l_t0, i, 1);
        tlbWriteCheck(e, pc, 1);
        e.close();
    }
    i = 0;
    while (i < 16) : (i += 1) {
        avxMaskOn(e, ins.rm, 1, i);
        e.open(0x04, W.void_t);
        avxElementAddr(e, l_t0, i, 1);
        tlbWriteCheck(e, pc, 1);
        e.get(xmmLocal(ins.reg));
        e.op(0xfd);
        e.uleb(0x16); // i8x16.extract_lane_u
        e.uleb(i);
        e.op(W.i64_ext_u);
        e.set(l_val);
        memStore(e, 1);
        e.close();
    }
}

// ---- EVEX narrow subset ----------------------------------------------------------
//
// ZMM0..15 live as four 128-bit quarters: xmm (q0), ymm_hi (q1), and the
// ABI's zmm_hi256/zmm_hi384 words (q2/q3). The low two use v128 locals;
// q2/q3 are read/written through memory. Opmask k0..k7 are i64 locals.

fn zmmQOff(reg: u5, q: u2) u64 {
    if (reg >= 16) {
        return switch (q) {
            0 => @offsetOf(Regs, "zmm16_lo") + @as(u64, reg - 16) * 16,
            1 => @offsetOf(Regs, "zmm16_hi") + @as(u64, reg - 16) * 16,
            2 => @offsetOf(Regs, "zmm_hi256") + @as(u64, reg) * 16,
            else => @offsetOf(Regs, "zmm_hi384") + @as(u64, reg) * 16,
        };
    }
    return switch (q) {
        2 => @offsetOf(Regs, "zmm_hi256") + @as(u64, reg) * 16,
        else => @offsetOf(Regs, "zmm_hi384") + @as(u64, reg) * 16,
    };
}

fn zmmQLoad(e: *Emit, reg: u5, q: u2, out: u32) void {
    if (reg < 16 and q == 0) {
        e.get(xmmLocal(@intCast(reg)));
        e.set(out);
    } else if (reg < 16 and q == 1) {
        e.get(ymmLocal(@intCast(reg)));
        e.set(out);
    } else {
        e.get(l_x);
        e.op(0xfd);
        e.uleb(0x00); // v128.load
        e.uleb(0);
        e.uleb(zmmQOff(reg, q));
        e.set(out);
    }
}

fn zmmQStore(e: *Emit, reg: u5, q: u2, src: u32) void {
    if (reg < 16 and q == 0) {
        e.get(src);
        e.set(xmmLocal(@intCast(reg)));
    } else if (reg < 16 and q == 1) {
        e.get(src);
        e.set(ymmLocal(@intCast(reg)));
    } else {
        e.get(l_x);
        e.get(src);
        e.op(0xfd);
        e.uleb(0x0b); // v128.store
        e.uleb(0);
        e.uleb(zmmQOff(reg, q));
    }
}

fn zmmQZero(e: *Emit, reg: u5, q: u2) void {
    e.op(0xfd);
    e.uleb(0x0c);
    e.ops(&zero16);
    e.set(l_vtmp6);
    zmmQStore(e, reg, q, l_vtmp6);
}

fn evexQuarters(ins: *const Insn) u3 {
    return switch (ins.evex_ll) {
        0 => 1,
        1 => 2,
        else => 4,
    };
}

/// 0/1 i64 condition: bit `idx` of the mask local is set.
fn evexElemOn(e: *Emit, kmask: u32, idx: u32) void {
    e.get(kmask);
    e.k64(@as(u64, 1) << @intCast(idx));
    e.op(W.i64_and);
    e.k64(0);
    e.op(W.i64_ne);
}

/// Build a 128-bit lane mask (all ones per active dword/qword) from k bits
/// starting at `first`.
fn evexElemMask(e: *Emit, kmask: u32, first: u32, elem: u8, out: u32) void {
    e.op(0xfd);
    e.uleb(0x0c);
    e.ops(&zero16);
    e.set(out);
    const per: u32 = 16 / elem;
    var j: u32 = 0;
    while (j < per) : (j += 1) {
        // lane = 0 - ((k >> bit) & 1): all ones when active, zero otherwise.
        if (elem == 8) {
            e.k64(0);
            e.get(kmask);
            e.k64(@as(u64, first + j));
            e.op(W.i64_shr_u);
            e.k64(1);
            e.op(W.i64_and);
            e.op(W.i64_sub);
            e.set(l_t1);
        } else {
            e.k32(0);
            e.get(kmask);
            e.k64(@as(u64, first + j));
            e.op(W.i64_shr_u);
            e.k64(1);
            e.op(W.i64_and);
            e.op(W.i32_wrap);
            e.op(0x6b); // i32.sub
            e.op(W.i64_ext_u);
            e.set(l_t1);
        }
        e.get(out);
        e.get(l_t1);
        if (elem != 8) e.op(W.i32_wrap);
        e.simd(switch (elem) {
            1 => 0x17, // i8x16.replace_lane
            2 => 0x1a, // i16x8.replace_lane
            4 => 0x1c, // i32x4.replace_lane
            else => 0x1e, // i64x2.replace_lane
        });
        e.uleb(j);
        e.set(out);
    }
}

fn evexMemBase(e: *Emit, ins: *const Insn, next: u64) void {
    emitEa(e, ins, next, true);
    e.set(l_t0); // base EA
}

fn evexQuarterAddr(e: *Emit, q: u2) void {
    e.get(l_t0);
    if (q != 0) {
        e.k64(@as(u64, q) * 16);
        e.op(W.i64_add);
    }
    e.set(l_va);
}

fn evexOpSub(form: u8) u32 {
    return switch (form) {
        0 => 0xae, // i32x4.add
        1 => 0xce, // i64x2.add
        2 => 0xb1, // i32x4.sub
        3 => 0xd1, // i64x2.sub
        4, 5 => 0x4e, // and
        6, 7 => 0x50, // or
        else => 0x51, // xor
    };
}

fn evexCmpVec(e: *Emit, pred: u8, unsigned: bool, elem: u8, a: u32, b: u32, out: u32) void {
    if (pred == 3) {
        e.op(0xfd);
        e.uleb(0x0c);
        e.ops(&zero16);
        e.set(out);
        return;
    }
    if (pred == 7) {
        e.op(0xfd);
        e.uleb(0x0c);
        e.ops(&([_]u8{0xff} ** 16));
        e.set(out);
        return;
    }
    var opc: u32 = 0;
    var flip = false;
    const q = elem == 8;
    switch (pred) {
        0 => opc = if (q) 0xd6 else 0x37, // eq
        4 => opc = if (q) 0xd7 else 0x38, // ne
        1 => {
            if (unsigned and q) {
                flip = true;
                opc = 0xd8;
            } else opc = if (q) 0xd8 else if (unsigned) 0x3a else 0x39;
        },
        2 => {
            if (unsigned and q) {
                flip = true;
                opc = 0xda;
            } else opc = if (q) 0xda else if (unsigned) 0x3e else 0x3d;
        },
        5 => {
            if (unsigned and q) {
                flip = true;
                opc = 0xdb;
            } else opc = if (q) 0xdb else if (unsigned) 0x40 else 0x3f;
        },
        else => { // 6 gt
            if (unsigned and q) {
                flip = true;
                opc = 0xd9;
            } else opc = if (q) 0xd9 else if (unsigned) 0x3c else 0x3b;
        },
    }
    const sign: [16]u8 = .{ 0, 0, 0, 0, 0, 0, 0, 0x80, 0, 0, 0, 0, 0, 0, 0, 0x80 };
    e.get(a);
    if (flip) {
        avxConst(e, sign);
        e.op(0xfd);
        e.uleb(0x51);
    }
    e.get(b);
    if (flip) {
        avxConst(e, sign);
        e.op(0xfd);
        e.uleb(0x51);
    }
    e.op(0xfd);
    e.uleb(opc);
    e.set(out);
}

fn evexLoadBcast(e: *Emit, ins: *const Insn, pc: u64, next: u64, elem: u8) void {
    evexMemBase(e, ins, next);
    evexQuarterAddr(e, 0);
    tlbRead(e, pc, elem);
    memLoad(e, elem);
    if (elem == 4) e.op(W.i32_wrap);
    e.op(0xfd);
    e.uleb(if (elem == 8) 0x12 else 0x11); // i64x2/i32x4.splat
    e.set(l_vtmp2);
}

fn emitEvexInt(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const ll = ins.evex_ll;
    const quarters = evexQuarters(ins);
    const elem: u8 = if (ins.form & 1 != 0) 8 else 4;
    const per_q: u32 = 16 / elem;
    const mask = ins.evex_mask;
    const dst: u5 = @intCast(ins.evex_reg);
    const a4: u5 = @intCast(ins.evex_v);
    const b4: u5 = @intCast(ins.evex_rm);
    const sub = evexOpSub(ins.form);
    const bcast = ins.mem and ins.evex_b;
    if (ins.mem) {
        if (bcast) {
            evexLoadBcast(e, ins, pc, next, elem);
        } else {
            evexMemBase(e, ins, next);
            evexQuarterAddr(e, 0);
            tlbRead(e, pc, @as(u8, 16) << @intCast(ll));
        }
    }
    var q: u3 = 0;
    while (q < quarters) : (q += 1) {
        zmmQLoad(e, a4, @intCast(q), l_vtmp3);
        if (ins.mem) {
            if (bcast) {
                e.get(l_vtmp2);
                e.set(l_vtmp4);
            } else {
                evexQuarterAddr(e, @intCast(q));
                memLoad128(e);
                e.set(l_vtmp4);
            }
        } else zmmQLoad(e, b4, @intCast(q), l_vtmp4);
        e.get(l_vtmp3);
        e.get(l_vtmp4);
        e.op(0xfd);
        e.uleb(sub);
        e.set(l_vtmp5);
        if (mask == 0) {
            zmmQStore(e, dst, @intCast(q), l_vtmp5);
        } else {
            evexElemMask(e, kLocal(@intCast(mask)), @as(u32, q) * per_q, elem, l_vtmp6);
            if (ins.evex_zero) {
                zeroV128Local(e, l_vtmp3);
            } else zmmQLoad(e, dst, @intCast(q), l_vtmp3);
            avxBitselectV(e, l_vtmp3, l_vtmp5, l_vtmp6, l_vtmp4);
            zmmQStore(e, dst, @intCast(q), l_vtmp4);
        }
    }
    var qz: u3 = q;
    while (qz < 4) : (qz += 1) zmmQZero(e, dst, @intCast(qz));
}

/// EVEX packed FP logical ops (VAND/VANDN/VOR/VXOR PS/PD). These are
/// bitwise and therefore exact without the deferred packed-float flags
/// and rounding work.
fn emitEvexFpLog(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const ll = ins.evex_ll;
    const quarters = evexQuarters(ins);
    const elem: u8 = if (ins.form & 1 != 0) 8 else 4;
    const per_q: u32 = 16 / elem;
    const mask = ins.evex_mask;
    const dst: u5 = @intCast(ins.evex_reg);
    const a4: u5 = @intCast(ins.evex_v);
    const b4: u5 = @intCast(ins.evex_rm);
    const bcast = ins.mem and ins.evex_b;
    const andn = ins.form == 14 or ins.form == 15;
    const op: u32 = switch (ins.form) {
        12, 13 => 0x4e, // and
        14, 15 => 0x4f, // andnot
        16, 17 => 0x50, // or
        else => 0x51, // xor
    };
    if (ins.mem) {
        if (bcast) {
            evexLoadBcast(e, ins, pc, next, elem);
        } else {
            evexMemBase(e, ins, next);
            evexQuarterAddr(e, 0);
            tlbRead(e, pc, @as(u8, 16) << @intCast(ll));
        }
    }
    var q: u3 = 0;
    while (q < quarters) : (q += 1) {
        zmmQLoad(e, a4, @intCast(q), l_vtmp3);
        if (ins.mem) {
            if (bcast) {
                e.get(l_vtmp2);
                e.set(l_vtmp4);
            } else {
                evexQuarterAddr(e, @intCast(q));
                memLoad128(e);
                e.set(l_vtmp4);
            }
        } else zmmQLoad(e, b4, @intCast(q), l_vtmp4);
        if (andn) {
            // wasm andnot is a & ~b; x86 ANDN is ~a & b.
            e.get(l_vtmp4);
            e.get(l_vtmp3);
        } else {
            e.get(l_vtmp3);
            e.get(l_vtmp4);
        }
        e.op(0xfd);
        e.uleb(op);
        e.set(l_vtmp5);
        if (mask == 0) {
            zmmQStore(e, dst, @intCast(q), l_vtmp5);
        } else {
            evexElemMask(e, kLocal(@intCast(mask)), @as(u32, q) * per_q, elem, l_vtmp6);
            if (ins.evex_zero) {
                zeroV128Local(e, l_vtmp3);
            } else zmmQLoad(e, dst, @intCast(q), l_vtmp3);
            avxBitselectV(e, l_vtmp3, l_vtmp5, l_vtmp6, l_vtmp4);
            zmmQStore(e, dst, @intCast(q), l_vtmp4);
        }
    }
    var qz: u3 = q;
    while (qz < 4) : (qz += 1) zmmQZero(e, dst, @intCast(qz));
}

fn emitEvexCmp(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const ll = ins.evex_ll;
    const quarters = evexQuarters(ins);
    const form = ins.form;
    if (form >= 22) {
        // VPMOVB2M/W2M/D2M/Q2M: k[i] = sign bit of the r/m lane.
        const melem: u8 = switch (form) {
            22 => 1,
            23 => 2,
            24 => 4,
            else => 8,
        };
        const mper: u32 = 16 / melem;
        const b4: u5 = @intCast(ins.evex_rm);
        if (ins.mem) {
            evexMemBase(e, ins, next);
            evexQuarterAddr(e, 0);
            tlbRead(e, pc, @as(u8, 16) << @intCast(ll));
        }
        e.k64(0);
        e.set(l_t0);
        var mq: u3 = 0;
        while (mq < quarters) : (mq += 1) {
            if (ins.mem) {
                evexQuarterAddr(e, @intCast(mq));
                memLoad128(e);
                e.set(l_vtmp3);
            } else zmmQLoad(e, b4, @intCast(mq), l_vtmp3);
            e.get(l_vtmp3);
            avxConst(e, [_]u8{0} ** 16);
            e.op(0xfd);
            e.uleb(switch (melem) {
                1 => 0x25, // i8x16.lt_s
                2 => 0x2f, // i16x8.lt_s
                4 => 0x39, // i32x4.lt_s
                else => 0xd8, // i64x2.lt_s
            });
            e.op(0xfd);
            e.uleb(switch (melem) {
                1 => 0x64, // i8x16.bitmask
                2 => 0x84, // i16x8.bitmask
                4 => 0xa4, // i32x4.bitmask
                else => 0xc4, // i64x2.bitmask
            });
            e.op(W.i64_ext_u);
            if (mq != 0) {
                e.k64(@as(u64, mq) * mper);
                e.op(W.i64_shl);
            }
            e.get(l_t0);
            e.op(W.i64_or);
            e.set(l_t0);
        }
        e.get(l_t0);
        e.set(kLocal(@intCast(ins.evex_reg & 7)));
        return;
    }
    const is_test = form >= 14 and form <= 21;
    const elem: u8 = if (is_test)
        switch (form) {
            15, 19 => 8,
            16, 20 => 1,
            17, 21 => 2,
            else => 4,
        }
    else if (form == 1 or form == 3 or form == 11 or form == 13) 8 else 4;
    const per_q: u32 = 16 / elem;
    const a4: u5 = @intCast(ins.evex_v);
    const b4: u5 = @intCast(ins.evex_rm);
    const bcast = ins.mem and ins.evex_b;
    var pred: u8 = 0;
    var unsigned = false;
    switch (form) {
        0, 1 => pred = 0,
        2, 3 => pred = 6,
        10, 11 => pred = @truncate(ins.imm & 7),
        12, 13 => {
            pred = @truncate(ins.imm & 7);
            unsigned = true;
        },
        else => pred = 0,
    }
    if (ins.mem) {
        if (bcast) {
            evexLoadBcast(e, ins, pc, next, elem);
        } else {
            evexMemBase(e, ins, next);
            evexQuarterAddr(e, 0);
            tlbRead(e, pc, @as(u8, 16) << @intCast(ll));
        }
    }
    e.k64(0);
    e.set(l_t0);
    var q: u3 = 0;
    while (q < quarters) : (q += 1) {
        zmmQLoad(e, a4, @intCast(q), l_vtmp3);
        if (ins.mem) {
            if (bcast) {
                e.get(l_vtmp2);
                e.set(l_vtmp4);
            } else {
                evexQuarterAddr(e, @intCast(q));
                memLoad128(e);
                e.set(l_vtmp4);
            }
        } else zmmQLoad(e, b4, @intCast(q), l_vtmp4);
        if (is_test) {
            e.get(l_vtmp3);
            e.get(l_vtmp4);
            e.op(0xfd);
            e.uleb(0x4e); // and
            avxConst(e, [_]u8{0} ** 16);
            e.op(0xfd);
            e.uleb(if (form <= 17) switch (elem) {
                1 => 0x24, // i8x16.ne
                2 => 0x2e, // i16x8.ne
                4 => 0x38, // i32x4.ne
                else => 0xd7, // i64x2.ne
            } else switch (elem) {
                1 => 0x23,
                2 => 0x2d,
                4 => 0x37,
                else => 0xd6,
            });
            e.set(l_vtmp5);
        } else evexCmpVec(e, pred, unsigned, elem, l_vtmp3, l_vtmp4, l_vtmp5);
        e.get(l_vtmp5);
        e.op(0xfd);
        e.uleb(switch (elem) {
            1 => 0x64, // i8x16.bitmask
            2 => 0x84, // i16x8.bitmask
            4 => 0xa4, // i32x4.bitmask
            else => 0xc4, // i64x2.bitmask
        });
        e.op(W.i64_ext_u);
        if (q != 0) {
            e.k64(@as(u64, q) * per_q);
            e.op(W.i64_shl);
        }
        e.get(l_t0);
        e.op(W.i64_or);
        e.set(l_t0);
    }
    if (ins.evex_mask != 0) {
        e.get(l_t0);
        e.get(kLocal(@intCast(ins.evex_mask)));
        e.op(W.i64_and);
        e.set(l_t0);
    }
    e.get(l_t0);
    e.set(kLocal(@intCast(ins.evex_reg & 7)));
}

fn emitEvexBcast(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const quarters = evexQuarters(ins);
    const elem: u8 = switch (ins.form) {
        0, 8 => 1,
        1, 9 => 2,
        2, 5, 6 => 4,
        else => 8,
    };
    const per_q: u32 = 16 / elem;
    const mask = ins.evex_mask;
    const dst: u5 = @intCast(ins.evex_reg);
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, elem);
        memLoad(e, elem);
        if (elem != 8) e.op(W.i32_wrap);
    } else if (ins.form == 4 or ins.form == 5) {
        // VPBROADCASTMB2Q / VPBROADCASTMW2D: low 8/16 mask bits, zero
        // extended, into every lane.
        e.get(kLocal(@intCast(ins.evex_rm & 7)));
        e.k64(if (ins.form == 4) 0xff else 0xffff);
        e.op(W.i64_and);
        if (elem != 8) e.op(W.i32_wrap);
    } else if (ins.form >= 6) {
        // EVEX 0F38 58/59: broadcast the low element of an XMM register
        // (registers 16..31 take the ABI's zmm16_lo word).
        if (ins.evex_rm < 16) {
            e.get(xmmLocal(@intCast(ins.evex_rm)));
        } else {
            zmmQLoad(e, @intCast(ins.evex_rm), 0, l_vtmp3);
            e.get(l_vtmp3);
        }
        e.op(0xfd);
        e.uleb(if (elem == 8) 0x1d else if (elem == 4) 0x1b else if (elem == 2) 0x19 else 0x16);
        e.uleb(0);
        if (elem != 8) e.op(W.i64_ext_u);
        if (elem != 8) e.op(W.i32_wrap);
    } else {
        // EVEX 0F38 7A/7B/7C/7D: broadcast from a GPR / memory.
        getReg(e, @intCast(ins.evex_rm), elem, true);
        if (elem != 8) e.op(W.i32_wrap);
    }
    e.op(0xfd);
    e.uleb(switch (elem) {
        1 => 0x0f, // i8x16.splat
        2 => 0x10, // i16x8.splat
        4 => 0x11, // i32x4.splat
        else => 0x12, // i64x2.splat
    });
    e.set(l_vtmp5);
    var q: u3 = 0;
    while (q < quarters) : (q += 1) {
        if (mask == 0) {
            zmmQStore(e, dst, @intCast(q), l_vtmp5);
        } else {
            evexElemMask(e, kLocal(@intCast(mask)), @as(u32, q) * per_q, elem, l_vtmp6);
            if (ins.evex_zero) {
                zeroV128Local(e, l_vtmp3);
            } else zmmQLoad(e, dst, @intCast(q), l_vtmp3);
            avxBitselectV(e, l_vtmp3, l_vtmp5, l_vtmp6, l_vtmp4);
            zmmQStore(e, dst, @intCast(q), l_vtmp4);
        }
    }
    var qz: u3 = q;
    while (qz < 4) : (qz += 1) zmmQZero(e, dst, @intCast(qz));
}

fn evexMoveElem(form: u8) u8 {
    return switch (form) {
        0 => 1,
        1 => 2,
        2, 4, 6 => 4,
        else => 8,
    };
}

fn emitEvexMove(e: *Emit, ins: *const Insn, pc: u64, next: u64, load: bool) void {
    const ll = ins.evex_ll;
    const quarters = evexQuarters(ins);
    const elem = evexMoveElem(ins.form);
    const per_q: u32 = 16 / elem;
    const mask = ins.evex_mask;
    const aligned = ins.form >= 4;
    const reg4: u5 = @intCast(ins.evex_reg);
    const rm4: u5 = @intCast(ins.evex_rm);
    if (ins.mem) {
        evexMemBase(e, ins, next);
        evexQuarterAddr(e, 0);
        if (aligned) avxAlignCheck(e, pc, !load, (@as(u64, 16) << @intCast(ll)) - 1);
        if (load) tlbRead(e, pc, @as(u8, 16) << @intCast(ll)) else tlbWriteCheck(e, pc, @as(u8, 16) << @intCast(ll));
    }
    if (load) {
        var q: u3 = 0;
        while (q < quarters) : (q += 1) {
            if (ins.mem) {
                evexQuarterAddr(e, @intCast(q));
                memLoad128(e);
                e.set(l_vtmp3);
            } else zmmQLoad(e, rm4, @intCast(q), l_vtmp3);
            if (mask == 0) {
                zmmQStore(e, reg4, @intCast(q), l_vtmp3);
            } else {
                evexElemMask(e, kLocal(@intCast(mask)), @as(u32, q) * per_q, elem, l_vtmp4);
                if (ins.evex_zero) {
                    zeroV128Local(e, l_vtmp6);
                } else zmmQLoad(e, reg4, @intCast(q), l_vtmp6);
                avxBitselectV(e, l_vtmp6, l_vtmp3, l_vtmp4, l_vtmp5);
                zmmQStore(e, reg4, @intCast(q), l_vtmp5);
            }
        }
        var qz: u3 = q;
        while (qz < 4) : (qz += 1) zmmQZero(e, reg4, @intCast(qz));
    } else if (!ins.mem) {
        // register -> register
        var q: u3 = 0;
        while (q < quarters) : (q += 1) {
            zmmQLoad(e, reg4, @intCast(q), l_vtmp3);
            if (mask == 0) {
                zmmQStore(e, rm4, @intCast(q), l_vtmp3);
            } else {
                evexElemMask(e, kLocal(@intCast(mask)), @as(u32, q) * per_q, elem, l_vtmp4);
                if (ins.evex_zero) {
                    zeroV128Local(e, l_vtmp6);
                } else zmmQLoad(e, rm4, @intCast(q), l_vtmp6);
                avxBitselectV(e, l_vtmp6, l_vtmp3, l_vtmp4, l_vtmp5);
                zmmQStore(e, rm4, @intCast(q), l_vtmp5);
            }
        }
        var qz: u3 = q;
        while (qz < 4) : (qz += 1) zmmQZero(e, rm4, @intCast(qz));
    } else if (mask == 0) {
        var q: u3 = 0;
        while (q < quarters) : (q += 1) {
            zmmQLoad(e, reg4, @intCast(q), l_vtmp3);
            evexQuarterAddr(e, @intCast(q));
            memStore128L(e, l_vtmp3);
        }
    } else {
        // masked store: only active elements are written; the full-range
        // write check above already validated the page for all of them.
        const total: u32 = (@as(u32, 16) << @intCast(ll)) / elem;
        var i: u32 = 0;
        while (i < total) : (i += 1) {
            evexElemOn(e, kLocal(@intCast(mask)), i);
            e.open(0x04, W.void_t);
            const qq: u2 = @intCast(i / per_q);
            const idx = i % per_q;
            e.get(l_t0);
            if (i != 0) {
                e.k64(@as(u64, i) * elem);
                e.op(W.i64_add);
            }
            e.set(l_va);
            zmmQLoad(e, reg4, qq, l_vtmp3);
            e.get(l_vtmp3);
            e.op(0xfd);
            e.uleb(switch (elem) {
                1 => 0x16, // i8x16.extract_lane_u
                2 => 0x19, // i16x8.extract_lane_u
                4 => 0x1b, // i32x4.extract_lane
                else => 0x1d, // i64x2.extract_lane
            });
            e.uleb(idx);
            if (elem != 8) e.op(W.i64_ext_u);
            e.set(l_val);
            memStore(e, elem);
            e.close();
        }
    }
}

fn evexPermStoreMasked(e: *Emit, ins: *const Insn, q: u3, elem: u8, per_q: u32, val: u32) void {
    const dst: u5 = @intCast(ins.evex_reg);
    if (ins.evex_mask == 0) {
        zmmQStore(e, dst, @intCast(q), val);
        return;
    }
    evexElemMask(e, kLocal(@intCast(ins.evex_mask)), @as(u32, q) * per_q, elem, l_vtmp6);
    if (ins.evex_zero) {
        zeroV128Local(e, l_vtmp2);
    } else zmmQLoad(e, dst, @intCast(q), l_vtmp2);
    avxBitselectV(e, l_vtmp2, val, l_vtmp6, l_vtmp5);
    zmmQStore(e, dst, @intCast(q), l_vtmp5);
}

fn emitEvexPermD(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const ll = ins.evex_ll;
    const quarters = evexQuarters(ins);
    const elem: u8 = if (ins.form & 1 != 0) 8 else 4;
    const per_q: u32 = 16 / elem;
    const lm1: u8 = @intCast(per_q - 1);
    const nl: u8 = @intCast((@as(u32, 16) << @intCast(ll)) / elem - 1);
    const logper: u3 = if (elem == 8) 1 else 2;
    const sh: u3 = if (elem == 8) 3 else 2;
    const dst: u5 = @intCast(ins.evex_reg);
    const idx4: u5 = @intCast(ins.evex_v);
    const data4: u5 = @intCast(ins.evex_rm);
    if (ins.mem) {
        evexMemBase(e, ins, next);
        evexQuarterAddr(e, 0);
        tlbRead(e, pc, @as(u8, 16) << @intCast(ll));
    }
    const bmask: [16]u8 = if (elem == 4)
        .{ 0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12 }
    else
        .{ 0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8 };
    const addv: [16]u8 = if (elem == 4)
        .{ 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3 }
    else
        .{ 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7 };
    var q: u3 = 0;
    while (q < quarters) : (q += 1) {
        zmmQLoad(e, idx4, @intCast(q), l_vtmp3);
        e.get(l_vtmp3);
        e.get(l_vtmp3);
        e.op(0xfd);
        e.uleb(0x0d);
        e.ops(&bmask);
        e.set(l_vtmp3);
        // idxm = idxb & (n-1)
        e.get(l_vtmp3);
        avxConst(e, @splat(nl));
        e.op(0xfd);
        e.uleb(0x4e);
        e.set(l_vtmp3);
        // within = ((idxm & (per-1)) << sh) + add
        e.get(l_vtmp3);
        avxConst(e, @splat(lm1));
        e.op(0xfd);
        e.uleb(0x4e);
        e.k32(sh);
        e.op(0xfd);
        e.uleb(0x6b);
        avxConst(e, addv);
        e.op(0xfd);
        e.uleb(0x6e);
        e.set(l_vtmp4);
        // qsel = (idx >> logper) & 3
        e.get(l_vtmp3);
        e.k32(logper);
        e.op(0xfd);
        e.uleb(0x6d);
        avxConst(e, @splat(3));
        e.op(0xfd);
        e.uleb(0x4e);
        e.set(l_vtmp3);
        zeroV128Local(e, l_vtmp5);
        var r: u3 = 0;
        while (r < quarters) : (r += 1) {
            if (ins.mem) {
                evexQuarterAddr(e, @intCast(r));
                memLoad128(e);
                e.set(l_vtmp6);
            } else zmmQLoad(e, data4, @intCast(r), l_vtmp6);
            e.get(l_vtmp6);
            e.get(l_vtmp4);
            e.op(0xfd);
            e.uleb(0x0e); // swizzle
            e.set(l_vtmp2);
            e.get(l_vtmp3);
            avxConst(e, @splat(@intCast(r)));
            e.op(0xfd);
            e.uleb(0x23); // i8x16.eq
            e.set(l_vtmp6);
            avxBitselectV(e, l_vtmp5, l_vtmp2, l_vtmp6, l_vtmp5);
        }
        evexPermStoreMasked(e, ins, q, elem, per_q, l_vtmp5);
    }
    var qz: u3 = q;
    while (qz < 4) : (qz += 1) zmmQZero(e, dst, @intCast(qz));
}

/// Four per-quarter result locals used by the per-lane EVEX builders.
const evex_outq = [4]u32{ l_vtmp7, l_vtmp8, l_vtmp9, l_vtmp10 };

/// Initialise the four output quarters: merge from `dst` for lanes inside
/// the active VL, zero above it (or zero everywhere for a zeroing op).
fn evexInitOut(e: *Emit, dst: u5, quarters: u3, zero: bool) void {
    var q: u3 = 0;
    while (q < 4) : (q += 1) {
        if (q < quarters and !zero) {
            zmmQLoad(e, dst, @intCast(q), evex_outq[q]);
        } else zeroV128Local(e, evex_outq[q]);
    }
}

fn evexStoreOut(e: *Emit, dst: u5) void {
    var q: u3 = 0;
    while (q < 4) : (q += 1) zmmQStore(e, dst, @intCast(q), evex_outq[q]);
}

/// Prepare the r/m operand for a per-quarter full-vector or broadcast use.
fn evexOpPrepB(e: *Emit, ins: *const Insn, pc: u64, next: u64, elem: u8, bytes: u8) void {
    if (!ins.mem) return;
    if (ins.evex_b) {
        evexLoadBcast(e, ins, pc, next, elem);
    } else {
        evexMemBase(e, ins, next);
        evexQuarterAddr(e, 0);
        tlbRead(e, pc, bytes);
    }
}

fn evexLoadBQ(e: *Emit, ins: *const Insn, q: u3, out: u32) void {
    if (ins.mem) {
        if (ins.evex_b) {
            e.get(l_vtmp2);
            e.set(out);
        } else {
            evexQuarterAddr(e, @intCast(q));
            memLoad128(e);
            e.set(out);
        }
    } else zmmQLoad(e, @intCast(ins.evex_rm), @intCast(q), out);
}

fn elemMaskJit(width: u8) u64 {
    return if (width == 8) 0xffff_ffff_ffff_ffff else (@as(u64, 1) << @intCast(@as(u16, width) * 8)) - 1;
}

/// Shift/rotate one lane. Value in l_t0 (masked to `width` bytes), count in
/// l_t1; result replaces l_t0. Matches shiftLane() in the interpreter.
fn evexShiftValue(e: *Emit, op: u8, width: u8) void {
    const bits: u64 = @as(u64, width) * 8;
    const mask = elemMaskJit(width);
    e.get(l_t0);
    e.k64(mask);
    e.op(W.i64_and);
    e.set(l_t0);
    switch (op) {
        0 => { // shl
            e.get(l_t1);
            e.k64(bits);
            e.op(W.i64_ge_u);
            e.open(0x04, W.i64_t);
            e.k64(0);
            e.op(0x05);
            e.get(l_t0);
            e.get(l_t1);
            e.op(W.i64_shl);
            e.k64(mask);
            e.op(W.i64_and);
            e.close();
            e.set(l_t0);
        },
        1 => { // shr
            e.get(l_t1);
            e.k64(bits);
            e.op(W.i64_ge_u);
            e.open(0x04, W.i64_t);
            e.k64(0);
            e.op(0x05);
            e.get(l_t0);
            e.get(l_t1);
            e.op(W.i64_shr_u);
            e.close();
            e.set(l_t0);
        },
        2 => { // sra
            switch (width) {
                1 => {
                    e.get(l_t0);
                    e.op(W.i32_wrap);
                    e.op(0xc0); // i32.extend8_s
                    e.op(W.i64_ext_s);
                },
                2 => {
                    e.get(l_t0);
                    e.op(W.i32_wrap);
                    e.op(0xc1); // i32.extend16_s
                    e.op(W.i64_ext_s);
                },
                4 => {
                    e.get(l_t0);
                    e.op(W.i32_wrap);
                    e.op(W.i64_ext_s);
                },
                else => e.get(l_t0),
            }
            e.set(l_t2);
            e.get(l_t1);
            e.k64(bits);
            e.op(W.i64_ge_u);
            e.open(0x04, W.i64_t);
            e.get(l_t2);
            e.k64(bits - 1);
            e.op(W.i64_shr_s);
            e.k64(mask);
            e.op(W.i64_and);
            e.op(0x05);
            e.get(l_t2);
            e.get(l_t1);
            e.op(W.i64_shr_s);
            e.k64(mask);
            e.op(W.i64_and);
            e.close();
            e.set(l_t0);
        },
        else => { // rol / ror
            e.get(l_t0);
            e.set(l_t2);
            e.get(l_t1);
            e.k64(bits);
            e.op(W.i64_rem_u);
            e.set(l_a); // c
            e.get(l_a);
            e.k64(0);
            e.op(W.i64_eq);
            e.open(0x04, W.i64_t);
            e.get(l_t2);
            e.op(0x05);
            if (op == 3) {
                e.get(l_t2);
                e.get(l_a);
                e.op(W.i64_shl);
                e.get(l_t2);
                e.k64(bits);
                e.get(l_a);
                e.op(W.i64_sub);
                e.op(W.i64_shr_u);
                e.op(W.i64_or);
            } else {
                e.get(l_t2);
                e.get(l_a);
                e.op(W.i64_shr_u);
                e.get(l_t2);
                e.k64(bits);
                e.get(l_a);
                e.op(W.i64_sub);
                e.op(W.i64_shl);
                e.op(W.i64_or);
            }
            e.k64(mask);
            e.op(W.i64_and);
            e.close();
            e.set(l_t0);
        },
    }
}

fn emitEvexShiftI(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const elem: u8 = @as(u8, 1) << @as(u3, @intCast(ins.form >> 4));
    const op: u8 = ins.form & 0x0f;
    const n = (@as(u32, 16) << @as(u5, @intCast(ins.evex_ll))) / elem;
    const per: u32 = 16 / elem;
    const dst: u5 = @intCast(ins.evex_v);
    evexOpPrepB(e, ins, pc, next, elem, @as(u8, 16) << @intCast(ins.evex_ll));
    if (ins.mem) {
        e.get(l_t0);
        e.set(l_b); // keep the EA base across lane reads
    }
    evexInitOut(e, dst, evexQuarters(ins), ins.evex_zero and ins.evex_mask != 0);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0) {
            evexElemOn(e, kLocal(@intCast(ins.evex_mask)), i);
            e.open(0x04, W.void_t);
        }
        if (ins.mem) {
            evexMemElem(e, l_b, i * elem, elem);
        } else evexElemLoad(e, @intCast(ins.evex_rm), i, elem);
        e.k64(ins.imm);
        e.set(l_t1);
        evexShiftValue(e, op, elem);
        evexElemPut(e, evex_outq[i / per], i % per, elem);
        if (ins.evex_mask != 0) e.close();
    }
    evexStoreOut(e, dst);
}

fn evexShiftCount(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 16);
        memLoad128(e);
        e.set(l_vtmp6);
    } else zmmQLoad(e, @intCast(ins.evex_rm), 0, l_vtmp6);
    e.get(l_vtmp6);
    e.op(0xfd);
    e.uleb(0x1d); // i64x2.extract_lane
    e.uleb(0);
    e.set(l_t1);
}

fn emitEvexShiftR(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const elem: u8 = @as(u8, 1) << @as(u3, @intCast(ins.form >> 4));
    const op: u8 = ins.form & 0x0f;
    const n = (@as(u32, 16) << @as(u5, @intCast(ins.evex_ll))) / elem;
    const per: u32 = 16 / elem;
    const dst: u5 = @intCast(ins.evex_reg);
    evexShiftCount(e, ins, pc, next);
    evexInitOut(e, dst, evexQuarters(ins), ins.evex_zero and ins.evex_mask != 0);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0) {
            evexElemOn(e, kLocal(@intCast(ins.evex_mask)), i);
            e.open(0x04, W.void_t);
        }
        evexElemLoad(e, @intCast(ins.evex_v), i, elem);
        evexShiftValue(e, op, elem);
        evexElemPut(e, evex_outq[i / per], i % per, elem);
        if (ins.evex_mask != 0) e.close();
    }
    evexStoreOut(e, dst);
}

fn emitEvexShiftV(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const elem: u8 = @as(u8, 1) << @as(u3, @intCast(ins.form >> 4));
    const op: u8 = ins.form & 0x0f;
    const n = (@as(u32, 16) << @as(u5, @intCast(ins.evex_ll))) / elem;
    const per: u32 = 16 / elem;
    const dst: u5 = @intCast(ins.evex_reg);
    const bcast = ins.mem and ins.evex_b;
    if (ins.mem) {
        if (bcast) {
            evexLoadBcast(e, ins, pc, next, elem);
            e.get(l_vtmp2);
            e.op(0xfd);
            e.uleb(switch (elem) {
                1 => 0x16,
                2 => 0x19,
                4 => 0x1b,
                else => 0x1d,
            });
            e.uleb(0);
            if (elem != 8) e.op(W.i64_ext_u);
            e.set(l_b);
        } else {
            evexMemBase(e, ins, next);
            e.get(l_t0);
            e.set(l_b);
            evexQuarterAddr(e, 0);
            tlbRead(e, pc, @as(u8, 16) << @intCast(ins.evex_ll));
        }
    }
    evexInitOut(e, dst, evexQuarters(ins), ins.evex_zero and ins.evex_mask != 0);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0) {
            evexElemOn(e, kLocal(@intCast(ins.evex_mask)), i);
            e.open(0x04, W.void_t);
        }
        if (bcast) {
            e.get(l_b);
            e.set(l_t1);
        } else if (ins.mem) {
            evexMemElem(e, l_b, i * elem, elem);
            e.get(l_t0);
            e.set(l_t1);
        } else {
            evexElemLoad(e, @intCast(ins.evex_rm), i, elem);
            e.get(l_t0);
            e.set(l_t1);
        }
        evexElemLoad(e, @intCast(ins.evex_v), i, elem);
        evexShiftValue(e, op, elem);
        evexElemPut(e, evex_outq[i / per], i % per, elem);
        if (ins.evex_mask != 0) e.close();
    }
    evexStoreOut(e, dst);
}

fn emitEvexAbs(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const elem: u8 = @as(u8, 1) << @as(u3, @intCast(ins.form));
    const quarters = evexQuarters(ins);
    const per: u32 = 16 / elem;
    evexOpPrepB(e, ins, pc, next, elem, @as(u8, 16) << @intCast(ins.evex_ll));
    var q: u3 = 0;
    while (q < quarters) : (q += 1) {
        evexLoadBQ(e, ins, q, l_vtmp4);
        e.get(l_vtmp4);
        if (elem == 8) {
            avxConst(e, [_]u8{0} ** 16);
            e.op(0xfd);
            e.uleb(0xd8); // i64x2.lt_s
            e.set(l_vtmp5);
            e.get(l_vtmp4);
            e.get(l_vtmp5);
            e.op(0xfd);
            e.uleb(0x51); // xor
            e.get(l_vtmp5);
            e.op(0xfd);
            e.uleb(0xd1); // i64x2.sub
        } else e.op(0xfd);
        if (elem != 8) e.uleb(switch (elem) {
            1 => 0x60,
            2 => 0x80,
            else => 0xa0,
        });
        e.set(l_vtmp5);
        evexPermStoreMasked(e, ins, q, elem, per, l_vtmp5);
    }
    var qz: u3 = q;
    while (qz < 4) : (qz += 1) zmmQZero(e, @intCast(ins.evex_reg), @intCast(qz));
}

fn emitEvexSat(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const form = ins.form;
    const elem: u8 = if (form & 1 == 0) 1 else 2;
    const opc: u32 = switch (form) {
        0 => 0x6f, // i8x16.add_sat_s
        1 => 0x8f,
        2 => 0x70, // i8x16.add_sat_u
        3 => 0x90,
        4 => 0x72, // i8x16.sub_sat_s
        5 => 0x92,
        6 => 0x73, // i8x16.sub_sat_u
        else => 0x93,
    };
    evexBinOp(e, ins, pc, next, elem, opc);
}

/// Per-quarter binary op with the destination `ins.evex_reg`, first source
/// `ins.evex_v`, second source r/m. Full-vector or broadcast r/m.
fn evexBinOp(e: *Emit, ins: *const Insn, pc: u64, next: u64, elem: u8, opc: u32) void {
    const quarters = evexQuarters(ins);
    const per: u32 = 16 / elem;
    evexOpPrepB(e, ins, pc, next, elem, @as(u8, 16) << @intCast(ins.evex_ll));
    var q: u3 = 0;
    while (q < quarters) : (q += 1) {
        zmmQLoad(e, @intCast(ins.evex_v), @intCast(q), l_vtmp3);
        evexLoadBQ(e, ins, q, l_vtmp4);
        e.get(l_vtmp3);
        e.get(l_vtmp4);
        e.op(0xfd);
        e.uleb(opc);
        e.set(l_vtmp5);
        evexPermStoreMasked(e, ins, q, elem, per, l_vtmp5);
    }
    var qz: u3 = q;
    while (qz < 4) : (qz += 1) zmmQZero(e, @intCast(ins.evex_reg), @intCast(qz));
}

fn emitEvexTernlog(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const elem: u8 = if (ins.form != 0) 8 else 4;
    const quarters = evexQuarters(ins);
    const per: u32 = 16 / elem;
    const imm: u8 = @truncate(ins.imm);
    const ones: [16]u8 = @splat(0xff);
    evexOpPrepB(e, ins, pc, next, elem, @as(u8, 16) << @intCast(ins.evex_ll));
    var q: u3 = 0;
    while (q < quarters) : (q += 1) {
        zmmQLoad(e, @intCast(ins.evex_v), @intCast(q), l_vtmp3); // A
        evexLoadBQ(e, ins, q, l_vtmp4); // B
        zmmQLoad(e, @intCast(ins.evex_reg), @intCast(q), l_vtmp2); // D
        zeroV128Local(e, l_vtmp5);
        var bit: u4 = 0;
        while (bit < 8) : (bit += 1) {
            if ((imm >> @as(u3, @intCast(bit))) & 1 == 0) continue;
            avxConst(e, ones);
            e.set(l_vtmp6);
            const use_a = (bit & 2) != 0;
            const use_b = (bit & 1) != 0;
            const use_d = (bit & 4) != 0;
            if (use_a) {
                e.get(l_vtmp6);
                e.get(l_vtmp3);
                e.op(0xfd);
                e.uleb(0x4e);
            } else {
                e.get(l_vtmp6);
                e.get(l_vtmp3);
                e.op(0xfd);
                e.uleb(0x4f); // andnot: term & ~A
            }
            e.set(l_vtmp6);
            if (use_b) {
                e.get(l_vtmp6);
                e.get(l_vtmp4);
                e.op(0xfd);
                e.uleb(0x4e);
            } else {
                e.get(l_vtmp6);
                e.get(l_vtmp4);
                e.op(0xfd);
                e.uleb(0x4f);
            }
            e.set(l_vtmp6);
            if (use_d) {
                e.get(l_vtmp6);
                e.get(l_vtmp2);
                e.op(0xfd);
                e.uleb(0x4e);
            } else {
                e.get(l_vtmp6);
                e.get(l_vtmp2);
                e.op(0xfd);
                e.uleb(0x4f);
            }
            e.set(l_vtmp6);
            e.get(l_vtmp5);
            e.get(l_vtmp6);
            e.op(0xfd);
            e.uleb(0x50); // or
            e.set(l_vtmp5);
        }
        evexPermStoreMasked(e, ins, q, elem, per, l_vtmp5);
    }
    var qz: u3 = q;
    while (qz < 4) : (qz += 1) zmmQZero(e, @intCast(ins.evex_reg), @intCast(qz));
}

fn fpAddClass(e: *Emit, i: u32, on: bool) void {
    if (!on) {
        e.op(0x1a); // drop
        return;
    }
    if (i != 0) {
        e.k64(i);
        e.op(W.i64_shl);
    }
    e.get(l_t1);
    e.op(W.i64_or);
    e.set(l_t1);
}

/// VRANGE: exact for normal/zero/inf inputs; hands back when any lane is a
/// NaN or an unmasked denormal (those set MXCSR flags, which the JIT does
/// not model).
fn emitEvexRange(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const elem: u8 = if (ins.form & 1 != 0) 8 else 4;
    const scalar = ins.form >= 2;
    const n: u32 = if (scalar) 1 else (@as(u32, 16) << @as(u5, @intCast(ins.evex_ll))) / elem;
    const bcast = ins.mem and ins.evex_b;
    const eshift: u6 = if (elem == 8) 52 else 23;
    const emax: u64 = if (elem == 8) 0x7ff else 0xff;
    const mmask: u64 = if (elem == 8) 0xf_ffff_ffff_ffff else 0x7f_ffff;
    const absmask: u64 = if (elem == 8) 0x7fff_ffff_ffff_ffff else 0x7fff_ffff;
    const signbit: u64 = if (elem == 8) 0x8000_0000_0000_0000 else 0x8000_0000;
    const sshift: u6 = if (elem == 8) 63 else 31;
    const imm: u8 = @truncate(ins.imm);
    const cmp = imm & 3;
    const signctl = (imm >> 2) & 3;
    const per: u32 = 16 / elem;
    if (ins.mem) {
        if (bcast) {
            evexLoadBcast(e, ins, pc, next, elem);
        } else {
            evexMemBase(e, ins, next);
            e.get(l_t0);
            e.set(l_b);
            tlbRead(e, pc, if (scalar) elem else @intCast((@as(u32, 16) << @as(u5, @intCast(ins.evex_ll)))));
        }
    }
    // Pre-pass: hand back on NaN or (DAZ=0 and denormal) in either source.
    e.k64(0);
    e.set(l_t2);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        var pass: u3 = 0;
        while (pass < 2) : (pass += 1) {
            if (pass == 0) {
                evexElemLoad(e, @intCast(ins.evex_v), i, elem);
                e.get(l_t0);
                e.set(l_t1);
            } else if (bcast) {
                e.get(l_vtmp2);
                e.op(0xfd);
                e.uleb(if (elem == 8) 0x1d else 0x1b);
                e.uleb(0);
                if (elem != 8) e.op(W.i64_ext_u);
                e.set(l_t1);
            } else if (ins.mem) {
                evexMemElem(e, l_b, i * elem, elem);
                e.get(l_t0);
                e.set(l_t1);
            } else {
                evexElemLoad(e, @intCast(ins.evex_rm), i, elem);
                e.get(l_t0);
                e.set(l_t1);
            }
            // nan = exp==max && mant!=0
            e.get(l_t1);
            e.k64(eshift);
            e.op(W.i64_shr_u);
            e.k64(emax);
            e.op(W.i64_and);
            e.k64(emax);
            e.op(W.i64_eq);
            e.get(l_t1);
            e.k64(mmask);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
            e.op(W.i32_and);
            // den = exp==0 && mant!=0 && !daz
            e.get(l_t1);
            e.k64(eshift);
            e.op(W.i64_shr_u);
            e.k64(emax);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.get(l_t1);
            e.k64(mmask);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
            e.op(W.i32_and);
            e.get(l_x);
            e.mem(W.i64_load32_u, 2, @offsetOf(Regs, "mxcsr"));
            e.k64(6);
            e.op(W.i64_shr_u);
            e.k64(1);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_and);
            e.op(W.i32_or);
            e.op(W.i64_ext_u);
            e.get(l_t2);
            e.op(W.i64_or);
            e.set(l_t2);
        }
    }
    e.get(l_t2);
    e.k64(0);
    e.op(W.i64_ne);
    e.open(0x04, W.void_t);
    handBack(e, pc, kind_hb_read);
    e.close();

    const dst: u5 = @intCast(ins.evex_reg);
    evexInitOut(e, dst, evexQuarters(ins), ins.evex_zero and ins.evex_mask != 0);
    i = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0) {
            evexElemOn(e, kLocal(@intCast(ins.evex_mask)), i);
            e.open(0x04, W.void_t);
        }
        evexElemLoad(e, @intCast(ins.evex_v), i, elem);
        e.get(l_t0);
        e.set(l_val); // a
        if (bcast) {
            e.get(l_vtmp2);
            e.op(0xfd);
            e.uleb(if (elem == 8) 0x1d else 0x1b);
            e.uleb(0);
            if (elem != 8) e.op(W.i64_ext_u);
            e.set(l_t0); // b
        } else if (ins.mem) {
            evexMemElem(e, l_b, i * elem, elem);
        } else {
            evexElemLoad(e, @intCast(ins.evex_rm), i, elem);
        }
        // signs (i64 0/1)
        e.get(l_val);
        e.k64(sshift);
        e.op(W.i64_shr_u);
        e.set(l_a);
        e.get(l_t0);
        e.k64(sshift);
        e.op(W.i64_shr_u);
        e.set(l_res);
        // zero-pair selection: cmp&1 ? a : b
        e.get(l_val);
        e.get(l_t0);
        e.k32(@intCast(cmp & 1));
        e.op(W.select);
        e.set(l_t1); // zp_tmp
        // zero_pair condition
        e.get(l_val);
        e.k64(absmask);
        e.op(W.i64_and);
        e.op(W.i64_eqz);
        e.get(l_t0);
        e.k64(absmask);
        e.op(W.i64_and);
        e.op(W.i64_eqz);
        e.op(W.i32_and);
        e.get(l_a);
        e.get(l_res);
        e.op(W.i64_ne);
        e.op(W.i32_and);
        e.set(l_idx); // zp (i32)
        // normal result
        if (cmp < 2) {
            // keys
            e.get(l_val);
            e.get(l_val);
            e.k64(sshift);
            e.op(W.i64_shr_s);
            e.k64(signbit);
            e.op(W.i64_or);
            e.op(W.i64_xor);
            e.set(l_b); // key_a
            e.get(l_t0);
            e.get(l_t0);
            e.k64(sshift);
            e.op(W.i64_shr_s);
            e.k64(signbit);
            e.op(W.i64_or);
            e.op(W.i64_xor);
            e.set(l_res); // key_b
            e.get(l_b);
            e.get(l_res);
            e.op(W.i64_le_u);
            e.set(l_idx);
            // select v1 if cond
            if (cmp == 0) {
                e.get(l_val);
                e.get(l_t0);
            } else {
                e.get(l_t0);
                e.get(l_val);
            }
            e.get(l_idx);
            e.op(W.select);
        } else {
            // abs compare
            e.get(l_val);
            e.k64(absmask);
            e.op(W.i64_and);
            e.set(l_b);
            e.get(l_t0);
            e.k64(absmask);
            e.op(W.i64_and);
            e.set(l_res);
            e.get(l_b);
            e.get(l_res);
            e.op(W.i64_le_u);
            e.set(l_idx);
            if (cmp == 2) {
                e.get(l_val);
                e.get(l_t0);
            } else {
                e.get(l_t0);
                e.get(l_val);
            }
            e.get(l_idx);
            e.op(W.select);
        }
        e.set(l_b); // norm
        // tmp = zp ? zp_tmp : norm
        e.get(l_t1);
        e.get(l_b);
        e.get(l_idx);
        e.op(W.select);
        e.set(l_t1);
        // eqmag override when cmp>=2
        if (cmp >= 2) {
            e.get(l_val);
            e.k64(absmask);
            e.op(W.i64_and);
            e.get(l_t0);
            e.k64(absmask);
            e.op(W.i64_and);
            e.op(W.i64_eq);
            e.get(l_a);
            e.get(l_res);
            e.op(W.i64_ne);
            e.op(W.i32_and);
            e.set(l_idx);
            // eqm_tmp = cmp==2 ? b : a
            e.get(l_t0);
            e.get(l_val);
            e.k32(@intFromBool(cmp == 2));
            e.op(W.select);
            e.set(l_b);
            // tmp = eqm ? eqm_tmp : tmp
            e.get(l_b);
            e.get(l_t1);
            e.get(l_idx);
            e.op(W.select);
            e.set(l_t1);
        }
        // sign control (host constant)
        switch (signctl) {
            0 => {
                e.get(l_val);
                e.k64(signbit);
                e.op(W.i64_and);
                e.get(l_t1);
                e.k64(absmask);
                e.op(W.i64_and);
                e.op(W.i64_or);
            },
            2 => {
                e.get(l_t1);
                e.k64(absmask);
                e.op(W.i64_and);
            },
            3 => {
                e.get(l_t1);
                e.k64(signbit);
                e.op(W.i64_or);
            },
            else => e.get(l_t1),
        }
        e.set(l_t1);
        evexElemPut(e, evex_outq[i / per], i % per, elem);
        if (ins.evex_mask != 0) e.close();
    }
    evexStoreOut(e, dst);
    var qz: u3 = evexQuarters(ins);
    while (qz < 4) : (qz += 1) zmmQZero(e, dst, @intCast(qz));
}

fn emitEvexFpClass(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const elem: u8 = if (ins.form & 1 != 0) 8 else 4;
    const scalar = ins.form >= 2;
    const n: u32 = if (scalar) 1 else (@as(u32, 16) << @as(u5, @intCast(ins.evex_ll))) / elem;
    const bcast = ins.mem and ins.evex_b;
    const eshift: u6 = if (elem == 8) 52 else 23;
    const qshift: u6 = if (elem == 8) 51 else 22;
    const emax: u64 = if (elem == 8) 0x7ff else 0xff;
    const mmask: u64 = if (elem == 8) 0xf_ffff_ffff_ffff else 0x7f_ffff;
    const absmask: u64 = if (elem == 8) 0x7fff_ffff_ffff_ffff else 0x7fff_ffff;
    const bitmax: u6 = if (elem == 8) 63 else 31;
    const imm = ins.imm;
    if (ins.mem) {
        if (bcast) {
            evexLoadBcast(e, ins, pc, next, elem);
            e.get(l_vtmp2);
            e.op(0xfd);
            e.uleb(if (elem == 8) 0x1d else 0x1b);
            e.uleb(0);
            if (elem != 8) e.op(W.i64_ext_u);
            e.set(l_b);
        } else {
            evexMemBase(e, ins, next);
            e.get(l_t0);
            e.set(l_b);
            tlbRead(e, pc, if (scalar) elem else @intCast((@as(u32, 16) << @as(u5, @intCast(ins.evex_ll)))));
        }
    }
    e.k64(0);
    e.set(l_t2); // result accumulator
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        // Read raw into l_val, keeping the accumulator in l_t2.
        if (bcast) {
            e.get(l_b);
            e.set(l_val);
        } else if (ins.mem) {
            if (scalar) {
                e.get(l_b);
                e.set(l_va);
                memLoad(e, elem);
                e.set(l_val);
            } else {
                evexMemElem(e, l_b, i * elem, elem);
                e.get(l_t0);
                e.set(l_val);
            }
        } else {
            evexElemLoad(e, @intCast(ins.evex_rm), i, elem);
            e.get(l_t0);
            e.set(l_val);
        }
        // zero = (raw & absmask) == 0 -> l_a
        e.get(l_val);
        e.k64(absmask);
        e.op(W.i64_and);
        e.op(W.i64_eqz);
        e.op(W.i64_ext_u);
        e.set(l_a);
        // neg -> l_b (l_b is safe: broadcast raw was copied to l_val)
        e.get(l_val);
        e.k64(bitmax);
        e.op(W.i64_shr_u);
        e.k64(1);
        e.op(W.i64_and);
        e.set(l_b);
        // exp -> l_a? (zero in l_a needed). Use l_res for exp.
        e.get(l_val);
        e.k64(eshift);
        e.op(W.i64_shr_u);
        e.k64(emax);
        e.op(W.i64_and);
        e.set(l_res);
        // qbit -> l_t0 (acc saved in l_t2)
        e.get(l_val);
        e.k64(qshift);
        e.op(W.i64_shr_u);
        e.k64(1);
        e.op(W.i64_and);
        e.set(l_t0);
        // mant -> l_val
        e.get(l_val);
        e.k64(mmask);
        e.op(W.i64_and);
        e.set(l_val);
        // mant0 = mant==0 | ((exp==0) & daz) -> l_val
        e.get(l_val);
        e.op(W.i64_eqz);
        e.op(W.i64_ext_u);
        e.get(l_res);
        e.op(W.i64_eqz);
        e.op(W.i64_ext_u);
        e.get(l_x);
        e.mem(W.i64_load32_u, 2, @offsetOf(Regs, "mxcsr"));
        e.k64(6);
        e.op(W.i64_shr_u);
        e.k64(1);
        e.op(W.i64_and);
        e.op(W.i64_and);
        e.op(W.i64_or);
        e.set(l_val);
        // classes -> l_t1
        e.k64(0);
        e.set(l_t1);
        const im = struct {
            fn bit(v: u64, k: u3) bool {
                return ((v >> k) & 1) != 0;
            }
        };
        // qnan: exp1 & !mant0 & qbit
        e.get(l_res);
        e.k64(emax);
        e.op(W.i64_eq);
        e.op(W.i64_ext_u);
        e.k64(1);
        e.get(l_val);
        e.op(W.i64_sub);
        e.op(W.i64_and);
        e.get(l_t0);
        e.op(W.i64_and);
        fpAddClass(e, i, im.bit(imm, 0));
        // snan: exp1 & !mant0 & !qbit
        e.get(l_res);
        e.k64(emax);
        e.op(W.i64_eq);
        e.op(W.i64_ext_u);
        e.k64(1);
        e.get(l_val);
        e.op(W.i64_sub);
        e.op(W.i64_and);
        e.k64(1);
        e.get(l_t0);
        e.op(W.i64_sub);
        e.op(W.i64_and);
        fpAddClass(e, i, im.bit(imm, 7));
        // +0: zero & !neg
        e.get(l_a);
        e.k64(1);
        e.get(l_b);
        e.op(W.i64_sub);
        e.op(W.i64_and);
        fpAddClass(e, i, im.bit(imm, 1));
        // -0: zero & neg
        e.get(l_a);
        e.get(l_b);
        e.op(W.i64_and);
        fpAddClass(e, i, im.bit(imm, 2));
        // +inf: exp1 & mant0 & !neg
        e.get(l_res);
        e.k64(emax);
        e.op(W.i64_eq);
        e.op(W.i64_ext_u);
        e.get(l_val);
        e.op(W.i64_and);
        e.k64(1);
        e.get(l_b);
        e.op(W.i64_sub);
        e.op(W.i64_and);
        fpAddClass(e, i, im.bit(imm, 3));
        // -inf
        e.get(l_res);
        e.k64(emax);
        e.op(W.i64_eq);
        e.op(W.i64_ext_u);
        e.get(l_val);
        e.op(W.i64_and);
        e.get(l_b);
        e.op(W.i64_and);
        fpAddClass(e, i, im.bit(imm, 4));
        // denormal: exp==0 & !mant0
        e.get(l_res);
        e.op(W.i64_eqz);
        e.op(W.i64_ext_u);
        e.k64(1);
        e.get(l_val);
        e.op(W.i64_sub);
        e.op(W.i64_and);
        fpAddClass(e, i, im.bit(imm, 5));
        // fneg: neg & !exp1 & !zero
        e.get(l_b);
        e.get(l_res);
        e.k64(emax);
        e.op(W.i64_eq);
        e.op(W.i64_ext_u);
        e.op(W.i64_eqz);
        e.op(W.i64_ext_u);
        e.op(W.i64_and);
        e.get(l_a);
        e.op(W.i64_eqz);
        e.op(W.i64_ext_u);
        e.op(W.i64_and);
        fpAddClass(e, i, im.bit(imm, 6));
        // accumulate
        e.get(l_t2);
        e.get(l_t1);
        e.op(W.i64_or);
        e.set(l_t2);
    }
    e.get(l_t2);
    if (ins.evex_mask != 0) {
        e.get(kLocal(@intCast(ins.evex_mask)));
        e.op(W.i64_and);
    }
    e.set(kLocal(@intCast(ins.evex_reg & 7)));
}

fn emitEvexLzcnt(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const elem: u8 = if (ins.form != 0) 8 else 4;
    const n = (@as(u32, 16) << @as(u5, @intCast(ins.evex_ll))) / elem;
    const per: u32 = 16 / elem;
    const dst: u5 = @intCast(ins.evex_reg);
    const bcast = ins.mem and ins.evex_b;
    if (ins.mem) {
        if (bcast) evexLoadBcast(e, ins, pc, next, elem) else {
            evexMemBase(e, ins, next);
            evexQuarterAddr(e, 0);
            tlbRead(e, pc, @as(u8, 16) << @intCast(ins.evex_ll));
        }
    }
    if (bcast) {
        e.get(l_vtmp2);
        e.op(0xfd);
        e.uleb(if (elem == 8) 0x1d else 0x1b);
        e.uleb(0);
        if (elem != 8) e.op(W.i64_ext_u);
        e.set(l_b);
    }
    evexInitOut(e, dst, evexQuarters(ins), ins.evex_zero and ins.evex_mask != 0);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0) {
            evexElemOn(e, kLocal(@intCast(ins.evex_mask)), i);
            e.open(0x04, W.void_t);
        }
        if (bcast) {
            e.get(l_b);
            e.set(l_t0);
        } else if (ins.mem) {
            evexMemElem(e, l_t0, i * elem, elem);
        } else evexElemLoad(e, @intCast(ins.evex_rm), i, elem);
        if (elem == 8) {
            e.get(l_t0);
            e.op(0x79); // i64.clz
            e.set(l_t0);
        } else {
            e.get(l_t0);
            e.op(W.i32_wrap);
            e.op(0x67); // i32.clz
            e.op(W.i64_ext_u);
            e.set(l_t0);
        }
        evexElemPut(e, evex_outq[i / per], i % per, elem);
        if (ins.evex_mask != 0) e.close();
    }
    evexStoreOut(e, dst);
}

fn emitEvexConflict(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const elem: u8 = if (ins.form != 0) 8 else 4;
    const n = (@as(u32, 16) << @as(u5, @intCast(ins.evex_ll))) / elem;
    const per: u32 = 16 / elem;
    const dst: u5 = @intCast(ins.evex_reg);
    const bcast = ins.mem and ins.evex_b;
    if (ins.mem) {
        if (bcast) evexLoadBcast(e, ins, pc, next, elem) else {
            evexMemBase(e, ins, next);
            evexQuarterAddr(e, 0);
            tlbRead(e, pc, @as(u8, 16) << @intCast(ins.evex_ll));
        }
    }
    if (bcast) {
        e.get(l_vtmp2);
        e.op(0xfd);
        e.uleb(if (elem == 8) 0x1d else 0x1b);
        e.uleb(0);
        if (elem != 8) e.op(W.i64_ext_u);
        e.set(l_b);
    }
    evexInitOut(e, dst, evexQuarters(ins), ins.evex_zero and ins.evex_mask != 0);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0) {
            evexElemOn(e, kLocal(@intCast(ins.evex_mask)), i);
            e.open(0x04, W.void_t);
        }
        // src[i] into l_t2
        if (bcast) {
            e.get(l_b);
            e.set(l_t2);
        } else if (ins.mem) {
            evexMemElem(e, l_t0, i * elem, elem);
            e.get(l_t0);
            e.set(l_t2);
        } else {
            evexElemLoad(e, @intCast(ins.evex_rm), i, elem);
            e.get(l_t0);
            e.set(l_t2);
        }
        e.k64(0);
        e.set(l_a);
        var j: u32 = 0;
        while (j < i) : (j += 1) {
            if (bcast) {
                e.get(l_b);
                e.set(l_t0);
            } else if (ins.mem) {
                evexMemElem(e, l_t0, j * elem, elem);
            } else evexElemLoad(e, @intCast(ins.evex_rm), j, elem);
            e.get(l_t0);
            e.get(l_t2);
            e.op(W.i64_eq);
            e.op(W.i64_ext_u);
            if (j != 0) {
                e.k64(j);
                e.op(W.i64_shl);
            }
            e.get(l_a);
            e.op(W.i64_or);
            e.set(l_a);
        }
        e.get(l_a);
        e.set(l_t0);
        evexElemPut(e, evex_outq[i / per], i % per, elem);
        if (ins.evex_mask != 0) e.close();
    }
    evexStoreOut(e, dst);
}

fn evexSignExtend(e: *Emit, src_e: u8) void {
    switch (src_e) {
        1 => {
            e.get(l_t0);
            e.op(W.i32_wrap);
            e.op(0xc0); // i32.extend8_s
            e.op(W.i64_ext_s);
        },
        2 => {
            e.get(l_t0);
            e.op(W.i32_wrap);
            e.op(0xc1); // i32.extend16_s
            e.op(W.i64_ext_s);
        },
        4 => {
            e.get(l_t0);
            e.op(W.i32_wrap);
            e.op(W.i64_ext_s);
        },
        else => e.get(l_t0),
    }
    e.set(l_t0);
}

fn emitEvexPmovExt(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const base = ins.form % 6;
    const src_e: u8 = switch (base) {
        0, 1, 2 => 1,
        3, 4 => 2,
        else => 4,
    };
    const dst_e: u8 = switch (base) {
        0 => 2,
        1, 3 => 4,
        else => 8,
    };
    const signed = ins.form < 6;
    const vl: u32 = @as(u32, 16) << @as(u5, @intCast(ins.evex_ll));
    const n: u32 = vl / dst_e;
    const per: u32 = 16 / dst_e;
    const dst: u5 = @intCast(ins.evex_reg);
    if (ins.mem) {
        evexMemBase(e, ins, next);
        e.get(l_t0);
        e.set(l_b);
        tlbRead(e, pc, @intCast(n * src_e));
    }
    evexInitOut(e, dst, evexQuarters(ins), ins.evex_zero and ins.evex_mask != 0);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (ins.evex_mask != 0) {
            evexElemOn(e, kLocal(@intCast(ins.evex_mask)), i);
            e.open(0x04, W.void_t);
        }
        if (ins.mem) {
            evexMemElem(e, l_b, i * src_e, src_e);
        } else evexElemLoad(e, @intCast(ins.evex_rm), i, src_e);
        if (signed) evexSignExtend(e, src_e);
        const q: u2 = @intCast(i / per);
        evexElemPut(e, evex_outq[q], i % per, dst_e);
        if (ins.evex_mask != 0) e.close();
        if (ins.evex_mask != 0 and !ins.evex_zero) {
            evexElemOn(e, kLocal(@intCast(ins.evex_mask)), i);
            e.op(W.i32_eqz);
            e.open(0x04, W.void_t);
            evexElemLoad(e, dst, i, dst_e);
            evexElemPut(e, evex_outq[q], i % per, dst_e);
            e.close();
        }
    }
    evexStoreOut(e, dst);
    var qz: u3 = evexQuarters(ins);
    while (qz < 4) : (qz += 1) zmmQZero(e, dst, @intCast(qz));
}

fn emitEvexPmovN(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const form = ins.form;
    const src_e: u8 = switch (form) {
        0 => 2,
        1, 3 => 4,
        else => 8,
    };
    const dst_e: u8 = if (form <= 2) 1 else if (form <= 4) 2 else 4;
    const vl: u32 = @as(u32, 16) << @as(u5, @intCast(ins.evex_ll));
    const n: u32 = vl / src_e;
    const per: u32 = 16 / dst_e;
    const src: u5 = @intCast(ins.evex_reg);
    const mask = ins.evex_mask;
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_b);
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if (mask != 0) {
                evexElemOn(e, kLocal(@intCast(mask)), i);
                e.open(0x04, W.void_t);
            }
            evexElemLoad(e, src, i, src_e);
            e.get(l_t0);
            e.k64(elemMaskJit(dst_e));
            e.op(W.i64_and);
            e.set(l_val);
            e.get(l_b);
            if (i != 0) {
                e.k64(@as(u64, i) * dst_e);
                e.op(W.i64_add);
            }
            e.set(l_va);
            tlbWriteCheck(e, pc, dst_e);
            memStore(e, dst_e);
            if (mask != 0) e.close();
        }
        return;
    }
    const dd: u5 = @intCast(ins.evex_rm);
    evexInitOut(e, dd, 4, true);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (mask != 0) {
            evexElemOn(e, kLocal(@intCast(mask)), i);
            e.open(0x04, W.void_t);
        }
        evexElemLoad(e, src, i, src_e);
        e.get(l_t0);
        e.k64(elemMaskJit(dst_e));
        e.op(W.i64_and);
        e.set(l_t0);
        const q: u2 = @intCast(i / per);
        evexElemPut(e, evex_outq[q], i % per, dst_e);
        if (mask != 0) e.close();
        if (mask != 0 and !ins.evex_zero) {
            evexElemOn(e, kLocal(@intCast(mask)), i);
            e.op(W.i32_eqz);
            e.open(0x04, W.void_t);
            evexElemLoad(e, dd, i, dst_e);
            evexElemPut(e, evex_outq[q], i % per, dst_e);
            e.close();
        }
    }
    evexStoreOut(e, dd);
}

fn emitClampByte(e: *Emit, signed: bool) void {
    if (signed) {
        e.get(l_t0);
        e.k64(127);
        e.op(W.i64_gt_s);
        e.open(0x04, W.i64_t);
        e.k64(127);
        e.op(0x05);
        e.get(l_t0);
        e.close();
        e.set(l_t0);
        e.get(l_t0);
        e.k64(@bitCast(@as(i64, -128)));
        e.op(W.i64_lt_s);
        e.open(0x04, W.i64_t);
        e.k64(@bitCast(@as(i64, -128)));
        e.op(0x05);
        e.get(l_t0);
        e.close();
        e.set(l_t0);
    } else {
        e.get(l_t0);
        e.k64(255);
        e.op(W.i64_gt_u);
        e.open(0x04, W.i64_t);
        e.k64(255);
        e.op(0x05);
        e.get(l_t0);
        e.close();
        e.set(l_t0);
    }
    e.get(l_t0);
    e.k64(0xff);
    e.op(W.i64_and);
    e.set(l_t0);
}

fn emitEvexBwNarrow(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const form = ins.form;
    const src_e: u8 = switch (form) {
        0x10, 0x20 => 2,
        0x11, 0x21 => 4,
        else => 8,
    };
    const signed = form >= 0x20;
    const vl: u32 = @as(u32, 16) << @as(u5, @intCast(ins.evex_ll));
    const n: u32 = vl / src_e;
    const src: u5 = @intCast(ins.evex_reg);
    const mask = ins.evex_mask;
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_b);
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if (mask != 0) {
                evexElemOn(e, kLocal(@intCast(mask)), i);
                e.open(0x04, W.void_t);
            }
            evexElemLoad(e, src, i, src_e);
            if (signed) evexSignExtend(e, src_e);
            emitClampByte(e, signed);
            e.get(l_t0);
            e.set(l_val);
            e.get(l_b);
            if (i != 0) {
                e.k64(i);
                e.op(W.i64_add);
            }
            e.set(l_va);
            tlbWriteCheck(e, pc, 1);
            memStore(e, 1);
            if (mask != 0) e.close();
        }
        return;
    }
    const dd: u5 = @intCast(ins.evex_rm);
    evexInitOut(e, dd, 4, true);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (mask != 0) {
            evexElemOn(e, kLocal(@intCast(mask)), i);
            e.open(0x04, W.void_t);
        }
        evexElemLoad(e, src, i, src_e);
        if (signed) evexSignExtend(e, src_e);
        emitClampByte(e, signed);
        const q: u2 = @intCast(i / 16);
        evexElemPut(e, evex_outq[q], i % 16, 1);
        if (mask != 0) e.close();
        if (mask != 0 and !ins.evex_zero) {
            evexElemOn(e, kLocal(@intCast(mask)), i);
            e.op(W.i32_eqz);
            e.open(0x04, W.void_t);
            evexElemLoad(e, dd, i, 1);
            evexElemPut(e, evex_outq[q], i % 16, 1);
            e.close();
        }
    }
    evexStoreOut(e, dd);
}

fn emitEvexBwBin(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const sub: decode.Avx = @enumFromInt(ins.form);
    const elem: u8 = switch (sub) {
        .vpaddb,
        .vpsubb,
        .vpavgb,
        .vpminub,
        .vpminsb,
        .vpmaxub,
        .vpmaxsb,
        .vpacksswb,
        .vpackuswb,
        .vpunpcklbw,
        .vpunpckhbw,
        => 1,
        else => 2,
    };
    const quarters = evexQuarters(ins);
    const per: u32 = 16 / elem;
    evexOpPrepB(e, ins, pc, next, elem, @as(u8, 16) << @intCast(ins.evex_ll));
    var q: u3 = 0;
    while (q < quarters) : (q += 1) {
        zmmQLoad(e, @intCast(ins.evex_v), @intCast(q), l_vtmp3);
        evexLoadBQ(e, ins, q, l_vtmp4);
        switch (sub) {
            .vpaddb,
            .vpaddw,
            .vpsubb,
            .vpsubw,
            .vpmullw,
            .vpavgb,
            .vpavgw,
            .vpminub,
            .vpminsw,
            .vpmaxub,
            .vpmaxsw,
            .vpminsb,
            .vpminuw,
            .vpmaxsb,
            .vpmaxuw,
            => {
                const opc: u32 = switch (sub) {
                    .vpaddb => 0x6e,
                    .vpaddw => 0x8e,
                    .vpsubb => 0x71,
                    .vpsubw => 0x91,
                    .vpmullw => 0x95,
                    .vpavgb => 0x7b,
                    .vpavgw => 0x9b,
                    .vpminub => 0x77,
                    .vpminsw => 0x96,
                    .vpmaxub => 0x79,
                    .vpmaxsw => 0x98,
                    .vpminsb => 0x76,
                    .vpminuw => 0x97,
                    .vpmaxsb => 0x78,
                    else => 0x99,
                };
                e.get(l_vtmp3);
                e.get(l_vtmp4);
                e.op(0xfd);
                e.uleb(opc);
                e.set(l_vtmp5);
            },
            .vpmulhw => avxMulHLane(e, l_vtmp3, l_vtmp4, l_vtmp5, 0),
            .vpmulhuw => avxMulHLane(e, l_vtmp3, l_vtmp4, l_vtmp5, 1),
            .vpmulhrsw => avxMulHLane(e, l_vtmp3, l_vtmp4, l_vtmp5, 2),
            .vpsadbw => avxSadLane(e, l_vtmp3, l_vtmp4, l_vtmp5),
            .vpacksswb => {
                e.get(l_vtmp3);
                e.get(l_vtmp4);
                e.op(0xfd);
                e.uleb(0x65);
                e.set(l_vtmp5);
            },
            .vpackssdw => {
                e.get(l_vtmp3);
                e.get(l_vtmp4);
                e.op(0xfd);
                e.uleb(0x85);
                e.set(l_vtmp5);
            },
            .vpackuswb => {
                e.get(l_vtmp3);
                avxConst(e, [_]u8{0} ** 16);
                e.op(0xfd);
                e.uleb(0x98);
                e.get(l_vtmp4);
                avxConst(e, [_]u8{0} ** 16);
                e.op(0xfd);
                e.uleb(0x98);
                e.op(0xfd);
                e.uleb(0x66);
                e.set(l_vtmp5);
            },
            .vpackusdw => {
                e.get(l_vtmp3);
                avxConst(e, [_]u8{0} ** 16);
                e.op(0xfd);
                e.uleb(0xb8);
                e.get(l_vtmp4);
                avxConst(e, [_]u8{0} ** 16);
                e.op(0xfd);
                e.uleb(0xb8);
                e.op(0xfd);
                e.uleb(0x86);
                e.set(l_vtmp5);
            },
            .vpunpcklbw, .vpunpckhbw, .vpunpcklwd, .vpunpckhwd => {
                const mask = switch (sub) {
                    .vpunpcklbw => unpackMask(.punpcklbw),
                    .vpunpckhbw => unpackMask(.punpckhbw),
                    .vpunpcklwd => unpackMask(.punpcklwd),
                    else => unpackMask(.punpckhwd),
                };
                e.get(l_vtmp3);
                e.get(l_vtmp4);
                e.op(0xfd);
                e.uleb(0x0d);
                e.ops(&mask);
                e.set(l_vtmp5);
            },
            else => unreachable,
        }
        evexPermStoreMasked(e, ins, q, elem, per, l_vtmp5);
    }
    var qz: u3 = q;
    while (qz < 4) : (qz += 1) zmmQZero(e, @intCast(ins.evex_reg), @intCast(qz));
}

fn emitEvexDbpsad(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const vl: u32 = @as(u32, 16) << @as(u5, @intCast(ins.evex_ll));
    const n: u32 = vl / 2;
    const per: u32 = 8;
    const dst: u5 = @intCast(ins.evex_reg);
    const imm: u8 = @truncate(ins.imm);
    if (ins.mem) {
        evexMemBase(e, ins, next);
        e.get(l_t0);
        e.set(l_b);
        tlbRead(e, pc, @intCast(vl));
    }
    if (ins.evex_mask != 0 and ins.evex_zero) {
        var zq: u3 = 0;
        while (zq < evexQuarters(ins)) : (zq += 1) zmmQZero(e, dst, @intCast(zq));
    }
    var idx: u32 = 0;
    while (idx < n) : (idx += 1) {
        if (ins.evex_mask != 0) {
            evexElemOn(e, kLocal(@intCast(ins.evex_mask)), idx);
            e.open(0x04, W.void_t);
        }
        const lane = idx / 8;
        const sb = (idx % 8) / 4;
        const wi = idx % 4;
        const src_off = sb * 8 + (if (wi < 2) @as(u32, 0) else 4);
        e.k64(0);
        e.set(l_t2); // sum
        var qb: u32 = 0;
        while (qb < 4) : (qb += 1) {
            evexElemLoad(e, @intCast(ins.evex_v), lane * 16 + src_off + qb, 1);
            e.get(l_t0);
            e.set(l_t1);
            const t = sb * 8 + wi + qb;
            const blk = t / 4;
            const bk = t % 4;
            const sel: u32 = @intCast((imm >> @intCast(2 * blk)) & 3);
            const bidx = lane * 16 + sel * 4 + bk;
            if (ins.mem) {
                evexMemElem(e, l_b, bidx, 1);
            } else evexElemLoad(e, @intCast(ins.evex_rm), bidx, 1);
            e.get(l_t0);
            e.set(l_a); // b byte
            e.get(l_t1);
            e.get(l_a);
            e.op(W.i64_sub);
            e.set(l_t0);
            e.get(l_t0);
            e.k64(0);
            e.op(W.i64_lt_s);
            e.open(0x04, W.i64_t);
            e.k64(0);
            e.get(l_t0);
            e.op(W.i64_sub);
            e.op(0x05);
            e.get(l_t0);
            e.close();
            e.get(l_t2);
            e.op(W.i64_add);
            e.set(l_t2);
        }
        e.get(l_t2);
        e.set(l_t0);
        const q: u2 = @intCast(idx / per);
        zmmQLoad(e, dst, q, l_vtmp3);
        evexElemPut(e, l_vtmp3, idx % per, 2);
        zmmQStore(e, dst, q, l_vtmp3);
        if (ins.evex_mask != 0) e.close();
    }
}

fn emitEvexMadd(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const form = ins.form;
    const dst_e: u8 = if (form == 0) 4 else 2;
    const quarters = evexQuarters(ins);
    const per: u32 = 16 / dst_e;
    evexOpPrepB(e, ins, pc, next, dst_e, @as(u8, 16) << @intCast(ins.evex_ll));
    var q: u3 = 0;
    while (q < quarters) : (q += 1) {
        zmmQLoad(e, @intCast(ins.evex_v), @intCast(q), l_vtmp3);
        evexLoadBQ(e, ins, q, l_vtmp4);
        if (form == 0) {
            e.get(l_vtmp3);
            e.get(l_vtmp4);
            e.op(0xfd);
            e.uleb(0xba); // i32x4.dot_i16x8_s
            e.set(l_vtmp5);
        } else {
            e.get(l_vtmp3);
            e.simd(0x89); // extend_low_u8
            e.get(l_vtmp4);
            e.simd(0x87); // extend_low_s8
            e.simd(0x95); // mul
            e.set(l_vtmp5);
            e.get(l_vtmp3);
            e.simd(0x8a);
            e.get(l_vtmp4);
            e.simd(0x88);
            e.simd(0x95);
            e.set(l_vtmp2);
            e.get(l_vtmp5);
            e.get(l_vtmp2);
            e.simd(0x0d);
            e.ops(&ph16_even);
            e.get(l_vtmp5);
            e.get(l_vtmp2);
            e.simd(0x0d);
            e.ops(&ph16_odd);
            e.simd(0x8f);
            e.set(l_vtmp5);
        }
        evexPermStoreMasked(e, ins, q, dst_e, per, l_vtmp5);
    }
    var qz: u3 = q;
    while (qz < 4) : (qz += 1) zmmQZero(e, @intCast(ins.evex_reg), @intCast(qz));
}

fn emitEvexBwImm(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const form = ins.form;
    const elem: u8 = if (form == 0) 1 else 2;
    const quarters = evexQuarters(ins);
    const per: u32 = 16 / elem;
    const imm: u8 = @truncate(ins.imm);
    evexOpPrepB(e, ins, pc, next, elem, @as(u8, 16) << @intCast(ins.evex_ll));
    var q: u3 = 0;
    while (q < quarters) : (q += 1) {
        zmmQLoad(e, @intCast(ins.evex_v), @intCast(q), l_vtmp3);
        evexLoadBQ(e, ins, q, l_vtmp4);
        if (form == 0) {
            if (imm >= 32) {
                zeroV128Local(e, l_vtmp5);
            } else if (imm < 16) {
                var mask: [16]u8 = undefined;
                inline for (0..16) |i| {
                    const k = @as(u16, imm) + i;
                    mask[i] = if (k < 16) @intCast(16 + k) else @intCast(k - 16);
                }
                e.get(l_vtmp3);
                e.get(l_vtmp4);
                e.op(0xfd);
                e.uleb(0x0d);
                e.ops(&mask);
                e.set(l_vtmp5);
            } else {
                var mask: [16]u8 = undefined;
                inline for (0..16) |i| {
                    const k = @as(u16, imm - 16) + i;
                    mask[i] = if (k < 16) @intCast(k) else 16;
                }
                e.get(l_vtmp3);
                avxConst(e, [_]u8{0} ** 16);
                e.op(0xfd);
                e.uleb(0x0d);
                e.ops(&mask);
                e.set(l_vtmp5);
            }
        } else {
            const mask = if (form == 1) pshufhwMask(imm) else pshuflwMask(imm);
            e.get(l_vtmp4);
            e.get(l_vtmp4);
            e.op(0xfd);
            e.uleb(0x0d);
            e.ops(&mask);
            e.set(l_vtmp5);
        }
        evexPermStoreMasked(e, ins, q, elem, per, l_vtmp5);
    }
    var qz: u3 = q;
    while (qz < 4) : (qz += 1) zmmQZero(e, @intCast(ins.evex_reg), @intCast(qz));
}

fn emitEvexPshufD(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const quarters = evexQuarters(ins);
    const mask = pshufdMask(@truncate(ins.imm));
    evexOpPrepB(e, ins, pc, next, 4, @as(u8, 16) << @intCast(ins.evex_ll));
    var q: u3 = 0;
    while (q < quarters) : (q += 1) {
        evexLoadBQ(e, ins, q, l_vtmp4);
        e.get(l_vtmp4);
        e.get(l_vtmp4);
        e.op(0xfd);
        e.uleb(0x0d);
        e.ops(&mask);
        e.set(l_vtmp5);
        evexPermStoreMasked(e, ins, q, 4, 4, l_vtmp5);
    }
    var qz: u3 = q;
    while (qz < 4) : (qz += 1) zmmQZero(e, @intCast(ins.evex_reg), @intCast(qz));
}

/// Source selector for the shared per-quarter EVEX permute engine.
const EvexPermSrc = union(enum) { old_dst, reg: u5, mem, snap: u32 };

fn evexSrcQuarter(e: *Emit, dst: u5, src: EvexPermSrc, rr: u2, out: u32) void {
    switch (src) {
        .old_dst => zmmQLoad(e, dst, rr, out),
        .reg => |r| zmmQLoad(e, r, rr, out),
        .snap => |base| {
            e.get(base + rr);
            e.set(out);
        },
        .mem => {
            evexQuarterAddr(e, rr);
            memLoad128(e);
            e.set(out);
        },
    }
}

/// VPERM-style lane permutation across the 128-bit quarters of one or two
/// source vectors. Each output lane takes source lane `idx & selmask`; with
/// two sources the second supplies indices >= n. VPERMI2/T2, VPERMW and
/// VPERMD/Q all reduce to this shape.
fn emitEvexPermAcross(
    e: *Emit,
    ins: *const Insn,
    pc: u64,
    next: u64,
    elem: u8,
    selmask: u32,
    idxsrc: EvexPermSrc,
    d0: EvexPermSrc,
    d1: ?EvexPermSrc,
) void {
    const ll = ins.evex_ll;
    const quarters = evexQuarters(ins);
    const per: u32 = 16 / elem;
    const logper: u3 = switch (elem) {
        1 => 4,
        2 => 3,
        4 => 2,
        else => 1,
    };
    const sh: u3 = 4 - logper;
    const dst: u5 = @intCast(ins.evex_reg);
    if (ins.mem) {
        evexMemBase(e, ins, next);
        evexQuarterAddr(e, 0);
        tlbRead(e, pc, @as(u8, 16) << @intCast(ll));
    }
    // Replicate the low byte of each idx lane across that lane's bytes.
    const bmask: [16]u8 = switch (elem) {
        1 => .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 },
        2 => .{ 0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14 },
        4 => .{ 0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12 },
        else => .{ 0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8 },
    };
    const ramp: [16]u8 = switch (elem) {
        1 => .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
        2 => .{ 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1 },
        4 => .{ 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3 },
        else => .{ 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7 },
    };
    const nsrcq: u32 = if (d1 == null) quarters else @as(u32, quarters) * 2;
    var q: u3 = 0;
    while (q < quarters) : (q += 1) {
        switch (idxsrc) {
            .old_dst => zmmQLoad(e, dst, @intCast(q), l_vtmp3),
            .reg => |r| zmmQLoad(e, r, @intCast(q), l_vtmp3),
            .snap => |base| {
                e.get(base + q);
                e.set(l_vtmp3);
            },
            .mem => unreachable,
        }
        e.get(l_vtmp3);
        e.get(l_vtmp3);
        e.op(0xfd);
        e.uleb(0x0d);
        e.ops(&bmask);
        e.set(l_vtmp3);
        // idxm = idx & selmask
        e.get(l_vtmp3);
        avxConst(e, @splat(@as(u8, @intCast(selmask))));
        e.op(0xfd);
        e.uleb(0x4e);
        e.set(l_vtmp3);
        // within = ((idxm & (per-1)) << sh) + ramp
        e.get(l_vtmp3);
        avxConst(e, @splat(@as(u8, @intCast(per - 1))));
        e.op(0xfd);
        e.uleb(0x4e);
        e.k32(sh);
        e.op(0xfd);
        e.uleb(0x6b);
        avxConst(e, ramp);
        e.op(0xfd);
        e.uleb(0x6e);
        e.set(l_vtmp4);
        // qsel = (idxm >> logper) & (nsrcq-1)
        e.get(l_vtmp3);
        e.k32(logper);
        e.op(0xfd);
        e.uleb(0x6d);
        avxConst(e, @splat(@as(u8, @intCast(nsrcq - 1))));
        e.op(0xfd);
        e.uleb(0x4e);
        e.set(l_vtmp3);
        zeroV128Local(e, l_vtmp5);
        var r: u32 = 0;
        while (r < nsrcq) : (r += 1) {
            if (d1 != null and r >= quarters) {
                evexSrcQuarter(e, dst, d1.?, @intCast(r - quarters), l_vtmp6);
            } else evexSrcQuarter(e, dst, d0, @intCast(r), l_vtmp6);
            e.get(l_vtmp6);
            e.get(l_vtmp4);
            e.op(0xfd);
            e.uleb(0x0e); // i8x16.swizzle
            e.set(l_vtmp2);
            e.get(l_vtmp3);
            avxConst(e, @splat(@as(u8, @intCast(r))));
            e.op(0xfd);
            e.uleb(0x23); // i8x16.eq
            e.set(l_vtmp6);
            avxBitselectV(e, l_vtmp5, l_vtmp2, l_vtmp6, l_vtmp5);
        }
        evexPermStoreMasked(e, ins, @intCast(q), elem, per, l_vtmp5);
    }
    var qz: u3 = q;
    while (qz < 4) : (qz += 1) zmmQZero(e, dst, @intCast(qz));
}

fn emitEvexBlendM(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const form = ins.form;
    const elem: u8 = switch (form) {
        0, 2 => 4,
        1, 3 => 8,
        4 => 1,
        else => 2,
    };
    const quarters = evexQuarters(ins);
    const per: u32 = 16 / elem;
    const dst: u5 = @intCast(ins.evex_reg);
    evexOpPrepB(e, ins, pc, next, elem, @as(u8, 16) << @intCast(ins.evex_ll));
    var q: u3 = 0;
    while (q < quarters) : (q += 1) {
        zmmQLoad(e, @intCast(ins.evex_v), @intCast(q), l_vtmp3); // merge source
        evexLoadBQ(e, ins, q, l_vtmp4); // mask-selected source
        evexElemMask(e, kLocal(@intCast(ins.evex_mask)), @as(u32, q) * per, elem, l_vtmp6);
        if (ins.evex_zero) {
            zeroV128Local(e, l_vtmp2);
            avxBitselectV(e, l_vtmp4, l_vtmp2, l_vtmp6, l_vtmp5);
        } else avxBitselectV(e, l_vtmp4, l_vtmp3, l_vtmp6, l_vtmp5);
        zmmQStore(e, dst, @intCast(q), l_vtmp5);
    }
    var qz: u3 = q;
    while (qz < 4) : (qz += 1) zmmQZero(e, dst, @intCast(qz));
}

fn emitEvexPermI2(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const form = ins.form;
    const elem: u8 = switch (form) {
        0, 6 => 1,
        1, 7 => 2,
        2, 4, 8, 10 => 4,
        else => 8,
    };
    const n: u32 = (@as(u32, 16) << @intCast(ins.evex_ll)) / elem;
    const dst: u5 = @intCast(ins.evex_reg);
    const a4: u5 = @intCast(ins.evex_v);
    const b4: u5 = @intCast(ins.evex_rm);
    const t2 = form >= 6;
    const rm_is_dst = !ins.mem and b4 == dst;
    // A table that aliases the destination must be read from a snapshot:
    // the per-quarter stores would otherwise overwrite it.
    const need_snap = t2 or a4 == dst or rm_is_dst;
    var d0: EvexPermSrc = if (t2) .old_dst else .{ .reg = a4 };
    var d1: EvexPermSrc = if (ins.mem) .mem else .{ .reg = b4 };
    if (need_snap) {
        const quarters = evexQuarters(ins);
        var sq: u3 = 0;
        while (sq < quarters) : (sq += 1) zmmQLoad(e, dst, @intCast(sq), l_vtmp7 + @as(u32, sq));
        if (t2 or a4 == dst) d0 = .{ .snap = l_vtmp7 };
        if (rm_is_dst) d1 = .{ .snap = l_vtmp7 };
    }
    const idx: EvexPermSrc = if (t2) .{ .reg = a4 } else .old_dst;
    emitEvexPermAcross(e, ins, pc, next, elem, 2 * n - 1, idx, d0, d1);
}

/// EVEX VSIB: address = base + sign_or_zero_extend(index[i]) * scale + disp
/// (+ FS/GS base). Leaves the linear address in l_va.
fn evexVsibAddr(e: *Emit, ins: *const Insn, i: u32, idx_e: u8) void {
    evexElemLoad(e, @intCast(ins.sib_index), i, idx_e);
    if (idx_e == 4) {
        e.get(l_t0);
        e.op(W.i32_wrap);
        e.op(W.i64_ext_s);
        e.set(l_t0);
    }
    e.get(l_t0);
    if (ins.scale != 0) {
        e.k64(@as(u64, 1) << ins.scale);
        e.op(W.i64_mul);
    }
    e.set(l_t2);
    if (ins.has_base) e.get(gprLocal(ins.base)) else e.k64(0);
    e.get(l_t2);
    e.op(W.i64_add);
    if (ins.disp != 0) {
        e.k64(@bitCast(ins.disp));
        e.op(W.i64_add);
    }
    if (ins.pfx.seg == 0x64) {
        e.get(l_fs);
        e.op(W.i64_add);
    } else if (ins.pfx.seg == 0x65) {
        e.get(l_gs);
        e.op(W.i64_add);
    }
    e.set(l_va);
}

fn emitEvexGatherScatter(e: *Emit, ins: *const Insn, pc: u64, next: u64, scatter: bool) void {
    _ = next;
    const form = ins.form;
    const data_e: u8 = if (form & 2 != 0) 8 else 4;
    const idx_e: u8 = if (form & 1 != 0) 8 else 4;
    const mx: u8 = if (data_e > idx_e) data_e else idx_e;
    const n: u32 = (@as(u32, 16) << @as(u5, @intCast(ins.evex_ll))) / mx;
    const dst: u5 = @intCast(ins.evex_reg);
    const mask = ins.evex_mask;
    const per: u32 = 16 / data_e;
    // Fault/SMC pre-check: no architectural state is changed before this
    // pass succeeds, so a hand-back re-executes the whole instruction in
    // the interpreter with precise partial-update semantics.
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        evexElemOn(e, kLocal(@intCast(mask)), i);
        e.open(0x04, W.void_t);
        evexVsibAddr(e, ins, i, idx_e);
        if (scatter) tlbWriteCheck(e, pc, data_e) else tlbRead(e, pc, data_e);
        e.close();
    }
    i = 0;
    while (i < n) : (i += 1) {
        evexElemOn(e, kLocal(@intCast(mask)), i);
        e.open(0x04, W.void_t);
        evexVsibAddr(e, ins, i, idx_e);
        if (scatter) {
            evexElemLoad(e, dst, i, data_e);
            e.get(l_t0);
            e.set(l_val);
            tlbWriteCheck(e, pc, data_e);
            memStore(e, data_e);
        } else {
            tlbRead(e, pc, data_e);
            memLoad(e, data_e);
            e.set(l_t0);
            const q: u2 = @intCast(i / per);
            zmmQLoad(e, dst, q, l_vtmp3);
            evexElemPut(e, l_vtmp3, i % per, data_e);
            zmmQStore(e, dst, q, l_vtmp3);
        }
        // Clear this element's mask bit (gather/scatter update k).
        e.get(kLocal(@intCast(mask)));
        e.k64(~(@as(u64, 1) << @intCast(i)));
        e.op(W.i64_and);
        e.set(kLocal(@intCast(mask)));
        e.close();
    }
    if (!scatter) {
        const boundary: u32 = n * data_e;
        var zq: u3 = 0;
        while (zq < 4) : (zq += 1) {
            const lo: u32 = @as(u32, zq) * 16;
            if (lo >= boundary) {
                zmmQZero(e, dst, @intCast(zq));
            } else if (lo + 16 > boundary) {
                var m: [16]u8 = undefined;
                for (&m, 0..) |*b, bi| b.* = if (bi < boundary - lo) 0xff else 0;
                zmmQLoad(e, dst, @intCast(zq), l_vtmp3);
                avxConst(e, m);
                e.op(0xfd);
                e.uleb(0x4e);
                zmmQStore(e, dst, @intCast(zq), l_vtmp3);
            }
        }
    }
}

fn emitEvexPermW(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const n: u32 = (@as(u32, 16) << @intCast(ins.evex_ll)) / 2;
    const a4: u5 = @intCast(ins.evex_v);
    const b4: u5 = @intCast(ins.evex_rm);
    const d0: EvexPermSrc = if (ins.mem) .mem else .{ .reg = b4 };
    emitEvexPermAcross(e, ins, pc, next, 2, n - 1, .{ .reg = a4 }, d0, null);
}

fn emitEvexPshufB(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const ll = ins.evex_ll;
    const quarters = evexQuarters(ins);
    const dst: u5 = @intCast(ins.evex_reg);
    const a4: u5 = @intCast(ins.evex_v);
    const b4: u5 = @intCast(ins.evex_rm);
    if (ins.mem) {
        evexMemBase(e, ins, next);
        evexQuarterAddr(e, 0);
        tlbRead(e, pc, @as(u8, 16) << @intCast(ll));
    }
    var q: u3 = 0;
    while (q < quarters) : (q += 1) {
        zmmQLoad(e, a4, @intCast(q), l_vtmp3);
        if (ins.mem) {
            evexQuarterAddr(e, @intCast(q));
            memLoad128(e);
            e.set(l_vtmp4);
        } else zmmQLoad(e, b4, @intCast(q), l_vtmp4);
        e.get(l_vtmp4);
        e.set(l_vtmp5);
        // idx = ctrl & 0x0f
        e.get(l_vtmp5);
        avxConst(e, @splat(@as(u8, 0x0f)));
        e.op(0xfd);
        e.uleb(0x4e);
        e.set(l_vtmp5);
        e.get(l_vtmp3);
        e.get(l_vtmp5);
        e.op(0xfd);
        e.uleb(0x0e); // swizzle
        e.set(l_vtmp2);
        // high bit set in the control byte => zero.
        e.get(l_vtmp4);
        avxConst(e, [_]u8{0} ** 16);
        e.op(0xfd);
        e.uleb(0x25); // i8x16.lt_s
        e.set(l_vtmp6);
        zeroV128Local(e, l_vtmp5);
        avxBitselectV(e, l_vtmp2, l_vtmp5, l_vtmp6, l_vtmp3);
        evexPermStoreMasked(e, ins, @intCast(q), 1, 16, l_vtmp3);
    }
    var qz: u3 = q;
    while (qz < 4) : (qz += 1) zmmQZero(e, dst, @intCast(qz));
}

fn emitEvexShuf(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const pd = ins.form == 1;
    const elem: u8 = if (pd) 8 else 4;
    const per: u32 = 16 / elem;
    const quarters = evexQuarters(ins);
    const dst: u5 = @intCast(ins.evex_reg);
    const a4: u5 = @intCast(ins.evex_v);
    const b4: u5 = @intCast(ins.evex_rm);
    const mask = ins.evex_mask;
    const outq = [4]u32{ l_vtmp2, l_vtmp3, l_vtmp4, l_vtmp5 };
    if (ins.mem) {
        evexMemBase(e, ins, next);
        evexQuarterAddr(e, 0);
        tlbRead(e, pc, @as(u8, 16) << @intCast(ins.evex_ll));
    }
    var q: u3 = 0;
    while (q < quarters) : (q += 1) {
        if (mask != 0 and ins.evex_zero) {
            zeroV128Local(e, outq[q]);
        } else zmmQLoad(e, dst, @intCast(q), outq[q]);
    }
    q = 0;
    while (q < quarters) : (q += 1) {
        var j: u32 = 0;
        while (j < per) : (j += 1) {
            const i = @as(u32, q) * per + j;
            var src: u5 = a4;
            var slot: u32 = 0;
            if (pd) {
                if (j == 0) {
                    slot = @as(u32, q) * per + @as(u32, @intCast((ins.imm >> @intCast(2 * q)) & 1));
                } else {
                    src = b4;
                    slot = @as(u32, q) * per + @as(u32, @intCast((ins.imm >> @intCast(2 * q + 1)) & 1));
                }
            } else {
                src = if (j < 2) a4 else b4;
                slot = @as(u32, q) * per + @as(u32, @intCast((ins.imm >> @intCast(2 * j)) & 3));
            }
            if (mask != 0) {
                evexElemOn(e, kLocal(@intCast(mask)), i);
                e.open(0x04, W.void_t);
            }
            if (ins.mem) {
                evexMemElem(e, l_t0, slot * elem, elem);
            } else evexElemLoad(e, src, slot, elem);
            evexElemPut(e, outq[q], j, elem);
            if (mask != 0) e.close();
        }
    }
    q = 0;
    while (q < quarters) : (q += 1) zmmQStore(e, dst, @intCast(q), outq[q]);
    var qz: u3 = quarters;
    while (qz < 4) : (qz += 1) zmmQZero(e, dst, @intCast(qz));
}

fn emitEvexPmovM(e: *Emit, ins: *const Insn, _: u64, _: u64) void {
    const elem: u8 = switch (ins.form) {
        0 => 1,
        1 => 2,
        2 => 4,
        else => 8,
    };
    const quarters = evexQuarters(ins);
    const per: u32 = 16 / elem;
    const dst: u5 = @intCast(ins.evex_reg);
    const kk = kLocal(@intCast(ins.evex_rm & 7));
    var q: u3 = 0;
    while (q < quarters) : (q += 1) {
        evexElemMask(e, kk, @as(u32, q) * per, elem, l_vtmp3);
        zmmQStore(e, dst, @intCast(q), l_vtmp3);
    }
    var qz: u3 = q;
    while (qz < 4) : (qz += 1) zmmQZero(e, dst, @intCast(qz));
}

/// Load the element at runtime index `cnt` (i32 local) from a zmm register
/// into l_t0, zero-extended to i64.
fn evexRegElemDyn(e: *Emit, reg: u5, cnt: u32, elem: u8, quarters: u3) void {
    const per: u32 = 16 / elem;
    const logper: u3 = switch (elem) {
        1 => 4,
        2 => 3,
        4 => 2,
        else => 1,
    };
    const sh: u3 = 4 - logper;
    const ramp: [16]u8 = switch (elem) {
        1 => .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
        2 => .{ 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1 },
        4 => .{ 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3 },
        else => .{ 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7 },
    };
    e.get(cnt);
    e.k32(@intCast(per - 1));
    e.op(W.i32_and);
    e.k32(sh);
    e.op(W.i32_shl);
    e.op(0xfd);
    e.uleb(0x0f); // i8x16.splat
    avxConst(e, ramp);
    e.op(0xfd);
    e.uleb(0x6e);
    e.set(l_vtmp5);
    zmmQLoad(e, reg, 0, l_vtmp6);
    var k: u3 = 1;
    while (k < quarters) : (k += 1) {
        zmmQLoad(e, reg, @intCast(k), l_vtmp2);
        e.get(l_vtmp2);
        e.get(l_vtmp6);
        e.get(cnt);
        e.k32(logper);
        e.op(W.i32_shr_u);
        e.k32(@intCast(k));
        e.op(W.i32_eq);
        e.op(W.select);
        e.set(l_vtmp6);
    }
    e.get(l_vtmp6);
    e.get(l_vtmp5);
    e.op(0xfd);
    e.uleb(0x0e); // swizzle
    e.op(0xfd);
    e.uleb(switch (elem) {
        1 => 0x16, // i8x16.extract_lane_u
        2 => 0x19, // i16x8.extract_lane_u
        4 => 0x1b, // i32x4.extract_lane
        else => 0x1d, // i64x2.extract_lane
    });
    e.uleb(0);
    if (elem != 8) e.op(W.i64_ext_u);
    e.set(l_t0);
}

fn emitEvexExpand(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const form = ins.form;
    const elem: u8 = if (form == 0 or form == 2) 4 else 8;
    const ll = ins.evex_ll;
    const quarters = evexQuarters(ins);
    const per: u32 = 16 / elem;
    const n: u32 = (@as(u32, 16) << @intCast(ll)) / elem;
    const dst: u5 = @intCast(ins.evex_reg);
    const src: u5 = @intCast(ins.evex_rm);
    const mask = ins.evex_mask;
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_t1); // base
    }
    if (mask != 0 and ins.evex_zero) {
        var zq: u3 = 0;
        while (zq < quarters) : (zq += 1) zmmQZero(e, dst, @intCast(zq));
    }
    e.k32(0);
    e.set(l_idx);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (mask != 0) {
            evexElemOn(e, kLocal(@intCast(mask)), i);
            e.open(0x04, W.void_t);
        }
        if (ins.mem) {
            e.get(l_t1);
            e.get(l_idx);
            e.op(W.i64_ext_u);
            if (elem != 1) {
                e.k64(elem);
                e.op(W.i64_mul);
            }
            e.op(W.i64_add);
            e.set(l_va);
            tlbRead(e, pc, elem);
            memLoad(e, elem);
            e.set(l_t0);
        } else evexRegElemDyn(e, src, l_idx, elem, quarters);
        const qq: u2 = @intCast(i / per);
        // The zeroing pass above already cleared inactive lanes, so
        // accumulate into the destination quarter rather than restarting
        // from zero for every active lane.
        zmmQLoad(e, dst, qq, l_vtmp3);
        evexElemPut(e, l_vtmp3, i % per, elem);
        zmmQStore(e, dst, qq, l_vtmp3);
        e.get(l_idx);
        e.k32(1);
        e.op(0x6a); // i32.add
        e.set(l_idx);
        if (mask != 0) e.close();
    }
    var qz: u3 = quarters;
    while (qz < 4) : (qz += 1) zmmQZero(e, dst, @intCast(qz));
}

fn emitEvexCompress(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const form = ins.form;
    const elem: u8 = if (form == 0 or form == 2) 4 else 8;
    const ll = ins.evex_ll;
    const quarters = evexQuarters(ins);
    const per: u32 = 16 / elem;
    const n: u32 = (@as(u32, 16) << @intCast(ll)) / elem;
    const logper: u3 = if (elem == 8) 1 else 2;
    const src: u5 = @intCast(ins.evex_reg);
    const dst: u5 = @intCast(ins.evex_rm);
    const mask = ins.evex_mask;
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_t1); // base
        e.k32(0);
        e.set(l_idx);
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if (mask != 0) {
                evexElemOn(e, kLocal(@intCast(mask)), i);
                e.open(0x04, W.void_t);
            }
            evexElemLoad(e, src, i, elem);
            e.get(l_t1);
            e.get(l_idx);
            e.op(W.i64_ext_u);
            if (elem != 1) {
                e.k64(elem);
                e.op(W.i64_mul);
            }
            e.op(W.i64_add);
            e.set(l_va);
            tlbWriteCheck(e, pc, elem);
            e.get(l_t0);
            e.set(l_val);
            memStore(e, elem);
            e.get(l_idx);
            e.k32(1);
            e.op(0x6a);
            e.set(l_idx);
            if (mask != 0) e.close();
        }
        return;
    }
    if (mask != 0 and ins.evex_zero) {
        var zq: u3 = 0;
        while (zq < 4) : (zq += 1) zmmQZero(e, dst, @intCast(zq));
    }
    const laneids: [16]u8 = if (elem == 4)
        .{ 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0 }
    else
        .{ 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0 };
    e.k32(0);
    e.set(l_idx);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (mask != 0) {
            evexElemOn(e, kLocal(@intCast(mask)), i);
            e.open(0x04, W.void_t);
        }
        evexElemLoad(e, src, i, elem);
        e.get(l_t0);
        if (elem == 4) {
            e.op(W.i32_wrap);
            e.op(0xfd);
            e.uleb(0x11); // i32x4.splat
        } else {
            e.op(0xfd);
            e.uleb(0x12); // i64x2.splat
        }
        e.set(l_vtmp);
        var qo: u3 = 0;
        while (qo < quarters) : (qo += 1) {
            e.get(l_idx);
            e.k32(logper);
            e.op(W.i32_shr_u);
            e.k32(@intCast(qo));
            e.op(W.i32_eq);
            e.open(0x04, W.void_t);
            // mask = (lane-id == cnt % per)
            avxConst(e, laneids);
            e.get(l_idx);
            e.k32(@intCast(per - 1));
            e.op(W.i32_and);
            if (elem == 8) e.op(W.i64_ext_u);
            e.op(0xfd);
            e.uleb(if (elem == 4) 0x11 else 0x12);
            e.op(0xfd);
            e.uleb(if (elem == 4) 0x37 else 0xd6); // i32x4/i64x2.eq
            e.set(l_vtmp6);
            zmmQLoad(e, dst, @intCast(qo), l_vtmp4);
            avxBitselectV(e, l_vtmp4, l_vtmp, l_vtmp6, l_vtmp4);
            zmmQStore(e, dst, @intCast(qo), l_vtmp4);
            e.close();
        }
        e.get(l_idx);
        e.k32(1);
        e.op(0x6a);
        e.set(l_idx);
        if (mask != 0) e.close();
    }
    var qz: u3 = quarters;
    while (qz < 4) : (qz += 1) zmmQZero(e, dst, @intCast(qz));
}

fn evexElemLoad(e: *Emit, reg: u5, i: u32, elem: u8) void {
    const per: u32 = 16 / elem;
    const q: u2 = @intCast(i / per);
    const idx = i % per;
    zmmQLoad(e, reg, q, l_vtmp6);
    e.get(l_vtmp6);
    e.op(0xfd);
    e.uleb(switch (elem) {
        1 => 0x16,
        2 => 0x19,
        4 => 0x1b,
        else => 0x1d,
    });
    e.uleb(idx);
    if (elem != 8) e.op(W.i64_ext_u);
    e.set(l_t0);
}

fn evexElemPut(e: *Emit, out: u32, idx: u32, elem: u8) void {
    e.get(out);
    e.get(l_t0);
    if (elem != 8) e.op(W.i32_wrap);
    e.simd(switch (elem) {
        1 => 0x17,
        2 => 0x1a,
        4 => 0x1c,
        else => 0x1e,
    });
    e.uleb(idx);
    e.set(out);
}

fn evexMemElem(e: *Emit, base: u32, off: u32, elem: u8) void {
    e.get(base);
    if (off != 0) {
        e.k64(off);
        e.op(W.i64_add);
    }
    e.set(l_va);
    memLoad(e, elem);
    e.set(l_t0);
}

fn emitEvexPermMisc(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const form = ins.form;
    const ll = ins.evex_ll;
    const quarters = evexQuarters(ins);
    const elem: u8 = if (form & 1 != 0) 8 else 4;
    const per: u32 = 16 / elem;
    const n: u32 = (@as(u32, 16) << @intCast(ll)) / elem;
    const dst: u5 = @intCast(ins.evex_reg);
    const a4: u5 = @intCast(ins.evex_v);
    const b4: u5 = @intCast(ins.evex_rm);
    const outq = [4]u32{ l_vtmp2, l_vtmp3, l_vtmp4, l_vtmp5 };
    // Source memory base (b or extract destination).
    var mem = false;
    if (form <= 17 and ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_t1);
        evexQuarterAddr(e, 0); // l_t0 = base via meta? set l_t0 from l_t1
        // tlbRead the full operand (16 or VL bytes)
        const bytes: u8 = if (form >= 14) 16 else @as(u8, 16) << @intCast(ll);
        e.get(l_t1);
        e.set(l_va);
        tlbRead(e, pc, bytes);
        mem = true;
    }
    if (form >= 8 and form <= 13) {
        var q: u3 = 0;
        while (q < quarters) : (q += 1) {
            if (ins.evex_mask != 0 and ins.evex_zero) {
                zeroV128Local(e, outq[q]);
            } else zmmQLoad(e, dst, @intCast(q), outq[q]);
        }
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if (ins.evex_mask != 0) {
                evexElemOn(e, kLocal(@intCast(ins.evex_mask)), i);
                e.open(0x04, W.void_t);
            }
            var sel: u32 = 0;
            var from_b = false;
            if (form <= 11) {
                const lanes: u32 = @as(u32, 1) << @intCast(ll);
                const l = i / per;
                sel = (@as(u32, @truncate(ins.imm)) >> @intCast(2 * l)) & 3;
                from_b = lanes != 1 and l * 2 >= lanes;
                sel = sel * per + (i % per);
            } else {
                const sh: u32 = @intCast(ins.imm);
                const k = (i + sh) % n;
                from_b = i + sh < n;
                sel = k;
            }
            if (from_b) {
                if (mem) evexMemElem(e, l_t1, sel * elem, elem) else evexElemLoad(e, b4, sel, elem);
            } else {
                evexElemLoad(e, a4, sel, elem);
            }
            const qq: u2 = @intCast(i / per);
            evexElemPut(e, outq[qq], i % per, elem);
            if (ins.evex_mask != 0) e.close();
        }
    } else if (form >= 14 and form <= 17) {
        // VINSERT F/I 32x4/64x2: merge masking reads the old destination,
        // and the mask applies to every element (inactive -> old/zero).
        var q: u3 = 0;
        while (q < quarters) : (q += 1) {
            if (ins.evex_mask != 0 and ins.evex_zero) {
                zeroV128Local(e, outq[q]);
            } else zmmQLoad(e, dst, @intCast(q), outq[q]);
        }
        const lanes: u32 = @as(u32, 1) << @intCast(ll);
        const lane_sel: u32 = if (lanes == 1) 0 else (@as(u32, @truncate(ins.imm)) & (lanes - 1));
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if (ins.evex_mask != 0) {
                evexElemOn(e, kLocal(@intCast(ins.evex_mask)), i);
                e.open(0x04, W.void_t);
            }
            if (i / per == lane_sel) {
                if (mem) evexMemElem(e, l_t1, (i % per) * elem, elem) else evexElemLoad(e, b4, i % per, elem);
            } else evexElemLoad(e, a4, i, elem);
            const qq: u2 = @intCast(i / per);
            evexElemPut(e, outq[qq], i % per, elem);
            if (ins.evex_mask != 0) e.close();
        }
    } else {
        // VEXTRACT F/I 32x4/64x2: one 128-bit lane of reg to r/m.
        const src4: u5 = dst;
        const lanes: u32 = @as(u32, 1) << @intCast(ll);
        const lane_sel: u32 = if (lanes == 1) 0 else (@as(u32, @truncate(ins.imm)) & (lanes - 1));
        if (!ins.mem) {
            const dd: u5 = b4;
            // Only the low 128-bit lane is preserved for merge masking;
            // everything else is zeroed.
            if (ins.evex_mask != 0 and ins.evex_zero) {
                zeroV128Local(e, outq[0]);
            } else zmmQLoad(e, dd, 0, outq[0]);
            var qq: u3 = 1;
            while (qq < quarters) : (qq += 1) zeroV128Local(e, outq[qq]);
            var j: u32 = 0;
            while (j < per) : (j += 1) {
                if (ins.evex_mask != 0) {
                    evexElemOn(e, kLocal(@intCast(ins.evex_mask)), j);
                    e.open(0x04, W.void_t);
                }
                evexElemLoad(e, src4, lane_sel * per + j, elem);
                evexElemPut(e, outq[0], j, elem);
                if (ins.evex_mask != 0) e.close();
            }
            // zero everything above the low 128-bit lane
            e.k64(0);
            e.set(l_t0);
            var z: u32 = per;
            while (z < 64 / elem) : (z += 1) {
                const zq: u2 = @intCast(z / per);
                evexElemPut(e, outq[zq], z % per, elem);
            }
            var qz: u3 = 0;
            while (qz < quarters) : (qz += 1) zmmQStore(e, dd, @intCast(qz), outq[qz]);
            var qzz: u3 = quarters;
            while (qzz < 4) : (qzz += 1) zmmQZero(e, dd, @intCast(qzz));
            return;
        }
        // memory destination: pre-check active elements, then write
        emitEa(e, ins, next, true);
        e.set(l_t1);
        var j: u32 = 0;
        while (j < per) : (j += 1) {
            if (ins.evex_mask != 0 and !ins.evex_zero) {
                evexElemOn(e, kLocal(@intCast(ins.evex_mask)), j);
                e.open(0x04, W.void_t);
                e.get(l_t1);
                if (j != 0) {
                    e.k64(j * elem);
                    e.op(W.i64_add);
                }
                e.set(l_va);
                tlbWriteCheck(e, pc, elem);
                e.close();
            } else if (ins.evex_mask == 0) {
                e.get(l_t1);
                if (j != 0) {
                    e.k64(j * elem);
                    e.op(W.i64_add);
                }
                e.set(l_va);
                tlbWriteCheck(e, pc, elem);
            }
        }
        j = 0;
        while (j < per) : (j += 1) {
            const on = ins.evex_mask == 0;
            if (ins.evex_mask != 0) {
                evexElemOn(e, kLocal(@intCast(ins.evex_mask)), j);
                e.open(0x04, W.void_t);
            }
            _ = on;
            e.get(l_t1);
            if (j != 0) {
                e.k64(j * elem);
                e.op(W.i64_add);
            }
            e.set(l_va);
            evexElemLoad(e, src4, lane_sel * per + j, elem);
            e.get(l_t0);
            e.set(l_val);
            memStore(e, elem);
            if (ins.evex_mask != 0) e.close();
        }
        return;
    }
    var q: u3 = 0;
    while (q < quarters) : (q += 1) zmmQStore(e, dst, @intCast(q), outq[q]);
    var qz: u3 = quarters;
    while (qz < 4) : (qz += 1) zmmQZero(e, dst, @intCast(qz));
}

fn emitEvexPermil(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const quarters = evexQuarters(ins);
    const elem: u8 = if (ins.form & 1 != 0) 8 else 4;
    const per_q: u32 = 16 / elem;
    const ll = ins.evex_ll;
    const bcast = false;
    _ = bcast;
    if (ins.form == 4 or ins.form == 5) {
        // immediate form: source is r/m
        const src4: u5 = @intCast(ins.evex_rm);
        const imm: u8 = @truncate(ins.imm);
        if (ins.mem) {
            evexMemBase(e, ins, next);
            evexQuarterAddr(e, 0);
            tlbRead(e, pc, @as(u8, 16) << @intCast(ll));
        }
        var q: u3 = 0;
        while (q < quarters) : (q += 1) {
            if (ins.mem) {
                evexQuarterAddr(e, @intCast(q));
                memLoad128(e);
                e.set(l_vtmp3);
            } else zmmQLoad(e, src4, @intCast(q), l_vtmp3);
            const m: [16]u8 = if (elem == 8)
                permilpdMask((imm >> @intCast(2 * q)) & 3)
            else
                permilpsMask(imm);
            e.get(l_vtmp3);
            e.get(l_vtmp3);
            e.op(0xfd);
            e.uleb(0x0d);
            e.ops(&m);
            e.set(l_vtmp5);
            evexPermStoreMasked(e, ins, q, elem, per_q, l_vtmp5);
        }
        var qz: u3 = q;
        while (qz < 4) : (qz += 1) zmmQZero(e, @intCast(ins.evex_reg), @intCast(qz));
    } else {
        // variable form: control in r/m, data in VEX.vvvv
        const ctl4: u5 = @intCast(ins.evex_rm);
        const src4: u5 = @intCast(ins.evex_v);
        if (ins.mem) {
            evexMemBase(e, ins, next);
            evexQuarterAddr(e, 0);
            tlbRead(e, pc, @as(u8, 16) << @intCast(ll));
        }
        var q: u3 = 0;
        while (q < quarters) : (q += 1) {
            if (ins.mem) {
                evexQuarterAddr(e, @intCast(q));
                memLoad128(e);
                e.set(l_vtmp4);
            } else zmmQLoad(e, ctl4, @intCast(q), l_vtmp4);
            zmmQLoad(e, src4, @intCast(q), l_vtmp3);
            e.get(l_vtmp3);
            avxSwizzleIndices(e, l_vtmp4, elem);
            e.op(0xfd);
            e.uleb(0x0e); // i8x16.swizzle
            e.set(l_vtmp5);
            evexPermStoreMasked(e, ins, q, elem, per_q, l_vtmp5);
        }
        var qz: u3 = q;
        while (qz < 4) : (qz += 1) zmmQZero(e, @intCast(ins.evex_reg), @intCast(qz));
    }
}

fn emitEvex2(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const sub: decode.Evex2 = @enumFromInt(ins.aux);
    switch (sub) {
        .bcast => emitEvexBcast(e, ins, pc, next),
        .perm => if (ins.form <= 3) emitEvexPermD(e, ins, pc, next) else if (ins.form <= 7) emitEvexPermil(e, ins, pc, next) else emitEvexPermMisc(e, ins, pc, next),
        .permi2 => emitEvexPermI2(e, ins, pc, next),
        .permw => emitEvexPermW(e, ins, pc, next),
        .gather => emitEvexGatherScatter(e, ins, pc, next, false),
        .scatter => emitEvexGatherScatter(e, ins, pc, next, true),
        .pshufb => emitEvexPshufB(e, ins, pc, next),
        .pmovm => emitEvexPmovM(e, ins, pc, next),
        .shuf => emitEvexShuf(e, ins, pc, next),
        .expand => emitEvexExpand(e, ins, pc, next),
        .compress => emitEvexCompress(e, ins, pc, next),
        .shifti => emitEvexShiftI(e, ins, pc, next),
        .shiftr => emitEvexShiftR(e, ins, pc, next),
        .shiftv => emitEvexShiftV(e, ins, pc, next),
        .ternlog => emitEvexTernlog(e, ins, pc, next),
        .abs_ => emitEvexAbs(e, ins, pc, next),
        .sat => emitEvexSat(e, ins, pc, next),
        .lzcnt => emitEvexLzcnt(e, ins, pc, next),
        .conflict => emitEvexConflict(e, ins, pc, next),
        .pshufd => emitEvexPshufD(e, ins, pc, next),
        .fpclass => emitEvexFpClass(e, ins, pc, next),
        .range => emitEvexRange(e, ins, pc, next),
        .blendm => emitEvexBlendM(e, ins, pc, next),
        .pmovext => emitEvexPmovExt(e, ins, pc, next),
        .pmovn => emitEvexPmovN(e, ins, pc, next),
        .bwnarrow => emitEvexBwNarrow(e, ins, pc, next),
        .madd => emitEvexMadd(e, ins, pc, next),
        .dbpsad => emitEvexDbpsad(e, ins, pc, next),
        .bwimm => emitEvexBwImm(e, ins, pc, next),
        .bwbin => emitEvexBwBin(e, ins, pc, next),
        else => unreachable,
    }
}

fn emitAvxPshufb(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const hi = ins.vex_l;
    const dst = ins.reg;
    var b_lo: u32 = xmmLocal(ins.rm);
    var b_hi: u32 = ymmLocal(ins.rm);
    if (ins.mem) {
        avxRmLocals(e, ins, pc, next, hi, l_vtmp, l_vtmp2, false);
        b_lo = l_vtmp;
        b_hi = l_vtmp2;
    }
    e.get(xmmLocal(ins.vvvv));
    e.get(b_lo);
    avxSwizzle(e);
    e.set(xmmLocal(dst));
    if (hi) {
        e.get(ymmLocal(ins.vvvv));
        e.get(b_hi);
        avxSwizzle(e);
        e.set(ymmLocal(dst));
    } else zeroV128Local(e, ymmLocal(dst));
}

/// Lane-wise single-source shuffle (VPSHUFD): dst = shuffle(r/m, imm).
fn emitAvxShuf(e: *Emit, ins: *const Insn, pc: u64, next: u64, mask: [16]u8) void {
    const hi = ins.vex_l;
    const dst = ins.reg;
    var b_lo: u32 = xmmLocal(ins.rm);
    var b_hi: u32 = ymmLocal(ins.rm);
    if (ins.mem) {
        avxRmLocals(e, ins, pc, next, hi, l_vtmp, l_vtmp2, false);
        b_lo = l_vtmp;
        b_hi = l_vtmp2;
    }
    e.get(b_lo);
    e.get(b_lo);
    e.op(0xfd);
    e.uleb(0x0d); // i8x16.shuffle
    e.ops(&mask);
    e.set(xmmLocal(dst));
    if (hi) {
        e.get(b_hi);
        e.get(b_hi);
        e.op(0xfd);
        e.uleb(0x0d);
        e.ops(&mask);
        e.set(ymmLocal(dst));
    } else zeroV128Local(e, ymmLocal(dst));
}

fn avxCopyPick(e: *Emit, sel: u8, a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32, out: u32) void {
    e.get(switch (sel) {
        0 => a_lo,
        1 => a_hi,
        2 => b_lo,
        else => b_hi,
    });
    e.set(out);
}

fn emitAvxPermilImm(e: *Emit, ins: *const Insn, pc: u64, next: u64, is_pd: bool) void {
    const hi = ins.vex_l;
    const bp = avxRmPair(e, ins, pc, next, hi);
    const imm: u8 = @truncate(ins.imm);
    const m0: [16]u8 = if (is_pd) permilpdMask(imm) else permilpsMask(imm);
    e.get(bp.lo);
    e.get(bp.lo);
    e.op(0xfd);
    e.uleb(0x0d);
    e.ops(&m0);
    e.set(xmmLocal(ins.reg));
    if (hi) {
        const m1: [16]u8 = if (is_pd) permilpdMask((imm >> 2) & 3) else permilpsMask(imm);
        e.get(bp.hi);
        e.get(bp.hi);
        e.op(0xfd);
        e.uleb(0x0d);
        e.ops(&m1);
        e.set(ymmLocal(ins.reg));
    } else zeroV128Local(e, ymmLocal(ins.reg));
}

/// VPERM2I128: cross-lane select of a/b halves, zeroing per imm3/imm7.
fn emitAvxPerm2(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const dst = ins.reg;
    const a_lo = xmmLocal(ins.vvvv);
    const a_hi = ymmLocal(ins.vvvv);
    var b_lo: u32 = xmmLocal(ins.rm);
    var b_hi: u32 = ymmLocal(ins.rm);
    if (ins.mem) {
        avxRmLocals(e, ins, pc, next, true, l_vtmp, l_vtmp2, false);
        b_lo = l_vtmp;
        b_hi = l_vtmp2;
    }
    const imm: u8 = @truncate(ins.imm);
    if (imm & 0x08 != 0) zeroV128Local(e, l_vtmp3) else avxCopyPick(e, imm & 3, a_lo, a_hi, b_lo, b_hi, l_vtmp3);
    if (imm & 0x80 != 0) zeroV128Local(e, l_vtmp4) else avxCopyPick(e, (imm >> 4) & 3, a_lo, a_hi, b_lo, b_hi, l_vtmp4);
    e.get(l_vtmp3);
    e.set(xmmLocal(dst));
    e.get(l_vtmp4);
    e.set(ymmLocal(dst));
}

/// VINSERTF128/VINSERTI128: insert a 128-bit lane from r/m into vvvv.
fn emitAvxInsert(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const dst = ins.reg;
    const a_lo = xmmLocal(ins.vvvv);
    const a_hi = ymmLocal(ins.vvvv);
    var b: u32 = xmmLocal(ins.rm);
    if (ins.mem) {
        avxRmLocals(e, ins, pc, next, false, l_vtmp, l_vtmp2, false);
        b = l_vtmp;
    }
    if (ins.imm & 1 == 0) {
        e.get(b);
        e.set(l_vtmp3);
        e.get(a_hi);
        e.set(l_vtmp4);
    } else {
        e.get(a_lo);
        e.set(l_vtmp3);
        e.get(b);
        e.set(l_vtmp4);
    }
    e.get(l_vtmp3);
    e.set(xmmLocal(dst));
    e.get(l_vtmp4);
    e.set(ymmLocal(dst));
}

/// VEXTRACTF128/VEXTRACTI128: write one 128-bit lane to r/m (upper zeroed
/// for a register destination).
fn emitAvxExtract(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const src = ins.reg;
    const lane: u32 = if (ins.imm & 1 == 0) xmmLocal(src) else ymmLocal(src);
    e.get(lane);
    e.set(l_vtmp3);
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbWriteCheck(e, pc, 16);
        memStore128L(e, l_vtmp3);
    } else {
        e.get(l_vtmp3);
        e.set(xmmLocal(ins.rm));
        zeroV128Local(e, ymmLocal(ins.rm));
    }
}

fn avxSplatBcast(e: *Emit, ins: *const Insn, hi: bool) void {
    const dst = ins.reg;
    e.op(0xfd);
    e.uleb(0x11); // i32x4.splat
    e.set(l_vtmp3);
    e.get(l_vtmp3);
    e.set(xmmLocal(dst));
    if (hi) {
        e.get(l_vtmp3);
        e.set(ymmLocal(dst));
    } else zeroV128Local(e, ymmLocal(dst));
}

/// VBROADCASTSS: broadcast the low 32 bits of r/m to all dword lanes.
fn emitAvxBcast32(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 4);
        memLoad(e, 4);
        e.op(W.i32_wrap);
    } else {
        e.get(xmmLocal(ins.rm));
        e.op(0xfd);
        e.uleb(0x1b); // i32x4.extract_lane
        e.uleb(0);
    }
    avxSplatBcast(e, ins, ins.vex_l);
}

/// VBROADCASTB: broadcast the low byte of r/m to all byte lanes.
fn emitAvxBcast8(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, 1);
        memLoad(e, 1);
        e.op(W.i32_wrap);
    } else {
        e.get(xmmLocal(ins.rm));
        e.op(0xfd);
        e.uleb(0x16); // i8x16.extract_lane_u
        e.uleb(0);
    }
    e.k32(0x01010101);
    e.op(0x6c); // i32.mul
    avxSplatBcast(e, ins, ins.vex_l);
}

fn emitAvxZero(e: *Emit, all: bool) void {
    var i: u4 = 0;
    while (true) {
        if (all) zeroV128Local(e, xmmLocal(i));
        zeroV128Local(e, ymmLocal(i));
        if (i == 15) break;
        i += 1;
    }
    const bases = [_]u64{ @offsetOf(Regs, "zmm_hi256"), @offsetOf(Regs, "zmm_hi384") };
    for (bases) |base| {
        i = 0;
        while (true) {
            e.get(l_x);
            e.k64(base + @as(u64, i) * 16);
            e.op(W.i64_add);
            e.op(0xfd);
            e.uleb(0x0c);
            e.ops(&zero16);
            e.op(0xfd);
            e.uleb(0x0b);
            e.uleb(0);
            e.uleb(0);
            if (i == 15) break;
            i += 1;
        }
    }
}

fn avxTempReg(reg: u4, vvvv: u4) u4 {
    var t: u4 = 0;
    while (t == reg or t == vvvv) : (t += 1) {}
    return t;
}

const AvxPair = struct { lo: u32, hi: u32 };

/// Locate the r/m operand's two 128-bit halves: guest locals for a
/// register operand, scratch locals for memory (loaded via the TLB path).
fn avxRmPair(e: *Emit, ins: *const Insn, pc: u64, next: u64, hi: bool) AvxPair {
    if (!ins.mem) return .{ .lo = xmmLocal(ins.rm), .hi = ymmLocal(ins.rm) };
    avxRmLocals(e, ins, pc, next, hi, l_vtmp, l_vtmp2, false);
    return .{ .lo = l_vtmp, .hi = l_vtmp2 };
}

const AvxVia = struct {
    /// Copy VEX.vvvv into the destination before each lane's two-operand
    /// SSE emit (the destructive + m form).
    copy_src1: bool = true,
    /// The instruction writes VEX.reg (VPTEST does not).
    writes: bool = true,
    /// Byte displacement from the low lane's r/m to the high lane's.
    mem_step: i64 = 16,
};

/// Reuse the 128-bit SSE emitter for a lane-wise VEX instruction: the low
/// lane runs with lane_hi=false, the high lane with lane_hi=true, and a
/// memory r/m advances by one 128-bit lane. SSE's destructive operand form
/// gets a copy of VEX.vvvv first.
fn emitAvxViaSse(e: *Emit, ins: *const Insn, pc: u64, next: u64, sse: decode.Sse, cfg: AvxVia) void {
    const hi = ins.vex_l;
    var s = ins.*;
    s.op = .sse;
    s.sse = sse;
    s.vex_l = false;
    // dst == r/m: the destructive SSE form needs the original r/m, so park
    // it in a spare guest register and present that as the second operand.
    const alias = cfg.copy_src1 and !ins.mem and ins.reg == ins.rm;
    const tmp = avxTempReg(ins.reg, ins.vvvv);
    lane_hi = false;
    if (alias) {
        e.get(xmmLocal(tmp));
        e.set(l_vtmp3);
        e.get(xmmLocal(ins.rm));
        e.set(xmmLocal(tmp));
        s.rm = tmp;
    }
    if (cfg.copy_src1) {
        e.get(xmmLocal(ins.vvvv));
        e.set(xmmLocal(ins.reg));
    }
    s.mem = ins.mem;
    s.disp = ins.disp;
    emitSse(e, &s, pc, next);
    if (alias) {
        e.get(l_vtmp3);
        e.set(xmmLocal(tmp));
    }
    if (hi) {
        lane_hi = true;
        if (alias) {
            e.get(xmmLocal(tmp));
            e.set(l_vtmp4);
            e.get(xmmLocal(ins.rm));
            e.set(xmmLocal(tmp));
            s.rm = tmp;
        }
        if (cfg.copy_src1) {
            e.get(xmmLocal(ins.vvvv));
            e.set(xmmLocal(ins.reg));
        }
        s.mem = ins.mem;
        s.disp = ins.disp + cfg.mem_step;
        emitSse(e, &s, pc, next);
        if (alias) {
            e.get(l_vtmp4);
            e.set(xmmLocal(tmp));
        }
        lane_hi = false;
    } else if (cfg.writes) {
        zeroV128Local(e, ymmLocal(ins.reg));
    }
}

fn emitAvxBinSse(e: *Emit, ins: *const Insn, pc: u64, next: u64, sse: decode.Sse) void {
    emitAvxViaSse(e, ins, pc, next, sse, .{});
}

fn emitAvxUnSse(e: *Emit, ins: *const Insn, pc: u64, next: u64, sse: decode.Sse) void {
    emitAvxViaSse(e, ins, pc, next, sse, .{ .copy_src1 = false });
}

fn emitAvx(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const sub: decode.Avx = @enumFromInt(ins.aux);
    const hi = ins.vex_l;
    const dst = ins.reg;
    const aligned = sub == .vmovaps_load or sub == .vmovaps_store or
        sub == .vmovapd_load or sub == .vmovapd_store or
        sub == .vmovdqa_load or sub == .vmovdqa_store;
    switch (sub) {
        .vzeroupper => emitAvxZero(e, false),
        .vzeroall => emitAvxZero(e, true),
        .vmovups_load, .vmovupd_load, .vmovdqu_load, .vmovaps_load, .vmovapd_load, .vmovdqa_load => {
            avxRmLocals(e, ins, pc, next, hi, l_vtmp3, l_vtmp4, aligned);
            e.get(l_vtmp3);
            e.set(xmmLocal(dst));
            if (hi) {
                e.get(l_vtmp4);
                e.set(ymmLocal(dst));
            } else zeroV128Local(e, ymmLocal(dst));
        },
        .vmovups_store, .vmovupd_store, .vmovdqu_store, .vmovaps_store, .vmovapd_store, .vmovdqa_store => {
            avxStoreRm(e, ins, pc, next, hi, xmmLocal(dst), ymmLocal(dst), aligned);
        },
        .vpaddb => emitAvxLaneBin(e, ins, pc, next, 0x6e),
        .vpaddw => emitAvxLaneBin(e, ins, pc, next, 0x8e),
        .vpaddd => emitAvxLaneBin(e, ins, pc, next, 0xae),
        .vpaddq => emitAvxLaneBin(e, ins, pc, next, 0xce),
        .vpsubb => emitAvxLaneBin(e, ins, pc, next, 0x71),
        .vpsubw => emitAvxLaneBin(e, ins, pc, next, 0x91),
        .vpsubd => emitAvxLaneBin(e, ins, pc, next, 0xb1),
        .vpsubq => emitAvxLaneBin(e, ins, pc, next, 0xd1),
        .vpshufb => emitAvxPshufb(e, ins, pc, next),
        .vpshufd => emitAvxShuf(e, ins, pc, next, pshufdMask(@truncate(ins.imm))),
        .vperm2i128 => emitAvxPerm2(e, ins, pc, next),
        .vinsertf128, .vinserti128 => emitAvxInsert(e, ins, pc, next),
        .vextractf128, .vextracti128 => emitAvxExtract(e, ins, pc, next),
        .vbroadcastss => emitAvxBcast32(e, ins, pc, next),
        .vpbroadcastb => emitAvxBcast8(e, ins, pc, next),
        .vpsllw => emitAvxShift(e, ins, pc, next, 16, 0x8b, 0, false),
        .vpsrlw => emitAvxShift(e, ins, pc, next, 16, 0x8d, 0, false),
        .vpsraw => emitAvxShift(e, ins, pc, next, 16, 0, 0x8c, true),
        .vpslld => emitAvxShift(e, ins, pc, next, 32, 0xab, 0, false),
        .vpsrld => emitAvxShift(e, ins, pc, next, 32, 0xad, 0, false),
        .vpsrad => emitAvxShift(e, ins, pc, next, 32, 0, 0xac, true),
        .vpsllq => emitAvxShift(e, ins, pc, next, 64, 0xcb, 0, false),
        .vpsrlq => emitAvxShift(e, ins, pc, next, 64, 0xcd, 0, false),
        .vpslldq => emitAvxByteShift(e, ins, pc, next, true),
        .vpsrldq => emitAvxByteShift(e, ins, pc, next, false),
        .vpbroadcastw => avxSplatRm(e, ins, pc, next, 2, 0x10, ins.vex_l),
        .vpbroadcastd => avxSplatRm(e, ins, pc, next, 4, 0x11, ins.vex_l),
        .vpbroadcastq => avxSplatRm(e, ins, pc, next, 8, 0x12, ins.vex_l),
        .vbroadcastsd => avxSplatRm(e, ins, pc, next, 8, 0x12, true),
        .vbroadcastf128, .vbroadcasti128 => avxBcast128(e, ins, pc, next),
        .vblendps, .vpblendd => emitAvxBlendImm(e, ins, pc, next, 0),
        .vblendpd => emitAvxBlendImm(e, ins, pc, next, 1),
        .vpblendvb => emitAvxBlendVar(e, ins, pc, next, 0),
        .vblendvps => emitAvxBlendVar(e, ins, pc, next, 1),
        .vblendvpd => emitAvxBlendVar(e, ins, pc, next, 2),
        .vshufpd => emitAvxShufpd(e, ins, pc, next),
        .vpermilps => if (ins.form == 1) emitAvxPermilImm(e, ins, pc, next, false) else emitAvxPermilVar(e, ins, pc, next, false),
        .vpermilpd => if (ins.form == 1) emitAvxPermilImm(e, ins, pc, next, true) else emitAvxPermilVar(e, ins, pc, next, true),
        .vpermq, .vpermpd => emitAvxPermQ(e, ins, pc, next),
        .vperm2f128 => emitAvxPerm2(e, ins, pc, next),
        .vmovntps, .vmovntpd => avxStoreRm(e, ins, pc, next, ins.vex_l, xmmLocal(ins.reg), ymmLocal(ins.reg), false),
        .vmovntdq => avxStoreRm(e, ins, pc, next, ins.vex_l, xmmLocal(ins.reg), ymmLocal(ins.reg), true),
        .vmovntdqa => blk: {
            avxRmLocals(e, ins, pc, next, ins.vex_l, l_vtmp3, l_vtmp4, true);
            e.get(l_vtmp3);
            e.set(xmmLocal(ins.reg));
            if (ins.vex_l) {
                e.get(l_vtmp4);
                e.set(ymmLocal(ins.reg));
            } else zeroV128Local(e, ymmLocal(ins.reg));
            break :blk;
        },
        .vptest => emitAvxPtest(e, ins, pc, next),
        .vpmovmskb => emitAvxPmovmskb(e, ins),
        .vpmovsxbw => emitAvxPmov(e, ins, pc, next, 8, &[_]u32{0x87}),
        .vpmovsxbd => emitAvxPmov(e, ins, pc, next, 4, &[_]u32{ 0x87, 0xa7 }),
        .vpmovsxbq => emitAvxPmov(e, ins, pc, next, 2, &[_]u32{ 0x87, 0xa7, 0xc7 }),
        .vpmovsxwd => emitAvxPmov(e, ins, pc, next, 8, &[_]u32{0xa7}),
        .vpmovsxwq => emitAvxPmov(e, ins, pc, next, 4, &[_]u32{ 0xa7, 0xc7 }),
        .vpmovsxdq => emitAvxPmov(e, ins, pc, next, 8, &[_]u32{0xc7}),
        .vpmovzxbw => emitAvxPmov(e, ins, pc, next, 8, &[_]u32{0x89}),
        .vpmovzxbd => emitAvxPmov(e, ins, pc, next, 4, &[_]u32{ 0x89, 0xa9 }),
        .vpmovzxbq => emitAvxPmov(e, ins, pc, next, 2, &[_]u32{ 0x89, 0xa9, 0xc9 }),
        .vpmovzxwd => emitAvxPmov(e, ins, pc, next, 8, &[_]u32{0xa9}),
        .vpmovzxwq => emitAvxPmov(e, ins, pc, next, 4, &[_]u32{ 0xa9, 0xc9 }),
        .vpmovzxdq => emitAvxPmov(e, ins, pc, next, 8, &[_]u32{0xc9}),
        .vmaskmovps_load, .vpmaskmovd_load => avxMaskedLoad(e, ins, pc, next, 4),
        .vmaskmovpd_load, .vpmaskmovq_load => avxMaskedLoad(e, ins, pc, next, 8),
        .vmaskmovps_store, .vpmaskmovd_store => avxMaskedStore(e, ins, pc, next, 4),
        .vmaskmovpd_store, .vpmaskmovq_store => avxMaskedStore(e, ins, pc, next, 8),
        .vmaskmovdqu => avxMaskmovdqu(e, ins, pc, next),
        .evex_int => emitEvexInt(e, ins, pc, next),
        .evex_fp => emitEvexFpLog(e, ins, pc, next),
        .evex_cmpk => emitEvexCmp(e, ins, pc, next),
        .evex_mov_load => emitEvexMove(e, ins, pc, next, true),
        .evex_mov_store => emitEvexMove(e, ins, pc, next, false),
        .vpermd, .vpermps => emitAvxPermD(e, ins, pc, next),
        .vpmulhw => emitAvxMulH(e, ins, pc, next, 0),
        .vpmulhuw => emitAvxMulH(e, ins, pc, next, 1),
        .vpmulhrsw => emitAvxMulH(e, ins, pc, next, 2),
        .vpsadbw => emitAvxSad(e, ins, pc, next),
        // Lane-wise forms shared with the SSE emitter. The low/high halves
        // use the XMM/YMM locals; memory advances by 16 bytes per lane.
        .vpand => emitAvxBinSse(e, ins, pc, next, .pand),
        .vpor => emitAvxBinSse(e, ins, pc, next, .por),
        .vpxor => emitAvxBinSse(e, ins, pc, next, .pxor),
        .vpandn => emitAvxLaneBinSwap(e, ins, pc, next, 0x4f),
        .vandps => emitAvxBinSse(e, ins, pc, next, .andps),
        .vandnps => emitAvxLaneBinSwap(e, ins, pc, next, 0x4f),
        .vorps => emitAvxBinSse(e, ins, pc, next, .orps),
        .vxorps => emitAvxBinSse(e, ins, pc, next, .xorps),
        .vpaddsb => emitAvxBinSse(e, ins, pc, next, .paddsb),
        .vpaddsw => emitAvxBinSse(e, ins, pc, next, .paddsw),
        .vpaddusb => emitAvxBinSse(e, ins, pc, next, .paddusb),
        .vpaddusw => emitAvxBinSse(e, ins, pc, next, .paddusw),
        .vpsubsb => emitAvxBinSse(e, ins, pc, next, .psubsb),
        .vpsubsw => emitAvxBinSse(e, ins, pc, next, .psubsw),
        .vpsubusb => emitAvxBinSse(e, ins, pc, next, .psubusb),
        .vpsubusw => emitAvxBinSse(e, ins, pc, next, .psubusw),
        .vpcmpeqb => emitAvxBinSse(e, ins, pc, next, .pcmpeqb),
        .vpcmpeqw => emitAvxBinSse(e, ins, pc, next, .pcmpeqw),
        .vpcmpeqd => emitAvxBinSse(e, ins, pc, next, .pcmpeqd),
        .vpcmpeqq => emitAvxBinSse(e, ins, pc, next, .pcmpeqq),
        .vpcmpgtb => emitAvxBinSse(e, ins, pc, next, .pcmpgtb),
        .vpcmpgtw => emitAvxBinSse(e, ins, pc, next, .pcmpgtw),
        .vpcmpgtd => emitAvxBinSse(e, ins, pc, next, .pcmpgtd),
        .vpcmpgtq => emitAvxBinSse(e, ins, pc, next, .pcmpgtq),
        .vpminub => emitAvxBinSse(e, ins, pc, next, .pminub),
        .vpminsb => emitAvxBinSse(e, ins, pc, next, .pminsb),
        .vpminsw => emitAvxBinSse(e, ins, pc, next, .pminsw),
        .vpminuw => emitAvxBinSse(e, ins, pc, next, .pminuw),
        .vpminsd => emitAvxBinSse(e, ins, pc, next, .pminsd),
        .vpminud => emitAvxBinSse(e, ins, pc, next, .pminud),
        .vpmaxub => emitAvxBinSse(e, ins, pc, next, .pmaxub),
        .vpmaxsb => emitAvxBinSse(e, ins, pc, next, .pmaxsb),
        .vpmaxsw => emitAvxBinSse(e, ins, pc, next, .pmaxsw),
        .vpmaxuw => emitAvxBinSse(e, ins, pc, next, .pmaxuw),
        .vpmaxsd => emitAvxBinSse(e, ins, pc, next, .pmaxsd),
        .vpmaxud => emitAvxBinSse(e, ins, pc, next, .pmaxud),
        .vpavgb => emitAvxBinSse(e, ins, pc, next, .pavgb),
        .vpavgw => emitAvxBinSse(e, ins, pc, next, .pavgw),
        .vpmullw => emitAvxBinSse(e, ins, pc, next, .pmullw),
        .vpmulld => emitAvxBinSse(e, ins, pc, next, .pmulld),
        .vpmuludq => emitAvxBinSse(e, ins, pc, next, .pmuludq),
        .vpmuldq => emitAvxBinSse(e, ins, pc, next, .pmuldq),
        .vpmaddwd => emitAvxBinSse(e, ins, pc, next, .pmaddwd),
        .vpmaddubsw => emitAvxBinSse(e, ins, pc, next, .pmaddubsw),
        .vpabsb => emitAvxUnSse(e, ins, pc, next, .pabsb),
        .vpabsw => emitAvxUnSse(e, ins, pc, next, .pabsw),
        .vpabsd => emitAvxUnSse(e, ins, pc, next, .pabsd),
        .vpacksswb => emitAvxBinSse(e, ins, pc, next, .packsswb),
        .vpackuswb => emitAvxBinSse(e, ins, pc, next, .packuswb),
        .vpackssdw => emitAvxBinSse(e, ins, pc, next, .packssdw),
        .vpackusdw => emitAvxBinSse(e, ins, pc, next, .packusdw),
        .vpunpcklbw => emitAvxBinSse(e, ins, pc, next, .punpcklbw),
        .vpunpckhbw => emitAvxBinSse(e, ins, pc, next, .punpckhbw),
        .vpunpcklwd => emitAvxBinSse(e, ins, pc, next, .punpcklwd),
        .vpunpckhwd => emitAvxBinSse(e, ins, pc, next, .punpckhwd),
        .vpunpckldq => emitAvxBinSse(e, ins, pc, next, .punpckldq),
        .vpunpckhdq => emitAvxBinSse(e, ins, pc, next, .punpckhdq),
        .vpunpcklqdq => emitAvxBinSse(e, ins, pc, next, .punpcklqdq),
        .vpunpckhqdq => emitAvxBinSse(e, ins, pc, next, .punpckhqdq),
        .vpshufhw => emitAvxUnSse(e, ins, pc, next, .pshufhw),
        .vpshuflw => emitAvxUnSse(e, ins, pc, next, .pshuflw),
        .vpalignr => emitAvxPalignr(e, ins, pc, next),
        .vpblendw => emitAvxBinSse(e, ins, pc, next, .pblendw),
        .vphaddw => emitAvxBinSse(e, ins, pc, next, .phaddw),
        .vphaddd => emitAvxBinSse(e, ins, pc, next, .phaddd),
        .vphaddsw => emitAvxBinSse(e, ins, pc, next, .phaddsw),
        .vphsubw => emitAvxBinSse(e, ins, pc, next, .phsubw),
        .vphsubd => emitAvxBinSse(e, ins, pc, next, .phsubd),
        .vphsubsw => emitAvxBinSse(e, ins, pc, next, .phsubsw),
        .vpsignb => emitAvxBinSse(e, ins, pc, next, .psignb),
        .vpsignw => emitAvxBinSse(e, ins, pc, next, .psignw),
        .vpsignd => emitAvxBinSse(e, ins, pc, next, .psignd),
        .vaddps => emitAvxBinSse(e, ins, pc, next, .addps),
        .vsubps => emitAvxBinSse(e, ins, pc, next, .subps),
        .vmulps => emitAvxBinSse(e, ins, pc, next, .mulps),
        .vdivps => emitAvxBinSse(e, ins, pc, next, .divps),
        .vshufps => emitAvxBinSse(e, ins, pc, next, .shufps),
        else => unreachable,
    }
}

fn emitSse(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const dst = ins.reg;
    const src = ins.rm;
    const aligned = ins.sse == .movaps or ins.sse == .movapd or ins.sse == .movdqa;
    switch (ins.sse) {
        .movups, .movupd, .movdqu, .lddqu, .movaps, .movapd, .movdqa => {
            if (ins.aux == 1) {
                // store: value = XMM[reg], destination = rm (memory or XMM)
                if (ins.mem) {
                    emitEa(e, ins, next, true);
                    e.set(l_va);
                    if (aligned) sseAlignCheck(e, pc, true);
                    tlbWriteCheck(e, pc, 16);
                    memStore128(e, dst);
                } else {
                    e.get(xmmLocal(dst));
                    e.set(xmmLocal(src));
                }
            } else {
                // load: destination = XMM[reg], source = rm (memory or XMM)
                if (ins.mem) {
                    emitEa(e, ins, next, true);
                    e.set(l_va);
                    if (aligned) sseAlignCheck(e, pc, false);
                    tlbRead(e, pc, 16);
                    memLoad128(e);
                    e.set(xmmLocal(dst));
                } else {
                    e.get(xmmLocal(src));
                    e.set(xmmLocal(dst));
                }
            }
        },
        .movss, .movsd => emitSseMovScalar(e, ins, pc, next),
        .pxor => emitSseBinary(e, ins, pc, next, 0x51),
        .pand => emitSseBinary(e, ins, pc, next, 0x4e),
        .por => emitSseBinary(e, ins, pc, next, 0x50),
        .paddb => emitSseBinary(e, ins, pc, next, 0x6e),
        .paddw => emitSseBinary(e, ins, pc, next, 0x8e),
        .paddd => emitSseBinary(e, ins, pc, next, 0xae),
        .paddq => emitSseBinary(e, ins, pc, next, 0xce),
        .psubb => emitSseBinary(e, ins, pc, next, 0x71),
        .psubw => emitSseBinary(e, ins, pc, next, 0x91),
        .psubd => emitSseBinary(e, ins, pc, next, 0xb1),
        .psubq => emitSseBinary(e, ins, pc, next, 0xd1),
        .pcmpeqb => emitSseBinary(e, ins, pc, next, 0x23),
        .pcmpeqw => emitSseBinary(e, ins, pc, next, 0x2d),
        .pcmpeqd => emitSseBinary(e, ins, pc, next, 0x37),
        .pcmpgtb => emitSseBinary(e, ins, pc, next, 0x27),
        .pcmpgtw => emitSseBinary(e, ins, pc, next, 0x31),
        .pcmpgtd => emitSseBinary(e, ins, pc, next, 0x3b),
        .punpcklbw,
        .punpcklwd,
        .punpckldq,
        .punpcklqdq,
        .punpckhbw,
        .punpckhwd,
        .punpckhdq,
        .punpckhqdq,
        => emitSseShuffle(e, ins, pc, next, unpackMask(ins.sse)),
        .pshufd => emitSseShuffleSelf(e, ins, pc, next, pshufdMask(@truncate(ins.imm))),
        .pshuflw => emitSseShuffleSelf(e, ins, pc, next, pshuflwMask(@truncate(ins.imm))),
        .pshufhw => emitSseShuffleSelf(e, ins, pc, next, pshufhwMask(@truncate(ins.imm))),
        .psllw => if (ins.aux == 2) emitSseShiftImm(e, ins, 16, 0x8b, 0, false) else emitSseShiftReg(e, ins, pc, next, 16, 0x8b, 0, false),
        .psrlw => if (ins.aux == 2) emitSseShiftImm(e, ins, 16, 0x8d, 0, false) else emitSseShiftReg(e, ins, pc, next, 16, 0x8d, 0, false),
        .psraw => if (ins.aux == 2) emitSseShiftImm(e, ins, 16, 0, 0x8c, true) else emitSseShiftReg(e, ins, pc, next, 16, 0, 0x8c, true),
        .pslld => if (ins.aux == 2) emitSseShiftImm(e, ins, 32, 0xab, 0, false) else emitSseShiftReg(e, ins, pc, next, 32, 0xab, 0, false),
        .psrld => if (ins.aux == 2) emitSseShiftImm(e, ins, 32, 0xad, 0, false) else emitSseShiftReg(e, ins, pc, next, 32, 0xad, 0, false),
        .psrad => if (ins.aux == 2) emitSseShiftImm(e, ins, 32, 0, 0xac, true) else emitSseShiftReg(e, ins, pc, next, 32, 0, 0xac, true),
        .psllq => if (ins.aux == 2) emitSseShiftImm(e, ins, 64, 0xcb, 0, false) else emitSseShiftReg(e, ins, pc, next, 64, 0xcb, 0, false),
        .psrlq => if (ins.aux == 2) emitSseShiftImm(e, ins, 64, 0xcd, 0, false) else emitSseShiftReg(e, ins, pc, next, 64, 0xcd, 0, false),
        .pshufb => emitSsePshufb(e, ins, pc, next),
        .pmuludq => emitSsePmuludq(e, ins, pc, next),
        .pminub => emitSseBinary(e, ins, pc, next, 0x77),
        .pmaxub => emitSseBinary(e, ins, pc, next, 0x79),
        .pminsw => emitSseBinary(e, ins, pc, next, 0x96),
        .pmaxsw => emitSseBinary(e, ins, pc, next, 0x98),
        .pminsb => emitSseBinary(e, ins, pc, next, 0x76),
        .pminsd => emitSseBinary(e, ins, pc, next, 0xb6),
        .pminuw => emitSseBinary(e, ins, pc, next, 0x97),
        .pminud => emitSseBinary(e, ins, pc, next, 0xb7),
        .pmaxsb => emitSseBinary(e, ins, pc, next, 0x78),
        .pmaxsd => emitSseBinary(e, ins, pc, next, 0xb8),
        .pmaxuw => emitSseBinary(e, ins, pc, next, 0x99),
        .pmaxud => emitSseBinary(e, ins, pc, next, 0xb9),
        .pavgb => emitSseBinary(e, ins, pc, next, 0x7b),
        .pavgw => emitSseBinary(e, ins, pc, next, 0x9b),
        .paddsb => emitSseBinary(e, ins, pc, next, 0x6f),
        .paddusb => emitSseBinary(e, ins, pc, next, 0x70),
        .paddsw => emitSseBinary(e, ins, pc, next, 0x8f),
        .paddusw => emitSseBinary(e, ins, pc, next, 0x90),
        .psubsb => emitSseBinary(e, ins, pc, next, 0x72),
        .psubusb => emitSseBinary(e, ins, pc, next, 0x73),
        .psubsw => emitSseBinary(e, ins, pc, next, 0x92),
        .psubusw => emitSseBinary(e, ins, pc, next, 0x93),
        .pmullw => emitSseBinary(e, ins, pc, next, 0x95),
        .pmaddwd => emitSseBinary(e, ins, pc, next, 0xba),
        .packsswb => emitSseBinary(e, ins, pc, next, 0x65),
        .packuswb => emitSsePackUsWb(e, ins, pc, next),
        .packssdw => emitSseBinary(e, ins, pc, next, 0x85),
        .packusdw => emitSsePackUsDw(e, ins, pc, next),
        .addps => emitSseBinary(e, ins, pc, next, 0xe4),
        .subps => emitSseBinary(e, ins, pc, next, 0xe5),
        .mulps => emitSseBinary(e, ins, pc, next, 0xe6),
        .divps => emitSseBinary(e, ins, pc, next, 0xe7),
        .minps => emitSseMinMax(e, ins, pc, next, 0xea),
        .maxps => emitSseMinMax(e, ins, pc, next, 0xeb),
        .sqrtps => emitSseSqrt(e, ins, pc, next),
        .shufps => emitSseShuffle(e, ins, pc, next, shufpsMask(@truncate(ins.imm))),
        .pabsb => emitSseUnary(e, ins, pc, next, 0x60),
        .pabsw => emitSseUnary(e, ins, pc, next, 0x80),
        .pabsd => emitSseUnary(e, ins, pc, next, 0xa0),
        .pmovsxbw => emitSsePmov(e, ins, pc, next, &[_]u32{0x87}),
        .pmovsxbd => emitSsePmov(e, ins, pc, next, &[_]u32{ 0x87, 0xa7 }),
        .pmovsxbq => emitSsePmov(e, ins, pc, next, &[_]u32{ 0x87, 0xa7, 0xc7 }),
        .pmovsxwd => emitSsePmov(e, ins, pc, next, &[_]u32{0xa7}),
        .pmovsxwq => emitSsePmov(e, ins, pc, next, &[_]u32{ 0xa7, 0xc7 }),
        .pmovsxdq => emitSsePmov(e, ins, pc, next, &[_]u32{0xc7}),
        .pmovzxbw => emitSsePmov(e, ins, pc, next, &[_]u32{0x89}),
        .pmovzxbd => emitSsePmov(e, ins, pc, next, &[_]u32{ 0x89, 0xa9 }),
        .pmovzxbq => emitSsePmov(e, ins, pc, next, &[_]u32{ 0x89, 0xa9, 0xc9 }),
        .pmovzxwd => emitSsePmov(e, ins, pc, next, &[_]u32{0xa9}),
        .pmovzxwq => emitSsePmov(e, ins, pc, next, &[_]u32{ 0xa9, 0xc9 }),
        .pmovzxdq => emitSsePmov(e, ins, pc, next, &[_]u32{0xc9}),
        .phaddw => emitSsePh(e, ins, pc, next, &ph16_even, &ph16_odd, 0x8e),
        .phaddsw => emitSsePh(e, ins, pc, next, &ph16_even, &ph16_odd, 0x8f),
        .phsubw => emitSsePh(e, ins, pc, next, &ph16_even, &ph16_odd, 0x91),
        .phsubsw => emitSsePh(e, ins, pc, next, &ph16_even, &ph16_odd, 0x92),
        .phaddd => emitSsePh(e, ins, pc, next, &ph32_even, &ph32_odd, 0xae),
        .phsubd => emitSsePh(e, ins, pc, next, &ph32_even, &ph32_odd, 0xb1),
        .pmaddubsw => emitSsePmaddubsw(e, ins, pc, next),
        .psignb => emitSsePsign(e, ins, pc, next, 0x61, 0x25, 0x27),
        .psignw => emitSsePsign(e, ins, pc, next, 0x81, 0x2f, 0x31),
        .psignd => emitSsePsign(e, ins, pc, next, 0xa1, 0x39, 0x3b),
        .palignr => emitSsePalignr(e, ins, pc, next),
        .pblendvb => emitSsePblendvb(e, ins, pc, next),
        .pblendw => emitSsePblendw(e, ins, pc, next),
        .pmulld => emitSseBinary(e, ins, pc, next, 0xb5),
        .pmuldq => emitSsePmuldq(e, ins, pc, next),
        .pcmpeqq => emitSseBinary(e, ins, pc, next, 0xd6),
        .pcmpgtq => emitSseBinary(e, ins, pc, next, 0xd9),
        .ptest => emitSsePtest(e, ins, pc, next),
        .roundss => emitSseRoundSs(e, ins, pc, next),
        .addss => emitSseScalarBin(e, ins, pc, next, NF.add),
        .subss => emitSseScalarBin(e, ins, pc, next, NF.sub),
        .mulss => emitSseScalarBin(e, ins, pc, next, NF.mul),
        .divss => emitSseScalarBin(e, ins, pc, next, NF.div),
        .minss => emitSseScalarBin(e, ins, pc, next, NF.min),
        .maxss => emitSseScalarBin(e, ins, pc, next, NF.max),
        .sqrtss => emitSseScalarSqrt(e, ins, pc, next),
        .cvtsi2ss => emitSseCvtSi2ss(e, ins, pc, next),
        .cvttss2si, .cvtss2si => emitSseCvtSs2si(e, ins, pc, next),
        .cvtss2sd => emitSseCvtSs2sd(e, ins, pc, next),
        .cvtsd2ss => emitSseCvtSd2ss(e, ins, pc, next),
        .andps => emitSseBinary(e, ins, pc, next, 0x4e),
        .andnps => emitSseAndn(e, ins, pc, next),
        .orps => emitSseBinary(e, ins, pc, next, 0x50),
        .xorps => emitSseBinary(e, ins, pc, next, 0x51),
        else => unreachable,
    }
}

fn emitAlu(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const sz = ins.opsz;
    const m = sizeMask(sz);
    const rex = ins.pfx.rex != 0;
    const logic = ins.op == .and_ or ins.op == .or_ or ins.op == .xor_;
    var reg_dst: u4 = 0;
    var mem_dst = false;

    if (ins.form == 0x11) {
        // accumulator op imm
        getReg(e, 0, sz, rex);
        e.set(l_a);
        e.k64(ins.imm & m);
        e.set(l_b);
        reg_dst = 0;
    } else if (ins.form == 2 or ins.form == 3) {
        // reg op r/m
        getReg(e, ins.reg, sz, rex);
        e.set(l_a);
        if (ins.mem) {
            emitEa(e, ins, next, true);
            e.set(l_va);
            tlbRead(e, pc, sz);
            memLoad(e, sz);
        } else getReg(e, ins.rm, sz, rex);
        e.set(l_b);
        reg_dst = ins.reg;
    } else {
        // r/m is the destination:
        //   0,1   r/m op reg
        //   0x10  r/m op imm
        mem_dst = ins.mem;
        if (mem_dst) {
            emitEa(e, ins, next, true);
            e.set(l_va);
            tlbRead(e, pc, sz);
            memLoad(e, sz);
            e.set(l_a);
            if (ins.form == 0 or ins.form == 1) {
                getReg(e, ins.reg, sz, rex);
            } else {
                e.k64(ins.imm & m);
            }
            e.set(l_b);
            // Probe the store before any architectural change.
            if (ins.op != .cmp) tlbWriteCheck(e, pc, sz);
        } else {
            getReg(e, ins.rm, sz, rex);
            e.set(l_a);
            if (ins.form == 0 or ins.form == 1) {
                getReg(e, ins.reg, sz, rex);
            } else {
                e.k64(ins.imm & m);
            }
            e.set(l_b);
            reg_dst = ins.rm;
        }
    }

    if (logic) {
        e.get(l_a);
        e.get(l_b);
        e.op(switch (ins.op) {
            .and_ => W.i64_and,
            .or_ => W.i64_or,
            else => W.i64_xor,
        });
        e.k64(m);
        e.op(W.i64_and);
        e.set(l_res);
        if (ins.mem) {
            emitFlagsLogic(e, sz);
        } else {
            e.pending = .logic;
            e.pending_sz = sz;
        }
    } else if (ins.op == .adc or ins.op == .sbb) {
        e.get(l_a);
        e.get(l_b);
        e.op(if (ins.op == .adc) W.i64_add else W.i64_sub);
        e.tee(l_t1);
        e.k64(m);
        e.op(W.i64_and);
        e.set(l_res);
        emitFlagsCarry(e, sz, ins.op == .adc);
    } else {
        e.get(l_a);
        e.get(l_b);
        e.op(if (ins.op == .add) W.i64_add else W.i64_sub);
        e.tee(l_t1);
        e.k64(m);
        e.op(W.i64_and);
        e.set(l_res);
        if (ins.mem) {
            emitFlags(e, sz, ins.op == .add);
        } else {
            e.pending = if (ins.op == .add) .add else .sub;
            e.pending_sz = sz;
        }
    }
    if (ins.op == .cmp) {
        return;
    }
    if (mem_dst) {
        e.get(l_res);
        e.set(l_val);
        memStore(e, sz);
    } else {
        e.get(l_res);
        setReg(e, reg_dst, sz, rex);
    }
}

fn emitTest(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const sz = ins.opsz;
    const m = sizeMask(sz);
    const rex = ins.pfx.rex != 0;
    if (ins.form == 0xa8) {
        getReg(e, 0, sz, rex);
        e.set(l_a);
        e.k64(ins.imm & m);
        e.set(l_b);
    } else {
        readRm(e, ins, pc, next, sz);
        e.set(l_a);
        if (ins.form == 0x84) {
            getReg(e, ins.reg, sz, rex);
        } else {
            e.k64(ins.imm & m);
        }
        e.set(l_b);
    }
    e.get(l_a);
    e.get(l_b);
    e.op(W.i64_and);
    e.k64(m);
    e.op(W.i64_and);
    e.set(l_res);
    if (ins.mem) {
        emitFlagsLogic(e, sz);
    } else {
        e.pending = .logic;
        e.pending_sz = sz;
    }
}

fn emitIncDec(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const sz = ins.opsz;
    const m = sizeMask(sz);
    const rex = ins.pfx.rex != 0;
    const dec = ins.op == .dec;
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, sz);
        memLoad(e, sz);
        e.set(l_a);
        tlbWriteCheck(e, pc, sz);
    } else {
        getReg(e, ins.rm, sz, rex);
        e.set(l_a);
    }
    e.get(l_a);
    e.k64(1);
    e.op(if (dec) W.i64_sub else W.i64_add);
    e.k64(m);
    e.op(W.i64_and);
    e.set(l_res);
    emitFlagsIncDec(e, sz, dec);
    if (ins.mem) {
        e.get(l_res);
        e.set(l_val);
        memStore(e, sz);
    } else {
        e.get(l_res);
        setReg(e, ins.rm, sz, rex);
    }
}

fn emitNotNeg(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const sz = ins.opsz;
    const m = sizeMask(sz);
    const rex = ins.pfx.rex != 0;
    if (ins.op == .not) {
        // NOT writes no flags and must not clobber l_a/l_res: they hold a
        // deferred flag op's operands across this instruction.
        if (ins.mem) {
            emitEa(e, ins, next, true);
            e.set(l_va);
            tlbRead(e, pc, sz);
            memLoad(e, sz);
            e.set(l_val);
            tlbWriteCheck(e, pc, sz);
            e.get(l_val);
            e.k64(m);
            e.op(W.i64_xor);
            e.set(l_val);
            memStore(e, sz);
        } else {
            getReg(e, ins.rm, sz, rex);
            e.k64(m);
            e.op(W.i64_xor);
            setReg(e, ins.rm, sz, rex);
        }
        return;
    }
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, sz);
        memLoad(e, sz);
        e.set(l_a);
        tlbWriteCheck(e, pc, sz);
    } else {
        getReg(e, ins.rm, sz, rex);
        e.set(l_a);
    }
    e.k64(0);
    e.set(l_b);
    e.get(l_b);
    e.get(l_a);
    e.op(W.i64_sub);
    e.k64(m);
    e.op(W.i64_and);
    e.set(l_res);
    emitFlags(e, sz, false);
    if (ins.mem) {
        e.get(l_res);
        e.set(l_val);
        memStore(e, sz);
    } else {
        e.get(l_res);
        setReg(e, ins.rm, sz, rex);
    }
}

/// IMUL two/three-operand: dest = src * (imm), with CF/OF set when the
/// signed product does not fit the operand size. Other flags are
/// unchanged (exec.zig's imulTwo/imulThree set only CF|OF).
fn emitImul(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const sz = ins.opsz;
    const m = sizeMask(sz);
    const rex = ins.pfx.rex != 0;
    if (ins.form == 3) {
        // imul r, r/m, imm
        e.k64(ins.imm);
        e.set(l_a);
        readRm(e, ins, pc, next, sz);
        e.set(l_b);
    } else {
        // imul r, r/m
        getReg(e, ins.reg, sz, rex);
        e.set(l_a);
        readRm(e, ins, pc, next, sz);
        e.set(l_b);
    }
    if (sz == 4) {
        e.get(l_a);
        signExtend(e, 32);
        e.set(l_a);
        e.get(l_b);
        signExtend(e, 32);
        e.set(l_b);
    }
    e.get(l_a);
    e.get(l_b);
    e.op(W.i64_mul);
    e.tee(l_t1);
    e.k64(m);
    e.op(W.i64_and);
    e.set(l_res);
    // Overflow: 32-bit compares the signed product with the sign-extended
    // result; 64-bit recovers the other factor by division (guarding 0 and
    // MIN / -1, the only trapping cases).
    if (sz == 4) {
        e.get(l_t1);
        e.get(l_res);
        signExtend(e, 32);
        e.op(W.i64_ne);
    } else {
        e.get(l_b);
        e.op(W.i64_eqz);
        e.open(W.@"if", W.i32_t);
        e.k32(0);
        e.op(W.@"else");
        e.get(l_a);
        e.k64(0x8000_0000_0000_0000);
        e.op(W.i64_eq);
        e.get(l_b);
        e.k64(0xffff_ffff_ffff_ffff);
        e.op(W.i64_eq);
        e.op(W.i32_and);
        e.open(W.@"if", W.i32_t);
        e.k32(1);
        e.op(W.@"else");
        e.get(l_t1);
        e.get(l_b);
        e.op(W.i64_div_s);
        e.get(l_a);
        e.op(W.i64_ne);
        e.close();
        e.close();
    }
    e.op(W.i64_ext_u);
    e.k64(state.CF | state.OF);
    e.op(W.i64_mul);
    e.set(l_t0);
    e.get(l_flags);
    e.k64(~(state.CF | state.OF));
    e.op(W.i64_and);
    e.get(l_t0);
    e.op(W.i64_or);
    e.set(l_flags);
    e.get(l_res);
    setReg(e, ins.reg, sz, rex);
}

/// BSF/BSR/TZCNT/LZCNT/POPCNT, with exec.zig's flag rules: BSF/BSR set ZF
/// (and leave the destination unchanged on zero); TZCNT/LZCNT set CF/ZF;
/// POPCNT sets ZF and clears CF.
fn emitBitScan(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const sz = ins.opsz;
    const rex = ins.pfx.rex != 0;
    const width: u64 = @as(u64, sz) * 8;
    readRm(e, ins, pc, next, sz);
    e.set(l_val);
    switch (ins.op) {
        .bsf, .bsr => {
            // ZF = (v == 0); other flags unchanged.
            e.get(l_flags);
            e.k64(~state.ZF);
            e.op(W.i64_and);
            e.get(l_val);
            e.op(W.i64_eqz);
            e.op(W.i64_ext_u);
            e.k64(state.ZF);
            e.op(W.i64_mul);
            e.op(W.i64_or);
            e.set(l_flags);
            e.get(l_val);
            e.op(W.i64_eqz);
            e.open(W.@"if", W.void_t); // zero: destination unchanged
            e.op(W.@"else");
            if (ins.op == .bsf) {
                e.get(l_val);
                e.op(W.i64_ctz);
            } else {
                e.k64(63);
                e.get(l_val);
                e.op(W.i64_clz);
                e.op(W.i64_sub);
            }
            setReg(e, ins.reg, sz, rex);
            e.close();
        },
        .tzcnt, .lzcnt => {
            // r = width on zero, else ctz / width-1-clz; CF = (v == 0),
            // ZF = (r == 0).
            e.get(l_val);
            e.op(W.i64_eqz);
            e.open(W.@"if", W.void_t);
            e.k64(width);
            e.set(l_res);
            e.op(W.@"else");
            if (ins.op == .tzcnt) {
                e.get(l_val);
                e.op(W.i64_ctz);
            } else {
                e.k64(width - 1);
                e.get(l_val);
                e.op(W.i64_clz);
                e.op(W.i64_sub);
            }
            e.set(l_res);
            e.close();
            e.get(l_flags);
            e.k64(~(state.CF | state.ZF));
            e.op(W.i64_and);
            e.get(l_val);
            e.op(W.i64_eqz);
            e.op(W.i64_ext_u);
            e.k64(state.CF);
            e.op(W.i64_mul);
            e.get(l_res);
            e.op(W.i64_eqz);
            e.op(W.i64_ext_u);
            e.k64(state.ZF);
            e.op(W.i64_mul);
            e.op(W.i64_or);
            e.op(W.i64_or);
            e.set(l_flags);
            e.get(l_res);
            setReg(e, ins.reg, sz, rex);
        },
        .popcnt => {
            e.get(l_val);
            e.op(W.i64_popcnt);
            e.set(l_res);
            e.get(l_flags);
            e.k64(~(state.CF | state.ZF));
            e.op(W.i64_and);
            e.get(l_res);
            e.op(W.i64_eqz);
            e.op(W.i64_ext_u);
            e.k64(state.ZF);
            e.op(W.i64_mul);
            e.op(W.i64_or);
            e.set(l_flags);
            e.get(l_res);
            setReg(e, ins.reg, sz, rex);
        },
        else => unreachable,
    }
}

fn emitMov(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const sz = ins.opsz;
    const rex = ins.pfx.rex != 0;
    const m = sizeMask(sz);
    switch (ins.form) {
        0, 1 => { // r/m <- reg
            if (ins.mem) {
                emitEa(e, ins, next, true);
                e.set(l_va);
                tlbWriteCheck(e, pc, sz);
                getReg(e, ins.reg, sz, rex);
                e.set(l_val);
                memStore(e, sz);
            } else {
                getReg(e, ins.reg, sz, rex);
                setReg(e, ins.rm, sz, rex);
            }
        },
        2, 3 => { // reg <- r/m
            if (ins.mem) {
                emitEa(e, ins, next, true);
                e.set(l_va);
                tlbRead(e, pc, sz);
                memLoad(e, sz);
            } else getReg(e, ins.rm, sz, rex);
            setReg(e, ins.reg, sz, rex);
        },
        0xb0, 0xb8 => { // reg <- imm
            e.k64(ins.imm & m);
            setReg(e, ins.rm, sz, rex);
        },
        0xc6 => { // r/m <- imm
            if (ins.mem) {
                emitEa(e, ins, next, true);
                e.set(l_va);
                tlbWriteCheck(e, pc, sz);
                e.k64(ins.imm & m);
                e.set(l_val);
                memStore(e, sz);
            } else {
                e.k64(ins.imm & m);
                setReg(e, ins.rm, sz, rex);
            }
        },
        else => unreachable,
    }
}

fn emitMovx(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const ssz: u8 = if (ins.op == .movsxd) 4 else ins.src_sz;
    const rex = ins.pfx.rex != 0;
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, ssz);
        memLoad(e, ssz);
    } else {
        getReg(e, ins.rm, ssz, rex);
    }
    if (ins.op != .movzx) signExtend(e, ssz * 8);
    setReg(e, ins.reg, ins.opsz, rex);
}

fn emitLea(e: *Emit, ins: *const Insn, next: u64) void {
    emitEa(e, ins, next, false);
    setReg(e, ins.reg, ins.opsz, ins.pfx.rex != 0);
}

fn emitPush(e: *Emit, ins: *const Insn, pc: u64) void {
    const rex = ins.pfx.rex != 0;
    switch (ins.form) {
        0x50 => getReg(e, ins.rm, 8, rex),
        0x68 => e.k64(ins.imm),
        else => getReg(e, ins.rm, 8, rex),
    }
    e.set(l_val);
    e.get(gprLocal(4));
    e.k64(8);
    e.op(W.i64_sub);
    e.set(l_va);
    tlbWriteCheck(e, pc, 8);
    e.get(l_va);
    e.set(gprLocal(4));
    memStore(e, 8);
}

fn emitPop(e: *Emit, ins: *const Insn, pc: u64) void {
    e.get(gprLocal(4));
    e.set(l_va);
    tlbRead(e, pc, 8);
    memLoad(e, 8);
    e.set(l_val);
    if (ins.rm == 4) {
        // POP rSP: the loaded value is the new stack pointer.
        e.get(l_val);
        e.set(gprLocal(4));
    } else {
        e.get(gprLocal(4));
        e.k64(8);
        e.op(W.i64_add);
        e.set(gprLocal(4));
        e.get(l_val);
        setReg(e, ins.rm, 8, ins.pfx.rex != 0);
    }
}

fn emitLeave(e: *Emit, pc: u64) void {
    // mov rsp,rbp; pop rbp, with the pop's read done first: a fault must
    // leave rsp and rbp unchanged.
    e.get(gprLocal(5));
    e.set(l_va);
    tlbRead(e, pc, 8);
    memLoad(e, 8);
    e.set(l_val);
    e.get(gprLocal(5));
    e.set(gprLocal(4));
    e.get(gprLocal(4));
    e.k64(8);
    e.op(W.i64_add);
    e.set(gprLocal(4));
    e.get(l_val);
    setReg(e, 5, 8, true);
}

fn emitCall(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    // Target first: an indirect load may hand back before the push.
    if (ins.has_modrm) {
        readRm(e, ins, pc, next, 8);
    } else {
        e.k64(next +% ins.imm);
    }
    e.set(l_t2);
    e.get(gprLocal(4));
    e.k64(8);
    e.op(W.i64_sub);
    e.set(l_va);
    tlbWriteCheck(e, pc, 8);
    e.k64(next);
    e.set(l_val);
    e.get(l_va);
    e.set(gprLocal(4));
    memStore(e, 8);
    e.get(l_t2);
    e.set(l_npc);
    if (e.link_call) return; // fall through into the linked callee
    charge(e, @as(u64, e.ret_pending) + 1);
    e.k64(kind_done);
    e.set(l_kind);
    e.brExit();
}

fn emitShift(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const sz = ins.opsz;
    const bits: u8 = sz * 8;
    const mask: u64 = if (sz == 8) 63 else 31;
    const m = sizeMask(sz);
    const rex = ins.pfx.rex != 0;
    const mem = ins.mem;
    // A zero immediate is a no-op (no result store, no flags, no fault).
    if (ins.form == 0 and (ins.imm & mask) == 0) return;
    // Count from CL (form 1) or the immediate, masked as x86 does.
    if (ins.form == 1) {
        getReg(e, 1, 1, false);
    } else e.k64(ins.imm);
    e.k64(mask);
    e.op(W.i64_and);
    e.set(l_t2);
    // count == 0: the instruction retires, no flags and no memory access.
    e.get(l_t2);
    e.op(W.i64_eqz);
    e.open(W.@"if", W.void_t);
    e.op(W.@"else");
    if (mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbRead(e, pc, sz);
        memLoad(e, sz);
        e.set(l_a);
        tlbWriteCheck(e, pc, sz);
    } else {
        getReg(e, ins.rm, sz, rex);
        e.set(l_a);
    }
    switch (ins.op) {
        .shl => {
            e.get(l_a);
            e.get(l_t2);
            e.op(W.i64_shl);
            e.k64(m);
            e.op(W.i64_and);
            e.set(l_res);
            // CF = bit (bits-count) of the old value
            e.get(l_a);
            e.k64(bits);
            e.get(l_t2);
            e.op(W.i64_sub);
            e.op(W.i64_shr_u);
            e.k64(1);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
        },
        .shr => {
            e.get(l_a);
            e.get(l_t2);
            e.op(W.i64_shr_u);
            e.k64(m);
            e.op(W.i64_and);
            e.set(l_res);
            e.get(l_a);
            e.get(l_t2);
            e.k64(1);
            e.op(W.i64_sub);
            e.op(W.i64_shr_u);
            e.k64(1);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
        },
        .sar => {
            e.get(l_a);
            signExtend(e, bits);
            e.set(l_b);
            e.get(l_b);
            e.get(l_t2);
            e.op(W.i64_shr_s);
            e.k64(m);
            e.op(W.i64_and);
            e.set(l_res);
            e.get(l_b);
            e.get(l_t2);
            e.k64(1);
            e.op(W.i64_sub);
            e.op(W.i64_shr_u);
            e.k64(1);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
        },
        .rol => {
            e.get(l_a);
            e.get(l_t2);
            e.op(W.i64_shl);
            e.get(l_a);
            e.k64(bits);
            e.get(l_t2);
            e.op(W.i64_sub);
            e.op(W.i64_shr_u);
            e.op(W.i64_or);
            e.k64(m);
            e.op(W.i64_and);
            e.set(l_res);
            e.get(l_res);
            e.k64(1);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
        },
        else => { // ror
            e.get(l_a);
            e.get(l_t2);
            e.op(W.i64_shr_u);
            e.get(l_a);
            e.k64(bits);
            e.get(l_t2);
            e.op(W.i64_sub);
            e.op(W.i64_shl);
            e.op(W.i64_or);
            e.k64(m);
            e.op(W.i64_and);
            e.set(l_res);
            e.get(l_res);
            e.k64(bits - 1);
            e.op(W.i64_shr_u);
            e.k64(1);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
        },
    }
    e.k64(0);
    e.set(l_t0);
    flagOr(e, state.CF);
    // OF is defined only for count == 1.
    e.get(l_t2);
    e.k64(1);
    e.op(W.i64_eq);
    e.open(W.@"if", W.i32_t);
    switch (ins.op) {
        .shl => {
            e.get(l_res);
            e.k64(signBit(sz));
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
            e.get(l_t0);
            e.k64(state.CF);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eq);
        },
        .shr => {
            e.get(l_a);
            e.k64(signBit(sz));
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
        },
        .sar => e.k32(0),
        .rol => {
            e.get(l_res);
            e.k64(signBit(sz));
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
            e.get(l_t0);
            e.k64(state.CF);
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eq);
        },
        else => { // ror
            e.get(l_res);
            e.k64(signBit(sz));
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
            e.get(l_res);
            e.k64(1);
            e.op(W.i64_shl);
            e.k64(signBit(sz));
            e.op(W.i64_and);
            e.op(W.i64_eqz);
            e.op(W.i32_eqz);
            e.op(W.i32_eq);
        },
    }
    e.op(W.@"else");
    e.k32(0);
    e.close();
    if (ins.form == 1) {
        // CL count: the runtime count==0 path skips all flag work, so the
        // flags cannot be deferred (compile-time pending would be wrong on
        // that path). Commit them eagerly; count 0 leaves the previous,
        // already-materialised flags untouched.
        flagOr(e, state.OF);
        e.get(l_res);
        e.k64(0xff);
        e.op(W.i64_and);
        e.op(W.i64_popcnt);
        e.k64(1);
        e.op(W.i64_and);
        e.op(W.i64_eqz);
        flagOr(e, state.PF);
        e.get(l_res);
        e.op(W.i64_eqz);
        flagOr(e, state.ZF);
        e.get(l_res);
        e.k64(signBit(sz));
        e.op(W.i64_and);
        e.op(W.i64_eqz);
        e.op(W.i32_eqz);
        flagOr(e, state.SF);
        updateFlags(e, arith_mask);
        e.pending = .none;
    } else {
        // Nonzero immediate count: defer the shift flags.
        e.op(W.i64_ext_u);
        e.set(l_t2);
        e.get(l_t0);
        e.k64(1);
        e.op(W.i64_and);
        e.set(l_pcf);
        e.pending = .shift;
        e.pending_sz = sz;
    }
    if (mem) {
        e.get(l_res);
        e.set(l_val);
        memStore(e, sz);
    } else {
        e.get(l_res);
        setReg(e, ins.rm, sz, rex);
    }
    e.close();
}

/// CMPXCHG: compare the accumulator with r/m; equal -> r/m = src, ZF=1;
/// otherwise accumulator = r/m, ZF=0. Other flags are unchanged. A memory
/// destination with an equal comparison probes the write TLB before any
/// flag or register changes.
fn emitCmpxchg(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const sz = ins.opsz;
    const rex = ins.pfx.rex != 0;
    readRm(e, ins, pc, next, sz);
    e.set(l_b);
    getReg(e, 0, sz, rex);
    e.set(l_a);
    e.get(l_a);
    e.get(l_b);
    e.op(W.i64_eq);
    e.open(W.@"if", W.void_t);
    if (ins.mem) {
        // Probe the store before any flag or register change.
        tlbWriteCheck(e, pc, sz);
        getReg(e, ins.reg, sz, rex);
        e.set(l_val);
        memStore(e, sz);
    } else {
        getReg(e, ins.reg, sz, rex);
        setReg(e, ins.rm, sz, rex);
    }
    e.op(W.@"else");
    e.get(l_b);
    setReg(e, 0, sz, rex);
    e.close();
    // ZF = (acc == dst), other flags preserved. Recompute the comparison:
    // the store path's TLB probe reuses l_t0, and l_a/l_b still hold the
    // pre-instruction operands.
    e.get(l_a);
    e.get(l_b);
    e.op(W.i64_eq);
    e.op(W.i64_ext_u);
    e.k64(state.ZF);
    e.op(W.i64_mul);
    e.set(l_t0);
    e.get(l_flags);
    e.k64(~state.ZF);
    e.op(W.i64_and);
    e.get(l_t0);
    e.op(W.i64_or);
    e.set(l_flags);
}

fn emitCmov(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const sz = ins.opsz;
    const rex = ins.pfx.rex != 0;
    readRm(e, ins, pc, next, sz);
    e.set(l_val);
    emitCond(e, ins.cc);
    e.open(W.@"if", W.void_t);
    e.get(l_val);
    setReg(e, ins.reg, sz, rex);
    e.close();
}

fn emitBswap(e: *Emit, ins: *const Insn) void {
    const sz = ins.opsz;
    const rex = ins.pfx.rex != 0;
    getReg(e, ins.rm, sz, rex);
    e.set(l_a);
    const nbytes: u8 = if (sz == 8) 8 else 4;
    var first = true;
    var i: u8 = 0;
    while (i < nbytes) : (i += 1) {
        e.get(l_a);
        if (i != 0) {
            e.k64(@as(u64, 8) * i);
            e.op(W.i64_shr_u);
        }
        e.k64(0xff);
        e.op(W.i64_and);
        if (i != nbytes - 1) {
            e.k64(@as(u64, 8) * (nbytes - 1 - i));
            e.op(W.i64_shl);
        }
        if (!first) {
            e.get(l_t0);
            e.op(W.i64_or);
        }
        e.set(l_t0);
        first = false;
    }
    e.get(l_t0);
    setReg(e, ins.rm, sz, rex);
}

fn emitSetcc(e: *Emit, ins: *const Insn, pc: u64, next: u64) void {
    const rex = ins.pfx.rex != 0;
    if (ins.mem) {
        emitEa(e, ins, next, true);
        e.set(l_va);
        tlbWriteCheck(e, pc, 1);
        emitCond(e, ins.cc);
        e.op(W.i64_ext_u);
        e.set(l_val);
        memStore(e, 1);
    } else {
        emitCond(e, ins.cc);
        e.op(W.i64_ext_u);
        setReg(e, ins.rm, 1, rex);
    }
}

/// Ops that leave a pending flag producer intact: full-flag register ALU
/// writers (which replace it) and operations that neither read flags nor
/// use l_a/l_b/l_res nor can hand back.
fn deferFlags(ins: *const Insn) bool {
    return switch (ins.op) {
        .add, .sub, .and_, .or_, .xor_, .cmp, .test_ => !ins.mem,
        .mov, .movzx, .movsx, .movsxd => !ins.mem,
        .lea, .nop, .endbr, .pause, .not => true,
        else => false,
    };
}

fn emitInsn(e: *Emit, ctx: anytype, k: usize) void {
    const ins = ctx.ins(k);
    if (!deferFlags(ins)) {
        if (!ins.mem and (ins.op == .adc or ins.op == .sbb or ins.op == .inc or ins.op == .dec)) {
            materializeCF(e);
        } else if (!ins.mem and ins.op == .neg) {
            e.pending = .none; // NEG overwrites every arithmetic flag
        } else materialize(e);
    }
    const pc = ctx.pc(k);
    const next = pc +% ctx.len(k);
    switch (ins.op) {
        .nop, .endbr, .pause => {},
        .mov => emitMov(e, ins, pc, next),
        .movzx, .movsx, .movsxd => emitMovx(e, ins, pc, next),
        .lea => emitLea(e, ins, next),
        .add, .sub, .adc, .sbb, .and_, .or_, .xor_, .cmp => emitAlu(e, ins, pc, next),
        .test_ => emitTest(e, ins, pc, next),
        .inc, .dec => emitIncDec(e, ins, pc, next),
        .neg, .not => emitNotNeg(e, ins, pc, next),
        .imul => emitImul(e, ins, pc, next),
        .cmpxchg => emitCmpxchg(e, ins, pc, next),
        .bsf, .bsr, .tzcnt, .lzcnt, .popcnt => emitBitScan(e, ins, pc, next),
        .shl, .shr, .sar, .rol, .ror => emitShift(e, ins, pc, next),
        .cmovcc => emitCmov(e, ins, pc, next),
        .setcc => emitSetcc(e, ins, pc, next),
        .bswap => emitBswap(e, ins),
        .sse => emitSse(e, ins, pc, next),
        .avx => emitAvx(e, ins, pc, next),
        .evex2 => emitEvex2(e, ins, pc, next),
        .crc32 => emitCrc32(e, ins, pc, next),
        .push => emitPush(e, ins, pc),
        .pop => emitPop(e, ins, pc),
        .call => emitCall(e, ins, pc, next),
        .leave => emitLeave(e, pc),
        .jmp => {
            if (ins.has_modrm) {
                readRm(e, ins, pc, next, 8);
                e.set(l_npc);
                charge(e, @as(u64, e.ret_pending) + 1);
                e.k64(kind_done);
                e.set(l_kind);
                e.brExit();
            } else if (e.link_call) {
                // fall through into the linked successor (jmp link)
            } else {
                const target = next +% ins.imm;
                emitBranch(e, ctx, k, target, next);
            }
        },
        .jcc => {
            const target = next +% ins.imm;
            if (target != next) { // if equal, both paths fall through
                emitCond(e, ins.cc);
                e.open(W.@"if", W.void_t);
                emitBranch(e, ctx, k, target, next);
                e.close();
            }
        },
        .ret => {
            // pop the return address from [rsp]
            e.get(gprLocal(4));
            e.set(l_va);
            tlbRead(e, pc, 8);
            memLoad(e, 8);
            e.set(l_val);
            e.get(l_val);
            e.set(l_npc);
            e.get(gprLocal(4));
            e.k64(8);
            e.op(W.i64_add);
            e.set(gprLocal(4));
            charge(e, @as(u64, e.ret_pending) + 1);
            e.k64(kind_done);
            e.set(l_kind);
            e.brExit();
        },
        else => unreachable,
    }
    const falls = switch (ins.op) {
        .ret => false,
        .jmp => if (ins.has_modrm) false else e.link_call or next +% ins.imm == next,
        .call => e.link_call,
        else => true,
    };
    if (falls) e.ret_pending += 1 else e.ret_pending = 0;
    e.falls = falls;
}

// ---- module ----------------------------------------------------------------------

const ModuleCost = struct {
    pro_bytes: u16 = 0,
    epi_bytes: u16 = 0,
    gpr_load: u8 = 0,
    gpr_store: u8 = 0,
    xmm_load: u8 = 0,
    xmm_store: u8 = 0,
    store_save: u8 = 0,
    flags_load: bool = false,
    flags_store: bool = false,
    fs: bool = false,
    gs: bool = false,
};

fn emitModule(entry: anytype, u: usize, link: anytype, v: usize, mc: *ModuleCost) ?usize {
    const Ctx = struct {
        m0: @TypeOf(entry),
        u: usize,
        m1: ?@TypeOf(entry),
        v: usize,
        n: usize,
        fn local(c: *const @This(), k: usize) usize {
            return if (k < c.u) k else k - c.u;
        }
        fn member(c: *const @This(), k: usize) @TypeOf(entry) {
            return if (k < c.u) c.m0 else c.m1.?;
        }
        fn pc(c: *const @This(), k: usize) u64 {
            const m = c.member(k);
            return m.pc +% m.ins[c.local(k)].off;
        }
        fn ins(c: *const @This(), k: usize) *const Insn {
            return &c.member(k).ins[c.local(k)].ins;
        }
        fn len(c: *const @This(), k: usize) u64 {
            return c.member(k).ins[c.local(k)].len;
        }
        fn find(c: *const @This(), target: u64) ?usize {
            var k: usize = 0;
            while (k < c.n) : (k += 1) if (c.pc(k) == target) return k;
            return null;
        }
    };
    const m1: ?@TypeOf(entry) = if (link) |p| p else null;
    const ctx: Ctx = .{ .m0 = entry, .u = u, .m1 = m1, .v = v, .n = u + v };
    // Cases that are branch targets need their fallthrough edge charged
    // before the body (a branch to the case label skips that charge).
    var join: [64]bool = @splat(false);
    for (0..ctx.n) |k| {
        const ins = ctx.ins(k);
        const direct = switch (ins.op) {
            .jmp => !ins.has_modrm,
            .jcc => true,
            else => false,
        };
        if (!direct) continue;
        const target = ctx.pc(k) +% ctx.len(k) +% ins.imm;
        if (ctx.find(target)) |t| join[t] = true;
    }
    // Registers the module touches: explicit operands plus the implicit
    // ones the translated subset uses. Untouched GPRs need neither a
    // prologue load nor an epilogue store; this is most of the per-entry
    // cost at ~18 guest instructions per entry.
    var gprs: u16 = 0;
    var gprs_w: u16 = 0;
    var xmm_r: u16 = 0;
    var xmm_w: u16 = 0;
    var ymm_r: u16 = 0;
    var ymm_w: u16 = 0;
    var k_r: u8 = 0;
    var k_w: u8 = 0;
    var uses_helper = false;
    var flags_read = false;
    var flags_write = false;
    var need_fs = false;
    var need_gs = false;
    for (0..ctx.n) |k| {
        const ins = ctx.ins(k);
        markWritten(&gprs_w, ins);
        if (ins.op == .sse) {
            const x = ins.reg;
            const y = ins.rm;
            switch (ins.sse) {
                .movups, .movupd, .movdqu, .lddqu, .movaps, .movapd, .movdqa, .movss, .movsd => {
                    if (ins.aux == 1) {
                        xmm_r |= @as(u16, 1) << x;
                        if (!ins.mem) xmm_w |= @as(u16, 1) << y;
                    } else {
                        if (!ins.mem) xmm_r |= @as(u16, 1) << y;
                        xmm_w |= @as(u16, 1) << x;
                    }
                },
                .pxor,
                .paddb,
                .paddw,
                .paddd,
                .paddq,
                .psubb,
                .psubw,
                .psubd,
                .psubq,
                .pand,
                .por,
                .pcmpeqb,
                .pcmpeqw,
                .pcmpeqd,
                .pcmpgtb,
                .pcmpgtw,
                .pcmpgtd,
                .punpcklbw,
                .punpcklwd,
                .punpckldq,
                .punpcklqdq,
                .punpckhbw,
                .punpckhwd,
                .punpckhdq,
                .punpckhqdq,
                .pshufb,
                .pminub,
                .pmaxub,
                .pminsw,
                .pmaxsw,
                .pminsb,
                .pminsd,
                .pminuw,
                .pminud,
                .pmaxsb,
                .pmaxsd,
                .pmaxuw,
                .pmaxud,
                .pavgb,
                .pavgw,
                .paddusb,
                .paddsw,
                .psubusb,
                .psubsw,
                .packsswb,
                .packuswb,
                .packssdw,
                .packusdw,
                .pmullw,
                .pmuludq,
                .pmaddwd,
                .addps,
                .subps,
                .mulps,
                .divps,
                .minps,
                .maxps,
                .shufps,
                .addss,
                .subss,
                .mulss,
                .divss,
                .minss,
                .maxss,
                .andps,
                .andnps,
                .orps,
                .xorps,
                => {
                    if (ins.sse == .addss or ins.sse == .subss or ins.sse == .mulss or
                        ins.sse == .divss or ins.sse == .minss or ins.sse == .maxss)
                        uses_helper = true;
                    xmm_r |= @as(u16, 1) << x;
                    if (!ins.mem) xmm_r |= @as(u16, 1) << y;
                    xmm_w |= @as(u16, 1) << x;
                },
                .pshufd, .pshuflw, .pshufhw, .sqrtps => {
                    if (!ins.mem) xmm_r |= @as(u16, 1) << y;
                    xmm_w |= @as(u16, 1) << x;
                },
                .sqrtss => {
                    uses_helper = true;
                    xmm_r |= @as(u16, 1) << x; // lane0 is preserved
                    if (!ins.mem) xmm_r |= @as(u16, 1) << y;
                    xmm_w |= @as(u16, 1) << x;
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
                .palignr,
                .pblendw,
                => {
                    xmm_r |= @as(u16, 1) << x;
                    if (!ins.mem) xmm_r |= @as(u16, 1) << y;
                    xmm_w |= @as(u16, 1) << x;
                },
                .pabsb,
                .pabsw,
                .pabsd,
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
                => {
                    if (!ins.mem) xmm_r |= @as(u16, 1) << y;
                    xmm_w |= @as(u16, 1) << x;
                },
                .pblendvb => {
                    xmm_r |= @as(u16, 1) << x;
                    if (!ins.mem) xmm_r |= @as(u16, 1) << y;
                    xmm_r |= 1; // implicit XMM0 mask
                    xmm_w |= @as(u16, 1) << x;
                },
                .ptest => {
                    xmm_r |= @as(u16, 1) << x;
                    if (!ins.mem) xmm_r |= @as(u16, 1) << y;
                    flags_write = true;
                },
                .roundss => {
                    uses_helper = true;
                    xmm_r |= @as(u16, 1) << x; // lane0 preserved
                    if (!ins.mem) xmm_r |= @as(u16, 1) << y;
                    xmm_w |= @as(u16, 1) << x;
                },
                .cvtsi2ss => {
                    uses_helper = true;
                    xmm_r |= @as(u16, 1) << x; // upper lanes preserved
                    xmm_w |= @as(u16, 1) << x;
                    if (!ins.mem) markGpr(&gprs, ins, y, true);
                },
                .cvttss2si, .cvtss2si => {
                    uses_helper = true;
                    markGpr(&gprs, ins, x, false);
                    markGpr(&gprs_w, ins, x, false);
                    if (!ins.mem) xmm_r |= @as(u16, 1) << y;
                },
                .cvtss2sd, .cvtsd2ss => {
                    uses_helper = true;
                    xmm_r |= @as(u16, 1) << x; // upper lanes preserved
                    xmm_w |= @as(u16, 1) << x;
                    if (!ins.mem) xmm_r |= @as(u16, 1) << y;
                },
                .psllw, .pslld, .psllq, .psrlw, .psrld, .psrlq, .psraw, .psrad => {
                    if (ins.aux == 2) {
                        xmm_r |= @as(u16, 1) << y; // destination is ModRM.rm
                        xmm_w |= @as(u16, 1) << y;
                    } else {
                        xmm_r |= @as(u16, 1) << x;
                        xmm_w |= @as(u16, 1) << x;
                        if (!ins.mem) xmm_r |= @as(u16, 1) << y;
                    }
                },
                else => {},
            }
            if (ins.mem) {
                if (ins.has_base) gprs |= @as(u16, 1) << ins.base;
                if (ins.has_index) gprs |= @as(u16, 1) << ins.index;
            }
        } else if (ins.op == .avx) {
            const sub: decode.Avx = @enumFromInt(ins.aux);
            if (sub == .vzeroupper or sub == .vzeroall) {
                xmm_r |= 0xffff;
                xmm_w |= 0xffff;
                ymm_r |= 0xffff;
                ymm_w |= 0xffff;
            } else {
                var rbits: u16 = 0;
                var wbits: u16 = 0;
                if (ins.evex) {
                    if (ins.evex_mask != 0)
                        k_r |= @as(u8, 1) << @intCast(ins.evex_mask & 7);
                    const er: u5 = @intCast(ins.evex_reg);
                    const ev: u5 = @intCast(ins.evex_v);
                    const em: u5 = @intCast(ins.evex_rm);
                    switch (sub) {
                        .evex_cmpk => {
                            if (ev < 16) rbits |= @as(u16, 1) << @intCast(ev);
                            if (!ins.mem and em < 16) rbits |= @as(u16, 1) << @intCast(em);
                            k_w |= @as(u8, 1) << @intCast(er & 7);
                        },
                        .evex_int => {
                            if (ev < 16) rbits |= @as(u16, 1) << @intCast(ev);
                            if (!ins.mem and em < 16) rbits |= @as(u16, 1) << @intCast(em);
                            if (er < 16) wbits |= @as(u16, 1) << @intCast(er);
                        },
                        .evex_mov_load => {
                            if (er < 16) wbits |= @as(u16, 1) << @intCast(er);
                            if (!ins.mem and em < 16) rbits |= @as(u16, 1) << @intCast(em);
                        },
                        .evex_mov_store => {
                            if (er < 16) rbits |= @as(u16, 1) << @intCast(er);
                            if (!ins.mem and em < 16) wbits |= @as(u16, 1) << @intCast(em);
                        },
                        else => {},
                    }
                } else {
                    // Conservative: some VEX group forms write VEX.vvvv
                    // (the immediate shifts) and use ModRM.reg as an
                    // opcode extension, so mark both as written.
                    rbits = (@as(u16, 1) << ins.reg) | (@as(u16, 1) << ins.vvvv);
                    wbits = (@as(u16, 1) << ins.reg) | (@as(u16, 1) << ins.vvvv);
                    if (!ins.mem) {
                        rbits |= @as(u16, 1) << ins.rm;
                        wbits |= @as(u16, 1) << ins.rm;
                    }
                    // VBLENDV* / VPBLENDVB encode the mask register in imm8[7:4].
                    if (sub == .vpblendvb or sub == .vblendvps or sub == .vblendvpd) {
                        const mr: u4 = @truncate((ins.imm >> 4) & 0xf);
                        rbits |= @as(u16, 1) << mr;
                    }
                    // VMASKMOVDQU stores through the implicit RDI base.
                    if (sub == .vmaskmovdqu) gprs |= @as(u16, 1) << 7;
                    // The lane-wise SSE reuse parks an aliased r/m in a spare
                    // register; make sure that register is loaded/stored.
                    if (!ins.mem and ins.reg == ins.rm) {
                        const t = avxTempReg(ins.reg, ins.vvvv);
                        rbits |= @as(u16, 1) << t;
                        wbits |= @as(u16, 1) << t;
                    }
                }
                xmm_r |= rbits;
                xmm_w |= wbits;
                ymm_r |= rbits;
                ymm_w |= wbits;
            }
            if (ins.mem) {
                if (ins.has_base) gprs |= @as(u16, 1) << ins.base;
                if (ins.has_index) gprs |= @as(u16, 1) << ins.index;
            }
        } else if (ins.op == .evex2) {
            var rbits: u16 = 0;
            var wbits: u16 = 0;
            if (ins.evex_mask != 0)
                k_r |= @as(u8, 1) << @intCast(ins.evex_mask & 7);
            const esub: decode.Evex2 = @enumFromInt(ins.aux);
            const er: u5 = @intCast(ins.evex_reg);
            const em: u5 = @intCast(ins.evex_rm);
            if (esub == .bcast) {
                if (er < 16) wbits |= @as(u16, 1) << @intCast(er);
                if (!ins.mem) {
                    if (ins.form <= 3) {
                        gprs |= @as(u16, 1) << ins.rm; // GPR broadcast source
                    } else if (ins.form == 4 or ins.form == 5) {
                        k_r |= @as(u8, 1) << @intCast(ins.evex_rm & 7);
                    } else if (em < 16) {
                        rbits |= @as(u16, 1) << @intCast(em);
                    }
                }
            } else if (esub == .perm and ins.form <= 21) {
                if (er < 16) wbits |= @as(u16, 1) << @intCast(er);
                if (!ins.mem and em < 16) rbits |= @as(u16, 1) << @intCast(em);
                if (ins.form <= 3 or ins.form >= 6) {
                    const ev: u5 = @intCast(ins.evex_v);
                    if (ev < 16) rbits |= @as(u16, 1) << @intCast(ev);
                }
                // extract forms write the register r/m destination
                if (ins.form >= 18 and !ins.mem and em < 16) wbits |= @as(u16, 1) << @intCast(em);
            } else if (esub == .permi2) {
                if (er < 16) {
                    wbits |= @as(u16, 1) << @intCast(er);
                    rbits |= @as(u16, 1) << @intCast(er); // old dst is a table/idx
                }
                if (!ins.mem and em < 16) rbits |= @as(u16, 1) << @intCast(em);
                const ev: u5 = @intCast(ins.evex_v);
                if (ev < 16) rbits |= @as(u16, 1) << @intCast(ev);
            } else if (esub == .expand) {
                if (er < 16) {
                    wbits |= @as(u16, 1) << @intCast(er);
                    rbits |= @as(u16, 1) << @intCast(er);
                }
                if (!ins.mem and em < 16) rbits |= @as(u16, 1) << @intCast(em);
            } else if (esub == .compress) {
                const ev: u5 = @intCast(ins.evex_reg);
                if (ev < 16) rbits |= @as(u16, 1) << @intCast(ev); // source
                if (ins.mem) {
                    // memory destination, no vector write
                } else if (em < 16) {
                    wbits |= @as(u16, 1) << @intCast(em);
                    rbits |= @as(u16, 1) << @intCast(em); // merge
                }
            } else if (esub == .pmovm) {
                if (er < 16) wbits |= @as(u16, 1) << @intCast(er);
                k_r |= @as(u8, 1) << @intCast(ins.evex_rm & 7);
            } else if (esub == .shuf) {
                if (er < 16) {
                    wbits |= @as(u16, 1) << @intCast(er);
                    rbits |= @as(u16, 1) << @intCast(er); // merge
                }
                if (!ins.mem and em < 16) rbits |= @as(u16, 1) << @intCast(em);
                const ev: u5 = @intCast(ins.evex_v);
                if (ev < 16) rbits |= @as(u16, 1) << @intCast(ev);
            } else if (esub == .shifti) {
                // destination is vvvv
                const ev: u5 = @intCast(ins.evex_v);
                if (ev < 16) wbits |= @as(u16, 1) << @intCast(ev);
                if (!ins.mem and em < 16) rbits |= @as(u16, 1) << @intCast(em);
            } else if (esub == .shiftr or esub == .shiftv) {
                if (er < 16) wbits |= @as(u16, 1) << @intCast(er);
                const ev: u5 = @intCast(ins.evex_v);
                if (ev < 16) rbits |= @as(u16, 1) << @intCast(ev);
                if (!ins.mem and em < 16) rbits |= @as(u16, 1) << @intCast(em);
            } else if (esub == .ternlog) {
                if (er < 16) {
                    wbits |= @as(u16, 1) << @intCast(er);
                    rbits |= @as(u16, 1) << @intCast(er);
                }
                const ev: u5 = @intCast(ins.evex_v);
                if (ev < 16) rbits |= @as(u16, 1) << @intCast(ev);
                if (!ins.mem and em < 16) rbits |= @as(u16, 1) << @intCast(em);
            } else if (esub == .abs_ or esub == .lzcnt or esub == .conflict or esub == .pshufd) {
                if (er < 16) wbits |= @as(u16, 1) << @intCast(er);
                if (!ins.mem and em < 16) rbits |= @as(u16, 1) << @intCast(em);
            } else if (esub == .sat) {
                if (er < 16) wbits |= @as(u16, 1) << @intCast(er);
                const ev: u5 = @intCast(ins.evex_v);
                if (ev < 16) rbits |= @as(u16, 1) << @intCast(ev);
                if (!ins.mem and em < 16) rbits |= @as(u16, 1) << @intCast(em);
            } else if (esub == .blendm) {
                if (er < 16) wbits |= @as(u16, 1) << @intCast(er);
                const ev: u5 = @intCast(ins.evex_v);
                if (ev < 16) rbits |= @as(u16, 1) << @intCast(ev);
                if (!ins.mem and em < 16) rbits |= @as(u16, 1) << @intCast(em);
            } else if (esub == .gather or esub == .scatter) {
                if (esub == .scatter) {
                    if (er < 16) rbits |= @as(u16, 1) << @intCast(er);
                } else if (er < 16) {
                    wbits |= @as(u16, 1) << @intCast(er);
                    rbits |= @as(u16, 1) << @intCast(er);
                }
                const iv: u5 = @intCast(ins.sib_index);
                if (iv < 16) rbits |= @as(u16, 1) << @intCast(iv);
                k_r |= @as(u8, 1) << @intCast(ins.evex_mask & 7);
                k_w |= @as(u8, 1) << @intCast(ins.evex_mask & 7);
            } else if (esub == .range) {
                if (er < 16) {
                    wbits |= @as(u16, 1) << @intCast(er);
                    rbits |= @as(u16, 1) << @intCast(er);
                }
                const ev: u5 = @intCast(ins.evex_v);
                if (ev < 16) rbits |= @as(u16, 1) << @intCast(ev);
                if (!ins.mem and em < 16) rbits |= @as(u16, 1) << @intCast(em);
            } else if (esub == .fpclass) {
                k_w |= @as(u8, 1) << @intCast(ins.evex_reg & 7);
                if (!ins.mem and em < 16) rbits |= @as(u16, 1) << @intCast(em);
            } else if (esub == .pmovext) {
                if (er < 16) wbits |= @as(u16, 1) << @intCast(er);
                if (!ins.mem and em < 16) rbits |= @as(u16, 1) << @intCast(em);
            } else if (esub == .pmovn or esub == .bwnarrow) {
                if (er < 16) rbits |= @as(u16, 1) << @intCast(er);
                if (!ins.mem and em < 16) wbits |= @as(u16, 1) << @intCast(em);
            } else if (esub == .madd or esub == .bwimm or esub == .bwbin or esub == .dbpsad) {
                if (er < 16) wbits |= @as(u16, 1) << @intCast(er);
                const ev: u5 = @intCast(ins.evex_v);
                if (ev < 16) rbits |= @as(u16, 1) << @intCast(ev);
                if (!ins.mem and em < 16) rbits |= @as(u16, 1) << @intCast(em);
            } else if (esub == .pshufb or esub == .permw) {
                if (er < 16) {
                    wbits |= @as(u16, 1) << @intCast(er);
                    if (esub == .permw) rbits |= @as(u16, 1) << @intCast(er);
                }
                if (!ins.mem and em < 16) rbits |= @as(u16, 1) << @intCast(em);
                const ev: u5 = @intCast(ins.evex_v);
                if (ev < 16) rbits |= @as(u16, 1) << @intCast(ev);
            }
            xmm_r |= rbits;
            xmm_w |= wbits;
            ymm_r |= rbits;
            ymm_w |= wbits;
            if (ins.mem) {
                if (ins.has_base) gprs |= @as(u16, 1) << ins.base;
                if (ins.has_index and esub != .gather and esub != .scatter)
                    gprs |= @as(u16, 1) << ins.index;
            }
        } else if (ins.has_modrm) {
            markGpr(&gprs, ins, ins.reg, false);
            if (ins.mem) {
                if (ins.has_base) gprs |= @as(u16, 1) << ins.base;
                if (ins.has_index) gprs |= @as(u16, 1) << ins.index;
            } else markGpr(&gprs, ins, ins.rm, true);
        } else switch (ins.op) {
            .mov, .push, .pop, .bswap => markGpr(&gprs, ins, ins.rm, true),
            else => {},
        }
        switch (ins.op) {
            .push, .pop, .call, .ret, .leave => gprs |= 1 << 4, // rsp
            else => {},
        }
        if (ins.op == .leave) gprs |= 1 << 5; // rbp
        if (ins.op == .cmpxchg) gprs |= 1 << 0; // rax
        // Accumulator-immediate ALU (form 0x10/0x11) and TEST AL/AX/EAX/
        // RAX, imm (form 0xa8) have no ModRM; RAX is implicit.
        if (ins.form == 0x10 or ins.form == 0x11 or (ins.op == .test_ and ins.form == 0xa8)) gprs |= 1 << 0;
        if ((ins.op == .shl or ins.op == .shr or ins.op == .sar or ins.op == .rol or ins.op == .ror) and ins.form == 1) gprs |= 1 << 1; // cl
        switch (ins.op) {
            .adc, .sbb, .inc, .dec, .imul, .cmpxchg, .bsf, .bsr, .tzcnt, .lzcnt, .popcnt, .neg => {
                flags_read = true;
                flags_write = true;
            },
            .jcc, .cmovcc, .setcc => flags_read = true,
            .add, .sub, .and_, .or_, .xor_, .cmp, .test_, .shl, .shr, .sar, .rol, .ror => flags_write = true,
            else => {},
        }
        if (ins.pfx.seg == 0x64) need_fs = true;
        if (ins.pfx.seg == 0x65) need_gs = true;
    }
    // The epilogue is shared by every exit path (taken branches, hand-backs,
    // fallthrough), so it must be able to store any written register without
    // clobbering the guest value when this path did not write it. Load the
    // union of read and written registers: a write-only register on the
    // untaken path then holds its incoming value in the local.
    mc.gpr_load = @intCast(@popCount(gprs | gprs_w));
    mc.gpr_store = @intCast(@popCount(gprs_w));
    mc.xmm_load = @intCast(@popCount(xmm_r | xmm_w));
    mc.xmm_store = @intCast(@popCount(xmm_w));
    mc.store_save = @intCast(@popCount(gprs & ~gprs_w));
    mc.flags_load = flags_read or flags_write;
    mc.flags_store = flags_write;
    mc.fs = need_fs;
    mc.gs = need_gs;
    var e: Emit = .{};
    e.table = table_ok and uses_helper;
    e.xmm_rd = xmm_r;
    e.xmm_wr = xmm_w;
    e.gpr_rd = gprs;
    e.gpr_wr = gprs_w;
    e.ops(&.{ 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 });
    // type 0: (i64 i64 i64 i64) -> i64
    e.ops(&.{ 0x01, 0x09, 0x01, 0x60, 0x04, W.i64_t, W.i64_t, W.i64_t, W.i64_t, 0x01, W.i64_t });
    // import env.memory (memory64, flags 4) and, for exact scalar-SSE
    // helper calls, env.table (funcref, table64).
    if (e.table) {
        e.ops(&.{ 0x02, 0x1d, 0x02, 0x03, 'e', 'n', 'v', 0x06, 'm', 'e', 'm', 'o', 'r', 'y', 0x02, 0x04, 0x00 });
        e.ops(&.{ 0x03, 'e', 'n', 'v', 0x05, 't', 'a', 'b', 'l', 'e', 0x01, 0x70, 0x04, 0x00 });
    } else {
        e.ops(&.{ 0x02, 0x0f, 0x01, 0x03, 'e', 'n', 'v', 0x06, 'm', 'e', 'm', 'o', 'r', 'y', 0x02, 0x04, 0x00 });
    }
    // one function of type 0
    e.ops(&.{ 0x03, 0x02, 0x01, 0x00 });
    // export "f"
    e.ops(&.{ 0x07, 0x05, 0x01, 0x01, 'f', 0x00, 0x00 });
    e.op(0x0a);
    const code_sec = e.reserve();
    e.uleb(1);
    const body = e.reserve();
    // locals: 32 i64 (4..35), 1 i32 (36), and the 16 reserved v128
    // (37..52) only when this module actually touches an XMM register.
    if (simd_ok) {
        // The v128 scratch locals and the k0..k7 i64 locals are declared
        // whenever SIMD is available; a block may touch only registers
        // 16..31 (memory-backed) or only k.
        e.ops(&.{ 0x04, n_i64_locals, W.i64_t, 0x01, W.i32_t, n_xmm * 2 + 10, W.v128_t, 0x08, W.i64_t });
    } else {
        e.ops(&.{ 0x02, n_i64_locals, W.i64_t, 0x01, W.i32_t });
    }
    const pro_before = e.pos;

    // f(..., cpu = 0): return 0 at once (the host's warm-up call).
    e.get(l_cpu);
    e.op(W.i64_eqz);
    e.open(W.@"if", W.void_t);
    e.k64(0);
    e.op(W.@"return");
    e.close();

    // prologue: touched GPRs. Written-only registers are loaded too because
    // the shared epilogue stores them on paths that did not write them.
    for (0..16) |i| {
        if ((gprs | gprs_w) & (@as(u16, 1) << @intCast(i)) == 0) continue;
        e.get(l_x);
        e.mem(W.i64_load, 3, gprOff(@intCast(i)));
        e.set(gprLocal(@intCast(i)));
    }
    if (flags_read or flags_write) {
        e.get(l_x);
        e.mem(W.i64_load32_u, 2, reg_eflags);
        e.set(l_flags);
    }
    if (simd_ok and (xmm_r | xmm_w) != 0) {
        var xi: usize = 0;
        while (xi < 16) : (xi += 1) {
            if ((xmm_r | xmm_w) & (@as(u16, 1) << @intCast(xi)) != 0) getXmm(&e, @intCast(xi));
        }
    }
    if (simd_ok and (ymm_r | ymm_w) != 0) {
        var yi: usize = 0;
        while (yi < 16) : (yi += 1) {
            if ((ymm_r | ymm_w) & (@as(u16, 1) << @intCast(yi)) != 0) getYmm(&e, @intCast(yi));
        }
    }
    if (simd_ok and (k_r | k_w) != 0) {
        var ki: u3 = 0;
        while (true) {
            if ((k_r | k_w) & (@as(u8, 1) << ki) != 0) getK(&e, ki);
            if (ki == 7) break;
            ki += 1;
        }
    }
    if (need_fs) {
        e.get(l_x);
        e.mem(W.i64_load, 3, @offsetOf(Regs, "fs_base"));
        e.set(l_fs);
    }
    if (need_gs) {
        e.get(l_x);
        e.mem(W.i64_load, 3, @offsetOf(Regs, "gs_base"));
        e.set(l_gs);
    }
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
    var kk: usize = ctx.n;
    while (kk > 0) {
        kk -= 1;
        e.open(W.block, W.void_t);
        e.block_nest[kk] = e.nest;
    }
    // dispatch: depth k is flat case k (the caller first, then the callee)
    e.get(l_idx);
    e.op(W.br_table);
    e.uleb(ctx.n);
    for (0..ctx.n) |k| e.uleb(k);
    e.uleb(ctx.n - 1);
    mc.pro_bytes = @intCast(@min(e.pos - pro_before, 65535));

    var prev_fall = false;
    for (0..ctx.n) |k| {
        if (k > 0 and prev_fall and join[k]) {
            charge(&e, @as(u64, e.ret_pending));
            e.ret_pending = 0;
        }
        e.close(); // end of case k
        e.link_call = link != null and k + 1 == u;
        const op_before = e.pos;
        emitInsn(&e, &ctx, k);
        noteOpSize(ctx.ins(k).op, e.pos - op_before);
        e.link_call = false;
        prev_fall = e.falls;
    }
    e.close(); // loop (fallthrough from the last case leaves it)
    materialize(&e);
    if (m1) |p| {
        if (v < p.n) {
            handBack(&e, p.pc +% p.ins[v].off, kind_prefix);
        } else {
            charge(&e, @as(u64, e.ret_pending));
            e.k64(p.pc +% p.ins[v - 1].off +% p.ins[v - 1].len);
            e.set(l_npc);
            e.k64(kind_done);
            e.set(l_kind);
            e.brExit();
        }
    } else if (u < entry.n) {
        handBack(&e, entry.pc +% entry.ins[u].off, kind_prefix);
    } else {
        charge(&e, @as(u64, e.ret_pending));
        e.k64(entry.pc +% entry.ins[u - 1].off +% entry.ins[u - 1].len);
        e.set(l_npc);
        e.k64(kind_done);
        e.set(l_kind);
        e.brExit();
    }
    e.close(); // exit block
    const epi_before = e.pos;

    for (0..16) |i| {
        if (gprs_w & (@as(u16, 1) << @intCast(i)) == 0) continue;
        e.get(l_x);
        e.get(gprLocal(@intCast(i)));
        e.mem(W.i64_store, 3, gprOff(@intCast(i)));
    }
    if (simd_ok and (xmm_r | xmm_w) != 0) {
        var xi: usize = 0;
        while (xi < 16) : (xi += 1) {
            if (xmm_w & (@as(u16, 1) << @intCast(xi)) != 0) setXmm(&e, @intCast(xi));
        }
    }
    if (simd_ok and (ymm_r | ymm_w) != 0) {
        var yi: usize = 0;
        while (yi < 16) : (yi += 1) {
            if (ymm_w & (@as(u16, 1) << @intCast(yi)) != 0) setYmm(&e, @intCast(yi));
        }
    }
    if (simd_ok and k_w != 0) {
        var ki: u3 = 0;
        while (true) {
            if (k_w & (@as(u8, 1) << ki) != 0) setK(&e, ki);
            if (ki == 7) break;
            ki += 1;
        }
    }
    if (flags_write) {
        e.get(l_x);
        e.get(l_flags);
        e.op(W.i32_wrap);
        e.mem(W.i32_store, 2, reg_eflags);
    }
    e.get(l_x);
    e.get(l_npc);
    e.mem(W.i64_store, 3, reg_rip);
    e.get(l_ret);
    e.k64(8);
    e.op(W.i64_shl);
    e.get(l_kind);
    e.op(W.i64_or);
    e.op(W.end);
    mc.epi_bytes = @intCast(@min(e.pos - epi_before, 65535));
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
    var lp: ?@TypeOf(entry) = null;
    var v: usize = 0;
    if (entry.link != 0 and u == entry.n and linkTarget(entry) != null) {
        const p: @TypeOf(entry) = @ptrFromInt(entry.link);
        if ((linkPrefix(p) orelse 0) == entry.link_len and entry.link_len != 0) {
            lp = p;
            v = entry.link_len;
        }
    }
    var mc: ModuleCost = .{};
    const len = emitModule(entry, u, lp, v, &mc) orelse {
        m.warm = 0;
        stats.compile_fails += 1;
        return false;
    };
    const slot = allocSlot(m);
    if (kw_host_jit_compile(&buf, len, tableSlot(slot), 1) < 0) {
        owner[slot] = 0;
        m.slot = 0;
        m.warm = 0;
        stats.compile_fails += 1;
        return false;
    }
    m.slot = @intCast(slot + 1);
    m.len = @intCast(u + v);
    m.link = if (lp != null) entry.link else 0;
    m.link_jid = if (lp != null) entry.link_jid else 0;
    m.link_epoch = if (lp != null) entry.link_epoch else 0;
    m.link_len = @intCast(v);
    m.pro_bytes = mc.pro_bytes;
    m.epi_bytes = mc.epi_bytes;
    m.gpr_load = mc.gpr_load;
    m.gpr_store = mc.gpr_store;
    m.xmm_load = mc.xmm_load;
    m.xmm_store = mc.xmm_store;
    m.store_save = mc.store_save;
    m.cost_flags = (if (mc.flags_load) @as(u8, 1) else 0) |
        (if (mc.flags_store) @as(u8, 2) else 0) |
        (if (mc.fs) @as(u8, 4) else 0) |
        (if (mc.gs) @as(u8, 8) else 0);
    m.warm = 0;
    stats.modules += 1;
    stats.translated_insns += u + v;
    if (lp != null) stats.links += 1;
    return true;
}

// ---- SIMD readiness probe --------------------------------------------------------
//
// A self-contained module that declares one v128 local, uses v128.const /
// v128.xor / i32x4.extract_lane, and returns lane 0 (0x11223344). It is
// compiled through the host path and invoked once, proving the host accepts
// v128 and that the emitter can declare/use it without touching the integer
// module ABI. No guest SSE op is translated yet.

var probe_meta: Meta = .{};

fn emitSimdProbe() ?usize {
    var e: Emit = .{};
    e.ops(&.{ 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 });
    // type 0: (i64 i64 i64 i64) -> i64
    e.ops(&.{ 0x01, 0x09, 0x01, 0x60, 0x04, W.i64_t, W.i64_t, W.i64_t, W.i64_t, 0x01, W.i64_t });
    e.ops(&.{ 0x03, 0x02, 0x01, 0x00 });
    e.ops(&.{ 0x07, 0x05, 0x01, 0x01, 'f', 0x00, 0x00 });
    e.op(0x0a);
    const code_sec = e.reserve();
    e.uleb(1);
    const body = e.reserve();
    // The guest local layout: 32 i64 (4..35), 1 i32 (36), then the 16
    // reserved v128 locals (37..52). Use XMM0 at 37.
    e.ops(&.{ 0x03, n_i64_locals, W.i64_t, 0x01, W.i32_t, n_xmm + 1, W.v128_t });
    // f(cpu = 0) returns 0 at once (host compile contract).
    e.get(1);
    e.op(W.i64_eqz);
    e.open(W.@"if", W.void_t);
    e.k64(0);
    e.op(W.@"return");
    e.close();
    // local 4 = { 0x11223344, 0, 0, 0 }
    e.simd(0x0c);
    e.ops(&.{ 0x44, 0x33, 0x22, 0x11, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
    e.set(l_xmm0);
    // zero ^ local4, extract lane 0
    e.simd(0x0c);
    e.ops(&.{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
    e.get(l_xmm0);
    e.simd(0x51); // v128.xor
    e.simd(0x1b); // i32x4.extract_lane
    e.op(0x00);
    e.op(W.i64_ext_u);
    e.op(W.end);
    e.patch(body);
    e.patch(code_sec);
    if (!e.ok) return null;
    return e.pos;
}

fn simdProbe() u64 {
    if (!enabled or !available or !simd_ok) return 0;
    const len = emitSimdProbe() orelse return 0;
    const slot = allocSlot(&probe_meta);
    if (kw_host_jit_compile(&buf, len, tableSlot(slot), 1) < 0) {
        owner[slot] = 0;
        return 0;
    }
    probe_meta.slot = @intCast(slot + 1);
    const r = pool[slot](0, 1, 0, 0);
    drop(&probe_meta);
    return r;
}

fn scalarEnableExport(v: u32) callconv(.c) void {
    scalar_float_jit = v != 0;
}

fn simdProbeExport() callconv(.c) u64 {
    init();
    return simdProbe();
}
