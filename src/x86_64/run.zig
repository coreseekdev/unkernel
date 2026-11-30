// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! The C ABI of include/kw_emu.h (x86-64), the reference run loop
//! (`runRef`: one instruction at a time through decode.zig and exec.zig,
//! the semantic oracle) and the decoded basic-block tier (`run`: cached
//! stateless Insns, validated by the raw bytes at the host address). The
//! wasm JIT is the next tier (HANDOFF.md phase 4). struct kw_cpu, the
//! Sv48-format page-table walker, the TLBs and the flushes are kwemu.Cpu
//! (src/emu/kwemu.zig).

const std = @import("std");
const builtin = @import("builtin");
const core = @import("../cpu/core.zig");
const kwemu = @import("../emu/kwemu.zig");
const c = @import("common.zig");
const decode = @import("decode.zig");
const Op = decode.Op;
const exec = @import("exec.zig");
const xstate = @import("state.zig");
const jit = @import("jit.zig");
const kw_h = @import("kw_h");
const options = @import("kwemu_options");

pub const Regs = c.Regs;
const Cpu = kwemu.Cpu;

/// Poll *irq_pending at least this often (instructions) on straight-line
/// code.
const poll_every = 64;

comptime {
    // Layout must match struct kw_regs in include/kw_emu.h when built with
    // KW_USER_ISA_X86_64.
    const H = kw_h.struct_kw_regs;
    std.debug.assert(@sizeOf(Regs) == @sizeOf(H));
    std.debug.assert(@alignOf(Regs) == 16 and @alignOf(H) == 16);
    for (.{ "r15", "r14", "r13", "r12", "rbp", "rbx", "r11", "r10", "r9", "r8", "rax", "rcx", "rdx", "rsi", "rdi", "orig_rax", "rip", "cs", "eflags", "rsp", "ss", "fs_base", "gs_base", "ds", "es", "fs", "gs" }, .{
        0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168, 176, 184, 192, 200, 208,
    }) |f, off| {
        std.debug.assert(@offsetOf(Regs, f) == @offsetOf(H, f));
        std.debug.assert(@offsetOf(Regs, f) == off);
    }
    std.debug.assert(@offsetOf(Regs, "xmm") == 224);
    std.debug.assert(@offsetOf(Regs, "x87") == 480);
    std.debug.assert(@offsetOf(Regs, "fcw") == 608);
    std.debug.assert(@offsetOf(Regs, "fsw") == 610);
    std.debug.assert(@offsetOf(Regs, "ftw") == 612);
    std.debug.assert(@offsetOf(Regs, "fop") == 614);
    std.debug.assert(@offsetOf(Regs, "fip") == 616);
    std.debug.assert(@offsetOf(Regs, "fdp") == 624);
    std.debug.assert(@offsetOf(Regs, "ymm_hi") == 640);
    for (.{ "ymm_hi", "zmm_hi256", "zmm_hi384", "zmm16_lo", "zmm16_hi", "k" }) |f| {
        std.debug.assert(@offsetOf(Regs, f) == @offsetOf(H, f));
    }
    std.debug.assert(@offsetOf(Regs, "zmm_hi256") == 896);
    std.debug.assert(@offsetOf(Regs, "zmm_hi384") == 1408);
    std.debug.assert(@offsetOf(Regs, "zmm16_lo") == 1920);
    std.debug.assert(@offsetOf(Regs, "zmm16_hi") == 2176);
    std.debug.assert(@offsetOf(Regs, "k") == 2432);
    std.debug.assert(@sizeOf(Regs) == 2496);
    std.debug.assert(kw_h.KW_ABI_VERSION == kwemu.abi_version);
}

fn event(cpu: *Cpu, kind: core.Kind, access: u32, addr: u64, insn: u64) u32 {
    cpu.ev = .{ .kind = @intFromEnum(kind), .access = access, .addr = addr, .insn = insn };
    return @intFromEnum(kind);
}

pub fn run(cpu: *Cpu, regs: *Regs) u32 {
    // The block cache is a single global table; SMP builds keep the
    // reference loop until it is per-CPU.
    if (core.smp) return runRef(cpu, regs);
    return runDecoded(cpu, regs);
}

// ---- decoded-op tier ------------------------------------------------------------
//
// A decoded basic-block cache. A block is up to 24 instructions in one page,
// decoded into stateless `Insn`s (the decoder no longer computes an absolute
// effective address; `eaOf` reads base/index at execution). A hit is trusted
// while the exec-TLB generation of the block's page is the one it was
// decoded under, and only a changed generation (a store into decoded code, a
// flush, a remap) makes it compare the raw bytes at the host address; then a
// changed block is decoded again. Conditional branches do not end a
// block: a taken branch to another instruction of the block re-enters it in
// place, so a loop runs in one cached block instead of a lookup and a
// validation per iteration. Only calls, returns and indirect/unconditional
// jumps leave it (an unconditional jump may still loop back in).
//
// This is the decoded-op tier (HANDOFF phase 4), not the wasm JIT. The cache
// is a module global, 2-way with 1024 sets; it is safe across CPUs and
// address spaces because a hit needs the same pc, host address, exec
// generation and cache epoch (`kwemu.resetCache` bumps the epoch). SMP builds
// fall back to the reference loop until the cache is made per-CPU.

const block_insns = 24;
/// Sets and ways of the decoded-block cache (4 MiB of BEntry: it is a
/// module global; zeroed entries are unused). Two ways keep two hot blocks
/// whose pcs share a set from evicting each other.
const block_sets = 8192;
const block_ways = 2;
const BIns = struct {
    /// Offset of the instruction from the block's first byte.
    off: u16 = 0,
    len: u8 = 0,
    raw: u64 = 0,
    /// Bytes 8..len-1 of an instruction longer than 8 bytes.
    raw2: u64 = 0,
    ins: decode.Insn = .{},
};
const BEntry = struct {
    pc: u64 = 0,
    host: u64 = 0,
    /// Exec-TLB generation of `pc`'s page when this entry was decoded or
    /// last revalidated (never 0 for a valid entry), and the cache epoch
    /// (`x86_64.state.bcache_epoch`): a hit needs both unchanged.
    tgen: u64 = 0,
    epoch: u64 = 0,
    n: u8 = 0,
    mask: u64 = 0,
    valid: bool = false,
    /// Unique decode id (a re-decode gets a new one; a linked module uses it
    /// to notice that its second block changed).
    jid: u32 = 0,
    /// Candidate linked block for the next compile (jit.zig): BEntry
    /// pointer, its decode id, and the translated prefix length.
    link: usize = 0,
    link_jid: u32 = 0,
    link_len: u8 = 0,
    link_epoch: u64 = 0,
    /// First link's target pc (the second-edge destination), 0 = none.
    link_t2: u64 = 0,
    /// Per-member hotness sample (first `jit.hit_sample` entries/exits).
    hits: u32 = 0,
    exits: u32 = 0,
    edge2: u32 = 0,
    edge2_hot: bool = false,
    sampled: bool = false,
    /// Leading op has no translated prefix (compile u == 0), cached for
    /// the interpretation ledger so the hot loop does not re-run the
    /// `supported` switch on every entry.
    lead: bool = false,
    /// `-Dx86-64-jit`: compiled module slot / countdown (jit.zig).
    jx: jit.Meta = .{},
    ins: [block_insns]BIns = @splat(.{}),
};
var bcache: [block_sets * block_ways]BEntry = @splat(std.mem.zeroes(BEntry));
/// Decoded fallback instructions (a first instruction that cannot enter a
/// block, usually because it crosses a page). `code_epoch` covers any code
/// rewrite or remap, so the decoded form is valid while it is unchanged.
const micro_n = 512;
const Micro = struct { pc: u64 = 0, epoch: u64 = 0, ins: decode.Insn = .{} };
var micro: [micro_n]Micro = @splat(.{});
var jid_seq: u32 = 0;
fn nextJid() u32 {
    jid_seq +%= 1;
    if (jid_seq == 0) jid_seq = 1;
    return jid_seq;
}
/// Per set: the way a new block replaces (bumped on every replacement).
var bvictim: [block_sets]u1 = @splat(0);

/// Index of way 0 of pc's set (way 1 follows it).
inline fn bIndex(pc: u64) usize {
    return @intCast((((pc >> 1) ^ (pc >> 13)) & (block_sets - 1)) * block_ways);
}

fn rawMatch(host: u64, raw: u64, raw2: u64, len: u8) bool {
    const mask: u64 = if (len >= 8) 0xffff_ffff_ffff_ffff else (@as(u64, 1) << @intCast(len * 8)) - 1;
    // An 8-byte read would leave the page in its last bytes (a block may end
    // there: decode only refuses an instruction that itself crosses the
    // page). Read exactly len bytes then, so those blocks are cached too
    // instead of falling back to the one-instruction path on every entry.
    if (len > 8 or (host & 4095) + 8 > 4096) {
        var lo: u64 = 0;
        var hi: u64 = 0;
        var i: u8 = 0;
        while (i < len) : (i += 1) {
            const b = Cpu.hostRead(u8, host + i);
            if (i < 8) lo |= @as(u64, b) << @intCast(i * 8) else hi |= @as(u64, b) << @intCast((i - 8) * 8);
        }
        if (((lo ^ raw) & mask) != 0) return false;
        if (len > 8) {
            const hmask: u64 = if (len == 16) 0xffff_ffff_ffff_ffff else (@as(u64, 1) << @intCast((len - 8) * 8)) - 1;
            if (((hi ^ raw2) & hmask) != 0) return false;
        }
        return true;
    }
    const cur: u64 = switch (len) {
        1 => Cpu.hostRead(u8, host),
        2 => Cpu.hostRead(u16, host),
        3 => Cpu.hostRead(u16, host) | (@as(u64, Cpu.hostRead(u8, host + 2)) << 16),
        4 => Cpu.hostRead(u32, host),
        else => Cpu.hostRead(u64, host), // len 5..8, inside the page
    };
    return ((cur ^ raw) & mask) == 0;
}

fn blockGet(cpu: *Cpu, pc: u64, host: u64, gen: u64) ?*BEntry {
    const set = bIndex(pc);
    for (0..block_ways) |w| {
        const e = &bcache[set + w];
        if (!e.valid or e.pc != pc or e.host != host or e.n == 0 or e.epoch != xstate.bcache_epoch) continue;
        // Trusted while the exec mapping of the block's page is the one it
        // was decoded under: any store into decoded code retires the
        // generation (kwemu's `codeStore`), and so does a flush or remap.
        // Only then is the raw instruction bytes check needed (as the A64
        // tier's revalidation).
        if (e.tgen == gen) return e;
        var off: u64 = 0;
        for (e.ins[0..@as(usize, e.n)]) |*bi| {
            if (!rawMatch(host + off, bi.raw, bi.raw2, bi.len)) {
                e.valid = false;
                break;
            }
            off += bi.len;
        } else {
            e.tgen = gen;
            cpu.markCode(host & ~@as(u64, 4095), e.mask);
            return e;
        }
    }
    return null;
}

/// A conditional branch does not end a block: both its fallthrough (the
/// next instruction) and, when the target is inside the block, its taken
/// path keep running here, so a loop is one cached block instead of a
/// lookup and a revalidation per iteration. Calls, returns and the
/// unconditional jump end the block; the jump can still loop back into it.
fn endsBlock(op: Op) bool {
    return switch (op) {
        .jmp, .call, .ret, .syscall, .int3, .ud2, .hlt, .int_n => true,
        else => false,
    };
}

/// A direct branch whose target may be another instruction of the same
/// block (indirect jumps and returns have arbitrary targets).
fn followsInBlock(op: Op) bool {
    return switch (op) {
        .jmp, .jcc, .loopne, .loope, .loop, .jrcxz => true,
        else => false,
    };
}

fn blockDecode(s: c.St, pc: u64, host: u64, gen: u64) ?*BEntry {
    const set = bIndex(pc);
    const e0 = &bcache[set];
    const e1 = &bcache[set + 1];
    const way: usize = if (!e0.valid or e0.epoch != xstate.bcache_epoch or e0.pc == pc)
        0
    else if (!e1.valid or e1.epoch != xstate.bcache_epoch or e1.pc == pc)
        1
    else replace: {
        const v = &bvictim[set / block_ways];
        const w = v.*;
        v.* ^= 1;
        break :replace w;
    };
    const e = &bcache[set + way];
    if (e.jx.slot != 0) jit.drop(&e.jx);
    var n: usize = 0;
    var cur = pc;
    var local: decode.Insn = undefined;
    while (n < block_insns) {
        const off = cur & 4095;
        s.r.rip = cur; // decode.one starts at r.rip
        decode.one(s, &local) catch break;
        if (local.len == 0 or local.len > 15) break;
        if (off + local.len > 4096) break;
        var raw2: u64 = 0;
        if (local.len > 8) {
            const ih = host + (cur - pc);
            var j: u8 = 8;
            while (j < local.len) : (j += 1) {
                raw2 |= @as(u64, Cpu.hostRead(u8, ih + j)) << @intCast((j - 8) * 8);
            }
        }
        e.ins[n] = .{ .off = @intCast(cur - pc), .len = local.len, .raw = local.raw, .raw2 = raw2, .ins = local };
        n += 1;
        cur +%= local.len;
        if (endsBlock(local.op) or (cur & 4095) == 0) break;
    }
    if (n == 0) {
        // The victim's module was already dropped above. The entry's own
        // instruction bytes were not touched (the loop wrote nothing), so
        // re-arm it: without this the hot block stays valid with slot == 0
        // and warm == 0 and is interpreted forever.
        if (comptime jit.enabled) e.jx = .{ .warm = 1 };
        return null;
    }
    const first = (pc & 4095) >> 6;
    const last = ((cur - 1) & 4095) >> 6;
    var mask: u64 = 0;
    var ch = first;
    while (ch <= last) : (ch += 1) mask |= @as(u64, 1) << @intCast(ch);
    s.m.markCode(host & ~@as(u64, 4095), mask);
    e.pc = pc;
    e.host = host;
    e.tgen = gen;
    e.epoch = xstate.bcache_epoch;
    e.n = @intCast(n);
    e.mask = mask;
    e.valid = true;
    e.jid = nextJid();
    e.link = 0;
    e.link_jid = 0;
    e.link_len = 0;
    e.link_t2 = 0;
    e.hits = 0;
    e.exits = 0;
    e.edge2 = 0;
    e.edge2_hot = false;
    e.sampled = false;
    if (comptime jit.enabled) {
        e.lead = !jit.supported(&e.ins[0].ins);
        if (e.lead) {
            jit.noteLeadBlock(e.ins[0].ins.op);
            if (e.ins[0].ins.op == .sse) jit.noteLeadSseBlock(e.ins[0].ins.sse);
        }
        const w = jit.warmStart();
        jit.noteDecode(w);
        e.jx = .{ .warm = w };
    }
    return e;
}

/// If `be` ends in a direct call or jmp, find the cached target block and
/// ask the JIT for a supported prefix. Fills the BEntry's link candidate
/// for the next compile; never decodes a block (so it cannot evict `be`).
fn prepareLink(cpu: *Cpu, be: *BEntry) void {
    be.link = 0;
    be.link_jid = 0;
    be.link_len = 0;
    be.link_epoch = xstate.code_epoch;
    const target = jit.linkTarget(be) orelse return;
    if (target == be.pc) return;
    const ea = cpu.execHostGen(target) catch return;
    const p = blockGet(cpu, target, ea.host, ea.gen) orelse return;
    const v = jit.linkPrefix(p) orelse return;
    be.link = @intFromPtr(p);
    be.link_jid = p.jid;
    be.link_len = @intCast(v);
    be.link_epoch = xstate.code_epoch;
    be.link_t2 = jit.linkTarget(p) orelse 0;
}

pub fn runDecoded(cpu: *Cpu, regs: *Regs) u32 {
    const start = cpu.budget;
    var left = start;
    const icount0 = cpu.icount;
    // JIT coverage: instructions retired by compiled code in this call.
    var compiled: u64 = 0;
    // Exact retired count independent of `left`: a compiled module may
    // retire more than the remaining slice and `left -| retired` saturates.
    // Count what actually retired instead of assuming it fits the slice.
    var executed: u64 = 0;
    defer {
        cpu.budget = left;
        cpu.icount = icount0 +% executed;
        if (comptime jit.enabled) jit.endRun(executed, compiled);
    }
    const irq = cpu.irq_pending;
    if (irq) |p| if (p.* != 0) return stopEvent(cpu, .interrupt, .entry, regs.rip);
    const h = &cpu.priv.hart;
    var s: c.St = .{ .r = regs, .h = h, .m = cpu };
    var since_poll: u32 = 0;
    while (true) {
        if (left == 0) return stopEvent(cpu, .budget, .decoded, regs.rip);
        const ipc = regs.rip;
        const ea = cpu.execHostGen(ipc) catch {
            cpu.priv.smc = 0;
            return event(cpu, .fault, cpu.priv.fault_access, cpu.priv.fault_addr, 0);
        };
        const host = ea.host;
        var entry = blockGet(cpu, ipc, host, ea.gen);
        if (entry == null) entry = blockDecode(s, ipc, host, ea.gen);
        if (entry) |be| {
            if (comptime jit.enabled) {
                // A compiled module with a linked block must revalidate that
                // block: its exec-TLB entry may have been evicted (the block
                // itself is still fine) or its bytes/decoding may have
                // changed. blockGet revalidates the raw bytes and updates
                // the generation; a changed decode id drops the module.
                if (be.jx.slot != 0 and be.jx.link != 0 and be.jx.link_epoch != xstate.code_epoch) {
                    // Code was written, a range was unmapped/reprotected or
                    // the cache was reset since this module was emitted:
                    // revalidate the linked block once, then trust it until
                    // the epoch changes again. The inlined callee is a copy of
                    // its instructions, so a block-table slot being reused
                    // (or its TLB entry evicted) does not matter.
                    const l: *BEntry = @ptrFromInt(be.jx.link);
                    var ok = false;
                    if (cpu.execHostGen(l.pc)) |la| {
                        if (blockGet(cpu, l.pc, la.host, la.gen)) |q| {
                            ok = q == l and q.jid == be.jx.link_jid;
                        }
                    } else |_| {}
                    if (ok) {
                        be.jx.link_epoch = xstate.code_epoch;
                    } else {
                        jit.drop(&be.jx);
                        be.jx.warm = 1;
                    }
                }
                if (be.jx.slot == 0) prepareLink(cpu, be);
                if (jit.maybeEnter(cpu, regs, be, left)) |r| {
                    const kind: u8 = @truncate(r & 0xff);
                    const retired: u64 = r >> 8;
                    jit.noteSampleExit(be, kind, regs.rip);
                    left = left -| retired;
                    executed += retired;
                    if (comptime jit.enabled) {
                        compiled += retired;
                        jit.noteCompiled(retired);
                    }
                    if (kind == jit.kind_prefix or kind >= jit.kind_hb_read) {
                        // Handed back before an op at regs.rip: the
                        // interpreter (or a new block) continues there.
                        if (kind == jit.kind_prefix) jit.notePrefix(be);
                        jit.noteHandback(kind);
                        jit.handback(regs.rip);
                        continue;
                    }
                    if (kind == jit.kind_stop) {
                        const pending = if (irq) |p| p.* != 0 else false;
                        jit.noteStop(pending);
                        if (pending) return stopEvent(cpu, .interrupt, .compiled, regs.rip);
                        if (left == 0) return stopEvent(cpu, .budget, .compiled, regs.rip);
                        continue;
                    }
                    if (irq) |p| if (p.* != 0) return stopEvent(cpu, .interrupt, .compiled, regs.rip);
                    continue;
                }
            }
            var k: usize = 0;
            var brk = false;
            var n_exec: u64 = 0;
            const lead = if (comptime jit.enabled) be.lead else false;
            // Classify why this entry is interpreted. `maybeEnter` already
            // declined, so slot==0 means warm/cold or parked; slot!=0 means
            // the slice was too small or a hand-back skipped entry.
            const why: u8 = if (comptime jit.enabled) blk: {
                if (be.jx.slot != 0) break :blk 3;
                if (be.lead) break :blk 2;
                if (be.jx.warm > 0) break :blk 0;
                break :blk 1;
            } else 0;
            if (lead) jit.noteLeadEntry(be.ins[0].ins.op);
            while (k < be.n) {
                const bi = &be.ins[k];
                const at = be.pc + bi.off;
                if (left == 0) {
                    regs.rip = at;
                    if (comptime jit.enabled) jit.noteWhy(why, n_exec);
                    return stopEvent(cpu, .budget, .decoded, at);
                }
                s.icount = icount0 +% executed;
                if (comptime jit.enabled) {
                    jit.noteInterp(bi.ins.op);
                    if (lead) {
                        jit.noteLeadInsn(be.ins[0].ins.op);
                        if (be.ins[0].ins.op == .sse) jit.noteLeadSseInsn(be.ins[0].ins.sse);
                    }
                }
                regs.rip = at +% bi.len;
                const e = exec.one(s, &bi.ins) catch {
                    regs.rip = at;
                    cpu.priv.smc = 0;
                    return event(cpu, .fault, cpu.priv.fault_access, cpu.priv.fault_addr, 0);
                };
                const wrote_code = cpu.priv.smc != 0;
                if (wrote_code) cpu.priv.smc = 0;
                switch (e) {
                    .next => {
                        left -= 1;
                        executed += 1;
                        n_exec += 1;
                        since_poll += 1;
                        if (wrote_code) {
                            brk = true;
                        } else {
                            k += 1;
                            if (since_poll < poll_every) continue;
                        }
                    },
                    .jump => {
                        left -= 1;
                        executed += 1;
                        n_exec += 1;
                        if (!wrote_code and followsInBlock(bi.ins.op)) {
                            const toff = regs.rip -% be.pc;
                            var j: usize = 0;
                            while (j < be.n and be.ins[j].off != toff) : (j += 1) {}
                            if (j < be.n) {
                                k = j;
                                since_poll = 0;
                                if (irq) |p| if (p.* != 0) {
                                    return stopEvent(cpu, .interrupt, .decoded, regs.rip);
                                };
                                continue;
                            }
                        }
                        brk = true;
                    },
                    .trap => {
                        if (h.trap == .syscall) {
                            left -= 1; // SYSCALL retires; rip is already past it
                            executed += 1;
                            n_exec += 1;
                            if (comptime jit.enabled) jit.noteWhy(why, n_exec);
                            return event(cpu, .syscall, 0, 0, 0);
                        }
                        regs.rip = at;
                        return switch (h.trap) {
                            .breakpoint => event(cpu, .breakpoint, 0, at, h.trap_val),
                            .misaligned => event(cpu, .misaligned, 0, h.trap_val, 0),
                            .divide => event(cpu, .divide, 0, at, h.trap_val),
                            else => event(cpu, .illegal, 0, at, h.trap_val),
                        };
                    },
                }
                since_poll = 0;
                if (irq) |p| if (p.* != 0) {
                    return stopEvent(cpu, .interrupt, .decoded, at);
                };
                if (brk) break;
            }
            if (comptime jit.enabled) jit.noteWhy(why, n_exec);
            continue;
        }
        // The first instruction could not be cached (long, straddling or a
        // decode fault): run it alone, exactly as the reference loop does.
        var local: decode.Insn = undefined;
        const mi = &micro[@intCast(((ipc >> 2) ^ (ipc >> 13)) & (micro_n - 1))];
        if (mi.pc == ipc and mi.epoch == xstate.code_epoch) {
            local = mi.ins;
        } else {
            decode.one(s, &local) catch |err| switch (err) {
                error.PageFault => {
                    cpu.priv.smc = 0;
                    return event(cpu, .fault, cpu.priv.fault_access, cpu.priv.fault_addr, 0);
                },
                error.Illegal => {
                    regs.rip = ipc;
                    return event(cpu, .illegal, 0, ipc, h.trap_val);
                },
            };
            mi.* = .{ .pc = ipc, .epoch = xstate.code_epoch, .ins = local };
        }
        if ((ipc & 4095) + local.len > 4096) {
            cpu.probe(ipc +% local.len - 1, .exec) catch {
                cpu.priv.smc = 0;
                return event(cpu, .fault, cpu.priv.fault_access, cpu.priv.fault_addr, 0);
            };
        }
        s.icount = icount0 +% executed;
        if (comptime jit.enabled) jit.noteInterp(local.op);
        regs.rip = ipc +% local.len;
        const e = exec.one(s, &local) catch {
            regs.rip = ipc;
            cpu.priv.smc = 0;
            return event(cpu, .fault, cpu.priv.fault_access, cpu.priv.fault_addr, 0);
        };
        cpu.priv.smc = 0;
        if (comptime jit.enabled) jit.noteWhy(4, 1);
        switch (e) {
            .next => {
                left -= 1;
                executed += 1;
                since_poll += 1;
                if (since_poll < poll_every) continue;
            },
            .jump => {
                left -= 1;
                executed += 1;
            },
            .trap => {
                if (h.trap == .syscall) {
                    left -= 1;
                    executed += 1;
                    return event(cpu, .syscall, 0, 0, 0);
                }
                regs.rip = ipc;
                return switch (h.trap) {
                    .breakpoint => event(cpu, .breakpoint, 0, ipc, h.trap_val),
                    .misaligned => event(cpu, .misaligned, 0, h.trap_val, 0),
                    .divide => event(cpu, .divide, 0, ipc, h.trap_val),
                    else => event(cpu, .illegal, 0, ipc, h.trap_val),
                };
            },
        }
        since_poll = 0;
        if (irq) |p| if (p.* != 0) return stopEvent(cpu, .interrupt, .decoded, ipc);
    }
}

pub fn runRef(cpu: *Cpu, regs: *Regs) u32 {
    const start = cpu.budget;
    var left = start;
    const icount0 = cpu.icount;
    defer {
        cpu.budget = left;
        cpu.icount = icount0 +% (start - left);
    }
    const irq = cpu.irq_pending;
    if (irq) |p| if (p.* != 0) return stopEvent(cpu, .interrupt, .entry, regs.rip);
    const h = &cpu.priv.hart;
    var s: c.St = .{ .r = regs, .h = h, .m = cpu };
    var since_poll: u32 = 0;
    while (true) {
        if (left == 0) return stopEvent(cpu, .budget, .budget, regs.rip);
        const ipc = regs.rip;
        // RDTSC and the counter read see the instructions retired so far.
        s.icount = icount0 +% (start - left);
        // Instruction fetch is an exec access: a non-executable page faults
        // here even though the decoder reads the bytes through the data
        // path (an instruction may straddle into the next page).
        cpu.probe(ipc, .exec) catch {
            cpu.priv.smc = 0;
            return event(cpu, .fault, cpu.priv.fault_access, cpu.priv.fault_addr, 0);
        };
        var ins: decode.Insn = undefined;
        decode.one(s, &ins) catch |err| switch (err) {
            error.PageFault => {
                cpu.priv.smc = 0;
                return event(cpu, .fault, cpu.priv.fault_access, cpu.priv.fault_addr, 0);
            },
            error.Illegal => {
                regs.rip = ipc;
                return event(cpu, .illegal, 0, ipc, h.trap_val);
            },
        };
        if ((ipc & 4095) + ins.len > 4096) {
            cpu.probe(ipc +% ins.len - 1, .exec) catch {
                cpu.priv.smc = 0;
                return event(cpu, .fault, cpu.priv.fault_access, cpu.priv.fault_addr, 0);
            };
        }
        regs.rip = ipc +% ins.len;
        const e = exec.one(s, &ins) catch {
            regs.rip = ipc;
            cpu.priv.smc = 0;
            return event(cpu, .fault, cpu.priv.fault_access, cpu.priv.fault_addr, 0);
        };
        cpu.priv.smc = 0;
        switch (e) {
            .next => {
                left -= 1;
                since_poll += 1;
                if (since_poll < poll_every) continue;
            },
            .jump => left -= 1,
            .trap => {
                if (h.trap == .syscall) {
                    left -= 1; // SYSCALL retires; rip is already past it
                    return event(cpu, .syscall, 0, 0, 0);
                }
                regs.rip = ipc;
                return switch (h.trap) {
                    .breakpoint => event(cpu, .breakpoint, 0, ipc, h.trap_val),
                    .misaligned => event(cpu, .misaligned, 0, h.trap_val, 0),
                    .divide => event(cpu, .divide, 0, ipc, h.trap_val),
                    else => event(cpu, .illegal, 0, ipc, h.trap_val),
                };
            },
        }
        since_poll = 0;
        if (irq) |p| if (p.* != 0) return stopEvent(cpu, .interrupt, .reference, ipc);
    }
}

pub const StopTier = enum(u32) { none = 0, entry = 1, reference = 2, decoded = 3, compiled = 4, budget = 5 };

pub fn stopEvent(cpu: *Cpu, kind: core.Kind, tier: StopTier, block_pc: u64) u32 {
    cpu.priv.x86_64.stop_tier = @intFromEnum(tier);
    cpu.priv.x86_64.stop_block = block_pc;
    return event(cpu, kind, 0, 0, 0);
}

pub fn cpuInit(cpu: *Cpu) void {
    kwemu.cpuInit(cpu);
    cpu.priv.x86_64.xcr0 = 0xe7; // x87|SSE|AVX|opmask|ZMM_Hi256|Hi16_ZMM
    if (comptime jit.enabled) {
        jit.releaseAll();
        jit.init();
    }
}

pub fn setIsa(cpu: *Cpu, isa: u64) u64 {
    cpu.priv.x86_64.isa = isa;
    if (comptime jit.enabled) jit.releaseAll();
    cpu.resetCache();
    return cpu.priv.x86_64.isa;
}

/// Export the C ABI (from the library root only, so the unit tests can link
/// the native archive without duplicate symbols).
pub fn exportAbi() void {
    @export(&kw_cpu_init, .{ .name = "kw_cpu_init" });
    @export(&kw_run, .{ .name = "kw_run" });
    @export(&kw_set_pgd, .{ .name = "kw_set_pgd" });
    @export(&kw_flush_tlb_all, .{ .name = "kw_flush_tlb_all" });
    @export(&kw_flush_tlb_range, .{ .name = "kw_flush_tlb_range" });
    @export(&kw_clear_reservation, .{ .name = "kw_clear_reservation" });
    @export(&kw_abi_version, .{ .name = "kw_abi_version" });
    @export(&kw_isa_supported, .{ .name = "kw_isa_supported" });
    @export(&kw_set_isa, .{ .name = "kw_set_isa" });
    @export(&kw_host_reset, .{ .name = "kw_host_reset" });
    @export(&kw_debug_run_ref, .{ .name = "kw_debug_run_ref" });
    @export(&kw_debug_last_stop, .{ .name = "kw_debug_last_stop" });
}

fn kw_debug_run_ref(cpu: *Cpu, regs: *Regs) callconv(.c) u32 {
    return runRef(cpu, regs);
}
fn kw_debug_last_stop(cpu: *Cpu, block: *u64) callconv(.c) u32 {
    block.* = cpu.priv.x86_64.stop_block;
    return cpu.priv.x86_64.stop_tier;
}

fn kw_cpu_init(cpu: *Cpu) callconv(.c) void {
    cpuInit(cpu);
}
fn kw_run(cpu: *Cpu, regs: *Regs) callconv(.c) u32 {
    return run(cpu, regs);
}
fn kw_set_pgd(cpu: *Cpu, pgd: u64) callconv(.c) void {
    kwemu.setPgd(cpu, pgd);
}
fn kw_flush_tlb_all(cpu: *Cpu) callconv(.c) void {
    cpu.flushAll();
}
fn kw_flush_tlb_range(cpu: *Cpu, start: u64, end: u64) callconv(.c) void {
    cpu.flushRange(start, end);
}
fn kw_clear_reservation(cpu: *Cpu) callconv(.c) void {
    kwemu.clearReservation(cpu);
}
fn kw_abi_version() callconv(.c) u32 {
    return kwemu.abi_version;
}
fn kw_isa_supported() callconv(.c) u64 {
    return 0;
}
fn kw_set_isa(cpu: *Cpu, isa: u64) callconv(.c) u64 {
    return setIsa(cpu, isa);
}
fn kw_host_reset(cpu: *Cpu) callconv(.c) void {
    kwemu.hostReset(cpu);
}
