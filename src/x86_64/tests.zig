// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! Unit tests of the x86-64 reference interpreter (native): instruction
//! semantics, flags, memory forms, SSE2, the system instructions and
//! precise faults. The differential guests (test/guest/x86_64 and
//! test/x86-64-test.mjs) cover the long tail against qemu-x86_64; add a
//! test here for anything a guest cannot reach or for an edge case the
//! compiler never emits.

const std = @import("std");
const t = std.testing;
const mach = @import("machine.zig");
const common = @import("common.zig");
const state = @import("state.zig");
const Machine = mach.Machine;

const EV_BUDGET = mach.EV_BUDGET;
const EV_SYSCALL = mach.EV_SYSCALL;
const EV_FAULT = mach.EV_FAULT;
const EV_ILLEGAL = mach.EV_ILLEGAL;
const EV_BREAKPOINT = mach.EV_BREAKPOINT;
const EV_MISALIGNED = mach.EV_MISALIGNED;
const EV_DIVIDE = mach.EV_DIVIDE;

/// syscall
const syscall = [_]u8{ 0x0f, 0x05 };
/// ud2
const ud2 = [_]u8{ 0x0f, 0x0b };

fn flags(m: *Machine) u64 {
    return m.regs.eflags;
}

test "x86_64: mov imm, add and syscall retire" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &([_]u8{
        0x48, 0xc7, 0xc0, 0x2a, 0, 0, 0, // mov rax, 42
        0x48, 0x83, 0xc0, 0x08, // add rax, 8
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 50), m.regs.rax);
    try t.expectEqual(@as(u64, 0x100d), m.regs.rip);
    try t.expectEqual(@as(u64, 3), m.cpu.icount);
}

test "x86_64: 8/16/32-bit writes zero-extend, 8-bit registers and REX" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &([_]u8{
        0x48, 0xb8, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, // mov rax, -1
        0xb0, 0x12, // mov al, 0x12
        0x66, 0xb8, 0x34, 0x12, // mov ax, 0x1234
        0xb8, 0x78, 0x56, 0x34, 0x12, // mov eax, 0x12345678
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 0x1234_5678), m.regs.rax);
}

test "x86_64: AH/CH/DH/BH without REX, SPL/BPL/SIL/DIL with REX" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &([_]u8{
        0x48, 0xb8, 0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, // mov rax, 0x7766554433221100
        0x48, 0xc7, 0xc4, 0x00, 0x01, 0x00, 0x00, // mov rsp, 0x100
        0xb4, 0xaa, // mov ah, 0xaa
        0x40, 0xb4, 0xbb, // rex mov spl, 0xbb
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 0x7766_5544_3322_aa00), m.regs.rax);
    try t.expectEqual(@as(u64, 0x1bb), m.regs.rsp);
}

test "x86_64: ALU flags (add/sub/cmp, CF, OF, ZF, SF, PF, AF)" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    // 0x7fffffff + 1: OF=1, SF=1, ZF=0, CF=0; then 1 - 1: ZF=1, CF=0.
    m.code(0x1000, &([_]u8{
        0xb8, 0xff, 0xff, 0xff, 0x7f, // mov eax, 0x7fffffff
        0x83, 0xc0, 0x01, // add eax, 1
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 0x8000_0000), m.regs.rax);
    try t.expect(flags(&m) & state.OF != 0);
    try t.expect(flags(&m) & state.SF != 0);
    try t.expect(flags(&m) & state.ZF == 0);
    try t.expect(flags(&m) & state.CF == 0);

    var n = try Machine.init(t.allocator);
    defer n.deinit();
    n.code(0x1000, &([_]u8{
        0x31, 0xc0, // xor eax,eax (ZF=1)
        0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
        0x83, 0xe8, 0x01, // sub eax, 1
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, n.run(100));
    try t.expectEqual(@as(u64, 0), n.regs.rax);
    try t.expect(flags(&n) & state.ZF != 0);
    try t.expect(flags(&n) & state.CF == 0);
    try t.expect(flags(&n) & state.OF == 0);
}

test "x86_64: add CF is the carry out of the operand width" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &([_]u8{
        0xb0, 0xff, // mov al, 0xff
        0x04, 0x01, // add al, 1
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 0), m.regs.rax & 0xff);
    try t.expect(flags(&m) & state.CF != 0);
    try t.expect(flags(&m) & state.ZF != 0);
    try t.expect(flags(&m) & state.OF == 0);

    var n = try Machine.init(t.allocator);
    defer n.deinit();
    n.code(0x1000, &([_]u8{
        0xb8, 0xff, 0xff, 0xff, 0xff, // mov eax, 0xffffffff
        0x83, 0xc0, 0x02, // add eax, 2
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, n.run(100));
    try t.expectEqual(@as(u64, 1), n.regs.rax);
    try t.expect(flags(&n) & state.CF != 0);
    try t.expect(flags(&n) & state.ZF == 0);
    try t.expect(flags(&n) & state.OF == 0);
}

test "x86_64: adc and sbb consume carry" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &([_]u8{
        0xf9, // stc
        0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
        0x83, 0xd0, 0x00, // adc eax, 0
        0x83, 0xd8, 0x00, // sbb eax, 0
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 2), m.regs.rax); // (1 + 1) - 0 = 2
}

test "x86_64: inc/dec preserve CF, neg/not" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &([_]u8{
        0xf9, // stc
        0xb8, 0xff, 0xff, 0xff, 0xff, // mov eax, 0xffffffff
        0xff, 0xc0, // inc eax -> 0, ZF=1, CF stays 1
        0xf7, 0xd8, // neg eax -> 0
        0xf7, 0xd0, // not eax -> 0xffffffff
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 0xffff_ffff), m.regs.rax);
    try t.expect(flags(&m) & state.CF == 0);
}

test "x86_64: inc/dec overflow at the signed edges" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &([_]u8{
        0xff, 0xc8, // dec eax
        0xff, 0xc0, // inc eax
        0x7e, 0x05, // jle +5 over the mov (glibc's memcmp length-0 tail: dec edx; jle)
        0xb8, 0x11, 0, 0, 0, // mov eax, 17 (skipped while ZF is set)
    } ++ syscall));

    // DEC 0 is not signed overflow, though the result 0xffffffff is negative:
    // the old a ^ res form set OF here, so `dec; jle` fell through.
    m.regs.rax = 0;
    try t.expectEqual(EV_BUDGET, m.run(1));
    try t.expectEqual(@as(u64, 0xffff_ffff), m.regs.rax);
    try t.expectEqual(@as(u64, 0), flags(&m) & state.OF);
    try t.expect(flags(&m) & state.SF != 0);

    // DEC of the minimum signed value is signed overflow.
    m.regs.rip = 0x1000;
    m.regs.rax = 0x8000_0000;
    try t.expectEqual(EV_BUDGET, m.run(1));
    try t.expectEqual(@as(u64, 0x7fff_ffff), m.regs.rax);
    try t.expect(flags(&m) & state.OF != 0);

    // INC into the sign bit is signed overflow; INC 0xffffffff is not.
    m.regs.rip = 0x1002;
    m.regs.rax = 0x7fff_ffff;
    try t.expectEqual(EV_BUDGET, m.run(1));
    try t.expectEqual(@as(u64, 0x8000_0000), m.regs.rax);
    try t.expect(flags(&m) & state.OF != 0);
    m.regs.rip = 0x1002;
    m.regs.rax = 0xffff_ffff;
    try t.expectEqual(EV_BUDGET, m.run(1));
    try t.expectEqual(@as(u64, 0), m.regs.rax);
    try t.expectEqual(@as(u64, state.ZF), flags(&m) & (state.OF | state.ZF));

    // dec 0; inc -> 0; ZF set, so jle skips `mov eax, 17`.
    m.regs.rip = 0x1000;
    m.regs.rax = 0;
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 0), m.regs.rax);
}

test "x86_64: 8-bit div/idiv divide AX into AL/AH and #DE" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &([_]u8{ 0xf6, 0xf2 } ++ syscall)); // div dl
    m.code(0x2000, &([_]u8{ 0xf6, 0xfa } ++ syscall)); // idiv dl

    // 12 / 4: quotient in AL, remainder in AH (not DX:AX).
    m.regs.rax = 12;
    m.regs.rdx = 4;
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 0x0003), m.regs.rax & 0xffff);

    m.regs.rip = 0x1000;
    m.regs.rax = 1000;
    m.regs.rdx = 7;
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, (6 << 8) | 142), m.regs.rax & 0xffff);

    // IDIV: -100 / -7 = 14 remainder -2; AH = 0xfe, AL = 0x0e.
    m.regs.rip = 0x2000;
    m.regs.rax = 0xff9c;
    m.regs.rdx = 0xf9;
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 0xfe0e), m.regs.rax & 0xffff);

    // A zero divisor and a quotient that does not fit AL are #DE (SIGFPE).
    m.regs.rip = 0x1000;
    m.regs.rax = 12;
    m.regs.rdx = 0;
    try t.expectEqual(EV_DIVIDE, m.run(100));
    m.regs.rip = 0x1000;
    m.regs.rax = 0x0200;
    m.regs.rdx = 1;
    try t.expectEqual(EV_DIVIDE, m.run(100));
}

test "x86_64: shifts by imm and CL, sar sign fill" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &([_]u8{
        0x48, 0xb8, 0x00, 0, 0, 0, 0, 0, 0, 0x80, // mov rax, 0x8000000000000000
        0x48, 0xd1, 0xf8, // sar rax, 1
        0x48, 0xc1, 0xe8, 0x02, // shr rax, 2
        0xb1, 0x03, // mov cl, 3
        0x48, 0xd3, 0xe8, // shr rax, cl
    } ++ syscall));
    m.regs.rip = 0x100a; // at sar
    m.regs.rax = 0x8000_0000_0000_0000;
    try t.expectEqual(EV_BUDGET, m.run(1));
    try t.expectEqual(@as(u64, 0xc000_0000_0000_0000), m.regs.rax);
    try t.expectEqual(EV_BUDGET, m.run(1));
    try t.expectEqual(@as(u64, 0x3000_0000_0000_0000), m.regs.rax);
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 0x0600_0000_0000_0000), m.regs.rax);
}

test "x86_64: mul, imul forms, div and idiv" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &([_]u8{
        0x48, 0xc7, 0xc0, 0x07, 0, 0, 0, // mov rax, 7
        0x48, 0xc7, 0xc3, 0x09, 0, 0, 0, // mov rbx, 9
        0x48, 0x0f, 0xaf, 0xc3, // imul rax, rbx
        0x48, 0x6b, 0xc0, 0x02, // imul rax, rax, 2
        0x48, 0x31, 0xd2, // xor rdx, rdx
        0x48, 0xf7, 0xf3, // div rbx
        0x48, 0x89, 0xd0, // mov rax, rdx (remainder)
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 0), m.regs.rax); // 126 / 9 = 14 r 0
    try t.expectEqual(@as(u64, 0), m.regs.rdx);

    var n = try Machine.init(t.allocator);
    defer n.deinit();
    n.code(0x1000, &([_]u8{
        0x48, 0xc7, 0xc0, 0xfd, 0xff, 0xff, 0xff, // mov rax, -3
        0x48, 0x99, // cqo
        0x48, 0xc7, 0xc3, 0x02, 0, 0, 0, // mov rbx, 2
        0x48, 0xf7, 0xfb, // idiv rbx
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, n.run(100));
    try t.expectEqual(@as(u64, @bitCast(@as(i64, -1))), n.regs.rax);
    try t.expectEqual(@as(u64, @bitCast(@as(i64, -1))), n.regs.rdx);
}

test "x86_64: stack, call/ret and leave" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x80000, 1);
    m.regs.rsp = 0x80f00;
    var code_buf: [64]u8 = @splat(0x90);
    const callfn = [_]u8{ 0xe8, 0x07, 0x00, 0x00, 0x00, 0x0f, 0x05, 0x90, 0x90, 0x90, 0x90, 0x90, 0x48, 0xc7, 0xc0, 0x2a, 0, 0, 0, 0xc3 };
    @memcpy(code_buf[0..callfn.len], &callfn);
    m.code(0x1000, &code_buf);
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 42), m.regs.rax);
    try t.expectEqual(@as(u64, 0x80f00), m.regs.rsp);

    var n = try Machine.init(t.allocator);
    defer n.deinit();
    n.mapData(0x80000, 1);
    n.regs.rsp = 0x800f0;
    n.regs.rbp = 0x800f8;
    const val: u64 = 0x1234_5678;
    @memcpy(n.at(0x800f8)[0..8], std.mem.asBytes(&val));
    n.code(0x1000, &([_]u8{ 0xc9, 0x50 } ++ syscall)); // leave; push rax
    try t.expectEqual(EV_SYSCALL, n.run(100));
    try t.expectEqual(@as(u64, 0x1234_5678), n.regs.rbp);
}

test "x86_64: pop [rsp] addresses after the increment, pop rsp loads rsp" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x80000, 1);
    m.regs.rsp = 0x80080;
    const val: u64 = 0x1122_3344_5566_7788;
    @memcpy(m.at(0x80080)[0..8], std.mem.asBytes(&val));
    @memcpy(m.at(0x80088)[0..8], std.mem.asBytes(&@as(u64, 0)));
    m.code(0x1000, &([_]u8{ 0x8f, 0x04, 0x24 } ++ syscall)); // pop qword [rsp]
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 0x80088), m.regs.rsp);
    var got: u64 = undefined;
    @memcpy(std.mem.asBytes(&got), m.at(0x80088)[0..8]);
    try t.expectEqual(val, got); // the JIT's return-address restore

    var n = try Machine.init(t.allocator);
    defer n.deinit();
    n.mapData(0x80000, 1);
    n.regs.rsp = 0x80080;
    const sp2: u64 = 0x800a0;
    @memcpy(n.at(0x80080)[0..8], std.mem.asBytes(&sp2));
    n.code(0x1000, &([_]u8{ 0x5c, 0x8f, 0xc4 } ++ syscall)); // pop rsp; pop rsp
    @memcpy(n.at(0x800a0)[0..8], std.mem.asBytes(&@as(u64, 0x800c0)));
    try t.expectEqual(EV_SYSCALL, n.run(100));
    try t.expectEqual(@as(u64, 0x800c0), n.regs.rsp);
}

test "x86_64: pinsrw selects every 16-bit word" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x80000, 1);
    const wo: u16 = 0x9999;
    @memcpy(m.at(0x80010)[0..2], std.mem.asBytes(&wo));
    m.code(0x1000, &([_]u8{
        0x66, 0x0f, 0xef, 0xc0, // pxor xmm0, xmm0
        0xb8, 0x11, 0x11, 0x00,
        0x00, 0x66, 0x0f, 0xc4,
        0xc0, 0x00, 0xb8, 0x22,
        0x22, 0x00, 0x00, 0x66,
        0x0f, 0xc4, 0xc0, 0x01,
        0xb8, 0x33, 0x33, 0x00,
        0x00, 0x66, 0x0f, 0xc4,
        0xc0, 0x02, 0xb8, 0x44,
        0x44, 0x00, 0x00, 0x66,
        0x0f, 0xc4, 0xc0, 0x03,
        0xb8, 0x55, 0x55, 0x00,
        0x00, 0x66, 0x0f, 0xc4,
        0xc0, 0x04, 0xb8, 0x66,
        0x66, 0x00, 0x00, 0x66,
        0x0f, 0xc4, 0xc0, 0x05,
        0xb8, 0x77, 0x77, 0x00,
        0x00, 0x66, 0x0f, 0xc4,
        0xc0, 0x06, 0xb8, 0x88,
        0x88, 0x00, 0x00, 0x66,
        0x0f, 0xc4, 0xc0, 0x07,
        // pinsrw $3, word [0x80010], xmm0
        0x66, 0x0f, 0xc4, 0x04,
        0x25, 0x10, 0x00, 0x08,
        0x00, 0x03,
        0x0f, 0x11, 0x04, 0x25, 0x00, 0x00, 0x08, 0x00, // movups [0x80000], xmm0
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(200));
    var got: [8]u16 = undefined;
    @memcpy(std.mem.asBytes(&got), m.at(0x80000)[0..16]);
    const want = [_]u16{ 0x1111, 0x2222, 0x3333, 0x9999, 0x5555, 0x6666, 0x7777, 0x8888 };
    for (want, 0..) |w, i| try t.expectEqual(w, got[i]);
}

test "x86_64: ldmxcsr and stmxcsr" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x80000, 1);
    const v: u32 = 0x9fc0;
    @memcpy(m.at(0x80000)[0..4], std.mem.asBytes(&v));
    m.code(0x1000, &([_]u8{
        // ldmxcsr [0x80000]; stmxcsr [0x80010]
        0x0f, 0xae, 0x14, 0x25, 0x00, 0x00, 0x08, 0x00,
        0x0f, 0xae, 0x1c, 0x25, 0x10, 0x00, 0x08, 0x00,
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    var got: u32 = undefined;
    @memcpy(std.mem.asBytes(&got), m.at(0x80010)[0..4]);
    try t.expectEqual(v, got);
    try t.expectEqual(v, m.regs.mxcsr);
}

test "x86_64: memory forms (SIB, disp, RIP-relative), movzx/movsx/lea" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x20000, 2);
    const w0: u64 = 0x1122_3344_5566_7788;
    const w1: u64 = 0x8877_6655_4433_2211;
    @memcpy(m.at(0x20000)[0..8], std.mem.asBytes(&w0));
    @memcpy(m.at(0x20010)[0..8], std.mem.asBytes(&w1));
    m.at(0x20020)[0] = 0xf0;
    m.at(0x20024)[0] = 0x7f;
    const d1: u32 = 0x8000_0001;
    @memcpy(m.at(0x20028)[0..4], std.mem.asBytes(&d1));
    m.code(0x1000, &([_]u8{
        0x48, 0xc7, 0xc3, 0x00, 0x00, 0x02, 0x00, // mov rbx, 0x20000
        0x48, 0xc7, 0xc1, 0x00, 0, 0, 0, // mov rcx, 0
        0x48, 0x8b, 0x44, 0x8b, 0x00, // mov rax, [rbx+rcx*4]
        0x0f, 0xb6, 0x4b, 0x20, // movzx ecx, byte [rbx+0x20]
        0x48, 0x0f, 0xbe, 0x4b, 0x24, // movsx rcx, byte [rbx+0x24]
        0x48, 0x63, 0x53, 0x28, // movsxd rdx, dword [rbx+0x28]
        0x48, 0x8d, 0x74, 0x8b, 0x10, // lea rsi, [rbx+rcx*4+0x10]
        0x48, 0xa3, 0x00, 0x00, 0x03, 0x00, 0, 0, 0, 0, // mov [0x30000], rax
        0x48, 0x8b, 0x3d, 0x02, 0x00, 0x00, 0x00, // mov rdi, [rip+2]
        0x0f, 0x05, // syscall
        0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x11, 0x22, // data
    }));
    // data page 0x30000
    m.mapData(0x30000, 1);
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 0x1122_3344_5566_7788), m.regs.rax);
    try t.expectEqual(@as(u64, 0x2020c), m.regs.rsi);
    try t.expectEqual(@as(u64, 0xffff_ffff_8000_0001), m.regs.rdx);
    // The RIP-relative load reads the 8 data bytes after the syscall.
    try t.expectEqual(@as(u64, 0x2211_ffeeddcc_bbaa), m.regs.rdi);
    // The moffs store went to 0x30000.
    const stored = std.mem.readInt(u64, m.at(0x30000)[0..8], .little);
    try t.expectEqual(@as(u64, 0x1122_3344_5566_7788), stored);
}

test "x86_64: jcc, cmovcc, setcc" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &([_]u8{
        0xb8, 0x05, 0x00, 0x00, 0x00, // mov eax, 5
        0x83, 0xf8, 0x05, // cmp eax, 5
        0xbb, 0x01, 0x00, 0x00, 0x00, // mov ebx, 1
        0x74, 0x05, // je +5 (to cmov)
        0xbb, 0x02, 0x00, 0x00, 0x00, // mov ebx, 2 (skipped)
        0x48, 0x0f, 0x44, 0xd9, // cmove rbx, rcx (rcx=0)
        0x0f, 0x95, 0xc0, // setne al (ZF=1 so al=0)
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 0), m.regs.rbx);
    try t.expectEqual(@as(u64, 0), m.regs.rax & 0xff);
}

test "x86_64: rep movsb and rep stosb" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x20000, 2);
    @memcpy(m.at(0x20000)[0..5], "hello");
    m.code(0x1000, &([_]u8{
        0x48, 0xc7, 0xc6, 0x00, 0x00, 0x02, 0x00, // mov rsi, 0x20000
        0x48, 0xc7, 0xc7, 0x00, 0x10, 0x02, 0x00, // mov rdi, 0x21000
        0xb9, 0x05, 0x00, 0x00, 0x00, // mov ecx, 5
        0xf3, 0xa4, // rep movsb
        0xb8, 0x2a, 0x00, 0x00, 0x00, // mov eax, 42
        0xaa, // stosb (ecx now 0, but not rep)
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqualStrings("hello", m.at(0x21000)[0..5]);
    try t.expectEqual(@as(u8, 42), m.at(0x21005)[0]);
    try t.expectEqual(@as(u64, 0x21006), m.regs.rdi);
}

test "x86_64: x87 integer/float stack, faddp, fstpt and fxam" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x20000, 1);
    // [0x20000] = 7 (i32)
    m.at(0x20000)[0] = 7;
    m.regs.rax = 0x20000;
    m.code(0x1000, &([_]u8{
        0xdb, 0x00, // fildl (%rax) -> st0 = 7
        0xd9, 0xe8, // fld1 -> st0 = 1, st1 = 7
        0xde, 0xc1, // faddp %st, %st(1) -> st0 = 8, pop
        0xdb, 0x18, // fistpl (%rax) -> [0x20000] = 8
        0xd9, 0xe8, // fld1
        0xd9, 0xe8, // fld1
        0xde, 0xc1, // faddp -> 2
        0xdb, 0x78, 0x08, // fstpt 8(%rax) -> 80-bit 2.0
        0xdb, 0x68, 0x08, // fldt 8(%rax)
        0xdb, 0x18, // fistpl (%rax) -> [0x20000] = 2
        0xd9, 0xe8, // fld1
        0xd9, 0xe5, // fxam
        0xdf, 0xe0, // fnstsw %ax
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(i32, 2), std.mem.readInt(i32, m.at(0x20000)[0..4], .little));
    try t.expectEqual(@as(u8, 0x00), m.at(0x20008)[8]);
    try t.expectEqual(@as(u8, 0x40), m.at(0x20008)[9]);
    // fld1 left TOP at 7; fxam's C2 (normal) and TOP are in AX.
    try t.expectEqual(@as(u64, 0x3c00), m.regs.rax & 0xffff);
}

test "x86_64: x87 fucomip sets EFLAGS" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &([_]u8{
        0xd9, 0xe8, // fld1  (st0 = 1)
        0xd9, 0xee, // fldz  (st0 = 0, st1 = 1)
        0xdf, 0xe9, // fucomip %st(1), %st  (0 < 1 -> CF=1)
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expect(flags(&m) & state.CF != 0);
    try t.expect(flags(&m) & state.ZF == 0);
    try t.expect(flags(&m) & state.PF == 0);
}

test "x86_64: SSE2 packed add, movdqu load/store" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x20000, 1);
    // {1,2,3,4} and {10,20,30,40}
    const a = [_]u32{ 1, 2, 3, 4 };
    const b = [_]u32{ 10, 20, 30, 40 };
    @memcpy(m.at(0x20000)[0..16], std.mem.asBytes(&a));
    @memcpy(m.at(0x20010)[0..16], std.mem.asBytes(&b));
    m.code(0x1000, &([_]u8{
        0xf3, 0x0f, 0x6f, 0x04, 0x25, 0x00, 0x00, 0x02, 0x00, // movdqu xmm0, [0x20000]
        0xf3, 0x0f, 0x6f, 0x0c, 0x25, 0x10, 0x00, 0x02, 0x00, // movdqu xmm1, [0x20010]
        0x66, 0x0f, 0xfe, 0xc1, // paddd xmm0, xmm1
        0xf3, 0x0f, 0x7f, 0x04, 0x25, 0x00, 0x00, 0x02, 0x00, // movdqu [0x20000], xmm0
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    const got: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, m.at(0x20000)[0..16]));
    try t.expectEqual(@as(u32, 11), got[0]);
    try t.expectEqual(@as(u32, 22), got[1]);
    try t.expectEqual(@as(u32, 33), got[2]);
    try t.expectEqual(@as(u32, 44), got[3]);
}

test "x86_64: SSE2 byte shifts name their register in ModRM.rm" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.regs.xmm[2] = .{ 0x0102_0304_0506_0708, 0x1112_1314_1516_1718 };
    m.regs.xmm[7] = .{ 0xaaaa_bbbb_cccc_dddd, 0xeeee_ffff_0000_1111 };
    m.regs.xmm[3] = .{ 0x2122_2324_2526_2728, 0x3132_3334_3536_3738 };
    m.code(0x1000, &([_]u8{
        // pslldq $4, xmm2: ModRM.reg=7 is the opcode extension, so the
        // operand is xmm2 and xmm7 must stay untouched.
        0x66, 0x0f, 0x73, 0xfa, 0x04, // pslldq xmm2, 4
        // psrldq $4, xmm3: ModRM.reg=3.
        0x66, 0x0f, 0x73, 0xdb, 0x04, // psrldq xmm3, 4
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual([2]u64{ 0x0506_0708_0000_0000, 0x1516_1718_0102_0304 }, m.regs.xmm[2]);
    try t.expectEqual([2]u64{ 0xaaaa_bbbb_cccc_dddd, 0xeeee_ffff_0000_1111 }, m.regs.xmm[7]);
    try t.expectEqual([2]u64{ 0x3536_3738_2122_2324, 0x0000_0000_3132_3334 }, m.regs.xmm[3]);
}

test "x86_64: register bt/bts/btr/btc use ModRM.reg as the bit index" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x20000, 1);
    m.at(0x20000)[0] = 0x80;
    m.at(0x20001)[0] = 0x01;
    m.code(0x1000, &([_]u8{
        0x48, 0xc7, 0xc0, 0x00, 0x22, 0x00, 0x00, // mov rax, 0x2200
        0x48, 0xc7, 0xc1, 0x23, 0x00, 0x00, 0x00, // mov rcx, 35
        0x48, 0x0f, 0xa3, 0xc8, // bt rcx, rax -> bit 35 (0x2200 has it clear)
        0x48, 0x0f, 0xab, 0xc8, // bts rcx, rax -> set bit 35
        0x48, 0x0f, 0xa3, 0xc8, // bt rcx, rax -> now set
        0x48, 0x0f, 0xbb, 0xc8, // btc rcx, rax -> clear it, CF=1
        0x48, 0x89, 0x04, 0x25, 0x08, 0x00, 0x02, 0x00, // mov [0x20008], rax
        0x48, 0xc7, 0xc1, 0xff, 0xff, 0xff, 0xff, // mov rcx, -1
        0x48, 0xc7, 0xc0, 0x01, 0x00, 0x02, 0x00, // mov rax, 0x20001
        0x48, 0x0f, 0xa3, 0x08, // bt rcx, [rax] -> [0x20000] bit 7 = 1
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 0x20001), m.regs.rax);
    try t.expectEqual(@as(u64, 0x2200), std.mem.readInt(u64, m.at(0x20008)[0..8], .little));
    try t.expect(flags(&m) & state.CF != 0);
}

test "x86_64: backward rep movsb after std copies an overlapping range" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x20000, 1);
    for (0..0x40) |i| m.at(0x20000)[i] = @intCast(i);
    m.regs.rdi = 0x20010;
    m.regs.rsi = 0x20000;
    m.regs.rdx = 0x20;
    m.code(0x1000, &([_]u8{
        0x48, 0x89, 0xd1, // mov rcx, rdx
        0x48, 0x8d, 0x7c, 0x17, 0xff, // lea -1(rdi,rdx), rdi
        0x48, 0x8d, 0x74, 0x16, 0xff, // lea -1(rsi,rdx), rsi
        0xfd, // std
        0xf3, 0xa4, // rep movsb
        0xfc, // cld
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u8, 0x00), m.at(0x20010)[0]);
    try t.expectEqual(@as(u8, 0x1f), m.at(0x2002f)[0]);
    try t.expectEqual(@as(u8, 0x30), m.at(0x20030)[0]);
    // SYSCALL leaves the return rip in rcx, so check the copy itself.
    try t.expectEqual(@as(u64, 0x2000f), m.regs.rdi);
    try t.expectEqual(@as(u64, 0x1ffff), m.regs.rsi);
}

// ---- REP MOVS/STOS batching ------------------------------------------------------
//
// The fast path moves up to a page per step; the reference below is the
// element-by-element semantics (read the element, then write it, then step
// both index registers), which is what a faulting REP leaves as progress.
// One machine is reused for all the cases (its CPU state is 9 MiB): every
// case gets an empty TLB and block cache again, like a fresh machine.

const RepKind = enum { movs, stos };

const RepCase = struct {
    kind: RepKind = .movs,
    e: u8 = 1,
    df: bool = false,
    addr32: bool = false,
    fs: bool = false,
    count: u64 = 0,
    src: u64 = 0, // data offset of the first element (highest one if df)
    dst: u64 = 0, // data offset of the first element (highest one if df)
    rax: u64 = 0x1122_3344_5566_7788,
};

/// Tiny x86-64 assembler for the test programs: mov of an immediate into
/// rsi/rdi/rcx/rax (64- or 32-bit form), the direction flag, one REP string
/// instruction, a stash of rcx (SYSCALL overwrites it) and SYSCALL.
const Asm = struct {
    b: [256]u8 = undefined,
    n: usize = 0,

    fn put(a: *Asm, bytes: []const u8) void {
        @memcpy(a.b[a.n..][0..bytes.len], bytes);
        a.n += bytes.len;
    }
    /// `mov r64, imm64` (rex != 0) or `mov r32, imm32` (rex == 0).
    fn movImm(a: *Asm, rex: u8, op: u8, v: u64) void {
        if (rex != 0) {
            a.put(&.{ rex, op });
            var imm: [8]u8 = undefined;
            std.mem.writeInt(u64, &imm, v, .little);
            a.put(&imm);
        } else {
            a.put(&.{op});
            var imm: [4]u8 = undefined;
            std.mem.writeInt(u32, &imm, @truncate(v), .little);
            a.put(&imm);
        }
    }
};

const rep_data_base: u64 = 0x20000;
const rep_code_base: u64 = 0x1000;
const rep_data_pages: usize = 8;
const rep_data_len: usize = rep_data_pages * 4096;

const RepFixture = struct {
    m: Machine,
    pristine: [rep_data_len]u8,

    fn init() !RepFixture {
        var m = try Machine.init(t.allocator);
        m.mapData(rep_data_base, rep_data_pages);
        const pa = m.frame();
        m.map(rep_code_base, pa, 2 | 8 | 16 | 64); // R X U A D
        var fx: RepFixture = .{ .m = m, .pristine = undefined };
        for (&fx.pristine, 0..) |*x, i| x.* = @truncate(i *% 37 +% 11);
        return fx;
    }
    fn deinit(fx: *RepFixture) void {
        fx.m.deinit();
    }
};

/// The architectural, element-at-a-time reference over `buf`.
fn repRef(buf: []u8, c: RepCase) void {
    const e: u64 = c.e;
    // With an address-size override the test loads rax with `mov eax, imm32`,
    // which zero-extends.
    const loaded = if (c.addr32) c.rax & 0xffff_ffff else c.rax;
    var val: [8]u8 = undefined;
    std.mem.writeInt(u64, &val, loaded, .little);
    var i: u64 = 0;
    while (i < c.count) : (i += 1) {
        const dp: usize = @intCast(if (c.df) c.dst - i * e else c.dst + i * e);
        switch (c.kind) {
            .movs => {
                const sp: usize = @intCast(if (c.df) c.src - i * e else c.src + i * e);
                var tmp: [8]u8 = undefined;
                @memcpy(tmp[0..c.e], buf[sp..][0..c.e]);
                @memcpy(buf[dp..][0..c.e], tmp[0..c.e]);
            },
            .stos => for (0..c.e) |k| {
                buf[dp + k] = val[k];
            },
        }
    }
}

fn runRepCase(fx: *RepFixture, c: RepCase) !void {
    const e: u64 = c.e;
    const si0: u64 = if (c.kind == .movs) (if (c.fs) c.src else rep_data_base + c.src) else 0;
    const di0: u64 = rep_data_base + c.dst;

    var a = Asm{};
    const reg64 = !c.addr32;
    switch (c.kind) {
        .movs => {
            a.movImm(if (reg64) 0x48 else 0, 0xbe, si0); // mov (r|e)si
            a.movImm(if (reg64) 0x48 else 0, 0xbf, di0); // mov (r|e)di
            a.movImm(if (reg64) 0x48 else 0, 0xb9, c.count); // mov (r|e)cx
        },
        .stos => {
            a.movImm(if (reg64) 0x48 else 0, 0xbf, di0);
            a.movImm(if (reg64) 0x48 else 0, 0xb9, c.count);
            a.movImm(if (reg64) 0x48 else 0, 0xb8, c.rax);
        },
    }
    a.put(&.{if (c.df) 0xfd else 0xfc}); // std / cld
    if (c.e == 2) a.put(&.{0x66});
    if (c.addr32) a.put(&.{0x67});
    if (c.fs) a.put(&.{0x64}); // fs:
    a.put(&.{0xf3}); // rep
    if (c.e == 8) a.put(&.{0x48}); // REX.W last, right before the opcode
    a.put(&.{switch (c.kind) {
        .movs => if (c.e == 1) 0xa4 else 0xa5,
        .stos => if (c.e == 1) 0xaa else 0xab,
    }});
    a.put(&.{ 0x48, 0x89, 0xca }); // mov rdx, rcx (SYSCALL overwrites rcx)
    a.put(&syscall);

    const m = &fx.m;
    m.cpu.resetCache();
    m.cpu.flushAll();
    m.cpu.priv.smc = 0;
    m.regs.rsi = 0;
    m.regs.rdi = 0;
    m.regs.rcx = 0;
    m.regs.rdx = 0;
    m.regs.rax = 0;
    m.regs.eflags = 0x202;
    m.regs.fs_base = if (c.fs) rep_data_base else 0;
    m.regs.rip = rep_code_base;
    @memcpy(m.at(rep_code_base)[0..a.n], a.b[0..a.n]);
    for (0..rep_data_pages) |p| {
        @memcpy(m.at(rep_data_base + p * 4096)[0..4096], fx.pristine[p * 4096 ..][0..4096]);
    }

    try t.expectEqual(EV_SYSCALL, m.run(200));

    var want = fx.pristine;
    repRef(&want, c);

    var bad: usize = 0;
    for (0..rep_data_pages) |p| {
        const got = m.at(rep_data_base + p * 4096)[0..4096];
        for (got, 0..) |g, k| {
            const x = want[p * 4096 + k];
            if (g != x) {
                bad += 1;
                if (bad <= 4) std.debug.print(
                    "rep case mismatch kind={s} e={d} df={} fs={} addr32={} count={d} src={d} dst={d} off=0x{x}: got 0x{x} want 0x{x}\n",
                    .{ @tagName(c.kind), c.e, c.df, c.fs, c.addr32, c.count, c.src, c.dst, p * 4096 + k, g, x },
                );
            }
        }
    }
    try t.expectEqual(@as(usize, 0), bad);

    const width: u8 = if (c.addr32) 4 else 8;
    const wm = common.mask(width);
    const total = c.count * e;
    const d = if (c.df) 0 -% total else total;
    if (c.kind == .movs) {
        try t.expectEqual((si0 +% d) & wm, m.regs.rsi);
        try t.expectEqual((di0 +% d) & wm, m.regs.rdi);
    } else {
        try t.expectEqual((di0 +% d) & wm, m.regs.rdi);
    }
    try t.expectEqual(@as(u64, 0), m.regs.rdx & wm);
}

test "x86_64: rep movs/stos batch every size, direction and page edge" {
    var fx = try RepFixture.init();
    defer fx.deinit();
    const places = [_][2]u64{
        .{ 0, 16384 }, // disjoint, page-aligned
        .{ 16384, 0 }, // disjoint the other way
        .{ 4096, 4096 }, // same address
        .{ 4096, 4097 }, // dst ahead by one byte
        .{ 4097, 4096 }, // dst behind by one byte
        .{ 4096, 4104 }, // one element ahead
        .{ 8152, 16384 }, // source crosses its page end in a step
        .{ 16384, 8184 },
    };
    const counts = [_]u64{ 0, 1, 2, 3, 7, 8, 9, 17, 33, 40 };
    for ([_]u8{ 1, 2, 4, 8 }) |e| {
        for ([_]bool{ false, true }) |df| {
            for ([_]bool{ false, true }) |addr32| {
                for (places) |pl| {
                    for (counts) |count| {
                        const total = count * e;
                        const start: u64 = if (df and count > 0) total - e else 0;
                        if (pl[0] + total > rep_data_len or pl[1] + total > rep_data_len) continue;
                        for ([_]RepKind{ .movs, .stos }) |kind| {
                            try runRepCase(&fx, .{
                                .kind = kind,
                                .e = e,
                                .df = df,
                                .addr32 = addr32,
                                .count = count,
                                .src = pl[0] + start,
                                .dst = pl[1] + start,
                            });
                        }
                    }
                }
            }
        }
    }
}

test "x86_64: rep movs with an fs source segment batch" {
    var fx = try RepFixture.init();
    defer fx.deinit();
    for ([_]u8{ 1, 2, 4, 8 }) |e| {
        for ([_]bool{ false, true }) |df| {
            for ([_]bool{ false, true }) |addr32| {
                for ([_]u64{ 1, 7, 40, 600 }) |count| {
                    const total = count * e;
                    const start: u64 = if (df) total - e else 0;
                    for ([_][2]u64{ .{ 0, 16384 }, .{ 4096, 4100 }, .{ 8152, 16384 } }) |pl| {
                        if (pl[0] + total > rep_data_len or pl[1] + total > rep_data_len) continue;
                        try runRepCase(&fx, .{
                            .e = e,
                            .df = df,
                            .addr32 = addr32,
                            .fs = true,
                            .count = count,
                            .src = pl[0] + start,
                            .dst = pl[1] + start,
                        });
                    }
                }
            }
        }
    }
}

test "x86_64: rep movs/stos batch whole pages across several pages" {
    var fx = try RepFixture.init();
    defer fx.deinit();
    const cases = [_]RepCase{
        .{ .kind = .movs, .e = 1, .count = 12000, .src = 0, .dst = 16384 },
        .{ .kind = .movs, .e = 1, .fs = true, .count = 12000, .src = 3, .dst = 16390 },
        .{ .kind = .movs, .e = 2, .count = 6000, .src = 1, .dst = 16385 },
        .{ .kind = .movs, .e = 4, .count = 3000, .src = 2, .dst = 16386 },
        .{ .kind = .movs, .e = 8, .count = 1500, .src = 4, .dst = 16388 },
        .{ .kind = .movs, .e = 8, .addr32 = true, .count = 1500, .src = 4, .dst = 16388 },
        .{ .kind = .stos, .e = 1, .count = 12000, .dst = 16384 },
        .{ .kind = .stos, .e = 8, .count = 1500, .dst = 16388 },
        .{ .kind = .movs, .e = 1, .df = true, .count = 12000, .src = 12287, .dst = 24575 },
        .{ .kind = .movs, .e = 8, .df = true, .count = 1500, .src = 12287, .dst = 24575 },
        .{ .kind = .movs, .e = 8, .df = true, .addr32 = true, .count = 1500, .src = 12287, .dst = 24575 },
        .{ .kind = .stos, .e = 1, .df = true, .count = 12000, .dst = 24575 },
        .{ .kind = .stos, .e = 8, .df = true, .count = 1500, .dst = 24575 },
        // Overlapping memmove-style copies, one page of elements.
        .{ .kind = .movs, .e = 1, .df = true, .count = 8000, .src = 12287, .dst = 20479 },
        .{ .kind = .movs, .e = 8, .df = true, .count = 1000, .src = 12287, .dst = 20479 },
        .{ .kind = .movs, .e = 8, .count = 1000, .src = 16384, .dst = 20000 },
        .{ .kind = .movs, .e = 4, .df = true, .count = 2000, .src = 8191, .dst = 16383 },
    };
    for (cases) |c| try runRepCase(&fx, c);
}

test "x86_64: rep movs keeps elementary progress on a destination fault" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x20000, 3); // 0x20000..0x22fff
    for (0..0x3000) |i| m.at(0x20000 + i)[0] = @truncate(i *% 7 +% 3);
    // dst = last 16 bytes of the mapped area: two qwords fit, the third
    // would be in the unmapped page.
    m.regs.rsi = 0x20000;
    m.regs.rdi = 0x22ff0;
    m.regs.rcx = 8;
    m.code(0x1000, &([_]u8{
        0xf3, 0x48, 0xa5, // rep movsq
    } ++ syscall));
    try t.expectEqual(EV_FAULT, m.run(200));
    try t.expectEqual(@as(u64, 0x20010), m.regs.rsi);
    try t.expectEqual(@as(u64, 0x23000), m.regs.rdi);
    try t.expectEqual(@as(u64, 6), m.regs.rcx);
    for (0..16) |i| try t.expectEqual(@as(u8, @truncate(i *% 7 +% 3)), m.at(0x22ff0)[i]);
}

test "x86_64: rep movs keeps elementary progress on a source fault" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x20000, 3);
    m.mapData(0x24000, 1); // destination, separate from the source's pages
    for (0..0x3000) |i| m.at(0x20000 + i)[0] = @truncate(i *% 11 +% 5);
    m.regs.rsi = 0x22ff0; // two qwords fit, the third read is unmapped
    m.regs.rdi = 0x24000;
    m.regs.rcx = 8;
    m.code(0x1000, &([_]u8{
        0xf3, 0x48, 0xa5, // rep movsq
    } ++ syscall));
    try t.expectEqual(EV_FAULT, m.run(200));
    try t.expectEqual(@as(u64, 0x23000), m.regs.rsi);
    try t.expectEqual(@as(u64, 0x24010), m.regs.rdi);
    try t.expectEqual(@as(u64, 6), m.regs.rcx);
    for (0..16) |i| try t.expectEqual(@as(u8, @truncate((0x2ff0 + i) *% 11 +% 5)), m.at(0x24000)[i]);
    try t.expectEqual(@as(u8, 0), m.at(0x24010)[0]); // the faulting element wrote nothing
}

test "x86_64: rep stos into the running code page ends the block" {
    // The first pass runs a mov eax, imm32 at 0x1060; the modifier code then
    // overwrites it with mov eax, 42 through REP STOSQ and jumps back. The
    // store hits chunks of the page the block was decoded from, so the block
    // must end and the second pass must see the new bytes.
    const pattern: u64 = 0x9090_9000_0000_2ab8; // b8 2a 00 00 00 90 90 90
    var a = Asm{};
    a.movImm(0, 0xbb, 0); // mov ebx, 0
    a.put(&.{0xe9}); // jmp 0x1060
    var rel: [4]u8 = undefined;
    std.mem.writeInt(u32, &rel, @bitCast(@as(i32, 0x1060) - @as(i32, @intCast(0x1000 + a.n + 4))), .little);
    a.put(&rel);
    while (a.n < 0x60) a.put(&.{0x90});
    a.put(&.{ 0xb8, 0x11, 0x11, 0x11, 0x11 }); // 0x1060: mov eax, 0x11111111
    a.put(&.{ 0x90, 0x90, 0x90 });
    a.put(&.{ 0x85, 0xdb }); // test ebx, ebx
    a.put(&.{ 0x74, 0x04 }); // jz 0x1070
    a.put(&.{ 0x0f, 0x05 }); // syscall
    a.put(&.{ 0x90, 0x90 }); // 0x106e, 0x106f
    a.movImm(0x48, 0xbf, 0x1060); // mov rdi, 0x1060
    a.movImm(0x48, 0xb8, pattern); // mov rax, pattern
    a.movImm(0x48, 0xb9, 1); // mov rcx, 1
    a.put(&.{ 0x48, 0xf3, 0xab }); // rep stosq
    a.put(&.{ 0xff, 0xc3 }); // inc ebx
    a.put(&.{0xe9}); // jmp 0x1060 (backwards)
    std.mem.writeInt(u32, &rel, @bitCast(@as(i32, 0x1060) - @as(i32, @intCast(0x1000 + a.n + 4))), .little);
    a.put(&rel);

    var m = try Machine.init(t.allocator);
    defer m.deinit();
    // A read-write-execute page, so the REP store can hit its own code.
    const pa = m.frame();
    @memcpy(m.bytes(pa)[0..a.n], a.b[0..a.n]);
    m.map(0x1000, pa, 2 | 4 | 8 | 16 | 64 | 128); // R W X U A D
    m.regs.rip = 0x1000;
    try t.expectEqual(EV_SYSCALL, m.run(200));
    try t.expectEqual(@as(u64, 42), m.regs.rax);
}

test "x86_64: SSE scalar float, conversion and MXCSR" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x20000, 1);
    const one: f32 = 1.5;
    const two: f32 = 2.25;
    @memcpy(m.at(0x20000)[0..4], std.mem.asBytes(&one));
    @memcpy(m.at(0x20004)[0..4], std.mem.asBytes(&two));
    m.code(0x1000, &([_]u8{
        0xf3, 0x0f, 0x10, 0x04, 0x25, 0x00, 0x00, 0x02, 0x00, // movss xmm0, [0x20000]
        0xf3, 0x0f, 0x58, 0x04, 0x25, 0x04, 0x00, 0x02, 0x00, // addss xmm0, [0x20004]
        0xf3, 0x0f, 0x11, 0x04, 0x25, 0x10, 0x00, 0x02, 0x00, // movss [0x20010], xmm0
        0xf3, 0x0f, 0x2c, 0xc0, // cvttss2si eax, xmm0
        0x66, 0x0f, 0x2e, 0xc0, // ucomiss xmm0, xmm0 (ZF=1)
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    const got: f32 = @bitCast(std.mem.readInt(u32, m.at(0x20010)[0..4], .little));
    try t.expectEqual(@as(f32, 3.75), got);
    try t.expectEqual(@as(u64, 3), m.regs.rax);
    try t.expect(flags(&m) & state.ZF != 0);
}

test "x86_64: cpuid and rdtsc" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &([_]u8{
        0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
        0x0f, 0xa2, // cpuid
        0x48, 0x31, 0xc0, // xor rax, rax
        0x0f, 0x31, // rdtsc
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expect((m.regs.rdx << 32 | (m.regs.rax & 0xffff_ffff)) > 0);
}

test "x86_64: SYSCALL sets rcx/r11 and retires with rip past it" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &([_]u8{
        0xb8, 0x3c, 0x00, 0x00, 0x00, // mov eax, 60
    } ++ syscall));
    m.regs.eflags |= state.IF | state.FLAGS_RESERVED;
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 60), m.regs.rax);
    try t.expectEqual(@as(u64, 0x1007), m.regs.rcx);
    try t.expectEqual(@as(u64, 0x1007), m.regs.rip);
    try t.expectEqual(m.regs.eflags, m.regs.r11);
    try t.expectEqual(@as(u64, 2), m.cpu.icount);
}

test "x86_64: a faulting instruction has no architectural effect" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    // Code page is R|X: a qword INC there must fault on the write probe
    // before flags or memory change.
    m.code(0x1000, &([_]u8{
        0xf9, // stc
        0x48, 0xc7, 0xc0, 0x05, 0, 0, 0, // mov rax, 5
        0x48, 0xff, 0x04, 0x25, 0x00, 0x10, 0x00, 0x00, // inc qword [0x1000]
    }));
    try t.expectEqual(EV_FAULT, m.run(100));
    try t.expectEqual(@as(u64, 5), m.regs.rax);
    try t.expect(flags(&m) & state.CF != 0);
    try t.expectEqual(@as(u64, 0x1008), m.regs.rip);
    try t.expectEqual(@as(u64, 0x1000), m.cpu.ev.addr & ~@as(u64, 0xfff));
    try t.expectEqual(@as(u32, 1), m.cpu.ev.access); // write
}

test "x86_64: a self-modifying store retires a cached block" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    // Code page at 0x1000, R|W|X: mov eax, 1; syscall.
    const pa = m.frame();
    @memcpy(m.bytes(pa)[0..7], &[_]u8{ 0xb8, 1, 0, 0, 0, 0x0f, 0x05 });
    m.map(0x1000, pa, 2 | 4 | 8); // R | W | X
    m.regs.rip = 0x1000;
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 1), m.regs.rax);
    // A second block stores 2 over the first block's immediate.
    m.code(0x2000, &([_]u8{
        0xc6, 0x04, 0x25, 0x01, 0x10, 0x00, 0x00, 0x02, // mov byte [0x1001], 2
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    // The cached block at 0x1000 is decoded again (its exec generation was
    // retired by the store), so the new immediate is seen.
    m.regs.rip = 0x1000;
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 2), m.regs.rax);
}

test "x86_64: a remapped code page is decoded again" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &([_]u8{ 0xb8, 1, 0, 0, 0 } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 1), m.regs.rax);
    const pa = m.frame();
    @memcpy(m.bytes(pa)[0..7], &[_]u8{ 0xb8, 2, 0, 0, 0, 0x0f, 0x05 });
    m.map(0x1000, pa, 2 | 8); // R | X
    m.regs.rip = 0x1000;
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 2), m.regs.rax);
}

test "x86_64: memory ALU read-modify-write updates every width" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x20000, 1);
    m.at(0x20010)[0] = 0xff;
    m.at(0x20020)[0] = 0xff;
    m.at(0x20021)[0] = 0xff;
    m.at(0x20030)[0] = 0xff;
    m.at(0x20031)[0] = 0xff;
    m.at(0x20032)[0] = 0xff;
    m.at(0x20033)[0] = 0xff;
    @memset(m.at(0x20040)[0..8], 0xff);
    m.at(0x20048)[0] = 5;
    m.code(0x1000, &([_]u8{
        0xb9, 0x01, 0x00, 0x00, 0x00, // mov ecx, 1
        0x00, 0x0c, 0x25, 0x10, 0x00, 0x02, 0x00, // add byte [0x20010], cl
        0x66, 0x01, 0x0c, 0x25, 0x20, 0x00, 0x02, 0x00, // add word [0x20020], cx
        0x01, 0x0c, 0x25, 0x30, 0x00, 0x02, 0x00, // add dword [0x20030], ecx
        0x48, 0x01, 0x0c, 0x25, 0x40, 0x00, 0x02, 0x00, // add qword [0x20040], rcx
        0x48, 0x83, 0x04, 0x25, 0x48, 0x00, 0x02, 0x00, 0x05, // add qword [0x20048], 5
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    // 0xff + 1 and 0xffff + 1 wrap to 0 in their width only.
    try t.expectEqual(@as(u8, 0x00), m.at(0x20010)[0]);
    try t.expectEqual(@as(u16, 0), std.mem.readInt(u16, m.at(0x20020)[0..2], .little));
    try t.expectEqual(@as(u32, 0), std.mem.readInt(u32, m.at(0x20030)[0..4], .little));
    try t.expectEqual(@as(u64, 0), std.mem.readInt(u64, m.at(0x20040)[0..8], .little));
    try t.expectEqual(@as(u64, 10), std.mem.readInt(u64, m.at(0x20048)[0..8], .little));
    // 5 + 5: no carry, not zero, positive, even parity.
    try t.expect(flags(&m) & state.CF == 0);
    try t.expect(flags(&m) & state.ZF == 0);
    try t.expect(flags(&m) & state.OF == 0);
    try t.expect(flags(&m) & state.SF == 0);
    try t.expect(flags(&m) & state.PF != 0);
}

test "x86_64: memory ALU read-modify-write uses the FS/GS base" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x30000, 1);
    m.mapData(0x40000, 1);
    m.at(0x30010)[0] = 1;
    m.at(0x40020)[0] = 1;
    m.regs.fs_base = 0x30000;
    m.regs.gs_base = 0x40000;
    m.code(0x1000, &([_]u8{
        0xb9, 0x02, 0x00, 0x00, 0x00, // mov ecx, 2
        0x64, 0x48, 0x01, 0x0c, 0x25, 0x10, 0x00, 0x00, 0x00, // add qword fs:[0x10], rcx
        0x65, 0x48, 0x01, 0x0c, 0x25, 0x20, 0x00, 0x00, 0x00, // add qword gs:[0x20], rcx
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u8, 3), m.at(0x30010)[0]);
    try t.expectEqual(@as(u8, 3), m.at(0x40020)[0]);
}

test "x86_64: memory ALU read-modify-write across a page boundary" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x20000, 2);
    // The qword at 0x20ffc is 0x0000_0000_ffff_ffff: low half in one page,
    // high half in the next.
    @memset(m.at(0x20ffc)[0..4], 0xff);
    @memset(m.at(0x21000)[0..4], 0);
    m.code(0x1000, &([_]u8{
        0xb9, 0x01, 0x00, 0x00, 0x00, // mov ecx, 1
        0x48, 0x01, 0x0c, 0x25, 0xfc, 0x0f, 0x02, 0x00, // add qword [0x20ffc], rcx
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u32, 0), std.mem.readInt(u32, m.at(0x20ffc)[0..4], .little));
    try t.expectEqual(@as(u32, 1), std.mem.readInt(u32, m.at(0x21000)[0..4], .little));
}

test "x86_64: a read-only page faults a memory ALU read-modify-write" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.map(0x20000, m.frame(), 2); // R only
    m.at(0x20000)[0] = 7;
    m.code(0x1000, &([_]u8{
        0xf9, // stc
        0xb9, 0x01, 0x00, 0x00, 0x00, // mov ecx, 1
        0x48, 0x01, 0x0c, 0x25, 0x00, 0x00, 0x02, 0x00, // add qword [0x20000], rcx
    } ++ syscall));
    try t.expectEqual(EV_FAULT, m.run(100));
    try t.expectEqual(@as(u64, 0x1006), m.regs.rip);
    try t.expectEqual(@as(u64, 0x20000), m.cpu.ev.addr);
    try t.expectEqual(@as(u32, 1), m.cpu.ev.access); // write, not read
    try t.expectEqual(@as(u8, 7), m.at(0x20000)[0]);
    try t.expect(flags(&m) & state.CF != 0); // stc's CF survived the fault
}

test "x86_64: a page-crossing ALU read-modify-write faults before storing" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x20000, 1);
    m.map(0x21000, m.frame(), 2); // second page: R only
    @memset(m.at(0x20ffc)[0..4], 0xff);
    m.at(0x21000)[0] = 0x5a;
    m.code(0x1000, &([_]u8{
        0xf9, // stc
        0xb9, 0x01, 0x00, 0x00, 0x00, // mov ecx, 1
        0x48, 0x01, 0x0c, 0x25, 0xfc, 0x0f, 0x02, 0x00, // add qword [0x20ffc], rcx
    } ++ syscall));
    try t.expectEqual(EV_FAULT, m.run(100));
    try t.expectEqual(@as(u64, 0x21000), m.cpu.ev.addr);
    try t.expectEqual(@as(u32, 1), m.cpu.ev.access); // write
    // Neither page changed (the store translates both before writing).
    try t.expectEqual(@as(u32, 0xffff_ffff), std.mem.readInt(u32, m.at(0x20ffc)[0..4], .little));
    try t.expectEqual(@as(u8, 0x5a), m.at(0x21000)[0]);
    try t.expect(flags(&m) & state.CF != 0);
}

test "x86_64: a memory ALU store into a decoded code page is seen" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    // A writable code page: `add byte [rip+1], 2` patches the immediate of
    // the next `mov eax, 1`, which must re-decode and run as 3.
    m.map(0x1000, m.frame(), 2 | 4 | 8); // R | W | X
    @memcpy(m.at(0x1000)[0..14], &[_]u8{
        0x80, 0x05, 0x01, 0x00, 0x00, 0x00, 0x02, // add byte [rip+1], 2
        0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
    } ++ syscall);
    m.regs.rip = 0x1000;
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 3), m.regs.rax);
}

test "x86_64: ud2 and int3 report illegal/breakpoint at the instruction" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &ud2);
    try t.expectEqual(EV_ILLEGAL, m.run(10));
    try t.expectEqual(@as(u64, 0x1000), m.regs.rip);
    try t.expectEqual(@as(u64, 0x0b0f), m.cpu.ev.insn);

    var n = try Machine.init(t.allocator);
    defer n.deinit();
    n.code(0x1000, &[_]u8{0xcc});
    try t.expectEqual(EV_BREAKPOINT, n.run(10));
    try t.expectEqual(@as(u64, 0x1000), n.regs.rip);
}

test "x86_64: movdqa requires alignment" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x20000, 1);
    m.code(0x1000, &([_]u8{
        0x66, 0x0f, 0x6f, 0x04, 0x25, 0x01, 0x00, 0x02, 0x00, // movdqa xmm0, [0x20001]
    }));
    try t.expectEqual(EV_MISALIGNED, m.run(10));
    try t.expectEqual(@as(u64, 0x20001), m.cpu.ev.addr);
}

test "x86_64: bswap, popcnt, tzcnt, bt, cmpxchg and xadd" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x20000, 1);
    const five: u64 = 5;
    @memcpy(m.at(0x20000)[0..8], std.mem.asBytes(&five));
    m.code(0x1000, &([_]u8{
        0xb8, 0x78, 0x56, 0x34, 0x12, // mov eax, 0x12345678
        0x0f, 0xc8, // bswap eax
        0xf3, 0x0f, 0xb8, 0xc0, // popcnt eax, eax
        0xf3, 0x0f, 0xbc, 0xd8, // tzcnt ebx, eax
        0x48, 0xc7, 0xc0, 0x00, 0x00, 0x02, 0x00, // mov rax, 0x20000
        0x48, 0x0f, 0xba, 0x20, 0x02, // bt [rax], 2 (bit 2 of 5 is 1)
        0x48, 0xc7, 0xc3, 0x05, 0, 0, 0, // mov rbx, 5
        0x48, 0xc7, 0xc2, 0x06, 0, 0, 0, // mov rdx, 6
        0x48, 0x0f, 0xc1, 0x18, // xadd [rax], rbx (5+5=10, rbx=5)
        0x48, 0x31, 0xc9, // xor rcx, rcx
        0x48, 0x0f, 0xb1, 0x18, // cmpxchg [rax], rbx (rax=0x20000? no: accumulator is rax)
    } ++ syscall));
    // The last cmpxchg compares RAX (0x20000) with [0x20000] (10) and
    // fails: ZF=0 and RAX gets 10.
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 10), m.regs.rax);
    try t.expect(flags(&m) & state.ZF == 0);
    try t.expectEqual(@as(u64, 10), std.mem.readInt(u64, m.at(0x20000)[0..8], .little));
}

test "x86_64: 49 90 is xchg rax, r8, not a nop" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &([_]u8{
        0x48, 0xc7, 0xc0, 0x22, 0x11, 0x00, 0x00, // mov rax, 0x1122
        0x49, 0xc7, 0xc0, 0x44, 0x33, 0x00, 0x00, // mov r8, 0x3344
        0x49, 0x90, // xchg rax, r8
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 0x3344), m.regs.rax);
    try t.expectEqual(@as(u64, 0x1122), m.regs.r8);
}

test "x86_64: a faulting push and pop leave rsp unchanged" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    // rsp points into the read-execute code page: the push's store faults.
    m.code(0x1000, &([_]u8{
        0x48, 0xc7, 0xc0, 0x2a, 0, 0, 0, // mov rax, 42
        0x50, // push rax
    }));
    m.regs.rsp = 0x1008;
    try t.expectEqual(EV_FAULT, m.run(10));
    try t.expectEqual(@as(u64, 0x1008), m.regs.rsp);
    try t.expectEqual(@as(u64, 0x1007), m.regs.rip);

    // pop to a faulting memory destination: rax and rsp both stay.
    var n = try Machine.init(t.allocator);
    defer n.deinit();
    n.mapData(0x20000, 1);
    const ret: u64 = 0xdead_beef;
    @memcpy(n.at(0x20000)[0..8], std.mem.asBytes(&ret));
    n.code(0x1000, &([_]u8{
        0x48, 0xc7, 0xc0, 0x11, 0, 0, 0, // mov rax, 0x11
        0x8f, 0x04, 0x25, 0x00, 0x30, 0x00, 0x00, // pop qword [0x30000]
    }));
    n.regs.rsp = 0x20000;
    try t.expectEqual(EV_FAULT, n.run(10));
    try t.expectEqual(@as(u64, 0x11), n.regs.rax);
    try t.expectEqual(@as(u64, 0x20000), n.regs.rsp);
}

test "x86_64: clflush is a no-op and movnti stores" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x20000, 1);
    m.code(0x1000, &([_]u8{
        0x48, 0xc7, 0xc0, 0x00, 0x00, 0x02, 0x00, // mov rax, 0x20000
        0x0f, 0xae, 0x38, // clflush [rax]
        0x48, 0xc7, 0xc3, 0x78, 0x56, 0x34, 0x12, // mov rbx, 0x12345678
        0x48, 0x0f, 0xc3, 0x18, // movnti [rax], rbx
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqual(@as(u64, 0x1234_5678), std.mem.readInt(u64, m.at(0x20000)[0..8], .little));
}

// ---------------------------------------------------------------------------
// ISA coverage: PCMPxSTRx and the advertised-feature regression list.
// ---------------------------------------------------------------------------

test "x86_64: PCMPESTRI/PCMPISTRI equal-any and equal-ordered" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    // xmm1 = "cd" (the set/needle), xmm2 = "abcdefghijklmnop".
    m.regs.xmm[1] = .{ 0x0000_0000_0000_6463, 0 };
    m.regs.xmm[2] = .{ 0x6867_6665_6463_6261, 0x706f_6e6d_6c6b_696a };
    m.regs.rax = 2; // explicit length of xmm1
    m.regs.rdx = 16; // explicit length of xmm2
    m.code(0x1000, &[_]u8{
        0x66, 0x0f, 0x3a, 0x61, 0xca, 0x00, // pcmpestri $0, xmm2, xmm1
    });
    _ = m.run(1);
    try t.expectEqual(@as(u64, 2), m.regs.rcx); // first 'c'
    try t.expect(flags(&m) & state.CF != 0); // IntRes2 != 0
    try t.expect(flags(&m) & state.SF != 0); // len1 < 16
    try t.expect(flags(&m) & state.ZF == 0); // len2 == 16

    var n = try Machine.init(t.allocator);
    defer n.deinit();
    // xmm1 = "cde", xmm2 = "abcdefghijklmnop"; equal ordered (imm8 = 0x0c).
    n.regs.xmm[1] = .{ 0x0000_0000_0065_6463, 0 };
    n.regs.xmm[2] = .{ 0x6867_6665_6463_6261, 0x706f_6e6d_6c6b_696a };
    n.regs.rax = 3;
    n.regs.rdx = 16;
    n.code(0x1000, &[_]u8{
        0x66, 0x0f, 0x3a, 0x61, 0xca, 0x0c, // pcmpestri $0x0c
    });
    _ = n.run(1);
    try t.expectEqual(@as(u64, 2), n.regs.rcx);

    var p = try Machine.init(t.allocator);
    defer p.deinit();
    // Implicit lengths: same strings NUL-terminated, equal ordered.
    p.regs.xmm[1] = .{ 0x0000_0000_0065_6463, 0 };
    p.regs.xmm[2] = .{ 0x6867_6665_6463_6261, 0x706f_6e6d_6c6b_696a };
    p.code(0x1000, &[_]u8{
        0x66, 0x0f, 0x3a, 0x63, 0xca, 0x0c, // pcmpistri $0x0c
    });
    _ = p.run(1);
    try t.expectEqual(@as(u64, 2), p.regs.rcx);
}

test "x86_64: valid encodings of implemented groups decode and execute" {
    // Every encoding here is a valid x86-64 instruction in a group this
    // emulator implements (baseline, SSE/SSE2, the implemented SSSE3/SSE4
    // integer subset, CRC32, ROUNDSS/ROUNDSD and PCMPxSTRx). None may be
    // reported as illegal: a #UD here would be a decode/execute gap.
    const valid = [_][]const u8{
        // SSE (register forms)
        &.{ 0x0f, 0x10, 0xc1 }, // movups xmm0,xmm1
        &.{ 0x0f, 0x28, 0xc1 }, // movaps xmm0,xmm1
        &.{ 0x0f, 0x58, 0xc1 }, // addps xmm0,xmm1
        &.{ 0x0f, 0x5e, 0xc1 }, // divps xmm0,xmm1
        &.{ 0x0f, 0x5f, 0xc1 }, // maxps xmm0,xmm1
        &.{ 0x0f, 0xc2, 0xc1, 0x00 }, // cmpps xmm0,xmm1,0
        &.{ 0x0f, 0xc6, 0xc1, 0x00 }, // shufps xmm0,xmm1,0
        &.{ 0x0f, 0x2e, 0xc1 }, // ucomiss xmm0,xmm1
        &.{ 0x0f, 0x2f, 0xc1 }, // comiss xmm0,xmm1
        &.{ 0x0f, 0x50, 0xc1 }, // movmskps eax,xmm1
        &.{ 0xf3, 0x0f, 0x10, 0xc1 }, // movss xmm0,xmm1
        &.{ 0xf2, 0x0f, 0x10, 0xc1 }, // movsd xmm0,xmm1
        // SSE2
        &.{ 0x66, 0x0f, 0x10, 0xc1 }, // movupd xmm0,xmm1
        &.{ 0x66, 0x0f, 0x28, 0xc1 }, // movapd xmm0,xmm1
        &.{ 0x66, 0x0f, 0x58, 0xc1 }, // addpd xmm0,xmm1
        &.{ 0x66, 0x0f, 0x6f, 0xc1 }, // movdqa xmm0,xmm1
        &.{ 0x66, 0x0f, 0xef, 0xc1 }, // pxor xmm0,xmm1
        &.{ 0x66, 0x0f, 0xd7, 0xc1 }, // pmovmskb eax,xmm1
        &.{ 0x66, 0x0f, 0x73, 0xd9, 0x01 }, // psrldq xmm1,1
        &.{ 0xf3, 0x0f, 0x7e, 0xc1 }, // movq xmm0,xmm1
        &.{ 0xf2, 0x0f, 0x2a, 0xc1 }, // cvtsi2sd xmm0,ecx
        &.{ 0xf3, 0x0f, 0x2a, 0xc1 }, // cvtsi2ss xmm0,ecx
        &.{ 0xf2, 0x0f, 0x2c, 0xc1 }, // cvttsd2si eax,xmm1
        &.{ 0x66, 0x0f, 0xe6, 0xc1 }, // cvttpd2dq xmm0,xmm1
        // SSSE3 / SSE4.1 integer subset
        &.{ 0x66, 0x0f, 0x38, 0x00, 0xc1 }, // pshufb
        &.{ 0x66, 0x0f, 0x38, 0x01, 0xc1 }, // phaddw
        &.{ 0x66, 0x0f, 0x38, 0x0b, 0xc1 }, // pmulhrsw
        &.{ 0x66, 0x0f, 0x38, 0x14, 0xc1 }, // blendvps
        &.{ 0x66, 0x0f, 0x38, 0x15, 0xc1 }, // blendvpd
        &.{ 0x66, 0x0f, 0x38, 0x17, 0xc1 }, // ptest
        &.{ 0x66, 0x0f, 0x38, 0x20, 0xc1 }, // pmovsxbw
        &.{ 0x66, 0x0f, 0x38, 0x38, 0xc1 }, // pminsb
        &.{ 0x66, 0x0f, 0x38, 0x39, 0xc1 }, // pminsd
        &.{ 0x66, 0x0f, 0x38, 0x3a, 0xc1 }, // pminuw
        &.{ 0x66, 0x0f, 0x38, 0x3b, 0xc1 }, // pminud
        &.{ 0x66, 0x0f, 0x38, 0x3c, 0xc1 }, // pmaxsb
        &.{ 0x66, 0x0f, 0x38, 0x3d, 0xc1 }, // pmaxsd
        &.{ 0x66, 0x0f, 0x38, 0x3e, 0xc1 }, // pmaxuw
        &.{ 0x66, 0x0f, 0x38, 0x3f, 0xc1 }, // pmaxud
        &.{ 0x66, 0x0f, 0x38, 0x40, 0xc1 }, // pmulld
        &.{ 0x66, 0x0f, 0x38, 0x41, 0xc1 }, // phminposuw
        &.{ 0x66, 0x0f, 0x3a, 0x0a, 0xc1, 0x00 }, // roundss
        &.{ 0x66, 0x0f, 0x3a, 0x0b, 0xc1, 0x00 }, // roundsd
        &.{ 0x66, 0x0f, 0x3a, 0x0c, 0xc1, 0x05 }, // blendps
        &.{ 0x66, 0x0f, 0x3a, 0x0d, 0xc1, 0x02 }, // blendpd
        &.{ 0x66, 0x0f, 0x3a, 0x0e, 0xc1, 0x00 }, // pblendw
        &.{ 0x66, 0x0f, 0x3a, 0x0f, 0xc1, 0x01 }, // palignr
        // CRC32 and the string compares
        &.{ 0xf2, 0x0f, 0x38, 0xf1, 0xc1 }, // crc32 eax,ecx
        &.{ 0x66, 0x0f, 0x3a, 0x60, 0xca, 0x00 }, // pcmpestrm
        &.{ 0x66, 0x0f, 0x3a, 0x61, 0xca, 0x00 }, // pcmpestri
        &.{ 0x66, 0x0f, 0x3a, 0x62, 0xca, 0x00 }, // pcmpistrm
        &.{ 0x66, 0x0f, 0x3a, 0x63, 0xca, 0x00 }, // pcmpistri
    };
    for (valid, 0..) |bytes, vi| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rcx = 0x20000; // for the memory forms above
        m.regs.rax = 0x20000;
        m.code(0x1000, bytes);
        if (m.run(1) == EV_ILLEGAL) {
            std.debug.print("valid encoding {d} reported illegal\n", .{vi});
            return error.TestUnexpectedResult;
        }
    }
    // MOVNTDQA is memory-only; an aligned load is valid.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rcx = 0x20000;
        m.code(0x1000, &.{ 0x66, 0x0f, 0x38, 0x2a, 0x01 });
        try t.expect(m.run(1) != EV_ILLEGAL);
    }

    // Encodings outside every implemented map must still be #UD.
    const invalid = [_][]const u8{
        &.{ 0x66, 0x0f, 0x38, 0xff, 0xc1 },
        &.{ 0x66, 0x0f, 0x3a, 0xff, 0xc1, 0x00 },
        &.{ 0x0f, 0x38, 0xf0, 0xc1 }, // CRC32 without F2
    };
    for (invalid) |bytes| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.code(0x1000, bytes);
        try t.expectEqual(EV_ILLEGAL, m.run(1));
    }
}

test "x86_64: cpuid advertises only complete user-mode features" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &[_]u8{
        0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
        0x0f, 0xa2, // cpuid
    });
    _ = m.run(2); // capture ECX before a syscall can clobber it
    const edx = m.regs.rdx;
    try t.expect(edx & (1 << 25) != 0); // SSE
    try t.expect(edx & (1 << 26) != 0); // SSE2
    try t.expect(edx & (1 << 24) != 0); // FXSR
    try t.expect(edx & (1 << 0) == 0); // FPU: x87 remainder not complete
    try t.expect(edx & (1 << 23) == 0); // MMX: register forms unimplemented
    try t.expect(edx & (1 << 11) == 0); // SEP: no SYSENTER/SYSEXIT
    try t.expect(edx & (1 << 5) == 0); // MSR: no RDMSR/WRMSR
    const ecx = m.regs.rcx;
    try t.expect(ecx & (1 << 0) != 0); // SSE3
    try t.expect(ecx & (1 << 1) != 0); // PCLMULQDQ
    try t.expect(ecx & (1 << 9) != 0); // SSSE3
    try t.expect(ecx & (1 << 13) != 0); // CMPXCHG16B
    try t.expect(ecx & (1 << 19) != 0); // SSE4.1
    try t.expect(ecx & (1 << 20) != 0); // SSE4.2
    try t.expect(ecx & (1 << 23) != 0); // POPCNT
    try t.expect(ecx & (1 << 25) != 0); // AES-NI
    try t.expect(ecx & (1 << 12) != 0); // FMA
    try t.expect(ecx & (1 << 26) != 0); // XSAVE
    try t.expect(ecx & (1 << 27) != 0); // OSXSAVE
    try t.expect(ecx & (1 << 28) != 0); // AVX
    try t.expect(ecx & (1 << 29) != 0); // F16C
    try t.expect(ecx & (1 << 3) == 0); // MONITOR/MWAIT: not implemented
}

test "x86_64: every x87 encoding decodes and executes (no #UD)" {
    // One representative encoding per x87 family, including the environment,
    // BCD, remainder, transcendental and stack/control instructions. A valid
    // x87 encoding must never be reported as illegal.
    const x87 = [_][]const u8{
        &.{ 0xd8, 0xc1 }, // fadd st0,st1
        &.{ 0xd9, 0xc1 }, // fld st1
        &.{ 0xd9, 0xc9 }, // fxch st1
        &.{ 0xd9, 0xd0 }, // fnop
        &.{ 0xd9, 0xe0 }, // fchs
        &.{ 0xd9, 0xe1 }, // fabs
        &.{ 0xd9, 0xe4 }, // ftst
        &.{ 0xd9, 0xe5 }, // fxam
        &.{ 0xd9, 0xe8 }, // fld1
        &.{ 0xd9, 0xee }, // fldz
        &.{ 0xd9, 0xf0 }, // f2xm1
        &.{ 0xd9, 0xf1 }, // fyl2x
        &.{ 0xd9, 0xf2 }, // fptan
        &.{ 0xd9, 0xf3 }, // fpatan
        &.{ 0xd9, 0xf4 }, // fxtract
        &.{ 0xd9, 0xf5 }, // fprem1
        &.{ 0xd9, 0xf6 }, // fdecstp
        &.{ 0xd9, 0xf7 }, // fincstp
        &.{ 0xd9, 0xf8 }, // fprem
        &.{ 0xd9, 0xf9 }, // fyl2xp1
        &.{ 0xd9, 0xfa }, // fsqrt
        &.{ 0xd9, 0xfb }, // fsincos
        &.{ 0xd9, 0xfc }, // frndint
        &.{ 0xd9, 0xfd }, // fscale
        &.{ 0xd9, 0xfe }, // fsin
        &.{ 0xd9, 0xff }, // fcos
        &.{ 0xda, 0xc0 }, // fcmovb
        &.{ 0xda, 0xe9 }, // fucompp
        &.{ 0xdb, 0xe2 }, // fnclex
        &.{ 0xdb, 0xe3 }, // fninit
        &.{ 0xdb, 0xe8 }, // fucomi
        &.{ 0xdb, 0xf0 }, // fcomi
        &.{ 0xdc, 0xc1 }, // fadd st1,st0
        &.{ 0xdc, 0xe9 }, // fsubr st1,st0
        &.{ 0xdd, 0xc0 }, // ffree st0
        &.{ 0xdd, 0xc9 }, // fxch st1
        &.{ 0xdd, 0xd1 }, // fst st1
        &.{ 0xdd, 0xd9 }, // fstp st1
        &.{ 0xdd, 0xe1 }, // fucom st1
        &.{ 0xdd, 0xe9 }, // fucomp st1
        &.{ 0xde, 0xc1 }, // faddp
        &.{ 0xde, 0xd9 }, // fcompp
        &.{ 0xdf, 0xe0 }, // fnstsw ax
        &.{ 0xdf, 0xe8 }, // fucomip
        &.{ 0xdf, 0xf0 }, // fcomip
        // memory forms (base rcx = 0x20000, mapped below)
        &.{ 0xd8, 0x01 }, // fadd m32
        &.{ 0xd9, 0x01 }, // fld m32
        &.{ 0xd9, 0x11 }, // fst m32
        &.{ 0xd9, 0x19 }, // fstp m32
        &.{ 0xd9, 0x21 }, // fldenv
        &.{ 0xd9, 0x29 }, // fldcw
        &.{ 0xd9, 0x31 }, // fnstenv
        &.{ 0xd9, 0x39 }, // fnstcw
        &.{ 0xda, 0x01 }, // fiadd m32
        &.{ 0xdb, 0x01 }, // fild m32
        &.{ 0xdb, 0x09 }, // fisttp m32
        &.{ 0xdb, 0x11 }, // fist m32
        &.{ 0xdb, 0x19 }, // fistp m32
        &.{ 0xdb, 0x29 }, // fld m80
        &.{ 0xdb, 0x39 }, // fstp m80
        &.{ 0xdc, 0x01 }, // fadd m64
        &.{ 0xdd, 0x01 }, // fld m64
        &.{ 0xdd, 0x09 }, // fisttp m64
        &.{ 0xdd, 0x11 }, // fst m64
        &.{ 0xdd, 0x19 }, // fstp m64
        &.{ 0xdd, 0x21 }, // frstor
        &.{ 0xdd, 0x31 }, // fnsave
        &.{ 0xdd, 0x39 }, // fnstsw m16
        &.{ 0xde, 0x01 }, // fiadd m16
        &.{ 0xdf, 0x01 }, // fild m16
        &.{ 0xdf, 0x09 }, // fisttp m16
        &.{ 0xdf, 0x19 }, // fistp m16
        &.{ 0xdf, 0x21 }, // fbld
        &.{ 0xdf, 0x29 }, // fild m64
        &.{ 0xdf, 0x31 }, // fbstp
        &.{ 0xdf, 0x39 }, // fistp m64
    };
    for (x87, 0..) |bytes, i| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20000;
        m.code(0x1000, bytes);
        if (m.run(1) == EV_ILLEGAL) {
            std.debug.print("x87 encoding {d} reported illegal\n", .{i});
            return error.TestUnexpectedResult;
        }
    }
}

test "x86_64: SSE3/SSSE3/SSE4.1/SSE4.2 encodings decode (no #UD)" {
    // One encoding per instruction of the advertised SSE extensions.
    const enc = [_][]const u8{
        // SSE3
        &.{ 0xf2, 0x0f, 0x7c, 0xc1 }, // haddps
        &.{ 0x66, 0x0f, 0x7c, 0xc1 }, // haddpd
        &.{ 0xf2, 0x0f, 0x7d, 0xc1 }, // hsubps
        &.{ 0x66, 0x0f, 0x7d, 0xc1 }, // hsubpd
        &.{ 0xf3, 0x0f, 0x12, 0xc1 }, // movsldup
        &.{ 0xf3, 0x0f, 0x16, 0xc1 }, // movshdup
        &.{ 0xf2, 0x0f, 0x12, 0xc1 }, // movddup
        &.{ 0xf2, 0x0f, 0xf0, 0x01 }, // lddqu (mem)
        &.{ 0xf2, 0x0f, 0xd0, 0xc1 }, // addsubps
        &.{ 0x66, 0x0f, 0xd0, 0xc1 }, // addsubpd
        // SSE approximate reciprocal/rsqrt (tier-consistent values)
        &.{ 0x0f, 0x52, 0xc1 }, // rsqrtps
        &.{ 0xf3, 0x0f, 0x52, 0xc1 }, // rsqrtss
        &.{ 0x0f, 0x53, 0xc1 }, // rcpps
        &.{ 0xf3, 0x0f, 0x53, 0xc1 }, // rcpss
        // SSSE3
        &.{ 0x66, 0x0f, 0x38, 0x00, 0xc1 }, // pshufb
        &.{ 0x66, 0x0f, 0x38, 0x01, 0xc1 }, // phaddw
        &.{ 0x66, 0x0f, 0x38, 0x02, 0xc1 }, // phaddd
        &.{ 0x66, 0x0f, 0x38, 0x03, 0xc1 }, // phaddsw
        &.{ 0x66, 0x0f, 0x38, 0x04, 0xc1 }, // pmaddubsw
        &.{ 0x66, 0x0f, 0x38, 0x05, 0xc1 }, // phsubw
        &.{ 0x66, 0x0f, 0x38, 0x06, 0xc1 }, // phsubd
        &.{ 0x66, 0x0f, 0x38, 0x07, 0xc1 }, // phsubsw
        &.{ 0x66, 0x0f, 0x38, 0x08, 0xc1 }, // psignb
        &.{ 0x66, 0x0f, 0x38, 0x09, 0xc1 }, // psignw
        &.{ 0x66, 0x0f, 0x38, 0x0a, 0xc1 }, // psignd
        &.{ 0x66, 0x0f, 0x38, 0x0b, 0xc1 }, // pmulhrsw
        &.{ 0x66, 0x0f, 0x38, 0x1c, 0xc1 }, // pabsb
        &.{ 0x66, 0x0f, 0x38, 0x1d, 0xc1 }, // pabsw
        &.{ 0x66, 0x0f, 0x38, 0x1e, 0xc1 }, // pabsd
        // SSE4.1 0F 38
        &.{ 0x66, 0x0f, 0x38, 0x10, 0xc1 }, // pblendvb
        &.{ 0x66, 0x0f, 0x38, 0x14, 0xc1 }, // blendvps
        &.{ 0x66, 0x0f, 0x38, 0x15, 0xc1 }, // blendvpd
        &.{ 0x66, 0x0f, 0x38, 0x17, 0xc1 }, // ptest
        &.{ 0x66, 0x0f, 0x38, 0x20, 0xc1 }, // pmovsxbw
        &.{ 0x66, 0x0f, 0x38, 0x21, 0xc1 }, // pmovsxbd
        &.{ 0x66, 0x0f, 0x38, 0x22, 0xc1 }, // pmovsxbq
        &.{ 0x66, 0x0f, 0x38, 0x23, 0xc1 }, // pmovsxwd
        &.{ 0x66, 0x0f, 0x38, 0x24, 0xc1 }, // pmovsxwq
        &.{ 0x66, 0x0f, 0x38, 0x25, 0xc1 }, // pmovsxdq
        &.{ 0x66, 0x0f, 0x38, 0x28, 0xc1 }, // pmuldq
        &.{ 0x66, 0x0f, 0x38, 0x29, 0xc1 }, // pcmpeqq
        &.{ 0x66, 0x0f, 0x38, 0x2a, 0x01 }, // movntdqa (mem)
        &.{ 0x66, 0x0f, 0x38, 0x2b, 0xc1 }, // packusdw
        &.{ 0x66, 0x0f, 0x38, 0x30, 0xc1 }, // pmovzxbw
        &.{ 0x66, 0x0f, 0x38, 0x31, 0xc1 }, // pmovzxbd
        &.{ 0x66, 0x0f, 0x38, 0x32, 0xc1 }, // pmovzxbq
        &.{ 0x66, 0x0f, 0x38, 0x33, 0xc1 }, // pmovzxwd
        &.{ 0x66, 0x0f, 0x38, 0x34, 0xc1 }, // pmovzxwq
        &.{ 0x66, 0x0f, 0x38, 0x35, 0xc1 }, // pmovzxdq
        &.{ 0x66, 0x0f, 0x38, 0x37, 0xc1 }, // pcmpgtq
        &.{ 0x66, 0x0f, 0x38, 0x38, 0xc1 }, // pminsb
        &.{ 0x66, 0x0f, 0x38, 0x39, 0xc1 }, // pminsd
        &.{ 0x66, 0x0f, 0x38, 0x3a, 0xc1 }, // pminuw
        &.{ 0x66, 0x0f, 0x38, 0x3b, 0xc1 }, // pminud
        &.{ 0x66, 0x0f, 0x38, 0x3c, 0xc1 }, // pmaxsb
        &.{ 0x66, 0x0f, 0x38, 0x3d, 0xc1 }, // pmaxsd
        &.{ 0x66, 0x0f, 0x38, 0x3e, 0xc1 }, // pmaxuw
        &.{ 0x66, 0x0f, 0x38, 0x3f, 0xc1 }, // pmaxud
        &.{ 0x66, 0x0f, 0x38, 0x40, 0xc1 }, // pmulld
        &.{ 0x66, 0x0f, 0x38, 0x41, 0xc1 }, // phminposuw
        // SSE4.1 0F 3A
        &.{ 0x66, 0x0f, 0x3a, 0x08, 0xc1, 0x00 }, // roundps
        &.{ 0x66, 0x0f, 0x3a, 0x09, 0xc1, 0x00 }, // roundpd
        &.{ 0x66, 0x0f, 0x3a, 0x0a, 0xc1, 0x00 }, // roundss
        &.{ 0x66, 0x0f, 0x3a, 0x0b, 0xc1, 0x00 }, // roundsd
        &.{ 0x66, 0x0f, 0x3a, 0x0c, 0xc1, 0x05 }, // blendps
        &.{ 0x66, 0x0f, 0x3a, 0x0d, 0xc1, 0x02 }, // blendpd
        &.{ 0x66, 0x0f, 0x3a, 0x0e, 0xc1, 0x00 }, // pblendw
        &.{ 0x66, 0x0f, 0x3a, 0x0f, 0xc1, 0x01 }, // palignr
        &.{ 0x66, 0x0f, 0x3a, 0x14, 0xc1, 0x00 }, // pextrb
        &.{ 0x66, 0x0f, 0x3a, 0x15, 0xc1, 0x00 }, // pextrw
        &.{ 0x66, 0x0f, 0x3a, 0x16, 0xc1, 0x00 }, // pextrd
        &.{ 0x66, 0x48, 0x0f, 0x3a, 0x16, 0xc1, 0x00 }, // pextrq
        &.{ 0x66, 0x0f, 0x3a, 0x17, 0xc1, 0x00 }, // extractps
        &.{ 0x66, 0x0f, 0x3a, 0x20, 0xc1, 0x00 }, // pinsrb
        &.{ 0x66, 0x0f, 0x3a, 0x21, 0xc1, 0x00 }, // insertps
        &.{ 0x66, 0x0f, 0x3a, 0x22, 0xc1, 0x00 }, // pinsrd
        &.{ 0x66, 0x48, 0x0f, 0x3a, 0x22, 0xc1, 0x00 }, // pinsrq
        &.{ 0x66, 0x0f, 0x3a, 0x40, 0xc1, 0x00 }, // dpps
        &.{ 0x66, 0x0f, 0x3a, 0x41, 0xc1, 0x00 }, // dppd
        &.{ 0x66, 0x0f, 0x3a, 0x42, 0xc1, 0x00 }, // mpsadbw
        // SSE4.2
        &.{ 0xf2, 0x0f, 0x38, 0xf0, 0xc1 }, // crc32 r/m8
        &.{ 0xf2, 0x0f, 0x38, 0xf1, 0xc1 }, // crc32 r/m32
        &.{ 0x66, 0x0f, 0x3a, 0x60, 0xca, 0x00 }, // pcmpestrm
        &.{ 0x66, 0x0f, 0x3a, 0x61, 0xca, 0x00 }, // pcmpestri
        &.{ 0x66, 0x0f, 0x3a, 0x62, 0xca, 0x00 }, // pcmpistrm
        &.{ 0x66, 0x0f, 0x3a, 0x63, 0xca, 0x00 }, // pcmpistri
        // POPCNT
        &.{ 0xf3, 0x0f, 0xb8, 0xc1 }, // popcnt
    };
    for (enc, 0..) |bytes, i| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20000;
        m.code(0x1000, bytes);
        if (m.run(1) == EV_ILLEGAL) {
            std.debug.print("SSE extension encoding {d} reported illegal\n", .{i});
            return error.TestUnexpectedResult;
        }
    }
}

test "x86_64: cpuid leaf 7 advertises BMI/AVX2/ADX/SHA/GFNI" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.code(0x1000, &[_]u8{
        0xb8, 0x07, 0x00, 0x00, 0x00, // mov eax, 7
        0x31, 0xc9, // xor ecx, ecx
        0x0f, 0xa2, // cpuid
    });
    _ = m.run(3);
    const ebx = m.regs.rbx;
    const ecx = m.regs.rcx;
    try t.expect(ebx & (1 << 3) != 0); // BMI1
    try t.expect(ebx & (1 << 5) != 0); // AVX2
    try t.expect(ebx & (1 << 8) != 0); // BMI2
    try t.expect(ebx & (1 << 19) != 0); // ADX
    try t.expect(ebx & (1 << 29) != 0); // SHA
    try t.expect(ecx & (1 << 8) != 0); // GFNI
    try t.expect(ebx & (@as(u64, 1) << 16) != 0); // AVX512F advertised
    try t.expect(ebx & (@as(u64, 1) << 17) != 0); // AVX512DQ
    try t.expect(ebx & (@as(u64, 1) << 28) != 0); // AVX512CD
    try t.expect(ebx & (@as(u64, 1) << 30) != 0); // AVX512BW
    try t.expect(ebx & (@as(u64, 1) << 31) != 0); // AVX512VL
    const avx512_clear = [_]u6{ 21, 26, 27 };
    for (avx512_clear) |bit| {
        try t.expect(ebx & (@as(u64, 1) << bit) == 0);
    }
}

test "x86_64: AES/PCLMULQDQ and BMI encodings decode (no #UD)" {
    const enc = [_][]const u8{
        // AES-NI / PCLMULQDQ
        &.{ 0x66, 0x0f, 0x38, 0xdb, 0xc1 }, // aesimc
        &.{ 0x66, 0x0f, 0x38, 0xdc, 0xc1 }, // aesenc
        &.{ 0x66, 0x0f, 0x38, 0xdd, 0xc1 }, // aesenclast
        &.{ 0x66, 0x0f, 0x38, 0xde, 0xc1 }, // aesdec
        &.{ 0x66, 0x0f, 0x38, 0xdf, 0xc1 }, // aesdeclast
        &.{ 0x66, 0x0f, 0x3a, 0xdf, 0xc1, 0x01 }, // aeskeygenassist
        &.{ 0x66, 0x0f, 0x3a, 0x44, 0xc1, 0x00 }, // pclmulqdq
        // BMI1
        &.{ 0xc4, 0xe2, 0xf0, 0xf2, 0xc2 }, // andn rax,rcx,rdx
        &.{ 0xc4, 0xe2, 0xe8, 0xf7, 0xc1 }, // bextr rax,rcx,rdx
        &.{ 0xc4, 0xe2, 0xf8, 0xf3, 0xd9 }, // blsi rax,rcx
        &.{ 0xc4, 0xe2, 0xf8, 0xf3, 0xd1 }, // blsmsk rax,rcx
        &.{ 0xc4, 0xe2, 0xf8, 0xf3, 0xc9 }, // blsr rax,rcx
        // BMI2
        &.{ 0xc4, 0xe2, 0xe8, 0xf5, 0xc1 }, // bzhi rax,rcx,rdx
        &.{ 0xc4, 0xe2, 0xf3, 0xf6, 0xc2 }, // mulx rax,rcx,rdx
        &.{ 0xc4, 0xe2, 0xeb, 0xf5, 0xc1 }, // pdep rax,rcx,rdx
        &.{ 0xc4, 0xe2, 0xea, 0xf5, 0xc1 }, // pext rax,rcx,rdx
        &.{ 0xc4, 0xe3, 0xfb, 0xf0, 0xc1, 0x01 }, // rorx rax,rcx,1
        &.{ 0xc4, 0xe2, 0xe9, 0xf7, 0xc1 }, // shlx rax,rcx,rdx
        &.{ 0xc4, 0xe2, 0xea, 0xf7, 0xc1 }, // sarx rax,rcx,rdx
        &.{ 0xc4, 0xe2, 0xeb, 0xf7, 0xc1 }, // shrx rax,rcx,rdx
        &.{ 0xc4, 0xe2, 0x70, 0xf2, 0xc2 }, // andn eax,ecx,edx
        &.{ 0xc4, 0xe2, 0x73, 0xf6, 0xc2 }, // mulx eax,ecx,edx
    };
    for (enc, 0..) |bytes, i| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.code(0x1000, bytes);
        if (m.run(1) == EV_ILLEGAL) {
            std.debug.print("AES/BMI encoding {d} reported illegal\n", .{i});
            return error.TestUnexpectedResult;
        }
    }
    // VEX encodings outside the implemented BMI/AVX subset stay #UD.
    const invalid = [_][]const u8{
        &.{ 0x0f, 0xc7, 0xf0 }, // rdrand eax (not implemented)
        &.{ 0x0f, 0xc7, 0xf8 }, // rdseed eax (not implemented)
    };
    for (invalid) |bytes| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.code(0x1000, bytes);
        try t.expectEqual(EV_ILLEGAL, m.run(1));
    }
}

test "x86_64: AVX/AVX2 subset decodes and executes" {
    const enc = [_][]const u8{
        &.{ 0xc5, 0xf4, 0x58, 0xc2 }, // vaddps ymm0,ymm1,ymm2
        &.{ 0xc5, 0xf4, 0x5c, 0xc2 }, // vsubps
        &.{ 0xc5, 0xf4, 0x59, 0xc2 }, // vmulps
        &.{ 0xc5, 0xf4, 0x5e, 0xc2 }, // vdivps
        &.{ 0xc5, 0xf4, 0x57, 0xc2 }, // vxorps
        &.{ 0xc5, 0xf4, 0x54, 0xc2 }, // vandps
        &.{ 0xc5, 0xf4, 0x56, 0xc2 }, // vorps
        &.{ 0xc5, 0xf5, 0xef, 0xc2 }, // vpxor
        &.{ 0xc5, 0xf5, 0xfe, 0xc2 }, // vpaddd
        &.{ 0xc5, 0xf4, 0xc6, 0xc2, 0x1b }, // vshufps
        &.{ 0xc4, 0xe3, 0x75, 0x06, 0xc2, 0x20 }, // vperm2f128
        &.{ 0xc4, 0xe2, 0x7d, 0x18, 0x01 }, // vbroadcastss (mem)
        &.{ 0xc5, 0xfc, 0x10, 0xc1 }, // vmovups ymm0,ymm1
        &.{ 0xc5, 0xfc, 0x11, 0xc1 }, // vmovups ymm1,ymm0
        &.{ 0xc5, 0xfc, 0x28, 0xc1 }, // vmovaps ymm0,ymm1
        &.{ 0xc5, 0xfc, 0x29, 0xc1 }, // vmovaps ymm1,ymm0
        &.{ 0xc5, 0xfe, 0x6f, 0xc1 }, // vmovdqu ymm0,ymm1
        &.{ 0xc5, 0xfe, 0x7f, 0xc1 }, // vmovdqu ymm1,ymm0
        &.{ 0xc5, 0xfd, 0x6f, 0xc1 }, // vmovdqa ymm0,ymm1
        &.{ 0xc5, 0xfd, 0x7f, 0xc1 }, // vmovdqa ymm1,ymm0
        &.{ 0xc5, 0xf8, 0x77 }, // vzeroupper
        &.{ 0xc5, 0xfc, 0x77 }, // vzeroall
    };
    for (enc, 0..) |bytes, i| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20000;
        m.code(0x1000, bytes);
        if (m.run(1) == EV_ILLEGAL) {
            std.debug.print("AVX encoding {d} reported illegal\n", .{i});
            return error.TestUnexpectedResult;
        }
    }

    // VEX.128 zeroes the upper half; legacy SSE preserves it.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[0] = .{ 1, 2 };
        m.regs.ymm_hi[0] = .{ 3, 4 };
        m.regs.xmm[1] = .{ 5, 6 };
        m.code(0x1000, &[_]u8{ 0xc5, 0xf8, 0x10, 0xc1 }); // vmovups xmm0,xmm1
        _ = m.run(1);
        try t.expectEqual(@as(u64, 5), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 6), m.regs.xmm[0][1]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][0]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][1]);
    }
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[0] = .{ 1, 2 };
        m.regs.ymm_hi[0] = .{ 3, 4 };
        m.regs.xmm[1] = .{ 5, 6 };
        m.code(0x1000, &[_]u8{ 0x0f, 0x10, 0xc1 }); // movups (legacy)
        _ = m.run(1);
        try t.expectEqual(@as(u64, 5), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 3), m.regs.ymm_hi[0][0]);
        try t.expectEqual(@as(u64, 4), m.regs.ymm_hi[0][1]);
    }

    // 256-bit load/store round trip.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        for (0..4) |i| std.mem.writeInt(u64, m.at(0x20000)[i * 8 ..][0..8], 0x1111_0000 + i, .little);
        m.regs.rcx = 0x20000;
        m.code(0x1000, &[_]u8{ 0xc5, 0xfc, 0x10, 0x01 }); // vmovups ymm0,[rcx]
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x1111_0000), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0x1111_0003), m.regs.ymm_hi[0][1]);
        var n = try Machine.init(t.allocator);
        defer n.deinit();
        n.mapData(0x20000, 1);
        n.regs.xmm[0] = .{ 0x2222_0000, 0x2222_0001 };
        n.regs.ymm_hi[0] = .{ 0x2222_0002, 0x2222_0003 };
        n.regs.rcx = 0x20000;
        n.code(0x1000, &[_]u8{ 0xc5, 0xfc, 0x11, 0x01 }); // vmovups [rcx],ymm0
        _ = n.run(1);
        try t.expectEqual(@as(u64, 0x2222_0000), std.mem.readInt(u64, n.at(0x20000)[0..8], .little));
        try t.expectEqual(@as(u64, 0x2222_0003), std.mem.readInt(u64, n.at(0x20018)[0..8], .little));
    }

    // VMOVAPS faults on a misaligned 32-byte operand.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20001;
        m.code(0x1000, &[_]u8{ 0xc5, 0xfc, 0x28, 0x01 }); // vmovaps ymm0,[rcx]
        try t.expectEqual(EV_MISALIGNED, m.run(1));
    }
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20020;
        m.code(0x1000, &[_]u8{ 0xc5, 0xfc, 0x28, 0x01 });
        try t.expect(m.run(1) != EV_MISALIGNED and m.run(1) != EV_ILLEGAL);
    }

    // VEX encodings outside the subset stay #UD.
    const invalid = [_][]const u8{
        &.{ 0x0f, 0xc7, 0xf0 }, // rdrand eax (not implemented)
        &.{ 0x0f, 0xc7, 0xf8 }, // rdseed eax (not implemented)
    };
    for (invalid) |bytes| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.code(0x1000, bytes);
        try t.expectEqual(EV_ILLEGAL, m.run(1));
    }
}

test "x86_64: AVX/AVX2 integer subset corpus (no #UD)" {
    // One representative encoding per implemented mnemonic/operand form. All
    // memory operands point at a mapped, 32-byte aligned page. Anything not
    // implemented must remain #UD (checked separately).
    const enc = [_][]const u8{
        &.{ 0xc5, 0xf5, 0xdb, 0xc2 }, // vpand %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xdf, 0xc2 }, // vpandn %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xeb, 0xc2 }, // vpor %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xfc, 0xc2 }, // vpaddb %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xfd, 0xc2 }, // vpaddw %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xfe, 0xc2 }, // vpaddd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xd4, 0xc2 }, // vpaddq %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xf8, 0xc2 }, // vpsubb %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xf9, 0xc2 }, // vpsubw %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xfa, 0xc2 }, // vpsubd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xfb, 0xc2 }, // vpsubq %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xec, 0xc2 }, // vpaddsb %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xed, 0xc2 }, // vpaddsw %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xdc, 0xc2 }, // vpaddusb %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xdd, 0xc2 }, // vpaddusw %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xe8, 0xc2 }, // vpsubsb %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xe9, 0xc2 }, // vpsubsw %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xd8, 0xc2 }, // vpsubusb %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xd9, 0xc2 }, // vpsubusw %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x74, 0xc2 }, // vpcmpeqb %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x75, 0xc2 }, // vpcmpeqw %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x76, 0xc2 }, // vpcmpeqd %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x29, 0xc2 }, // vpcmpeqq %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x64, 0xc2 }, // vpcmpgtb %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x65, 0xc2 }, // vpcmpgtw %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x66, 0xc2 }, // vpcmpgtd %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x37, 0xc2 }, // vpcmpgtq %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x00, 0xc2 }, // vpshufb %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x00, 0x01 }, // vpshufb (%rcx), %ymm1, %ymm0
        &.{ 0xc5, 0xfd, 0x70, 0xc2, 0x1b }, // vpshufd $0x1b, %ymm2, %ymm0
        &.{ 0xc5, 0xfe, 0x70, 0xc2, 0x1b }, // vpshufhw $0x1b, %ymm2, %ymm0
        &.{ 0xc5, 0xff, 0x70, 0xc2, 0x1b }, // vpshuflw $0x1b, %ymm2, %ymm0
        &.{ 0xc5, 0xf5, 0x60, 0xc2 }, // vpunpcklbw %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x61, 0xc2 }, // vpunpcklwd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x62, 0xc2 }, // vpunpckldq %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x6c, 0xc2 }, // vpunpcklqdq %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x68, 0xc2 }, // vpunpckhbw %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x69, 0xc2 }, // vpunpckhwd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x6a, 0xc2 }, // vpunpckhdq %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x6d, 0xc2 }, // vpunpckhqdq %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x63, 0xc2 }, // vpacksswb %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x6b, 0xc2 }, // vpackssdw %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x67, 0xc2 }, // vpackuswb %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x2b, 0xc2 }, // vpackusdw %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xd5, 0xc2 }, // vpmullw %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x40, 0xc2 }, // vpmulld %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xf4, 0xc2 }, // vpmuludq %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x28, 0xc2 }, // vpmuldq %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xe5, 0xc2 }, // vpmulhw %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xe4, 0xc2 }, // vpmulhuw %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xf5, 0xc2 }, // vpmaddwd %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x04, 0xc2 }, // vpmaddubsw %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x0b, 0xc2 }, // vpmulhrsw %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xfd, 0x71, 0xf2, 0x03 }, // vpsllw $3, %ymm2, %ymm0
        &.{ 0xc5, 0xfd, 0x72, 0xf2, 0x03 }, // vpslld $3, %ymm2, %ymm0
        &.{ 0xc5, 0xfd, 0x73, 0xf2, 0x03 }, // vpsllq $3, %ymm2, %ymm0
        &.{ 0xc5, 0xfd, 0x71, 0xd2, 0x03 }, // vpsrlw $3, %ymm2, %ymm0
        &.{ 0xc5, 0xfd, 0x72, 0xd2, 0x03 }, // vpsrld $3, %ymm2, %ymm0
        &.{ 0xc5, 0xfd, 0x73, 0xd2, 0x03 }, // vpsrlq $3, %ymm2, %ymm0
        &.{ 0xc5, 0xfd, 0x71, 0xe2, 0x03 }, // vpsraw $3, %ymm2, %ymm0
        &.{ 0xc5, 0xfd, 0x72, 0xe2, 0x03 }, // vpsrad $3, %ymm2, %ymm0
        &.{ 0xc5, 0xf5, 0xf1, 0xc2 }, // vpsllw %xmm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xf2, 0xc2 }, // vpslld %xmm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xf3, 0xc2 }, // vpsllq %xmm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xd1, 0xc2 }, // vpsrlw %xmm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xd2, 0xc2 }, // vpsrld %xmm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xd3, 0xc2 }, // vpsrlq %xmm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xe1, 0xc2 }, // vpsraw %xmm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xe2, 0xc2 }, // vpsrad %xmm2, %ymm1, %ymm0
        &.{ 0xc5, 0xfd, 0x73, 0xfa, 0x03 }, // vpslldq $3, %ymm2, %ymm0
        &.{ 0xc5, 0xfd, 0x73, 0xda, 0x03 }, // vpsrldq $3, %ymm2, %ymm0
        &.{ 0xc4, 0xe3, 0x75, 0x0c, 0xc2, 0x05 }, // vblendps $5, %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x75, 0x0d, 0xc2, 0x05 }, // vblendpd $5, %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x75, 0x0e, 0xc2, 0x05 }, // vpblendw $5, %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x75, 0x02, 0xc2, 0x05 }, // vpblendd $5, %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x75, 0x4c, 0xc2, 0x30 }, // vpblendvb %ymm3, %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x75, 0x4a, 0xc2, 0x30 }, // vblendvps %ymm3, %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x75, 0x4b, 0xc2, 0x30 }, // vblendvpd %ymm3, %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x75, 0x18, 0xc2, 0x01 }, // vinsertf128 $1, %xmm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x7d, 0x19, 0xd0, 0x01 }, // vextractf128 $1, %ymm2, %xmm0
        &.{ 0xc4, 0xe3, 0x75, 0x38, 0xc2, 0x01 }, // vinserti128 $1, %xmm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x7d, 0x39, 0xd0, 0x01 }, // vextracti128 $1, %ymm2, %xmm0
        &.{ 0xc4, 0xe3, 0x75, 0x18, 0x01, 0x01 }, // vinsertf128 $1, (%rcx), %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x7d, 0x19, 0x11, 0x01 }, // vextractf128 $1, %ymm2, (%rcx)
        &.{ 0xc4, 0xe3, 0x7d, 0x04, 0xc2, 0x1b }, // vpermilps $0x1b, %ymm2, %ymm0
        &.{ 0xc4, 0xe3, 0x7d, 0x05, 0xc2, 0x1b }, // vpermilpd $0x1b, %ymm2, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x0c, 0xc2 }, // vpermilps %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x0d, 0xc2 }, // vpermilpd %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x0c, 0x01 }, // vpermilps (%rcx), %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x36, 0xc2 }, // vpermd %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x36, 0x01 }, // vpermd (%rcx), %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x16, 0xc2 }, // vpermps %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0xfd, 0x00, 0xc2, 0x1b }, // vpermq $0x1b, %ymm2, %ymm0
        &.{ 0xc4, 0xe3, 0xfd, 0x01, 0xc2, 0x1b }, // vpermpd $0x1b, %ymm2, %ymm0
        &.{ 0xc4, 0xe3, 0x75, 0x46, 0xc2, 0x20 }, // vperm2i128 $0x20, %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x75, 0x06, 0xc2, 0x20 }, // vperm2f128 $0x20, %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x08, 0xc2 }, // vpsignb %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x09, 0xc2 }, // vpsignw %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x0a, 0xc2 }, // vpsignd %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x1c, 0xc2 }, // vpabsb %ymm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x1d, 0xc2 }, // vpabsw %ymm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x1e, 0xc2 }, // vpabsd %ymm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x20, 0xc2 }, // vpmovsxbw %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x21, 0xc2 }, // vpmovsxbd %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x22, 0xc2 }, // vpmovsxbq %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x23, 0xc2 }, // vpmovsxwd %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x24, 0xc2 }, // vpmovsxwq %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x25, 0xc2 }, // vpmovsxdq %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x30, 0xc2 }, // vpmovzxbw %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x31, 0xc2 }, // vpmovzxbd %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x32, 0xc2 }, // vpmovzxbq %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x33, 0xc2 }, // vpmovzxwd %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x34, 0xc2 }, // vpmovzxwq %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x35, 0xc2 }, // vpmovzxdq %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x20, 0x01 }, // vpmovsxbw (%rcx), %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x30, 0x01 }, // vpmovzxbw (%rcx), %ymm0
        &.{ 0xc5, 0xfd, 0xd7, 0xc2 }, // vpmovmskb %ymm2, %eax
        &.{ 0xc5, 0xf9, 0xd7, 0xc2 }, // vpmovmskb %xmm2, %eax
        &.{ 0xc4, 0xe2, 0x75, 0x2c, 0x01 }, // vmaskmovps (%rcx), %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x2d, 0x01 }, // vmaskmovpd (%rcx), %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x8c, 0x01 }, // vpmaskmovd (%rcx), %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0xf5, 0x8c, 0x01 }, // vpmaskmovq (%rcx), %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x6d, 0x2e, 0x09 }, // vmaskmovps %ymm1, %ymm2, (%rcx)
        &.{ 0xc4, 0xe2, 0x6d, 0x2f, 0x09 }, // vmaskmovpd %ymm1, %ymm2, (%rcx)
        &.{ 0xc4, 0xe2, 0x6d, 0x8e, 0x09 }, // vpmaskmovd %ymm1, %ymm2, (%rcx)
        &.{ 0xc4, 0xe2, 0xed, 0x8e, 0x09 }, // vpmaskmovq %ymm1, %ymm2, (%rcx)
        &.{ 0xc5, 0xf9, 0xf7, 0xca }, // vmaskmovdqu %xmm2, %xmm1
        &.{ 0xc5, 0xfc, 0x2b, 0x09 }, // vmovntps %ymm1, (%rcx)
        &.{ 0xc5, 0xfd, 0x2b, 0x09 }, // vmovntpd %ymm1, (%rcx)
        &.{ 0xc5, 0xfd, 0xe7, 0x09 }, // vmovntdq %ymm1, (%rcx)
        &.{ 0xc4, 0xe2, 0x7d, 0x2a, 0x01 }, // vmovntdqa (%rcx), %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x78, 0xc2 }, // vpbroadcastb %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x79, 0xc2 }, // vpbroadcastw %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x58, 0xc2 }, // vpbroadcastd %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x59, 0xc2 }, // vpbroadcastq %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x78, 0x01 }, // vpbroadcastb (%rcx), %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x58, 0x01 }, // vpbroadcastd (%rcx), %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x18, 0xc2 }, // vbroadcastss %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x19, 0xc2 }, // vbroadcastsd %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x1a, 0x01 }, // vbroadcastf128 (%rcx), %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x5a, 0x01 }, // vbroadcasti128 (%rcx), %ymm0
        &.{ 0xc5, 0xf5, 0xda, 0xc2 }, // vpminub %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xea, 0xc2 }, // vpminsw %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xde, 0xc2 }, // vpmaxub %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xee, 0xc2 }, // vpmaxsw %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x38, 0xc2 }, // vpminsb %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x39, 0xc2 }, // vpminsd %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x3a, 0xc2 }, // vpminuw %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x3b, 0xc2 }, // vpminud %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x3c, 0xc2 }, // vpmaxsb %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x3d, 0xc2 }, // vpmaxsd %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x3e, 0xc2 }, // vpmaxuw %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x3f, 0xc2 }, // vpmaxud %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x01, 0xc2 }, // vphaddw %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x02, 0xc2 }, // vphaddd %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x03, 0xc2 }, // vphaddsw %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x05, 0xc2 }, // vphsubw %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x06, 0xc2 }, // vphsubd %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x07, 0xc2 }, // vphsubsw %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x75, 0x0f, 0xc2, 0x05 }, // vpalignr $5, %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x75, 0x0f, 0xc2, 0x1f }, // vpalignr $31, %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xf6, 0xc2 }, // vpsadbw %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xe0, 0xc2 }, // vpavgb %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xe3, 0xc2 }, // vpavgw %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xc6, 0xc2, 0x05 }, // vshufpd $5, %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x7d, 0x17, 0xca }, // vptest %ymm2, %ymm1
        &.{ 0xc5, 0xf5, 0xfc, 0x01 }, // vpaddb (%rcx), %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x75, 0x0f, 0x01, 0x05 }, // vpalignr $5, (%rcx), %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x75, 0x0c, 0x01, 0x05 }, // vblendps $5, (%rcx), %ymm1, %ymm0
    };
    for (enc, 0..) |bytes, i| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 4);
        m.regs.rcx = 0x20000;
        m.regs.rdi = 0x20000;
        m.regs.xmm[1] = .{ 0x0706050403020100, 0x0f0e0d0c0b0a0908 };
        m.regs.xmm[2] = .{ 0x1716151413121110, 0x1f1e1d1c1b1a1918 };
        m.regs.xmm[3] = .{ 0x8080808080808080, 0x8080808080808080 };
        m.code(0x1000, bytes);
        const e = m.run(1);
        if (e == EV_ILLEGAL) {
            std.debug.print("AVX corpus encoding {d} reported illegal\n", .{i});
            return error.TestUnexpectedResult;
        }
    }
}

test "x86_64: AVX/AVX2 lane rules, immediate edges and precise faults" {
    // PALIGNR imm 16..31 reaches into the destination half; >=32 is zero.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 0x0706050403020100, 0x0f0e0d0c0b0a0908 };
        m.regs.xmm[2] = .{ 0x1716151413121110, 0x1f1e1d1c1b1a1918 };
        m.regs.ymm_hi[0] = .{ 0xaa, 0xbb };
        m.code(0x1000, &[_]u8{ 0xc4, 0xe3, 0x75, 0x0f, 0xc2, 0x1f }); // vpalignr $31
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x0f), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0), m.regs.xmm[0][1]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][0]);
    }
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 0x0706050403020100, 0x0f0e0d0c0b0a0908 };
        m.regs.xmm[2] = .{ 0x1716151413121110, 0x1f1e1d1c1b1a1918 };
        m.code(0x1000, &[_]u8{ 0xc4, 0xe3, 0x75, 0x0f, 0xc2, 0x20 }); // vpalignr $32
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0), m.regs.xmm[0][1]);
    }

    // PSHUFB zeroes an output byte whose control byte has bit 7 set.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 0x1111111111111111, 0x2222222222222222 };
        m.regs.xmm[2] = .{ 0x8080808080808080, 0x8080808080808080 };
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x71, 0x00, 0xc2 }); // vpshufb xmm
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0), m.regs.xmm[0][1]);
    }

    // VPERMD takes indices from VEX.vvvv and masks them with 7.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 0xffffffffffffffff, 0xffffffffffffffff };
        m.regs.ymm_hi[1] = .{ 0xffffffffffffffff, 0xffffffffffffffff };
        m.regs.xmm[2] = .{ 10 | (11 << 32), 12 | (13 << 32) };
        m.regs.ymm_hi[2] = .{ 14 | (15 << 32), 16 | (17 << 32) };
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x75, 0x36, 0xc2 }); // vpermd
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x00000011_00000011), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0x00000011_00000011), m.regs.ymm_hi[0][0]);
    }

    // VEX.128 zeroes the upper half; legacy SSE preserves it.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 1, 2 };
        m.regs.xmm[2] = .{ 3, 4 };
        m.regs.ymm_hi[0] = .{ 0xaaaa, 0xbbbb };
        m.code(0x1000, &[_]u8{ 0xc5, 0xf1, 0xfc, 0xc2 }); // vpaddb xmm0,xmm1,xmm2
        _ = m.run(1);
        try t.expectEqual(@as(u64, 4), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 6), m.regs.xmm[0][1]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][0]);
    }
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 1, 2 };
        m.regs.xmm[2] = .{ 3, 4 };
        m.regs.ymm_hi[1] = .{ 0x111, 0x222 };
        m.code(0x1000, &[_]u8{ 0x66, 0x0f, 0xfc, 0xca }); // paddb xmm1,xmm2
        _ = m.run(1);
        try t.expectEqual(@as(u64, 4), m.regs.xmm[1][0]);
        try t.expectEqual(@as(u64, 0x111), m.regs.ymm_hi[1][0]);
        try t.expectEqual(@as(u64, 0x222), m.regs.ymm_hi[1][1]);
    }

    // A 32-byte store that straddles into an unmapped page must leave the
    // mapped page untouched (all 32 bytes are probed before the first store).
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        for (m.at(0x20ff0)[0..16]) |*b| b.* = 0xaa;
        m.regs.rcx = 0x20ff0;
        m.regs.xmm[0] = .{ 0x1111, 0x2222 };
        m.regs.ymm_hi[0] = .{ 0x3333, 0x4444 };
        m.code(0x1000, &[_]u8{ 0xc5, 0xfc, 0x11, 0x01 }); // vmovups [rcx],ymm0
        try t.expectEqual(EV_FAULT, m.run(1));
        for (m.at(0x20ff0)[0..16]) |b| try t.expectEqual(@as(u8, 0xaa), b);
    }

    // PMOVSX reads exactly 8 bytes for VEX.128 (a 16-byte read would fault at
    // the end of the page), and 16 bytes for VEX.256.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        for (0..8) |i| m.at(0x20ff8)[i] = @intCast(i);
        m.regs.rcx = 0x20ff8;
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x79, 0x20, 0x01 }); // vpmovsxbw xmm0,[rcx]
        try t.expect(m.run(1) != EV_FAULT);
    }
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rcx = 0x20ff8;
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x7d, 0x20, 0x01 }); // vpmovsxbw ymm0,[rcx]
        try t.expectEqual(EV_FAULT, m.run(1));
    }

    // VPBROADCASTB reads one byte; VPBROADCASTW reads two.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.at(0x20fff)[0] = 0x5a;
        m.regs.rcx = 0x20fff;
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x7d, 0x78, 0x01 }); // vpbroadcastb
        try t.expect(m.run(1) != EV_FAULT);
        try t.expectEqual(@as(u64, 0x5a5a5a5a5a5a5a5a), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0x5a5a5a5a5a5a5a5a), m.regs.ymm_hi[0][1]);
    }
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rcx = 0x20fff;
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x7d, 0x79, 0x01 }); // vpbroadcastw
        try t.expectEqual(EV_FAULT, m.run(1));
    }

    // VMASKMOV suppresses faults for masked-off elements.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rcx = 0x30000; // unmapped
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x75, 0x2c, 0x01 }); // vmaskmovps ymm0,[rcx],ymm1
        try t.expect(m.run(1) != EV_FAULT);
        try t.expectEqual(@as(u64, 0), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][1]);
    }
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rcx = 0x30000;
        m.regs.xmm[1] = .{ 0xffffffffffffffff, 0xffffffffffffffff };
        m.regs.ymm_hi[1] = .{ 0xffffffffffffffff, 0xffffffffffffffff };
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x75, 0x2c, 0x01 });
        try t.expectEqual(EV_FAULT, m.run(1));
    }

    // Aligned non-temporal forms fault on a 32-byte-misaligned address.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20010;
        m.code(0x1000, &[_]u8{ 0xc5, 0xfd, 0xe7, 0x01 }); // vmovntdq
        try t.expectEqual(EV_MISALIGNED, m.run(1));
    }
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20010;
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x7d, 0x2a, 0x01 }); // vmovntdqa
        try t.expectEqual(EV_MISALIGNED, m.run(1));
    }

    // VMASKMOVDQU stores data from ModRM.reg using the mask in ModRM.rm.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        for (m.at(0x20000)[0..16]) |*b| b.* = 0xaa;
        m.regs.rdi = 0x20000;
        m.regs.xmm[1] = .{ 0x0706050403020100, 0x0f0e0d0c0b0a0908 };
        m.regs.xmm[2] = .{ 0x8080808080808080, 0x8080808080808080 };
        m.code(0x1000, &[_]u8{ 0xc5, 0xf9, 0xf7, 0xca }); // vmaskmovdqu xmm2,xmm1
        _ = m.run(1);
        for (0..16) |i| try t.expectEqual(@as(u8, @intCast(i)), m.at(0x20000)[i]);
    }
}

test "x86_64: AVX Stage AVX-3 corpus (no #UD)" {
    // One representative encoding per new mnemonic/operand form. Memory
    // operands point at mapped, aligned pages; gather masks are zero so the
    // corpus only checks decoding.
    const enc = [_][]const u8{
        &.{ 0xc5, 0xfd, 0x10, 0xca }, // vmovupd %ymm2, %ymm1
        &.{ 0xc5, 0xfd, 0x10, 0x08 }, // vmovupd (%rax), %ymm1
        &.{ 0xc5, 0xfd, 0x28, 0xca }, // vmovapd %ymm2, %ymm1
        &.{ 0xc5, 0xfd, 0x11, 0x00 }, // vmovupd %ymm0, (%rax)
        &.{ 0xc5, 0xf2, 0x10, 0xc2 }, // vmovss %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xfa, 0x10, 0x00 }, // vmovss (%rax), %xmm0
        &.{ 0xc5, 0xfa, 0x11, 0x00 }, // vmovss %xmm0, (%rax)
        &.{ 0xc5, 0xf3, 0x10, 0xc2 }, // vmovsd %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xfb, 0x10, 0x00 }, // vmovsd (%rax), %xmm0
        &.{ 0xc5, 0xfb, 0x11, 0x00 }, // vmovsd %xmm0, (%rax)
        &.{ 0xc5, 0xf0, 0x12, 0x00 }, // vmovlps (%rax), %xmm1, %xmm0
        &.{ 0xc5, 0xf8, 0x13, 0x00 }, // vmovlps %xmm0, (%rax)
        &.{ 0xc5, 0xf0, 0x16, 0x00 }, // vmovhps (%rax), %xmm1, %xmm0
        &.{ 0xc5, 0xf8, 0x17, 0x00 }, // vmovhps %xmm0, (%rax)
        &.{ 0xc5, 0xf1, 0x12, 0x00 }, // vmovlpd (%rax), %xmm1, %xmm0
        &.{ 0xc5, 0xf9, 0x13, 0x00 }, // vmovlpd %xmm0, (%rax)
        &.{ 0xc5, 0xf1, 0x16, 0x00 }, // vmovhpd (%rax), %xmm1, %xmm0
        &.{ 0xc5, 0xf9, 0x17, 0x00 }, // vmovhpd %xmm0, (%rax)
        &.{ 0xc5, 0xf0, 0x12, 0xc2 }, // vmovhlps %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf0, 0x16, 0xc2 }, // vmovlhps %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf4, 0x14, 0xc2 }, // vunpcklps %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf4, 0x15, 0xc2 }, // vunpckhps %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x14, 0xc2 }, // vunpcklpd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x15, 0xc2 }, // vunpckhpd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf4, 0x58, 0xc2 }, // vaddps %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x58, 0xc2 }, // vaddpd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf2, 0x58, 0xc2 }, // vaddss %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf3, 0x58, 0xc2 }, // vaddsd %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf4, 0x5c, 0xc2 }, // vsubps %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x5c, 0xc2 }, // vsubpd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf2, 0x5c, 0xc2 }, // vsubss %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf3, 0x5c, 0xc2 }, // vsubsd %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf4, 0x59, 0xc2 }, // vmulps %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x59, 0xc2 }, // vmulpd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf2, 0x59, 0xc2 }, // vmulss %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf3, 0x59, 0xc2 }, // vmulsd %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf4, 0x5e, 0xc2 }, // vdivps %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x5e, 0xc2 }, // vdivpd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf2, 0x5e, 0xc2 }, // vdivss %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf3, 0x5e, 0xc2 }, // vdivsd %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf4, 0x5d, 0xc2 }, // vminps %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x5d, 0xc2 }, // vminpd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf2, 0x5d, 0xc2 }, // vminss %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf3, 0x5d, 0xc2 }, // vminsd %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf4, 0x5f, 0xc2 }, // vmaxps %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x5f, 0xc2 }, // vmaxpd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf2, 0x5f, 0xc2 }, // vmaxss %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf3, 0x5f, 0xc2 }, // vmaxsd %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xfc, 0x51, 0xc2 }, // vsqrtps %ymm2, %ymm0
        &.{ 0xc5, 0xfd, 0x51, 0xc2 }, // vsqrtpd %ymm2, %ymm0
        &.{ 0xc5, 0xf2, 0x51, 0xc2 }, // vsqrtss %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf3, 0x51, 0xc2 }, // vsqrtsd %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xfc, 0x53, 0xc2 }, // vrcpps %ymm2, %ymm0
        &.{ 0xc5, 0xf2, 0x53, 0xc2 }, // vrcpss %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xfc, 0x52, 0xc2 }, // vrsqrtps %ymm2, %ymm0
        &.{ 0xc5, 0xf2, 0x52, 0xc2 }, // vrsqrtss %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf4, 0x54, 0xc2 }, // vandps %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf4, 0x55, 0xc2 }, // vandnps %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf4, 0x56, 0xc2 }, // vorps %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf4, 0x57, 0xc2 }, // vxorps %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x54, 0xc2 }, // vandpd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x55, 0xc2 }, // vandnpd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x56, 0xc2 }, // vorpd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x57, 0xc2 }, // vxorpd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf4, 0xc2, 0xc2, 0x1f }, // vcmpps $31, %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xc2, 0xc2, 0x0d }, // vcmppd $13, %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf2, 0xc2, 0xc2, 0x05 }, // vcmpss $5, %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf3, 0xc2, 0xc2, 0x13 }, // vcmpsd $19, %xmm2, %xmm1, %xmm0
        &.{ 0xc4, 0xe3, 0x7d, 0x08, 0xc2, 0x05 }, // vroundps $5, %ymm2, %ymm0
        &.{ 0xc4, 0xe3, 0x7d, 0x09, 0xc2, 0x05 }, // vroundpd $5, %ymm2, %ymm0
        &.{ 0xc4, 0xe3, 0x71, 0x0a, 0xc2, 0x05 }, // vroundss $5, %xmm2, %xmm1, %xmm0
        &.{ 0xc4, 0xe3, 0x71, 0x0b, 0xc2, 0x05 }, // vroundsd $5, %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf4, 0xc6, 0xc2, 0x05 }, // vshufps $5, %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0xc6, 0xc2, 0x05 }, // vshufpd $5, %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x75, 0x0c, 0xc2, 0x05 }, // vblendps $5, %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x75, 0x0d, 0xc2, 0x05 }, // vblendpd $5, %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x71, 0x21, 0xc2, 0x35 }, // vinsertps $0x35, %xmm2, %xmm1, %xmm0
        &.{ 0xc4, 0xe3, 0x79, 0x17, 0xd0, 0x03 }, // vextractps $3, %xmm2, %eax
        &.{ 0xc4, 0xe3, 0x79, 0x17, 0x10, 0x03 }, // vextractps $3, %xmm2, (%rax)
        &.{ 0xc4, 0xe3, 0x75, 0x40, 0xc2, 0x7f }, // vdpps $0x7f, %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0x71, 0x41, 0xc2, 0x33 }, // vdppd $0x33, %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf2, 0x2a, 0xc0 }, // vcvtsi2ss %eax, %xmm1, %xmm0
        &.{ 0xc4, 0xe1, 0xf2, 0x2a, 0xc0 }, // vcvtsi2ss %rax, %xmm1, %xmm0
        &.{ 0xc5, 0xf3, 0x2a, 0xc0 }, // vcvtsi2sd %eax, %xmm1, %xmm0
        &.{ 0xc4, 0xe1, 0xf3, 0x2a, 0xc0 }, // vcvtsi2sd %rax, %xmm1, %xmm0
        &.{ 0xc5, 0xfa, 0x2c, 0xc2 }, // vcvttss2si %xmm2, %eax
        &.{ 0xc5, 0xfa, 0x2d, 0xc2 }, // vcvtss2si %xmm2, %eax
        &.{ 0xc5, 0xfb, 0x2c, 0xc2 }, // vcvttsd2si %xmm2, %eax
        &.{ 0xc4, 0xe1, 0xfb, 0x2d, 0xc2 }, // vcvtsd2si %xmm2, %rax
        &.{ 0xc5, 0xf2, 0x5a, 0xc2 }, // vcvtss2sd %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf3, 0x5a, 0xc2 }, // vcvtsd2ss %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xfc, 0x5b, 0xc2 }, // vcvtdq2ps %ymm2, %ymm0
        &.{ 0xc5, 0xfd, 0x5b, 0xc2 }, // vcvtps2dq %ymm2, %ymm0
        &.{ 0xc5, 0xfe, 0x5b, 0xc2 }, // vcvttps2dq %ymm2, %ymm0
        &.{ 0xc5, 0xfc, 0x5a, 0xc2 }, // vcvtps2pd %xmm2, %ymm0
        &.{ 0xc5, 0xf8, 0x5a, 0xc2 }, // vcvtps2pd %xmm2, %xmm0
        &.{ 0xc5, 0xfd, 0x5a, 0xc2 }, // vcvtpd2ps %ymm2, %xmm0
        &.{ 0xc5, 0xf9, 0x5a, 0xc2 }, // vcvtpd2ps %xmm2, %xmm0
        &.{ 0xc5, 0xfe, 0xe6, 0xc2 }, // vcvtdq2pd %xmm2, %ymm0
        &.{ 0xc5, 0xfa, 0xe6, 0xc2 }, // vcvtdq2pd %xmm2, %xmm0
        &.{ 0xc5, 0xff, 0xe6, 0xc2 }, // vcvtpd2dq %ymm2, %xmm0
        &.{ 0xc5, 0xfb, 0xe6, 0xc2 }, // vcvtpd2dq %xmm2, %xmm0
        &.{ 0xc5, 0xfd, 0xe6, 0xc2 }, // vcvttpd2dq %ymm2, %xmm0
        &.{ 0xc5, 0xf9, 0xe6, 0xc2 }, // vcvttpd2dq %xmm2, %xmm0
        &.{ 0xc4, 0xe2, 0x75, 0x47, 0xc2 }, // vpsllvd %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0xf5, 0x47, 0xc2 }, // vpsllvq %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x45, 0xc2 }, // vpsrlvd %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0xf5, 0x45, 0xc2 }, // vpsrlvq %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x46, 0xc2 }, // vpsravd %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x47, 0x00 }, // vpsllvd (%rax), %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0x98, 0xc2 }, // vfmadd132ps %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0xa8, 0xc2 }, // vfmadd213ps %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0xb8, 0xc2 }, // vfmadd231ps %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0xf5, 0x98, 0xc2 }, // vfmadd132pd %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x71, 0x99, 0xc2 }, // vfmadd132ss %xmm2, %xmm1, %xmm0
        &.{ 0xc4, 0xe2, 0xf1, 0x99, 0xc2 }, // vfmadd132sd %xmm2, %xmm1, %xmm0
        &.{ 0xc4, 0xe2, 0x75, 0x9a, 0xc2 }, // vfmsub132ps %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0xf5, 0xaa, 0xc2 }, // vfmsub213pd %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x71, 0xbb, 0xc2 }, // vfmsub231ss %xmm2, %xmm1, %xmm0
        &.{ 0xc4, 0xe2, 0x75, 0x9c, 0xc2 }, // vfnmadd132ps %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0xae, 0xc2 }, // vfnmsub213ps %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0xf1, 0xbf, 0xc2 }, // vfnmsub231sd %xmm2, %xmm1, %xmm0
        &.{ 0xc4, 0xe2, 0x6d, 0x92, 0x04, 0x88 }, // vgatherdps %ymm2, (%rax,%ymm1,4), %ymm0
        &.{ 0xc4, 0xe2, 0xed, 0x92, 0x04, 0x88 }, // vgatherdpd %ymm2, (%rax,%xmm1,4), %ymm0
        &.{ 0xc4, 0xe2, 0x6d, 0x93, 0x04, 0x88 }, // vgatherqps %xmm2, (%rax,%ymm1,4), %xmm0
        &.{ 0xc4, 0xe2, 0xed, 0x93, 0x04, 0xc8 }, // vgatherqpd %ymm2, (%rax,%ymm1,8), %ymm0
        &.{ 0xc4, 0xe2, 0x6d, 0x90, 0x04, 0x88 }, // vpgatherdd %ymm2, (%rax,%ymm1,4), %ymm0
        &.{ 0xc4, 0xe2, 0xed, 0x90, 0x04, 0x88 }, // vpgatherdq %ymm2, (%rax,%xmm1,4), %ymm0
        &.{ 0xc4, 0xe2, 0x6d, 0x91, 0x04, 0x88 }, // vpgatherqd %xmm2, (%rax,%ymm1,4), %xmm0
        &.{ 0xc4, 0xe2, 0xed, 0x91, 0x04, 0xc8 }, // vpgatherqq %ymm2, (%rax,%ymm1,8), %ymm0
        &.{ 0xc4, 0xe2, 0x69, 0x93, 0x04, 0x88 }, // vgatherqps %xmm2, (%rax,%xmm1,4), %xmm0 (VEX.128)
        &.{ 0xc4, 0xe2, 0x69, 0x91, 0x04, 0x88 }, // vpgatherqd %xmm2, (%rax,%xmm1,4), %xmm0 (VEX.128)
    };
    for (enc, 0..) |bytes, i| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 4);
        m.regs.rax = 0x20000;
        m.regs.rcx = 0x20000;
        m.regs.rdi = 0x20000;
        m.code(0x1000, bytes);
        const e = m.run(1);
        if (e == EV_ILLEGAL) {
            std.debug.print("AVX-3 corpus encoding {d} reported illegal\n", .{i});
            return error.TestUnexpectedResult;
        }
    }
}

fn avxSetYmm(m: *Machine, i: u4, v: [4]u64) void {
    m.regs.xmm[i] = .{ v[0], v[1] };
    m.regs.ymm_hi[i] = .{ v[2], v[3] };
}

test "x86_64: AVX scalar moves and upper-lane rules" {
    // vmovss m32: only the low 32 bits survive; the rest is zeroed.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        std.mem.writeInt(u32, m.at(0x20000)[0..4], 0x3fc00000, .little);
        m.regs.rcx = 0x20000;
        avxSetYmm(&m, 0, .{ 0xffffffffffffffff, 0xeeee, 0xdddd, 0xcccc });
        m.code(0x1000, &[_]u8{ 0xc5, 0xfa, 0x10, 0x01 }); // vmovss (%rcx),%xmm0
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x3fc0_0000), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0), m.regs.xmm[0][1]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][0]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][1]);
    }
    // vmovss xmm2,xmm1,xmm0 (0x10 register form): element 0 from src2, the
    // remaining elements from src1.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 0x1111111122222222, 0x3333333344444444 };
        m.regs.xmm[2] = .{ 0x000000003fc00000, 0x5555 };
        m.code(0x1000, &[_]u8{ 0xc5, 0xf2, 0x10, 0xc2 });
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x111111113fc00000), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0x3333333344444444), m.regs.xmm[0][1]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][1]);
    }
    // vmovss xmm0,xmm1,xmm2 (0x11 register form): destination is ModRM.rm.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[0] = .{ 0x000000003fc00000, 0x9999 };
        m.regs.xmm[1] = .{ 0xAAAABBBBCCCCDDDD, 0x1234 };
        m.regs.xmm[2] = .{ 0xffffffffffffffff, 0x5678 };
        m.code(0x1000, &[_]u8{ 0xc5, 0xf2, 0x11, 0xc2 }); // vmovss %xmm0,%xmm1,%xmm2
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xAAAABBBB3fc00000), m.regs.xmm[2][0]);
        try t.expectEqual(@as(u64, 0x1234), m.regs.xmm[2][1]);
    }
    // vmovsd reg form: element 0 from src2, element 1 from src1.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 0x1111, 0x3333333344444444 };
        m.regs.xmm[2] = .{ 0x4008000000000000, 0x5555 };
        m.code(0x1000, &[_]u8{ 0xc5, 0xf3, 0x10, 0xc2 });
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x4008000000000000), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0x3333333344444444), m.regs.xmm[0][1]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][0]);
    }
    // vmovlps/vmovhps loads and VMOVHLPS/LHPS.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        std.mem.writeInt(u64, m.at(0x20000)[0..8], 0x1122334455667788, .little);
        m.regs.rcx = 0x20000;
        m.regs.xmm[1] = .{ 0xAAAA, 0xBBBB };
        m.code(0x1000, &[_]u8{ 0xc5, 0xf0, 0x12, 0x01 }); // vmovlps (%rcx),%xmm1,%xmm0
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x1122334455667788), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0xBBBB), m.regs.xmm[0][1]);

        m.regs.rip = 0x1000;
        m.code(0x1000, &[_]u8{ 0xc5, 0xf0, 0x16, 0x01 }); // vmovhps (%rcx),%xmm1,%xmm0
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xAAAA), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0x1122334455667788), m.regs.xmm[0][1]);

        m.regs.xmm[1] = .{ 0x1111, 0x2222 };
        m.regs.xmm[2] = .{ 0x3333, 0x4444 };
        m.code(0x1000, &[_]u8{ 0xc5, 0xf0, 0x12, 0xc2 }); // vmovhlps
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x4444), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0x2222), m.regs.xmm[0][1]);

        m.code(0x1000, &[_]u8{ 0xc5, 0xf0, 0x16, 0xc2 }); // vmovlhps
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x1111), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0x3333), m.regs.xmm[0][1]);
    }
    // Stores write exactly 4/8 bytes.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        for (m.at(0x20000)[0..16]) |*b| b.* = 0xaa;
        m.regs.rcx = 0x20000;
        m.regs.xmm[0] = .{ 0x1122334455667788, 0x99aabbccddeeff00 };
        m.code(0x1000, &[_]u8{ 0xc5, 0xfa, 0x11, 0x01 }); // vmovss
        _ = m.run(1);
        try t.expectEqual(@as(u8, 0x88), m.at(0x20000)[0]);
        try t.expectEqual(@as(u8, 0xaa), m.at(0x20000)[4]);
        m.code(0x1000, &[_]u8{ 0xc5, 0xfb, 0x11, 0x01 }); // vmovsd
        _ = m.run(1);
        try t.expectEqual(@as(u8, 0x88), m.at(0x20000)[0]);
        try t.expectEqual(@as(u8, 0xaa), m.at(0x20000)[8]);
        m.code(0x1000, &[_]u8{ 0xc5, 0xf8, 0x17, 0x01 }); // vmovhps store
        _ = m.run(1);
        try t.expectEqual(@as(u8, 0x00), m.at(0x20000)[0]);
        try t.expectEqual(@as(u8, 0x99), m.at(0x20000)[7]);
    }
}

test "x86_64: AVX compare predicates and MXCSR signalling" {
    const QN: u32 = 0x7fc0_0000;
    const SN: u32 = 0x7f80_0001;
    const one: u32 = 0x3f80_0000;
    const cases = [_]struct { pred: u8, a: u32, b: u32, want: u32, ie: bool }{
        .{ .pred = 0, .a = QN, .b = one, .want = 0, .ie = false }, // EQ_OQ
        .{ .pred = 3, .a = QN, .b = one, .want = 0xffff_ffff, .ie = false }, // UNORD_Q
        .{ .pred = 7, .a = QN, .b = one, .want = 0, .ie = false }, // ORD_Q
        .{ .pred = 8, .a = QN, .b = one, .want = 0xffff_ffff, .ie = false }, // EQ_UQ
        .{ .pred = 12, .a = QN, .b = one, .want = 0, .ie = false }, // NEQ_OQ
        .{ .pred = 13, .a = QN, .b = one, .want = 0, .ie = true }, // GE_OS
        .{ .pred = 15, .a = QN, .b = one, .want = 0xffff_ffff, .ie = false }, // TRUE_UQ
        .{ .pred = 19, .a = QN, .b = one, .want = 0xffff_ffff, .ie = true }, // UNORD_S
        .{ .pred = 23, .a = QN, .b = one, .want = 0, .ie = true }, // ORD_S
        .{ .pred = 31, .a = QN, .b = one, .want = 0xffff_ffff, .ie = true }, // TRUE_US
        .{ .pred = 0, .a = SN, .b = one, .want = 0, .ie = true }, // SNaN always signals
    };
    for (cases) |c| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        const av: u64 = @as(u64, c.a) | (@as(u64, c.a) << 32);
        const bv: u64 = @as(u64, c.b) | (@as(u64, c.b) << 32);
        m.regs.xmm[1] = .{ av, av };
        m.regs.xmm[2] = .{ bv, bv };
        m.regs.mxcsr = 0;
        m.code(0x1000, &[_]u8{ 0xc5, 0xf0, 0xc2, 0xc2, c.pred }); // vcmpps
        _ = m.run(1);
        try t.expectEqual(c.want, @as(u32, @truncate(m.regs.xmm[0][0])));
        try t.expectEqual(c.want, @as(u32, @truncate(m.regs.xmm[0][1])));
        try t.expectEqual(c.ie, m.regs.mxcsr & 1 != 0);
    }
    // Scalar compare preserves src1's upper elements and zeroes the upper YMM.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 0x11111111aaaaaaaa, 0xbbbbbbbbcccccccc };
        m.regs.xmm[2] = .{ 0x000000007fc00000, 0xdddddddd };
        m.regs.mxcsr = 0;
        m.code(0x1000, &[_]u8{ 0xc5, 0xf2, 0xc2, 0xc2, 0x00 }); // vcmpss EQ_OQ
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x1111111100000000), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0xbbbbbbbbcccccccc), m.regs.xmm[0][1]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][0]);
        try t.expectEqual(@as(u32, 0), m.regs.mxcsr & 1);
    }
}

test "x86_64: AVX scalar NaN/denormal/FTZ and rounding mode" {
    // sqrt of a negative returns the tier's NaN and raises IE.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 0x1111111122222222, 0x3333 };
        m.regs.xmm[2] = .{ 0x00000000bf800000, 0 };
        m.regs.mxcsr = 0;
        m.code(0x1000, &[_]u8{ 0xc5, 0xf2, 0x51, 0xc2 }); // vsqrtss
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x111111117fc00000), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0x3333), m.regs.xmm[0][1]);
        try t.expect(m.regs.mxcsr & 1 != 0);
    }
    // Division by zero raises ZE and produces infinity.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 0x000000003f800000, 0 };
        m.regs.xmm[2] = .{ 0, 0 };
        m.regs.mxcsr = 0;
        m.code(0x1000, &[_]u8{ 0xc5, 0xf2, 0x5e, 0xc2 }); // vdivss
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0x7f80_0000), @as(u32, @truncate(m.regs.xmm[0][0])));
        try t.expect(m.regs.mxcsr & 0x04 != 0);
    }
    // Denormal input sets DE; DAZ treats it as signed zero.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 0x000000003f800000, 0 };
        m.regs.xmm[2] = .{ 0x0000000000000001, 0 };
        m.regs.mxcsr = 0;
        m.code(0x1000, &[_]u8{ 0xc5, 0xf2, 0x58, 0xc2 }); // vaddss
        _ = m.run(1);
        try t.expect(m.regs.mxcsr & 0x02 != 0);
        try t.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @truncate(m.regs.xmm[0][0])));

        m.regs.mxcsr = 0x40; // DAZ
        m.regs.rip = 0x1000;
        m.code(0x1000, &[_]u8{ 0xc5, 0xf2, 0x58, 0xc2 });
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0), m.regs.mxcsr & 0x02);
        try t.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @truncate(m.regs.xmm[0][0])));
    }
    // FTZ flushes a denormal result and raises UE|PE.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 0x0000000000800000, 0 }; // smallest normal
        m.regs.xmm[2] = .{ 0x0000000040000000, 0 }; // 2.0
        m.regs.mxcsr = 0;
        m.code(0x1000, &[_]u8{ 0xc5, 0xf2, 0x5e, 0xc2 }); // vdivss
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0x0040_0000), @as(u32, @truncate(m.regs.xmm[0][0])));

        m.regs.mxcsr = 0x8000; // FTZ
        m.regs.rip = 0x1000;
        m.code(0x1000, &[_]u8{ 0xc5, 0xf2, 0x5e, 0xc2 });
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0), @as(u32, @truncate(m.regs.xmm[0][0])));
        try t.expectEqual(@as(u32, 0x30), m.regs.mxcsr & 0x30);
    }
    // VROUNDSS honours MXCSR.RC when imm8[2] is set.
    {
        const rcs = [_]u32{ 0x0000, 0x2000, 0x4000, 0x6000 };
        const want = [_]u32{ 0x4000_0000, 0x4000_0000, 0x4040_0000, 0x4000_0000 }; // 2.5 -> 2,2,3,2
        for (rcs, 0..) |rc, i| {
            var m = try Machine.init(t.allocator);
            defer m.deinit();
            m.regs.xmm[1] = .{ 0x11111111aaaaaaaa, 0 };
            m.regs.xmm[2] = .{ 0x0000000040200000, 0 }; // 2.5
            m.regs.mxcsr = rc;
            m.code(0x1000, &[_]u8{ 0xc4, 0xe3, 0x71, 0x0a, 0xc2, 0x04 }); // vroundss $4
            _ = m.run(1);
            try t.expectEqual(want[i], @as(u32, @truncate(m.regs.xmm[0][0])));
        }
    }
    // VROUNDPS applies the same mode to all lanes.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[2] = .{ 0x4020000040200000, 0x4020000040200000 }; // all 2.5
        m.regs.ymm_hi[2] = .{ 0x4020000040200000, 0x4020000040200000 };
        m.regs.mxcsr = 0x4000; // RUP
        m.code(0x1000, &[_]u8{ 0xc4, 0xe3, 0x7d, 0x08, 0xc2, 0x04 }); // vroundps $4
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x4040000040400000), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0x4040000040400000), m.regs.ymm_hi[0][1]);
    }
}

test "x86_64: AVX conversions" {
    // Truncating and rounding float->int, including NaN/overflow.
    {
        const cases = [_]struct { bits: u32, trunc: bool, want: u32 }{
            .{ .bits = 0x40333333, .trunc = true, .want = 2 }, // 2.8
            .{ .bits = 0x40333333, .trunc = false, .want = 3 }, // 2.8 RNE
            .{ .bits = 0x7fc00000, .trunc = true, .want = 0x8000_0000 },
            .{ .bits = 0x7149f2ca, .trunc = true, .want = 0x8000_0000 }, // 1e30
        };
        for (cases) |c| {
            var m = try Machine.init(t.allocator);
            defer m.deinit();
            m.regs.xmm[2] = .{ c.bits, 0 };
            m.regs.mxcsr = 0;
            if (c.trunc) {
                m.code(0x1000, &[_]u8{ 0xc5, 0xfa, 0x2c, 0xc2 });
            } else {
                m.code(0x1000, &[_]u8{ 0xc5, 0xfa, 0x2d, 0xc2 });
            }
            _ = m.run(1);
            try t.expectEqual(c.want, @as(u32, @truncate(m.regs.rax)));
        }
    }
    // Rounding follows MXCSR.RC.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[2] = .{ 0x40200000, 0 }; // 2.5
        m.regs.mxcsr = 0x4000; // RUP
        m.code(0x1000, &[_]u8{ 0xc5, 0xfa, 0x2d, 0xc2 }); // vcvtss2si
        _ = m.run(1);
        try t.expectEqual(@as(u32, 3), @as(u32, @truncate(m.regs.rax)));
    }
    // int->scalar preserves src1's upper elements and zeroes the upper YMM.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.rax = @bitCast(@as(i64, -5));
        m.regs.xmm[1] = .{ 0x11111111aaaaaaaa, 0xbbbb };
        m.code(0x1000, &[_]u8{ 0xc5, 0xf2, 0x2a, 0xc0 }); // vcvtsi2ss %eax,%xmm1,%xmm0
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0xc0a0_0000), @as(u32, @truncate(m.regs.xmm[0][0])));
        try t.expectEqual(@as(u32, 0x11111111), @as(u32, @truncate(m.regs.xmm[0][0] >> 32)));
        try t.expectEqual(@as(u64, 0xbbbb), m.regs.xmm[0][1]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][0]);
    }
    // Scalar float<->double.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 0x1111111122222222, 0x3333 };
        m.regs.xmm[2] = .{ 0x000000003fc00000, 0 };
        m.code(0x1000, &[_]u8{ 0xc5, 0xf2, 0x5a, 0xc2 }); // vcvtss2sd
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x3ff8000000000000), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0x3333), m.regs.xmm[0][1]);

        m.regs.xmm[1] = .{ 0x1111111122222222, 0x3333 };
        m.regs.xmm[2] = .{ 0x3ff8000000000000, 0 };
        m.code(0x1000, &[_]u8{ 0xc5, 0xf3, 0x5a, 0xc2 }); // vcvtsd2ss
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0x3fc0_0000), @as(u32, @truncate(m.regs.xmm[0][0])));
        try t.expectEqual(@as(u32, 0x11111111), @as(u32, @truncate(m.regs.xmm[0][0] >> 32)));
        try t.expectEqual(@as(u64, 0x3333), m.regs.xmm[0][1]);
    }
    // Packed conversions (128 and 256 where defined).
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[2] = .{ 0xfffffffe00000001, 0x800000007fffffff }; // 1,-2,MAX,MIN
        m.code(0x1000, &[_]u8{ 0xc5, 0xf8, 0x5b, 0xc2 }); // vcvtdq2ps
        _ = m.run(1);
        const e0: u32 = @bitCast(@as(f32, @floatFromInt(@as(i32, 1))));
        const e1: u32 = @bitCast(@as(f32, @floatFromInt(@as(i32, -2))));
        const e2: u32 = @bitCast(@as(f32, @floatFromInt(@as(i32, 0x7fff_ffff))));
        const e3: u32 = @bitCast(@as(f32, @floatFromInt(@as(i32, -0x8000_0000))));
        try t.expectEqual(@as(u64, @as(u64, e1) << 32 | e0), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, @as(u64, e3) << 32 | e2), m.regs.xmm[0][1]);
    }
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[2] = .{ 0x4020000040333333, 0x7149f2ca7fc00000 }; // 2.8,2.5,1e30,NaN
        m.code(0x1000, &[_]u8{ 0xc5, 0xfe, 0x5b, 0xc2 }); // vcvttps2dq
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x0000000200000002), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0x8000000080000000), m.regs.xmm[0][1]);
    }
    // pd2ps / ps2pd zero the unused upper lanes.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[2] = .{ 0x3ff8000000000000, 0x4004000000000000 }; // 1.5, 2.5
        m.code(0x1000, &[_]u8{ 0xc5, 0xf9, 0x5a, 0xc2 }); // vcvtpd2ps
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0x3fc0_0000), @as(u32, @truncate(m.regs.xmm[0][0])));
        try t.expectEqual(@as(u32, 0x4020_0000), @as(u32, @truncate(m.regs.xmm[0][0] >> 32)));
        try t.expectEqual(@as(u64, 0), m.regs.xmm[0][1]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][0]);
    }
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[2] = .{ 0x402000003fc00000, 0 }; // 1.5, 2.5
        m.code(0x1000, &[_]u8{ 0xc5, 0xf8, 0x5a, 0xc2 }); // vcvtps2pd
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x3ff8000000000000), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0x4004000000000000), m.regs.xmm[0][1]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][0]);
    }
}

test "x86_64: AVX variable shifts" {
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 0x0000000100000001, 0x0000000100000001 };
        m.regs.ymm_hi[1] = .{ 0x0000000100000001, 0x0000000100000001 };
        m.regs.xmm[2] = .{ 0x0000000100000000, 0x000000200000001f }; // 0,1,31,32
        m.regs.ymm_hi[2] = .{ 0x0000003f00000021, 0x0000000800000007 };
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x75, 0x47, 0xc2 }); // vpsllvd
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x0000000200000001), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0x0000000080000000), m.regs.xmm[0][1]);
        try t.expectEqual(@as(u64, 0x0000000000000000), m.regs.ymm_hi[0][0]);
        try t.expectEqual(@as(u64, 0x0000010000000080), m.regs.ymm_hi[0][1]);
    }
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 0x8000000080000000, 0x8000000080000000 };
        m.regs.xmm[2] = .{ 0x0000000100000000, 0x000000200000001f }; // 0,1,31,32
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x75, 0x46, 0xc2 }); // vpsravd
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xc000000080000000), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0xffffffffffffffff), m.regs.xmm[0][1]);
    }
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 1, 1 };
        m.regs.ymm_hi[1] = .{ 1, 1 };
        m.regs.xmm[2] = .{ 0, 1 }; // 0,1
        m.regs.ymm_hi[2] = .{ 63, 64 };
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0xf5, 0x47, 0xc2 }); // vpsllvq
        _ = m.run(1);
        try t.expectEqual(@as(u64, 1), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 2), m.regs.xmm[0][1]);
        try t.expectEqual(@as(u64, 0x8000000000000000), m.regs.ymm_hi[0][0]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][1]);
    }
}

test "x86_64: AVX FMA exact fused rounding and operand order" {
    const x: f32 = @bitCast(@as(u32, 0x3f80_0001));
    const p: f32 = x * x;
    const want: u32 = @bitCast(@mulAdd(f32, x, x, -p));
    const want_nmadd: u32 = @bitCast(@mulAdd(f32, -x, x, p));
    const want_nmsub: u32 = @bitCast(@mulAdd(f32, -x, x, -p));
    try t.expect(want != @as(u32, @bitCast(p + -p)));
    const xb: u32 = @bitCast(x);
    const nb: u32 = @bitCast(-p);
    const pb: u32 = @bitCast(p);
    const lane = @as(u64, xb) | (@as(u64, xb) << 32);
    const nlane = @as(u64, nb) | (@as(u64, nb) << 32);
    const plane = @as(u64, pb) | (@as(u64, pb) << 32);

    const FmaCase = struct { code: [5]u8, d: u64, a: u64, b: u64, want: u32 };
    const cases = [_]FmaCase{
        .{ .code = .{ 0xc4, 0xe2, 0x75, 0x98, 0xc2 }, .d = lane, .a = nlane, .b = lane, .want = want }, // 132 add
        .{ .code = .{ 0xc4, 0xe2, 0x75, 0xa8, 0xc2 }, .d = lane, .a = lane, .b = nlane, .want = want }, // 213 add
        .{ .code = .{ 0xc4, 0xe2, 0x75, 0xb8, 0xc2 }, .d = nlane, .a = lane, .b = lane, .want = want }, // 231 add
        .{ .code = .{ 0xc4, 0xe2, 0x75, 0x9a, 0xc2 }, .d = lane, .a = plane, .b = lane, .want = want }, // 132 sub
        .{ .code = .{ 0xc4, 0xe2, 0x75, 0x9c, 0xc2 }, .d = lane, .a = plane, .b = lane, .want = want_nmadd },
        .{ .code = .{ 0xc4, 0xe2, 0x75, 0x9e, 0xc2 }, .d = lane, .a = plane, .b = lane, .want = want_nmsub },
    };
    for (cases) |c| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        avxSetYmm(&m, 0, .{ c.d, c.d, c.d, c.d });
        avxSetYmm(&m, 1, .{ c.a, c.a, c.a, c.a });
        avxSetYmm(&m, 2, .{ c.b, c.b, c.b, c.b });
        m.code(0x1000, &c.code);
        _ = m.run(1);
        const wl = @as(u64, c.want) | (@as(u64, c.want) << 32);
        try t.expectEqual(wl, m.regs.xmm[0][0]);
        try t.expectEqual(wl, m.regs.xmm[0][1]);
        try t.expectEqual(wl, m.regs.ymm_hi[0][0]);
        try t.expectEqual(wl, m.regs.ymm_hi[0][1]);
    }
    // Double-precision FMA, exact fused rounding.
    {
        const xd: f64 = @bitCast(@as(u64, 0x3ff0_0000_0000_0001));
        const pd: f64 = xd * xd;
        const wd: u64 = @bitCast(@mulAdd(f64, xd, xd, -pd));
        const xdb: u64 = @bitCast(xd);
        const ndb: u64 = @bitCast(-pd);
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        avxSetYmm(&m, 0, .{ xdb, xdb, xdb, xdb });
        avxSetYmm(&m, 1, .{ ndb, ndb, ndb, ndb });
        avxSetYmm(&m, 2, .{ xdb, xdb, xdb, xdb });
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0xf5, 0x98, 0xc2 }); // vfmadd132pd
        _ = m.run(1);
        try t.expectEqual(wd, m.regs.xmm[0][0]);
        try t.expectEqual(wd, m.regs.xmm[0][1]);
        try t.expectEqual(wd, m.regs.ymm_hi[0][0]);
        try t.expectEqual(wd, m.regs.ymm_hi[0][1]);
    }
    // Scalar FMA replaces only element 0 and preserves the rest of the
    // destination; the upper 128 is zeroed.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        const d0 = @as(u64, xb) | (@as(u64, 0x22222222) << 32);
        avxSetYmm(&m, 0, .{ d0, 0x3333333344444444, 0x5555, 0x6666 });
        avxSetYmm(&m, 1, .{ @as(u64, nb) | (@as(u64, nb) << 32), 0, 0, 0 });
        avxSetYmm(&m, 2, .{ lane, 0, 0, 0 });
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x71, 0x99, 0xc2 }); // vfmadd132ss
        _ = m.run(1);
        try t.expectEqual(@as(u64, @as(u64, want) | (@as(u64, 0x22222222) << 32)), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0x3333333344444444), m.regs.xmm[0][1]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][0]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][1]);
    }
}

test "x86_64: AVX2 gather mask update, suppression and faults" {
    // Dword gather: masked-on elements load, masked-off elements keep the old
    // destination; gathered mask elements are cleared.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        for (0..8) |i| std.mem.writeInt(u32, m.at(0x20000 + i * 4)[0..4], @intCast(0x11110000 + i), .little);
        m.regs.rax = 0x20000;
        avxSetYmm(&m, 1, .{ 0x0000000100000000, 0x0000000300000002, 0x0000000500000004, 0x0000000700000006 });
        avxSetYmm(&m, 2, .{ 0x4000000080000000, 0x4000000080000000, 0x4000000080000000, 0x4000000080000000 });
        avxSetYmm(&m, 0, .{ 0xaaaaaaaaaaaaaaaa, 0xaaaaaaaaaaaaaaaa, 0xaaaaaaaaaaaaaaaa, 0xaaaaaaaaaaaaaaaa });
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x6d, 0x92, 0x04, 0x88 }); // vgatherdps
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xaaaaaaaa11110000), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0xaaaaaaaa11110002), m.regs.xmm[0][1]);
        try t.expectEqual(@as(u64, 0xaaaaaaaa11110004), m.regs.ymm_hi[0][0]);
        try t.expectEqual(@as(u64, 0xaaaaaaaa11110006), m.regs.ymm_hi[0][1]);
        try t.expectEqual(@as(u64, 0x4000000000000000), m.regs.xmm[2][0]);
        try t.expectEqual(@as(u64, 0x4000000000000000), m.regs.xmm[2][1]);
        try t.expectEqual(@as(u64, 0x4000000000000000), m.regs.ymm_hi[2][0]);
        try t.expectEqual(@as(u64, 0x4000000000000000), m.regs.ymm_hi[2][1]);
    }
    // All-zero mask at an unmapped base does not fault.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rax = 0x30000;
        avxSetYmm(&m, 1, .{ 0, 0, 0, 0 });
        avxSetYmm(&m, 2, .{ 0, 0, 0, 0 });
        avxSetYmm(&m, 0, .{ 0xaaaa, 0xbbbb, 0xcccc, 0xdddd });
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x6d, 0x92, 0x04, 0x88 });
        try t.expect(m.run(1) != EV_FAULT);
        try t.expectEqual(@as(u64, 0xaaaa), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0xdddd), m.regs.ymm_hi[0][1]);
    }
    // A fault on element 1 leaves element 0 gathered and clears only its mask.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        std.mem.writeInt(u32, m.at(0x20ffc)[0..4], 0xdeadbeef, .little);
        m.regs.rax = 0x20ffc;
        avxSetYmm(&m, 1, .{ 0x0000000100000000, 0x0000000300000002, 0x0000000500000004, 0x0000000700000006 });
        avxSetYmm(&m, 2, .{ 0x8000000080000000, 0x8000000080000000, 0x8000000080000000, 0x8000000080000000 });
        avxSetYmm(&m, 0, .{ 0xaaaaaaaaaaaaaaaa, 0xaaaaaaaaaaaaaaaa, 0xaaaaaaaaaaaaaaaa, 0xaaaaaaaaaaaaaaaa });
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x6d, 0x92, 0x04, 0x88 });
        try t.expectEqual(EV_FAULT, m.run(1));
        try t.expectEqual(@as(u64, 0xaaaaaaaadeadbeef), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0x8000000000000000), m.regs.xmm[2][0]);
    }
    // Qword gather.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        for (0..4) |i| std.mem.writeInt(u64, m.at(0x20000 + i * 8)[0..8], @intCast(0x1111000000000000 + i), .little);
        m.regs.rax = 0x20000;
        avxSetYmm(&m, 1, .{ 0, 1, 2, 3 });
        avxSetYmm(&m, 2, .{ 0x8000000000000000, 0x4000000000000000, 0x8000000000000000, 0x4000000000000000 });
        avxSetYmm(&m, 0, .{ 0xaaaaaaaaaaaaaaaa, 0xbbbbbbbbbbbbbbbb, 0xcccccccccccccccc, 0xdddddddddddddddd });
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0xed, 0x91, 0x04, 0xc8 }); // vpgatherqq
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x1111000000000000), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0xbbbbbbbbbbbbbbbb), m.regs.xmm[0][1]);
        try t.expectEqual(@as(u64, 0x1111000000000002), m.regs.ymm_hi[0][0]);
        try t.expectEqual(@as(u64, 0xdddddddddddddddd), m.regs.ymm_hi[0][1]);
        try t.expectEqual(@as(u64, 0), m.regs.xmm[2][0]);
        try t.expectEqual(@as(u64, 0x4000000000000000), m.regs.xmm[2][1]);
    }
    // Narrow qword-index/dword-data gather zeroes the upper 128 of dest/mask.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        for (0..8) |i| std.mem.writeInt(u32, m.at(0x20000 + i * 4)[0..4], @intCast(0x22220000 + i), .little);
        m.regs.rax = 0x20000;
        avxSetYmm(&m, 1, .{ 0, 1, 2, 3 });
        avxSetYmm(&m, 2, .{ 0x4000000080000000, 0x4000000080000000, 0x9999, 0x9999 });
        avxSetYmm(&m, 0, .{ 0xaaaaaaaaaaaaaaaa, 0xbbbbbbbbbbbbbbbb, 0xcccccccccccccccc, 0xdddddddddddddddd });
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x6d, 0x93, 0x04, 0x88 }); // vgatherqps (VEX.256)

        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xaaaaaaaa22220000), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0xbbbbbbbb22220002), m.regs.xmm[0][1]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][0]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][1]);
        try t.expectEqual(@as(u64, 0x4000000000000000), m.regs.xmm[2][0]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[2][0]);
    }
    // The 128-bit VGATHERQPS/VPGATHERQD forms gather two elements and zero
    // the two unused dwords as well as the upper YMM.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        for (0..4) |i| std.mem.writeInt(u32, m.at(0x20000 + i * 4)[0..4], @intCast(0x33330000 + i), .little);
        m.regs.rax = 0x20000;
        avxSetYmm(&m, 1, .{ 0, 1, 0xdead, 0xbeef });
        avxSetYmm(&m, 2, .{ 0x8000000080000000, 0x8000000080000000, 0x9999, 0x9999 });
        avxSetYmm(&m, 0, .{ 0xaaaaaaaaaaaaaaaa, 0xbbbbbbbbbbbbbbbb, 0xcccccccccccccccc, 0xdddddddddddddddd });
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x69, 0x93, 0x04, 0x88 }); // vgatherqps (VEX.128)
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x3333000133330000), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0), m.regs.xmm[0][1]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][0]);
        try t.expectEqual(@as(u64, 0), m.regs.xmm[2][0]);
        try t.expectEqual(@as(u64, 0), m.regs.xmm[2][1]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[2][0]);
    }
    // Overlapping mask/index/destination registers are #UD.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rax = 0x20000;
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x7d, 0x92, 0x04, 0x88 }); // dest=mask=ymm0
        try t.expectEqual(EV_ILLEGAL, m.run(1));
    }
}

test "x86_64: AVX Stage AVX-4 corpus (no #UD)" {
    const enc = [_][]const u8{
        &.{ 0xc5, 0xfb, 0xf0, 0x00 }, // vlddqu (%rax), %xmm0
        &.{ 0xc5, 0xff, 0xf0, 0x00 }, // vlddqu (%rax), %ymm0
        &.{ 0xc5, 0xf9, 0x6e, 0xc0 }, // vmovd %eax, %xmm0
        &.{ 0xc5, 0xf9, 0x7e, 0xc0 }, // vmovd %xmm0, %eax
        &.{ 0xc4, 0xe1, 0xf9, 0x6e, 0xc0 }, // vmovq %rax, %xmm0
        &.{ 0xc4, 0xe1, 0xf9, 0x7e, 0xc0 }, // vmovq %xmm0, %rax
        &.{ 0xc5, 0xfa, 0x7e, 0xc8 }, // vmovq %xmm0, %xmm1
        &.{ 0xc5, 0xf9, 0xd6, 0x00 }, // vmovq %xmm0, (%rax)
        &.{ 0xc4, 0xe3, 0x71, 0x20, 0xc0, 0x03 }, // vpinsrb $3, %eax, %xmm1, %xmm0
        &.{ 0xc4, 0xe3, 0x71, 0x20, 0x00, 0x03 }, // vpinsrb $3, (%rax), %xmm1, %xmm0
        &.{ 0xc5, 0xf1, 0xc4, 0xc0, 0x03 }, // vpinsrw $3, %eax, %xmm1, %xmm0
        &.{ 0xc5, 0xf1, 0xc4, 0x00, 0x03 }, // vpinsrw $3, (%rax), %xmm1, %xmm0
        &.{ 0xc4, 0xe3, 0x71, 0x22, 0xc0, 0x03 }, // vpinsrd $3, %eax, %xmm1, %xmm0
        &.{ 0xc4, 0xe3, 0xf1, 0x22, 0xc0, 0x01 }, // vpinsrq $1, %rax, %xmm1, %xmm0
        &.{ 0xc4, 0xe3, 0x79, 0x14, 0xc0, 0x03 }, // vpextrb $3, %xmm0, %eax
        &.{ 0xc4, 0xe3, 0x79, 0x14, 0x00, 0x03 }, // vpextrb $3, %xmm0, (%rax)
        &.{ 0xc5, 0xf9, 0xc5, 0xc0, 0x03 }, // vpextrw $3, %xmm0, %eax
        &.{ 0xc4, 0xe3, 0x79, 0x15, 0x00, 0x03 }, // vpextrw $3, %xmm0, (%rax)
        &.{ 0xc4, 0xe3, 0x79, 0x16, 0xc0, 0x03 }, // vpextrd $3, %xmm0, %eax
        &.{ 0xc4, 0xe3, 0xf9, 0x16, 0xc0, 0x01 }, // vpextrq $1, %xmm0, %rax
        &.{ 0xc4, 0xe3, 0x71, 0x42, 0xc2, 0x05 }, // vmpsadbw $5, %xmm2, %xmm1, %xmm0
        &.{ 0xc4, 0xe3, 0x71, 0x42, 0x00, 0x05 }, // vmpsadbw $5, (%rax), %xmm1, %xmm0
        &.{ 0xc4, 0xe3, 0x79, 0x63, 0xca, 0x05 }, // vpcmpistri $5, %xmm2, %xmm1
        &.{ 0xc4, 0xe3, 0x79, 0x62, 0xca, 0x05 }, // vpcmpistrm $5, %xmm2, %xmm1
        &.{ 0xc4, 0xe3, 0x79, 0x61, 0xca, 0x05 }, // vpcmpestri $5, %xmm2, %xmm1
        &.{ 0xc4, 0xe3, 0x79, 0x60, 0xca, 0x05 }, // vpcmpestrm $5, %xmm2, %xmm1
        &.{ 0xc4, 0xe2, 0x79, 0xdb, 0xc2 }, // vaesimc %xmm2, %xmm0
        &.{ 0xc4, 0xe2, 0x71, 0xdc, 0xc2 }, // vaesenc %xmm2, %xmm1, %xmm0
        &.{ 0xc4, 0xe2, 0x71, 0xdd, 0xc2 }, // vaesenclast %xmm2, %xmm1, %xmm0
        &.{ 0xc4, 0xe2, 0x71, 0xde, 0xc2 }, // vaesdec %xmm2, %xmm1, %xmm0
        &.{ 0xc4, 0xe2, 0x71, 0xdf, 0xc2 }, // vaesdeclast %xmm2, %xmm1, %xmm0
        &.{ 0xc4, 0xe3, 0x79, 0xdf, 0xc2, 0x05 }, // vaeskeygenassist $5, %xmm2, %xmm0
        &.{ 0xc4, 0xe3, 0x71, 0x44, 0xc2, 0x05 }, // vpclmulqdq $5, %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf7, 0xd0, 0xc2 }, // vaddsubps %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf3, 0xd0, 0xc2 }, // vaddsubps %xmm2, %xmm1, %xmm0
        &.{ 0xc5, 0xf5, 0xd0, 0xc2 }, // vaddsubpd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf7, 0x7c, 0xc2 }, // vhaddps %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x7c, 0xc2 }, // vhaddpd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf7, 0x7d, 0xc2 }, // vhsubps %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xf5, 0x7d, 0xc2 }, // vhsubpd %ymm2, %ymm1, %ymm0
        &.{ 0xc5, 0xfe, 0x12, 0xc2 }, // vmovsldup %ymm2, %ymm0
        &.{ 0xc5, 0xfe, 0x16, 0xc2 }, // vmovshdup %ymm2, %ymm0
        &.{ 0xc5, 0xff, 0x12, 0xc2 }, // vmovddup %ymm2, %ymm0
        &.{ 0xc5, 0xfc, 0x50, 0xc2 }, // vmovmskps %ymm2, %eax
        &.{ 0xc5, 0xfd, 0x50, 0xc2 }, // vmovmskpd %ymm2, %eax
        &.{ 0xc5, 0xf8, 0x2f, 0xca }, // vcomiss %xmm2, %xmm1
        &.{ 0xc5, 0xf8, 0x2e, 0xca }, // vucomiss %xmm2, %xmm1
        &.{ 0xc5, 0xf9, 0x2f, 0xca }, // vcomisd %xmm2, %xmm1
        &.{ 0xc5, 0xf9, 0x2e, 0xca }, // vucomisd %xmm2, %xmm1
        &.{ 0xc4, 0xe2, 0x7d, 0x0e, 0xca }, // vtestps %ymm2, %ymm1
        &.{ 0xc4, 0xe2, 0x7d, 0x0f, 0xca }, // vtestpd %ymm2, %ymm1
        &.{ 0xc4, 0xe2, 0x79, 0x41, 0xc2 }, // vphminposuw %xmm2, %xmm0
        &.{ 0xc5, 0xf8, 0xae, 0x10 }, // vldmxcsr (%rax)
        &.{ 0xc5, 0xf8, 0xae, 0x18 }, // vstmxcsr (%rax)
    };
    for (enc, 0..) |bytes, i| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 4);
        m.regs.rax = 0x20000;
        m.regs.rcx = 0x20000;
        m.regs.rdi = 0x20000;
        m.code(0x1000, bytes);
        const e = m.run(1);
        if (e == EV_ILLEGAL) {
            std.debug.print("AVX-4 corpus encoding {d} reported illegal\n", .{i});
            return error.TestUnexpectedResult;
        }
    }
}

test "x86_64: xgetbv/xsetbv and xcr0" {
    // Default XCR0 is x87|SSE|AVX|opmask|ZMM_Hi256|Hi16_ZMM.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.code(0x1000, &[_]u8{ 0x0f, 0x01, 0xd0 }); // xgetbv
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xe7), m.regs.rax);
        try t.expectEqual(@as(u64, 0), m.regs.rdx);
    }
    // XSETBV updates XCR0 (emulator privilege model: allowed).
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.rax = 3;
        m.regs.rdx = 0;
        m.regs.rcx = 0;
        m.code(0x1000, &[_]u8{ 0x0f, 0x01, 0xd1 }); // xsetbv
        _ = m.run(1);
        m.code(0x1000, &[_]u8{ 0x0f, 0x01, 0xd0 }); // xgetbv
        _ = m.run(1);
        try t.expectEqual(@as(u64, 3), m.regs.rax);
    }
    // Invalid values and XCR numbers are #GP (the emulator's misaligned
    // event is the generic #GP channel).
    {
        const bad = [_]u64{ 0, 5, 8 };
        for (bad) |v| {
            var m = try Machine.init(t.allocator);
            defer m.deinit();
            m.regs.rax = v;
            m.regs.rdx = 0;
            m.regs.rcx = 0;
            m.code(0x1000, &[_]u8{ 0x0f, 0x01, 0xd1 });
            try t.expectEqual(EV_MISALIGNED, m.run(1));
        }
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.rax = 7;
        m.regs.rdx = 0;
        m.regs.rcx = 1;
        m.code(0x1000, &[_]u8{ 0x0f, 0x01, 0xd1 });
        try t.expectEqual(EV_MISALIGNED, m.run(1));
    }
}

test "x86_64: xsave/xrstor state components and precise faults" {
    // XSAVE writes XSTATE_BV, the legacy image and all 16 YMM upper halves;
    // XRSTOR restores them.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        avxSetYmm(&m, 0, .{ 0xaaaa_bbbb, 0xcccc_dddd, 0x1111_2222, 0x3333_4444 });
        avxSetYmm(&m, 1, .{ 0xeeee_ffff, 0x1234_5678, 0x9abc_def0, 0x0fed_cba9 });
        m.regs.mxcsr = 0x1f80;
        m.regs.rcx = 0x20000;
        m.regs.rax = 7;
        m.regs.rdx = 0;
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x21 }); // xsave [rcx]
        _ = m.run(1);
        try t.expectEqual(@as(u64, 7), std.mem.readInt(u64, m.at(0x20200)[0..8], .little));
        try t.expectEqual(@as(u64, 0), std.mem.readInt(u64, m.at(0x20208)[0..8], .little));
        try t.expectEqual(@as(u64, 0x1111_2222), std.mem.readInt(u64, m.at(0x20240)[0..8], .little));
        try t.expectEqual(@as(u64, 0x3333_4444), std.mem.readInt(u64, m.at(0x20248)[0..8], .little));
        try t.expectEqual(@as(u64, 0x9abc_def0), std.mem.readInt(u64, m.at(0x20250)[0..8], .little));
        try t.expectEqual(@as(u64, 0xaaaa_bbbb), std.mem.readInt(u64, m.at(0x200a0)[0..8], .little));

        avxSetYmm(&m, 0, .{ 0, 0, 0, 0 });
        avxSetYmm(&m, 1, .{ 0, 0, 0, 0 });
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x29 }); // xrstor [rcx]
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x1111_2222), m.regs.ymm_hi[0][0]);
        try t.expectEqual(@as(u64, 0x3333_4444), m.regs.ymm_hi[0][1]);
        try t.expectEqual(@as(u64, 0x9abc_def0), m.regs.ymm_hi[1][0]);
        try t.expectEqual(@as(u64, 0xaaaa_bbbb), m.regs.xmm[0][0]);
    }
    // XSTATE_BV selects components: SSE only leaves the YMM uppers alone.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20000;
        m.regs.rax = 7;
        m.regs.rdx = 0;
        avxSetYmm(&m, 0, .{ 0x5566_7788, 0x99aa_bbcc, 0x1122_3344, 0x5566_7788 });
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x21 });
        _ = m.run(1);
        std.mem.writeInt(u64, m.at(0x200a0)[0..8], 0x0102_0304, .little);
        std.mem.writeInt(u64, m.at(0x20200)[0..8], 2, .little); // SSE only
        m.regs.xmm[0] = .{ 0, 0 };
        m.regs.ymm_hi[0] = .{ 0xdead, 0xbeef };
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x29 });
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x0102_0304), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0xdead), m.regs.ymm_hi[0][0]);
        try t.expectEqual(@as(u64, 0xbeef), m.regs.ymm_hi[0][1]);
    }
    // AVX only restores the YMM uppers and leaves the XMM low halves alone.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20000;
        m.regs.rax = 7;
        m.regs.rdx = 0;
        avxSetYmm(&m, 0, .{ 0x1111, 0x2222, 0x3333, 0x4444 });
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x21 });
        _ = m.run(1);
        std.mem.writeInt(u64, m.at(0x20200)[0..8], 4, .little); // AVX only
        m.regs.xmm[0] = .{ 0x7777, 0x8888 };
        m.regs.ymm_hi[0] = .{ 0, 0 };
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x29 });
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x7777), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0x8888), m.regs.xmm[0][1]);
        try t.expectEqual(@as(u64, 0x3333), m.regs.ymm_hi[0][0]);
        try t.expectEqual(@as(u64, 0x4444), m.regs.ymm_hi[0][1]);
    }
    // XSTATE_BV = 0 leaves everything alone; compressed format is #GP.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20000;
        avxSetYmm(&m, 0, .{ 1, 2, 3, 4 });
        std.mem.writeInt(u64, m.at(0x20200)[0..8], 0, .little);
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x29 });
        _ = m.run(1);
        try t.expectEqual(@as(u64, 3), m.regs.ymm_hi[0][0]);

        std.mem.writeInt(u64, m.at(0x20200)[0..8], 7, .little);
        std.mem.writeInt(u64, m.at(0x20208)[0..8], 1, .little); // XCOMP != 0
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x29 });
        try t.expectEqual(EV_MISALIGNED, m.run(1));

        std.mem.writeInt(u64, m.at(0x20208)[0..8], 0, .little);
        std.mem.writeInt(u64, m.at(0x20200)[0..8], 8, .little); // unsupported
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x29 });
        try t.expectEqual(EV_MISALIGNED, m.run(1));
    }
    // 64-byte alignment for XSAVE/XRSTOR; 16 for FXSAVE.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20001;
        m.regs.rax = 7;
        m.regs.rdx = 0;
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x21 });
        try t.expectEqual(EV_MISALIGNED, m.run(1));
        m.regs.rcx = 0x20008;
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x01 }); // fxsave
        try t.expectEqual(EV_MISALIGNED, m.run(1));
    }
    // A page-straddling XSAVE faults before writing anything.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        for (m.at(0x20f00)[0..256]) |*b| b.* = 0xaa;
        m.regs.rcx = 0x20f00;
        m.regs.rax = 7;
        m.regs.rdx = 0;
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x21 });
        try t.expectEqual(EV_FAULT, m.run(1));
        for (m.at(0x20f00)[0..256]) |b| try t.expectEqual(@as(u8, 0xaa), b);
    }
    // FXSAVE does not save YMM uppers; XSAVEOPT writes the full AVX state.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20000;
        avxSetYmm(&m, 0, .{ 0xaaaa, 0xbbbb, 0xcccc, 0xdddd });
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x01 }); // fxsave
        _ = m.run(1);
        m.regs.xmm[0] = .{ 0, 0 };
        m.regs.ymm_hi[0] = .{ 0x1234, 0x5678 };
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x09 }); // fxrstor
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xaaaa), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0x1234), m.regs.ymm_hi[0][0]);

        avxSetYmm(&m, 0, .{ 1, 2, 3, 4 });
        m.regs.rax = 7;
        m.regs.rdx = 0;
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x31 }); // xsaveopt
        _ = m.run(1);
        try t.expectEqual(@as(u64, 7), std.mem.readInt(u64, m.at(0x20200)[0..8], .little));
        try t.expectEqual(@as(u64, 3), std.mem.readInt(u64, m.at(0x20240)[0..8], .little));
    }
}

test "x86_64: cpuid leaf 0xd xsave sizes" {
    const want = [_][4]u64{
        .{ 0xe7, 2688, 2688, 0 },
        .{ 0xb, 2688, 0, 0 },
        .{ 256, 576, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
        .{ 64, 1088, 0, 0 },
        .{ 512, 1152, 0, 0 },
        .{ 1024, 1664, 0, 0 },
    };
    for (want, 0..) |w, sub| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.rax = 0xd;
        m.regs.rcx = sub;
        m.code(0x1000, &[_]u8{ 0x0f, 0xa2 }); // cpuid
        _ = m.run(1);
        try t.expectEqual(w[0], @as(u64, @truncate(m.regs.rax)));
        try t.expectEqual(w[1], @as(u64, @truncate(m.regs.rbx)));
        try t.expectEqual(w[2], @as(u64, @truncate(m.regs.rcx)));
        try t.expectEqual(w[3], @as(u64, @truncate(m.regs.rdx)));
    }
}

test "x86_64: AVX leftovers, VTEST/VCOMISS flags and movmsk" {
    // VTESTPS: ZF from (a & b) sign bits, CF from (~a & b) sign bits.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        avxSetYmm(&m, 1, .{ 0x8000_0000_8000_0000, 0x8000_0000_8000_0000, 0, 0 });
        avxSetYmm(&m, 2, .{ 0x8000_0000_0000_0000, 0, 0, 0 });
        m.regs.eflags = 0;
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x7d, 0x0e, 0xca }); // vtestps ymm2,ymm1
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0), m.regs.eflags & state.ZF);
        try t.expect(m.regs.eflags & state.CF != 0);
    }
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        avxSetYmm(&m, 1, .{ 0x8000_0000_8000_0000, 0x8000_0000_8000_0000, 0, 0 });
        avxSetYmm(&m, 2, .{ 0, 0, 0, 0 });
        m.regs.eflags = 0;
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x7d, 0x0e, 0xca });
        _ = m.run(1);
        try t.expect(m.regs.eflags & state.ZF != 0);
        try t.expect(m.regs.eflags & state.CF != 0);
    }
    // VCOMISS with a QNaN sets ZF|PF|CF.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 0x3f80_0000, 0 };
        m.regs.xmm[2] = .{ 0x7fc0_0000, 0 };
        m.regs.eflags = 0;
        m.code(0x1000, &[_]u8{ 0xc5, 0xf8, 0x2e, 0xca }); // vucomiss xmm2,xmm1
        _ = m.run(1);
        try t.expect(m.regs.eflags & state.ZF != 0);
        try t.expect(m.regs.eflags & state.PF != 0);
        try t.expect(m.regs.eflags & state.CF != 0);
    }
    // MOVMSKPS/MOVMSKPD include every sign bit (128 and 256 forms).
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[2] = .{ 0x8000_0000_0000_0000, 0x0000_0000_8000_0000 };
        m.regs.ymm_hi[2] = .{ 0x8000_0000_0000_0000, 0x0000_0000_8000_0000 };
        m.code(0x1000, &[_]u8{ 0xc5, 0xfc, 0x50, 0xc2 }); // vmovmskps ymm2,eax
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x66), m.regs.rax);
        m.code(0x1000, &[_]u8{ 0xc5, 0xfd, 0x50, 0xc2 }); // vmovmskpd ymm2,eax
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x5), m.regs.rax);
    }
    // VPHMINPOSUW and VPCMPISTRM's upper-YMM zeroing.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[2] = .{ 0x0007_0008_0001_0009, 0x0006_0005_0004_0003 };
        m.regs.ymm_hi[0] = .{ 0xdead, 0xbeef };
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x79, 0x41, 0xc2 }); // vphminposuw
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x0000_0000_0001_0001), m.regs.xmm[0][0]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][0]);
    }
}

test "x86_64: SHA/GFNI/ADX/F16C corpus (no #UD)" {
    const enc = [_][]const u8{
        &.{ 0x0f, 0x3a, 0xcc, 0xca, 0x03 }, // sha1rnds4 $3, %xmm2, %xmm1
        &.{ 0x0f, 0x38, 0xc8, 0xca }, // sha1nexte %xmm2, %xmm1
        &.{ 0x0f, 0x38, 0xc9, 0xca }, // sha1msg1 %xmm2, %xmm1
        &.{ 0x0f, 0x38, 0xca, 0xca }, // sha1msg2 %xmm2, %xmm1
        &.{ 0x0f, 0x38, 0xcb, 0xca }, // sha256rnds2 %xmm2, %xmm1
        &.{ 0x0f, 0x38, 0xcc, 0xca }, // sha256msg1 %xmm2, %xmm1
        &.{ 0x0f, 0x38, 0xcd, 0xca }, // sha256msg2 %xmm2, %xmm1
        &.{ 0x0f, 0x38, 0xc9, 0x08 }, // sha1msg1 (%rax), %xmm1
        &.{ 0x0f, 0x38, 0xcd, 0x08 }, // sha256msg2 (%rax), %xmm1
        &.{ 0x66, 0x0f, 0x38, 0xcf, 0xca }, // gf2p8mulb %xmm2, %xmm1
        &.{ 0x66, 0x0f, 0x3a, 0xce, 0xca, 0x05 }, // gf2p8affineqb $5, %xmm2, %xmm1
        &.{ 0x66, 0x0f, 0x3a, 0xcf, 0xca, 0x05 }, // gf2p8affineinvqb $5, %xmm2, %xmm1
        &.{ 0x66, 0x0f, 0x38, 0xcf, 0x08 }, // gf2p8mulb (%rax), %xmm1
        &.{ 0x66, 0x0f, 0x3a, 0xce, 0x08, 0x05 }, // gf2p8affineqb $5, (%rax), %xmm1
        &.{ 0xc4, 0xe2, 0x71, 0xcf, 0xc2 }, // vgf2p8mulb %xmm2, %xmm1, %xmm0
        &.{ 0xc4, 0xe2, 0x75, 0xcf, 0xc2 }, // vgf2p8mulb %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0xf1, 0xce, 0xc2, 0x05 }, // vgf2p8affineqb $5, %xmm2, %xmm1, %xmm0
        &.{ 0xc4, 0xe3, 0xf5, 0xce, 0xc2, 0x05 }, // vgf2p8affineqb $5, %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe3, 0xf1, 0xcf, 0xc2, 0x05 }, // vgf2p8affineinvqb $5, %xmm2, %xmm1, %xmm0
        &.{ 0xc4, 0xe3, 0xf5, 0xcf, 0xc2, 0x05 }, // vgf2p8affineinvqb $5, %ymm2, %ymm1, %ymm0
        &.{ 0xc4, 0xe2, 0x75, 0xcf, 0x00 }, // vgf2p8mulb (%rax), %ymm1, %ymm0
        &.{ 0x66, 0x0f, 0x38, 0xf6, 0xc1 }, // adcx %ecx, %eax
        &.{ 0x66, 0x48, 0x0f, 0x38, 0xf6, 0xc1 }, // adcx %rcx, %rax
        &.{ 0xf3, 0x0f, 0x38, 0xf6, 0xc1 }, // adox %ecx, %eax
        &.{ 0xf3, 0x48, 0x0f, 0x38, 0xf6, 0xc1 }, // adox %rcx, %rax
        &.{ 0x66, 0x48, 0x0f, 0x38, 0xf6, 0x08 }, // adcx (%rax), %rcx
        &.{ 0xf3, 0x48, 0x0f, 0x38, 0xf6, 0x08 }, // adox (%rax), %rcx
        &.{ 0xc4, 0xe2, 0x79, 0x13, 0xc2 }, // vcvtph2ps %xmm2, %xmm0
        &.{ 0xc4, 0xe2, 0x7d, 0x13, 0xc2 }, // vcvtph2ps %xmm2, %ymm0
        &.{ 0xc4, 0xe2, 0x79, 0x13, 0x00 }, // vcvtph2ps (%rax), %xmm0
        &.{ 0xc4, 0xe2, 0x7d, 0x13, 0x00 }, // vcvtph2ps (%rax), %ymm0
        &.{ 0xc4, 0xe3, 0x79, 0x1d, 0xd0, 0x00 }, // vcvtps2ph $0, %xmm2, %xmm0
        &.{ 0xc4, 0xe3, 0x79, 0x1d, 0xd0, 0x04 }, // vcvtps2ph $4, %xmm2, %xmm0
        &.{ 0xc4, 0xe3, 0x7d, 0x1d, 0xd0, 0x00 }, // vcvtps2ph $0, %ymm2, %xmm0
        &.{ 0xc4, 0xe3, 0x7d, 0x1d, 0xd0, 0x04 }, // vcvtps2ph $4, %ymm2, %xmm0
        &.{ 0xc4, 0xe3, 0x7d, 0x1d, 0x10, 0x04 }, // vcvtps2ph $4, %ymm2, (%rax)
        &.{ 0xc4, 0xe3, 0x79, 0x1d, 0x10, 0x00 }, // vcvtps2ph $0, %xmm2, (%rax)
    };
    for (enc, 0..) |bytes, i| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 4);
        m.regs.rax = 0x20000;
        m.regs.rcx = 0x20000;
        m.regs.rdi = 0x20000;
        m.code(0x1000, bytes);
        const e = m.run(1);
        if (e == EV_ILLEGAL) {
            std.debug.print("feature corpus encoding {d} reported illegal\n", .{i});
            return error.TestUnexpectedResult;
        }
    }
}

test "x86_64: ADCX/ADOX flag semantics" {
    // ADCX updates CF and preserves OF.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.rax = 0xffff_ffff_ffff_ffff;
        m.regs.rcx = 1;
        m.regs.eflags = state.OF; // CF clear
        m.code(0x1000, &[_]u8{ 0x66, 0x48, 0x0f, 0x38, 0xf6, 0xc1 }); // adcx rcx,rax
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0), m.regs.rax);
        try t.expect(m.regs.eflags & state.CF != 0);
        try t.expect(m.regs.eflags & state.OF != 0);
    }
    // ADOX updates OF and preserves CF.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.rax = 0x7fff_ffff_ffff_ffff;
        m.regs.rcx = 1;
        m.regs.eflags = state.CF; // OF clear
        m.code(0x1000, &[_]u8{ 0xf3, 0x48, 0x0f, 0x38, 0xf6, 0xc1 }); // adox rcx,rax
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x8000_0000_0000_0000), m.regs.rax);
        try t.expect(m.regs.eflags & state.OF != 0);
        try t.expect(m.regs.eflags & state.CF != 0);
    }
    // 32-bit ADOX with OF already set adds the OF carry-in and wraps.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.rax = 0xffff_ffff;
        m.regs.rcx = 0;
        m.regs.eflags = state.OF;
        m.code(0x1000, &[_]u8{ 0xf3, 0x0f, 0x38, 0xf6, 0xc1 }); // adox ecx,eax
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0), m.regs.rax & 0xffff_ffff);
        try t.expect(m.regs.eflags & state.OF == 0);
    }
}

test "x86_64: GFNI multiply and F16C conversions" {
    // GF(2^8) multiply: 0x57 * 0x83 = 0xc1.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[1] = .{ 0x5757_5757_5757_5757, 0x5757_5757_5757_5757 };
        m.regs.xmm[2] = .{ 0x8383_8383_8383_8383, 0x8383_8383_8383_8383 };
        m.code(0x1000, &[_]u8{ 0x66, 0x0f, 0x38, 0xcf, 0xca }); // gf2p8mulb xmm1,xmm2
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xc1c1_c1c1_c1c1_c1c1), m.regs.xmm[1][0]);
        try t.expectEqual(@as(u64, 0xc1c1_c1c1_c1c1_c1c1), m.regs.xmm[1][1]);
    }
    // Legacy GFNI requires a 16-byte aligned memory operand.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20001;
        m.code(0x1000, &[_]u8{ 0x66, 0x0f, 0x38, 0xcf, 0x09 }); // gf2p8mulb (%rcx),xmm1
        try t.expectEqual(EV_MISALIGNED, m.run(1));
    }
    // PH2PS: 1.0, min subnormal, inf, SNaN (sets IE).
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[2] = .{ 0x7d00_7c00_0001_3c00, 0 };
        m.regs.mxcsr = 0;
        m.code(0x1000, &[_]u8{ 0xc4, 0xe2, 0x7d, 0x13, 0xc2 }); // vcvtph2ps xmm2,ymm0
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @truncate(m.regs.xmm[0][0])));
        try t.expectEqual(@as(u32, 0x3380_0000), @as(u32, @truncate(m.regs.xmm[0][0] >> 32)));
        try t.expectEqual(@as(u32, 0x7f80_0000), @as(u32, @truncate(m.regs.xmm[0][1])));
        try t.expectEqual(@as(u32, 0x7fe0_0000), @as(u32, @truncate(m.regs.xmm[0][1] >> 32)));
        try t.expect(m.regs.mxcsr & 1 != 0); // SNaN
    }
    // PS2PH: overflow, tiny, and round-to-nearest-even.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.ymm_hi[2] = .{ 0, 0 };
        m.regs.xmm[2] = .{ 0x4780_0000_3f80_0000, 0x3300_0000_3f80_1000 };
        m.regs.mxcsr = 0;
        m.code(0x1000, &[_]u8{ 0xc4, 0xe3, 0x7d, 0x1d, 0xd0, 0x00 }); // vcvtps2ph $0
        _ = m.run(1);
        // 1.0 -> 0x3c00, 1+2^-11 -> 0x3c00 (tie to even), 2^-25 -> 0,
        // 65536 -> inf.
        try t.expectEqual(@as(u32, 0x7c00_3c00), @as(u32, @truncate(m.regs.xmm[0][0])));
        try t.expectEqual(@as(u32, 0x0000_3c00), @as(u32, @truncate(m.regs.xmm[0][0] >> 32)));
        try t.expect(m.regs.mxcsr & 0x08 != 0); // OE
        try t.expect(m.regs.mxcsr & 0x20 != 0); // PE
    }
    // RUP: 1+2^-11 -> 0x3c01, and MXCSR.RC is used when imm[2] is set.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.xmm[2] = .{ 0x3f80_1000, 0 };
        m.regs.ymm_hi[2] = .{ 0, 0 };
        m.regs.mxcsr = 0x4000; // RUP
        m.code(0x1000, &[_]u8{ 0xc4, 0xe3, 0x79, 0x1d, 0xd0, 0x04 }); // vcvtps2ph $4,xmm2,xmm0
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0x0000_3c01), @as(u32, @truncate(m.regs.xmm[0][0])));
    }
}

test "x86_64: XSAVEC/XSAVES compact format and XRSTOR/XRSTORS" {
    // Fully non-init state: compact save has XSTATE_BV=7 and XCOMP_BV with
    // bit 63; XRSTOR restores it.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20000;
        m.regs.rax = 7;
        m.regs.rdx = 0;
        m.regs.fsw = 0x0001; // x87 non-init
        m.regs.mxcsr = 0x1f80;
        m.regs.xmm[1] = .{ 0x1111_2222_3333_4444, 0x5555_6666_7777_8888 };
        avxSetYmm(&m, 2, .{ 0, 0, 0xaaaa_bbbb_cccc_dddd, 0xeeee_ffff_0000_1111 });
        m.code(0x1000, &[_]u8{ 0x0f, 0xc7, 0x21 }); // xsavec [rcx]
        _ = m.run(1);
        try t.expectEqual(@as(u64, 7), std.mem.readInt(u64, m.at(0x20200)[0..8], .little));
        try t.expectEqual(@as(u64, 0x8000_0000_0000_0007), std.mem.readInt(u64, m.at(0x20208)[0..8], .little));
        try t.expectEqual(@as(u64, 0xaaaa_bbbb_cccc_dddd), std.mem.readInt(u64, m.at(0x20260)[0..8], .little));

        m.regs.xmm[1] = .{ 0, 0 };
        avxSetYmm(&m, 2, .{ 0, 0, 0, 0 });
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x29 }); // xrstor [rcx]
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x1111_2222_3333_4444), m.regs.xmm[1][0]);
        try t.expectEqual(@as(u64, 0xaaaa_bbbb_cccc_dddd), m.regs.ymm_hi[2][0]);
        try t.expectEqual(@as(u64, 0xeeee_ffff_0000_1111), m.regs.ymm_hi[2][1]);
    }
    // Init-state optimization: only the SSE component is non-init, so
    // XSTATE_BV has bit 1 only; XRSTOR sets x87 and AVX to init.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20000;
        m.regs.rax = 7;
        m.regs.rdx = 0;
        m.regs.fsw = 0; // x87 init
        m.regs.mxcsr = 0x1f80;
        m.regs.xmm[3] = .{ 0x1234_5678_9abc_def0, 0 };
        m.code(0x1000, &[_]u8{ 0x0f, 0xc7, 0x21 }); // xsavec
        _ = m.run(1);
        try t.expectEqual(@as(u64, 2), std.mem.readInt(u64, m.at(0x20200)[0..8], .little));
        try t.expectEqual(@as(u64, 0x8000_0000_0000_0007), std.mem.readInt(u64, m.at(0x20208)[0..8], .little));
        // Clear XSTATE_BV to make every component init on restore.
        std.mem.writeInt(u64, m.at(0x20200)[0..8], 0, .little);
        m.regs.fsw = 0x1234;
        m.regs.xmm[3] = .{ 0xdead, 0xbeef };
        avxSetYmm(&m, 0, .{ 0, 0, 1, 2 });
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x29 }); // xrstor compact
        _ = m.run(1);
        try t.expectEqual(@as(u16, 0), m.regs.fsw);
        try t.expectEqual(@as(u16, 0x037f), m.regs.fcw);
        try t.expectEqual(@as(u64, 0), m.regs.xmm[3][0]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][0]);
        try t.expectEqual(@as(u64, 0), m.regs.ymm_hi[0][1]);
    }
    // An empty tag word with a leftover (nonzero) data register is not the
    // architectural init state: the x87 component is written and XSTATE_BV
    // bit 0 is set.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20000;
        m.regs.rax = 7;
        m.regs.rdx = 0;
        m.regs.x87[0] = .{ 0x8000_0000_0000_0000, 0x3fff }; // 1.0, tag empty
        m.regs.ftw = 0xffff;
        m.code(0x1000, &[_]u8{ 0x0f, 0xc7, 0x21 }); // xsavec
        _ = m.run(1);
        try t.expectEqual(@as(u64, 1), std.mem.readInt(u64, m.at(0x20200)[0..8], .little) & 1);
        try t.expectEqual(@as(u64, 0x8000_0000_0000_0000), std.mem.readInt(u64, m.at(0x20020)[0..8], .little));
    }
    // The save instructions leave the reserved header bytes untouched and
    // XRSTOR rejects a header whose reserved bytes are nonzero.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        for (0..2 * 4096) |i| m.at(0x20000 + i)[0] = 0xcc;
        m.regs.rcx = 0x20000;
        m.regs.rax = 7;
        m.regs.rdx = 0;
        m.regs.fsw = 1;
        avxSetYmm(&m, 0, .{ 0, 0, 3, 4 });
        m.regs.xmm[0] = .{ 1, 2 };
        m.code(0x1000, &[_]u8{ 0x0f, 0xc7, 0x21 }); // xsavec
        _ = m.run(1);
        try t.expectEqual(@as(u8, 0xcc), m.at(0x20210)[0]);
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x29 }); // xrstor
        try t.expectEqual(EV_MISALIGNED, m.run(1));
        for (0..48) |i| m.at(0x20210 + i)[0] = 0;
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x29 });
        _ = m.run(1);
        try t.expectEqual(@as(u64, 1), m.regs.xmm[0][0]);
    }
    // XRSTORS requires the compact form.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20000;
        std.mem.writeInt(u64, m.at(0x20200)[0..8], 7, .little);
        std.mem.writeInt(u64, m.at(0x20208)[0..8], 0, .little);
        m.code(0x1000, &[_]u8{ 0x0f, 0xc7, 0x19 }); // xrstors [rcx]
        try t.expectEqual(EV_MISALIGNED, m.run(1));
    }
    // XCOMP_BV components outside XCR0 are rejected.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20000;
        std.mem.writeInt(u64, m.at(0x20200)[0..8], 7, .little);
        std.mem.writeInt(u64, m.at(0x20208)[0..8], 0x8000_0000_0000_0008, .little);
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x29 });
        try t.expectEqual(EV_MISALIGNED, m.run(1));
    }
    // XSAVES has the same compact representation for this CPU's state.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rcx = 0x20000;
        m.regs.rax = 7;
        m.regs.rdx = 0;
        m.regs.fsw = 1;
        m.regs.xmm[1] = .{ 0x55aa_55aa_55aa_55aa, 0 };
        avxSetYmm(&m, 0, .{ 0, 0, 1, 2 });
        m.code(0x1000, &[_]u8{ 0x0f, 0xc7, 0x29 }); // xsaves [rcx]
        _ = m.run(1);
        try t.expectEqual(@as(u64, 7), std.mem.readInt(u64, m.at(0x20200)[0..8], .little));
        try t.expectEqual(@as(u64, 0x8000_0000_0000_0007), std.mem.readInt(u64, m.at(0x20208)[0..8], .little));
    }
}

fn testZmmGet(m: *Machine, i: u5) [8]u64 {
    var v: [8]u64 = undefined;
    if (i < 16) {
        v[0] = m.regs.xmm[i][0];
        v[1] = m.regs.xmm[i][1];
        v[2] = m.regs.ymm_hi[i][0];
        v[3] = m.regs.ymm_hi[i][1];
    } else {
        const j: usize = @intCast(i - 16);
        v[0] = m.regs.zmm16_lo[j][0];
        v[1] = m.regs.zmm16_lo[j][1];
        v[2] = m.regs.zmm16_hi[j][0];
        v[3] = m.regs.zmm16_hi[j][1];
    }
    v[4] = m.regs.zmm_hi256[i][0];
    v[5] = m.regs.zmm_hi256[i][1];
    v[6] = m.regs.zmm_hi384[i][0];
    v[7] = m.regs.zmm_hi384[i][1];
    return v;
}

fn testZmmSet(m: *Machine, i: u5, v: [8]u64) void {
    if (i < 16) {
        m.regs.xmm[i] = .{ v[0], v[1] };
        m.regs.ymm_hi[i] = .{ v[2], v[3] };
    } else {
        const j: usize = @intCast(i - 16);
        m.regs.zmm16_lo[j] = .{ v[0], v[1] };
        m.regs.zmm16_hi[j] = .{ v[2], v[3] };
    }
    m.regs.zmm_hi256[i] = .{ v[4], v[5] };
    m.regs.zmm_hi384[i] = .{ v[6], v[7] };
}

test "x86_64: EVEX first increment (VMOVDQU64, VADDPS/PD, upper zeroing)" {
    // Register-to-register VMOVDQU64 with the extended registers: the
    // encoding for `vmovdqu64 %zmm17,%zmm18`.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        const v = [8]u64{ 1, 2, 3, 4, 5, 6, 7, 8 };
        testZmmSet(&m, 17, v);
        m.code(0x1000, &[_]u8{ 0x62, 0xa1, 0xfe, 0x48, 0x6f, 0xd1 });
        _ = m.run(1);
        try t.expectEqual(v, testZmmGet(&m, 18));
    }
    // 512-bit memory store and load round-trip.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rax = 0x20000;
        const v = [8]u64{
            0x0706_0504_0302_0100, 0x0f0e_0d0c_0b0a_0908,
            0x1716_1514_1312_1110, 0x1f1e_1d1c_1b1a_1918,
            0x2726_2524_2322_2120, 0x2f2e_2d2c_2b2a_2928,
            0x3736_3534_3332_3130, 0x3f3e_3d3c_3b3a_3938,
        };
        testZmmSet(&m, 1, v);
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0xfe, 0x48, 0x7f, 0x08 }); // store
        _ = m.run(1);
        for (0..8) |i| {
            try t.expectEqual(v[i], std.mem.readInt(u64, m.at(0x20000 + i * 8)[0..8], .little));
        }
        testZmmSet(&m, 1, @splat(0));
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0xfe, 0x48, 0x6f, 0x08 }); // load
        _ = m.run(1);
        try t.expectEqual(v, testZmmGet(&m, 1));
    }
    // 128-bit VADDPS zeroes bits 128..511; 256-bit zeroes 256..511.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        const ones: [8]u64 = @splat(0x3f80_0000_3f80_0000); // 1.0f pairs
        const twos: [8]u64 = @splat(0x4000_0000_4000_0000); // 2.0f pairs
        testZmmSet(&m, 0, @splat(0));
        testZmmSet(&m, 1, ones);
        testZmmSet(&m, 2, twos);
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x74, 0x08, 0x58, 0xc2 }); // vaddps zmm0,zmm1,zmm2 (128)
        _ = m.run(1);
        var v = testZmmGet(&m, 0);
        try t.expectEqual(@as(u64, 0x4040_0000_4040_0000), v[0]);
        try t.expectEqual(@as(u64, 0x4040_0000_4040_0000), v[1]);
        for (2..8) |i| try t.expectEqual(@as(u64, 0), v[i]);

        testZmmSet(&m, 0, @splat(0));
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x74, 0x28, 0x58, 0xc2 }); // 256-bit
        _ = m.run(1);
        v = testZmmGet(&m, 0);
        for (0..4) |i| try t.expectEqual(@as(u64, 0x4040_0000_4040_0000), v[i]);
        for (4..8) |i| try t.expectEqual(@as(u64, 0), v[i]);
    }
    // 512-bit VADDPS with extended registers, and disp8*N scaling.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rax = 0x20000;
        const ones: [8]u64 = @splat(0x3f80_0000_3f80_0000);
        testZmmSet(&m, 17, ones);
        testZmmSet(&m, 18, ones);
        // vaddps zmm16,zmm17,zmm18 (reg form)
        m.code(0x1000, &[_]u8{ 0x62, 0xa1, 0x74, 0x40, 0x58, 0xc2 });
        _ = m.run(1);
        const v = testZmmGet(&m, 16);
        for (0..8) |i| try t.expectEqual(@as(u64, 0x4000_0000_4000_0000), v[i]);

        // vaddps zmm1,zmm1,[rax+64]: disp8 = 1 scaled by 64.
        for (0..8) |i| {
            std.mem.writeInt(u64, m.at(0x20000 + 64 + i * 8)[0..8], 0x3f80_0000_3f80_0000, .little);
        }
        testZmmSet(&m, 1, ones);
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x74, 0x48, 0x58, 0x48, 0x01 });
        _ = m.run(1);
        const w = testZmmGet(&m, 1);
        for (0..8) |i| try t.expectEqual(@as(u64, 0x4000_0000_4000_0000), w[i]);
    }
    // VZEROUPPER clears the upper 384 bits of zmm0..15 only; VZEROALL
    // clears all of zmm0..15. ZMM16..31 are unaffected by VZEROUPPER.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        testZmmSet(&m, 0, @splat(0x1111));
        testZmmSet(&m, 16, @splat(0x2222));
        m.code(0x1000, &[_]u8{ 0xc5, 0xf8, 0x77 }); // vzeroupper
        _ = m.run(1);
        const z0 = testZmmGet(&m, 0);
        try t.expectEqual(@as(u64, 0x1111), z0[0]);
        try t.expectEqual(@as(u64, 0x1111), z0[1]);
        for (2..8) |i| try t.expectEqual(@as(u64, 0), z0[i]);
        try t.expectEqual([8]u64{ 0x2222, 0x2222, 0x2222, 0x2222, 0x2222, 0x2222, 0x2222, 0x2222 }, testZmmGet(&m, 16));

        testZmmSet(&m, 0, @splat(0x1111));
        m.code(0x1000, &[_]u8{ 0xc5, 0xfc, 0x77 }); // vzeroall
        _ = m.run(1);
        const z1 = testZmmGet(&m, 0);
        for (0..8) |i| try t.expectEqual(@as(u64, 0), z1[i]);
        try t.expectEqual([8]u64{ 0x2222, 0x2222, 0x2222, 0x2222, 0x2222, 0x2222, 0x2222, 0x2222 }, testZmmGet(&m, 16));
    }
}

test "x86_64: EVEX opmask instructions (KMOV/KLOGIC/KTEST/KSHIFT/KUNPCK)" {
    // KUNPCKBW k3 = (k2 << 8) | k1 (low half from rm, high from vvvv).
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.k[1] = 0x00ff;
        m.regs.k[2] = 0xa5;
        m.code(0x1000, &[_]u8{ 0xc5, 0xed, 0x4b, 0xd9 }); // kunpckbw %k1,%k2,%k3
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xa5ff), m.regs.k[3]);
    }
    // KANDW/KANDNW/KORW/KXORW/knotw, all width-masked and zero-extended.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.k[1] = 0xff00;
        m.regs.k[2] = 0x0f0f;
        m.code(0x1000, &[_]u8{ 0xc5, 0xec, 0x41, 0xd9 }); // kandw
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x0f00), m.regs.k[3]);
        m.code(0x1000, &[_]u8{ 0xc5, 0xec, 0x42, 0xd9 }); // kandnw
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xf000), m.regs.k[3]);
        m.code(0x1000, &[_]u8{ 0xc5, 0xec, 0x45, 0xd9 }); // korw
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xff0f), m.regs.k[3]);
        m.code(0x1000, &[_]u8{ 0xc5, 0xec, 0x47, 0xd9 }); // kxorw
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xf00f), m.regs.k[3]);
        m.regs.k[1] = 0xffff_ffff_ffff_0000;
        m.code(0x1000, &[_]u8{ 0xc5, 0xf8, 0x44, 0xd1 }); // knotw %k1,%k2
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xffff), m.regs.k[2]);
    }
    // KTESTB flags: ZF=(reg&rm)==0, CF=(reg&~rm)==0, others clear.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.k[1] = 0xf0;
        m.regs.k[2] = 0x0f;
        m.regs.eflags = state.CF | state.PF | state.AF | state.SF | state.OF | state.ZF;
        m.code(0x1000, &[_]u8{ 0xc5, 0xf9, 0x99, 0xd1 }); // ktestb %k1,%k2
        _ = m.run(1);
        try t.expectEqual(state.ZF, m.regs.eflags & (state.CF | state.PF | state.AF | state.ZF | state.SF | state.OF));

        m.regs.k[2] = 0xf0;
        m.regs.eflags = 0;
        m.code(0x1000, &[_]u8{ 0xc5, 0xf9, 0x99, 0xd1 });
        _ = m.run(1);
        try t.expectEqual(state.CF, m.regs.eflags & (state.CF | state.PF | state.AF | state.ZF | state.SF | state.OF));

        m.regs.k[1] = 0x00f0;
        m.regs.k[2] = 0x001f;
        m.regs.eflags = 0;
        m.code(0x1000, &[_]u8{ 0xc5, 0xf9, 0x99, 0xd1 });
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0), m.regs.eflags & (state.CF | state.PF | state.AF | state.ZF | state.SF | state.OF));
    }
    // KSHIFTLB/kshiftrq with counts past the element width.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.k[1] = 0x8001;
        m.code(0x1000, &[_]u8{ 0xc4, 0xe3, 0x79, 0x32, 0xd1, 0x03 }); // kshiftlb $3
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x08), m.regs.k[2]);
        m.code(0x1000, &[_]u8{ 0xc4, 0xe3, 0x79, 0x32, 0xd1, 0x0c }); // kshiftlb $12
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0), m.regs.k[2]);
        m.regs.k[1] = 0x8000_0000_0000_0000;
        m.code(0x1000, &[_]u8{ 0xc4, 0xe3, 0xf9, 0x31, 0xd1, 0x04 }); // kshiftrq $4
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x0800_0000_0000_0000), m.regs.k[2]);
    }
    // KMOVB/W/D/Q register/memory/GPR directions and zero extension.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rax = 0xffff_ffff_ffff_ffff;
        m.code(0x1000, &[_]u8{ 0xc5, 0xf9, 0x92, 0xd0 }); // kmovb %eax,%k2
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xff), m.regs.k[2]);
        m.regs.rax = 0;
        m.code(0x1000, &[_]u8{ 0xc5, 0xf9, 0x93, 0xc2 }); // kmovb %k2,%eax
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xff), m.regs.rax);
        m.regs.rax = 0x1234_5678_9abc_def0;
        m.code(0x1000, &[_]u8{ 0xc5, 0xfb, 0x92, 0xd0 }); // kmovd %eax,%k2
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x9abc_def0), m.regs.k[2]);
        m.regs.rax = 0;
        m.code(0x1000, &[_]u8{ 0xc5, 0xfb, 0x93, 0xc2 }); // kmovd %k2,%eax
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x9abc_def0), m.regs.rax);
        m.regs.rax = 0x0123_4567_89ab_cdef;
        m.code(0x1000, &[_]u8{ 0xc4, 0xe1, 0xfb, 0x92, 0xd0 }); // kmovq %rax,%k2
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x0123_4567_89ab_cdef), m.regs.k[2]);
        m.regs.rax = 0;
        m.code(0x1000, &[_]u8{ 0xc4, 0xe1, 0xfb, 0x93, 0xc2 }); // kmovq %k2,%rax
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x0123_4567_89ab_cdef), m.regs.rax);
        // kmovw k -> m16 / m16 -> k
        m.regs.k[1] = 0xabcd;
        m.regs.rcx = 0x20000;
        m.code(0x1000, &[_]u8{ 0xc5, 0xf8, 0x91, 0x09 }); // kmovw %k1,(%rcx)
        _ = m.run(1);
        try t.expectEqual(@as(u16, 0xabcd), std.mem.readInt(u16, m.at(0x20000)[0..2], .little));
        m.regs.k[1] = 0;
        m.code(0x1000, &[_]u8{ 0xc5, 0xf8, 0x90, 0x09 }); // kmovw (%rcx),%k1
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xabcd), m.regs.k[1]);
    }
}

fn testZmmSet32(m: *Machine, i: u5, vals: [16]u32) void {
    testZmmSet(m, i, .{
        @as(u64, vals[1]) << 32 | vals[0],
        @as(u64, vals[3]) << 32 | vals[2],
        @as(u64, vals[5]) << 32 | vals[4],
        @as(u64, vals[7]) << 32 | vals[6],
        @as(u64, vals[9]) << 32 | vals[8],
        @as(u64, vals[11]) << 32 | vals[10],
        @as(u64, vals[13]) << 32 | vals[12],
        @as(u64, vals[15]) << 32 | vals[14],
    });
}

fn testZmmGet32(m: *Machine, i: u5) [16]u32 {
    const v = testZmmGet(m, i);
    var out: [16]u32 = undefined;
    for (0..8) |j| {
        out[2 * j] = @truncate(v[j]);
        out[2 * j + 1] = @truncate(v[j] >> 32);
    }
    return out;
}

test "x86_64: EVEX masked moves, alignment and fault suppression" {
    // VMOVDQU32 load {k1}{z} and merge.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        for (0..64) |i| m.at(0x20000 + i)[0] = @intCast(i);
        m.regs.rax = 0x20000;
        m.regs.k[1] = 0x00ff;
        testZmmSet32(&m, 1, @splat(0xdead_beef));
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7e, 0xc9, 0x6f, 0x08 }); // zmm1{k1}{z}, [rax]
        _ = m.run(1);
        var v = testZmmGet32(&m, 1);
        for (0..8) |i| try t.expectEqual(@as(u32, @intCast(i * 4)) | (@as(u32, @intCast(i * 4 + 1)) << 8) |
            (@as(u32, @intCast(i * 4 + 2)) << 16) | (@as(u32, @intCast(i * 4 + 3)) << 24), v[i]);
        for (8..16) |i| try t.expectEqual(@as(u32, 0), v[i]);
        // Merge variant keeps the old lanes.
        testZmmSet32(&m, 1, @splat(0xdead_beef));
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7e, 0x49, 0x6f, 0x08 });
        _ = m.run(1);
        v = testZmmGet32(&m, 1);
        for (8..16) |i| try t.expectEqual(@as(u32, 0xdead_beef), v[i]);
    }
    // Masked store writes only active elements; masked-off bytes stay put.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        for (0..64) |i| m.at(0x20000 + i)[0] = 0xcc;
        m.regs.rax = 0x20000;
        m.regs.k[1] = 0x5555;
        var vals: [16]u32 = undefined;
        for (0..16) |i| vals[i] = @intCast(0x1000 + i);
        testZmmSet32(&m, 1, vals);
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7e, 0x49, 0x7f, 0x08 }); // [rax]{k1}, zmm1
        _ = m.run(1);
        for (0..16) |i| {
            const off = i * 4;
            const got = std.mem.readInt(u32, m.at(0x20000 + off)[0..4], .little);
            if ((i & 1) == 0) {
                try t.expectEqual(vals[i], got);
            } else {
                try t.expectEqual(@as(u32, 0xcccc_cccc), got);
            }
        }
    }
    // Byte and word element masking.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        for (0..64) |i| m.at(0x20000 + i)[0] = @intCast(0x80 + i);
        m.regs.rax = 0x20000;
        m.regs.k[1] = 0xaaaa_aaaa_aaaa_aaaa;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7f, 0xc9, 0x6f, 0x08 }); // vmovdqu8 zmm1{k1}{z}, [rax]
        _ = m.run(1);
        const bytes: [64]u8 = @bitCast(testZmmGet(&m, 1));
        for (0..64) |i| {
            if (i & 1 != 0) {
                try t.expectEqual(@as(u8, @intCast(0x80 + i)), bytes[i]);
            } else {
                try t.expectEqual(@as(u8, 0), bytes[i]);
            }
        }
        // Word lanes: only the first 16 words are written; the rest keep
        // their previous bytes.
        for (0..64) |i| m.at(0x20000 + i)[0] = 0xcc;
        var words: [32]u16 = undefined;
        for (0..32) |i| words[i] = @intCast(0x4000 + i);
        var wq: [8]u64 = undefined;
        for (0..8) |i| {
            wq[i] = @as(u64, words[4 * i]) | (@as(u64, words[4 * i + 1]) << 16) |
                (@as(u64, words[4 * i + 2]) << 32) | (@as(u64, words[4 * i + 3]) << 48);
        }
        testZmmSet(&m, 1, wq);
        m.regs.k[1] = 0xffff;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0xff, 0x49, 0x7f, 0x08 }); // vmovdqu16 [rax]{k1}, zmm1
        _ = m.run(1);
        for (0..16) |i| try t.expectEqual(words[i], std.mem.readInt(u16, m.at(0x20000 + 2 * i)[0..2], .little));
        for (16..32) |i| try t.expectEqual(@as(u16, 0xcccc), std.mem.readInt(u16, m.at(0x20000 + 2 * i)[0..2], .little));
    }
    // Register-to-register masked move with merge and zeroing.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        testZmmSet(&m, 1, @splat(0x1111_1111_1111_1111));
        testZmmSet(&m, 2, @splat(0x2222_2222_2222_2222));
        m.regs.k[1] = 0x0003;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0xfe, 0x49, 0x6f, 0xca }); // vmovdqu64 zmm1{k1}, zmm2
        _ = m.run(1);
        var v = testZmmGet(&m, 1);
        try t.expectEqual(@as(u64, 0x2222_2222_2222_2222), v[0]);
        try t.expectEqual(@as(u64, 0x2222_2222_2222_2222), v[1]);
        try t.expectEqual(@as(u64, 0x1111_1111_1111_1111), v[2]);
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7e, 0xc9, 0x6f, 0xca }); // vmovdqu32 zmm1{k1}{z}, zmm2
        _ = m.run(1);
        v = testZmmGet(&m, 1);
        try t.expectEqual(@as(u64, 0x2222_2222_2222_2222), v[0]);
        try t.expectEqual(@as(u64, 0), v[1]);
        try t.expectEqual(@as(u64, 0), v[2]);
        // 7F with a register destination merges/zeroes into ModRM.rm.
        testZmmSet(&m, 1, @splat(0x1111_1111_1111_1111));
        testZmmSet(&m, 2, @splat(0x2222_2222_2222_2222));
        m.regs.k[1] = 0x0f;
        // 7F: ModRM.reg is the source (zmm1) and ModRM.rm the destination
        // (zmm2).
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7e, 0x49, 0x7f, 0xca });
        _ = m.run(1);
        const d = testZmmGet(&m, 2);
        try t.expectEqual(@as(u64, 0x1111_1111_1111_1111), d[0]);
        try t.expectEqual(@as(u64, 0x1111_1111_1111_1111), d[1]);
        try t.expectEqual(@as(u64, 0x2222_2222_2222_2222), d[2]);
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7e, 0xc9, 0x7f, 0xca }); // {z}
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0), testZmmGet(&m, 2)[2]);
    }
    // Aligned forms fault when an element is active, but a fully masked
    // access suppresses the alignment check too.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rax = 0x20001;
        m.regs.k[1] = 0xffff;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7d, 0x49, 0x6f, 0x08 }); // vmovdqa32 zmm1{k1}, [rax]
        try t.expectEqual(EV_MISALIGNED, m.run(1));
        m.regs.k[1] = 0;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7d, 0x49, 0x6f, 0x08 });
        _ = m.run(1);
        m.regs.k[1] = 0xffff;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7c, 0x49, 0x29, 0x08 }); // vmovaps [rax]{k1}, zmm1
        try t.expectEqual(EV_MISALIGNED, m.run(1));
        m.regs.k[1] = 0;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7c, 0x49, 0x29, 0x08 });
        _ = m.run(1);
    }
    // Masked load must not touch masked-off pages.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rax = 0x20ff0; // 16 bytes before the end of the mapped page
        m.regs.k[1] = 0x000f; // first four dword lanes
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7e, 0x49, 0x6f, 0x08 }); // vmovdqu32 zmm1{k1}, [rax]
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0), testZmmGet(&m, 1)[2]);
    }
}

test "x86_64: EVEX FP masking, broadcast, embedded rounding and MXCSR" {
    const one: u32 = 0x3f80_0000;
    const two: u32 = 0x4000_0000;
    const nine: u32 = 0x4110_0000;
    const half_ulp: u32 = 0x3380_0000; // 2^-24
    // Masked VADDPS merge and zeroing.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        testZmmSet32(&m, 0, @splat(nine));
        testZmmSet32(&m, 1, @splat(one));
        testZmmSet32(&m, 2, @splat(two));
        m.regs.k[1] = 0x00ff;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x74, 0x49, 0x58, 0xc2 }); // zmm0{k1}, zmm1, zmm2
        _ = m.run(1);
        var v = testZmmGet32(&m, 0);
        for (0..8) |i| try t.expectEqual(@as(u32, 0x4040_0000), v[i]);
        for (8..16) |i| try t.expectEqual(nine, v[i]);
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x74, 0xc9, 0x58, 0xc2 }); // {z}
        _ = m.run(1);
        v = testZmmGet32(&m, 0);
        for (0..8) |i| try t.expectEqual(@as(u32, 0x4040_0000), v[i]);
        for (8..16) |i| try t.expectEqual(@as(u32, 0), v[i]);
    }
    // Memory broadcast: all lanes add the single 3.0f element.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rax = 0x20000;
        std.mem.writeInt(u32, m.at(0x20040)[0..4], 0x4040_0000, .little); // 3.0
        testZmmSet32(&m, 1, @splat(one));
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x74, 0x58, 0x58, 0x40, 0x10 }); // vaddps zmm0,zmm1,[rax+64]{1to16}
        _ = m.run(1);
        const v = testZmmGet32(&m, 0);
        for (0..16) |i| try t.expectEqual(@as(u32, 0x4080_0000), v[i]); // 4.0
    }
    // Embedded rounding: 1.0 + 2^-24 is a halfway case for RNE.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        testZmmSet32(&m, 1, @splat(one));
        testZmmSet32(&m, 2, @splat(half_ulp));
        const enc = [_][6]u8{
            .{ 0x62, 0xf1, 0x74, 0x18, 0x58, 0xc2 }, // {rn-sae}
            .{ 0x62, 0xf1, 0x74, 0x38, 0x58, 0xc2 }, // {rd-sae}
            .{ 0x62, 0xf1, 0x74, 0x58, 0x58, 0xc2 }, // {ru-sae}
            .{ 0x62, 0xf1, 0x74, 0x78, 0x58, 0xc2 }, // {rz-sae}
        };
        const want = [_]u32{ one, one, one + 1, one };
        for (enc, 0..) |bytes, i| {
            testZmmSet32(&m, 0, @splat(0));
            m.regs.mxcsr = 0x1f80;
            m.code(0x1000, &bytes);
            _ = m.run(1);
            const v = testZmmGet32(&m, 0);
            for (0..16) |j| try t.expectEqual(want[i], v[j]);
            try t.expectEqual(@as(u32, 0x1f80), m.regs.mxcsr);
        }
        // Without SAE the same add reports PE.
        testZmmSet32(&m, 0, @splat(0));
        m.regs.mxcsr = 0x1f80;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x74, 0x48, 0x58, 0xc2 });
        _ = m.run(1);
        try t.expect(m.regs.mxcsr & 0x20 != 0);
        try t.expectEqual(@as(u32, 0), m.regs.mxcsr & 0x11); // no IE/UE
    }
    // 256-bit masked VADDPD with qword lanes.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        const v1: [8]u64 = @splat(0x3ff0_0000_0000_0000); // 1.0
        const v2: [8]u64 = @splat(0x4000_0000_0000_0000); // 2.0
        testZmmSet(&m, 0, @splat(0x7ff0_0000_0000_0000));
        testZmmSet(&m, 1, v1);
        testZmmSet(&m, 2, v2);
        m.regs.k[1] = 0x03;
        // vaddpd ymm0{k1}, ymm1, ymm2
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0xf5, 0x29, 0x58, 0xc2 });
        _ = m.run(1);
        const out = testZmmGet(&m, 0);
        try t.expectEqual(@as(u64, 0x4008_0000_0000_0000), out[0]); // 3.0
        try t.expectEqual(@as(u64, 0x4008_0000_0000_0000), out[1]);
        try t.expectEqual(@as(u64, 0x7ff0_0000_0000_0000), out[2]);
        try t.expectEqual(@as(u64, 0x7ff0_0000_0000_0000), out[3]);
        try t.expectEqual(@as(u64, 0), out[4]);
    }
}

test "x86_64: EVEX packed integer arithmetic and mask compares" {
    // Masked dword add (zero) and qword add (merge).
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var a: [16]u32 = undefined;
        var b: [16]u32 = undefined;
        for (0..16) |i| {
            a[i] = @intCast(0x1000_0000 + i);
            b[i] = @intCast(0x2000_0000 + i);
        }
        testZmmSet32(&m, 0, @splat(0xdead_beef));
        testZmmSet32(&m, 1, a);
        testZmmSet32(&m, 2, b);
        m.regs.k[1] = 0x00ff;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x75, 0xc9, 0xfe, 0xc2 }); // vpaddd zmm0{k1}{z}, zmm1, zmm2
        _ = m.run(1);
        const v = testZmmGet32(&m, 0);
        for (0..8) |i| try t.expectEqual(a[i] +% b[i], v[i]);
        for (8..16) |i| try t.expectEqual(@as(u32, 0), v[i]);

        m.regs.k[1] = 0x03;
        testZmmSet(&m, 0, @splat(0x9999_9999_9999_9999));
        testZmmSet(&m, 1, .{ 10, 20, 30, 40, 0, 0, 0, 0 });
        testZmmSet(&m, 2, .{ 1, 2, 3, 4, 0, 0, 0, 0 });
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0xf5, 0x49, 0xd4, 0xc2 }); // vpaddq zmm0{k1}, zmm1, zmm2
        _ = m.run(1);
        const q = testZmmGet(&m, 0);
        try t.expectEqual(@as(u64, 11), q[0]);
        try t.expectEqual(@as(u64, 22), q[1]);
        for (2..8) |i| try t.expectEqual(@as(u64, 0x9999_9999_9999_9999), q[i]);
    }
    // Wrap-around, multiply and signed/unsigned min/max.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        testZmmSet32(&m, 0, @splat(0));
        testZmmSet32(&m, 1, @splat(0xffff_ffff));
        testZmmSet32(&m, 2, @splat(3));
        m.regs.k[1] = 0xffff;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x75, 0xc9, 0xfa, 0xc2 }); // vpsubd zmm0{k1}{z}, zmm1, zmm2
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0xffff_fffc), testZmmGet32(&m, 0)[0]);
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x75, 0x48, 0xfa, 0xc2 }); // vpsubd unmasked
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0xffff_fffc), testZmmGet32(&m, 0)[15]);

        testZmmSet32(&m, 1, @splat(0x0001_0001));
        testZmmSet32(&m, 2, @splat(3));
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x75, 0x48, 0x40, 0xc2 }); // vpmulld
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0x0003_0003), testZmmGet32(&m, 0)[0]);

        testZmmSet(&m, 1, @splat(@bitCast(@as(i64, -5))));
        testZmmSet(&m, 2, @splat(3));
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0xf5, 0x48, 0x39, 0xc2 }); // vpminsq
        _ = m.run(1);
        try t.expectEqual(@as(u64, @bitCast(@as(i64, -5))), testZmmGet(&m, 0)[0]);
        testZmmSet(&m, 1, @splat(0xffff_ffff));
        testZmmSet(&m, 2, @splat(1));
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x75, 0x48, 0x3b, 0xc2 }); // vpminud
        _ = m.run(1);
        try t.expectEqual(@as(u32, 1), testZmmGet32(&m, 0)[0]);
        testZmmSet32(&m, 1, @splat(0xffff_fffb));
        testZmmSet32(&m, 2, @splat(3));
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x75, 0x48, 0x3f, 0xc2 }); // vpmaxud
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0xffff_fffb), testZmmGet32(&m, 0)[0]);
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0xf5, 0x48, 0x40, 0xc2 }); // vpmullq
        testZmmSet(&m, 1, @splat(0x0000_0001_0000_0001));
        testZmmSet(&m, 2, @splat(3));
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x0000_0003_0000_0003), testZmmGet(&m, 0)[0]);
    }
    // Logical ops and integer broadcast.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rax = 0x20000;
        std.mem.writeInt(u32, m.at(0x20010)[0..4], 0x0f0f_0f0f, .little); // disp8 1 * 4? no, use +16 with N=4 -> disp8 4
        testZmmSet32(&m, 1, @splat(0xf0f0_f0f0));
        // vpord zmm0,zmm1,[rax+16]{1to16}
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x75, 0x58, 0xeb, 0x40, 0x04 });
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0xffff_ffff), testZmmGet32(&m, 0)[0]);
        testZmmSet32(&m, 1, @splat(0xffff_ffff));
        testZmmSet32(&m, 2, @splat(0x0000_ffff));
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x75, 0x48, 0xdb, 0xc2 }); // vpandd
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0x0000_ffff), testZmmGet32(&m, 0)[0]);
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x75, 0x48, 0xef, 0xc2 }); // vpxord
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0xffff_0000), testZmmGet32(&m, 0)[0]);
    }
    // Mask-destination compares: zeroing mask, upper bits zero, 128-bit VL.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var a: [16]u32 = undefined;
        var b: [16]u32 = undefined;
        for (0..16) |i| {
            a[i] = @intCast(i);
            b[i] = @intCast(i);
        }
        b[2] = 99;
        testZmmSet32(&m, 1, a);
        testZmmSet32(&m, 2, b);
        m.regs.k[1] = 0xffff_ffff_ffff_ffff;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x75, 0x48, 0x76, 0xca }); // vpcmpeqd k1
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xfffb), m.regs.k[1]);
        m.regs.k[1] = 0xffff_ffff_ffff_ffff;
        m.regs.k[2] = 0x5555;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x75, 0x4a, 0x76, 0xca }); // k1{k2}
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0x5551), m.regs.k[1]);
        m.regs.k[1] = 0xffff_ffff_ffff_ffff;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x75, 0x08, 0x76, 0xca }); // 128-bit
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xb), m.regs.k[1]);
        // Signed compare: -1 > 1 is false for the first lane; 5 > 1 true.
        testZmmSet32(&m, 1, @splat(0xffff_ffff));
        testZmmSet32(&m, 2, @splat(1));
        m.regs.k[1] = 0;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x75, 0x48, 0x66, 0xca }); // vpcmpgtd
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0), m.regs.k[1]);
        testZmmSet(&m, 1, @splat(5));
        testZmmSet(&m, 2, @splat(1));
        m.regs.k[1] = 0;
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0xf5, 0x48, 0x37, 0xca }); // vpcmpgtq
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xff), m.regs.k[1]);
    }
}

test "x86_64: EVEX Stage 1 corpus decodes and invalid forms trap" {
    // One encoding per implemented instruction/width. Memory operands are
    // mapped so the decoder and a single execution both succeed.
    const valid = [_][]const u8{
        // moves
        &.{ 0x62, 0xf1, 0x7e, 0xc9, 0x6f, 0x08 }, // vmovdqu32 zmm1{k1}{z},[rax]
        &.{ 0x62, 0xf1, 0x7e, 0x49, 0x7f, 0x08 }, // vmovdqu32 [rax]{k1},zmm1
        &.{ 0x62, 0xf1, 0xfe, 0x49, 0x6f, 0xca }, // vmovdqu64 zmm1{k1},zmm2
        &.{ 0x62, 0xf1, 0x7f, 0xc9, 0x6f, 0x08 }, // vmovdqu8 zmm1{k1}{z},[rax]
        &.{ 0x62, 0xf1, 0xff, 0x4a, 0x7f, 0x08 }, // vmovdqu16 [rax]{k2},zmm1
        &.{ 0x62, 0xf1, 0x7d, 0x49, 0x6f, 0x08 }, // vmovdqa32 zmm1{k1},[rax]
        &.{ 0x62, 0xf1, 0x7c, 0x49, 0x29, 0x08 }, // vmovaps [rax]{k1},zmm1
        &.{ 0x62, 0xf1, 0xfd, 0xc9, 0x28, 0x08 }, // vmovapd zmm1{k1}{z},[rax]
        &.{ 0x62, 0xf1, 0x7c, 0x49, 0x11, 0x08 }, // vmovups [rax]{k1},zmm1
        &.{ 0x62, 0xf1, 0xfd, 0x49, 0x10, 0x08 }, // vmovupd zmm1{k1},[rax]
        // FP
        &.{ 0x62, 0xf1, 0x74, 0x49, 0x58, 0xc2 }, // vaddps
        &.{ 0x62, 0xf1, 0xf5, 0x49, 0x58, 0xc2 }, // vaddpd
        &.{ 0x62, 0xf1, 0x74, 0xc9, 0x5c, 0xc2 }, // vsubps
        &.{ 0x62, 0xf1, 0xf5, 0xc9, 0x5c, 0xc2 }, // vsubpd
        &.{ 0x62, 0xf1, 0x74, 0x49, 0x59, 0xc2 }, // vmulps
        &.{ 0x62, 0xf1, 0xf5, 0x49, 0x59, 0xc2 }, // vmulpd
        &.{ 0x62, 0xf1, 0x74, 0x49, 0x5e, 0xc2 }, // vdivps
        &.{ 0x62, 0xf1, 0xf5, 0x49, 0x5e, 0xc2 }, // vdivpd
        &.{ 0x62, 0xf1, 0x74, 0x49, 0x5d, 0xc2 }, // vminps
        &.{ 0x62, 0xf1, 0xf5, 0x49, 0x5d, 0xc2 }, // vminpd
        &.{ 0x62, 0xf1, 0x74, 0x49, 0x5f, 0xc2 }, // vmaxps
        &.{ 0x62, 0xf1, 0xf5, 0x49, 0x5f, 0xc2 }, // vmaxpd
        &.{ 0x62, 0xf1, 0x74, 0x49, 0x54, 0xc2 }, // vandps
        &.{ 0x62, 0xf1, 0xf5, 0x49, 0x54, 0xc2 }, // vandpd
        &.{ 0x62, 0xf1, 0x74, 0x49, 0x55, 0xc2 }, // vandnps
        &.{ 0x62, 0xf1, 0xf5, 0x49, 0x55, 0xc2 }, // vandnpd
        &.{ 0x62, 0xf1, 0x74, 0x49, 0x56, 0xc2 }, // vorps
        &.{ 0x62, 0xf1, 0xf5, 0x49, 0x56, 0xc2 }, // vorpd
        &.{ 0x62, 0xf1, 0x74, 0x49, 0x57, 0xc2 }, // vxorps
        &.{ 0x62, 0xf1, 0xf5, 0x49, 0x57, 0xc2 }, // vxorpd
        // rounding forms
        &.{ 0x62, 0xf1, 0x74, 0x18, 0x58, 0xc2 }, // {rn-sae}
        &.{ 0x62, 0xf1, 0x74, 0x38, 0x58, 0xc2 }, // {rd-sae}
        &.{ 0x62, 0xf1, 0x74, 0x58, 0x58, 0xc2 }, // {ru-sae}
        &.{ 0x62, 0xf1, 0x74, 0x78, 0x58, 0xc2 }, // {rz-sae}
        // integers
        &.{ 0x62, 0xf1, 0x75, 0x49, 0xfe, 0xc2 }, // vpaddd
        &.{ 0x62, 0xf1, 0xf5, 0x49, 0xd4, 0xc2 }, // vpaddq
        &.{ 0x62, 0xf1, 0x75, 0x49, 0xfa, 0xc2 }, // vpsubd
        &.{ 0x62, 0xf1, 0xf5, 0x49, 0xfb, 0xc2 }, // vpsubq
        &.{ 0x62, 0xf1, 0x75, 0x49, 0xdb, 0xc2 }, // vpandd
        &.{ 0x62, 0xf1, 0xf5, 0x49, 0xdb, 0xc2 }, // vpandq
        &.{ 0x62, 0xf1, 0x75, 0x49, 0xeb, 0xc2 }, // vpord
        &.{ 0x62, 0xf1, 0xf5, 0x49, 0xeb, 0xc2 }, // vporq
        &.{ 0x62, 0xf1, 0x75, 0x49, 0xef, 0xc2 }, // vpxord
        &.{ 0x62, 0xf1, 0xf5, 0x49, 0xef, 0xc2 }, // vpxorq
        &.{ 0x62, 0xf2, 0x75, 0x49, 0x40, 0xc2 }, // vpmulld
        &.{ 0x62, 0xf2, 0xf5, 0x49, 0x40, 0xc2 }, // vpmullq
        &.{ 0x62, 0xf2, 0x75, 0x49, 0x39, 0xc2 }, // vpminsd
        &.{ 0x62, 0xf2, 0xf5, 0x49, 0x39, 0xc2 }, // vpminsq
        &.{ 0x62, 0xf2, 0x75, 0x49, 0x3b, 0xc2 }, // vpminud
        &.{ 0x62, 0xf2, 0xf5, 0x49, 0x3b, 0xc2 }, // vpminuq
        &.{ 0x62, 0xf2, 0x75, 0x49, 0x3d, 0xc2 }, // vpmaxsd
        &.{ 0x62, 0xf2, 0xf5, 0x49, 0x3d, 0xc2 }, // vpmaxsq
        &.{ 0x62, 0xf2, 0x75, 0x49, 0x3f, 0xc2 }, // vpmaxud
        &.{ 0x62, 0xf2, 0xf5, 0x49, 0x3f, 0xc2 }, // vpmaxuq
        // compares
        &.{ 0x62, 0xf1, 0x75, 0x48, 0x76, 0xca }, // vpcmpeqd
        &.{ 0x62, 0xf2, 0xf5, 0x48, 0x29, 0xca }, // vpcmpeqq
        &.{ 0x62, 0xf1, 0x75, 0x48, 0x66, 0xca }, // vpcmpgtd
        &.{ 0x62, 0xf2, 0xf5, 0x48, 0x37, 0xca }, // vpcmpgtq
        // opmask
        &.{ 0xc5, 0xf9, 0x90, 0xd1 }, // kmovb k,k
        &.{ 0xc5, 0xf8, 0x90, 0xd1 }, // kmovw k,k
        &.{ 0xc4, 0xe1, 0xf9, 0x90, 0xd1 }, // kmovd k,k
        &.{ 0xc4, 0xe1, 0xf8, 0x90, 0xd1 }, // kmovq k,k
        &.{ 0xc5, 0xf9, 0x92, 0xd0 }, // kmovb r,k
        &.{ 0xc5, 0xfb, 0x92, 0xd0 }, // kmovd r,k
        &.{ 0xc4, 0xe1, 0xfb, 0x92, 0xd0 }, // kmovq r,k
        &.{ 0xc5, 0xed, 0x41, 0xd9 }, // kandb
        &.{ 0xc5, 0xec, 0x41, 0xd9 }, // kandw
        &.{ 0xc5, 0xed, 0x42, 0xd9 }, // kandnb
        &.{ 0xc5, 0xed, 0x45, 0xd9 }, // korb
        &.{ 0xc5, 0xed, 0x47, 0xd9 }, // kxorb
        &.{ 0xc5, 0xed, 0x46, 0xd9 }, // kxnorb
        &.{ 0xc5, 0xf9, 0x44, 0xd1 }, // knotb
        &.{ 0xc5, 0xf9, 0x99, 0xd1 }, // ktestb
        &.{ 0xc4, 0xe3, 0x79, 0x32, 0xd1, 0x03 }, // kshiftlb
        &.{ 0xc4, 0xe3, 0xf9, 0x31, 0xd1, 0x03 }, // kshiftrq
        &.{ 0xc5, 0xed, 0x4b, 0xd9 }, // kunpckbw
        &.{ 0xc5, 0xec, 0x4b, 0xd9 }, // kunpckwd
        &.{ 0xc4, 0xe1, 0xec, 0x4b, 0xd9 }, // kunpckdq
    };
    for (valid) |bytes| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rax = 0x20000;
        m.regs.rcx = 0x20000;
        m.code(0x1000, bytes);
        try t.expect(m.run(1) != EV_ILLEGAL);
    }
    const invalid = [_][]const u8{
        &.{ 0x62, 0xf1, 0x74, 0xc8, 0x58, 0xc2 }, // {z} with no mask
        &.{ 0x62, 0xf1, 0x74, 0x68, 0x58, 0xc2 }, // LL=3 without b
        &.{ 0x62, 0xf1, 0x7e, 0x58, 0x6f, 0x08 }, // move with broadcast
        &.{ 0x62, 0xf1, 0x75, 0x58, 0xfe, 0xc2 }, // integer b=1 register
        &.{ 0x62, 0xf1, 0x74, 0x58, 0x5d, 0xc2 }, // minps with static rounding
        &.{ 0x62, 0xf1, 0x75, 0xc8, 0x76, 0xca }, // compare {z}
        &.{ 0x62, 0xf1, 0x76, 0x48, 0x58, 0xc2 }, // bad pp/W for vaddps
        &.{ 0xc5, 0xe9, 0x90, 0xd1 }, // kmovb with vvvv != 0
        &.{ 0xc5, 0xbd, 0x41, 0xd9 }, // kand with vvvv=8
        &.{ 0xc5, 0xe9, 0x99, 0xd1 }, // ktest with vvvv != 0
        &.{ 0xc4, 0xe3, 0x69, 0x32, 0xd9, 0x03 }, // kshiftlb with vvvv != 0
        &.{ 0xc5, 0xf9, 0x91, 0xd1 }, // kmovb store with mod=3
        &.{ 0x62, 0xf1, 0x7e, 0xc9, 0x7f, 0x08 }, // move store {z} to memory
    };
    for (invalid) |bytes| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.code(0x1000, bytes);
        try t.expectEqual(EV_ILLEGAL, m.run(1));
    }
}

test "x86_64: EVEX 128/256-bit integer forms and masked exceptions" {
    // 128-bit masked VPADDD zeroing and 256-bit VPSUBD merge.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var a: [16]u32 = undefined;
        var b: [16]u32 = undefined;
        for (0..16) |i| {
            a[i] = @intCast(0x1000 + i);
            b[i] = @intCast(0x2000 + i);
        }
        testZmmSet32(&m, 1, a);
        testZmmSet32(&m, 2, b);
        m.regs.k[1] = 0xf;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x75, 0xc9, 0xfe, 0xc2 }); // vpaddd xmm0{k1}{z}
        _ = m.run(1);
        var v = testZmmGet32(&m, 0);
        for (0..4) |i| try t.expectEqual(a[i] +% b[i], v[i]);
        for (4..16) |i| try t.expectEqual(@as(u32, 0), v[i]);
        m.regs.k[1] = 0xff;
        testZmmSet32(&m, 0, @splat(0x7777_7777));
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x75, 0x49, 0xfa, 0xc2 }); // vpsubd ymm0{k1}
        _ = m.run(1);
        v = testZmmGet32(&m, 0);
        for (0..8) |i| try t.expectEqual(a[i] -% b[i], v[i]);
        for (8..16) |i| try t.expectEqual(@as(u32, 0x7777_7777), v[i]);
    }
    // Exceptions from masked-off FP lanes are suppressed.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        testZmmSet32(&m, 1, .{ 0x3f80_0000, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 });
        testZmmSet32(&m, 2, .{ 0x3f80_0000, 0x7f80_0000, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 });
        m.regs.k[1] = 1;
        m.regs.mxcsr = 0x1f80;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x74, 0xc9, 0x59, 0xc2 }); // vmulps zmm0{k1}{z}
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0x1f80), m.regs.mxcsr);
        const v = testZmmGet32(&m, 0);
        try t.expectEqual(@as(u32, 0x3f80_0000), v[0]);
        try t.expectEqual(@as(u32, 0), v[1]);
    }
}

test "x86_64: EVEX masked store and broadcast fault suppression" {
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1); // exactly one page
        m.regs.rax = 0x20ff0; // 16 bytes before the end
        for (0..16) |i| m.at(0x20ff0 + i)[0] = 0xcc;
        var vals: [16]u32 = undefined;
        for (0..16) |i| vals[i] = @intCast(0x5000 + i);
        testZmmSet32(&m, 1, vals);
        m.regs.k[1] = 0x000f; // only the in-page dwords
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7e, 0x49, 0x7f, 0x08 }); // [rax]{k1}, zmm1
        _ = m.run(1);
        for (0..4) |i| {
            try t.expectEqual(vals[i], std.mem.readInt(u32, m.at(0x20ff0 + 4 * i)[0..4], .little));
        }
    }
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        // No mapped page at the broadcast address, but every lane is masked.
        m.regs.rax = 0x30000;
        m.regs.k[1] = 0;
        testZmmSet32(&m, 0, @splat(0x1234_5678));
        testZmmSet32(&m, 1, @splat(1));
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x74, 0xc9, 0x58, 0x00 }); // vaddps zmm0{k1}{z}, zmm1, [rax]{1to16}
        _ = m.run(1);
        const v = testZmmGet32(&m, 0);
        for (0..16) |i| try t.expectEqual(@as(u32, 0), v[i]);
    }
}

test "x86_64: EVEX Stage 2 compares and mask tests" {
    // VCMPPS predicate 1 (LT) against a varying lane.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var a: [16]u32 = undefined;
        var b: [16]u32 = undefined;
        for (0..16) |i| {
            a[i] = @intCast(i);
            b[i] = @intCast(i);
        }
        b[0] = 5;
        testZmmSet32(&m, 1, a);
        testZmmSet32(&m, 2, b);
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x74, 0x48, 0xc2, 0xca, 0x01 });
        _ = m.run(1);
        try t.expectEqual(@as(u64, 1), m.regs.k[1]);
    }
    // SAE suppresses compare IE.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        testZmmSet32(&m, 1, .{ 0x7fc0_0000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
        testZmmSet32(&m, 2, @splat(0x3f80_0000));
        m.regs.k[1] = 0;
        m.regs.mxcsr = 0x1f80;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x74, 0x48, 0xc2, 0xca, 0x01 });
        _ = m.run(1);
        try t.expect(m.regs.mxcsr & 1 != 0);
        m.regs.mxcsr = 0x1f80;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x74, 0x58, 0xc2, 0xca, 0x01 }); // {sae}
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0x1f80), m.regs.mxcsr);
    }
    // Integer compares: signed and unsigned predicates at byte/word/dword.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        testZmmSet32(&m, 1, @splat(0xffff_ffff));
        testZmmSet32(&m, 2, @splat(1));
        m.code(0x1000, &[_]u8{ 0x62, 0xf3, 0x75, 0x48, 0x1e, 0xca, 0x06 }); // vpcmpud $6 (GT)
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xffff), m.regs.k[1]);
        m.code(0x1000, &[_]u8{ 0x62, 0xf3, 0x75, 0x48, 0x1f, 0xca, 0x01 }); // vpcmpd $1 (-1 < 1)
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xffff), m.regs.k[1]);
        // vpcmpb $0 (EQ) with bytes 0,1,2... against 1,1,2...
        var a: [64]u8 = undefined;
        var b: [64]u8 = undefined;
        for (0..64) |i| {
            a[i] = @intCast(i);
            b[i] = @intCast(i);
        }
        b[0] = 9;
        testZmmSet(&m, 1, @bitCast(a));
        testZmmSet(&m, 2, @bitCast(b));
        m.regs.k[1] = 0;
        m.code(0x1000, &[_]u8{ 0x62, 0xf3, 0x75, 0x48, 0x3f, 0xca, 0x00 });
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xffff_ffff_ffff_fffe), m.regs.k[1]);
    }
    // VPTESTM/NM and VPMOV*2M.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        testZmmSet32(&m, 1, @splat(0x8000_0001));
        testZmmSet32(&m, 2, @splat(0x0000_0001));
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x75, 0x48, 0x27, 0xca }); // vptestmd
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xffff), m.regs.k[1]);
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x75, 0x48, 0x27, 0xca }); // same operands
        testZmmSet32(&m, 2, @splat(0));
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x76, 0x48, 0x27, 0xca }); // vptestnmd
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xffff), m.regs.k[1]);
        testZmmSet32(&m, 1, @splat(0x8000_0001));
        m.regs.k[1] = 0;
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7e, 0x48, 0x39, 0xc9 }); // vpmovd2m
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xffff), m.regs.k[1]);
    }
}

test "x86_64: EVEX Stage 2 blends and narrowing/widening moves" {
    // Masked blend selects source2 on mask bits, source1 otherwise; z zeroes
    // the source1 lanes.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        testZmmSet32(&m, 0, @splat(0x1111_1111));
        testZmmSet32(&m, 1, @splat(0x1111_1111));
        testZmmSet32(&m, 2, @splat(0x2222_2222));
        m.regs.k[1] = 0x5555;
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x75, 0x49, 0x65, 0xc2 }); // vblendmps
        _ = m.run(1);
        var v = testZmmGet32(&m, 0);
        for (0..16) |i| try t.expectEqual(if (i & 1 == 0) @as(u32, 0x2222_2222) else 0x1111_1111, v[i]);
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x75, 0xc9, 0x65, 0xc2 }); // {z}
        _ = m.run(1);
        v = testZmmGet32(&m, 0);
        for (0..16) |i| try t.expectEqual(if (i & 1 == 0) @as(u32, 0x2222_2222) else 0, v[i]);
        // aaa=0 blends all from source2.
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x75, 0x48, 0x65, 0xc2 });
        _ = m.run(1);
        v = testZmmGet32(&m, 0);
        for (0..16) |i| try t.expectEqual(@as(u32, 0x2222_2222), v[i]);
    }
    // Byte blend.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        const ones: [64]u8 = @splat(0x11);
        const twos: [64]u8 = @splat(0x22);
        testZmmSet(&m, 1, @bitCast(ones));
        testZmmSet(&m, 2, @bitCast(twos));
        m.regs.k[2] = 0xff00_ff00_ff00_ff00;
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x75, 0x4a, 0x66, 0xc2 }); // vpblendmb
        _ = m.run(1);
        const bytes: [64]u8 = @bitCast(testZmmGet(&m, 0));
        for (0..64) |i| try t.expectEqual(if ((m.regs.k[2] >> @intCast(i)) & 1 != 0) @as(u8, 0x22) else 0x11, bytes[i]);
    }
    // Narrowing VPMOVQD and VPMOVQB (register and masked memory dest).
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        testZmmSet(&m, 1, .{ 1, 2, 3, 4, 5, 6, 7, 8 });
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7e, 0x48, 0x35, 0xca }); // vpmovqd zmm1->ymm2
        _ = m.run(1);
        const d = testZmmGet32(&m, 2);
        for (0..8) |i| try t.expectEqual(@as(u32, @intCast(i + 1)), d[i]);
        for (8..16) |i| try t.expectEqual(@as(u32, 0), d[i]);

        m.mapData(0x20000, 1);
        for (0..64) |i| m.at(0x20000 + i)[0] = 0xcc;
        m.regs.rax = 0x20000;
        m.regs.k[1] = 0x0055;
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7e, 0x49, 0x32, 0x08 }); // vpmovqb zmm1,(%rax){k1}
        _ = m.run(1);
        try t.expectEqual(@as(u8, 1), m.at(0x20000)[0]);
        try t.expectEqual(@as(u8, 0xcc), m.at(0x20000 + 1)[0]);
        try t.expectEqual(@as(u8, 3), m.at(0x20000 + 2)[0]);
        try t.expectEqual(@as(u8, 0xcc), m.at(0x20000 + 8)[0]);
    }
    // Widening signed/unsigned and mask, plus VPMOVM2.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var src: [32]u8 = undefined;
        for (0..32) |i| src[i] = @intCast(0x80 + i);
        testZmmSet(&m, 1, @bitCast(src ++ [_]u8{0} ** 32));
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7d, 0x48, 0x20, 0xd1 }); // vpmovsxbw ymm1->zmm2
        _ = m.run(1);
        var w: [32]u16 = @bitCast(testZmmGet(&m, 2));
        try t.expectEqual(@as(u16, 0xff80), w[0]);
        try t.expectEqual(@as(u16, 0xff9f), w[31]);
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7d, 0x48, 0x30, 0xd1 }); // vpmovzxbw
        _ = m.run(1);
        w = @bitCast(testZmmGet(&m, 2));
        try t.expectEqual(@as(u16, 0x0080), w[0]);
        m.regs.k[1] = 0x0003;
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7d, 0xc9, 0x20, 0xd1 }); // masked {z}
        _ = m.run(1);
        w = @bitCast(testZmmGet(&m, 2));
        try t.expectEqual(@as(u16, 0xff80), w[0]);
        try t.expectEqual(@as(u16, 0xff81), w[1]);
        for (2..32) |i| try t.expectEqual(@as(u16, 0), w[i]);

        m.regs.k[1] = 0x0005;
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7e, 0x48, 0x38, 0xd1 }); // vpmovm2d k1->zmm2
        _ = m.run(1);
        const dv = testZmmGet32(&m, 2);
        try t.expectEqual(@as(u32, 0xffff_ffff), dv[0]);
        try t.expectEqual(@as(u32, 0), dv[1]);
        try t.expectEqual(@as(u32, 0xffff_ffff), dv[2]);
    }
}

test "x86_64: EVEX Stage 2 shifts, rotates, ternlog and misc" {
    // Immediate/reg/variable shifts and rotates.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var a: [16]u32 = undefined;
        for (0..16) |i| a[i] = @intCast(0x8000_0000 + i);
        testZmmSet32(&m, 1, a);
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x6d, 0x48, 0x72, 0xf1, 0x05 }); // vpslld $5
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0), testZmmGet32(&m, 2)[0]);
        testZmmSet(&m, 1, .{ 0x8000_0000_0000_0000, 0, 0, 0, 0, 0, 0, 0 });
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0xed, 0x48, 0x73, 0xe1, 0x03 }); // vpsraq $3
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xf000_0000_0000_0000), testZmmGet(&m, 2)[0]);
        testZmmSet(&m, 1, .{ 1, 0, 0, 0, 0, 0, 0, 0 });
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0xed, 0x48, 0x72, 0xc9, 0x03 }); // vprolq $3
        _ = m.run(1);
        try t.expectEqual(@as(u64, 8), testZmmGet(&m, 2)[0]);
        // reg-count vpsllw with low 64 bits = 3
        testZmmSet32(&m, 1, @splat(1));
        testZmmSet(&m, 3, .{ 3, 0, 0, 0, 0, 0, 0, 0 });
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x75, 0x48, 0xf1, 0xd9 }); // vpsllw %xmm3,%zmm1,%zmm2
        _ = m.run(1);
        try t.expectEqual(@as(u32, 8), testZmmGet32(&m, 2)[0]);
        // variable left (dword) with lane counts; lane1 count 40 -> 0
        var c: [16]u32 = @splat(1);
        c[1] = 40;
        testZmmSet32(&m, 1, @splat(1));
        testZmmSet32(&m, 2, c);
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x75, 0x48, 0x47, 0xc2 }); // vpsllvd zmm2,zmm1,zmm0
        _ = m.run(1);
        try t.expectEqual(@as(u32, 2), testZmmGet32(&m, 0)[0]);
        try t.expectEqual(@as(u32, 0), testZmmGet32(&m, 0)[1]);
        // vpsravw with -8 >> 1
        testZmmSet(&m, 1, @splat(0xfff8_fff8_fff8_fff8));
        testZmmSet(&m, 2, @splat(0x0001_0001_0001_0001));
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0xf5, 0x48, 0x11, 0xc2 }); // vpsravw
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0xfffc_fffc), testZmmGet32(&m, 0)[0]);
    }
    // VPTERNLOG (imm 0x96 xor), VPABS, saturating add and madd.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        testZmmSet32(&m, 1, @splat(0xffff_ffff));
        testZmmSet32(&m, 2, @splat(0x0000_ffff));
        testZmmSet32(&m, 0, @splat(0x00ff_00ff));
        m.code(0x1000, &[_]u8{ 0x62, 0xf3, 0x75, 0x48, 0x25, 0xc2, 0x96 }); // vpternlogd 0x96
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0xff00_00ff), testZmmGet32(&m, 0)[0]);
        testZmmSet(&m, 1, @splat(0x80ff_7f01_0000_ffff));
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7d, 0x48, 0x1c, 0xd1 }); // vpabsb
        _ = m.run(1);
        const ab: [64]u8 = @bitCast(testZmmGet(&m, 2));
        try t.expectEqual(@as(u8, 1), ab[0]);
        try t.expectEqual(@as(u8, 1), ab[1]);
        try t.expectEqual(@as(u8, 0x7f), ab[5]);
        try t.expectEqual(@as(u8, 0x80), ab[7]);
        testZmmSet(&m, 1, @splat(0x7fff_7fff_7fff_7fff));
        testZmmSet(&m, 2, @splat(0x0001_0001_0001_0001));
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x75, 0x48, 0xed, 0xc2 }); // vpaddsw
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0x7fff_7fff), testZmmGet32(&m, 0)[0]);
        testZmmSet32(&m, 1, @splat(0xffff_ffff));
        testZmmSet32(&m, 2, @splat(0x7f7f_7f7f));
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x75, 0x48, 0x04, 0xc2 }); // vpmaddubsw
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0x7fff_7fff), testZmmGet32(&m, 0)[0]);
    }
    // VSQRTPS with SAE leaves MXCSR unchanged and rounds per RC.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        testZmmSet32(&m, 1, @splat(0x4080_0000)); // 4.0
        m.regs.mxcsr = 0x1f80;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7c, 0x18, 0x51, 0xc1 }); // vsqrtps {rn-sae}
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0x4000_0000), testZmmGet32(&m, 0)[0]);
        try t.expectEqual(@as(u32, 0x1f80), m.regs.mxcsr);
        testZmmSet32(&m, 1, @splat(0x4080_0000));
        m.regs.mxcsr = 0x1f80;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7c, 0x48, 0x51, 0xc1 }); // no SAE
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0x4000_0000), testZmmGet32(&m, 0)[0]);
    }
}

test "x86_64: EVEX Stage 2 corpus decodes and invalid forms trap" {
    const valid = [_][]const u8{
        &.{ 0x62, 0xf1, 0x74, 0x48, 0xc2, 0xca, 0x01 }, // vcmpps
        &.{ 0x62, 0xf1, 0xf5, 0x48, 0xc2, 0xca, 0x01 }, // vcmppd
        &.{ 0x62, 0xf1, 0x74, 0x58, 0xc2, 0x08, 0x01 }, // vcmpps {1to16}
        &.{ 0x62, 0xf1, 0x74, 0x58, 0xc2, 0xca, 0x01 }, // vcmpps {sae}
        &.{ 0x62, 0xf3, 0x75, 0x48, 0x1f, 0xca, 0x01 }, // vpcmpd
        &.{ 0x62, 0xf3, 0xf5, 0x48, 0x1f, 0xca, 0x01 }, // vpcmpq
        &.{ 0x62, 0xf3, 0x75, 0x48, 0x1e, 0xca, 0x01 }, // vpcmpud
        &.{ 0x62, 0xf3, 0xf5, 0x48, 0x1e, 0xca, 0x01 }, // vpcmpuq
        &.{ 0x62, 0xf3, 0x75, 0x48, 0x3f, 0xca, 0x01 }, // vpcmpb
        &.{ 0x62, 0xf3, 0xf5, 0x48, 0x3f, 0xca, 0x01 }, // vpcmpw
        &.{ 0x62, 0xf3, 0x75, 0x48, 0x3e, 0xca, 0x01 }, // vpcmpub
        &.{ 0x62, 0xf3, 0xf5, 0x48, 0x3e, 0xca, 0x01 }, // vpcmpuw
        &.{ 0x62, 0xf2, 0x75, 0x48, 0x27, 0xca }, // vptestmd
        &.{ 0x62, 0xf2, 0xf5, 0x48, 0x27, 0xca }, // vptestmq
        &.{ 0x62, 0xf2, 0x75, 0x48, 0x26, 0xca }, // vptestmb
        &.{ 0x62, 0xf2, 0xf5, 0x48, 0x26, 0xca }, // vptestmw
        &.{ 0x62, 0xf2, 0x76, 0x48, 0x27, 0xca }, // vptestnmd
        &.{ 0x62, 0xf2, 0x76, 0x48, 0x26, 0xca }, // vptestnmb
        &.{ 0x62, 0xf2, 0x75, 0x49, 0x65, 0xc2 }, // vblendmps
        &.{ 0x62, 0xf2, 0xf5, 0x49, 0x65, 0xc2 }, // vblendmpd
        &.{ 0x62, 0xf2, 0x75, 0x49, 0x64, 0xc2 }, // vpblendmd
        &.{ 0x62, 0xf2, 0xf5, 0x49, 0x64, 0xc2 }, // vpblendmq
        &.{ 0x62, 0xf2, 0x75, 0x49, 0x66, 0xc2 }, // vpblendmb
        &.{ 0x62, 0xf2, 0xf5, 0x49, 0x66, 0xc2 }, // vpblendmw
        &.{ 0x62, 0xf2, 0x7e, 0x48, 0x32, 0xca }, // vpmovqb
        &.{ 0x62, 0xf2, 0x7e, 0x48, 0x34, 0xca }, // vpmovqw
        &.{ 0x62, 0xf2, 0x7e, 0x48, 0x35, 0xca }, // vpmovqd
        &.{ 0x62, 0xf2, 0x7e, 0x48, 0x30, 0xca }, // vpmovwb
        &.{ 0x62, 0xf2, 0x7e, 0x48, 0x33, 0xca }, // vpmovdw
        &.{ 0x62, 0xf2, 0x7e, 0x48, 0x31, 0xca }, // vpmovdb
        &.{ 0x62, 0xf2, 0x7e, 0x49, 0x32, 0x08 }, // vpmovqb mem{k1}
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x20, 0xd1 }, // vpmovsxbw
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x21, 0xd1 }, // vpmovsxbd
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x22, 0xd1 }, // vpmovsxbq
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x23, 0xd1 }, // vpmovsxwd
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x24, 0xd1 }, // vpmovsxwq
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x25, 0xd1 }, // vpmovsxdq
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x30, 0xd1 }, // vpmovzxbw
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x31, 0xd1 }, // vpmovzxbd
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x32, 0xd1 }, // vpmovzxbq
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x33, 0xd1 }, // vpmovzxwd
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x34, 0xd1 }, // vpmovzxwq
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x35, 0xd1 }, // vpmovzxdq
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x21, 0x08 }, // vpmovsxbd mem
        &.{ 0x62, 0xf2, 0x7e, 0x08, 0x28, 0xd1 }, // vpmovm2b
        &.{ 0x62, 0xf2, 0xfe, 0x28, 0x28, 0xd1 }, // vpmovm2w
        &.{ 0x62, 0xf2, 0x7e, 0x48, 0x38, 0xd1 }, // vpmovm2d
        &.{ 0x62, 0xf2, 0xfe, 0x48, 0x38, 0xd1 }, // vpmovm2q
        &.{ 0x62, 0xf2, 0x7e, 0x08, 0x29, 0xd1 }, // vpmovb2m
        &.{ 0x62, 0xf2, 0xfe, 0x28, 0x29, 0xd1 }, // vpmovw2m
        &.{ 0x62, 0xf2, 0x7e, 0x48, 0x39, 0xd1 }, // vpmovd2m
        &.{ 0x62, 0xf2, 0xfe, 0x48, 0x39, 0xd1 }, // vpmovq2m
        &.{ 0x62, 0xf1, 0x6d, 0x48, 0x71, 0xf1, 0x03 }, // vpsllw imm
        &.{ 0x62, 0xf1, 0xed, 0x48, 0x73, 0xd1, 0x03 }, // vpsrlq imm
        &.{ 0x62, 0xf1, 0xed, 0x48, 0x73, 0xe1, 0x03 }, // vpsraq imm
        &.{ 0x62, 0xf1, 0xed, 0x48, 0x72, 0xc9, 0x03 }, // vprolq imm
        &.{ 0x62, 0xf1, 0x6d, 0x48, 0x72, 0xc1, 0x03 }, // vprord imm
        &.{ 0x62, 0xf1, 0x75, 0x48, 0xf1, 0xda }, // vpsllw reg-count
        &.{ 0x62, 0xf1, 0xf5, 0x48, 0xd3, 0xda }, // vpsrlq reg-count
        &.{ 0x62, 0xf1, 0xf5, 0x48, 0xe2, 0xd3 }, // vpsraq reg-count
        &.{ 0x62, 0xf2, 0xf5, 0x48, 0x12, 0xc2 }, // vpsllvw
        &.{ 0x62, 0xf2, 0x75, 0x48, 0x47, 0xc2 }, // vpsllvd
        &.{ 0x62, 0xf2, 0xf5, 0x48, 0x47, 0xc2 }, // vpsllvq
        &.{ 0x62, 0xf2, 0xf5, 0x48, 0x10, 0xc2 }, // vpsrlvw
        &.{ 0x62, 0xf2, 0x75, 0x48, 0x45, 0xc2 }, // vpsrlvd
        &.{ 0x62, 0xf2, 0xf5, 0x48, 0x11, 0xc2 }, // vpsravw
        &.{ 0x62, 0xf2, 0x75, 0x48, 0x46, 0xc2 }, // vpsravd
        &.{ 0x62, 0xf2, 0x75, 0x48, 0x15, 0xc2 }, // vprolvd
        &.{ 0x62, 0xf2, 0xf5, 0x48, 0x14, 0xc2 }, // vprorvq
        &.{ 0x62, 0xf3, 0x75, 0x48, 0x25, 0xc2, 0x96 }, // vpternlogd
        &.{ 0x62, 0xf3, 0xf5, 0x48, 0x25, 0xc2, 0x96 }, // vpternlogq
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x1c, 0xd1 }, // vpabsb
        &.{ 0x62, 0xf2, 0xfd, 0x48, 0x1f, 0xd1 }, // vpabsq
        &.{ 0x62, 0xf1, 0x75, 0x48, 0xec, 0xc2 }, // vpaddsb
        &.{ 0x62, 0xf1, 0x75, 0x48, 0xdd, 0xc2 }, // vpaddusw
        &.{ 0x62, 0xf1, 0x75, 0x48, 0xe8, 0xc2 }, // vpsubsb
        &.{ 0x62, 0xf1, 0x75, 0x48, 0xd9, 0xc2 }, // vpsubusw
        &.{ 0x62, 0xf1, 0x75, 0x48, 0xf5, 0xc2 }, // vpmaddwd
        &.{ 0x62, 0xf2, 0x75, 0x48, 0x04, 0xc2 }, // vpmaddubsw
        &.{ 0x62, 0xf1, 0x7c, 0x48, 0x51, 0xc1 }, // vsqrtps
        &.{ 0x62, 0xf1, 0xfd, 0x48, 0x51, 0xc1 }, // vsqrtpd
        &.{ 0x62, 0xf1, 0x7c, 0x18, 0x51, 0xc1 }, // vsqrtps {rn-sae}
        &.{ 0x62, 0xf1, 0x7c, 0x58, 0x51, 0x00 }, // vsqrtps {1to16}
    };
    for (valid) |bytes| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rax = 0x20000;
        m.regs.rcx = 0x20000;
        m.code(0x1000, bytes);
        try t.expect(m.run(1) != EV_ILLEGAL);
    }
    const invalid = [_][]const u8{
        &.{ 0x62, 0xf1, 0x74, 0xc8, 0xc2, 0xca, 0x01 }, // compare {z}
        &.{ 0x62, 0xf3, 0x75, 0xc8, 0x1f, 0xca, 0x01 }, // vpcmpd {z}
        &.{ 0x62, 0xf2, 0x6d, 0x48, 0x20, 0xd1 }, // vpmovsxbw vvvv != 0
        &.{ 0x62, 0xf2, 0x6e, 0x48, 0x39, 0xc9 }, // vpmovd2m vvvv != 0
        &.{ 0x62, 0xf2, 0x7e, 0x49, 0x38, 0xd1 }, // vpmovm2d with a mask
        &.{ 0x62, 0xf2, 0x7e, 0xc8, 0x35, 0x08 }, // vpmovqd {z} to memory
        &.{ 0x62, 0xf2, 0x75, 0x58, 0x65, 0xc2 }, // blend b=1 register
        &.{ 0x62, 0xf2, 0x7d, 0x58, 0x1e, 0xd1 }, // vpabsd b=1 register
        &.{ 0x62, 0xf3, 0x75, 0x58, 0x3f, 0x08, 0x01 }, // vpcmpb broadcast
        &.{ 0x62, 0xf1, 0x6d, 0x48, 0x73, 0xe1, 0x03 }, // vpsraq imm with W0
    };
    for (invalid) |bytes| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rax = 0x20000;
        m.code(0x1000, bytes);
        try t.expectEqual(EV_ILLEGAL, m.run(1));
    }
}

test "x86_64: EVEX conversion family" {
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var v: [16]u32 = @splat(1);
        v[1] = 0xffff_ffff; // -1
        v[2] = 0x7fff_ffff;
        v[3] = 0x8000_0000;
        testZmmSet32(&m, 1, v);
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7c, 0x48, 0x5b, 0xd1 }); // vcvtdq2ps
        _ = m.run(1);
        var o = testZmmGet32(&m, 2);
        try t.expectEqual(@as(u32, 0x3f80_0000), o[0]);
        try t.expectEqual(@as(u32, 0xbf80_0000), o[1]);
        try t.expectEqual(@as(u32, 0x4f00_0000), o[2]);
        try t.expectEqual(@as(u32, 0xcf00_0000), o[3]);

        var f: [16]u32 = @splat(0x3fc0_0000); // 1.5
        f[1] = 0x4020_0000; // 2.5
        f[2] = 0xc020_0000; // -2.5
        f[3] = 0x7fc0_0000; // qNaN
        testZmmSet32(&m, 1, f);
        m.regs.mxcsr = 0x1f80;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7d, 0x48, 0x5b, 0xd1 }); // vcvtps2dq (RNE)
        _ = m.run(1);
        o = testZmmGet32(&m, 2);
        try t.expectEqual(@as(u32, 2), o[0]);
        try t.expectEqual(@as(u32, 2), o[1]);
        try t.expectEqual(@as(u32, 0xffff_fffe), o[2]);
        try t.expectEqual(@as(u32, 0x8000_0000), o[3]);
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7e, 0x48, 0x5b, 0xd1 }); // vcvttps2dq
        _ = m.run(1);
        o = testZmmGet32(&m, 2);
        try t.expectEqual(@as(u32, 1), o[0]);
        try t.expectEqual(@as(u32, 2), o[1]);
        try t.expectEqual(@as(u32, 0xffff_fffe), o[2]);
    }
    // Embedded rounding and SAE.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        testZmmSet32(&m, 1, @splat(0x4020_0000)); // 2.5
        m.regs.mxcsr = 0x1f80;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7d, 0x38, 0x5b, 0xd1 }); // vcvtps2dq {rd-sae}
        _ = m.run(1);
        try t.expectEqual(@as(u32, 2), testZmmGet32(&m, 2)[0]);
        try t.expectEqual(@as(u32, 0x1f80), m.regs.mxcsr);
        // Masked dq2ps zeroing.
        testZmmSet32(&m, 1, @splat(1));
        m.regs.k[2] = 0x5555;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7c, 0xca, 0x5b, 0xd1 });
        _ = m.run(1);
        const v = testZmmGet32(&m, 2);
        for (0..16) |i| try t.expectEqual(if (i & 1 == 0) @as(u32, 0x3f80_0000) else 0, v[i]);
    }
}

test "x86_64: EVEX Stage 3 permutes, shuffles and broadcasts" {
    // VPERMD.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var idx: [16]u32 = undefined;
        var dat: [16]u32 = undefined;
        for (0..16) |i| {
            idx[i] = @intCast(15 - i);
            dat[i] = @intCast(0x1000 + i);
        }
        testZmmSet32(&m, 1, idx);
        testZmmSet32(&m, 2, dat);
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x75, 0x48, 0x36, 0xc2 });
        _ = m.run(1);
        const v = testZmmGet32(&m, 0);
        for (0..16) |i| try t.expectEqual(dat[15 - i], v[i]);
    }
    // VPERMILPS imm and variable; VALIGND.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var dat: [16]u32 = undefined;
        for (0..16) |i| dat[i] = @intCast(i);
        testZmmSet32(&m, 2, dat);
        m.code(0x1000, &[_]u8{ 0x62, 0xf3, 0x7d, 0x48, 0x04, 0xc2, 0x1b }); // vpermilps $0x1b,zmm1,zmm0
        _ = m.run(1);
        var v = testZmmGet32(&m, 0);
        try t.expectEqual(@as(u32, 3), v[0]);
        try t.expectEqual(@as(u32, 2), v[1]);
        try t.expectEqual(@as(u32, 1), v[2]);
        try t.expectEqual(@as(u32, 0), v[3]);
        try t.expectEqual(@as(u32, 7), v[4]);
        // variable form: data in vvvv (zmm1), control in rm (zmm2)
        var ctl: [16]u32 = @splat(1);
        ctl[0] = 2;
        testZmmSet32(&m, 1, dat);
        testZmmSet32(&m, 2, ctl);
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x75, 0x48, 0x0c, 0xc2 }); // vpermilps var zmm2,zmm1,zmm0
        _ = m.run(1);
        v = testZmmGet32(&m, 0);
        try t.expectEqual(@as(u32, 2), v[0]);
        try t.expectEqual(@as(u32, 5), v[4]);
        // valignd $3, src2=zmm2, src1=zmm1
        testZmmSet32(&m, 1, dat);
        testZmmSet32(&m, 2, dat);
        m.code(0x1000, &[_]u8{ 0x62, 0xf3, 0x75, 0x48, 0x03, 0xc2, 0x03 });
        _ = m.run(1);
        // here both sources are identical 0..15, so result is shifted 3: 3..15,0,1,2
        v = testZmmGet32(&m, 0);
        try t.expectEqual(@as(u32, 3), v[0]);
        try t.expectEqual(@as(u32, 15), v[12]);
        try t.expectEqual(@as(u32, 0), v[13]);
    }
    // VINSERTF32X4 / VEXTRACTF32X4.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var a: [16]u32 = undefined;
        var b: [16]u32 = undefined;
        for (0..16) |i| {
            a[i] = @intCast(0x1000 + i);
            b[i] = @intCast(0x2000 + i);
        }
        testZmmSet32(&m, 1, a);
        testZmmSet32(&m, 2, b);
        m.code(0x1000, &[_]u8{ 0x62, 0xf3, 0x75, 0x48, 0x18, 0xc2, 0x02 }); // vinsertf32x4 $2,xmm2,zmm1,zmm0
        _ = m.run(1);
        const v = testZmmGet32(&m, 0);
        for (0..8) |i| try t.expectEqual(a[i], v[i]);
        for (0..4) |i| try t.expectEqual(b[i], v[8 + i]);
        for (0..4) |i| try t.expectEqual(a[12 + i], v[12 + i]);
        m.mapData(0x20000, 1);
        m.regs.rax = 0x20000;
        m.code(0x1000, &[_]u8{ 0x62, 0xf3, 0x7d, 0x48, 0x19, 0x48, 0x01, 0x01 }); // vextractf32x4 $1,zmm1,[rax+16]
        _ = m.run(1);
        for (0..4) |i| try t.expectEqual(a[4 + i], std.mem.readInt(u32, m.at(0x20010 + 4 * i)[0..4], .little));
    }
    // VPERMI2D and VPERMT2D.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var d: [16]u32 = undefined;
        var a: [16]u32 = undefined;
        var b: [16]u32 = undefined;
        for (0..16) |i| {
            d[i] = @intCast(i);
            a[i] = @intCast(200 + i);
            b[i] = @intCast(100 + i);
        }
        // VPERMI2D: indices in dest, table = src1 then src2.
        testZmmSet32(&m, 0, d);
        testZmmSet32(&m, 1, a);
        testZmmSet32(&m, 2, b);
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x75, 0x48, 0x76, 0xc2 }); // vpermi2d zmm2,zmm1,zmm0
        _ = m.run(1);
        var v = testZmmGet32(&m, 0);
        for (0..16) |i| try t.expectEqual(a[i], v[i]);
        // VPERMT2D: indices in src1(vvvv), table = dest then src2.
        for (0..16) |i| {
            d[i] = @intCast(100 + i);
            a[i] = @intCast(i); // indices
        }
        testZmmSet32(&m, 0, d);
        testZmmSet32(&m, 1, a);
        testZmmSet32(&m, 2, b);
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x75, 0x48, 0x7e, 0xc2 }); // vpermt2d
        _ = m.run(1);
        v = testZmmGet32(&m, 0);
        for (0..16) |i| try t.expectEqual(d[i], v[i]);
    }
    // Expand/compress and broadcast mask values.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var src: [16]u32 = undefined;
        for (0..16) |i| src[i] = @intCast(0x100 + i);
        testZmmSet32(&m, 2, src);
        testZmmSet32(&m, 0, @splat(0x900));
        m.regs.k[1] = 0x55;
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7d, 0x49, 0x89, 0xc2 }); // vpexpandd zmm2,zmm0{k1}
        _ = m.run(1);
        var v = testZmmGet32(&m, 0);
        try t.expectEqual(@as(u32, 0x100), v[0]);
        try t.expectEqual(@as(u32, 0x900), v[1]);
        try t.expectEqual(@as(u32, 0x101), v[2]);
        try t.expectEqual(@as(u32, 0x103), v[6]);
        testZmmSet32(&m, 0, @splat(0x900));
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7d, 0x49, 0x8b, 0xd0 }); // vpcompressd zmm2,zmm0{k1}
        _ = m.run(1);
        v = testZmmGet32(&m, 0);
        try t.expectEqual(@as(u32, 0x100), v[0]);
        try t.expectEqual(@as(u32, 0x102), v[1]);
        try t.expectEqual(@as(u32, 0x106), v[3]);
        try t.expectEqual(@as(u32, 0x900), v[4]);
        m.regs.k[2] = 0xabcd;
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0xfe, 0x48, 0x2a, 0xd2 }); // vpbroadcastmb2q k2,zmm2
        _ = m.run(1);
        v = testZmmGet32(&m, 2);
        try t.expectEqual(@as(u32, 0xcd), v[0]);
        try t.expectEqual(@as(u32, 0), v[1]);
        try t.expectEqual(@as(u32, 0xcd), v[2]);
    }
}

test "x86_64: EVEX conversion and Stage 3 corpus / invalid forms" {
    const valid = [_][]const u8{
        &.{ 0x62, 0xf1, 0x7c, 0x48, 0x5b, 0xd1 }, // vcvtdq2ps
        &.{ 0x62, 0xf1, 0xfd, 0x48, 0x5a, 0xd1 }, // vcvtpd2ps
        &.{ 0x62, 0xf1, 0x7c, 0x48, 0x5a, 0xd1 }, // vcvtps2pd
        &.{ 0x62, 0xf1, 0x7d, 0x48, 0x5b, 0xd1 }, // vcvtps2dq
        &.{ 0x62, 0xf1, 0x7e, 0x48, 0x5b, 0xd1 }, // vcvttps2dq
        &.{ 0x62, 0xf1, 0xff, 0x48, 0xe6, 0xd1 }, // vcvtpd2dq
        &.{ 0x62, 0xf1, 0xfd, 0x48, 0xe6, 0xd1 }, // vcvttpd2dq
        &.{ 0x62, 0xf1, 0xfc, 0x48, 0x5b, 0xd1 }, // vcvtqq2ps
        &.{ 0x62, 0xf1, 0xfe, 0x48, 0xe6, 0xd1 }, // vcvtqq2pd
        &.{ 0x62, 0xf1, 0x7d, 0x48, 0x7b, 0xd1 }, // vcvtps2qq
        &.{ 0x62, 0xf1, 0xfd, 0x48, 0x7b, 0xd1 }, // vcvtpd2qq
        &.{ 0x62, 0xf1, 0x7f, 0x48, 0x7a, 0xd1 }, // vcvtudq2ps
        &.{ 0x62, 0xf1, 0x7e, 0x48, 0x7a, 0xd1 }, // vcvtudq2pd
        &.{ 0x62, 0xf1, 0x7c, 0x48, 0x79, 0xd1 }, // vcvtps2udq
        &.{ 0x62, 0xf1, 0xfc, 0x48, 0x79, 0xd1 }, // vcvtpd2udq
        &.{ 0x62, 0xf1, 0x7c, 0xa9, 0x5b, 0xd1 }, // 256 masked dq2ps
        &.{ 0x62, 0xf1, 0x7c, 0x89, 0x5a, 0xd1 }, // 128 masked ps2pd
        &.{ 0x62, 0xf1, 0xfd, 0x29, 0x5a, 0xd1 }, // 256 masked pd2ps
        &.{ 0x62, 0xf2, 0x75, 0x48, 0x36, 0xc2 }, // vpermd
        &.{ 0x62, 0xf2, 0xf5, 0x48, 0x36, 0xc2 }, // vpermq
        &.{ 0x62, 0xf2, 0x75, 0x48, 0x16, 0xc2 }, // vpermps
        &.{ 0x62, 0xf2, 0xf5, 0x48, 0x16, 0xc2 }, // vpermpd
        &.{ 0x62, 0xf2, 0x75, 0x48, 0x75, 0xc2 }, // vpermi2b
        &.{ 0x62, 0xf2, 0xf5, 0x48, 0x75, 0xc2 }, // vpermi2w
        &.{ 0x62, 0xf2, 0x75, 0x48, 0x76, 0xc2 }, // vpermi2d
        &.{ 0x62, 0xf2, 0xf5, 0x48, 0x76, 0xc2 }, // vpermi2q
        &.{ 0x62, 0xf2, 0x75, 0x48, 0x77, 0xc2 }, // vpermi2ps
        &.{ 0x62, 0xf2, 0xf5, 0x48, 0x77, 0xc2 }, // vpermi2pd
        &.{ 0x62, 0xf2, 0x75, 0x48, 0x7d, 0xc2 }, // vpermt2b
        &.{ 0x62, 0xf2, 0xf5, 0x48, 0x7d, 0xc2 }, // vpermt2w
        &.{ 0x62, 0xf2, 0x75, 0x48, 0x7e, 0xc2 }, // vpermt2d
        &.{ 0x62, 0xf2, 0x75, 0x48, 0x7f, 0xc2 }, // vpermt2ps
        &.{ 0x62, 0xf2, 0x75, 0x48, 0x0c, 0xc2 }, // vpermilps var
        &.{ 0x62, 0xf2, 0xf5, 0x48, 0x0d, 0xc2 }, // vpermilpd var
        &.{ 0x62, 0xf3, 0x7d, 0x48, 0x04, 0xc2, 0x1b }, // vpermilps imm
        &.{ 0x62, 0xf3, 0xfd, 0x48, 0x05, 0xc2, 0x05 }, // vpermilpd imm
        &.{ 0x62, 0xf3, 0x75, 0x48, 0x23, 0xc2, 0x1b }, // vshuff32x4
        &.{ 0x62, 0xf3, 0xf5, 0x48, 0x23, 0xc2, 0xe4 }, // vshuff64x2
        &.{ 0x62, 0xf3, 0x75, 0x48, 0x43, 0xc2, 0xe4 }, // vshufi32x4
        &.{ 0x62, 0xf3, 0x75, 0x48, 0x03, 0xc2, 0x03 }, // valignd
        &.{ 0x62, 0xf3, 0xf5, 0x48, 0x03, 0xc2, 0x03 }, // valignq
        &.{ 0x62, 0xf3, 0x75, 0x48, 0x18, 0xc2, 0x02 }, // vinsertf32x4
        &.{ 0x62, 0xf3, 0xf5, 0x48, 0x18, 0xc2, 0x01 }, // vinsertf64x2
        &.{ 0x62, 0xf3, 0x75, 0x48, 0x38, 0xc2, 0x02 }, // vinserti32x4
        &.{ 0x62, 0xf3, 0xf5, 0x48, 0x38, 0xc2, 0x01 }, // vinserti64x2
        &.{ 0x62, 0xf3, 0x7d, 0x48, 0x19, 0xc2, 0x02 }, // vextractf32x4 reg
        &.{ 0x62, 0xf3, 0xfd, 0x48, 0x19, 0xc2, 0x01 }, // vextractf64x2 reg
        &.{ 0x62, 0xf3, 0x7d, 0x48, 0x39, 0xc2, 0x02 }, // vextracti32x4 reg
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x88, 0x08 }, // vexpandps
        &.{ 0x62, 0xf2, 0xfd, 0x48, 0x88, 0x08 }, // vexpandpd
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x89, 0x08 }, // vpexpandd
        &.{ 0x62, 0xf2, 0xfd, 0x48, 0x89, 0x08 }, // vpexpandq
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x8a, 0x08 }, // vcompressps
        &.{ 0x62, 0xf2, 0xfd, 0x48, 0x8a, 0x08 }, // vcompresspd
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x8b, 0x08 }, // vpcompressd
        &.{ 0x62, 0xf2, 0xfd, 0x48, 0x8b, 0x08 }, // vpcompressq
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x7a, 0xc0 }, // vpbroadcastb
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x7b, 0xc0 }, // vpbroadcastw
        &.{ 0x62, 0xf2, 0x7d, 0x48, 0x7c, 0xc0 }, // vpbroadcastd
        &.{ 0x62, 0xf2, 0xfd, 0x48, 0x7c, 0xc0 }, // vpbroadcastq
        &.{ 0x62, 0xf2, 0xfe, 0x48, 0x2a, 0xd1 }, // vpbroadcastmb2q
        &.{ 0x62, 0xf2, 0x7e, 0x48, 0x3a, 0xd1 }, // vpbroadcastmw2d
        &.{ 0x62, 0xf2, 0x75, 0x48, 0x00, 0xc2 }, // vpshufb
        &.{ 0x62, 0xf1, 0x7d, 0x48, 0x70, 0xc1, 0x1b }, // vpshufd
    };
    for (valid) |bytes| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 2);
        m.regs.rax = 0x20000;
        m.code(0x1000, bytes);
        try t.expect(m.run(1) != EV_ILLEGAL);
    }
    const invalid = [_][]const u8{
        &.{ 0x62, 0xf1, 0xfd, 0x48, 0x5b, 0xd1 }, // bad conversion pp/W
        &.{ 0x62, 0xf2, 0x6d, 0x48, 0x89, 0xc2 }, // expand reserved vvvv
        &.{ 0x62, 0xf2, 0x6d, 0x48, 0x8b, 0xd0 }, // compress reserved vvvv
        &.{ 0x62, 0xf1, 0x6d, 0x48, 0x70, 0xc1, 0x1b }, // pshufd reserved vvvv
        &.{ 0x62, 0xf2, 0x6d, 0x48, 0x7c, 0xc0 }, // broadcast reserved vvvv
        &.{ 0x62, 0xf2, 0x7d, 0xc9, 0x8b, 0x08 }, // compress memory {z}
        &.{ 0x62, 0xf2, 0x7d, 0x58, 0x89, 0xc2 }, // expand b=1 register
    };
    for (invalid) |bytes| {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rax = 0x20000;
        m.code(0x1000, bytes);
        try t.expectEqual(EV_ILLEGAL, m.run(1));
    }
}

test "x86_64: EVEX Stage 3 128/256 forms" {
    // VALIGND 256/128.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var full: [16]u32 = @splat(0);
        for (0..8) |i| full[i] = @intCast(i);
        testZmmSet32(&m, 1, full);
        testZmmSet32(&m, 2, full);
        m.code(0x1000, &[_]u8{ 0x62, 0xf3, 0x75, 0x28, 0x03, 0xc2, 0x03 }); // valignd ymm
        _ = m.run(1);
        const v = testZmmGet32(&m, 0);
        for (0..5) |i| try t.expectEqual(@as(u32, @intCast(i + 3)), v[i]);
        try t.expectEqual(@as(u32, 0), v[5]);
        try t.expectEqual(@as(u32, 1), v[6]);
        try t.expectEqual(@as(u32, 2), v[7]);
        try t.expectEqual(@as(u32, 0), v[8]);
    }
    // VEXPANDD 256 with mask 0x05 and merge.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var full: [16]u32 = @splat(0);
        for (0..8) |i| full[i] = @intCast(0x200 + i);
        testZmmSet32(&m, 2, full);
        testZmmSet32(&m, 0, @splat(0x900));
        m.regs.k[1] = 0x05;
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7d, 0x29, 0x89, 0xc2 }); // vpexpandd ymm
        _ = m.run(1);
        const v = testZmmGet32(&m, 0);
        try t.expectEqual(@as(u32, 0x200), v[0]);
        try t.expectEqual(@as(u32, 0x900), v[1]);
        try t.expectEqual(@as(u32, 0x201), v[2]);
        try t.expectEqual(@as(u32, 0x900), v[3]);
        try t.expectEqual(@as(u32, 0), v[8]);
    }
    // VPBROADCASTB/D 128/256.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.regs.rax = 0xab;
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7d, 0x28, 0x7a, 0xc0 }); // vpbroadcastb ymm0,eax
        _ = m.run(1);
        const b: [64]u8 = @bitCast(testZmmGet(&m, 0));
        for (0..32) |i| try t.expectEqual(@as(u8, 0xab), b[i]);
        for (32..64) |i| try t.expectEqual(@as(u8, 0), b[i]);
        m.regs.rax = 0x1234_5678;
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7d, 0x08, 0x7c, 0xc0 }); // vpbroadcastd xmm0,eax
        _ = m.run(1);
        const d = testZmmGet32(&m, 0);
        for (0..4) |i| try t.expectEqual(@as(u32, 0x1234_5678), d[i]);
        for (4..16) |i| try t.expectEqual(@as(u32, 0), d[i]);
    }
}

test "x86_64: XSAVE/XSAVEC AVX-512 components" {
    // Standard layout (2688 bytes) and XRSTOR restore.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rcx = 0x20000;
        m.regs.rax = 0xe7;
        m.regs.rdx = 0;
        const v0 = [8]u64{ 1, 2, 3, 4, 5, 6, 7, 8 };
        const v16 = [8]u64{ 9, 10, 11, 12, 13, 14, 15, 16 };
        testZmmSet(&m, 0, v0);
        testZmmSet(&m, 16, v16);
        for (0..8) |i| m.regs.k[i] = 0x1000 + i;
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x21 }); // xsave [rcx]
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xe7), std.mem.readInt(u64, m.at(0x20200)[0..8], .little));
        try t.expectEqual(@as(u64, 0), std.mem.readInt(u64, m.at(0x20208)[0..8], .little));
        // opmask at 1088, ZMM_Hi256 at 1152, Hi16_ZMM at 1664.
        try t.expectEqual(@as(u64, 0x1000), std.mem.readInt(u64, m.at(0x20000 + 1088)[0..8], .little));
        try t.expectEqual(v0[4], std.mem.readInt(u64, m.at(0x20000 + 1152)[0..8], .little));
        try t.expectEqual(v0[6], std.mem.readInt(u64, m.at(0x20000 + 1152 + 16)[0..8], .little));
        try t.expectEqual(v16[0], std.mem.readInt(u64, m.at(0x20000 + 1664)[0..8], .little));
        try t.expectEqual(v16[4], std.mem.readInt(u64, m.at(0x20000 + 1664 + 32)[0..8], .little));

        testZmmSet(&m, 0, @splat(0));
        testZmmSet(&m, 16, @splat(0));
        for (0..8) |i| m.regs.k[i] = 0;
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x29 }); // xrstor [rcx]
        _ = m.run(1);
        try t.expectEqual(v0, testZmmGet(&m, 0));
        try t.expectEqual(v16, testZmmGet(&m, 16));
        for (0..8) |i| try t.expectEqual(@as(u64, 0x1000 + i), m.regs.k[i]);
    }
    // Compact layout (2432 bytes) and restore.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rcx = 0x20000;
        m.regs.rax = 0xe7;
        m.regs.rdx = 0;
        const v0 = [8]u64{ 1, 2, 3, 4, 5, 6, 7, 8 };
        const v16 = [8]u64{ 9, 10, 11, 12, 13, 14, 15, 16 };
        testZmmSet(&m, 0, v0);
        testZmmSet(&m, 16, v16);
        for (0..8) |i| m.regs.k[i] = 0x2000 + i;
        m.code(0x1000, &[_]u8{ 0x0f, 0xc7, 0x21 }); // xsavec [rcx]
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0xe6), std.mem.readInt(u64, m.at(0x20200)[0..8], .little));
        try t.expectEqual(@as(u64, 0x8000_0000_0000_00e7), std.mem.readInt(u64, m.at(0x20208)[0..8], .little));
        // AVX 576, opmask 832, ZMM_Hi256 896, Hi16_ZMM 1408.
        try t.expectEqual(v0[2], std.mem.readInt(u64, m.at(0x20000 + 576)[0..8], .little));
        try t.expectEqual(@as(u64, 0x2000), std.mem.readInt(u64, m.at(0x20000 + 832)[0..8], .little));
        try t.expectEqual(v0[4], std.mem.readInt(u64, m.at(0x20000 + 896)[0..8], .little));
        try t.expectEqual(v16[0], std.mem.readInt(u64, m.at(0x20000 + 1408)[0..8], .little));

        testZmmSet(&m, 0, @splat(0));
        testZmmSet(&m, 16, @splat(0));
        for (0..8) |i| m.regs.k[i] = 0;
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x29 }); // xrstor compact
        _ = m.run(1);
        try t.expectEqual(v0, testZmmGet(&m, 0));
        try t.expectEqual(v16, testZmmGet(&m, 16));
        try t.expectEqual(@as(u64, 0x2000), m.regs.k[0]);
    }
    // Init-state optimization + compact reset of an omitted opmask.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rcx = 0x20000;
        m.regs.rax = 0xe7;
        m.regs.rdx = 0;
        testZmmSet(&m, 0, .{ 1, 2, 3, 4, 5, 6, 7, 8 });
        m.code(0x1000, &[_]u8{ 0x0f, 0xc7, 0x21 }); // xsavec
        _ = m.run(1);
        const bv = std.mem.readInt(u64, m.at(0x20200)[0..8], .little);
        try t.expect(bv & 1 == 0); // x87 init
        try t.expect(bv & 2 != 0); // SSE non-init
        try t.expect(bv & 4 != 0); // AVX non-init
        try t.expect(bv & 0x20 == 0); // opmask init
        // Clear XSTATE_BV and set opmask to a non-init value; XRSTOR compact
        // must reset it to zero.
        std.mem.writeInt(u64, m.at(0x20200)[0..8], 0, .little);
        m.regs.k[0] = 0xffff;
        m.code(0x1000, &[_]u8{ 0x0f, 0xae, 0x29 });
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0), m.regs.k[0]);
    }
}

test "x86_64: EVEX gather/scatter 256" {
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rax = 0x20000;
        for (0..64) |i| m.at(0x20000 + i)[0] = @intCast(0x80 + i);
        var idx: [8]u32 = undefined;
        for (0..8) |i| idx[i] = @intCast(i);
        testZmmSet32(&m, 1, .{ idx[0], idx[1], idx[2], idx[3], idx[4], idx[5], idx[6], idx[7], 0, 0, 0, 0, 0, 0, 0, 0 });
        testZmmSet32(&m, 2, @splat(0xdead_beef));
        m.regs.k[1] = 0x55;
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7d, 0x29, 0x92, 0x14, 0x88 }); // vgatherdps ymm
        _ = m.run(1);
        const v = testZmmGet32(&m, 2);
        for (0..8) |i| {
            if (i & 1 == 0) {
                try t.expectEqual(@as(u32, @intCast(0x80 + 4 * i)) |
                    (@as(u32, @intCast(0x81 + 4 * i)) << 8) |
                    (@as(u32, @intCast(0x82 + 4 * i)) << 16) |
                    (@as(u32, @intCast(0x83 + 4 * i)) << 24), v[i]);
            } else {
                try t.expectEqual(@as(u32, 0xdead_beef), v[i]);
            }
        }
        try t.expectEqual(@as(u64, 0), m.regs.k[1]);
        // scatter dwords back with mask 0xaa into the same page.
        for (0..64) |i| m.at(0x20000 + i)[0] = 0xcc;
        m.regs.rax = 0x20000;
        testZmmSet32(&m, 2, @splat(0x1122_3344));
        m.regs.k[1] = 0xaa;
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7d, 0x29, 0xa2, 0x14, 0x88 }); // vscatterdps ymm
        _ = m.run(1);
        for (0..8) |i| {
            const got = std.mem.readInt(u32, m.at(0x20000 + 4 * i)[0..4], .little);
            try t.expectEqual(if (i & 1 != 0) @as(u32, 0x1122_3344) else @as(u32, 0xcccc_cccc), got);
        }
        try t.expectEqual(@as(u64, 0), m.regs.k[1]);
    }
    // Masked-off elements never touch their (unmapped) addresses.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        m.mapData(0x20000, 1);
        m.regs.rax = 0x20000;
        var idx: [8]u32 = @splat(0x1000); // would point outside the page
        idx[0] = 0;
        testZmmSet32(&m, 1, .{ idx[0], idx[1], idx[2], idx[3], idx[4], idx[5], idx[6], idx[7], 0, 0, 0, 0, 0, 0, 0, 0 });
        testZmmSet32(&m, 2, @splat(0));
        m.regs.k[1] = 1;
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7d, 0x29, 0x92, 0x14, 0x88 });
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0), m.regs.k[1]);
    }
}

test "x86_64: AVX-512 CD and VL forms" {
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var v: [16]u32 = undefined;
        const vals = [16]u32{ 5, 7, 5, 7, 9, 9, 9, 9, 1, 1, 1, 1, 1, 1, 1, 1 };
        for (0..16) |i| v[i] = vals[i];
        testZmmSet32(&m, 1, v);
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7d, 0x48, 0xc4, 0xc1 }); // vpconflictd
        _ = m.run(1);
        var o = testZmmGet32(&m, 0);
        const want = [16]u32{ 0, 0, 1, 2, 0, 0x10, 0x30, 0x70, 0, 0x100, 0x300, 0x700, 0xf00, 0x1f00, 0x3f00, 0x7f00 };
        for (0..16) |i| try t.expectEqual(want[i], o[i]);
        testZmmSet32(&m, 1, v);
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7d, 0x48, 0x44, 0xc1 }); // vplzcntd
        _ = m.run(1);
        o = testZmmGet32(&m, 0);
        try t.expectEqual(@as(u32, 29), o[0]);
        try t.expectEqual(@as(u32, 28), o[4]);
        try t.expectEqual(@as(u32, 31), o[8]);
        // qword conflict/lzcnt
        testZmmSet(&m, 1, .{ 5, 5, 7, 7, 9, 9, 9, 9 });
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0xfd, 0x48, 0xc4, 0xc1 }); // vpconflictq
        _ = m.run(1);
        const q = testZmmGet(&m, 0);
        try t.expectEqual(@as(u64, 1), q[1]);
        try t.expectEqual(@as(u64, 0), q[0]);
        testZmmSet(&m, 1, .{ 1, 2, 0x8000_0000_0000_0000, 0, 0, 0, 0, 0 });
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0xfd, 0x48, 0x44, 0xc1 }); // vplzcntq
        _ = m.run(1);
        const q2 = testZmmGet(&m, 0);
        try t.expectEqual(@as(u64, 63), q2[0]);
        try t.expectEqual(@as(u64, 62), q2[1]);
        try t.expectEqual(@as(u64, 0), q2[2]);
        try t.expectEqual(@as(u64, 64), q2[3]);
    }
    // 128/256-bit VL forms of representative F instructions.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var a: [8]u32 = undefined;
        var b: [8]u32 = undefined;
        for (0..8) |i| {
            a[i] = @intCast(i + 1);
            b[i] = @intCast(i + 1);
        }
        testZmmSet32(&m, 1, .{ a[0], a[1], a[2], a[3], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
        testZmmSet32(&m, 2, .{ b[0], b[1], b[2], b[3], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x74, 0x08, 0x58, 0xc2 }); // vaddps xmm
        _ = m.run(1);
        const v = testZmmGet32(&m, 0);
        try t.expectEqual(@as(u32, 2), v[0]);
        try t.expectEqual(@as(u32, 8), v[3]);
        for (4..16) |i| try t.expectEqual(@as(u32, 0), v[i]);
        // vpcmpgtd ymm (unsigned? signed) with equal lanes -> zero
        testZmmSet32(&m, 1, @splat(1));
        testZmmSet32(&m, 2, @splat(1));
        m.regs.k[1] = 0xffff;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x75, 0x28, 0x66, 0xca }); // vpcmpgtd ymm->k1
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0), m.regs.k[1]);
        // masked byte move 128
        m.regs.k[1] = 0x00aa;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7f, 0xc9, 0x6f, 0xca }); // vmovdqu8 xmm1{k1}{z},xmm2
        _ = m.run(1);
        try t.expectEqual(@as(u64, 0), testZmmGet(&m, 1)[1]);
    }
}

test "x86_64: AVX-512 BW 128/256 forms" {
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        var a: [64]u8 = undefined;
        var b: [64]u8 = undefined;
        for (0..64) |i| {
            a[i] = @intCast(i);
            b[i] = @intCast(100 + i);
        }
        testZmmSet(&m, 1, @bitCast(a));
        testZmmSet(&m, 2, @bitCast(b));
        m.regs.k[1] = 0x0000_5555;
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x75, 0x29, 0xfc, 0xc2 }); // vpaddb ymm{k1}
        _ = m.run(1);
        const r: [64]u8 = @bitCast(testZmmGet(&m, 0));
        for (0..32) |i| {
            if (m.regs.k[1] >> @intCast(i) & 1 != 0) {
                try t.expectEqual(@as(u8, a[i] +% b[i]), r[i]);
            } else {
                try t.expectEqual(@as(u8, 0), r[i]); // z not set, old dest was zero
            }
        }
        // 128-bit saturating narrowing: signed words -> bytes.
        testZmmSet(&m, 1, @splat(0x7fff_8000_00ff_ff80));
        m.code(0x1000, &[_]u8{ 0x62, 0xf2, 0x7e, 0x08, 0x20, 0xca }); // vpmovswb xmm1->xmm2
        _ = m.run(1);
        const z2 = testZmmGet(&m, 2);
        const n: [16]u8 = @bitCast([2]u64{ z2[0], z2[1] });
        try t.expectEqual(@as(u8, 0x80), n[0]);
        try t.expectEqual(@as(u8, 0x7f), n[1]);
        try t.expectEqual(@as(u8, 0x80), n[2]);
        try t.expectEqual(@as(u8, 0x7f), n[3]);
        // 256-bit VDBPSADBW and VPSHUFHW.
        testZmmSet(&m, 1, @bitCast(a));
        testZmmSet(&m, 2, @bitCast(b));
        m.code(0x1000, &[_]u8{ 0x62, 0xf3, 0x75, 0x28, 0x42, 0xc2, 0x00 }); // vdbpsadbw ymm,imm0
        _ = m.run(1);
        const z0 = testZmmGet(&m, 0);
        const d: [32]u8 = @bitCast([4]u64{ z0[0], z0[1], z0[2], z0[3] });
        try t.expectEqual(@as(u8, 0x90), d[0]);
        try t.expectEqual(@as(u8, 0x01), d[1]);
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7e, 0x28, 0x70, 0xc1, 0x1b }); // vpshufhw ymm
        _ = m.run(1);
        const z1 = testZmmGet(&m, 0);
        const h: [32]u8 = @bitCast([4]u64{ z1[0], z1[1], z1[2], z1[3] });
        // lane 0 words 0..3 keep a[0..7], words 4..7 shuffled by imm 0x1b
        try t.expectEqual(a[0], h[0]);
        try t.expectEqual(a[14], h[8]); // word4 = src word 4 + 3 = 7 -> bytes14,15
        _ = m.regs.k[1];
    }
}

test "x86_64: packed conversions round, flag and propagate NaN exactly" {
    // EVEX VCVTDQ2PD was missing from the decode table.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        testZmmSet32(&m, 1, .{ 0, 1, 0xffff_ffff, 2, 0x8000_0000, 7, 100, 0xffff_fffe, 0, 0, 0, 0, 0, 0, 0, 0 });
        m.code(0x1000, &[_]u8{ 0x62, 0xf1, 0x7e, 0x48, 0xe6, 0xc1 }); // vcvtdq2pd zmm1->zmm0
        _ = m.run(1);
        const z = testZmmGet(&m, 0);
        try t.expectEqual(@as(u64, 0), z[0]);
        try t.expectEqual(@as(u64, 0x3ff0_0000_0000_0000), z[1]); // 1.0
        try t.expectEqual(@as(u64, 0xbff0_0000_0000_0000), z[2]); // -1.0
        try t.expectEqual(@as(u64, 0x4000_0000_0000_0000), z[3]); // 2.0
        try t.expectEqual(@as(u64, 0xc1e0_0000_0000_0000), z[4]); // -2^31
        try t.expectEqual(@as(u64, 0x401c_0000_0000_0000), z[5]); // 7.0
    }
    // CVTPS2PD keeps the f32 NaN payload (left-aligned) and quiets an sNaN.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        testZmmSet(&m, 1, .{ (@as(u64, 0x7f80_0001) << 32) | 0x7fc0_0001, 0, 0, 0, 0, 0, 0, 0 });
        m.code(0x1000, &[_]u8{ 0x0f, 0x5a, 0xc1 }); // cvtps2pd xmm1->xmm0
        _ = m.run(1);
        const z = testZmmGet(&m, 0);
        try t.expectEqual(@as(u64, 0x7ff8_0000_2000_0000), z[0]);
        try t.expectEqual(@as(u64, 0x7ff8_0000_2000_0000), z[1]);
        try t.expectEqual(@as(u32, 0x01), m.regs.mxcsr & 0x01); // IE from the sNaN
        try t.expectEqual(@as(u32, 0), m.regs.mxcsr & 0x02); // no DE
    }
    // Legacy CVTPS2DQ honours MXCSR.RC and reports PE but not DE.
    {
        var m = try Machine.init(t.allocator);
        defer m.deinit();
        testZmmSet32(&m, 1, .{ 0x4020_0000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }); // 2.5
        m.regs.mxcsr = 0x1f80 | (2 << 13); // round up
        m.code(0x1000, &[_]u8{ 0x66, 0x0f, 0x5b, 0xc1 }); // cvtps2dq xmm1->xmm0
        _ = m.run(1);
        try t.expectEqual(@as(u32, 3), testZmmGet32(&m, 0)[0]);
        try t.expectEqual(@as(u32, 0x20), m.regs.mxcsr & 0x20); // PE
        testZmmSet32(&m, 1, .{ 0x0000_0001, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }); // min denormal
        m.regs.mxcsr = 0x1f80;
        m.code(0x1000, &[_]u8{ 0x66, 0x0f, 0x5b, 0xc1 });
        _ = m.run(1);
        try t.expectEqual(@as(u32, 0), testZmmGet32(&m, 0)[0]);
        try t.expectEqual(@as(u32, 0), m.regs.mxcsr & 0x02); // float->int never sets DE
    }
}

test "x86_64: x87 fdivp exact division by one" {
    var m = try Machine.init(t.allocator);
    defer m.deinit();
    m.mapData(0x20000, 1);
    // [0x20000] = 1/3 (f80), [0x20010] = 1.0
    const third = [_]u8{ 0xab, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xfd, 0x3f };
    const one = [_]u8{ 0, 0, 0, 0, 0, 0, 0, 0x80, 0xff, 0x3f };
    @memcpy(m.at(0x20000)[0..10], &third);
    @memcpy(m.at(0x20010)[0..10], &one);
    m.code(0x1000, &([_]u8{
        0x48, 0xc7, 0xc0, 0x00, 0x00, 0x02, 0x00, // mov rax,0x20000
        0xdb, 0x68, 0x10, // fldt 16(%rax)   -> st0 = 1.0
        0xdb, 0x28, // fldt (%rax)       -> st0 = 1/3, st1 = 1.0
        0xde, 0xf1, // fdivp %st,%st(1)  -> st0 = (1/3)/1.0
        0xdb, 0x78, 0x20, // fstpt 32(%rax)
    } ++ syscall));
    try t.expectEqual(EV_SYSCALL, m.run(100));
    try t.expectEqualSlices(u8, &third, m.at(0x20020)[0..10]);
}
