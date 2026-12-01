// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
// Tests the experimental x86-64 wasm64 JIT (-Dx86-64-jit): runs the static
// guests through zig-out/x86_64/kwemu-harness-jit.wasm, compares them with
// the native decoded tier, and measures a hand-written loop that fits the
// prototype's subset against the same wasm64 module with the JIT disabled.
//
// The JIT host is the A64 test host (test/kwemu-jit-host.mjs).
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { createJitHost } from "./kwemu-jit-host.mjs";

const prefix = process.argv[2] ?? "zig-out";
const native = join(prefix, "bin", "kwemu-harness-x86");
const wasmJit = join(prefix, "x86_64", "kwemu-harness-jit.wasm");
const guestDir = join(prefix, "guest", "x86_64");

if (!existsSync(wasmJit)) {
  console.error(`missing ${wasmJit}; run: zig build -Dkw-user-isa=x86_64 -Dx86-64-jit`);
  process.exit(1);
}
const module = await WebAssembly.compile(await readFile(wasmJit));
const bad = WebAssembly.Module.imports(module).filter((i) => i.kind === "function" && i.module !== "env" && i.module !== "unkernel");
if (bad.length) {
  console.error(`x86-64 JIT harness has unexpected imports: ${bad.map((i) => `${i.module}.${i.name}`).join(", ")}`);
  process.exit(1);
}

const dec = new TextDecoder();

async function runWasm(elf, { jit, flags = 0, eager = jit, scalar = false } = {}) {
  let out = "";
  let err = "";
  const host = createJitHost({ available: jit, eager, table: jit });
  const imports = {
    env: {
      host_write: (fd, ptr, len) => {
        const s = dec.decode(new Uint8Array(mem.buffer, Number(ptr), Number(len)));
        if (fd === 2) err += s;
        else out += s;
      },
      host_now_ns: () => Number(process.hrtime.bigint()),
    },
    unkernel: host.imports,
  };
  const instance = await WebAssembly.instantiate(module, imports);
  const ex = instance.exports;
  const mem = ex.memory;
  host.attach(ex);
  const image = await readFile(elf);
  const argBytes = new TextEncoder().encode(elf + "\0");
  const total = image.length + argBytes.length;
  const ptr = Number(ex.kwh_buf(BigInt(total)));
  if (!ptr) return { status: -1, out: "", err: "kwh_buf failed", jit: host.stats, ms: 0 };
  new Uint8Array(mem.buffer, ptr, total).set(image, 0);
  new Uint8Array(mem.buffer, ptr + image.length, argBytes.length).set(argBytes, 0);
  if (scalar && ex.x86_jit_scalar) ex.x86_jit_scalar(1);
  const t0 = performance.now();
  const status = ex.kwh_run(BigInt(image.length), BigInt(argBytes.length), flags);
  const ms = performance.now() - t0;
  return { status, out, err, jit: host.stats, ms, stats: readStats(ex, mem) };
}

const statNames = [
  "modules", "compile_fails", "translated_insns", "entries", "compiled_insns", "interpreted_insns",
  "hb_prefix", "hb_read", "hb_write", "hb_code", "stops_irq", "stops_budget", "links",
  "sample_blocks", "sample_hits", "sample_exits", "edge2_sample_exits",
  "edge2_ge32", "edge2_half", "edge2_80", "sample_done",
  "sample_pro_bytes", "sample_epi_bytes", "sample_gpr_loads", "sample_gpr_stores",
  "sample_xmm_loads", "sample_xmm_stores",
  "sample_store_save", "sample_flags_load", "sample_flags_store", "sample_fs", "sample_gs",
];
function readStats(ex, mem) {
  if (!ex.x86_jit_stats) return null;
  const p = Number(ex.kwh_buf(12n * 8n));
  const n = Number(ex.x86_jit_stats(BigInt(p)));
  const a = new BigUint64Array(mem.buffer, p, n);
  const out = {};
  for (let i = 0; i < n; i++) out[statNames[i]] = a[i];
  return out;
}

function runNative(elf, extra = []) {
  const r = spawnSync(native, [elf, ...extra], { encoding: "utf8", timeout: 300000 });
  return { status: r.status, out: r.stdout ?? "", err: r.stderr ?? "" };
}

// ---- the static guests ------------------------------------------------------------

const guests = [
  { name: "hello", expected: "hello x86_64\nargc=1\nHOME=/\n" },
  { name: "inttest", expected: "hash=e49dd49b310c518\nint ok\n" },
  { name: "fptest", expected: "fp ok\n" },
  { name: "sse2test", expected: "sse2 ok\n" },
  { name: "strtest", expected: "str ok\n" },
];

let failed = 0;
let compiles = 0;
for (const g of guests) {
  const elf = join(guestDir, `${g.name}.elf`);
  if (!existsSync(elf)) {
    console.error(`missing guest ${elf}; run zig build first`);
    failed++;
    continue;
  }
  const n = runNative(elf);
  const j = await runWasm(elf, { jit: true });
  compiles += j.jit.compiles;
  const ok = n.status === j.status && n.out === j.out && j.out === g.expected && j.jit.errors.length === 0;
  if (ok) console.log(`x86_64-jit guest ${g.name}: ok (native and wasm64 JIT, ${j.jit.compiles} compiles)`);
  else {
    console.error(`x86_64-jit guest ${g.name}: FAILED`);
    console.error(`  native status=${n.status} out=${JSON.stringify(n.out)}`);
    console.error(`  wasm   status=${j.status} out=${JSON.stringify(j.out)}`);
    if (j.jit.errors.length) console.error(`  jit errors: ${j.jit.errors.join("; ")}`);
    failed++;
  }
}
if (compiles === 0) {
  console.error("x86_64-jit: no module was compiled; the subset probably matched no block");
  failed++;
}

// ---- hand-written static programs over the translated subset ----------------------
//
// Each program is loaded as a one-segment ELF and run through the same wasm64
// module with the JIT off (the interpreter) and on. Status and the exact
// retired instruction count must match.
const { writeFile } = await import("node:fs/promises");

function elfFromCode(code, { base = 0x401000, flags = 5, size = null, data = null } = {}) {
  const memsz = size ?? code.length;
  const dataLen = data ? Math.ceil(data.length / 0x1000) * 0x1000 : 0;
  const dataOff = data ? 0x2000 : 0;
  const file = new Uint8Array(Math.max(0x1000 + code.length, dataOff + dataLen));
  const dv = new DataView(file.buffer);
  file.set([0x7f, 0x45, 0x4c, 0x46, 2, 1, 1, 0], 0);
  dv.setUint16(16, 2, true); // ET_EXEC
  dv.setUint16(18, 62, true); // x86-64
  dv.setUint32(20, 1, true);
  dv.setBigUint64(24, BigInt(base), true); // entry
  dv.setBigUint64(32, 64n, true); // phoff
  dv.setUint16(52, 64, true); // ehsize
  dv.setUint16(54, 56, true); // phentsize
  dv.setUint16(56, data ? 2 : 1, true); // phnum
  dv.setUint32(64, 1, true); // PT_LOAD
  dv.setUint32(68, flags, true);
  dv.setBigUint64(72, 0x1000n, true);
  dv.setBigUint64(80, BigInt(base), true);
  dv.setBigUint64(88, BigInt(base), true);
  dv.setBigUint64(96, BigInt(code.length), true);
  dv.setBigUint64(104, BigInt(memsz), true);
  dv.setBigUint64(112, 0x1000n, true);
  if (data) {
    // second PT_LOAD: a fixed RW data window at 0x410000
    dv.setUint32(120, 1, true);
    dv.setUint32(124, 6, true); // R+W
    dv.setBigUint64(128, BigInt(dataOff), true);
    dv.setBigUint64(136, 0x410000n, true);
    dv.setBigUint64(144, 0x410000n, true);
    dv.setBigUint64(152, BigInt(dataLen), true);
    dv.setBigUint64(160, BigInt(dataLen), true);
    dv.setBigUint64(168, 0x1000n, true);
    file.set(data, dataOff);
  }
  file.set(code, 0x1000);
  return file;
}

function codeBuilder() {
  const b = [];
  const u8 = (v) => b.push(v & 0xff);
  const u32 = (v) => {
    for (let i = 0; i < 4; i++) u8(v / 2 ** (8 * i));
  };
  const u64 = (v) => {
    let x = BigInt(v);
    for (let i = 0; i < 8; i++) {
      u8(Number(x & 255n));
      x >>= 8n;
    }
  };
  const movabs = (r, v) => {
    u8(r >= 8 ? 0x49 : 0x48);
    u8(0xb8 + (r & 7));
    u64(v);
  };
  const fail = (msg) => {
    console.error(`x86-64-jit code builder: ${msg}`);
    failed++;
  };
  return { b, u8, u32, u64, movabs, fail };
}
function patch(code, at, disp, size) {
  if (size === 4) for (let i = 0; i < 4; i++) code[at + i] = (disp >> (8 * i)) & 0xff;
  else code[at] = disp & 0xff;
}

// movabs rax,0; movabs rcx,N; loop: add rax,1; mov [rsp-8],rax;
// mov rdx,[rsp-8]; sub rcx,1; cmp rcx,0; jcc loop; mov rdi,rdx;
// movabs rax,60; syscall     (exit status = N & 0xff)
function loopCode(n, jcc) {
  const { b, u8, u64, movabs } = codeBuilder();
  movabs(0, 0);
  movabs(1, n);
  u8(0x48); u8(0x83); u8(0xc0); u8(1); // add rax, 1
  u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(0xf8); // mov [rsp-8], rax
  u8(0x48); u8(0x8b); u8(0x54); u8(0x24); u8(0xf8); // mov rdx, [rsp-8]
  u8(0x48); u8(0x83); u8(0xe9); u8(1); // sub rcx, 1
  u8(0x48); u8(0x83); u8(0xf9); u8(0); // cmp rcx, 0
  u8(jcc); const jp = b.length; u8(0);
  const loopAt = 20;
  b[jp] = (loopAt - (jp + 1)) & 0xff;
  u8(0x48); u8(0x89); u8(0xd7); // mov rdi, rdx
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}

// One iteration uses lea, mov (mem), movzx, movsx, movsxd, add/sub/and/or/xor,
// test, inc, dec, shl, shr, sar, memory add/sub, push, pop and two compares.
// The 26-instruction body is longer than a decoded block and loops back into
// the middle of the first one, so it also checks the interior back-edge stop.
const mixBody = 30;
function mixCode(n) {
  const { b, u8, u64, movabs } = codeBuilder();
  movabs(0, 0x11223344);
  movabs(1, n);
  movabs(2, 0x8000000000000001n);
  movabs(8, 0);
  const loopAt = b.length;
  const ins = [
    [0x4c,0x8d,0x4c,0x80,0x07], // lea r9,[rax+rax*4+7]
    [0x4c,0x89,0x4c,0x24,0xf0], // mov [rsp-16],r9
    [0x44,0x0f,0xb6,0x54,0x24,0xf0], // movzx r10d,byte [rsp-16]
    [0x4c,0x0f,0xbf,0x5c,0x24,0xf0], // movsx r11,word [rsp-16]
    [0x4c,0x63,0x64,0x24,0xf0], // movsxd r12,dword [rsp-16]
    [0x4c,0x01,0xd0], // add rax,r10
    [0x4c,0x31,0xd8], // xor rax,r11
    [0x4c,0x09,0xe0], // or rax,r12
    [0x48,0x21,0xd0], // and rax,rdx
    [0x48,0xa9,0x01,0x00,0x00,0x00], // test rax,1
    [0x48,0x0f,0xc8], // bswap rax
    [0x0f,0x94,0xc4], // setz ah
    [0x48,0xff,0xc0], // inc rax
    [0x48,0xff,0xca], // dec rdx
    [0x48,0xd1,0xe0], // shl rax,1
    [0x48,0xd1,0xe8], // shr rax,1
    [0x48,0xd1,0xf8], // sar rax,1
    [0x48,0x01,0x44,0x24,0xf0], // add [rsp-16],rax
    [0x48,0x83,0x6c,0x24,0xf0,0x01], // sub qword [rsp-16],1
    [0x48,0x11,0xd0], // adc rax,rdx
    [0x48,0x19,0xd0], // sbb rax,rdx
    [0x4c,0x8b,0x6c,0x24,0xf0], // mov r13,[rsp-16]
    [0x4d,0x01,0xe8], // add r8,r13
    [0x50], // push rax
    [0x41,0x59], // pop r9
    [0x49,0x31,0xc1], // xor r9,rax
    [0x4d,0x01,0xc8], // add r8,r9
    [0x48,0x83,0xe9,0x01], // sub rcx,1
    [0x48,0x83,0xf9,0x00], // cmp rcx,0
    [0x75,0x00], // jne loop (patched)
  ];
  if (ins.length !== mixBody) { console.error("mix body mismatch"); failed++; }
  for (const x of ins) for (const v of x) u8(v);
  const jp = b.length - 1;
  b[jp] = (loopAt - (jp + 1)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7); // mov rdi,r8
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}

// call/ret: each iteration enters a function that pushes rbp, increments rax,
// pops rbp and returns.
const callPerIter = 9;
function callCode(n) {
  const { b, u8, u64, movabs } = codeBuilder();
  movabs(0, 0);
  movabs(1, n);
  const loopAt = b.length;
  u8(0xe8); const callDisp = b.length; u8(0); u8(0); u8(0); u8(0);
  u8(0x48); u8(0x83); u8(0xe9); u8(1); // sub rcx,1
  u8(0x48); u8(0x83); u8(0xf9); u8(0); // cmp rcx,0
  u8(0x75); const jp = b.length; u8(0);
  b[jp] = (loopAt - (jp + 1)) & 0xff;
  u8(0x48); u8(0x89); u8(0xc7); // mov rdi,rax
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  const funcAt = b.length;
  u8(0x55); // push rbp
  u8(0x48); u8(0x89); u8(0xe5); // mov rbp,rsp
  u8(0x48); u8(0x83); u8(0xc0); u8(1); // add rax,1
  u8(0xc9); // leave (mov rsp,rbp; pop rbp)
  u8(0xc3); // ret
  const d = funcAt - (callDisp + 4);
  for (let i = 0; i < 4; i++) b[callDisp + i] = (d >> (8 * i)) & 0xff;
  return b;
}

// IMUL two/three-operand, 32/64-bit, register and memory sources, with
// SETO/SETC after each to fold CF/OF into the exit status.
function imulCode() {
  const { b, u8, u32, u64, movabs } = codeBuilder();
  movabs(8, 0);
  movabs(0, 0x123456789abcdefn);
  movabs(3, 0x0fedcba987654321n);
  movabs(9, 0x100000001n);
  movabs(15, 200_000); // r15 = loop count
  u8(0x48); u8(0x83); u8(0xec); u8(0x10); // sub rsp,16
  u8(0x4c); u8(0x89); u8(0x4c); u8(0x24); u8(0xf8); // mov [rsp-8],r9
  const loopAt = b.length;
  const fold = () => { // add r8, rcx/rdx after setcc
    u8(0x49); u8(0x01); u8(0xc8); // add r8,rcx
    u8(0x49); u8(0x01); u8(0xd0); // add r8,rdx
  };
  // imul rax, rbx; seto cl; setc dl
  u8(0x48); u8(0x0f); u8(0xaf); u8(0xc3); // imul rax,rbx
  u8(0x0f); u8(0x90); u8(0xc1); // seto cl
  u8(0x0f); u8(0x92); u8(0xc2); // setc dl
  fold();
  // imul rax, rbx, 7
  u8(0x48); u8(0x6b); u8(0xc3); u8(0x07);
  u8(0x0f); u8(0x90); u8(0xc1);
  u8(0x0f); u8(0x92); u8(0xc2);
  fold();
  // imul eax, ebx
  u8(0x0f); u8(0xaf); u8(0xc3);
  u8(0x0f); u8(0x90); u8(0xc1);
  u8(0x0f); u8(0x92); u8(0xc2);
  fold();
  // imul eax, ebx, 0x100
  u8(0x69); u8(0xc3); u32(0x100);
  u8(0x0f); u8(0x90); u8(0xc1);
  u8(0x0f); u8(0x92); u8(0xc2);
  fold();
  // imul rax, [rsp-8]
  u8(0x48); u8(0x0f); u8(0xaf); u8(0x44); u8(0x24); u8(0xf8);
  u8(0x0f); u8(0x90); u8(0xc1);
  u8(0x0f); u8(0x92); u8(0xc2);
  fold();
  // imul r8, rax, 3 (dest is the checksum too, then fold)
  u8(0x4c); u8(0x6b); u8(0xc0); u8(0x03); // imul r8,rax,3
  u8(0x0f); u8(0x90); u8(0xc1);
  u8(0x0f); u8(0x92); u8(0xc2);
  fold();
  u8(0x49); u8(0x83); u8(0xef); u8(0x01); // sub r15,1
  u8(0x49); u8(0x83); u8(0xff); u8(0x00); // cmp r15,0
  u8(0x75); const jp = b.length; u8(0);
  b[jp] = (loopAt - (jp + 1)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7); // mov rdi,r8
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}

// BSF/BSR/TZCNT/LZCNT/POPCNT, 32/64-bit, zero and non-zero, register and
// memory sources, with SETZ/SETC/SETO folded into the exit status.
function bitsCode() {
  const { b, u8, u32, u64, movabs } = codeBuilder();
  movabs(8, 0);
  movabs(0, 0x0000_0000_8000_0010n);
  movabs(9, 0xffff_ffff_ffff_ffffn);
  movabs(15, 200_000);
  u8(0x48); u8(0x83); u8(0xec); u8(0x10);
  u8(0x4c); u8(0x89); u8(0x4c); u8(0x24); u8(0xf8); // [rsp-8]=r9
  const loopAt = b.length;
  const fold = () => {
    u8(0x49); u8(0x01); u8(0xd8); // add r8,rbx
    u8(0x49); u8(0x01); u8(0xc8); // add r8,rcx
    u8(0x49); u8(0x01); u8(0xd0); // add r8,rdx
  };
  const setz = () => { u8(0x0f); u8(0x94); u8(0xc1); }; // setz cl
  const setc = () => { u8(0x0f); u8(0x92); u8(0xc1); }; // setc cl
  // bsf rbx, rax; setz
  u8(0x48); u8(0x0f); u8(0xbc); u8(0xd8); setz(); fold();
  // bsr rbx, rax; setz
  u8(0x48); u8(0x0f); u8(0xbd); u8(0xd8); setz(); fold();
  // tzcnt rbx, rax; setc; setz
  u8(0xf3); u8(0x48); u8(0x0f); u8(0xbc); u8(0xd8); setc(); setz(); fold();
  // lzcnt rbx, rax; setc; setz
  u8(0xf3); u8(0x48); u8(0x0f); u8(0xbd); u8(0xd8); setc(); setz(); fold();
  // popcnt rbx, rax; setz
  u8(0xf3); u8(0x48); u8(0x0f); u8(0xb8); u8(0xd8); setz(); fold();
  // memory sources
  u8(0x48); u8(0x0f); u8(0xbc); u8(0x5c); u8(0x24); u8(0xf8); setz(); fold();
  u8(0xf3); u8(0x48); u8(0x0f); u8(0xb8); u8(0x5c); u8(0x24); u8(0xf8); setz(); fold();
  // zero source: bsf/bsr leave dest, tzcnt/lzcnt give 64/32, CF=1
  u8(0x48); u8(0x31); u8(0xc0); // xor rax,rax
  u8(0x48); u8(0x0f); u8(0xbc); u8(0xd8); setz(); fold();
  u8(0x48); u8(0x0f); u8(0xbd); u8(0xd8); setz(); fold();
  u8(0xf3); u8(0x48); u8(0x0f); u8(0xbc); u8(0xd8); setc(); setz(); fold();
  u8(0xf3); u8(0x48); u8(0x0f); u8(0xbd); u8(0xd8); setc(); setz(); fold();
  u8(0xf3); u8(0x48); u8(0x0f); u8(0xb8); u8(0xd8); setz(); fold();
  // 32-bit forms
  u8(0x0f); u8(0xbc); u8(0xd8); setz(); fold();
  u8(0x0f); u8(0xbd); u8(0xd8); setz(); fold();
  u8(0xf3); u8(0x0f); u8(0xb8); u8(0xd8); setz(); fold();
  u8(0x49); u8(0x83); u8(0xef); u8(0x01); // sub r15,1
  u8(0x49); u8(0x83); u8(0xff); u8(0x00); // cmp r15,0
  u8(0x75); const bp = b.length; u8(0);
  b[bp] = (loopAt - (bp + 1)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7);
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}

// ROL/ROR (immediate and CL) and SHL/SHR/SAR with CL. R15 is the loop
// counter so RCX can hold the shift count.
const rotBody = 13;
function rotCode(n) {
  const { b, u8, u64, movabs } = codeBuilder();
  movabs(0, 0x123456789abcdefn);
  movabs(15, n);
  u8(0xb9); u8(3); u8(0); u8(0); u8(0); // mov ecx,3
  movabs(8, 0);
  const loopAt = b.length;
  const body = [
    [0x48,0xd1,0xc0], // rol rax,1
    [0x48,0xd1,0xc8], // ror rax,1
    [0x48,0xc1,0xc0,0x05], // rol rax,5
    [0x48,0xc1,0xc8,0x07], // ror rax,7
    [0x48,0xd3,0xe0], // shl rax,cl
    [0x48,0xd3,0xe8], // shr rax,cl
    [0x48,0xd3,0xf8], // sar rax,cl
    [0x48,0xd3,0xc0], // rol rax,cl
    [0x48,0xd3,0xc8], // ror rax,cl
    [0x49,0x01,0xc0], // add r8,rax
    [0x49,0x83,0xef,0x01], // sub r15,1
    [0x49,0x83,0xff,0x00], // cmp r15,0
    [0x75,0x00], // jne loop (patched)
  ];
  for (const x of body) for (const v of x) u8(v);
  const jp = b.length - 1;
  b[jp] = (loopAt - (jp + 1)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7); // mov rdi,r8
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}

// Same call/ret function as callCode, entered through an indirect call to a
// RIP-relative function address in r9.
function callIndCode(n) {
  const { b, u8, u32, u64, movabs } = codeBuilder();
  movabs(0, 0);
  movabs(15, n);
  u8(0x4c); u8(0x8d); u8(0x0d); const leaDisp = b.length; u32(0); // lea r9,[rip+func]
  const loopAt = b.length;
  u8(0x41); u8(0xff); u8(0xd1); // call r9
  u8(0x49); u8(0x83); u8(0xef); u8(1); // sub r15,1
  u8(0x49); u8(0x83); u8(0xff); u8(0); // cmp r15,0
  u8(0x75); const jp = b.length; u8(0);
  b[jp] = (loopAt - (jp + 1)) & 0xff;
  u8(0x48); u8(0x89); u8(0xc7); // mov rdi,rax
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  const funcAt = b.length;
  u8(0x55);
  u8(0x48); u8(0x89); u8(0xe5);
  u8(0x48); u8(0x83); u8(0xc0); u8(1);
  u8(0xc9); // leave
  u8(0xc3); // ret
  const d = funcAt - (leaDisp + 4);
  for (let i = 0; i < 4; i++) b[leaDisp + i] = (d >> (8 * i)) & 0xff;
  return b;
}

// 8/16-bit SHL/SHR/SAR by immediate counts below the width.
const smallBody = 10;
function smallShiftCode(n) {
  const { b, u8, u64, movabs } = codeBuilder();
  movabs(0, 0x123456789abcn);
  movabs(15, n);
  movabs(8, 0);
  const loopAt = b.length;
  const body = [
    [0xc0,0xe0,0x03], // shl al,3
    [0xc0,0xe8,0x02], // shr al,2
    [0xc0,0xf8,0x01], // sar al,1
    [0x66,0xc1,0xe0,0x05], // shl ax,5
    [0x66,0xc1,0xe8,0x03], // shr ax,3
    [0x66,0xc1,0xf8,0x02], // sar ax,2
    [0x49,0x01,0xc0], // add r8,rax
    [0x49,0x83,0xef,0x01], // sub r15,1
    [0x49,0x83,0xff,0x00], // cmp r15,0
    [0x75,0x00], // jne loop (patched)
  ];
  for (const x of body) for (const v of x) u8(v);
  const jp = b.length - 1;
  b[jp] = (loopAt - (jp + 1)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7);
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}

// Deferred shift flags survive a following MOV (a non-flag instruction):
// SHL sets CF, MOV copies, JNC consumes CF; SHR sets ZF, MOV copies, JNZ
// consumes ZF; an 8-bit SHL/JC checks the narrow width too.
function shiftFlagsCode(n) {
  const { b, u8, u32, movabs } = codeBuilder();
  movabs(0, 0x8000000000000001);
  movabs(15, n);
  const loopAt = b.length;
  const body = [
    [0x48,0xd1,0xe0], // shl rax,1
    [0x48,0x89,0xc2], // mov rdx,rax
    [0x73,0x04], // jnc +4
    [0x49,0x83,0xc0,0x01], // add r8,1
    [0x48,0xd1,0xe8], // shr rax,1
    [0x48,0x89,0xc1], // mov rcx,rax
    [0x75,0x04], // jnz +4
    [0x49,0x83,0xc0,0x64], // add r8,100
    [0xc0,0xe0,0x01], // shl al,1
    [0x88,0xc2], // mov dl,al
    [0x72,0x04], // jc +4
    [0x49,0x83,0xc0,0x02], // add r8,2
    [0x49,0x83,0xef,0x01], // sub r15,1
    [0x49,0x83,0xff,0x00], // cmp r15,0
    [0x0f,0x85,0x00,0x00,0x00,0x00], // jne rel32 loop (patched)
  ];
  for (const x of body) for (const v of x) u8(v);
  const jp = b.length - 4;
  const d = loopAt - (jp + 4);
  for (let i = 0; i < 4; i++) b[jp + i] = (d >> (8 * i)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7); // mov rdi,r8
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}

// SHL by CL with CL == 0: the flags (here ZF from CMP) must be unchanged.
function shiftZeroCode(n) {
  const { b, u8, u32, movabs } = codeBuilder();
  movabs(0, 0);
  movabs(15, n);
  u8(0x31); u8(0xc9); // xor ecx,ecx
  const loopAt = b.length;
  u8(0xb8); u32(0x1234); // mov eax,0x1234
  u8(0x3d); u32(0x1234); // cmp eax,0x1234
  u8(0xd3); u8(0xe0); // shl eax,cl
  u8(0x0f); u8(0x94); u8(0xc2); // setz dl
  u8(0x44); u8(0x0f); u8(0xb6); u8(0xca); // movzx r9d,dl
  u8(0x4d); u8(0x01); u8(0xc8); // add r8,r9
  u8(0x49); u8(0x83); u8(0xef); u8(1); // sub r15,1
  u8(0x49); u8(0x83); u8(0xff); u8(0); // cmp r15,0
  u8(0x0f); u8(0x85); const jp = b.length; u8(0); u8(0); u8(0); u8(0);
  const d = loopAt - (jp + 4);
  for (let i = 0; i < 4; i++) b[jp + i] = (d >> (8 * i)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7); // mov rdi,r8
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}

// Register ADC/SBB consume the incoming CF; NOT must not disturb it.
function carryCode(n) {
  const { b, u8, u32, movabs } = codeBuilder();
  movabs(0, 0);
  movabs(15, n);
  u8(0x31); u8(0xdb); // xor ebx,ebx
  const loopAt = b.length;
  u8(0x3d); u32(1); // cmp eax,1
  u8(0x49); u8(0xf7); u8(0xd3); // not r11
  u8(0x48); u8(0x83); u8(0xd3); u8(0); // adc rbx,0
  u8(0x0f); u8(0x92); u8(0xc2); // setc dl
  u8(0x44); u8(0x0f); u8(0xb6); u8(0xca); // movzx r9d,dl
  u8(0x4d); u8(0x01); u8(0xc8); // add r8,r9
  u8(0x49); u8(0x01); u8(0xd8); // add r8,rbx
  u8(0x49); u8(0x83); u8(0xef); u8(1); // sub r15,1
  u8(0x49); u8(0x83); u8(0xff); u8(0); // cmp r15,0
  u8(0x0f); u8(0x85); const jp = b.length; u8(0); u8(0); u8(0); u8(0);
  const d = loopAt - (jp + 4);
  for (let i = 0; i < 4; i++) b[jp + i] = (d >> (8 * i)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7); // mov rdi,r8
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}

// ADC/SBB with memory source and memory destination: the incoming CF is
// materialised only after the read/write probes, so the result and the
// flag consumers must still be exact.
function carryMemCode(n) {
  const { b, u8, u32, movabs } = codeBuilder();
  movabs(0, 0);
  movabs(15, n);
  movabs(11, 0x1122334455667788);
  u8(0x4c); u8(0x89); u8(0x5c); u8(0x24); u8(0xf8); // mov [rsp-8], r11
  u8(0x4c); u8(0x89); u8(0x5c); u8(0x24); u8(0xf0); // mov [rsp-16], r11
  u8(0x31); u8(0xdb); // xor ebx,ebx
  u8(0x31); u8(0xc0); // xor eax,eax
  const loopAt = b.length;
  u8(0x3d); u32(1); // cmp eax,1 -> CF=1
  u8(0x48); u8(0x13); u8(0x5c); u8(0x24); u8(0xf8); // adc rbx,[rsp-8]
  u8(0x0f); u8(0x92); u8(0xc2); // setc dl
  u8(0x44); u8(0x0f); u8(0xb6); u8(0xca); // movzx r9d,dl
  u8(0x4d); u8(0x01); u8(0xc8); // add r8,r9
  u8(0x49); u8(0x01); u8(0xd8); // add r8,rbx
  u8(0x3d); u32(1);
  u8(0x48); u8(0x11); u8(0x5c); u8(0x24); u8(0xf0); // adc [rsp-16],rbx
  u8(0x0f); u8(0x92); u8(0xc2);
  u8(0x44); u8(0x0f); u8(0xb6); u8(0xca);
  u8(0x4d); u8(0x01); u8(0xc8);
  u8(0x48); u8(0x8b); u8(0x44); u8(0x24); u8(0xf0); // mov rax,[rsp-16]
  u8(0x49); u8(0x01); u8(0xc0); // add r8,rax
  u8(0x3d); u32(1);
  u8(0x48); u8(0x1b); u8(0x5c); u8(0x24); u8(0xf8); // sbb rbx,[rsp-8]
  u8(0x0f); u8(0x92); u8(0xc2);
  u8(0x44); u8(0x0f); u8(0xb6); u8(0xca);
  u8(0x4d); u8(0x01); u8(0xc8);
  u8(0x49); u8(0x01); u8(0xd8);
  u8(0x3d); u32(1);
  u8(0x48); u8(0x19); u8(0x5c); u8(0x24); u8(0xf0); // sbb [rsp-16],rbx
  u8(0x0f); u8(0x92); u8(0xc2);
  u8(0x44); u8(0x0f); u8(0xb6); u8(0xca);
  u8(0x4d); u8(0x01); u8(0xc8);
  u8(0x48); u8(0x8b); u8(0x44); u8(0x24); u8(0xf0);
  u8(0x49); u8(0x01); u8(0xc0);
  u8(0x49); u8(0x83); u8(0xef); u8(1); // sub r15,1
  u8(0x49); u8(0x83); u8(0xff); u8(0); // cmp r15,0
  u8(0x0f); u8(0x85); const jp = b.length; u8(0); u8(0); u8(0); u8(0);
  const d = loopAt - (jp + 4);
  for (let i = 0; i < 4; i++) b[jp + i] = (d >> (8 * i)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7);
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}

// SSE stage 1: MOVUPS/MOVUPD/MOVDQU/LDDQU/MOVAPS/MOVAPD/MOVDQA and PXOR,
// register and 16-byte memory forms. The loop is one hot block.
function sseMemCode(n) {
  const { b, u8, u32, movabs } = codeBuilder();
  movabs(8, 0);
  movabs(15, n);
  u8(0x48); u8(0x83); u8(0xec); u8(0x80); // sub rsp,128
  u8(0x48); u8(0x83); u8(0xe4); u8(0xf0); // and rsp,-16
  movabs(0, 0x1122334455667788n);
  for (const off of [0, 8, 16, 24, 32, 40, 48, 56]) {
    u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(off); // mov [rsp+off],rax
  }
  const loopAt = b.length;
  u8(0xf3); u8(0x0f); u8(0x6f); u8(0x04); u8(0x24); // movdqu xmm0,[rsp]
  u8(0x0f); u8(0x10); u8(0x4c); u8(0x24); u8(0x08); // movups xmm1,[rsp+8]
  u8(0x66); u8(0x0f); u8(0xef); u8(0xc1); // pxor xmm0,xmm1
  u8(0x66); u8(0x0f); u8(0xef); u8(0x44); u8(0x24); u8(0x08); // pxor xmm0,[rsp+8]
  u8(0x0f); u8(0x11); u8(0x44); u8(0x24); u8(0x08); // movups [rsp+8],xmm0
  u8(0x0f); u8(0x28); u8(0x14); u8(0x24); // movaps xmm2,[rsp]
  u8(0x66); u8(0x0f); u8(0x7f); u8(0x14); u8(0x24); // movdqa [rsp],xmm2
  u8(0xf3); u8(0x0f); u8(0x6f); u8(0x1c); u8(0x24); // movdqu xmm3,[rsp]
  u8(0xf3); u8(0x0f); u8(0x7f); u8(0x5c); u8(0x24); u8(0x20); // movdqu [rsp+32],xmm3
  u8(0xf2); u8(0x0f); u8(0xf0); u8(0x64); u8(0x24); u8(0x08); // lddqu xmm4,[rsp+8]
  u8(0x66); u8(0x0f); u8(0x10); u8(0x6c); u8(0x24); u8(0x08); // movupd xmm5,[rsp+8]
  u8(0x66); u8(0x0f); u8(0x28); u8(0x34); u8(0x24); // movapd xmm6,[rsp]
  u8(0x66); u8(0x0f); u8(0x29); u8(0x34); u8(0x24); // movapd [rsp],xmm6
  u8(0x66); u8(0x0f); u8(0x6f); u8(0x3c); u8(0x24); // movdqa xmm7,[rsp]
  u8(0x48); u8(0x8b); u8(0x44); u8(0x24); u8(0x20); // mov rax,[rsp+32]
  u8(0x49); u8(0x01); u8(0xc0); // add r8,rax
  u8(0x49); u8(0x83); u8(0xef); u8(1); // sub r15,1
  u8(0x49); u8(0x83); u8(0xff); u8(0); // cmp r15,0
  u8(0x0f); u8(0x85); const jp = b.length; u8(0); u8(0); u8(0); u8(0);
  const d = loopAt - (jp + 4);
  for (let i = 0; i < 4; i++) b[jp + i] = (d >> (8 * i)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7);
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}

// Aligned MOVAPS with a misaligned address: the JIT must hand back before
// the access, and the interpreter must raise the same fault.
function sseAlignCode(store) {
  const { b, u8, movabs } = codeBuilder();
  u8(0x48); u8(0x83); u8(0xec); u8(0x40); // sub rsp,64
  u8(0x48); u8(0x83); u8(0xe4); u8(0xf0); // and rsp,-16
  if (store) {
    u8(0x0f); u8(0x29); u8(0x44); u8(0x24); u8(0x08); // movaps [rsp+8],xmm0
  } else {
    u8(0x0f); u8(0x28); u8(0x44); u8(0x24); u8(0x08); // movaps xmm0,[rsp+8]
  }
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}

// 16-byte access crossing the 0x411000 page boundary in a fixed RW window.
function sseStraddleCode(n) {
  const { b, u8, movabs } = codeBuilder();
  movabs(8, 0);
  movabs(15, n);
  movabs(11, 0x410ff8n);
  movabs(0, 0x1122334455667788n);
  u8(0x49); u8(0x89); u8(0x03); // mov [r11],rax
  u8(0x49); u8(0x89); u8(0x43); u8(0x08); // mov [r11+8],rax
  const loopAt = b.length;
  u8(0xf3); u8(0x41); u8(0x0f); u8(0x6f); u8(0x03); // movdqu xmm0,[r11]
  u8(0xf3); u8(0x41); u8(0x0f); u8(0x7f); u8(0x03); // movdqu [r11],xmm0
  u8(0x49); u8(0x8b); u8(0x03); // mov rax,[r11]
  u8(0x49); u8(0x01); u8(0xc0); // add r8,rax
  u8(0x49); u8(0x83); u8(0xef); u8(1);
  u8(0x49); u8(0x83); u8(0xff); u8(0);
  u8(0x0f); u8(0x85); const jp = b.length; u8(0); u8(0); u8(0); u8(0);
  const d = loopAt - (jp + 4);
  for (let i = 0; i < 4; i++) b[jp + i] = (d >> (8 * i)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7);
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}

// Store 16 bytes with SSE into a decoded code page (W+X segment), then read
// the first 8 bytes back with a GPR load. The store must hand back and take
// the interpreter/SMC path; the read must see the new data.
function sseCodePageCode() {
  const { b, u8, u32, movabs } = codeBuilder();
  movabs(8, 0);
  movabs(0, 0x1122334455667788n);
  u8(0x48); u8(0x83); u8(0xec); u8(0x20); // sub rsp,32
  u8(0x48); u8(0x83); u8(0xe4); u8(0xf0); // and rsp,-16
  u8(0x48); u8(0x89); u8(0x04); u8(0x24); // mov [rsp],rax
  u8(0x0f); u8(0x10); u8(0x04); u8(0x24); // movups xmm0,[rsp]
  movabs(11, 0x410ff0n);
  u8(0x41); u8(0x0f); u8(0x11); u8(0x03); // movups [r11],xmm0
  u8(0x49); u8(0x8b); u8(0x03); // mov rax,[r11]
  movabs(2, 0x1122334455667788n);
  u8(0x48); u8(0x39); u8(0xd0); // cmp rax,rdx
  u8(0x0f); u8(0x95); u8(0xc2); // setne dl
  u8(0x0f); u8(0xb6); u8(0xfa); // movzx edi,dl
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}

// SSE2 packed integer ALU/compare, register and m128 forms.
function sseIntAluCode(n) {
  const { b, u8, movabs } = codeBuilder();
  movabs(8, 0);
  movabs(15, n);
  u8(0x48); u8(0x83); u8(0xec); u8(0x80);
  u8(0x48); u8(0x83); u8(0xe4); u8(0xf0);
  movabs(0, 0x1122334455667788n);
  for (const off of [0, 8, 16, 24]) { u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(off); }
  u8(0xf3); u8(0x0f); u8(0x6f); u8(0x04); u8(0x24);
  u8(0xf3); u8(0x0f); u8(0x6f); u8(0x4c); u8(0x24); u8(0x10);
  const loop = b.length;
  const bin = (a) => { for (const v of a) u8(v); };
  bin([0x66,0x0f,0xfc,0xc1]); bin([0x66,0x0f,0xfd,0xc1]); bin([0x66,0x0f,0xfe,0xc1]); bin([0x66,0x0f,0xd4,0xc1]);
  bin([0x66,0x0f,0xf8,0xc1]); bin([0x66,0x0f,0xf9,0xc1]); bin([0x66,0x0f,0xfa,0xc1]); bin([0x66,0x0f,0xfb,0xc1]);
  bin([0x66,0x0f,0xdb,0xc1]); bin([0x66,0x0f,0xeb,0xc1]); bin([0x66,0x0f,0xef,0xc1]);
  bin([0x66,0x0f,0x74,0xc1]); bin([0x66,0x0f,0x75,0xc1]); bin([0x66,0x0f,0x76,0xc1]);
  bin([0x66,0x0f,0x64,0xc1]); bin([0x66,0x0f,0x65,0xc1]); bin([0x66,0x0f,0x66,0xc1]);
  bin([0x66,0x0f,0xfc,0x44,0x24,0x10]); bin([0x66,0x0f,0xdb,0x44,0x24,0x10]);
  bin([0x66,0x0f,0x74,0x44,0x24,0x10]);
  u8(0xf3); u8(0x0f); u8(0x7f); u8(0x44); u8(0x24); u8(0x20);
  u8(0x48); u8(0x8b); u8(0x44); u8(0x24); u8(0x20);
  u8(0x49); u8(0x01); u8(0xc0);
  u8(0x49); u8(0x83); u8(0xef); u8(1);
  u8(0x49); u8(0x83); u8(0xff); u8(0);
  u8(0x0f); u8(0x85); const jp = b.length; u8(0); u8(0); u8(0); u8(0);
  const d = loop - (jp + 4);
  for (let i = 0; i < 4; i++) b[jp + i] = (d >> (8 * i)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7);
  movabs(0, 60); u8(0x0f); u8(0x05);
  return b;
}

// Immediate shifts, including counts above the lane width (zero/sign fill).
function sseShiftCode(n) {
  const { b, u8, movabs } = codeBuilder();
  movabs(8, 0);
  movabs(15, n);
  u8(0x48); u8(0x83); u8(0xec); u8(0x40);
  u8(0x48); u8(0x83); u8(0xe4); u8(0xf0);
  movabs(0, 0x1122334455667788n);
  u8(0x48); u8(0x89); u8(0x04); u8(0x24);
  u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(0x08);
  u8(0xf3); u8(0x0f); u8(0x6f); u8(0x04); u8(0x24);
  const loop = b.length;
  const sh = (a) => { for (const v of a) u8(v); };
  sh([0x66,0x0f,0x71,0xf0,0x01]); // psllw 1
  sh([0x66,0x0f,0x71,0xd0,0x02]); // psrlw 2
  sh([0x66,0x0f,0x71,0xe0,0x03]); // psraw 3
  sh([0x66,0x0f,0x72,0xf0,0x01]); // pslld 1
  sh([0x66,0x0f,0x72,0xd0,0x02]); // psrld 2
  sh([0x66,0x0f,0x72,0xe0,0x03]); // psrad 3
  sh([0x66,0x0f,0x73,0xf0,0x01]); // psllq 1
  sh([0x66,0x0f,0x73,0xd0,0x02]); // psrlq 2
  sh([0x66,0x0f,0x71,0xf0,0x14]); // psllw 20 -> 0
  sh([0x66,0x0f,0x71,0xe0,0x14]); // psraw 20 -> sign
  sh([0x66,0x0f,0x72,0xd0,0x28]); // psrld 40 -> 0
  sh([0x66,0x0f,0x72,0xe0,0x28]); // psrad 40 -> sign
  sh([0x66,0x0f,0x73,0xf0,0x46]); // psllq 70 -> 0
  sh([0x66,0x0f,0x73,0xd0,0x46]); // psrlq 70 -> 0
  u8(0xf3); u8(0x0f); u8(0x7f); u8(0x44); u8(0x24); u8(0x10);
  u8(0x48); u8(0x8b); u8(0x44); u8(0x24); u8(0x10);
  u8(0x49); u8(0x01); u8(0xc0);
  u8(0x49); u8(0x83); u8(0xef); u8(1);
  u8(0x49); u8(0x83); u8(0xff); u8(0);
  u8(0x0f); u8(0x85); const jp = b.length; u8(0); u8(0); u8(0); u8(0);
  const d = loop - (jp + 4);
  for (let i = 0; i < 4; i++) b[jp + i] = (d >> (8 * i)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7);
  movabs(0, 60); u8(0x0f); u8(0x05);
  return b;
}

// Unpack and word/dword shuffle forms.
function sseShuffleCode(n) {
  const { b, u8, movabs } = codeBuilder();
  movabs(8, 0);
  movabs(15, n);
  u8(0x48); u8(0x83); u8(0xec); u8(0x80);
  u8(0x48); u8(0x83); u8(0xe4); u8(0xf0);
  movabs(0, 0x1122334455667788n);
  for (const off of [0, 8, 16, 24]) { u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(off); }
  u8(0xf3); u8(0x0f); u8(0x6f); u8(0x04); u8(0x24);
  u8(0xf3); u8(0x0f); u8(0x6f); u8(0x4c); u8(0x24); u8(0x10);
  const loop = b.length;
  const sh = (a) => { for (const v of a) u8(v); };
  sh([0x66,0x0f,0x60,0xc1]); sh([0x66,0x0f,0x61,0xc1]); sh([0x66,0x0f,0x62,0xc1]); sh([0x66,0x0f,0x6c,0xc1]);
  sh([0x66,0x0f,0x68,0xc1]); sh([0x66,0x0f,0x69,0xc1]); sh([0x66,0x0f,0x6a,0xc1]); sh([0x66,0x0f,0x6d,0xc1]);
  sh([0x66,0x0f,0x70,0xc0,0x1b]);
  sh([0xf2,0x0f,0x70,0xc0,0x1b]);
  sh([0xf3,0x0f,0x70,0xc0,0x1b]);
  u8(0xf3); u8(0x0f); u8(0x7f); u8(0x44); u8(0x24); u8(0x20);
  u8(0x48); u8(0x8b); u8(0x44); u8(0x24); u8(0x20);
  u8(0x49); u8(0x01); u8(0xc0);
  u8(0x49); u8(0x83); u8(0xef); u8(1);
  u8(0x49); u8(0x83); u8(0xff); u8(0);
  u8(0x0f); u8(0x85); const jp = b.length; u8(0); u8(0); u8(0); u8(0);
  const d = loop - (jp + 4);
  for (let i = 0; i < 4; i++) b[jp + i] = (d >> (8 * i)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7);
  movabs(0, 60); u8(0x0f); u8(0x05);
  return b;
}

// MOVSS/MOVSD load/store and register merges.
function sseScalarCode() {
  const { b, u8, movabs } = codeBuilder();
  movabs(8, 0);
  u8(0x48); u8(0x83); u8(0xec); u8(0x40);
  u8(0x48); u8(0x83); u8(0xe4); u8(0xf0);
  movabs(0, 0x1122334455667788n);
  u8(0x48); u8(0x89); u8(0x04); u8(0x24);
  u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(0x08);
  u8(0xf3); u8(0x0f); u8(0x10); u8(0x04); u8(0x24); // movss xmm0,[rsp]
  u8(0xf2); u8(0x0f); u8(0x10); u8(0x0c); u8(0x24); // movsd xmm1,[rsp]
  u8(0xf3); u8(0x0f,0x11); u8(0x44); u8(0x24); u8(0x10); // movss [rsp+16],xmm0
  u8(0xf2); u8(0x0f,0x11); u8(0x4c); u8(0x24); u8(0x18); // movsd [rsp+24],xmm1
  u8(0xf3); u8(0x0f,0x10); u8(0xd0); // movss xmm2,xmm0
  u8(0xf2); u8(0x0f,0x10); u8(0xd9); // movsd xmm3,xmm1
  u8(0xf3); u8(0x0f,0x6f); u8(0x24); u8(0x24); // movdqu xmm4,[rsp]
  u8(0xf3); u8(0x0f,0x10); u8(0xe0); // movss xmm4,xmm0 (merge)
  u8(0xf2); u8(0x0f,0x10); u8(0xe9); // movsd xmm5,xmm1 (merge)
  u8(0xf3); u8(0x0f,0x11); u8(0xc8); // movss xmm1,xmm0 (store-reg merge)
  u8(0xf3); u8(0x0f,0x7f); u8(0x64); u8(0x24); u8(0x20); // movdqu [rsp+32],xmm4
  u8(0x48); u8(0x8b); u8(0x44); u8(0x24); u8(0x20);
  u8(0x49); u8(0x01); u8(0xc0);
  u8(0xf3); u8(0x0f,0x7f); u8(0x5c); u8(0x24); u8(0x20); // movdqu [rsp+32],xmm3
  u8(0x48); u8(0x8b); u8(0x44); u8(0x24); u8(0x20);
  u8(0x49); u8(0x01); u8(0xc0);
  u8(0x4c); u8(0x89); u8(0xc7);
  movabs(0, 60); u8(0x0f); u8(0x05);
  return b;
}

// Register-count shifts, including counts at/above the lane width.
function sseRShiftCode(n) {
  const { b, u8, movabs } = codeBuilder();
  movabs(8, 0); movabs(15, n);
  u8(0x48); u8(0x83); u8(0xec); u8(0x80);
  u8(0x48); u8(0x83); u8(0xe4); u8(0xf0);
  movabs(0, 0x1122334455667788n);
  u8(0x48); u8(0x89); u8(0x04); u8(0x24);
  u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(0x08);
  for (const [off, v] of [[16, 3], [32, 17], [48, 33], [64, 65]]) {
    movabs(0, BigInt(v)); u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(off);
  }
  u8(0xf3); u8(0x0f); u8(0x6f); u8(0x04); u8(0x24);
  const loop = b.length;
  const sh = (a) => { for (const v of a) u8(v); };
  u8(0xf3); u8(0x0f); u8(0x6f); u8(0x4c); u8(0x24); u8(0x10); // xmm1 = count 3
  sh([0x66,0x0f,0xf1,0xc1]); sh([0x66,0x0f,0xd2,0xc1]); sh([0x66,0x0f,0xe1,0xc1]);
  sh([0x66,0x0f,0xf3,0xc1]); sh([0x66,0x0f,0xd1,0xc1]); sh([0x66,0x0f,0xe2,0xc1]);
  u8(0xf3); u8(0x0f); u8(0x6f); u8(0x4c); u8(0x24); u8(0x20); // count 17
  sh([0x66,0x0f,0xf1,0xc1]); sh([0x66,0x0f,0xe1,0xc1]); sh([0x66,0x0f,0xd1,0xc1]);
  u8(0xf3); u8(0x0f); u8(0x6f); u8(0x4c); u8(0x24); u8(0x30); // count 33
  sh([0x66,0x0f,0xd2,0xc1]); sh([0x66,0x0f,0xe2,0xc1]);
  u8(0xf3); u8(0x0f); u8(0x6f); u8(0x4c); u8(0x24); u8(0x40); // count 65
  sh([0x66,0x0f,0xf3,0xc1]);
  u8(0xf3); u8(0x0f); u8(0x7f); u8(0x44); u8(0x24); u8(0x50);
  u8(0x48); u8(0x8b); u8(0x44); u8(0x24); u8(0x50);
  u8(0x49); u8(0x01); u8(0xc0);
  u8(0x49); u8(0x83); u8(0xef); u8(1);
  u8(0x49); u8(0x83); u8(0xff); u8(0);
  u8(0x0f); u8(0x85); const jp = b.length; u8(0); u8(0); u8(0); u8(0);
  const d = loop - (jp + 4);
  for (let i = 0; i < 4; i++) b[jp + i] = (d >> (8 * i)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7);
  movabs(0, 60); u8(0x0f); u8(0x05);
  return b;
}

// Min/max and saturating packed add/sub, register and m128.
function sseAluExtCode(n) {
  const { b, u8, movabs } = codeBuilder();
  movabs(8, 0); movabs(15, n);
  u8(0x48); u8(0x83); u8(0xec); u8(0x80);
  u8(0x48); u8(0x83); u8(0xe4); u8(0xf0);
  movabs(0, 0x80007fff80007fffn);
  u8(0x48); u8(0x89); u8(0x04); u8(0x24);
  u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(0x08);
  movabs(0, 0x7f0180fe7f0280fdn);
  u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(0x10);
  u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(0x18);
  u8(0xf3); u8(0x0f); u8(0x6f); u8(0x04); u8(0x24);
  u8(0xf3); u8(0x0f); u8(0x6f); u8(0x4c); u8(0x24); u8(0x10);
  const loop = b.length;
  const sh = (a) => { for (const v of a) u8(v); };
  sh([0x66,0x0f,0xda,0xc1]); sh([0x66,0x0f,0xde,0xc1]);
  sh([0x66,0x0f,0xea,0xc1]); sh([0x66,0x0f,0xee,0xc1]);
  sh([0x66,0x0f,0xdc,0xc1]); sh([0x66,0x0f,0xed,0xc1]);
  sh([0x66,0x0f,0xd8,0xc1]); sh([0x66,0x0f,0xe9,0xc1]);
  sh([0x66,0x0f,0xda,0x44,0x24,0x10]); sh([0x66,0x0f,0xed,0x44,0x24,0x10]);
  u8(0xf3); u8(0x0f); u8(0x7f); u8(0x44); u8(0x24); u8(0x20);
  u8(0x48); u8(0x8b); u8(0x44); u8(0x24); u8(0x20);
  u8(0x49); u8(0x01); u8(0xc0);
  u8(0x49); u8(0x83); u8(0xef); u8(1);
  u8(0x49); u8(0x83); u8(0xff); u8(0);
  u8(0x0f); u8(0x85); const jp = b.length; u8(0); u8(0); u8(0); u8(0);
  const d = loop - (jp + 4);
  for (let i = 0; i < 4; i++) b[jp + i] = (d >> (8 * i)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7);
  movabs(0, 60); u8(0x0f); u8(0x05);
  return b;
}

// PACK and multiply families (including pmaddwd overflow and pmuludq).
function ssePackMulCode(n, kind = 0) {
  const { b, u8, movabs } = codeBuilder();
  movabs(8, 0); movabs(15, n);
  u8(0x48); u8(0x83); u8(0xec); u8(0x80);
  u8(0x48); u8(0x83); u8(0xe4); u8(0xf0);
  movabs(0, 0x80007fff80007fffn);
  u8(0x48); u8(0x89); u8(0x04); u8(0x24);
  u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(0x08);
  movabs(0, 0x0002000100040003n);
  u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(0x10);
  u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(0x18);
  u8(0xf3); u8(0x0f); u8(0x6f); u8(0x04); u8(0x24);
  u8(0xf3); u8(0x0f); u8(0x6f); u8(0x4c); u8(0x24); u8(0x10);
  const loop = b.length;
  const sh = (a) => { for (const v of a) u8(v); };
  if (kind === 0 || kind === 1 || kind === 3) sh([0x66,0x0f,0x63,0xc1]); // packsswb
  if (kind === 0 || kind === 1 || kind === 4) sh([0x66,0x0f,0x67,0xc1]); // packuswb
  if (kind === 0 || kind === 1 || kind === 5) sh([0x66,0x0f,0x6b,0xc1]); // packssdw
  if (kind === 0 || kind === 1 || kind === 6) sh([0x66,0x0f,0x38,0x2b,0xc1]); // packusdw
  if (kind === 0 || kind === 2) {
    sh([0x66,0x0f,0xd5,0xc1]); // pmullw
    sh([0x66,0x0f,0xf4,0xc1]); // pmuludq
    sh([0x66,0x0f,0xf5,0xc1]); // pmaddwd
  }
  u8(0xf3); u8(0x0f); u8(0x7f); u8(0x44); u8(0x24); u8(0x20);
  u8(0x48); u8(0x8b); u8(0x44); u8(0x24); u8(0x20);
  u8(0x49); u8(0x01); u8(0xc0);
  u8(0x49); u8(0x83); u8(0xef); u8(1);
  u8(0x49); u8(0x83); u8(0xff); u8(0);
  u8(0x0f); u8(0x85); const jp = b.length; u8(0); u8(0); u8(0); u8(0);
  const d = loop - (jp + 4);
  for (let i = 0; i < 4; i++) b[jp + i] = (d >> (8 * i)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7);
  movabs(0, 60); u8(0x0f); u8(0x05);
  return b;
}

// PSHUFB with high-bit zeroing and indices above 15.
function ssePshufbCode(n) {
  const { b, u8, movabs } = codeBuilder();
  movabs(8, 0); movabs(15, n);
  u8(0x48); u8(0x83); u8(0xec); u8(0x80);
  u8(0x48); u8(0x83); u8(0xe4); u8(0xf0);
  movabs(0, 0x1122334455667788n);
  u8(0x48); u8(0x89); u8(0x04); u8(0x24);
  u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(0x08);
  // mask bytes: 03 02 01 00 80 84 8f 0f 10 1f 20 7f 05 06 07 08
  movabs(0, 0x0f8f848000010203n);
  u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(0x10);
  movabs(0, 0x080706057f201f10n);
  u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(0x18);
  u8(0xf3); u8(0x0f); u8(0x6f); u8(0x04); u8(0x24);
  u8(0xf3); u8(0x0f); u8(0x6f); u8(0x4c); u8(0x24); u8(0x10);
  const loop = b.length;
  u8(0x66); u8(0x0f); u8(0x38); u8(0x00); u8(0xc1); // pshufb xmm0,xmm1
  u8(0x66); u8(0x0f); u8(0x38); u8(0x00); u8(0x44); u8(0x24); u8(0x10); // pshufb xmm0,[rsp+16]
  u8(0xf3); u8(0x0f); u8(0x7f); u8(0x44); u8(0x24); u8(0x20);
  u8(0x48); u8(0x8b); u8(0x44); u8(0x24); u8(0x20);
  u8(0x49); u8(0x01); u8(0xc0);
  u8(0x49); u8(0x83); u8(0xef); u8(1);
  u8(0x49); u8(0x83); u8(0xff); u8(0);
  u8(0x0f); u8(0x85); const jp = b.length; u8(0); u8(0); u8(0); u8(0);
  const d = loop - (jp + 4);
  for (let i = 0; i < 4; i++) b[jp + i] = (d >> (8 * i)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7);
  movabs(0, 60); u8(0x0f); u8(0x05);
  return b;
}

// Predicate-only flag cases: SETcc/CMOVcc followed by a full flag writer,
// and a forward JZ whose both successors begin with full flag writers.
function flagSafeCode(n) {
  const { b, u8, u32, movabs } = codeBuilder();
  movabs(0, 0);
  movabs(15, n);
  u8(0x31); u8(0xc0); // xor eax,eax
  const loopAt = b.length;
  u8(0x83); u8(0xf8); u8(0x00); // cmp eax,0
  u8(0x0f); u8(0x94); u8(0xc2); // setz dl
  u8(0x49); u8(0x01); u8(0xd0); // add r8,rdx
  u8(0x83); u8(0xf8); u8(0x00); // cmp eax,0
  u8(0x48); u8(0x0f); u8(0x44); u8(0xd9); // cmovz rbx,rcx
  u8(0x49); u8(0x01); u8(0xd8); // add r8,rbx
  // forward JZ; both successors start with ADDs
  u8(0x83); u8(0xf8); u8(0x00); // cmp eax,0
  u8(0x74); const jp = b.length; u8(0); // jz target
  u8(0x49); u8(0x83); u8(0xc0); u8(1); // add r8,1
  u8(0xeb); const jp2 = b.length; u8(0); // jmp join
  const target = b.length;
  b[jp] = (target - (jp + 1)) & 0xff;
  u8(0x49); u8(0x83); u8(0xc0); u8(3); // add r8,3
  const joinAt = b.length;
  b[jp2] = (joinAt - (jp2 + 1)) & 0xff;
  u8(0x49); u8(0x83); u8(0xef); u8(1); // sub r15,1
  u8(0x49); u8(0x83); u8(0xff); u8(0); // cmp r15,0
  u8(0x0f); u8(0x85); const bp = b.length; u8(0); u8(0); u8(0); u8(0);
  const bd = loopAt - (bp + 4);
  for (let i = 0; i < 4; i++) b[bp + i] = (bd >> (8 * i)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7);
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}

// PUSHF after a CMP: the unsupported instruction hands back; the flags the
// interpreter pushes must be the materialised CMP flags.
function pushfCode(n) {
  const { b, u8, movabs } = codeBuilder();
  movabs(0, 0);
  movabs(15, n);
  const loopAt = b.length;
  u8(0x31); u8(0xc0); // xor eax,eax
  u8(0x83); u8(0xf8); u8(0x00); // cmp eax,0
  u8(0x9c); // pushf
  u8(0x5a); // pop rdx
  u8(0x83); u8(0xe2); u8(0x40); // and edx,0x40
  u8(0xc1); u8(0xea); u8(0x06); // shr edx,6
  u8(0x49); u8(0x01); u8(0xd0); // add r8,rdx
  u8(0x49); u8(0x83); u8(0xef); u8(1);
  u8(0x49); u8(0x83); u8(0xff); u8(0);
  u8(0x0f); u8(0x85); const jp = b.length; u8(0); u8(0); u8(0); u8(0);
  const d = loopAt - (jp + 4);
  for (let i = 0; i < 4; i++) b[jp + i] = (d >> (8 * i)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7);
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}

// A direct jmp whose target block is hot: the jmp falls through into the
// checked linked successor, so the two-block loop runs in one module.
function jmpChainCode(n) {
  const { b, u8, u32, movabs } = codeBuilder();
  movabs(0, 0);
  movabs(15, n);
  const loopAt = b.length;
  u8(0x48); u8(0x83); u8(0xc0); u8(1); // add rax,1
  u8(0xe9); const jp = b.length; u8(0); u8(0); u8(0); u8(0); // jmp rel32 target
  const target = b.length;
  const d = target - (jp + 4);
  for (let i = 0; i < 4; i++) b[jp + i] = (d >> (8 * i)) & 0xff;
  u8(0x49); u8(0x83); u8(0xef); u8(1); // sub r15,1
  u8(0x49); u8(0x83); u8(0xff); u8(0); // cmp r15,0
  u8(0x0f); u8(0x85); const bp = b.length; u8(0); u8(0); u8(0); u8(0);
  const bd = loopAt - (bp + 4);
  for (let i = 0; i < 4; i++) b[bp + i] = (bd >> (8 * i)) & 0xff;
  u8(0x48); u8(0x89); u8(0xc7); // mov rdi,rax
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}

// A linked callee with its own branchy loop (push rbp; rbx=3; add rax;
// sub/cmp/jne; leave; ret), called N times.
const callBranchPerIter = 21;
function callBranchCode(n) {
  const { b, u8, u32, u64, movabs } = codeBuilder();
  movabs(0, 0);
  movabs(15, n);
  const loopAt = b.length;
  u8(0xe8); const callDisp = b.length; u8(0); u8(0); u8(0); u8(0);
  u8(0x49); u8(0x83); u8(0xef); u8(1); // sub r15,1
  u8(0x49); u8(0x83); u8(0xff); u8(0); // cmp r15,0
  u8(0x75); const jp = b.length; u8(0);
  b[jp] = (loopAt - (jp + 1)) & 0xff;
  u8(0x48); u8(0x89); u8(0xc7); // mov rdi,rax
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  const funcAt = b.length;
  u8(0x55); // push rbp
  u8(0x48); u8(0x89); u8(0xe5); // mov rbp,rsp
  u8(0x48); u8(0xc7); u8(0xc3); u32(3); // mov rbx,3
  const flAt = b.length;
  u8(0x48); u8(0x83); u8(0xc0); u8(1); // add rax,1
  u8(0x48); u8(0x83); u8(0xeb); u8(1); // sub rbx,1
  u8(0x48); u8(0x83); u8(0xfb); u8(0); // cmp rbx,0
  u8(0x75); const flp = b.length; u8(0);
  b[flp] = (flAt - (flp + 1)) & 0xff;
  u8(0xc9); // leave
  u8(0xc3); // ret
  const d = funcAt - (callDisp + 4);
  for (let i = 0; i < 4; i++) b[callDisp + i] = (d >> (8 * i)) & 0xff;
  return b;
}

// CMPXCHG 64-bit register, 64-bit memory and 32-bit register, equal and
// not-equal paths; SETZ folds ZF into the checksum.
function cmpxchgCode(n) {
  const { b, u8, u32, u64, movabs } = codeBuilder();
  movabs(8, 0);
  movabs(15, n);
  const loopAt = b.length;
  const ins = [
    [0x48,0xc7,0xc0,0x05,0x00,0x00,0x00], // mov rax,5
    [0x48,0xc7,0xc3,0x05,0x00,0x00,0x00], // mov rbx,5
    [0x48,0xc7,0xc1,0x07,0x00,0x00,0x00], // mov rcx,7
    [0x48,0x0f,0xb1,0xcb], // cmpxchg rbx,rcx (equal)
    [0x0f,0x94,0xc2], // setz dl
    [0x49,0x01,0xd0], // add r8,rdx
    [0x48,0xc7,0xc3,0x06,0x00,0x00,0x00], // mov rbx,6
    [0x48,0x0f,0xb1,0xcb], // cmpxchg rbx,rcx (not equal)
    [0x0f,0x94,0xc2], // setz dl
    [0x49,0x01,0xd0], // add r8,rdx
    [0x49,0x01,0xd8], // add r8,rbx
    [0x49,0x01,0xc0], // add r8,rax
    [0x48,0xc7,0xc0,0x11,0x00,0x00,0x00], // mov rax,0x11
    [0x48,0x89,0x44,0x24,0xf8], // mov [rsp-8],rax
    [0x48,0xc7,0xc1,0x22,0x00,0x00,0x00], // mov rcx,0x22
    [0x48,0x0f,0xb1,0x4c,0x24,0xf8], // cmpxchg [rsp-8],rcx (equal)
    [0x0f,0x94,0xc2], // setz dl
    [0x49,0x01,0xd0], // add r8,rdx
    [0x48,0xc7,0xc0,0x11,0x00,0x00,0x00], // mov rax,0x11
    [0x48,0x0f,0xb1,0x4c,0x24,0xf8], // cmpxchg [rsp-8],rcx (not equal)
    [0x0f,0x94,0xc2], // setz dl
    [0x49,0x01,0xd0], // add r8,rdx
    [0x49,0x01,0xc0], // add r8,rax
    [0xb8,0x05,0x00,0x00,0x00], // mov eax,5
    [0xbb,0x05,0x00,0x00,0x00], // mov ebx,5
    [0xb9,0x07,0x00,0x00,0x00], // mov ecx,7
    [0x0f,0xb1,0xcb], // cmpxchg ebx,ecx (equal)
    [0x0f,0x94,0xc2], // setz dl
    [0x49,0x01,0xd0], // add r8,rdx
    [0x49,0x01,0xd8], // add r8,rbx
    [0x49,0x83,0xef,0x01], // sub r15,1
    [0x49,0x83,0xff,0x00], // cmp r15,0
    [0x0f,0x85,0x00,0x00,0x00,0x00], // jne rel32 loop (patched)
  ];
  for (const x of ins) for (const v of x) u8(v);
  const jp = b.length - 4;
  const d = loopAt - (jp + 4);
  for (let i = 0; i < 4; i++) b[jp + i] = (d >> (8 * i)) & 0xff;
  u8(0x4c); u8(0x89); u8(0xc7); // mov rdi,r8
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}

async function measure(name, code, expectedStatus, expectedInsns, opts = {}) {
  const path = join(prefix, "x86_64", `jitloop-${name}.elf`);
  await writeFile(path, elfFromCode(code, opts.elf));
  const interp = await runWasm(path, { jit: false, flags: 1 });
  const jitted = await runWasm(path, { jit: true, flags: 1, eager: opts.eager ?? true, scalar: opts.scalar });
  const stat = (s, key) => {
    const m = s.match(new RegExp(`${key}=([0-9]+)`));
    return m ? Number(m[1]) : 0;
  };
  const interpInsn = stat(interp.err, "instret");
  const jitInsn = stat(jitted.err, "instret");
  const share = jitted.stats
    ? (100 * Number(jitted.stats.compiled_insns) / Number(jitted.stats.compiled_insns + jitted.stats.interpreted_insns)).toFixed(1)
    : "?";
  console.log(`${name}: expected=${expectedInsns === null ? "interpreter" : expectedInsns.toLocaleString()} insns, status ${expectedStatus ?? "interpreter"}`);
  console.log(`  interpreter: status=${interp.status} insns=${interpInsn.toLocaleString()} ${interp.ms.toFixed(0)}ms (${(interpInsn / interp.ms / 1000).toFixed(1)} MIPS)`);
  console.log(`  jit:         status=${jitted.status} insns=${jitInsn.toLocaleString()} ${jitted.ms.toFixed(0)}ms (${(jitInsn / jitted.ms / 1000).toFixed(1)} MIPS), ${share}% compiled, ${jitted.jit.compiles} compiles`);
  if (opts.printStats && jitted.stats) {
    console.log(`  stats: modules=${jitted.stats.modules} translated=${jitted.stats.translated_insns} hb(prefix/read/write/code)=${jitted.stats.hb_prefix}/${jitted.stats.hb_read}/${jitted.stats.hb_write}/${jitted.stats.hb_code} stops(irq/budget)=${jitted.stats.stops_irq}/${jitted.stats.stops_budget} links=${jitted.stats.links}`);
  }
  const wantStatus = expectedStatus ?? interp.status;
  const ok =
    (expectedStatus === null || interp.status === expectedStatus) &&
    jitted.status === wantStatus &&
    (expectedInsns === null || interpInsn === expectedInsns) &&
    jitInsn === interpInsn &&
    jitted.jit.compiles > 0 &&
    jitted.jit.errors.length === 0;
  if (!ok) {
    console.error(`x86_64-jit ${name}: FAILED (interp status=${interp.status}, jit status=${jitted.status}, interp insns=${interpInsn}, jit insns=${jitInsn}, errors=${jitted.jit.errors.join("; ")})`);
    failed++;
  } else {
    console.log(`x86_64-jit ${name}: ok, jit is ${(interp.ms / jitted.ms).toFixed(2)}x faster`);
  }
}

const N = 20_000_001;
await measure("jne", loopCode(N, 0x75), N & 0xff, 2 + 6 * N + 3);
await measure("jg", loopCode(N, 0x7f), N & 0xff, 2 + 6 * N + 3);
await measure("mix", mixCode(2_000_001), null, 7 + mixBody * 2_000_001, { printStats: true });
await measure("call", callCode(5_000_001), 5_000_001 & 0xff, 5 + callPerIter * 5_000_001, { eager: false, printStats: true });
await measure("imul", imulCode(), null, null, { printStats: true });
await measure("bits", bitsCode(), null, null, { printStats: true });
await measure("rot", rotCode(200_000), null, 7 + rotBody * 200_000, { printStats: true });
await measure("shiftzero", shiftZeroCode(1_000_001), null, null, { printStats: true });
await measure("carry", carryCode(1_000_001), null, null, { printStats: true });
await measure("carrymem", carryMemCode(200_001), null, null, { printStats: true });
await measure("flagsafe", flagSafeCode(1_000_001), null, null, { printStats: true });
await measure("pushf", pushfCode(1_000_001), null, null, { printStats: true });
await measure("callind", callIndCode(5_000_001), 5_000_001 & 0xff, 6 + 9 * 5_000_001, { printStats: true });
await measure("smallshift", smallShiftCode(500_000), null, 6 + smallBody * 500_000, { printStats: true });
await measure("shiftflags", shiftFlagsCode(1_000_001), null, null, { printStats: true });
await measure("callbranch", callBranchCode(2_000_001), null, 5 + callBranchPerIter * 2_000_001, { eager: false, printStats: true });
await measure("jmpchain", jmpChainCode(2_000_001), null, null, { printStats: true });
await measure("cmpxchg", cmpxchgCode(100_000), null, null, { printStats: true });
await measure("ssemem", sseMemCode(200_001), null, null, { printStats: true });
await measure("ssealignload", sseAlignCode(false), null, null, { printStats: true });
await measure("ssealignstore", sseAlignCode(true), null, null, { printStats: true });
await measure("ssestraddle", sseStraddleCode(100_001), null, null, {
  elf: { data: new Uint8Array(0x2000) },
  printStats: true,
});
await measure("ssecodepage", sseCodePageCode(), null, null, {
  elf: { base: 0x410000, flags: 7, size: 0x1000 },
  printStats: true,
});
await measure("ssealu", sseIntAluCode(200_001), null, null, { printStats: true });
await measure("sseshift", sseShiftCode(200_001), null, null, { printStats: true });
await measure("sseshuf", sseShuffleCode(200_001), null, null, { printStats: true });
await measure("ssescalar", sseScalarCode(), null, null, { printStats: true });
await measure("ssershift", sseRShiftCode(200_001), null, null, { printStats: true });
await measure("ssealuext", sseAluExtCode(200_001), null, null, { printStats: true });
await measure("ssemulonly", ssePackMulCode(200_001, 2), null, null, { printStats: true });
await measure("ssepacksswb", ssePackMulCode(200_001, 3), null, null, { printStats: true });
await measure("ssepackuswb", ssePackMulCode(200_001, 4), null, null, { printStats: true });
await measure("ssepackssdw", ssePackMulCode(200_001, 5), null, null, { printStats: true });
await measure("ssepackusdw", ssePackMulCode(200_001, 6), null, null, { printStats: true });
await measure("ssepshufb", ssePshufbCode(200_001), null, null, { printStats: true });

// Stage 3 readiness: a self-contained v128 module compiled through the same
// host path. It declares one v128 local and uses v128.const/xor/extract.
async function simdProbe() {
  const host = createJitHost({ available: true, eager: true, table: true });
  const imports = {
    env: { host_write: () => {}, host_now_ns: () => Number(process.hrtime.bigint()) },
    unkernel: host.imports,
  };
  const instance = await WebAssembly.instantiate(module, imports);
  host.attach(instance.exports);
  const p = instance.exports.x86_jit_simd_probe;
  return p ? Number(p()) : null;
}
const sp = await simdProbe();
if (sp === null) {
  console.log("x86_64-jit simd probe: no export");
} else if (sp === 0x11223344) {
  console.log("x86_64-jit simd probe: ok (v128 local declared and used)");
} else if (sp === 0) {
  console.log("x86_64-jit simd probe: skipped (host cap_simd off)");
} else {
  console.error(`x86_64-jit simd probe: FAILED (0x${sp.toString(16)})`);
  failed++;
}

// Scalar op with a memory operand that crosses a 4 KiB page boundary: the
// JIT must hand back before the load, so the interpreter completes it (or
// raises the exact fault if the next page is unmapped) without committing
// the destination XMM or MXCSR in compiled code.
function sseScalarStraddleCode() {
  const { b, u8, movabs } = codeBuilder();
  movabs(8, 0);
  movabs(11, 0x410fffn);
  movabs(0, 0x3f800000n); // 1.0f
  u8(0x49); u8(0x89); u8(0x43); u8(0xf8); // mov [r11-8],rax
  u8(0xf3); u8(0x41); u8(0x0f); u8(0x10); u8(0x43); u8(0xf8); // movss xmm0,[r11-8]
  u8(0xf3); u8(0x41); u8(0x0f); u8(0x59); u8(0xc1); // mulss xmm0,xmm1 (upper state)
  u8(0xf3); u8(0x41); u8(0x0f); u8(0x58); u8(0x03); // addss xmm0,[r11] -> straddle
  u8(0xf3); u8(0x41); u8(0x0f); u8(0x11); u8(0x43); u8(0xf8); // movss [r11-8],xmm0
  u8(0x49); u8(0x8b); u8(0x43); u8(0xf8); // mov rax,[r11-8]
  u8(0x48); u8(0x89); u8(0xc7); // mov rdi,rax
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}
await measure("ssescalarstraddle", sseScalarStraddleCode(), null, null, {
  elf: { data: new Uint8Array(0x2000) },
  scalar: true,
  printStats: true,
});

// Shared-epilogue regression: a conditional branch whose untaken path
// loads XMM0, so the module's mask has XMM0 written but not read. On the
// taken path the epilogue must not store an uninitialized local over the
// guest's XMM0. The setup and the observation are separated from the jcc
// block by unsupported `rdtsc` instructions.
function sseUntakenXmmCode() {
  const { b, u8, u32 } = codeBuilder();
  const base = 0x401000;
  const dataAddr = 0x410000;
  const movssLoad = () => {
    const at = b.length;
    u8(0xf3); u8(0x0f); u8(0x10); u8(0x05); // movss xmm0,[rip+disp]
    u32(dataAddr - (base + at + 8));
  };
  u8(0x48); u8(0x83); u8(0xec); u8(0x10); // sub rsp,16
  movssLoad(); // xmm0 = 1.5f
  u8(0x0f); u8(0x31); // rdtsc: ends the setup block
  u8(0x31); u8(0xc9); // xor ecx,ecx
  u8(0xff); u8(0xc1); // inc ecx
  for (let i = 0; i < 20; i++) u8(0x90); // push the jcc past the block window
  u8(0x0f); u8(0x85); // jne .Lskip
  const jp = b.length;
  u8(0); u8(0); u8(0); u8(0);
  movssLoad(); // untaken write-only load
  const skip = b.length;
  const d = skip - (jp + 4);
  for (let i = 0; i < 4; i++) b[jp + i] = (d >> (8 * i)) & 0xff;
  u8(0x90); u8(0x90);
  u8(0x0f); u8(0x31); // rdtsc: ends the jcc block
  u8(0xf3); u8(0x0f); u8(0x11); u8(0x44); u8(0x24); u8(0xf8); // movss [rsp-8],xmm0
  u8(0x8b); u8(0x44); u8(0x24); u8(0xf8); // mov eax,[rsp-8]
  u8(0xc1); u8(0xe8); u8(0x10); // shr eax,16
  u8(0x89); u8(0xc7); // mov edi,eax
  u8(0xb8); u32(60); // mov eax,60
  u8(0x0f); u8(0x05); // syscall
  return b;
}
const xmmConst = new Uint8Array(0x1000);
new DataView(xmmConst.buffer).setUint32(0, 0x3fc00000, true); // 1.5f
await measure("sseuntakenxmm", sseUntakenXmmCode(), 0xc0, null, {
  elf: { data: xmmConst },
  printStats: true,
});

// Non-truncating CVTSS2SI must use MXCSR.RC. RDN(-2.5) is -3; the old
// tier used roundEven and returned -2, so this pinpoints the rounding.
function cvtRdnCode() {
  const { b, u8, movabs } = codeBuilder();
  u8(0x48); u8(0x83); u8(0xec); u8(0x10); // sub rsp,16
  movabs(0, 0xc0200000n); // rax = -2.5f
  u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(0xf8); // mov [rsp-8],rax
  u8(0xf3); u8(0x0f); u8(0x10); u8(0x44); u8(0x24); u8(0xf8); // movss xmm0,[rsp-8]
  u8(0xc7); u8(0x44); u8(0x24); u8(0xf4); u8(0x80); u8(0x3f); u8(0x00); u8(0x00); // [rsp-12]=0x3f80 (RDN)
  u8(0x0f); u8(0xae); u8(0x54); u8(0x24); u8(0xf4); // ldmxcsr [rsp-12]
  u8(0xf3); u8(0x0f); u8(0x2d); u8(0xc0); // cvtss2si eax,xmm0
  u8(0x89); u8(0xc7); // mov edi,eax
  u8(0xb8); u8(60); u8(0); u8(0); u8(0); // mov eax,60
  u8(0x0f); u8(0x05); // syscall
  return b;
}
await measure("cvtss2si-rdn", cvtRdnCode(), 0xfd, null, { printStats: true });

// SSE4.1 PMOVZXBD memory operand crossing a 4 KiB page boundary: the
// narrow 4-byte read must hand back rather than over-read 16 bytes.
function sse4StraddleCode() {
  const { b, u8, movabs } = codeBuilder();
  movabs(11, 0x410fffn);
  u8(0x66); u8(0x41); u8(0x0f); u8(0x38); u8(0x31); u8(0x03); // pmovzxbd xmm0,[r11]
  u8(0x66); u8(0x0f); u8(0x7e); u8(0xc0); // movd eax,xmm0
  u8(0x89); u8(0xc7); // mov edi,eax
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}
const sse4Data = new Uint8Array(0x2000);
sse4Data[0xfff] = 0x42;
await measure("sse4straddle", sse4StraddleCode(), 0x42, null, {
  elf: { data: sse4Data },
  printStats: true,
});

// PTEST full-RFLAGS check: ZF/CF are set from the AND/ANDN vectors and
// OF/SF/AF/PF are cleared; pushfq makes the low byte (plus the reserved
// bit 1) the exit status.
function sse4PtestCode() {
  const { b, u8, movabs } = codeBuilder();
  movabs(11, 0x410000n);
  u8(0xf3); u8(0x41); u8(0x0f); u8(0x6f); u8(0x03); // movdqu xmm0,[r11]
  u8(0xf3); u8(0x41); u8(0x0f); u8(0x6f); u8(0x4b); u8(0x10); // movdqu xmm1,[r11+16]
  u8(0x66); u8(0x0f); u8(0x38); u8(0x17); u8(0xc1); // ptest xmm0,xmm1
  u8(0x9c); // pushfq
  u8(0x58); // pop rax
  u8(0x89); u8(0xc7); // mov edi,eax
  movabs(0, 60);
  u8(0x0f); u8(0x05);
  return b;
}
function ptestData(a16, b16) {
  const d = new Uint8Array(0x1000);
  d.set(a16, 0);
  d.set(b16, 16);
  return d;
}
const z16 = new Uint8Array(16);
const f16 = new Uint8Array(16).fill(0xff);
const mixa = new Uint8Array(16); mixa[0] = 0xff; mixa[1] = 0x00;
const mixb = new Uint8Array(16); mixb[0] = 0xff; mixb[1] = 0xff;
await measure("sse4ptest-zz", sse4PtestCode(), 0x43, null, { elf: { data: ptestData(z16, z16) }, printStats: true });
await measure("sse4ptest-ff", sse4PtestCode(), 0x03, null, { elf: { data: ptestData(f16, f16) }, printStats: true });
await measure("sse4ptest-mix", sse4PtestCode(), 0x02, null, { elf: { data: ptestData(mixa, mixb) }, printStats: true });

// Real SSE2 workload (test/x86-64-ssebench.c), compiled here so the e2e
// exercises the full JIT path with exact retired counts and status.
async function measureElf(name, elfPath, opts = {}) {
  const interp = await runWasm(elfPath, { jit: false, flags: 1 });
  const jitted = await runWasm(elfPath, { jit: true, flags: 1, eager: true, scalar: opts.scalar });
  let native = null;
  if (opts.nativeOracle && process.arch === "x64") {
    const n = spawnSync(elfPath, [], { encoding: "utf8", timeout: 120000 });
    native = { status: n.status, out: n.stdout ?? "", err: n.stderr ?? "" };
  }
  const stat = (s, key) => {
    const m = s.match(new RegExp(`${key}=([0-9]+)`));
    return m ? Number(m[1]) : 0;
  };
  const ii = stat(interp.err, "instret");
  const ji = stat(jitted.err, "instret");
  const share = jitted.stats
    ? (100 * Number(jitted.stats.compiled_insns) / Number(jitted.stats.compiled_insns + jitted.stats.interpreted_insns)).toFixed(1)
    : "?";
  console.log(`${name}: interpreter status=${interp.status} insns=${ii.toLocaleString()} (${(ii / interp.ms / 1000).toFixed(1)} MIPS)`);
  console.log(`  jit: status=${jitted.status} insns=${ji.toLocaleString()} (${(ji / jitted.ms / 1000).toFixed(1)} MIPS), ${share}% compiled`);
  if (opts.nativeOracle) {
    if (native) console.log(`  native: status=${native.status} (oracle)`);
    else console.log(`  native: skipped (host is ${process.arch})`);
  }
  const ok = jitted.status === interp.status && ji === ii && jitted.jit.errors.length === 0 && jitted.jit.compiles > 0 &&
    (!opts.compareOut || jitted.out === interp.out) &&
    (!opts.nativeOracle || !native || (native.status === interp.status && native.out === interp.out));
  if (ok) console.log(`x86_64-jit ${name}: ok`);
  else {
    console.error(`x86_64-jit ${name}: FAILED (interp status=${interp.status}, jit status=${jitted.status}, interp insns=${ii}, jit insns=${ji}, errors=${jitted.jit.errors.join("; ")})`);
    failed++;
  }
}
async function buildAndMeasure(name, file, extra, opts = {}) {
  const src = join(import.meta.dirname, file);
  const out = join(prefix, "x86_64", name);
  const args = ["cc", "-target", "x86_64-linux-musl", "-static", "-O2", ...extra,
    "-fno-tree-vectorize", "-fno-slp-vectorize", "-DROUNDS=500", src, "-o", out];
  const cc = spawnSync("zig-0.16", args, { encoding: "utf8" });
  if (cc.status !== 0) {
    console.error(`x86_64-jit ${name}: build FAILED\n${cc.stderr ?? ""}`);
    failed++;
  } else {
    await measureElf(name, out, opts);
  }
}
await buildAndMeasure("ssebench", "x86-64-ssebench.c", ["-msse4.1"]);
await buildAndMeasure("ssebench-f32", "x86-64-ssebench-f32.c", ["-msse2"]);
await buildAndMeasure("ssebench-scalar", "x86-64-ssebench-scalar.c", ["-msse2", "-fno-math-errno"], { scalar: true, compareOut: true });
await buildAndMeasure("ssebench-denorm", "x86-64-ssebench-denorm.c", ["-msse2", "-fno-math-errno"], { scalar: true, compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-sse4", "x86-64-ssebench-sse4.c", ["-mssse3", "-msse4.2"], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-crc32", "x86-64-ssebench-crc32.c", ["-msse4.2"], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-pcmp", "x86-64-ssebench-pcmp.c", ["-msse4.2"], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-round", "x86-64-ssebench-round.c", ["-msse4.1"], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-x87", "x86-64-ssebench-x87.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-x87arith", "x86-64-ssebench-x87arith.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-aes", "x86-64-ssebench-aes.c", ["-maes", "-mpclmul", "-msse4.1"], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-bmi", "x86-64-ssebench-bmi.c", ["-mbmi", "-mbmi2"], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-avx", "x86-64-ssebench-avx.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-avx2", "x86-64-ssebench-avx2.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-avx3", "x86-64-ssebench-avx3.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-avx4", "x86-64-ssebench-avx4.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-avx2loop", "x86-64-ssebench-avx2loop.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-xsave", "x86-64-ssebench-xsave.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-xsavec", "x86-64-ssebench-xsavec.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-evex", "x86-64-ssebench-evex.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-evex2", "x86-64-ssebench-evex2.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-evex3", "x86-64-ssebench-evex3.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-evex4", "x86-64-ssebench-evex4.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-evex5", "x86-64-ssebench-evex5.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-gather", "x86-64-ssebench-gather.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-scalar-cvt", "x86-64-ssebench-scalar-cvt.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-xsave512", "x86-64-ssebench-xsave512.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-cd", "x86-64-ssebench-cd.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-dq", "x86-64-ssebench-dq.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-bw", "x86-64-ssebench-bw.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-evex6", "x86-64-ssebench-evex6.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-evexperm2", "x86-64-ssebench-evexperm2.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-evexint2", "x86-64-ssebench-evexint2.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-evexint3", "x86-64-ssebench-evexint3.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-evexmov2", "x86-64-ssebench-evexmov2.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-evexgather", "x86-64-ssebench-evexgather.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-nanpayload", "x86-64-ssebench-nanpayload.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-evexbcast", "x86-64-ssebench-evexbcast.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-evexrange", "x86-64-ssebench-evexrange.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-packedfp", "x86-64-ssebench-packedfp.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-evexfp", "x86-64-ssebench-evexfp.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-cvt", "x86-64-ssebench-cvt.c", [], { compareOut: true, nativeOracle: true });
await buildAndMeasure("ssebench-feat", "x86-64-ssebench-feat.c", [], { compareOut: true, nativeOracle: true });

process.exit(failed === 0 ? 0 : 1);
