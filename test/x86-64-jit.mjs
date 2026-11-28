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

async function runWasm(elf, { jit, flags = 0 } = {}) {
  let out = "";
  let err = "";
  const host = createJitHost({ available: jit, eager: jit, table: jit });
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
  const t0 = performance.now();
  const status = ex.kwh_run(BigInt(image.length), BigInt(argBytes.length), flags);
  const ms = performance.now() - t0;
  return { status, out, err, jit: host.stats, ms };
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

// ---- a loop that only uses the supported subset -----------------------------------
//
// movabs rax,0; movabs rcx,N; loop: add rax,1; mov [rsp-8],rax;
// mov rdx,[rsp-8]; sub rcx,1; cmp rcx,0; jne loop; mov rdi,rdx;
// movabs rax,60; syscall     (exit status = N & 0xff)
function loopElf(n, jcc) {
  const code = [];
  const u8 = (v) => code.push(v & 0xff);
  const u64 = (v) => {
    for (let i = 0; i < 8; i++) u8(v / 2 ** (8 * i));
  };
  u8(0x48); u8(0xb8); u64(0); // movabs rax, 0
  u8(0x48); u8(0xb9); u64(n); // movabs rcx, N
  u8(0x48); u8(0x83); u8(0xc0); u8(1); // add rax, 1
  u8(0x48); u8(0x89); u8(0x44); u8(0x24); u8(0xf8); // mov [rsp-8], rax
  u8(0x48); u8(0x8b); u8(0x54); u8(0x24); u8(0xf8); // mov rdx, [rsp-8]
  u8(0x48); u8(0x83); u8(0xe9); u8(1); // sub rcx, 1
  u8(0x48); u8(0x83); u8(0xf9); u8(0); // cmp rcx, 0
  u8(jcc); u8(0xe8); // jcc loop
  u8(0x48); u8(0x89); u8(0xd7); // mov rdi, rdx
  u8(0x48); u8(0xb8); u64(60); // movabs rax, 60
  u8(0x0f); u8(0x05); // syscall

  const file = new Uint8Array(0x1000 + code.length);
  const dv = new DataView(file.buffer);
  file.set([0x7f, 0x45, 0x4c, 0x46, 2, 1, 1, 0], 0);
  dv.setUint16(16, 2, true); // ET_EXEC
  dv.setUint16(18, 62, true); // x86-64
  dv.setUint32(20, 1, true);
  dv.setBigUint64(24, 0x401000n, true); // entry
  dv.setBigUint64(32, 64n, true); // phoff
  dv.setUint16(52, 64, true); // ehsize
  dv.setUint16(54, 56, true); // phentsize
  dv.setUint16(56, 1, true); // phnum
  // PT_LOAD at file offset 0x1000 / vaddr 0x401000, R+X
  dv.setUint32(64, 1, true);
  dv.setUint32(68, 5, true);
  dv.setBigUint64(72, 0x1000n, true);
  dv.setBigUint64(80, 0x401000n, true);
  dv.setBigUint64(88, 0x401000n, true);
  dv.setBigUint64(96, BigInt(code.length), true);
  dv.setBigUint64(104, BigInt(code.length), true);
  dv.setBigUint64(112, 0x1000n, true);
  file.set(code, 0x1000);
  return file;
}

const N = 20_000_001;
const expectedStatus = N & 0xff;
const expectedInsns = 2 + 6 * N + 3;
const { writeFile } = await import("node:fs/promises");

async function measure(name, jcc) {
  const path = join(prefix, "x86_64", `jitloop-${name}.elf`);
  await writeFile(path, loopElf(N, jcc));
  const interp = await runWasm(path, { jit: false, flags: 1 });
  const jitted = await runWasm(path, { jit: true, flags: 1 });
  const stat = (s, key) => {
    const m = s.match(new RegExp(`${key}=([0-9]+)`));
    return m ? Number(m[1]) : 0;
  };
  const interpInsn = stat(interp.err, "instret");
  const jitInsn = stat(jitted.err, "instret");
  console.log(`${name}: N=${N} expected=${expectedInsns.toLocaleString()} insns, status ${expectedStatus}`);
  console.log(`  interpreter: status=${interp.status} insns=${interpInsn.toLocaleString()} ${interp.ms.toFixed(0)}ms (${(interpInsn / interp.ms / 1000).toFixed(1)} MIPS)`);
  console.log(`  jit:         status=${jitted.status} insns=${jitInsn.toLocaleString()} ${jitted.ms.toFixed(0)}ms (${(jitInsn / jitted.ms / 1000).toFixed(1)} MIPS), ${jitted.jit.compiles} compiles, ${jitted.jit.bytes} bytes`);
  const ok =
    interp.status === expectedStatus &&
    jitted.status === expectedStatus &&
    interpInsn === expectedInsns &&
    jitInsn === expectedInsns &&
    jitted.jit.compiles > 0 &&
    jitted.jit.errors.length === 0;
  if (!ok) {
    console.error(`x86_64-jit ${name}: FAILED (interp status=${interp.status}, jit status=${jitted.status}, errors=${jitted.jit.errors.join("; ")})`);
    failed++;
  } else {
    console.log(`x86_64-jit ${name}: ok, jit is ${(interp.ms / jitted.ms).toFixed(2)}x faster`);
  }
}

// JNE (ZF) and JG (ZF/SF/OF) exercise different condition-code paths.
await measure("jne", 0x75);
await measure("jg", 0x7f);

process.exit(failed === 0 ? 0 : 1);
