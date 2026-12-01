// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
// Run a static x86-64 ELF (the official 7zzs) through the wasm64 x86-64
// harness, with the JIT on or off, and print its output plus the JIT
// coverage counters (test/x86-64-jit.mjs covers the unit-sized guests).
//
//   node test/x86-64-7z-jit.mjs zig-out /tmp/7z-agent/7zzs -- b -mmt1 -md18
//   node ... --nojit  # the same module with the interpreter (host caps 0)
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { createJitHost } from "./kwemu-jit-host.mjs";

const prefix = process.argv[2] ?? "zig-out";
const elfPath = process.argv[3];
const rest = process.argv.slice(4);
const nojit = rest.includes("--nojit");
const eager = rest.includes("--eager");
const scalar = rest.includes("--scalar");
const noScalar = rest.includes("--no-scalar");
const progress = rest.includes("--progress");
const capArg = rest.find((a) => a.startsWith("--cap="));
const cap = capArg ? BigInt(capArg.slice(6)) : 0n;
const thrArg = rest.find((a) => a.startsWith("--thr="));
const thr = thrArg ? Number(thrArg.slice(6)) : 0;
const physArg = rest.find((a) => a.startsWith("--phys="));
const phys = physArg ? BigInt(physArg.slice(7)) : 0n; // GiB
const isaArg = rest.find((a) => a.startsWith("--isa="));
const isa = isaArg ? BigInt(isaArg.slice(6)) : 0n; // CPUID diagnostic mask
const args = rest.filter((a) => a !== "--" && a !== "--nojit" && a !== "--eager" && a !== "--scalar" && a !== "--no-scalar" && a !== "--progress" && !a.startsWith("--cap=") && !a.startsWith("--phys=") && !a.startsWith("--thr=") && !a.startsWith("--isa="));
if (!elfPath) {
  console.error("usage: node test/x86-64-7z-jit.mjs <prefix> <elf> [--nojit] [--eager] [--scalar] [--no-scalar] -- [args...]");
  process.exit(2);
}
const wasmPath = join(prefix, "x86_64", "kwemu-harness-jit.wasm");
const module = await WebAssembly.compile(await readFile(wasmPath));
const dec = new TextDecoder();
let out = "";
let err = "";
let mem;
const host = createJitHost({ available: !nojit, eager, table: !nojit });
const imports = {
  env: {
    host_write: (fd, ptr, len) => {
      const s = dec.decode(new Uint8Array(mem.buffer, Number(ptr), Number(len)));
      if (fd === 2) {
        err += s;
        if (progress) process.stderr.write(s);
      } else {
        out += s;
        if (progress) process.stdout.write(s);
      }
    },
    host_now_ns: () => Number(process.hrtime.bigint()),
  },
  unkernel: host.imports,
};
const instance = await WebAssembly.instantiate(module, imports);
const ex = instance.exports;
mem = ex.memory;
host.attach(ex);
const image = await readFile(elfPath);
const argvList = args.length > 0 && args[0] === "7zzs" ? args : ["7zzs", ...args];
const argv = new TextEncoder().encode(argvList.join("\0") + "\0");
const total = image.length + argv.length;
const p = Number(ex.kwh_buf(BigInt(total)));
if (!p) {
  console.error("kwh_buf failed");
  process.exit(1);
}
new Uint8Array(mem.buffer, p, total).set(image, 0);
new Uint8Array(mem.buffer, p + image.length, argv.length).set(argv, 0);
if (cap !== 0n && ex.kwh_cap) ex.kwh_cap(cap);
if (phys !== 0n && ex.kwh_phys) ex.kwh_phys(phys << 30n);
if (thr !== 0 && ex.x86_jit_threshold) ex.x86_jit_threshold(thr);
if (isa !== 0n && ex.kwh_isa) ex.kwh_isa(isa);
if (scalar && ex.x86_jit_scalar) ex.x86_jit_scalar(1);
if (noScalar && ex.x86_jit_scalar) ex.x86_jit_scalar(0);
const t0 = performance.now();
const status = ex.kwh_run(BigInt(image.length), BigInt(argv.length), progress ? 3 : 1);
const ms = performance.now() - t0;

const opNames = ["invalid","add","or_","adc","sbb","and_","sub","xor_","cmp","test_","mov","movzx","movsx","movsxd","lea","xchg","push","pop","inc","dec","neg","not","mul","imul","div","idiv","shl","shr","sar","rol","ror","rcl","rcr","shld","shrd","bt","bts","btr","btc","bsf","bsr","tzcnt","lzcnt","popcnt","jmp","jcc","call","ret","loopne","loope","loop","jrcxz","cmovcc","setcc","movs","stos","lods","scas","cmps","cmpxchg","xadd","cmpxchg8b","cmpxchg16b","cbw","cwd","pushf","popf","sahf","lahf","leave","enter","int3","int_n","hlt","ud2","endbr","syscall","cpuid","rdtsc","rdtscp","xgetbv","xsetbv","clc","stc","cmc","cld","std","cli","sti","nop","bswap","mfence","lfence","sfence","fxsave","fxrstor","xsave","xrstor","xsaveopt","pause","xlat","movnti","rdssp","sse","fpu","crc32","bmi","avx","sha","gfni","adx","xsavec","xsaves","xrstors","evex2"];

function readHist(ex, mem) {
  if (!ex.x86_jit_handback_hist) return null;
  const p = Number(ex.kwh_buf(BigInt(opNames.length * 8)));
  const n = Number(ex.x86_jit_handback_hist(BigInt(p), opNames.length));
  const a = new BigUint64Array(mem.buffer, p, n);
  return Array.from(a);
}

function readU0Hist(ex, mem, which) {
  if (!ex.x86_jit_lead_hist) return null;
  const p = Number(ex.kwh_buf(BigInt(opNames.length * 8)));
  const n = Number(ex.x86_jit_lead_hist(BigInt(p), opNames.length, which));
  return Array.from(new BigUint64Array(mem.buffer, p, n));
}

function sseName(ex, idx) {
  const p = Number(ex.kwh_buf(32n));
  const n = Number(ex.x86_jit_sse_name(idx, BigInt(p), 32));
  return new TextDecoder().decode(new Uint8Array(mem.buffer, p, n));
}

function readSseHist(ex, mem, which) {
  if (!ex.x86_jit_lead_sse_hist) return null;
  const n0 = 256;
  const p = Number(ex.kwh_buf(BigInt(n0 * 8)));
  const n = Number(ex.x86_jit_lead_sse_hist(BigInt(p), n0, which));
  return Array.from(new BigUint64Array(mem.buffer, p, n));
}

function readWhy(ex, mem, which) {
  if (!ex.x86_jit_why) return null;
  const p = Number(ex.kwh_buf(32n));
  const n = Number(ex.x86_jit_why(BigInt(p), 5, which));
  return Array.from(new BigUint64Array(mem.buffer, p, n));
}

function readOpSize(ex, mem, which) {
  if (!ex.x86_jit_op_size) return null;
  const p = Number(ex.kwh_buf(BigInt(opNames.length * 8)));
  const n = Number(ex.x86_jit_op_size(BigInt(p), opNames.length, which));
  return Array.from(new BigUint64Array(mem.buffer, p, n));
}

function readInterpHist(ex, mem) {
  if (!ex.x86_jit_interp_hist) return null;
  const p = Number(ex.kwh_buf(BigInt(opNames.length * 8)));
  const n = Number(ex.x86_jit_interp_hist(BigInt(p), opNames.length));
  const a = new BigUint64Array(mem.buffer, p, n);
  return Array.from(a);
}

const names = [
  "modules", "compile_fails", "translated_insns", "entries", "compiled_insns", "interpreted_insns",
  "hb_prefix", "hb_read", "hb_write", "hb_code", "stops_irq", "stops_budget", "links",
  "sample_blocks", "sample_hits", "sample_exits", "edge2_sample_exits",
  "edge2_ge32", "edge2_half", "edge2_80", "sample_done",
  "sample_pro_bytes", "sample_epi_bytes", "sample_gpr_loads", "sample_gpr_stores",
  "sample_xmm_loads", "sample_xmm_stores",
  "sample_store_save", "sample_flags_load", "sample_flags_store", "sample_fs", "sample_gs",
];
let stats = null;
if (ex.x86_jit_stats) {
  const sp = Number(ex.kwh_buf(12n * 8n));
  const n = Number(ex.x86_jit_stats(BigInt(sp)));
  const a = new BigUint64Array(mem.buffer, sp, n);
  stats = {};
  for (let i = 0; i < n; i++) stats[names[i]] = a[i];
}
console.log(out.trimEnd());
if (err.trim()) console.log(err.trimEnd());
console.log(`status=${status} wall=${(ms / 1000).toFixed(1)}s`);
if (stats) {
  const totalInsn = stats.compiled_insns + stats.interpreted_insns;
  const share = totalInsn ? (100 * Number(stats.compiled_insns) / Number(totalInsn)).toFixed(2) : "0";
  console.log(`jit: compiled ${stats.compiled_insns.toLocaleString()} / interpreted ${stats.interpreted_insns.toLocaleString()} = ${share}% compiled`);
  for (const k of names) console.log(`  ${k}=${(stats[k] ?? 0n).toLocaleString()}`);
  const hist = readHist(ex, mem);
  if (hist) {
    const top = hist.map((n, i) => [opNames[i], n]).filter((x) => x[1] > 0n).sort((a, b) => (a[1] < b[1] ? 1 : -1)).slice(0, 15);
    if (top.length) console.log(`  top prefix hand-backs: ${top.map(([n, v]) => `${n}=${v}`).join(" ")}`);
    const ih = readInterpHist(ex, mem);
    if (ih) {
      const it = ih.map((n, i) => [opNames[i], n]).filter((x) => x[1] > 0n).sort((a, b) => (a[1] < b[1] ? 1 : -1)).slice(0, 15);
      if (it.length) console.log(`  top interpreted ops: ${it.map(([n, v]) => `${n}=${v}`).join(" ")}`);
    }
    if (ex.x86_jit_dbg) {
      const p = Number(ex.kwh_buf(40n));
      ex.x86_jit_dbg(BigInt(p), 5);
      const a = new BigUint64Array(mem.buffer, p, 5);
      console.log(`  decode warm: blocks=${a[0]} warm0=${a[1]} warm0hits=${a[2]} compileTry=${a[3]} compileFalse=${a[4]}`);
    }
    const ob = readOpSize(ex, mem, 0);
    const oc = readOpSize(ex, mem, 1);
    if (ob) {
      const r = ob.map((n, i) => [opNames[i], n, oc[i]]).filter((x) => x[1] > 0n).sort((a, b) => (a[1] < b[1] ? 1 : -1)).slice(0, 15);
      if (r.length) console.log(`  op code bytes/inst (total/count/avg): ${r.map(([n, b, c]) => `${n}=${b}/${c}/${(Number(b) / Number(c)).toFixed(1)}`).join(" ")}`);
    }
    if (ex.x86_jit_why) {
      const we = readWhy(ex, mem, 0);
      const wi = readWhy(ex, mem, 1);
      if (wi) {
        const names = ["warm/cold", "parked", "u0-lead", "budget/skip", "fallback"];
        console.log(`  why interpreted (insns/entries): ${names.map((n, i) => `${n}=${wi[i]}/${we[i]}`).join(" ")}`);
      }
    }
    const ue = readU0Hist(ex, mem, 0);
    const ub = readU0Hist(ex, mem, 1);
    const ui = readU0Hist(ex, mem, 2);
    if (ui) {
      const rows = ui.map((n, i) => [opNames[i], n, ue[i], ub[i]]).filter((x) => x[1] > 0n).sort((a, b) => (a[1] < b[1] ? 1 : -1)).slice(0, 15);
      if (rows.length) {
        console.log(`  u0 mirrored ops (insns/entries/blocks): ${rows.map(([n, v, e, b]) => `${n}=${v}/${e}/${b}`).join(" ")}`);
      }
      const si = readSseHist(ex, mem, 1);
      const sb = readSseHist(ex, mem, 0);
      if (si) {
        const sr = si.map((n, i) => [sseName(ex, i), n, sb[i]]).filter((x) => x[1] > 0n).sort((a, b) => (a[1] < b[1] ? 1 : -1)).slice(0, 10);
        if (sr.length) console.log(`  u0 SSE starts (insns/blocks): ${sr.map(([n, v, b]) => `${n}=${v}/${b}`).join(" ")}`);
      }
    }
  }
}
console.log(`host: compiles=${host.stats.compiles} frees=${host.stats.frees} bytes=${host.stats.bytes} compileMs=${(Number(host.stats.compileNs) / 1e6).toFixed(1)}`);
if (host.stats.errors.length) console.log(`host errors: ${host.stats.errors.join("; ")}`);
process.exit(status === 0 ? 0 : 1);
