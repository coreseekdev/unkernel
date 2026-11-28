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
const progress = rest.includes("--progress");
const capArg = rest.find((a) => a.startsWith("--cap="));
const cap = capArg ? BigInt(capArg.slice(6)) : 0n;
const args = rest.filter((a) => a !== "--" && a !== "--nojit" && a !== "--eager" && a !== "--progress" && !a.startsWith("--cap="));
if (!elfPath) {
  console.error("usage: node test/x86-64-7z-jit.mjs <prefix> <elf> [--nojit] [--eager] -- [args...]");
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
const t0 = performance.now();
const status = ex.kwh_run(BigInt(image.length), BigInt(argv.length), progress ? 3 : 1);
const ms = performance.now() - t0;

const names = [
  "modules", "compile_fails", "translated_insns", "entries", "compiled_insns", "interpreted_insns",
  "hb_prefix", "hb_read", "hb_write", "hb_code", "stops_irq", "stops_budget",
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
  for (const k of names) console.log(`  ${k}=${stats[k].toLocaleString()}`);
}
console.log(`host: compiles=${host.stats.compiles} frees=${host.stats.frees} bytes=${host.stats.bytes} compileMs=${(Number(host.stats.compileNs) / 1e6).toFixed(1)}`);
if (host.stats.errors.length) console.log(`host errors: ${host.stats.errors.join("; ")}`);
process.exit(status === 0 ? 0 : 1);
