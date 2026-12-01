# x86-64 wasm JIT architecture decision record

Status: **accepted** for the current wasm64 / 7-Zip-compress workload.
Date: 2026-11-30. Scope: `src/x86_64/jit.zig`, `src/x86_64/run.zig`.
Companion: `.agents/x86_64-jit.md` (implementation log and measurements).

This record deliberately freezes the architecture before more per-op
codegen. The rule from here: an architecture change that invalidates a
per-op optimization wins until the architecture is stable.

## 1. Context

- Host: wasm64 freestanding module; the JIT emitter itself runs in wasm
  and hands each module to the host through `kw_host_jit_compile`.
- Guest: x86-64, decoded into 24-instruction `BEntry` blocks in a
  8,192-set x 2-way cache (16,384 entries). Unsupported or faulting ops
  hand the prefix back to the interpreter, so the tier is always exact.
- The workload gate is the pinned paired 7-Zip benchmark: CPU 3, fixed
  4G guest-instruction md10 window, per-pair CPU-time B/A, >=7 pairs,
  load < 2.5, |median B/A - 1| < 5% is unresolved. Absolute MIPS is
  host-dependent and is never a decision input.
- Current 4G md10 state: **4,000,958,001 compiled / 327,003 interpreted
  = 99.99%**, 414 compiled modules, 178 direct links, 183,270,971 module
  entries; absolute ~615-655 MIPS under load (683.5 on a quiet sample).
  The A64 tier's reference point is 780 MIPS at md22.

The purpose of the wasm64 JIT is compiled-code quality on the hot x86-64
subset, not full x86 emulation. SSE/x87/system instructions remain
interpreted by design.

## 2. Evidence used by this decision

### Region / second edge

Per-member instrumentation samples the first 256 module entries/exits of
every block and counts a **second-edge exit**: a module exit exactly at
the first link's target, i.e. where a second linked member would have
been entered.

| measurement (4G md10) | value |
|---|---|
| modules / links | 414 / 178 |
| blocks sampled | 414 |
| sampled entries / exits | 31,637 / 31,637 |
| second-edge exits in the sample | 6,088 (19.2% of sampled exits) |
| blocks reaching 32 second-edge exits | 64 |
| of those, >=50% / >=80% of their sampled exits | 63 / 57 |
| **uncapped full pass: second-edge exits / all module exits** | **10,979 / 183,270,971 = 0.006%** |
| gated second edge, paired median | 1.033 (1.009-1.058) |
| gated second edge, bounded-counter rerun | 1.079 (1.019-1.107) |
| generated instruction bytes | 421,735 -> 483,333 (+14.6%) |
| translated instructions / compile events | 6,740 -> 7,877 / 414 -> 478 |

The sampled 19.2% is a **per-block sampling artifact**: each block can
contribute at most 256 samples, so a block with 200 entries looks
"100% second-edge". Weighted by dynamic exits, the second edge is
0.006% of all module exits. The direct gated experiment confirms the
cost side: inlining the second member regressed even where its local
ratio was high, because the deeper module pays a larger touched-state
prologue/epilogue and compile churn for an entry/exit that almost never
happens.

Cross-block flag liveness for the requested hot pattern (a linked direct
`jmp` carrying live pending flags into a callee whose first op reads only
ZF/CF) also has **zero sites** at md10 and md20:

| linked direct jmps | live pending flags | callee first op is a flag reader | reads only ZF/CF |
|---|---|---|---|
| 48 | 7 | 0 | 0 |

The remaining 130 of 178 links are calls. There is nothing to pair on
this workload.

### Per-entry and state costs

- Charge-at-exit replaced a per-instruction retired increment; it was
  flat alone (md18 162 vs 163) but is the enabler for the mask work.
- Touched-only GPR load/store and the RFLAGS mask produced the largest
  gains so far: md10 4G 514.9 -> 683.1 MIPS, md10/md18/md20 Totals
  162 -> 187/184/188. This is why the current ABI keeps a per-module
  prologue/epilogue rather than pinning a global register file.
- Lazy RFLAGS (one pending full-writer ALU op, materialised at consumers,
  partial writers, memory ops, calls/ret/leave/jmp and exits) removed
  eager flag work from ALU chains. Register ADC/SBB/INC/DEC partial CF
  is exact and kept; memory ADC/SBB partial CF was exact on the
  microbenchmark (451.5 -> 348.5 B/inst with a shared cold exit) but the
  workload compiles no ADC/SBB at md10/18/20, and it was reverted with
  the rest of the per-op experiments.
- Predicate-only jcc/cmov/setcc, the shared cold block, and the widened
  memory-mov deferral were all within ±5% in paired runs (1.008-1.011);
  the source was larger, so they were reverted. The lesson is that the
  current flag model is good enough for the workload; further flag work
  must be justified by a measured bottleneck, not by bytes/inst.

### Coverage tail

The full md20 run interprets 222.1M instructions (0.235%), down from
5.226G: fallback/one-instruction 130.77M (59%), u0 lead 63.04M (28%),
warm/cold 15.99M (7%), budget/skip 7.15M (3%). The fallback is now
**100% page-straddling first instructions**; the leading-SSE subset
removed 22M interpreted instructions but did not move Tot and was
reverted. Event hand-backs in that run: 23,297 prefix (SSE 17,518),
341,433 read-TLB, 213,451 write-TLB, 19,623 budget.

### Stage 1 measurement: per-entry state cost

Sampled per block (first 256 entries), 4G md10, 414 blocks / 31,637 entries:

| counter | per entry |
|---|---|
| prologue bytes (entry check + prologue + dispatch) | 146.3 |
| epilogue bytes | 69.2 |
| GPR loads / stores | 6.22 / 6.22 |
| flags load / store | 0.88 / 0.88 |
| FS / GS | 14.5% / 0% |

Prologue+epilogue is **~215 wasm bytes per entry** and is the largest
per-entry state cost. Two mask refinements were implemented and measured:
FS/GS loads are now gated on `need_fs`/`need_gs` (GS is unused in this
workload; FS in 14.5% of entries), and the epilogue stores only GPRs that
the module actually writes (`markWritten`) instead of every touched GPR.
After the change: 131.5 + 56.3 = **187.8 bytes/entry**, 4.41 stores/entry
(1.82 saved). The full e2e is exact.

Paired A/B (4G md10): 7-pair median 1.019 (0.969-1.055), 15-pair median
**1.003** (0.943-1.083, spread 14%). The reduction is **within noise**:
the static prologue/epilogue bytes are not the dynamic bottleneck at this
window. Page-straddle fallback is only **296** instructions at 4G
(warm/cold 239,606, u0 19,529, budget 22,168 of 327,003 interpreted).

Decision: keep the exact, code-reducing state-mask refinement, but **do
not** attempt a shared prologue/pinned-register model or a two-page block
now. Neither is justified by the dynamic data; a future attempt needs a
workload where per-entry state is shown to dominate the paired time.

### Stage 3 SIMD readiness

- `cap_simd` (caps bit 5) is negotiated in `jit.init` into `simd_ok`; the
  Node host already advertises it after V8 accepts SIMD, and
  `KWEMU_JIT_SIMD=0` turns it off.
- ABI: XMM0..15 are reserved as **v128 locals 37..52**, after the i32
  local 36; the integer local ABI (0..36) and the
  `(i64 x4) -> i64` signature are unchanged. The memory image is
  `Regs.xmm[16][2]u64` (16 bytes per XMM).
- Probe: `x86_jit_simd_probe` emits a self-contained module that declares
  one v128 local and uses `v128.const`, `v128.xor` and
  `i32x4.extract_lane`, compiles it through `kw_host_jit_compile`, calls
  it, and returns lane 0 (`0x11223344`). The e2e prints
  `simd probe: ok (v128 local declared and used)`.
- No guest SSE op is translated yet. The SSE subset remains staged behind
  `simd_ok`; per-op SSE work is Stage 4, not this round.

### Stage 4 SIMD stage 1: XMM state path (2026-11-30)

The XMM file now follows the same masked-state model as the GPRs:

- A module that uses SSE declares the 16 v128 locals (37..52); modules
  without SSE keep the integer-only local block, so they pay nothing.
- Prologue loads only the XMMs the module **reads** (`xmm_r`); epilogue
  stores only the XMMs it **writes** (`xmm_w`), at every exit, hand-back
  and stop. Integer locals 0..36 and the ABI are unchanged.
- The first SSE stage is capability-gated by `simd_ok`: MOVUPS/MOVUPD/
  MOVDQU/LDDQU/MOVAPS/MOVAPD/MOVDQA (register and m128 forms) and PXOR
  (register and m128). No other SSE op is translated yet.
- Memory forms use the 16-byte inline TLB fast path (`v128.load/store`,
  page check on `va+15`). MOVAPS/MOVAPD/MOVDQA memory forms check
  `va & 15` and hand back before any state change, so the interpreter
  raises the exact #GP; stores probe the write TLB before writing the
  XMM local (fault-before-write); the code-page tag routes SMC stores to
  the interpreter; a page-straddling 16-byte access hands back.

E2E (all exact against the interpreter): `ssemem` (100% compiled, 3.8M
instructions), aligned load/store faults (status 135, 2 retired), a
16-byte straddle at 0x411000 (hand-back each iteration), an SSE store
into a decoded W+X code page (SMC hand-back, read-back correct), and
PXOR register/memory forms.

Measurements (pinned paired, 4G windows):

| workload | median B/A | min-max | verdict |
|---|---|---|---|
| 7-Zip md10 (43 SSE instructions, 10,275 extra compiled) | **0.985** | 0.947-1.038 | within ±5%, unresolved |
| synthetic SSE-heavy (380,000,016 insns) | **0.134** | 0.132-0.138 | outside noise (~7.5x) |

The 4G md10/18/20 windows compile the same 43 SSE instructions, so the
7-Zip Total cannot attribute a difference; the synthetic guest isolates
the codegen and shows the stage works. The base interprets the SSE loop;
the SIMD build compiles 100% of it.

### Stage 4b: real SSE2 workload and the next subset (2026-11-30)

A static musl SSE2 workload (`test/x86-64-ssebench.c`; build with
`zig-0.16 cc -target x86_64-linux-musl -static -O2 -msse2
-fno-tree-vectorize -fno-slp-vectorize`) drives this stage: 16-byte
memcpy/memset, PADDB/W/D/Q, PSUBB/W/D/Q, PAND/POR/PXOR, PCMPEQB/W/D,
PCMPGTB/W/D, immediate PSLL/PSRL/PSRA, PUNPCK L/H (bw/wd/dq/qdq),
PSHUFD/LW/HW. It retires **277,636,488** instructions.

| build | status/insns | time | speed |
|---|---|---|---|
| interpreter | exact (63) | 8.4s | 32.9 MIPS |
| stage 2 JIT, eager | exact | 0.45s | **612.5 MIPS** (~18.6x) |
| paired stage 1 -> stage 2 | exact | A 7.5s / B 2.1s | **median B/A 0.281** (0.268-0.285, 3.6x), outside noise |

The paired (lazy-threshold) build compiles 99.87% of the workload; the
remaining interpreted instructions are warm-up and four SSE
hand-backs. The following subset is now translated behind `simd_ok`:
MOVSS/MOVSD; PADDB/W/D/Q and PSUBB/W/D/Q; PAND/POR/PXOR; PCMPEQB/W/D
and PCMPGTB/W/D; PUNPCKL/H BW/WD/DQ/QDQ; PSHUFD/PSHUFLW/PSHUFHW; and
immediate PSLL/PSRL/PSRA for word/dword/qword with the x86 >= width
zero/sign saturation. Register-count shifts still hand back.

Out of this stage, with reasons:

- **PSHUFB** cannot run in this harness at all: the decoded tier rejects
  the `0F 38` (SSSE3) map (`decode.zig` returns invalid), so there is no
  interpreter oracle and no workload that can execute it. It becomes
  possible only after the decoded tier learns `0F 38`.
- **Float FP** (ADDPS/MULPS/DIVPS/...) stays out: the interpreter uses
  softfloat and MXCSR rounding/exception/NaN semantics that the JIT does
  not reproduce; translating it without an exact plan would be wrong.

E2E for the new families is exact: `ssealu` (packed ALU/compare, reg and
m128), `sseshift` (immediate shifts including counts above the lane
width), `sseshuf` (unpack and PSHUFD/LW/HW), `ssescalar` (MOVSS/MOVSD
load/store and register merges), plus the stage 1 memory/alignment/
straddle/code-page tests.

7-Zip 4G md10/18/20 compile the same **48 SSE instructions** (up from 43
at stage 1; +1,757 instructions move from interpreted to compiled), so
the real-workload Tot cannot attribute the change. The SSE2 workload is
the driver; the synthetic gap is real (3.6x paired, 18.6x eager).

### Stage 4c: 0F 38 decode + demanded SSE2/SSSE3 (2026-11-30)

The real SSE workload was extended with register-count shifts,
PMINUB/PMAXUB/PMINSW/PMAXSW, PADDUSB/PADDSW/PSUBUSB/PSUBSW,
PACKSSWB/PACKUSWB/PACKSSDW/PACKUSDW, PMULLW/PMULUDQ/PMADDWD, and
PSHUFB. It retires **339,994,557** instructions. Interpreter 9.1s
(37.4 MIPS); eager stage-3 JIT 0.59s (**572 MIPS, ~15x**), 100%
compiled, exact. Pinned paired stage-2 -> stage-3: median **0.259**
(0.252-0.278, 3.9x), outside noise.

The decoded tier gained a **minimal 0F 38 map**: PSHUFB (0x00) and
PACKUSDW (0x2B), with interpreter semantics. PSHUFB was previously
unrunnable because the whole 0F 38 map was rejected; it is now
available. Two interpreter exactness fixes came with it: PACKUSWB /
PACKUSDW clamp the signed input to [0, 255/65535] (wasm `narrow_u`
takes unsigned input), and PMADDWD uses wrapping 32-bit addition.

JIT behind `simd_ok`: register-count shifts (count = low 32 bits,
zero/sign fill at or above the lane width); min/max; saturating
add/sub; all four packs (unsigned packs pre-clamp with `max_s 0`);
PMULLW (`i16x8.mul`), PMADDWD (`i32x4.dot_i16x8_s`, 0xBA), PMULUDQ
(scalar lane-0/lane-2 64-bit products); PSHUFB (`i8x16.swizzle` with
the source masked by 0x8f, giving x86's high-bit zero rule). Float FP
(ADDPS/MULPS/DIVPS) remains out: the interpreter's softfloat/MXCSR
rounding, exception and NaN semantics are not reproduced.

E2E is exact for each family (register shifts including above-width
counts, min/max, saturation edges, pack sign/zero, PMADDWD overflow,
PMULUDQ, PSHUFB high-bit/above-15 indices) and for the full
`test/x86-64-ssebench.c` fixture, which the e2e compiles and runs with
exact retired counts/status. 7-Zip 4G md10/18/20 still compile 48 SSE
instructions, so its Tot cannot attribute the stage.

### Float SIMD addendum (2026-11-30)

**Premise correction:** the interpreter's **packed** float ops are not
softfloat. `ADDPS/SUBPS/MULPS/DIVPS/SQRTPS/MINPS/MAXPS` in `exec.zig`
use plain Zig `f32` arithmetic (`a[i] + b[i]`, `@sqrt`) and do not
touch MXCSR. Only the **scalar** float ops (`ADDSS/MULSS/...`) use
`fpu.F32` with MXCSR rounding and sticky flags. So packed float can be
translated inline with wasm `f32x4` and remain exact against the tier,
without host calls.

Options considered:

| option | exactness | cost |
|---|---|---|
| inline wasm `f32x4` (chosen) | exact vs the decoded tier (same wasm f32 semantics); no MXCSR/flags for packed, matching the interpreter | smallest code, no calls |
| softfloat helper per lane via host table | could be hardware-exact, but the tier's packed path is not; needs a new table ABI and 4 calls/instruction | high call overhead |
| software softfloat in wasm | hardware-exact possible, no host calls | large code, slow |
| hybrid | inline packed + interpreter for scalar/MXCSR/unsupported | chosen for now |

**Decision:** inline `f32x4` for packed `ADDPS/SUBPS/MULPS/DIVPS/MINPS/
MAXPS/SQRTPS` and `SHUFPS`, behind `simd_ok`. MINPS/MAXPS use
`pmin/pmax` with the source first, which reproduces the interpreter's
`minx/maxx` (source on NaN or equal zeros). SHUFPS uses a fixed
`i8x16.shuffle` mask. Scalar float remains interpreted.

**Hardware caveat:** real x86 updates MXCSR flags and applies RC to
packed ops; the decoded tier does not, so this JIT is exact against the
tier but **not hardware-exact** for packed flags/rounding/NaN payloads.
Making packed float hardware-exact is a decoded-tier project
(softfloat + flags), after which the JIT must follow with host calls or
software softfloat. This is the next float architecture decision.

Real workload (`test/x86-64-ssebench-f32.c`: packed add/mul/div/sqrt,
dot, 4x4 matrix, special values, all four MXCSR rounding modes):
**595,243,184** instructions; interpreter ~36 MIPS; eager JIT 153 MIPS
(84% compiled), exact. Pinned paired pre-float -> packed-float:
median **0.396** (0.387-0.405, 2.5x), outside noise. Remaining
hand-backs are `ldmxcsr/stmxcsr` and still-untranslated SSE
(`andps`/`orps`/conversions).

E2E: the real fixture (add/mul/div/sqrt/dot/matrix, NaN/inf/denormal/
max, RNE/RDN/RUP/RTZ and MXCSR flags) plus the integer fixtures, all
exact.

### Stage 4e: host-table exact helpers and scalar float (2026-11-30)

**ABI.** The x86-64 harness exports `kw_x86_jit_sse(x, cpu, pc, aux) -> i64`.
A module that calls it imports `env.table` (funcref, table64) and uses
`call_indirect` type 0 with the helper's table index
(`@intFromPtr(&kw_x86_jit_sse)`). Before the call the module spills the
loaded GPRs and XMMs to `Regs`; after it reloads the touched GPRs/XMMs.
The helper decodes and executes exactly one instruction with
`decode.one` + `exec.one` (softfloat/MXCSR/flags/NaN/faults), returns 0
when retired and 1 when the interpreter must re-run it, in which case
the JIT hands back at pc. MXCSR is updated in `Regs`; RFLAGS is
unaffected by these ops. This is the same table mechanism the A64
`generic` path uses.

**Scalar subset** (behind `table_ok and scalar_float_jit`, default
**off**): ADDSS/SUBSS/MULSS/DIVSS/SQRTSS/MINSS/MAXSS,
CVTSI2SS/CVTTSS2SI/CVTSS2SI/CVTSS2SD/CVTSD2SS, plus inline
ANDPS/ANDNPS/ORPS/XORPS. The scalar fixture (scalar dot/matrix,
NaN/denormal/inf, all four MXCSR rounding modes and flags) is exact.

**Measured decision.** On a 204,941,383-instruction scalar workload:
interpreter 5.37s (38.2 MIPS); helper JIT 6.67s (30.7 MIPS), 99.99%
compiled. Pinned paired baseline -> helper: median **1.110**
(1.081-1.195, spread 10.2%), outside noise (11% **slower**). The
per-op reference call (decode + exec + GPR/XMM spill/reload + call)
costs more than the interpreter's inline op on scalar-heavy code.

So the ABI and helper are kept as a proven enabler, but
`scalar_float_jit` is off by default; `x86_jit_scalar(1)` enables it
for tests. The next step is a **narrow helper** (`f32 add/mul/div/sqrt`
with MXCSR rounding/flags in a status word/global) or a wasm softfloat
implementation; both avoid the per-op decode/spill overhead. Packed
float remains inline f32x4 (stage 4d) and scalar float remains
interpreted by default. The decoded tier's packed-float
hardware-exactness caveat is unchanged.

### Stage 4f: narrow exact scalar-float helper (2026-11-30)

**ABI.** The harness also exports `kw_x86_f32op(x, op, a, b) -> i64`,
called through the same `env.table` (call_indirect type 0). `x` is
`&Regs`; `op` selects ADD/SUB/MUL/DIV/SQRT/MIN/MAX, CVTSI2SS,
CVTTSS2SI/CVTSS2SI (32/64), CVTSS2SD, CVTSD2SS; `a`/`b` are operand bit
patterns (lane 0 for f32, the full i64 for integer/`f64` operands); the
low bits carry the result. The helper calls `src/cpu/fpu.zig` directly,
reads MXCSR.RC from `Regs`, and ORs the sticky IE/ZE/OE/UE/PE flags back
into `Regs.mxcsr`. It does not decode, does not call `exec.one`, and
does not spill GPR/XMM state: compiled code extracts/inserts only lane 0
and passes the operands. CVT-to-int replicates the tier's roundEven and
flag ordering; MINSS/MAXSS use the tier's NaN/equal-zero source rule.
ADDSS/SUBSS/MULSS/DIVSS/SQRTSS/MINSS/MAXSS and
CVTSI2SS/CVTTSS2SI/CVTSS2SI/CVTSS2SD/CVTSD2SS route through it;
ANDPS/ANDNPS/ORPS/XORPS stay inline.

**Exactness.** The scalar fixture covers 18 special values (both zeros,
+-1, +-inf, qNaN/sNaN, two denormals, min normal, max finite, +-2,
+-0.5, 3), every binary pair for ADD/SUB/MUL/DIV/MIN/MAX under all four
RC modes, SQRTSS, sticky-flag accumulation (OE/IE/ZE/UE/PE), upper-lane
preservation (ADDSS/MULSS/SQRTSS/MINSS/CVTSI2SS, CVTSS2SD, CVTSD2SS),
and CVT edges (INT_MIN/MAX, 2^24+1, NaN/inf/out-of-range to int,
f64->f32 under every RC). Stdout and exit status are identical to the
interpreter. A hand-written `ssescalarstraddle` test puts
`addss xmm,[page_end-1]` across a 4 KiB page boundary: the JIT hands
back before the load and the interpreter completes it (or raises the
exact fault when the next page is unmapped); status/retired counts match.

**Measured decision.** 615,183,857-instruction scalar workload
(ROUNDS=60000): interpreter 16.05s (38.3 MIPS); narrow-helper JIT 3.37s
(182.6 MIPS), 99.99% compiled. Pinned paired scalar-interpreted
baseline -> narrow helper: median **0.190** (0.186-0.205, spread 9.8%),
outside noise: **5.3x faster**. `scalar_float_jit` is therefore **on by
default**; `x86_jit_scalar(0)` disables it and `x86_jit_scalar(1)` is
still the explicit test enabler.

**Tier semantics (unchanged, documented).** The helper inherits the
reference `fpu.F32/F64`: canonical NaN results (0x7fc00000), no DE
(denormal-operand) sticky bit, and CVTSS2SI's non-truncating form rounds
even rather than following MXCSR.RC. These are pre-existing decoded-tier
semantics, so the JIT is exact to the tier but not bit-for-bit to
hardware on those cases. Hardware DE/NaN-payload and CVTSS2SI rounding
remain decoded-tier projects, like packed flags.

**Correctness follow-up.** The divergence found while building the
battery was not the integer ALU path and not the scalar helper: the
module prologue loaded only *read* registers while the shared epilogue
stores every *written* register. The `setrc` inlining/strength
reduction only changed block boundaries and made it visible. See
Stage 4g.

### Stage 4g: shared-epilogue register liveness (2026-11-30)

**Root cause.** A compiled module is a prefix of one decoded block plus
an optional linked successor. Every exit -- a taken branch, a hand-back,
or the fallthrough -- goes through one shared epilogue that stores every
register in the module's written mask (`gprs_w` / `xmm_w`). The prologue
loaded only the read mask (`gprs` / `xmm_r`). A register written only on
a path that was not taken, or only after a hand-back point, therefore
had an uninitialized (zero) local, and the epilogue overwrote the
guest's value.

The first observed case was XMM0 at the `fold` loop entry in the scalar
battery. A temporary JIT/interpreter state trace showed the first
divergence at the loop head: the module starting at the loop's `jne`
had `xr=0, xw=1`, because the untaken fallthrough contained
`movss xmm0,[rip]` (the XMM mask marks a load destination written but
not read). GPR reads are conservatively over-marked, so the practical
case is XMM loads. The original "MXCSR RC loop counter" hypothesis was
a red herring: `noinline setrc` only moved the block boundaries and hid
the bug. The integer per-op path was not involved.

**Fix.** Load the union in the prologue: `gprs | gprs_w` and
`xmm_r | xmm_w`. A register not written on the executed path now keeps
its incoming guest value, so the shared epilogue store is correct on
every path (single-block, linked, and every hand-back). No per-path
store mask is needed.

**Regression.** `test/x86-64-jit.mjs` adds `sseuntakenxmm`: a
hand-written guest where a conditional branch skips a write-only
`movss`, with unsupported `rdtsc` barriers isolating the setup and
observation. The jcc module has `xr=0, xw=1`. On e0d9273 the JIT exits
0 while the interpreter exits 0xc0 (35 retired instructions on both);
after the fix both exit 0xc0. The scalar fixture no longer uses the
noinline workaround and now exercises the same invariant with all four
MXCSR rounding modes.

**Cost.** The union adds a prologue load only for a register written
but not read anywhere in the module (`xmm_w & ~xmm_r` for XMM; GPR
reads are over-marked). Deterministic Callgrind Ir (main b2d200d,
5M/10M): old 16.7692, fixed 16.5610 Ir/guest, **B/A 0.988**, within
noise. The fix is unconditional: correctness is not a benchmark
decision.

### Stage 4h: CVTSS2SI/CVTSD2SI MXCSR.RC (2026-11-30)

The non-truncating CVT-to-int forms rounded even regardless of MXCSR.RC.
`exec.zig` now uses `roundRm` (RNE roundEven, RDN floor, RUP ceil, RTZ
trunc) and the narrow helper mirrors it; the truncating CVTT forms stay
RTZ. Native vs tier now matches on all 16 test values x 4 RC modes
(results and PE flags), and `cvtss2si-rdn` pins RDN(-2.5) = -3 (old tier
returned -2). The scalar battery still compares interp == JIT across all
modes. Remaining decoded-tier gaps: DE sticky bit, NaN payloads, packed
float flags/rounding.

### Stage 4i: input-denormal (DE) sticky bit (2026-11-30)

**Design.** `src/cpu/fpu.zig` is shared with A64 and has no DE flag (A64
has a different exception model). The smaller exact design is an
**x86-only wrapper**: `denormF32`/`denormF64` and `nanF32`/`nanF64`
predicates in `exec.zig`, with `setDe` OR-ing MXCSR bit 1; the narrow
helper mirrors the same predicates. `fpu.zig` and the A64 paths are
untouched.

**Rules measured on the host (DAZ=0, FTZ=0).** DE is set when a source
operand in the *source* format is denormal for ADDSS/SUBSS/MULSS/DIVSS/
SQRTSS/MINSS/MAXSS, the SD forms, CVTSS2SD, CVTSD2SS, COMISS/UCOMISS and
CMPSS. It is **suppressed** when any source is NaN (qNaN or sNaN) and,
for DIV only, when the divisor is +-0 (that case reports ZE, not DE). It
is not set by CVTSS2SI/CVTTSS2SI/CVTSD2SI/CVTTSD2SI, by CVTSI2SS (no
denormal source), or by bitwise/MOV instructions. DE coexists with
PE/UE/OE and is sticky until MXCSR is reloaded/cleared.

**Not modeled.** DAZ=1 and FTZ=1 are pre-existing gaps: the tier neither
flushes denormal inputs/results nor suppresses DE under DAZ. The fixture
and native oracle use DAZ=FTZ=0; a DAZ=1 native probe diverges and is
documented rather than half-implemented.

**Tests.** `test/x86-64-ssebench-denorm.c` covers all four RC modes,
min/max denormals, f32 and f64, zero/+-inf/qNaN/sNaN, DE sticky and
clearing, UE/PE/OE interaction, CVT, COMISS/UCOMISS/CMPSS, and
divide-by-zero. NaN result payloads are canonicalized (the documented
gap) before folding, so the **native binary, interpreter and JIT** must
agree exactly; `measureElf` now has a `nativeOracle` mode that runs the
ELF on the host and compares status+stdout. It matches.

**Small NaN flag fix in the same round.** Scalar MINSS/MAXSS and
MINSD/MAXSD set IE for any NaN operand (the result remains the second
operand, whose payload/sign the tier already preserves); native now
matches. This is separate from payload propagation.

**Cost.** On the scalar microbenchmark (Callgrind 5M/10M), DE
instrumentation raises host Ir/guest from 65.13 (pre-DE) to 71.54,
**B/A 1.099 (9.85%)**. Range predicates plus denorm-first
short-circuiting reduced this from an initial 18.5%; the checks are
paid per scalar op even when no operand is denormal. This is the
scalar worst case (7z's scalar SSE share is tiny and was not separately
re-measured). Correctness is not a benchmark decision; an
fpu-integrated DE would remove duplicate exponent work but would touch
the shared A64 path.

### Stage 4j: compare IE, DAZ/FTZ, NaN scope (2026-11-30)

**COMISS/UCOMISS/CMPSS IE.** Native matrix (all eight predicates, both
operand orders, qNaN/sNaN, SS and SD):
- COMISS/COMISD (signaling) set IE for any NaN; UCOMISS/UCOMISD (quiet)
  set it only for sNaN.
- CMPSS/CMPSD set IE for sNaN on every predicate and for qNaN only on
  the signaling predicates 1,2,5,6 (0,3,4,7 are quiet). Legacy SSE
  ignores imm8 bits 3/4.
Implemented in `exec.zig`; the JIT does not translate compares. The
denorm fixture's `cmpnan` covers all predicates/orders/SS+SD and matches
the native oracle.

**DAZ/FTZ.** Both are x86-only MXCSR modes; model them in `exec.zig` and
the narrow helper, leaving `fpu.zig`/A64 untouched.
- DAZ (bit 6): denormal source operands of arithmetic, compares and CVT
  are replaced by signed zero; DE is suppressed; flags/results are those
  of the zeroed operation (so 0/0 and 0*inf become invalid).
- FTZ (bit 15): a denormal result of ADD/SUB/MUL/DIV/SQRT or CVTSD2SS
  is flushed to signed zero and UE|PE are set, even for an exact
  denormal. MIN/MAX do not flush (they select an operand); CVTSS2SD
  produces a normal f64; CVT-to-int and compares have no float result.
- FTZ keeps DE from a denormal input (DAZ=0); DAZ+FTZ zeroes inputs and
  flushes normal-input denormal results.
The native-oracle matrix covers both formats, all RC, DAZ/FTZ/both,
zero/+-inf/NaN, sticky/clearing; native == interpreter == JIT.

**Cost.** Callgrind scalar microbenchmark (5M/10M): pre-round 70.92,
DAZ/FTZ 75.30 Ir/guest, **B/A 1.062** with the monomorphised
DAZ=FTZ=0 fast path (the initial always-dynamic path was 1.159; moving
the slow path out of line reduced it to 1.062). The residual is the
per-call mode branch; the dynamic path runs only when a guest sets
DAZ/FTZ. Cumulative DE+DAZ/FTZ over pre-DE is 65.13 -> 75.30 (1.156).
This is the scalar worst case (7z's scalar share is tiny and was not
separately re-measured); correctness is not a benchmark decision.

**Packed.** Packed float remains inline wasm f32x4 (RNE, no MXCSR
flags/RC/DAZ/FTZ). Exact packed behavior stays a decoded-tier project;
this round does not change the packed JIT.

**NaN payload scope.** In the qNaN/sNaN payload matrix (both operand
orders, ADD/SUB/MUL/DIV/SQRT/MIN/MAX/CVT) the tier differs only in NaN
payload/sign bits; flags and non-NaN results match, and MIN/MAX now set
IE. An x86-only post-op wrapper is feasible: when the shared op returns
a canonical NaN and a source is NaN, replace it with the quieted source
payload according to the measured operand-order rules. It would add a
per-op payload fix to the scalar hot path, needs a complete
operand-order/both-NaN matrix, and would leave packed canonical, so it
is scoped as a decoded-tier change rather than implemented this round.
The denorm fixture canonicalizes NaN result payloads to keep the native
oracle meaningful on everything else. Measured matrix (p = payload,
q = quiet bit):

| inputs | native result (ADD/MUL) | tier result | flags |
|---|---|---|---|
| qNaN(p), 1 | qNaN(p) | qNaN(0) | same (none) |
| 1, qNaN(p) | qNaN(p) | qNaN(0) | same (none) |
| sNaN(p), 1 | qNaN(p\|q) | qNaN(0) | IE both |
| 1, sNaN(p) | qNaN(p\|q) | qNaN(0) | IE both |
| MIN/MAX(qNaN,1) | 1 | 1 | IE both (fixed) |
| MIN/MAX(1,qNaN) | qNaN(p) | qNaN(p) | IE both (fixed) |

Both-NaN operand order still needs the full matrix before a wrapper is
landed.

### Stage 4k: SSSE3/SSE4.1/SSE4.2 integer breadth (2026-11-30)

**Decode.** The 0F 38 map now covers PSHUFB/PACKUSDW plus PHADDW/D,
PHADDSW, PHSUBW/D, PHSUBSW, PMADDUBSW, PSIGNB/W/D, PABSB/W/D,
PBLENDVB, PTEST, PMOVSX/ZX (all six widths), PMULDQ, PCMPEQQ, PCMPGTQ
and PMULLD; the 0F 3A map (previously rejected) adds PALIGNR and
PBLENDW. All require the 66 prefix. PMOV memory operands record their
architectural size (2/4/8) in `ins.aux` so the interpreter/JIT read
exactly that many bytes.

**Interpreter.** Scalar-array semantics for every family, including
saturating PHADDSW/PHSUBSW and PMADDUBSW, PABS minInt wrapping, PSIGN
zero/negative rules, PALIGNR source-low/dest-high concatenation,
PBLENDVB's implicit XMM0 mask, PBLENDW immediates, PMOV sign/zero
extension chains, PMULDQ signed lane 0/2, PCMPEQQ/PCMPGTQ, and PTEST's
ZF/CF with OF/SF/AF/PF cleared.

**JIT.** Every demanded integer op is translated behind `simd_ok`:
PABS, PMOV chains (with exact-size memory loads), PHADD/PHSUB (lane
shuffles + add/sub/saturating add/sub), PMADDUBSW (extend/mul/pairwise
sat), PSIGN (neg/compare/and/or), PALIGNR (shuffle with the
source-low/dest-high mask), PBLENDVB/PBLENDW (bitselect), PMULLD,
PMULDQ (lane shuffle + extmul), PCMPEQQ/PCMPGTQ, and PTEST (any_true +
flag update, full RFLAGS). A second internal v128 scratch local is used;
the guest module ABI, register file and state model are unchanged.

**Tests/workload.** `test/x86-64-ssebench-sse4.c` runs every family in a
real loop with memory and register forms, plus an edge battery
(0x7fff/0x8000 saturation, minInt PABS, PMADDUBSW saturation, PMULDQ
sign/overflow, PACKUSDW clamps, PALIGNR 0..31, PBLEND masks, PTEST
extremes). `sse4straddle` checks a 4-byte PMOVZXBD at a page boundary
(handback, no over-read) and raw PTEST tests check the full low RFLAGS.
The native binary, interpreter and JIT match exactly (status
0xdd, hash 8cb246def1604edd on the 213M-insn run).

**Measurements.** 213,524,145-instruction workload: interpreter 7.72 s
(27.7 MIPS), JIT 2.12 s (100.7 MIPS), 89.06% compiled
(190,162,962 / 23,361,183). Callgrind marginal Ir (5M/10M): interpreter
**346.11**, JIT **80.76** Ir/guest, ratio 0.233 (**4.29x**). Pinned-style
paired CPU time (CPU 3, 7 pairs, same ELF, interpreter vs JIT): median
**B/A 0.279** (0.274-0.283, spread 3.2%), **3.59x**; absolute MIPS are
host-dependent.

**Deferred.** ROUNDPS/ROUNDSS (packed/scalar float hardware exactness is
the deferred packed-flags project; no workload demand), CRC32/PCMPxSTRx
(SSE4.2 scalar/string ops; integer per-op is frozen), and the existing
NaN-payload/packed-exactness projects. Packed float was not changed.

### Stage 4l: CRC32 and scalar ROUNDSS (2026-11-30)

**CRC32 (SSE4.2).** Decode `F2 0F 38 F0/F1` (r/m8 and r/m16/32/64,
destination r32 or r64); the interpreter implements CRC-32C with the
reflected polynomial `0x82f63b78`, little-endian source bytes and the
incoming CRC in the low 32 bits of the destination (upper bits zeroed).
The JIT translates it inline with an unrolled 8-round shift/xor per
byte (no helper call), exact-size memory reads and the normal GPR
destination path; the guest ABI/state is unchanged. The workload
`test/x86-64-ssebench-crc32.c` covers u8/u16/u32/u64 sources, the
`r64, r/m8` form, the standard CRC-32C check value and a software
cross-check; native == interpreter == JIT.

Measurements on 225,602,816 instructions: interpreter 6.83 s (33.0
MIPS), JIT 2.92 s (77.3 MIPS), 100% compiled; Callgrind marginal Ir
(5M/10M) **344.82 -> 71.47** Ir/guest (0.207, **4.82x**); paired CPU
time median **B/A 0.420** (0.395-0.427, **2.38x**).

**7-Zip md18.** The workload does not use CRC32/ROUNDSS: old and new
retire identical 34,629,341,139 guest instructions (99.87% compiled).
Tot was 180/180 (old) vs 179/179 (new), a timing-score difference; the
pinned 4G md18 paired run is median **0.975** (0.935-1.024), within
noise. Labeled host-dependent.

**ROUNDSS (scalar).** Decode `66 0F 3A 0A ib`; imm bits 1:0 select
RNE/RDN/RUP/RTZ, bit 2 uses MXCSR.RC, bit 3 suppresses PE; qNaN payload
is preserved, sNaN is quieted with IE, upper lanes are preserved, and
ROUNDSS does not set DE (native behavior). DAZ substitutes a signed
zero source. The interpreter and narrow helper implement it; the JIT
uses the scalar helper emitter. The native-oracle fixture covers all
imm modes/RC/DAZ, inf/zero/denormal, q/sNaN, high immediate bits and
upper lanes. ROUNDPS/packed remains deferred.

**PCMPESTRI/PCMPISTRI/PCMPESTRM/PCMPISTRM** were originally scoped out;
the correctness round below landed them.

### Stage 4n: completeness round (2026-11-30)

Direction change: this is a general x86-64 VM, so correctness and ISA
completeness come before further performance work. This round does not
change the JIT architecture or add performance claims.

**PCMPxSTRx.** `66 0F 3A 60-63` now implement PCMPESTRM/PCMPESTRI/
PCMPISTRM/PCMPISTRI exactly (see `exec.zig:pcmpstrOp`): explicit lengths
from |EAX|/|EDX| (or RAX/RDX with REX.W) saturating at 16/8, implicit
NUL-terminated lengths, unsigned/signed byte/word data, equal any /
ranges / equal each / equal ordered aggregation, the SDM's out-of-range
validity overrides, positive/masked-positive/negative/masked-negative
polarity, least/most-significant index or bit/unit mask output, and the
non-standard CF/ZF/SF/OF/AF/PF rules. The JIT does not translate them yet
(prefix hand-back), so `native == interpreter == JIT`.
`test/x86-64-ssebench-pcmp.c` differential-tests 10 data pairs x 13x13
length settings x all 256 imm8 values x all four instructions, plus
REX.W lengths and an unaligned memory operand, against the host.

**ISA audit.** `.agents/x86_64-isa.md` records the matrix. CPUID now
advertises only complete user-mode features: the FPU, MSR, SEP and MMX
bits are cleared (x87 remainder, no RDMSR/WRMSR, no SYSENTER/SYSEXIT,
no MMX register file); SSE/SSE2 remain advertised. This round also filled
low-risk instruction gaps: PMULHRSW; SSE4.1 PMINSB/SD/UW/UD, PMAXSB/SD/
UW/UD, PHMINPOSUW, MOVNTDQA, BLENDVPS/BLENDVPD, BLENDPS/BLENDPD and
ROUNDSD. `src/x86_64/tests.zig` adds a decode/execute regression list for
every implemented group, checks that out-of-map encodings stay `#UD`,
and asserts the CPUID advertisement. The top remaining gaps are the x87
remainder, the SSE4.1 0F 3A extract/insert/packed-float ops, and a future
VEX/EVEX front end (AVX/AVX2/BMI).

### Stage 4o: x87 completeness (2026-11-30)

Every 0xD8-0xDF x87 encoding now decodes; a valid x87 instruction is no
longer `#UD`. Added FISTTP, FBLD/FBSTP, FNCLEX/FNINIT, FLDENV/FNSTENV/
FSAVE/FRSTOR, FDECSTP/FINCSTP/FFREE/FNOP, FXTRACT, FPREM1 and
F2XM1/FYL2X/FYL2XP1/FSIN/FCOS/FSINCOS/FPTAN/FPATAN, and completed the
stack/tag-word/exception model (2-bit physical tag word, stack
overflow/underflow and indefinite results, FCW.RC for FIST/FST/FRNDINT/
FISTTP, and IE/DE/ZE/OE/UE/PE with inexactness proved from the integer
significands). FLDENV/FSAVE/FXSAVE now use the logical ST(i) order and
the abridged tag word; the harness starts with FNINIT state
(FCW=0x037f, FTW=0xffff).

`test/x86-64-ssebench-x87.c` is a native-oracle fixture for arithmetic,
conversions in all rounding modes, comparisons, stack/tag/overflow/
underflow, env/BCD, FXTRACT/FPREM/FPREM1/FSCALE/FRNDINT/FSQRT and
integer loads, and `test/x86-64-ssebench-x87arith.c` exercises the
add/sub/mul/div matrix in all four FCW.RC modes; native == interpreter ==
JIT. `tests.zig` adds a decode/execute regression covering one encoding
per x87 family and an exact-division case (the 1-ulp `1/(1/3)` result).

**CPUID:** FPU stays **clear**. The arithmetic core (add/sub/mul/div and
the integer/reverse/pop forms) now matches the hardware oracle bit for
bit in every FCW.RC mode, including f80 denormal results. The remaining
gaps are bit-exact transcendental finite-argument results, best-effort
FIP/FDP and the 14-byte env format. These are documented in
`.agents/x86_64-isa.md`.

### Stage 4p: SSE3/SSSE3/SSE4.1/SSE4.2 completeness (2026-11-30)

Filled the remaining 0F 38/0F 3A encodings so the four extensions are
complete for their XMM/GPR forms: SSE3 HADDPS/HADDPD/HSUBPS/HSUBPD
(0F 7C/7D) and the previously missing ADDSUBPS/PD execution; SSE4.1
ROUNDPS/ROUNDPD, PEXTRB/W/D/Q, EXTRACTPS, PINSRB, INSERTPS, PINSRD/Q,
DPPS, DPPD and MPSADBW. Extract/insert use the correct operand mapping
(ModRM.reg is the XMM source for extracts), exact m8/m16/m32/m64
memory sizes, zero-extension into GPR destinations and upper-lane
preservation/zeroing; MPSADBW implements the SRC/DEST offset and eight
SAD words; INSERTPS implements Count_S/Count_D/ZMASK.

CPUID now advertises SSE3 (ECX bit 0), SSSE3 (9), SSE4.1 (19), SSE4.2
(20), POPCNT (23) and CMPXCHG16B (13). Deviations are documented in
`.agents/x86_64-isa.md`: the SSSE3 MMX-register encodings remain
rejected (MMX is not advertised), and packed ROUNDPS/ROUNDPD/DPPS/DPPD
use the tier-consistent f32/f64 round-to-nearest helpers (packed
MXCSR.RC, packed exception/NaN-payload exactness and packed-memory
alignment are not modelled, matching the existing SSE packed tier).

`test/x86-64-ssebench-sse4.c` now covers the new instructions natively
(HADD/HSUB, all ROUND modes, PEXTR/PINSR/INSERTPS/EXTRACTPS, DPPS/DPPD,
MPSADBW on controlled normal floats and integer vectors); native ==
interpreter == JIT. A per-extension decode/execute regression in
`tests.zig` covers one encoding per instruction (and no valid encoding
returns #UD).

### Stage 4q: BMI1/BMI2, AES-NI and PCLMULQDQ (2026-11-30)

Added a minimal VEX decoder (2-byte C5 and 3-byte C4, 0F38/0F3A maps)
used only for BMI1/BMI2; every other VEX/EVEX encoding (including AVX
L=0) still raises `#UD`. Implemented ANDN, BEXTR, BLSI, BLSMSK, BLSR,
BZHI, MULX, PDEP, PEXT, RORX, SARX, SHLX and SHRX for 32/64-bit
register and memory forms, with the hardware flag rules (ANDN/BEXTR/
BLS*/BZHI clear CF/PF/AF/ZF/SF/OF then set ZF/SF and CF where
specified; MULX/PDEP/PEXT/RORX/SARX/SHLX/SHRX leave flags unchanged).

Implemented AES-NI (AESIMC/AESENC/AESENCLAST/AESDEC/AESDECLAST/
AESKEYGENASSIST with exact S-box, ShiftRows, MixColumns/inverse and key
schedule assist) and PCLMULQDQ (imm8 quadword selection and the exact
128-bit carry-less product). The carry-less multiply is a portable bit
loop; results are exact.

CPUID now advertises PCLMULQDQ (leaf 1 ECX bit 1), AES-NI (25), BMI1
(leaf 7 EBX bit 3) and BMI2 (8); AVX/AVX2 stay clear.

Native-oracle fixtures `test/x86-64-ssebench-aes.c` and
`test/x86-64-ssebench-bmi.c` (AES/PCLMUL and all BMI instructions, both
widths, flags) pass native == interpreter == JIT; `tests.zig` adds
per-extension no-#UD regressions and CPUID assertions.

### Stage 4r: AVX/AVX2 architecture and first subset (2026-11-30)

Extended the register file with the upper 128 bits of YMM0..YMM15 as
`ymm_hi[16][2]u64` appended after the x87 fields (offset 640; size
640 -> 896; ABI version 5 -> 6). Existing offsets are unchanged. Legacy
SSE preserves the upper half; VEX.128 zeroes it; VEX.256 writes both;
VZEROUPPER/VZEROALL clear it. FXSAVE/FXRSTOR stay XMM-only as on
hardware.

Generalised the VEX front end (2/3-byte, maps 0F/0F38/0F3A,
R/X/B/W/vvvv/L/pp; EVEX rejected) and decoded the first subset:
VMOVUPS/VMOVAPS/VMOVDQU/VMOVDQA 128/256 loads and stores (16/32-byte
alignment faults on the aligned forms), VADDPS/VSUBPS/VMULPS/VDIVPS,
VXORPS/VANDPS/VORPS, VPXOR/VPADDD, VSHUFPS, VBROADCASTSS, VPERM2F128
and VZEROUPPER/VZEROALL. 256-bit stores pre-probe all 32 bytes for
precise faults and go through the normal SMC-tracking write helpers.

`test/x86-64-ssebench-avx.c` (explicit VEX asm, so the surrounding C
stays baseline) is the native-oracle fixture, including the upper-lane
zero/preserve rules; `tests.zig` covers one encoding per instruction,
the misaligned VMOVAPS fault and out-of-subset VEX/EVEX #UD. AVX/AVX2
stay **unadvertised** (leaf 1 ECX 28 and leaf 7 EBX 5/28 clear).

### Stage 4s: AVX/AVX2 128/256-bit integer set (2026-11-30)

Completed Stage AVX-2 on top of the Stage 4r front end (no ABI change;
still version 6, still unadvertised). The whole 128/256-bit integer
subset is decoded and executed lane-wise by reusing the SSE helpers per
128-bit lane: VPAND/N/OR/XOR, VPADD/PSUB b/w/d/q and the saturating
forms, VPCMPEQ/GT b/w/d/q, VPMULL*/VPMADD*/VPMULHRSW, VPABS/VPSIGN,
VPMIN/MAX, VPHADD/SUB, VPSADBW/VPAVG, VPUNPCK, VPACK, VPSHUFB/D/HW/LW,
VPSLLDQ/VPSRLDQ, VPSLL/PSRL/VPSRA (imm and xmm count), VPALIGNR,
VPERMILPS/PD (imm and variable), VPERMD/PS/Q/PD, VPERM2I128, blends
(VBLEND*, VPBLEND*), VINSERT/VEXTRACTF128 and I128, VPMOVSX/ZX,
VPMOVMSKB, VPBROADCAST*, VBROADCASTSS/SD/F128/I128, VMASKMOV*,
VMOVNT*, VPTEST.

Cross-lane semantics were pinned to the host: VPERMD/VPERMPS take the
indices from VEX.vvvv and the data from r/m; VPERMILPD's variable
selector is bit 1 of each control qword; VMASKMOVDQU takes data from
ModRM.reg and the mask from ModRM.rm. The shared PALIGNR helper was
fixed for imm 16..31 (previously it read past the 16-byte halves), and
the immediate shift count is no longer masked to 7 bits (imm8 >= 128
must fold to zero/sign, not wrap).

`test/x86-64-ssebench-avx2.c` is a file-scope-asm native-oracle fixture
covering every group with register and memory forms, lane-crossing
permutes, masking, exact narrow operands, upper-lane rules and the
legacy preservation rule; native == interpreter == JIT (9,772 output
bytes). `tests.zig` adds a 169-encoding no-#UD corpus plus edge/fault
tests (PALIGNR 31/32, PSHUFB high-bit zero, VPERMD index mask, VEX.128
zero vs legacy preserve, page-straddling 256-bit store precise fault,
PMOVSX/VPBROADCAST exact sizes, masked-load fault suppression, NT
alignment faults, VMASKMOVDQU order).

### Stage 4t: AVX scalar/packed FP, conversions, FMA, variable shifts, gather (2026-12-01)

Completed Stage AVX-3 (no ABI change; still version 6, still
unadvertised). Scalar and the remaining packed FP: VADD/SUB/MUL/DIV/
MIN/MAX/SQRT SS/SD/PS/PD, VRCP/RSQRT SS/PS, VROUND SS/SD/PS/PD,
VCOMPARE with all 32 AVX predicates, VMOVSS/SD (both register forms,
load/store), VMOVHLPS/LHPS, VMOVLPS/LPD/HPS/HPD, VMOVUPD/VMOVAPD,
VUNPCK, VINSERTPS/VEXTRACTPS, VDPPS/DPPD, and the full scalar/packed
VCVT family. Scalar ops preserve SRC1's upper elements, zero the upper
YMM, and use the existing MXCSR.RC/DAZ/FTZ/exception machinery.

AVX2 variable shifts (VPSLLVD/Q, VPSRLVD/Q, VPSRAVD) use per-lane
counts. FMA3 (all four kinds, 132/213/231, PS/PD/SS/SD) uses the
vendored softfloat's exact fused `fma`. AVX2 gather implements all
eight forms plus the 128-bit QPS/QD two-element forms, with sequential
mask clearing, destination retention and fault suppression; VSIB is
decoded through new `Insn.sib`/`sib_index` fields.

`test/x86-64-ssebench-avx3.c` (file-scope asm, baseline C) covers every
group with register/memory forms, all compare predicates, RC/rounding,
conversions, variable shifts, FMA and gather; native == interpreter ==
JIT (14,680 output bytes). `tests.zig` adds a 132-encoding no-#UD
corpus plus semantic tests for moves/lane rules, compare
predicates/MXCSR.IE, NaN/DAZ/FTZ/RC, conversions, variable shifts, FMA
exactness/order and gather mask/fault behaviour.

Known tier deviations preserved: RCP/RSQRT are correctly rounded (not
the hardware approximation); invalid scalar results use the softfloat
NaN sign; packed conversions keep RNE/truncation independent of
MXCSR.RC. Remaining instruction gaps before advertisement: VADDSUB,
VHADD/HSUB, VMOVSLDUP/SHDUP/DDUP, VMOVMSK, VCOMISS/SD, VTESTPS/PD,
VPHMINPOSUW, VLDMXCSR/VSTMXCSR (all `#UD`), plus OSXSAVE/XSAVE and the
YMM save area.

### Stage 4u: remaining AVX, XSAVE/OSXSAVE and advertisement (2026-12-01)

Closed the AVX set and advertised AVX/AVX2/FMA. Added the remaining AVX
instructions and the VEX forms of every advertised SSE/SSE2/SSE3/SSSE3/
SSE4.1/SSE4.2/AES/PCLMUL instruction: VLDDQU, VMOVD/VMOVQ,
VPINSRB/W/D/Q, VPEXTRB/W/D/Q, VMPSADBW,
VPCMPISTRI/ESTRI/ISTRM/ESTRM,
VAESIMC/ENC/ENCLAST/DEC/DECLAST/KEYGENASSIST, VPCLMULQDQ,
VADDSUBPS/PD, VHADDPS/PD, VHSUBPS/PD, VMOVSLDUP/SHDUP/DDUP,
VMOVMSKPS/PD, VCOMISS/UCOMISS/COMISD/UCOMISD, VTESTPS/PD,
VPHMINPOSUW, VLDMXCSR/VSTMXCSR.

Implemented XSAVE/XRSTOR/XSAVEOPT and FXSAVE/FXRSTOR for user mode,
including the 64-byte XSAVE header, XSTATE_BV/XCOMP_BV validation, the
832-byte area for XCR0=7, the 16 YMM_Hi128 components at offset 576
taken from the ABI-6 `ymm_hi` field, selective restore, 64-byte
alignment faults and a whole-area pre-probe for precise faults. XCR0
starts at 7; XGETBV/XSETBV are implemented (XSETBV accepted under the
emulator's simplified privilege model). CPUID leaf 1 ECX now sets
FMA (12), XSAVE (26), OSXSAVE (27) and AVX (28); leaf 7 EBX sets AVX2
(5); leaf 0xD reports XCR0=7, area 832 and the YMM component (256 at
576), with XSAVEOPT but not XSAVEC/XSAVES.

`test/x86-64-ssebench-avx4.c` and `test/x86-64-ssebench-xsave.c` are
native-oracle fixtures (normalizing the x87 FIP/FDP/FOP fields, which
name the saving instruction) and pass native == interpreter == JIT.
`tests.zig` adds a 54-encoding no-#UD corpus, XGETBV/XSETBV/XCR0,
XSAVE/XRSTOR component selection, header validation, alignment and
page-straddle faults, FXSAVE-not-YMM, CPUID leaf 0xD and VTEST/VCOMISS/
MOVMSK/PHMINPOSUW tests.

Remaining outside the advertised bits: F16C (VCVTPH2PS/VCVTPS2PH),
SHA, GFNI, ADX and AVX-512 (ZMM/opmask state). Documented tier
deviations (VRCP/RSQRT approximation, softfloat NaN sign, packed
conversion RC) are unchanged.

### Stage 4v: F16C, SHA, GFNI, ADX and their advertisement (2026-12-01)

Implemented and advertised the remaining tractable feature bits. F16C
adds VCVTPH2PS/VCVTPS2PH with exact IEEE half conversion, imm8/MXCSR
rounding, denormal/overflow/NaN handling and sticky IE/DE/OE/UE/PE.
SHA adds SHA1RNDS4/SHA1NEXTE/SHA1MSG1/SHA1MSG2 and
SHA256RNDS2/SHA256MSG1/SHA256MSG2 from the Intel pseudocode (including
the implicit XMM0 operand). GFNI adds GF2P8MULB and
GF2P8AFFINEQB/AFFINEINVQB in legacy and VEX.128/256 forms on GF(2^8)
with the 0x11B polynomial and 8x8 affine matrices. ADX adds ADCX/ADOX
with exact selective CF/OF updates and other-flag preservation.

CPUID now sets leaf 1 ECX bit 29 (F16C), leaf 7 EBX bits 19 (ADX) and
29 (SHA), and leaf 7 ECX bit 8 (GFNI). XSAVEC/XSAVES and AVX-512 stay
unadvertised; their encodings remain `#UD`.

`test/x86-64-ssebench-feat.c` is the native-oracle fixture for all four
families (SHA state/message, GFNI legacy/VEX, ADX reg/mem 32/64 and
F16C conversions across imm and MXCSR modes, including stored MXCSR
flags) and passes native == interpreter == JIT. `tests.zig` adds a
37-encoding no-#UD corpus, ADCX/ADOX flag tests, GF(2^8) multiply and
PH2PS/PS2PH rounding/overflow/SNaN tests, and the advertised CPUID
assertions.

### Stage 4w: compact XSAVE formats, ABI 7 and first EVEX increment (2026-12-01)

Implemented and advertised XSAVEC/XSAVES/XRSTORS with the compact
format (XCOMP_BV bit 63, architectural init-state optimization, reset
of compact components omitted from XSTATE_BV, malformed-mask faults).
CPUID leaf 0xD.1 is now `0xB` (XSAVEOPT|XSAVEC|XSAVES). The native
fixture compares fully-modified buffers because the host's XSAVEC
modified-state tracking is implementation-specific.

Extended `struct kw_regs` to ABI 7 with the AVX-512 register file:
`zmm_hi256[32][2]`, `zmm_hi384[32][2]`, `zmm16_lo[16][2]`,
`zmm16_hi[16][2]`, `k[8]` appended after `ymm_hi` (size 896 -> 2496);
all prior offsets and the JIT's fixed GPR/XMM offsets are unchanged.
The JIT continues to interpret every AVX-512 instruction; no module
prologue/epilogue state was added.

Added the EVEX front end and the first unadvertised subset: VMOVDQU32/64
(register/memory/ZMM16..31), VADDPS/VADDPD 128/256/512, EVEX
upper-zeroing, full-vector `disp8*N`, and VZEROUPPER/VZEROALL clearing
bits 128..511 of ZMM0..15. Masking/zeroing/broadcast/SAE and all other
EVEX encodings stay `#UD`; AVX-512 CPUID bits and XCR0`0xE7` stay clear.
The staged AVX-512 ADR (state, EVEX decoding, XSAVE components, CPUID,
instruction groups and work estimates, "complete enough for AVX-512F")
is in `.agents/x86_64-isa.md`.

`test/x86-64-ssebench-xsavec.c` and `test/x86-64-ssebench-evex.c` pass
native == interpreter == JIT. `tests.zig` adds compact-save/restore,
init-state, XRSTORS and EVEX semantic/upper-zeroing tests.

### Stage 4x: AVX-512 Stage 1 (unadvertised, 2026-12-01)

No performance claims. Added EVEX merge/zero masking with k0-as-no-mask,
masked-off fault/alignment suppression, the VEX opmask instruction set
(KMOV/KAND/KANDN/KOR/KXOR/KXNOR/KNOT/KTEST/KSHIFT/KUNPCK), memory
broadcast and embedded rounding/SAE for packed FP, masked
VMOVAPS/APD/DQA/DQU8/16/32/64 moves, d/q packed integer arithmetic
(ADD/SUB/MUL/MIN/MAX/AND/OR/XOR) and VPCMPEQ/GT D/Q to k destinations,
all at 128/256/512. The JIT continues to interpret every EVEX opcode;
no compiled-path state or codegen changes were made.

`test/x86-64-ssebench-evex2.c` passes native == interpreter == JIT,
including MXCSR flags/rounding and masked-lane exception suppression.
`tests.zig` adds the semantics, 128/256, fault-suppression, invalid
encoding and CPUID-clear coverage. AVX-512 CPUID bits and XCR0 remain
clear; the next stages are in `.agents/x86_64-isa.md`.

### Stage 4y: AVX-512 Stage 2 (unadvertised, 2026-12-01)

No performance claims. Added the remaining Stage 2 compares/blends,
VPMOV narrowing/widening and mask conversions, shifts/rotates
(immediate/register/variable), VPTERNLOG, VPABS, saturating add/sub,
VPMADDWD/VPMADDUBSW and VSQRTPS/PD. The JIT still interprets all EVEX
instructions; no state or codegen changes. `test/x86-64-ssebench-evex3.c`
passes native == interpreter == JIT. Conversions (VCVT*), IFMA and
VBMI2 shifts remain future work and stay `#UD`.

### Stage 4z: AVX-512 Stage 2b/3 (unadvertised, 2026-12-01)

No performance claims. Added packed conversions, permutes/shuffles,
insert/extract/align, VPERMI2/T2, expand/compress, broadcasts and
512-bit VPSHUFB/VPSHUFD. JIT still interprets every EVEX instruction.
`test/x86-64-ssebench-evex4.c`/`-evex5.c` pass native == interpreter ==
JIT. VDBPSADBW, gather/scatter, scalar EVEX conversions, IFMA and
VBMI2 remain.

### Stage 4aa: gather/scatter, scalar conversions, XSAVE, AVX512F advertisement (2026-12-01)

No performance claims. Added EVEX gather/scatter, unsigned scalar
conversions, XCR0=0xE7 with opmask/ZMM_Hi256/Hi16_ZMM XSAVE components
and the CPUID leaf 0xD subleaves. AVX512F is now advertised; other
AVX-512 leaf-7 bits remain clear. The JIT still interprets all EVEX
instructions. `test/x86-64-ssebench-gather.c`, `-scalar-cvt.c` and
`-xsave512.c` pass native == interpreter == JIT.

### Stage 4ab: AVX-512 CD and VL advertisement (2026-12-01)

No performance claims. Added VPCONFLICTD/Q and VPLZCNTD/Q and
advertised AVX512CD and AVX512VL. BW/DQ/IFMA/VBMI remain clear. EVEX
continues to be interpreted; `test/x86-64-ssebench-cd.c` passes native
== interpreter == JIT.

### Stage 4ac: AVX-512 DQ advertisement (2026-12-01)

No performance claims. Added VFPCLASSPS/PD and VRANGEPS/PD and
advertised AVX512DQ. `test/x86-64-ssebench-dq.c` passes native ==
interpreter == JIT. BW/IFMA/VBMI remain clear; EVEX is still
interpreted.

### Stage 4ad: AVX-512 BW advertisement (2026-12-01)

No performance claims. Completed the byte/word integer set, saturating
narrowing, VDBPSADBW, VPALIGNR, VPSHUFHW/LW and VPERMW, and advertised
AVX512BW. `test/x86-64-ssebench-bw.c` passes native == interpreter ==
JIT. IFMA/VBMI remain clear.

### Stage 4ae: AVX2 hot-subset translation (2026-12-01)

No ISA or semantic changes. Added `ymm_hi` v128 locals beside the XMM
locals and translated the lane-wise hot VEX group: moves (128/256 with
alignment faults), integer/float bitwise, `VPADD/PSUB` B/W/D/Q,
`VPCMPEQD`, `VPSHUFB`, `VPSHUFD`, `VPERM2I128`, `VINSERT/EXTRACTF128`,
`VBROADCASTSS`, `VPBROADCASTB`, `VZEROUPPER/VZEROALL`. VEX.128 upper
zeroing is exact; 256-bit ops are two v128 lane ops; memory forms use
the existing TLB/fault hand-back path. EVEX is still interpreted.

Measurements: new `test/x86-64-ssebench-avx2loop.c` (20.87M insns)
interpreter 25.3 MIPS vs JIT 85.4 MIPS, 100.00% compiled; Callgrind
marginal Ir/guest 259.91 -> 16.58 (0.064, 15.7x); paired CPU median
B/A 0.159 (0.156-0.172, 6.3x). The broad `ssebench-avx2` fixture is
only 6.31% compiled (11.98M AVX interpreted) because it exercises ops
outside the group; JIT is 7% slower there (Callgrind 1.043), which
bounds the benefit of an incomplete VEX subset. 7-Zip md18 4G: 626.8
MIPS, 100.00% compiled, 74,452 interpreted (no regression vs the
615-655 MIPS baseline).

### Stage 4af: AVX2 Tot bisect and broad VEX coverage (2026-12-01)

The apparent full md18 `Tot 100/107` regression was host contention: the
run shared the pinned core with Callgrind/paired jobs. Interleaved A/B
on a quiet core (same ELF, harness CPUID mask `--isa=3`) gives
178/178-180/180 (AVX advertised) vs 178/178-179/179 (AVX masked), with
34.618G vs 34.626G guest instructions and 201.6 vs 201.6-202.5 MIPS.
The 4G window is 626.8 vs 613.6 MIPS, both 100.00% compiled. Policy:
keep the advertised bits; no CPUID gating; `--isa` is a diagnostic.

Extended the VEX translator to nearly the entire `ssebench-avx2.c` set
(compares, saturating, min/max, multiply-high, SAD, shifts, pack/unpack,
blends, packed float, shufps/pd, permil, permq/pd/perm d/ps, broadcasts,
movnt, pmovmskb, pmovsx/zx, vptest), reusing the SSE emitter per lane
with `lane_hi` and an alias temp. Broad fixture: 94.58% compiled,
Callgrind Ir/guest 393.75 -> 60.44 (6.5x), paired B/A 0.488 (2.05x).
7-Zip md18 4G: 610.5 MIPS, 100.00% compiled, 96 AVX interpreted; full
md18 Tot 178/178, AVX hand-backs 997 -> 54.

### Stage 4ag: masked moves and a first EVEX JIT subset (2026-12-01)

VEX masked moves are translated (per-element active loads, pre-checked
stores, zeroed masked-off lanes, implicit-RDI VMASKMOVDQU); the broad
AVX2 fixture reaches 99.63% compiled. EVEX now has a narrow JIT subset:
VL=128/256/512, regs 0..15, k0..7 as i64 locals, VMOVDQU8/16/32/64,
VMOVUPS/UPD, VPADDD/Q, VPSUBD/Q, VPAND/OR/XOR d/q, VPCMPEQD/Q to k,
VPBROADCASTD/Q (GPR), masked merge/zero for d/q and upper-quarter
zeroing. ZMM quarters 2/3 use the ABI zmm_hi256/zmm_hi384 words.
Masked DQU8/16, EVEX 58/59 memory broadcast, SAE and regs 16..31 hand
back. `test/x86-64-ssebench-evex6.c` (85.57M insns): 34.8 -> 284.3
MIPS (8.2x), 100% compiled, Callgrind 256.72 -> 18.87 Ir/guest (13.6x),
paired B/A 0.152 (6.6x). `ssebench-evex2` is 97.9% compiled and exact
(one-shot suite is warm-up bound). 7-Zip 4G 612.1 MIPS, no regression.

### Stage 4ah: closing the EVEX hand-back set (2026-12-01)

Added EVEX 58/59 VPBROADCASTD/Q from xmm/mem (decode + interpreter +
JIT), masked VMOVDQU8/16 via k-to-lane-mask expansion with merge/zero
and per-element stores, registers 16..31 (memory-backed quarters 0/1,
zmm_hi256/384 for 2/3), EVEX {1toN} memory broadcast for int/compare,
and VPCMPGTD/Q plus signed/unsigned VPCMPD/Q immediate predicates.
Fixed the mask-vector negation bug (`0 - (1<<bit)`) and the local
declaration for blocks that use only high registers or k. Extended
`ssebench-evex6.c`: 85.50M insns, 32.2 -> 254.7 MIPS (7.9x), 100%
compiled, Callgrind 258.04 -> 21.23 Ir/guest (12.2x), paired B/A
0.158 (6.3x). evex2 97.9% compiled; AVX2 99.63%; 7-Zip 4G 635.9 MIPS.

### Stage 4ai: EVEX FP-logical, permutes and VPTESTM (2026-12-01)

Translated EVEX FP logical PS/PD (AND/ANDN/OR/XOR, exact), VPERMILPS/
PD immediate/variable, VPERMD/Q/PS/PD (256/512), and VPTESTM/NM B/W/D/Q
to k, with masking/merge/zero and broadcast. EVEX FP arithmetic, sqrt,
FP compares and SAE/rounding stay in the interpreter: they set MXCSR
flags and honor embedded rounding, so JIT translation would change the
documented packed-float exactness. VPERMI2/T2, VSHUFF/VSHUFI, VALIGN,
VINSERT/EXTRACT, compress/expand and VPMOV*2M remain. Extended loop:
85.39M insns, 33.6 -> 250.7 MIPS (7.5x), 99.96% compiled, Callgrind
266.41 -> 28.50 Ir/guest (9.35x), paired B/A 0.168 (5.95x). evex2
97.9%; AVX2 99.63%; 7-Zip 4G 630.4 MIPS.

### Stage 4aj: packed-float exactness and the JIT decision (2026-12-01)

SSE/AVX packed FP now uses per-lane fpu.F32/F64 with RC, DAZ/FTZ,
DE and sticky flags for add/sub/mul/div/sqrt/min/max, all CMPPS/PD
predicates and DPPS/DPPD; ROUNDPS/PD were already exact, and EVEX
was already exact. The JIT stopped translating packed FP: the inline
wasm path cannot be exact, and the exact helper/spill route measures
1.184x the interpreter on ssebench-f32 (paired B/A 1.122-1.218), so
packed FP hands back. A mixed EVEX FP loop still benefits from
compiled integer scaffolding (Callgrind 260.54 -> 41.17, paired B/A
0.629). NaN payload/sign remains canonical (residual).

### Stage 4ak: EVEX non-FP permute/compress/expand (2026-12-01)

Translated VPERMI2/T2 B/W/D/Q/PS/PD (VPERMT2 snapshots the old
destination into `l_vtmp7..10` before the per-quarter stores),
VSHUFF/VSHUFI 32X4/64X2, VALIGND/Q, VINSERT/VEXTRACT F/I, compress/
expand D/Q/PS/PD (reg+mem, merge/zero), VPMOVM2* and VPMOV*2M,
VPSHUFB 512 and VPERMW. EVEX VSHUFPS/PD was added to the decoder and
interpreter. Interpreter fixes: VPERMI2*/T2* PS/PD element size and
VINSERT merge source (old DEST). New oracle `ssebench-evexperm2`.
`ssebench-evexperm2` loop: 99.77% compiled, paired B/A 0.300,
Ir/guest 277.22 -> 51.07. `ssebench-evex6`: 99.96% compiled, B/A
0.162, 260.81 -> 28.57. Capped 7-Zip 616.9 MIPS at 100% compiled.
Aliasing destination/table encodings and the remaining non-FP groups
(shift/ternlog/abs/sat/madd/gather/scatter/conflict/lzcnt/fpclass/
range/narrowing) still hand back.

### Stage 4al: EVEX shifts, ternlog, masks, narrowing (2026-12-01)

Translated VFPCLASSPS/PD (DAZ-aware), VPCONFLICTD/Q, VPLZCNTD/Q,
VRANGEPS/PD + scalar (normal path exact; hands back on NaN/denormal
because MXCSR IE/DE are not modelled), immediate/register/variable
shifts and rotates, VPTERNLOG, VPABS, saturating add/sub, VPMADDWD,
VPMADDUBSW, VPSADBW, VPSHUFD, the byte/word bin/pack/unpack/align/shuf
group, and VPMOV narrowing/extending families with exact memory sizes.
Fixed the interpreter's byte-narrowing disp8*N tuple. New oracles
evexint2/evexint3/evexmov2/evexrange. Loop measurements: evexint2
99.88% compiled, B/A 0.357, Ir/guest 277.03 -> 41.68; evexint3
99.72%, 0.432, 279.03 -> 35.46; evexmov2 99.82%, 0.373, 275.21 ->
48.77; capped 7-Zip 630.9 MIPS at 100%. Still out: gather/scatter,
VPDPBUSD, VPERMI2 aliasing and packed FP.

### Stage 4am: EVEX gather/scatter and last non-FP gaps (2026-12-01)

Translated VPGATHERDD/DQ/QD/QQ and VPSCATTERDD/DQ/QD/QQ at 128/256/512
with VSIB scale/disp, per-element mask-bit clearing, merge semantics,
destination zeroing above the gathered count, and fault suppression. A
no-state-change pre-check pass uses tlbRead/tlbWriteCheck; any miss,
page-straddle or code page hands back so the interpreter produces the
precise partial state/fault. Also translated the VPERMI2/T2 aliasing
encodings via the l_vtmp7..10 destination snapshot, VBLENDM (PS/PD/D/Q/
B/W, broadcast), and VDBPSADBW. Interpreter fix: gather zeroes bytes
above the gathered count (QD was leaving old bytes). New oracle
evexgather (single run 98.3% compiled). Loop: 99.36% compiled, B/A
0.498, Ir/guest 250.09 -> 52.93. 7-Zip 4G A/B shows no regression
(~600-640 vs ~560-590 MIPS, 100% compiled). Remaining: packed FP and
the VPBROADCASTB/W + k-broadcast forms.

### Stage 4an: EVEX broadcasts and exact packed NaN payloads
(2026-12-01)

Added the last non-FP EVEX broadcasts: VPBROADCASTB/W from GPR/memory/
xmm (decoder gained 0F38 78/79), VPBROADCASTD/Q from GPR/memory/xmm and
VPBROADCASTMB2Q/MW2D, with the usual mask/broadcast semantics. Packed
FP now propagates x86 NaN payloads/signs for ADD/SUB/MUL/DIV/SQRT/MIN/
MAX in SSE/AVX/EVEX (SRC1-first quieting, MIN/MAX return SRC2, negative
real-indefinite QNaN for invalid ops, SAE suppresses IE) via an x86-only
post-op wrapper; fpu/A64 untouched. New oracle ssebench-nanpayload;
packedfp/evex3 no longer normalize NaN bits. evexbcast loop: 99.57%
compiled, B/A 0.550, Ir/guest 250.21 -> 32.56. No non-FP EVEX hand-backs
remain; packed FP stays interpreted by policy.

### Stage 4ap: packed conversion exactness (2026-12-01)

`cvtLane` is the single lane implementation for the packed conversion
forms (dq2ps, ps2dq, ttps2dq, pd2ps, ps2pd, pd2dq, ttpd2dq, qq2ps,
qq2pd, ps2qq, pd2qq, udq2ps, udq2pd, ps2udq, pd2udq, dq2pd). It applies
DAZ, the DE sticky bit only when the destination is floating point
(float-to-integer never sets DE), the integer-indefinite invalid result,
RC (MXCSR or embedded), SAE suppression and FTZ. f32<->f64 conversions
use the x86 NaN rules (payload left-aligned or truncated, sNaN quieted)
instead of the shared canonical qNaN. EVEX runs it per lane; the VEX
path and the legacy SSE packed conversions call it too. `evex2Cvt`
gained form 27, EVEX `VCVTDQ2PD` (pp=2, W0, 0F E6), which was
undecoded. Scalar EVEX signed `VCVTSS/SD` conversions remain the
documented gap.

New oracle `test/x86-64-ssebench-cvt.c` (VEX/EVEX/legacy, 2,400 cases
over RC/DAZ/FTZ with NaN/denormal/inf inputs) passes native ==
interpreter == JIT. No JIT changes; conversions stay interpreted.

### Hardware-exact decoded-tier gaps (scope)

- **CVTSS2SI/CVTSD2SI non-truncating rounding:** *done (Stage 4h).*
- **DE (input-denormal) sticky bit:** *done (Stage 4i/4ap)* with the
  x86-only wrapper; fpu/A64 unchanged. DAZ/FTZ are handled in Stage 4j
  for the scalar tier and Stage 4ap for the packed conversions.
- **NaN payloads:** *done (Stage 4an/4ap).* Packed arithmetic propagates
  the SRC1/SRC2 qNaN and quiets sNaN; f32<->f64 conversions left-align or
  truncate the payload exactly. The shared `fpu` still canonicalizes, so
  the override stays in the x86-only wrappers.
- **COMISS/UCOMISS and CMPSS NaN flags:** *done (Stage 4j)* for the
  scalar tier.
- **DAZ/FTZ:** *done for the scalar tier (Stage 4j), packed arithmetic
  (Stage 4aj) and packed conversions (Stage 4ap).*
- **Packed-float flags/rounding/DAZ/FTZ:** *done in the interpreter*
  (Stage 4aj/4an); the JIT keeps packed FP out by exactness policy.

## 3. Decisions

### D1 - Execution model: single-block modules + one direct edge

Keep the current model: one `BEntry` prefix per module, optionally one
inlined direct call/jmp successor. **Do not build multi-block regions,
superblocks, or traces now.**

Rationale: the second-edge demand is 0.006% of dynamic exits; the gated
region regressed 3.3-7.9% and grew generated code 14.6%. A region model
would need to amortize more than one boundary to pay, which means a
shared region prologue/epilogue and different state masks - a much
larger change than the one that already failed.

Revisit only if a target workload shows **>5% of dynamic module exits at
a second edge**, or if a shared-prologue prototype shows the per-entry
cost can drop below the current single-block cost.

Validation/invalidation stays snapshot-based: `BEntry.jid` + the link's
decode id, `x86_64.state.code_epoch` for code rewrites/home changes, and
one revalidation of the inlined member on an epoch change. Page-fault
TLB flushes intentionally do not bump the epoch. Indirect call/jmp
targets stay in the block cache; a dispatch table is a separate
architecture decision, not part of a region.

### D2 - State: wasm locals with masked touched state

Keep:
- 16 GPRs in wasm locals (`l_x`..), loaded/stored **only if touched**;
  RFLAGS loaded if read/written and stored if written; FS/GS always.
- One pending full-flag ALU op, materialised at consumers, partial
  writers, memory ops (fault-before-flags), calls/ret/leave/jmp and
  exits. Partial CF for register ADC/SBB/INC/DEC is part of this model.
- Shifts keep CF/OF in `l_pcf`/`l_t2` and defer PF/ZF/SF.

The shared cold-flag exit is a **valid architectural option** (it is
exact and makes memory ADC/SBB's hot path smaller), but it is not
enabled because the workload has no qualifying sites. If flags ever
become the measured bottleneck, the next state-model change is a
**two-slot pending** model (inc/dec/imul/bit-scan or cross-block
predicates) plus one shared cold exit; it invalidates the current
`deferFlags` conditions and must be done as one architecture change.

### D3 - Module ABI and accounting

Keep `f(x, cpu, irqp, jl) -> i64` with `(retired << 8) | kind`:
`kind 0` finished (pc in `x[rip]`), `1` prefix hand-back, `2` stop
(interrupt/budget), `3/4/5` hand-back before load/store/code store.
Retired instructions are charged in bulk at exits (`ret_pending`);
backward branches subtract the whole prefix from `jl` before continuing
and check `*irq_pending`; a stop continues at the branch target, not the
block start. Module pool 4,096 slots; compile threshold 16 (1 with the
eager host cap).

A region would have to redefine this ABI (shared prologue/epilogue,
per-member masks, member-scoped retired counts). That is the main reason
not to take the region step casually.

### D4 - Memory and TLB

Keep the inline data-TLB fast path: index from `(va >> 8)`, compare the
last byte's page tag, load the add, add the VA; the write path folds the
code-page flag into the tag. A miss, page straddle, or code-page store
hands the op back before it runs.

The next coverage lever is the **page-straddling first instruction**
(two-page block metadata or a raw-byte micro-block), not per-op codegen.
Large-page/TLB-size changes are a separate architecture decision and
must keep the hand-back contract.

### D5 - SIMD/SSE strategy

SSE remains outside the subset until the state model reserves v128
locals and the host advertises a SIMD capability. The A64 tier already
does this with `jitcore.cap_simd` and a v128 per V register; the x86-64
emitter must mirror that before any SSE op is translated:

1. reserve v128 locals (and a v128 load/store mask) in the module ABI;
2. negotiate `cap_simd` through `kw_host_jit_caps` and keep the tier
   disabled for it if the binary/host lacks simd128;
3. stage loads/stores + PXOR, measure, then ALU/shuffle.

The earlier leading-SSE experiment (MOVUPS/MOVDQU/MOVDQA/MOVAPS/PXOR)
removed interpreted instructions but did not move Tot, so it is not a
reason to bypass this capability work.

### D6 - Hotness and compile policy

Keep block cache 16,384 entries, module pool 4,096, threshold 16. Keep
the new per-member instrumentation bounded (`hit_sample = 256`) and
host-side; it must never be on the emitted hot path. Do **not** chain
blindly; a future region must be gated by dynamic exit share, not
per-block ratios.

### D7 - Benchmark gates

Every decision uses `test/bench-x86-64-7z-paired.sh`: CPU 3, fixed 4G
md10, interleaved A/B, >=7 pairs, CPU-time ratios, load < 2.5, and
|median B/A - 1| < 5% means unresolved. Absolute MIPS/Totals are
labeled host-dependent. Per-op byte counts are diagnostic only, never a
substitute for a paired result.

## 4. Architecture-sensitive per-op optimizations

These are correct today but would be invalidated or need rework by the
listed architecture changes. Do not tune them further before the
architecture is fixed.

| optimization | invalidated by |
|---|---|
| lazy RFLAGS + `deferFlags` + partial CF | any second pending slot, cross-block flag liveness, region-shared flags |
| shared cold-flag exit (reverted) | same flag-model changes; region ABI |
| touched-GPR / RFLAGS masks | pinned registers, region-shared prologue/epilogue, v128 locals |
| FS/GS load gating + write-only GPR store mask | pinned registers, region-shared prologue/epilogue, a different XMM load/store policy |
| one-edge link (`link_len/jid/epoch`) | region/superblock model, block-cache layout, indirect-target policy |
| charge-at-exit / `ret_pending` | region/trace retired accounting, budget model |
| memory ADC/SBB partial CF (reverted) | flag model and cold-exit sharing |
| immediate-shift specialization (reverted) | none architectural; it is a per-op size trade, not to be redone without a paired win |
| op-size histogram / `noteOpSize` | diagnostic only; keep as a measurement tool |

## 5. Recommended architecture

**Single-block wasm64 modules with one directly linked successor, masked
touched state (load touched, store written, FS/GS only when used), one
lazy pending flag op, inline data-TLB with hand-back, and the fixed
`(retired << 8) | kind` ABI.** XMM0..15 are reserved as v128 locals
for a capability-gated SSE stage; the integer ABI and modules are
unchanged until an SSE op is enabled. SIMD stage 1 (mov/pxor + masked
XMM state) is now behind `simd_ok`; it is exact and shows a large win on
an SSE-heavy synthetic guest, with negligible coverage in 7-Zip.

Do not build a multi-block region for this workload. The hotness data
(0.006% second-edge demand) and the direct gated experiment (1.033-1.079
regression, +14.6% code) agree. The next architecture-level work should
reduce the residual interpreted tail (page-straddle first instructions,
then a capability-gated SSE stage) and quantify per-entry overhead,
rather than deepen chaining or chase per-op bytes.

## 6. Staged plan

- **Stage 0 (done):** freeze the architecture in this record, keep the
  bounded per-member instrumentation.
- **Stage 1 (done):** measured per-entry state cost and the page-straddle
  tail; implemented the exact FS/GS + write-mask refinement (neutral
  paired, smaller emitted state). No shared prologue/pinned registers and
  no two-page block: the data does not justify either.
- **Stage 2:** only if a workload reaches the >5% second-edge trigger,
  prototype a shared-prologue region behind a feature flag and gate it
  on dynamic exit share; otherwise skip.
- **Stage 3 (readiness done):** `cap_simd`, v128 locals 37..52 and the
  XMM representation are reserved; a v128 probe validates through the
  host. The two-slot pending-flag model and the actual SSE subset remain
  future standalone changes with their own paired measurements.
- **Stage 4a (done):** XMM state path + the first SSE stage (mov/pxor)
  behind `simd_ok`; exact, synthetic paired 0.134.
- **Stage 4b (done):** real SSE2 workload drove the second subset
  (packed ALU/compare, immediate shifts, unpack, PSHUFD/LW/HW, MOVSS/
  MOVSD); exact, paired 0.281 on the real workload.
- **Stage 4c (done):** minimal 0F 38 decode (PSHUFB/PACKUSDW), the
  demanded SSE2/SSSE3 subset, and the real workload; paired 0.259.
- **Stage 4d (done):** packed float inline (`ADDPS/SUBPS/MULPS/DIVPS/
  MINPS/MAXPS/SQRTPS/SHUFPS`); exact to the tier, paired 0.396.
- **Stage 4e (done, superseded):** host-table one-op exact helper,
  scalar SSE arithmetic/CVT. Exact but 11% slower paired, so it stayed
  off by default.
- **Stage 4f (done):** narrow `kw_x86_f32op` softfloat helper (result +
  MXCSR flags in one call, no decode/spill); scalar float is **on by
  default**, paired 0.190 (5.3x), exact to the tier.
- **Stage 4g (done):** shared-epilogue register-liveness fix; the old
  "MXCSR RC loop counter" symptom was an untaken write-only XMM load.
  Deterministic `sseuntakenxmm` regression; exact.
- **Stage 4h (done):** CVTSS2SI/CVTSD2SI MXCSR.RC rounding, mirrored in
  the narrow helper; native-checked, `cvtss2si-rdn` regression.
- **Stage 4i (done):** x86-only DE sticky bit + scalar MIN/MAX NaN IE;
  native-oracle denormal fixture; A64/fpu untouched.
- **Stage 4j (done):** compare predicate IE, DAZ/FTZ for the scalar tier
  and narrow helper, NaN-payload design/scope; native-oracle fixture.
- **Stage 4k (done):** SSSE3/SSE4.1/SSE4.2 integer breadth, native-oracle
  workload, JIT translation; 4.29x Callgrind and 3.59x paired.
- **Stage 4l (done):** CRC32 (inline unrolled JIT) and scalar ROUNDSS,
  with native-oracle tests; CRC 4.82x Ir / 2.38x paired; 7-Zip md18
  within noise.
- **Stage 4n (done):** PCMPxSTRx, ISA coverage matrix and CPUID
  alignment; SSE4.1 integer/bitwise gaps. No performance claims.
- **Stage 4o (done):** all x87 encodings decode; core arithmetic,
  conversions/rounding, comparisons, stack/tag, env/BCD, FPREM/FPREM1,
  FXTRACT and the transcendental instructions execute; native-oracle
  fixture. FPU stays clear for the documented bit-exactness gaps.
- **Stage 4p (done):** SSE3/SSSE3/SSE4.1/SSE4.2 complete for the XMM/GPR
  forms and advertised; remaining 0F 38/0F 3A encodings implemented.
- **Stage 4q (done):** BMI1/BMI2 via a minimal VEX decoder, AES-NI and
  PCLMULQDQ; advertised in CPUID with native-oracle fixtures.
- **Stage 4r (done):** AVX/AVX2 state/ABI (`ymm_hi`), VEX front end and
  the first decoded subset (moves, packed float arithmetic, logical/
  integer, shuffle/broadcast/perm2f128); unadvertised native-oracle
  fixture.
- **Stage 4s (done):** the 128/256-bit AVX/AVX2 integer set (Stage
  AVX-2) with native-oracle coverage and precise-fault/edge tests.
- **Stage 4u (done):** closed the remaining AVX instructions and the VEX
  forms of the advertised SSE set, implemented XSAVE/OSXSAVE/XCR0/
  XSAVEOPT and advertised AVX/AVX2/FMA.
- **Stage 4v (done):** F16C/SHA/GFNI/ADX with exact conversions,
  GF(2^8), SHA rounds and selective ADX flags, all advertised.
- **Stage 4w (done):** compact XSAVEC/XSAVES/XRSTORS, ABI 7 ZMM/opmask
  state and the first unadvertised EVEX subset.
- **Stage 4x (done):** AVX-512 Stage 1 (masking, opmask instructions,
  broadcast/SAE/rounding, masked moves, d/q integer arithmetic and
  mask compares); still unadvertised and fully interpreted.
- **Stage 4y (done):** AVX-512 Stage 2 (remaining compares, blends,
  VPMOV narrowing/widening/mask conversions, shifts/rotates, ternary,
  abs, saturating, madd and sqrt).
- **Stage 4z (done):** AVX-512 Stage 2b/3 conversions, permutes,
  expand/compress, broadcasts and 512-bit shuffles. Integer per-op
  performance stays frozen.

## 7. Consequences and risks

- The region question is settled for 7-Zip compress; a different
  workload (decompression, branch-heavy code) could change the dynamic
  share and must be measured before reopening it.
- Keeping one-edge linking leaves the 130 linked calls and 48 linked
  jmps as the only cross-block fast paths; indirect targets still pay a
  block-cache round trip.
- SIMD work is blocked on v128 local allocation and host capability
  negotiation; doing per-op SSE before that would be invalidated.
- The instrumentation is sampled and host-side; it adds a few counters
  per entry/exit only during each block's first 256 samples, so it does
  not change the emitted module or the hot path.

## Appendix A - Reproducing the hotness data

`test/x86-64-7z-jit.mjs` prints `sample_blocks`, `sample_hits`,
`sample_exits`, `edge2_sample_exits`, `edge2_ge32`, `edge2_half`,
`edge2_80`, `sample_done` after each run. The bounded sample is the
committed default (`hit_sample = 256`); a one-off full pass can raise
`hit_sample` to a large value to get the dynamic totals (the reported
0.006% came from `0x3fff_ffff`). Keep the default for normal runs.

## Appendix B - Paired results referenced here

| variant vs one-edge base | median B/A | min-max | verdict |
|---|---|---|---|
| immediate-shift specialization | 0.997 | 0.957-1.021 | within ±5% |
| three-block region (blind) | 1.019 | 1.006-1.047 | within ±5% |
| predicate-only jcc/cmov/setcc | 1.011 | 0.969-1.042 | within ±5% |
| shared cold + memory ADC/SBB | 0.989 | 0.936-1.010 | within ±5% |
| gated second edge | 1.033 / 1.079 | 1.009-1.058 / 1.019-1.107 | regressive |
| widened deferral only | 0.994 | 0.976-1.079 | within ±5% |

Load at those runs was 0.3-2.2; absolute 4G MIPS was ~604-670. The
region and all flat per-op variants are reverted.
