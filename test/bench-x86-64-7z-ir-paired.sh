#!/bin/bash
# Deterministic host-instruction count for 7-Zip JIT A/B decisions.
#
# Hardware PMU counters are not available in this VM (`perf stat -e
# instructions,cycles` => <not supported>; /sys/bus/event_source/devices/cpu
# is empty). Callgrind's Ir is a deterministic instruction counter instead:
# two runs of the same build at 10M and 20M guest instructions differ by
# ~0.05%, while CPU time under load spreads ~4%.
#
# Marginal host instructions per guest instruction cancels Node/V8 startup
# and most JIT compile cost:
#
#   Ir/guest = (Ir_high - Ir_low) / (guest_high - guest_low)
#
# Usage: bench-x86-64-7z-ir-paired.sh PREFIX_A PREFIX_B [DICT] [LOW] [HIGH]
# (LOW/HIGH are guest-instruction caps; defaults 10000000/20000000.)
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
ELF=${ELF:-/root/.cache/7z-agent/7zzs}
CPU=${BENCH_CPU:-3}
A=${1:?usage: $0 PREFIX_A PREFIX_B [DICT] [LOW] [HIGH]}
B=${2:?usage: $0 PREFIX_A PREFIX_B [DICT] [LOW] [HIGH]}
DICT=${3:-10}
LOW=${4:-10000000}
HIGH=${5:-20000000}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

run() { # prefix cap tag -> "ir guest"
  local prefix=$1 cap=$2 tag=$3
  taskset -c "$CPU" valgrind --tool=callgrind \
    --callgrind-out-file="$TMP/$tag.cg" \
    node "$REPO/test/x86-64-7z-jit.mjs" "$prefix" "$ELF" \
      --cap="$cap" -- b 1 -mmt1 "-md$DICT" \
      >"$TMP/$tag.out" 2>/dev/null || true
  local ir guest
  ir=$(awk '/^summary:/{print $2; exit}' "$TMP/$tag.cg")
  guest=$(awk -F= '/compiled_insns=/{gsub(",","",$2); c=$2}
                    /interpreted_insns=/{gsub(",","",$2); i=$2}
                    END{print c+i}' "$TMP/$tag.out")
  echo "$ir $guest"
}

marginal() { # prefix name -> prints Ir/guest
  local prefix=$1 name=$2 lo hi
  read -r lo_ir lo_g < <(run "$prefix" "$LOW" "$name-lo")
  read -r hi_ir hi_g < <(run "$prefix" "$HIGH" "$name-hi")
  awk -v a="$lo_ir" -v b="$hi_ir" -v c="$lo_g" -v d="$hi_g" \
    'BEGIN{ if (d>c) printf "%.4f", (b-a)/(d-c); else print "0" }'
}

echo "repo=$REPO cpu=$CPU dict=$DICT caps=$LOW/$HIGH load=$(cat /proc/loadavg)"
ma=$(marginal "$A" a)
mb=$(marginal "$B" b)
awk -v a="$ma" -v b="$mb" 'BEGIN{
  printf "A Ir/guest=%s  B Ir/guest=%s  B/A=%.4f\n", a, b, (a>0?b/a:0);
  printf "verdict: %s\n", (a>0 && (b/a > 1.05 || b/a < 0.95)) ? "outside ±5%" : "within ±5% noise"
}'
