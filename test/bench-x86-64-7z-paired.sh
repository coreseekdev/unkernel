#!/bin/bash
# Paired, CPU-pinned 7-Zip benchmark for the x86-64 JIT.
#
# The host is shared: wall-clock Tot and MIPS move by several percent with
# other workloads (this container has 4 vCPUs and often a 100% process).
# Decisions therefore use a fixed 4G guest-instruction window, a dedicated
# CPU, and per-pair CPU-time ratios (B/A). Pairing cancels frequency drift;
# differences below ~5% are noise, not wins.
#
#   test/bench-x86-64-7z-paired.sh PREFIX_A PREFIX_B [DICT] [PAIRS]
#
# ELF defaults to /root/.cache/7z-agent/7zzs (official static 7-Zip 26.04);
# BENCH_CPU, INSNS and REPO can be overridden.
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
ELF=${ELF:-/root/.cache/7z-agent/7zzs}
CPU=${BENCH_CPU:-3}
INSNS=${INSNS:-4000957971}
A=${1:?usage: $0 PREFIX_A PREFIX_B [DICT] [PAIRS]}
B=${2:?usage: $0 PREFIX_A PREFIX_B [DICT] [PAIRS]}
DICT=${3:-10}
PAIRS=${4:-7}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

run() { # prefix tag -> "user sys wall" (last line of time output)
  local prefix=$1 tag=$2
  /usr/bin/time -f '%U %S %e' -o "$TMP/$tag.time" \
    taskset -c "$CPU" node "$REPO/test/x86-64-7z-jit.mjs" \
      "$prefix" "$ELF" --cap=4000000000 -- b 1 -mmt1 "-md$DICT" \
      >"$TMP/$tag.out" 2>&1 || true
  tail -n1 "$TMP/$tag.time"
}

mips() { awk -v n="$INSNS" '{t=$1+$2; if (t>0) printf "%.1f", n/t/1e6; else print "0"}'; }

echo "repo=$REPO cpu=$CPU dict=$DICT pairs=$PAIRS load=$(cat /proc/loadavg)"
ratios=()
for i in $(seq 1 "$PAIRS"); do
  # Alternate the order so a monotonic host drift affects both sides.
  if [ $((i % 2)) -eq 1 ]; then
    ta=$(run "$A" "a$i"); tb=$(run "$B" "b$i")
  else
    tb=$(run "$B" "b$i"); ta=$(run "$A" "a$i")
  fi
  ua=$(echo "$ta" | awk '{print $1+$2}')
  ub=$(echo "$tb" | awk '{print $1+$2}')
  ratio=$(awk -v a="$ua" -v b="$ub" 'BEGIN{if(a>0) printf "%.4f", b/a; else print 0}')
  ratios+=("$ratio")
  printf "pair %2d  A %6.2fs %7s MIPS   B %6.2fs %7s MIPS   B/A %.3f\n" \
    "$i" "$ua" "$(echo "$ta" | mips)" "$ub" "$(echo "$tb" | mips)" "$ratio"
done
printf '%s\n' "${ratios[@]}" | sort -n | awk '
  {r[NR]=$1}
  END{
    n=NR; med=(n%2)?r[(n+1)/2]:(r[n/2]+r[n/2+1])/2;
    printf "median B/A %.3f  min %.3f  max %.3f  spread %.1f%%\n", med, r[1], r[n], 100*(r[n]-r[1])/med
    printf "verdict: %s\n", (med > 1.05 || med < 0.95) ? "outside noise" : "within ±5% noise"
  }'
