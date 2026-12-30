#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# record.sh: build the sm_120 probes and the worked examples in a scratch folder, run them one after another on the visible
# GPU and keep each output, as in recorded/. The skill folder itself is only read.
#   CUDA_VISIBLE_DEVICES=0 ./record.sh <output folder> [name ...]      default: every probe
# SANITIZER names the compute-sanitizer for racecheck_release, if it is not the one in PATH. Every program ends within about
# a minute. Run nothing else on that GPU: the timings are single-tenant numbers.
# int4 and the read-scoped rows of stage_release need a ptxas of CUDA 13.4 or newer; with an older toolkit set PTXAS to
# one (with_ptxas.sh) and those two programs are built with it.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: record.sh <output folder> [name ...]}
shift
mkdir -p "$out/bin"
out=$(cd "$out" && pwd)
gpu=(device_probe mma_kinds sparse int4 op_rates convert overlap w4a16 smem_feed latency handoff stage_release regalloc tma_sweep gather read_paths cluster cluster_copy cluster_memory clc launch_cost pdl_carveout sustained racecheck_release gemm w4a16_gemm gemm_power stress)
cpu=(isa_probe regcap format_error)   # format_error needs torch
[ $# -gt 0 ] || set -- "${gpu[@]}" "${cpu[@]}"

build() {   # source [program, extra flags]
  src=$here/$1.cu
  [ -f "$src" ] || src=$here/../examples/$1.cu
  [ -f "$src" ] || exit 0
  bin=$out/bin/${2:-$1}
  cc=(nvcc); extra=()
  if [ -n "${PTXAS:-}" ]; then case $1 in int4) cc=("$here/with_ptxas.sh"); extra=(-DHAVE_LDMATRIX_S4) ;; stage_release) cc=("$here/with_ptxas.sh"); extra=(-DREAD_FENCE=1) ;; esac; fi
  "${cc[@]}" -O3 -std=c++17 -I"$here" -gencode arch=compute_120a,code=sm_120a "${extra[@]}" "${@:3}" -o "$bin" "$src" 2>"$bin.log" || { cat "$bin.log"; echo "build failed: ${2:-$1}"; exit 1; }
}
export -f build
export here out PTXAS=${PTXAS:-}
builds=()
for name in "$@"; do
  builds+=("$name")
  [ "$name" != stress ] || builds+=("stress stress_unfenced -DUNFENCED")
  [ "$name" != racecheck_release ] || builds+=("stress stress_racecheck -DRACECHECK" "stress stress_racecheck_unfenced -DRACECHECK -DUNFENCED")
done
printf '%s\n' "${builds[@]}" | xargs -P 8 -I{} bash -c 'build {}'

racecheck() {   # nothing here is timed: every release form side by side, then the examples
  san=${SANITIZER:-compute-sanitizer}
  echo "# compute-sanitizer $("$san" --version | grep Version)"
  for form in 0 1 2 3 4 5 6; do
    "$san" --tool racecheck --racecheck-report all "$out/bin/racecheck_release" "$form" >"$out/bin/racecheck.$form.log" &
  done
  wait
  for form in 0 1 2 3 4 5 6; do
    log=$out/bin/racecheck.$form.log
    echo "$(grep '^form' "$log") | $(sed -n 's/^=* *\(RACECHECK SUMMARY.*\)/\1/p' "$log"), naming a missing fence: $(grep -c 'missing fence' "$log")"
  done
  for program in stress_racecheck stress_racecheck_unfenced; do   # the races of a launch are printed before its own line
    "$san" --tool racecheck "$out/bin/$program" 2>&1 | awk '/Error: Race reported/ {n++} /launched once/ {print $0 ", races reported: " n + 0; n = 0}'
  done
}
both_orders() { "$out/bin/cluster_memory" 0; "$out/bin/cluster_memory" 1; }
held_and_sweep() { "$out/bin/gemm_power"; "$out/bin/gemm_power" sms | tail -n +3; }
both_builds() { "$out/bin/stress"; "$out/bin/stress_unfenced" | tail -n +2; }
export -f racecheck both_orders held_and_sweep both_builds

for name in "$@"; do
  if [ -f "$here/$name.py" ]; then cmd=(python3 -I "$here/$name.py"); else cmd=("$out/bin/$name"); fi
  [ "$name" != racecheck_release ] || cmd=(bash -c racecheck)
  [ "$name" != cluster_memory ] || cmd=(bash -c both_orders)
  [ "$name" != gemm_power ] || cmd=(bash -c held_and_sweep)
  [ "$name" != stress ] || cmd=(bash -c both_builds)
  start=$SECONDS
  timeout 180 "${cmd[@]}" >"$out/$name.out" 2>&1 && status=ok || status="exit $?"
  echo "$name: $status, $((SECONDS - start)) s"
done
