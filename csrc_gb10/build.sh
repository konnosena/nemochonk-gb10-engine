#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
#
# Builds the GB10 (sm_121a) CUDA kernels of the engine with nvcc from CUDA 13.0 and places the shared
# libraries where the Python side loads them with ctypes:
#   vllm/models/mistral/mistral_large5/nvidia/{sw2,fidx,wyp,tpf,smqa,lmh}/_*_C.so
# The kernels are plain CUDA (extern "C" launchers, no PyTorch ABI coupling), so they are built on the host.
# Each library is written to a temporary file and renamed, so a running server keeps its mapped copy.
#
#   csrc_gb10/build.sh            # all kernels, except fpf7wd (only for the tests)
#   csrc_gb10/build.sh fidx       # only the named (sw2 sw2p fpf fpf6 fpf7 fpf7w fpf7wd fidx wyp wyr wyf tpf smqa lmh)
#   NVCC=/path/to/nvcc OUT_ROOT=/elsewhere csrc_gb10/build.sh
#   ARCH=120a csrc_gb10/build.sh fpf6 fpf7   # for a desktop GPU of the same generation (kernel tests)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
OUT_ROOT=${OUT_ROOT:-$REPO/vllm/models/mistral/mistral_large5/nvidia}
ARCH=${ARCH:-121a}
FLAGS=(-O3 -std=c++17 -shared -Xcompiler -fPIC -lineinfo)

command -v "$NVCC" >/dev/null || { echo "nvcc not found at $NVCC (set NVCC=...)"; exit 1; }
VER=$("$NVCC" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p')
case "$VER" in
  13.*) ;;
  *) echo "warning: nvcc $VER found; these kernels are tested with CUDA 13.0 (sm_121a needs >= 12.9)" ;;
esac

# name : source (relative to csrc_gb10/) : output directory (relative to OUT_ROOT) : library : extra flags
TARGETS=(
  "sw2:sw2/sw2_kernels.cu:sw2:_sw2_C.so:"
  "sw2p:sw2/sw2p_kernels.cu:sw2:_sw2p_C.so:"
  "fpf:sw2/fpf_kernels.cu:sw2:_fpf_C.so:"
  "fpf6:sw2/fpf6_kernels.cu:sw2:_fpf6_C.so:"
  "fpf7:sw2/fpf7_kernels.cu:sw2:_fpf7_C.so:"
  "fpf7w:sw2/fpf7w_kernels.cu:sw2:_fpf7w_C.so:"
  "fpf7wd:sw2/fpf7w_kernels.cu:sw2:_fpf7wd_C.so:-DFPF7_WATCHDOG"  # for the tests, built only when named
  "fidx:fidx/fidx_kernels.cu:fidx:_fidx_C.so:"
  "wyp:wyp/wyp_kernels.cu:wyp:_wyp_C.so:"
  "wyr:wyp/wyr_kernels.cu:wyp:_wyr_C.so:"
  "wyf:wyp/wyf_kernels.cu:wyp:_wyf_C.so:"
  "tpf:tpf/tpf_kernels.cu:tpf:_tpf_C.so:"
  "smqa:smqa/smqa_kernels.cu:smqa:_smqa_C.so:"
  "lmh:lmh/lmh_kernels.cu:lmh:_lmh_C.so:"
)

SELECTED=("$@")
want() { local w; for w in "${SELECTED[@]}"; do [ "$w" = "$1" ] && return 0; done; return 1; }

built=0
for t in "${TARGETS[@]}"; do
  IFS=: read -r name src sub lib extra <<<"$t"
  if [ ${#SELECTED[@]} -gt 0 ]; then want "$name" || continue; elif [ "$name" = fpf7wd ]; then continue; fi
  out="$OUT_ROOT/$sub"
  mkdir -p "$out"
  echo "[$name] $src -> $out/$lib"
  # shellcheck disable=SC2086
  nice -n 10 "$NVCC" "${FLAGS[@]}" -gencode "arch=compute_$ARCH,code=sm_$ARCH" $extra -o "$out/$lib.tmp" "$HERE/$src"
  mv -f "$out/$lib.tmp" "$out/$lib"
  built=$((built + 1))
done
[ "$built" -gt 0 ] || { echo "nothing built (unknown target name?)"; exit 1; }
echo "built $built kernel libraries with nvcc $VER"
