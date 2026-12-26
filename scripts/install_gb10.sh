#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
#
# One-time setup on an NVIDIA GB10 host (DGX Spark or an OEM GB10 system):
#   1. pull the pinned vLLM container image (not redistributed here; pulled from Docker Hub by digest),
#   2. build the GB10 CUDA kernels on the host (csrc_gb10/build.sh, CUDA 13.0 nvcc),
#   3. create a venv in WORK_DIR on top of the image's packages and install this tree into it (editable,
#      with the upstream precompiled vLLM binaries for aarch64 / CUDA 13.2, so vLLM's own C++ is not compiled).
#
#   WORK_DIR=~/nemochonk-gb10 scripts/install_gb10.sh
# Needs: docker with the NVIDIA container toolkit, /usr/local/cuda/bin/nvcc (CUDA 13.0), network access.
set -euo pipefail
ENGINE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORK_DIR=${WORK_DIR:-$HOME/nemochonk-gb10}
IMAGE=vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1@sha256:83ed4af2c538c67cb594874f64ab6eec0dcdde577f084cc99193a55d3d2c8c71
PRECOMPILED_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2   # upstream vLLM wheel providing the C++/CUDA ops

command -v docker >/dev/null || { echo "docker not found"; exit 1; }
mkdir -p "$WORK_DIR"

echo "== 1/3 docker pull"
docker pull "$IMAGE"

echo "== 2/3 GB10 kernels"
"$ENGINE_DIR/csrc_gb10/build.sh"

echo "== 3/3 venv + editable install (inside the image)"
docker run --rm --gpus all --network host \
  -v "$WORK_DIR":/work -v "$ENGINE_DIR":/work/src \
  -e PIP_CACHE_DIR=/work/.pipcache \
  -e VLLM_USE_PRECOMPILED=1 \
  -e VLLM_PRECOMPILED_WHEEL_COMMIT="$PRECOMPILED_COMMIT" \
  -e VLLM_MAIN_CUDA_VERSION=13.2 \
  -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
  --entrypoint bash "$IMAGE" -c '
  set -e
  git config --global --add safe.directory /work/src
  mkdir -p /work/.pipcache
  if [ ! -x /work/venv/bin/pip ]; then
    if command -v uv >/dev/null; then uv venv --seed --system-site-packages --python /usr/bin/python3 /work/venv
    else python3 -m venv --system-site-packages /work/venv; fi
  fi
  cd /work/src
  /work/venv/bin/pip install "setuptools>=78.1.1,<81.0.0" "setuptools-rust>=1.9.0,<1.14" "setuptools-scm>=8"
  nice -n 10 /work/venv/bin/pip install -e . --no-build-isolation -c /work/src/scripts/constraints_gb10.txt
  chown -R "$HOST_UID:$HOST_GID" /work/venv /work/.pipcache /work/src
  echo INSTALL_DONE'
echo "installed into $WORK_DIR/venv; start the server with scripts/serve_gb10.sh"
