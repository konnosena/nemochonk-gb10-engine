#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
#
# Container entry point used by scripts/serve_gb10.sh (do not run it on the host).
# Mounts: /work = WORK_DIR (venv, caches), /work/src = this repository (read-only), /model = the weights,
# /drafter = the drafter repository. Arguments are passed to `vllm serve`.
# RUN_SCRIPT=<path in this repository>: run that Python script with the flags of the server instead.
set -euo pipefail
cd /work
export HF_HOME=/work/hfcache
export PYTHONPATH=/work/src          # the image ships its own vllm; this tree must win
export VLLM_PLUGINS=""               # do not load the plugins bundled with the image
export TRITON_CACHE_DIR=/work/cache/triton
export VLLM_CACHE_ROOT=/work/cache/vllm
export FLASHINFER_WORKSPACE_BASE=/work/cache/flashinfer
export TORCHINDUCTOR_CACHE_DIR=/work/cache/inductor
export CUDA_CACHE_PATH=/work/cache/nv
mkdir -p /work/cache
if [ -n "${RUN_SCRIPT:-}" ]; then exec /work/venv/bin/python "/work/src/$RUN_SCRIPT"; fi
exec /work/venv/bin/vllm serve /model \
  --served-model-name nemochonk-nano \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --mm-encoder-attn-backend TORCH_SDPA \
  "$@"
