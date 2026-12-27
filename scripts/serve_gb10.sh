#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
#
# Serve NemoChonk-Nano-95B-A7B-Preview on one NVIDIA GB10 (OpenAI-compatible API, model id "nemochonk-nano").
# Run scripts/install_gb10.sh once first. Every engine setting below is the tested configuration; only the
# variables in the first block are meant to be changed.
#
#   MODEL_DIR=~/models/NemoChonk-Nano-95B-A7B-Preview DRAFTER_DIR=~/models/nemochonk-nano-ja-mtp-drafter \
#     scripts/serve_gb10.sh                       # foreground (Ctrl-C stops it)
#   DETACH=1 ... scripts/serve_gb10.sh            # background container; waits until ready, then warms up
#   scripts/serve_gb10.sh --some-vllm-flag ...    # extra arguments are passed to `vllm serve`
#   SPEC=1 ... scripts/serve_gb10.sh              # MTP drafter only, without the copies of the default (SPEC=copy)
#   SPEC=dflash2 DFLASH_DIR=~/models/NemoChonk-Nano-95B-A7B-DFlash2 ... scripts/serve_gb10.sh
#                                                 # block drafter instead of the MTP one (not yet measured on GB10)
set -euo pipefail
ENGINE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

# ---------------------------------------------------------------- user settings
MODEL_DIR=${MODEL_DIR:-$HOME/models/NemoChonk-Nano-95B-A7B-Preview}   # weights from the official model repository
DRAFTER_DIR=${DRAFTER_DIR:-$HOME/models/nemochonk-nano-ja-mtp-drafter}  # drafter repository (safetensors + vocab json)
WORK_DIR=${WORK_DIR:-$HOME/nemochonk-gb10}       # venv (from install_gb10.sh), caches, logs
PORT=${PORT:-8080}
HOST=${HOST:-127.0.0.1}                          # 0.0.0.0 = reachable from the network (the API has no authentication)
SPEC=${SPEC:-copy}                               # speculative decoding: copy = MTP drafter + copies of repeated text, 1 = MTP drafter, dflash2 = DFlash2 drafter, 0 = off
DFLASH_DIR=${DFLASH_DIR:-$HOME/models/NemoChonk-Nano-95B-A7B-DFlash2}  # DFlash2 drafter (SPEC=dflash2 only)
DFLASH_K=${DFLASH_K:-15}                         # SPEC=dflash2: draft tokens per step (1-15); 7 needs less than half the state memory
DFLASH_INT4=${DFLASH_INT4:-1}                    # SPEC=dflash2: 1 = INT4 drafter MLPs (same acceptance, faster drafting), 0 = BF16
DFLASH_VOCAB=${DFLASH_VOCAB:-}                   # SPEC=dflash2: draft vocabulary json for a smaller draft head (acceptance unmeasured); empty = full head
# KV_BYTES                                       # KV cache pool in bytes; unset = tested size (below), empty = vLLM auto
MIN_P=${MIN_P-0.005}                             # default min_p for requests that do not set it; empty = vLLM default (off)
MOE_PRUNE=${MOE_PRUNE:-1}                        # 1 = decode-time routed-expert pruning (approximate), 0 = exact top-10
DETACH=${DETACH:-0}                              # 1 = run the container in the background
CONTAINER=${CONTAINER:-nemochonk-gb10}
WARMUP=${WARMUP:-1}                              # 1 = send warm-up requests once the server is up
EXTRA_ENV=${EXTRA_ENV:-}                         # space-separated NAME=VALUE for the container, override the settings below

# ---------------------------------------------------------------- fixed configuration
IMAGE=vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1@sha256:83ed4af2c538c67cb594874f64ab6eec0dcdde577f084cc99193a55d3d2c8c71
DRAFTER_FILE=nemochonk-nano-ja-mtp-drafter.safetensors
DRAFT_VOCAB_FILE=draft_vocab_32k.json
HEAD_FILE=head_moment.safetensors                # optional, in DRAFTER_DIR (scripts/make_head_moment.py): faster lm_head
MAXLEN=262144
MAXSEQS=64
MAXBATCHED=32768
GMU=0.88                                         # do not raise: start-up can run out of memory
# draft tokens per step by number of running requests: 1 -> K=2, 2-12 -> K=1, >= 13 -> no drafting
SPEC_CFG='{"method":"mtp","num_speculative_tokens":2,"num_speculative_tokens_per_batch_size":[[1,1,2],[2,12,1],[13,1024,0]]}'
# The same MTP depths, and up to 31 tokens (15 with several requests) copied from the request's own prompt and output when
# its last 12 occurred there before, or its last 8 in the prompt.
COPY_CFG='{"method":"mtp","num_speculative_tokens":31,"copy_min_match":12,"num_speculative_tokens_per_batch_size":[[1,1,2],[2,12,1],[13,1024,0]]}'
# DFlash2 proposes DFLASH_K tokens in one pass; adaptive verification picks how many of them the target checks. Every
# request holds a recurrent state per draft token, hence fewer requests. The drafter is trained to match the target's
# T=1 distribution, so sampled requests also sample their drafts. The target and the drafter have different config and
# weight formats.
DFLASH_CFG='{"method":"dflash","model":"/dflash","num_speculative_tokens":'$DFLASH_K',"num_speculative_tokens_per_batch_size":[[1,12,'$DFLASH_K'],[13,1024,0]],"enable_adaptive_verification":true,"draft_sample_method":"probabilistic","kv_cache_dtype":"auto","draft_load_config":{"load_format":"safetensors"}}'
DFLASH_MAXSEQS=32
if [ -z "${KV_BYTES+x}" ]; then
  # Steps of 32K tokens need working memory: with a larger pool, allocations fail during long prompts.
  case "$SPEC" in
    1) KV_BYTES=33285996544 ;;                   # the drafter layer takes 2 GiB
    copy) KV_BYTES=32212254720 ;;                # 3 GiB: drafter layer, states of the copied tokens, more CUDA graphs
    dflash2) KV_BYTES=32212254720 ;;             # drafter weights, draft distributions, state buffers: 3 GiB
    *) KV_BYTES=35433480192 ;;
  esac
fi
DISABLED_KERNELS="FlashInferCutedslMxfp8LinearKernel,FlashInferCutlassMxfp8LinearKernel,MarlinMxfp8LinearKernel,B12xNvFp4W4A16LinearKernel,FlashInferCuteDslNvFp4W4A16LinearKernel,MarlinNvFp4LinearKernel,MarlinLinearKernel,ConchLinearKernel,CutlassW4A8LinearKernel,MacheteLinearKernel,B12xMxfp8LinearKernel,EmulationMxfp8LinearKernel"

# ---------------------------------------------------------------- checks
NV=$ENGINE_DIR/vllm/models/mistral/mistral_large5/nvidia
[ -f "$MODEL_DIR/tekken.json" ] || { echo "MODEL_DIR=$MODEL_DIR does not look like the model directory (no tekken.json)"; exit 1; }
[ -x "$WORK_DIR/venv/bin/vllm" ] || { echo "no venv in WORK_DIR=$WORK_DIR; run scripts/install_gb10.sh first"; exit 1; }
for so in sw2/_{sw2,sw2p,fpf,fpf6,fpf7,fpf7w}_C.so fidx/_fidx_C.so wyp/_{wyp,wyr,wyf}_C.so tpf/_tpf_C.so \
  smqa/_smqa_C.so lmh/_lmh_C.so; do
  [ -f "$NV/$so" ] || { echo "missing kernel library $so; run csrc_gb10/build.sh"; exit 1; }
done
SPEC_ARGS=(); SPEC_ENV=(); DRAFTER_MOUNT=()
case "$SPEC" in 0|1|copy|dflash2) ;; *) echo "SPEC=$SPEC: expected 1, copy, dflash2 or 0"; exit 1 ;; esac
if [ "$SPEC" = "copy" ]; then SPEC_CFG=$COPY_CFG; fi
if [ "$SPEC" = "1" ] || [ "$SPEC" = "copy" ]; then
  [ -f "$DRAFTER_DIR/$DRAFTER_FILE" ] && [ -f "$DRAFTER_DIR/$DRAFT_VOCAB_FILE" ] || {
    echo "DRAFTER_DIR=$DRAFTER_DIR needs $DRAFTER_FILE and $DRAFT_VOCAB_FILE (or run with SPEC=0)"; exit 1; }
  DRAFTER_MOUNT=(-v "$DRAFTER_DIR":/drafter:ro)
  SPEC_ARGS=(--speculative-config "$SPEC_CFG")
  SPEC_ENV=(
    -e VLLM_ML5_MTP_TAPS=1 -e VLLM_ML5_MTP_OVERLAY=/drafter/$DRAFTER_FILE
    -e VLLM_ML5_DRAFT_VOCAB=/drafter/$DRAFT_VOCAB_FILE -e VLLM_SPEC_SKIP_K0=1
    -e VLLM_ML5_FC3TAP_INT4=1 -e VLLM_ML5_MTP_PRUNE=1 -e VLLM_ML5_MTP_QPRUNE=1 -e VLLM_ML5_MTP_TWIN=1
    -e VLLM_ML5_MTP_TAPS_FUSED=1 -e VLLM_ML5_MTP_SHORTCUT_PRE=1 -e VLLM_ML5_MTP_HQ=1
    -e VLLM_ML5_GDP_DEC_REPLAY=1
  )
elif [ "$SPEC" = "dflash2" ]; then
  [ -f "$DFLASH_DIR/config.json" ] && [ -f "$DFLASH_DIR/model.safetensors" ] || {
    echo "DFLASH_DIR=$DFLASH_DIR needs config.json and model.safetensors (or run with SPEC=1 or SPEC=0)"; exit 1; }
  grep -q DFlash2DraftModel "$DFLASH_DIR/config.json" || {
    echo "DFLASH_DIR=$DFLASH_DIR does not hold a DFlash2 drafter (architecture DFlash2DraftModel)"; exit 1; }
  MAXSEQS=$DFLASH_MAXSEQS
  DRAFTER_MOUNT=(-v "$DFLASH_DIR":/dflash:ro)
  SPEC_ARGS=(--speculative-config "$DFLASH_CFG" --config-format auto --performance-mode interactivity)
  SPEC_ENV=(-e VLLM_DFLASH_WINDOW_SKIP=1 -e VLLM_SPEC_SKIP_K0=1 -e VLLM_ADAPTIVE_VERIFICATION_PROFILE_RANDOM=1
    -e VLLM_DFLASH_INT4="$DFLASH_INT4")
  if [ -n "$DFLASH_VOCAB" ]; then
    [ -f "$DFLASH_VOCAB" ] || { echo "DFLASH_VOCAB=$DFLASH_VOCAB does not exist"; exit 1; }
    DRAFTER_MOUNT+=(-v "$DFLASH_VOCAB":/draft_vocab.json:ro)
    SPEC_ENV+=(-e VLLM_ML5_DRAFT_VOCAB=/draft_vocab.json -e VLLM_DFLASH_DRAFT_VOCAB=1)
  fi
fi
HEAD_MOUNT=()
if [ -f "$DRAFTER_DIR/$HEAD_FILE" ]; then HEAD_MOUNT=(-v "$DRAFTER_DIR/$HEAD_FILE":/$HEAD_FILE:ro); fi
GEN_ARGS=()
if [ -n "$MIN_P" ]; then GEN_ARGS=(--override-generation-config "{\"min_p\": $MIN_P}"); fi
KV_ARGS=()
[ -n "$KV_BYTES" ] && KV_ARGS=(--kv-cache-memory-bytes "$KV_BYTES")

mkdir -p "$WORK_DIR/logs" "$WORK_DIR/cache"
[ -f "$WORK_DIR/nemo_knobs.json" ] || echo '{}' > "$WORK_DIR/nemo_knobs.json"
echo "serve_gb10: model=$MODEL_DIR spec=$SPEC kv_bytes=${KV_BYTES:-auto} moe_prune=$MOE_PRUNE port=$HOST:$PORT"

ENV_ARGS=(
  -e HF_HOME=/work/hfcache -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -e HUMMING_CACHE_DIR=/work/cache/humming -e TRITON_CACHE_DIR=/work/cache/triton
  # quantization: INT4 trunk (group 32), INT4 lm_head / draft head (group 128), attention + latent kept in MXFP8
  -e VLLM_ML5_ONLINE_INT4=1 -e VLLM_ML5_INT4_LM_HEAD=1 -e VLLM_ML5_INT4_GROUP_SIZE=32
  -e VLLM_ML5_HEAD_SCREEN=/$HEAD_FILE
  -e VLLM_ML5_INT4_HEAD_GROUP_SIZE=128 -e VLLM_ML5_KEEP_ATTN=1 -e VLLM_ML5_KEEP_LATENT=1
  -e VLLM_DISABLED_KERNELS="$DISABLED_KERNELS"
  # decode-time routed-expert pruning (batches of <= 64 tokens, never fewer than 8 of the 10 experts per token)
  -e VLLM_ML5_MOE_PRUNE="$MOE_PRUNE" -e VLLM_ML5_MOE_PRUNE_MIN_KEEP=8 -e VLLM_ML5_MOE_PRUNE_TAU=1.0
  -e VLLM_ML5_MOE_PRUNE_MAX_TOKENS=64 -e VLLM_ML5_MOE_PRUNE_STATS=0 -e VLLM_ML5_MOE_PRUNE_V2=1
  # routed experts: exact zero-skipping W2 for decode, fused CUDA kernels for prefill
  -e SPARSE_W2=1 -e SW2_PROBE=0 -e SW2_MAX_TOKENS=512 -e SW2_FUSE_RELU2=1
  -e SW2_CUDA_PF=1 -e SW2_FUSED_PF=1 -e SW2_FUSED_WS=1 -e SW2_FUSED_X4=0
  -e SW2_FUSED_V6=1 -e SW2_FUSED_V6_MIN_M=1200 -e SW2_FUSED_V6_PF=2 -e SW2_FUSED_V6_PF_MAX_M=1000000
  -e SW2_FUSED_V6_CPA=1 -e SW2_FUSED_V6_CPA_MIN_M=4096
  -e SW2_SCALE4=1 -e SW2_FUSED_V7=1 -e SW2_FUSED_V7_PF2=2 -e SW2_FUSED_V7_WIDE_MIN_M=20000
  # Gated DeltaProduct prefill / decode kernels
  -e VLLM_ML5_GDP_FAST_EXPAND=1 -e VLLM_ML5_GDP_WY=1 -e VLLM_ML5_GDP_WY_CKPT=1 -e VLLM_ML5_GDP_WY_CPREP=1
  -e VLLM_ML5_GDP_WY_RECUR_PF=1 -e VLLM_ML5_GDP_WY_VCONV=1 -e VLLM_ML5_GDP_WY_CUDA_RECUR=1
  -e VLLM_ML5_GDP_CONV_FUSE=1 -e VLLM_ML5_GDP_CONV_FUSE_SPEC=1
  -e VLLM_ML5_GDP_FUSE_IN=1 -e VLLM_ML5_GDP_FUSE_WY=1 -e VLLM_ML5_GDP_FUSE_NORM=1
  # prefill-only MXFP8 / NVFP4 copies of the INT4 trunk, tuned GEMM tilings, router
  -e VLLM_ML5_TRUNK_MX8=1 -e VLLM_ML5_TRUNK_MX8_MIN_TOKENS=256 -e VLLM_ML5_TRUNK_MX8_TARGETS=gdp_in,gdp_out,shared,dense
  -e VLLM_ML5_TRUNK_FP4=gdp_in,shared_w1 -e VLLM_ML5_TRUNK_TUNE=1 -e VLLM_ML5_TRUNK_TUNE_MIN_M=256
  -e VLLM_ML5_ROUTER_X3=1 -e VLLM_ML5_ROUTER_X3_MIN_TOKENS=256 -e VLLM_ML5_ROUTER_X3_STACK=1
  -e VLLM_ML5_RELU2_MX8=1 -e VLLM_ML5_WIDE_HQ=1 -e VLLM_ML5_WIDE_DEFER=1 -e VLLM_ML5_GATED_HQ=1
  -e VLLM_ML5_WIDE_HQ_DSA=1
  -e VLLM_ML5_WIDE_S8=1 -e VLLM_ML5_W1_FUSE=1 -e VLLM_ML5_UP_W2_FUSE=1 -e VLLM_ML5_DECAY_BETA_FP4=1
  -e VLLM_ML5_ROUTER_MX8=1
  # sparse attention indexer
  -e VLLM_IDX_PREFILL_HEADS=16 -e VLLM_IDX_FUSED_TOPK=1 -e VLLM_IDX_ONEPASS=1 -e VLLM_ML5_SMQA_PREFILL_FP8=1
  -e VLLM_ML5_SMQA_UNION=1
  # decode kernels
  -e VLLM_ML5_DB_GEMV=1 -e VLLM_ML5_DB_GEMV_MAX_M=4 -e VLLM_ML5_ROUTER_GEMV_MAX_M=4 -e VLLM_MINP_SPLIT=1
  -e VLLM_ML5_GDP_DEC_FUSED=1
  # scheduler: keeps decode running while long prompts are prefilled in chunks
  -e NEMO_SCHED=1 -e NEMO_DUTY=1 -e NEMO_DECODE_SHARE=0.5 -e NEMO_PREFILL_CHUNK=1408 -e NEMO_SHORT_PROMPT=8192
  -e NEMO_BUSY_BUDGET=8192 -e NEMO_SCHED_FILE=/work/nemo_knobs.json
)
SERVE_ARGS=(
  --host "$HOST" --port "$PORT"
  --max-model-len "$MAXLEN" --max-num-seqs "$MAXSEQS" --max-num-batched-tokens "$MAXBATCHED"
  --gpu-memory-utilization "$GMU" "${KV_ARGS[@]}" "${SPEC_ARGS[@]}" "${GEN_ARGS[@]}" "$@"
)
read -ra EXTRA <<<"$EXTRA_ENV"
EXTRA_ARGS=()
for kv in "${EXTRA[@]}"; do EXTRA_ARGS+=(-e "$kv"); done
DOCKER_ARGS=(
  --init --name "$CONTAINER" --gpus all --ipc=host --network host
  --ulimit memlock=-1 --ulimit stack=67108864
  -v "$WORK_DIR":/work -v "$ENGINE_DIR":/work/src:ro -v "$MODEL_DIR":/model:ro "${DRAFTER_MOUNT[@]}" "${HEAD_MOUNT[@]}"
  "${ENV_ARGS[@]}" "${SPEC_ENV[@]}" "${EXTRA_ARGS[@]}"
  --entrypoint /work/src/scripts/container_serve.sh
)

WHOST=$HOST; [ "$WHOST" = "0.0.0.0" ] && WHOST=127.0.0.1
if [ "$DETACH" = "1" ]; then
  LOG=$WORK_DIR/logs/serve_$(date +%Y%m%d_%H%M%S).log
  docker run -d --rm "${DOCKER_ARGS[@]}" "$IMAGE" "${SERVE_ARGS[@]}" >/dev/null
  ( docker logs -f "$CONTAINER" >"$LOG" 2>&1 & )
  echo "container $CONTAINER started, log: $LOG"
  "$ENGINE_DIR/scripts/wait_ready.sh" "$CONTAINER" "$WHOST" "$PORT"
  if [ "$WARMUP" = "1" ]; then python3 "$ENGINE_DIR/scripts/warmup.py" --base "http://$WHOST:$PORT" || true; fi
  echo "stop with: docker stop $CONTAINER"
  exit 0
fi
if [ "$WARMUP" = "1" ]; then
  # background; never fails the start. It waits for /v1/models itself.
  ( python3 "$ENGINE_DIR/scripts/warmup.py" --base "http://$WHOST:$PORT" </dev/null || true ) &
fi
exec docker run --rm "${DOCKER_ARGS[@]}" "$IMAGE" "${SERVE_ARGS[@]}"
