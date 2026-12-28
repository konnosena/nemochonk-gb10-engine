# NemoChonk GB10 Engine

A modified vLLM engine for serving **NemoChonk-Nano-95B-A7B-Preview** to several users at once on a single
**NVIDIA GB10** system.

## Target

| | |
|---|---|
| Hardware | NVIDIA GB10 (DGX Spark and OEM GB10 systems), 128 GB unified memory |
| Host software | NVIDIA driver 580 series, CUDA 13.0 toolkit (`/usr/local/cuda/bin/nvcc`), Docker with the NVIDIA Container Toolkit |
| Model | NemoChonk-Nano-95B-A7B-Preview (Mistral format: `consolidated-*.safetensors`, `params.json`, `tekken.json`) |
| Container | `vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1`, pinned by digest and pulled from Docker Hub |

## Features

- **Multi-user serving.** A scheduler that keeps decoding running while long prompts are prefilled in
  chunks, batch-aware pruning of routed experts during decode, up to 64 concurrent sequences, 256K context.
- **Prefill kernels for GB10 (sm_121a).** Fused routed-expert MLP (MXFP8 or NVFP4 activations x MXFP4
  weights on block-scaled tensor-core MMA), a chunked Gated DeltaProduct prefill that does not expand the
  Householder steps in memory, a fused sparse-attention indexer with in-kernel top-k, MXFP8 / NVFP4 copies of the INT4
  trunk for large batches, and GEMM tilings measured on GB10.
- **Speculative decoding.** The model's MTP layer drafts tokens with a 32K reduced draft vocabulary. The draft
  length follows the batch size: 2 tokens for one running request, 1 token for 2 to 12, none from 13 up. Where
  the output repeats the request's own prompt or output, copied tokens are verified instead (`SPEC=copy`, the default).
- **Image input.** The model's vision encoder is served too: requests may contain images next to text. The output is text.
- **Japanese drafter.** MTP drafter weights distilled on Japanese self-generated data, published at
  [`konnosena/nemochonk-nano-ja-mtp-drafter`](https://huggingface.co/konnosena/nemochonk-nano-ja-mtp-drafter).

## Performance

One GB10, configuration of `scripts/serve_gb10.sh`, idle server before each measurement.

**Prefill** (one request, prompt not in the prefix cache)

| Prompt length | Prefill speed | Time to first token |
|---|---:|---:|
| 8K | **11,230 tok/s** | 0.69 s |
| 32K | **12,650 tok/s** | 2.43 s |
| 128K | **11,880 tok/s** | 10.35 s |

Speed is prompt tokens divided by time to first token. The prompts were 7,716, 30,756 and 122,916 tokens
long; each row is the mean of two requests.

**Decode** (all users combined, 1,024 tokens per request, temperature 1.0)

| Concurrent users | Decode speed |
|---:|---:|
| 1 | **91 tok/s** |
| 8 | **307 tok/s** |
| 16 | **396 tok/s** |
| 32 | **559 tok/s** |

Measured with the published drafter; at 32 users no tokens are drafted. When one user has a file from the prompt
written out again with small changes, copied tokens raise the speed from about 120 to 210-220 tok/s.
`scripts/bench_gb10.py` runs a similar measurement against your own server.

## Accuracy and approximations

- **Quantization.** Weights are quantized when the model loads: INT4 (group size 32) for the trunk linear
  layers, INT4 (group size 128) for the output head and the draft head, MXFP4 routed experts with MXFP8
  activations, and MXFP8 for the attention and latent projections. Prefill chunks of 256 tokens or more use
  MXFP8 or NVFP4 (W4A4) copies of some trunk layers, and long prefill steps run the routed experts with NVFP4
  activations.
- **Output head.** With `head_moment.safetensors` in `DRAFTER_DIR`, steps with up to 16 output rows compute the full
  logits only for tokens that sampling can still choose (greedy, or within `min_p` of the top token). The others are
  left out by a statistical bound on a part of the columns. Requests with logprobs, penalties, a logit bias or no
  `min_p` use all columns. Without the file, the engine uses its previous INT4 head.
- **Routed-expert pruning during decode.** In decode batches of up to 64 tokens, each token may skip up to two
  of its ten routed experts: the lowest-weighted ones among the experts that no other token in the batch uses,
  so their weights are not read at all. Each token keeps at least eight experts. This is an approximation.
  Start with `MOE_PRUNE=0` to use the exact top-10 routing; decoding is then slower.
- **Measured effect.** In our measurements on Japanese and English text, the combined change in NLL stays
  within about +0.5%. Against the prefill kernels before them, the present ones change the prompt NLL by -0.9% on
  4K-token texts (English, Japanese, code) and by -0.4% on 32K-token texts (English, code).
- The drafter only proposes tokens. Every token is verified by the full model.

## Usage

### 1. Engine

```bash
git clone https://github.com/konnosena/nemochonk-gb10-engine
cd nemochonk-gb10-engine
```

### 2. Model weights

Download the model from its official repository (accept its terms on the model page first if asked):

```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir ~/models/NemoChonk-Nano-95B-A7B-Preview
```

### 3. Drafter

```bash
hf download konnosena/nemochonk-nano-ja-mtp-drafter \
  --local-dir ~/models/nemochonk-nano-ja-mtp-drafter
```

This includes `head_moment.safetensors`, statistics of the model's hidden states for a faster output head. Download the
repository again if your copy does not have it, or make the file with `scripts/make_head_moment.py`.

### 4. Install (once)

```bash
WORK_DIR=~/nemochonk-gb10 scripts/install_gb10.sh
```

This pulls the container image, builds the GB10 kernels with the host's nvcc (`csrc_gb10/build.sh`), and
installs this tree into a venv under `WORK_DIR` on top of the image's PyTorch. After an update of this tree, run
`csrc_gb10/build.sh` again; `serve_gb10.sh` does not start while a kernel library is missing.

### 5. Serve

```bash
MODEL_DIR=~/models/NemoChonk-Nano-95B-A7B-Preview \
DRAFTER_DIR=~/models/nemochonk-nano-ja-mtp-drafter \
WORK_DIR=~/nemochonk-gb10 \
scripts/serve_gb10.sh
```

Loading takes several minutes. The server then answers on port 8080 with model id `nemochonk-nano`, and a
short warm-up runs in the background. With `DETACH=1` the container runs in the background and the script
returns once the server is ready and warmed up (`docker stop nemochonk-gb10` stops it).

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "nemochonk-nano", "messages": [{"role": "user", "content": "こんにちは"}]}'
```

Images go into the same endpoint as a URL or as base64 data:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d @- <<EOF
{"model": "nemochonk-nano", "messages": [{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,$(base64 -w0 image.png)"}},
  {"type": "text", "text": "この画像に書かれている文字を書き出してください。"}]}]}
EOF
```

An image takes up to about 3,000 tokens; its longer side is scaled down to 1,540 pixels if it is larger. Image input is
checked to work, but its accuracy and speed are not measured yet. Audio and video are not supported by the model.

### Settings

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_DIR` | `~/models/NemoChonk-Nano-95B-A7B-Preview` | Model weights |
| `DRAFTER_DIR` | `~/models/nemochonk-nano-ja-mtp-drafter` | Drafter repository |
| `WORK_DIR` | `~/nemochonk-gb10` | venv, caches and logs |
| `PORT` | `8080` | API port |
| `HOST` | `127.0.0.1` | Bind address. `0.0.0.0` accepts clients from the network; the API has no authentication, so use it only on a trusted network. |
| `SPEC` | `copy` | `copy` uses the MTP drafter and, where the output repeats the request's own prompt or output (code edits, quotes), verifies up to 31 copied tokens per step instead (15 with several requests). `1` uses the MTP drafter only. `0` turns speculative decoding off (no drafter needed). `dflash2` uses a DFlash2 block drafter instead of the MTP drafter; experimental, not yet measured on GB10. |
| `DFLASH_DIR` | `~/models/NemoChonk-Nano-95B-A7B-DFlash2` | DFlash2 drafter (`config.json`, `model.safetensors`), for `SPEC=dflash2` |
| `KV_BYTES` | 32212254720 (`SPEC=copy`, `dflash2`), 33285996544 (`SPEC=1`), 35433480192 (`SPEC=0`) | KV cache size in bytes; set it empty for vLLM's automatic size |
| `MIN_P` | `0.005` | Default `min_p` for requests that do not set one (the model card recommends temperature 1.0, top_p 1.0, min_p 0.005). Empty = off |
| `MOE_PRUNE` | `1` | `0` = exact top-10 expert routing |
| `DETACH` | `0` | `1` = run in the background |
| `WARMUP` | `1` | `0` = skip the warm-up requests |
| `EXTRA_ENV` | empty | Space-separated `NAME=VALUE` pairs set in the container; they override the script's own settings (for A/B runs, see `scripts/ab_gb10.py`) |

All other engine settings are fixed in `scripts/serve_gb10.sh` to the tested configuration. Extra arguments
to `serve_gb10.sh` are passed to `vllm serve`. The server uses most of the unified memory; do not run other
GPU workloads at the same time. If the host runs short of memory, lower `KV_BYTES`.

### Benchmark

```bash
python3 scripts/bench_gb10.py prefill --sizes 8192,32768,131072
python3 scripts/bench_gb10.py decode --levels 1,8,16,32
```

## Layout

| Path | Contents |
|---|---|
| `vllm/` | The engine (vLLM with the GB10 changes; most of them under `vllm/models/mistral/mistral_large5/nvidia/`) |
| `csrc_gb10/` | CUDA kernels for sm_121a and `build.sh` |
| `scripts/` | Install, serve, warm-up, readiness check and benchmark scripts |

## 日本語の要約

NVIDIA GB10 (DGX Spark とその OEM 機) 1 台で NemoChonk-Nano-95B-A7B-Preview を多人数に配信するための、vLLM の改造版です。
GB10 向けの prefill カーネル、多人数向けのスケジューラと MoE の expert 間引き、MTP による投機的デコード、日本語向けの drafter を含みます。
文章のほかに画像の入力にも対応しています (出力は文章です)。
モデルの重みは公式の配布元から、drafter は Hugging Face の `konnosena/nemochonk-nano-ja-mtp-drafter` から取得し、`scripts/install_gb10.sh` のあと `scripts/serve_gb10.sh` で起動します。
expert の間引きは近似です。`MOE_PRUNE=0` で厳密な top-10 に戻せます。

## License

See [LICENSE](LICENSE) and [NOTICE](NOTICE).
