# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""The engine on make_tiny.py's checkpoint with the flags of scripts/serve_gb10.sh: prefill time, prompt NLL, tokens.

Usage: tiny_engine.py [--env NAME=VALUE ...] [--rows 300 3000 9000] [--spec] [--save FILE] [--compare FILE]
--compare prints how far tokens and log-probabilities are from a run saved earlier with other --env.
--spec: speculative decoding as the script sets it up (needs make_tiny.py --mtp). A cut-down model accepts few drafts, so
the comparison also covers what the drafter reads after a prefill, taps and final readout, and its first logits.
"""

import argparse
import json
import os
import re
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
TEXT = ("README.md", "vllm/config/model.py", "docs/design/model_runner_v2.md")
SPEC = re.compile(r"MTP|FC3TAP|DRAFT|SPEC_SKIP")


def serve_env(script: str, drafter: str | None) -> dict[str, str]:
    """The engine flags of scripts/serve_gb10.sh, those for speculation with make_tiny.py's files in `drafter`."""
    env = {}
    for name, value in re.findall(r'-e ((?:SPARSE_W2|SW2|VLLM|NEMO|PYTORCH)\w*)=("[^"]*"|[^\s)]+)', script):
        if name == "NEMO_SCHED_FILE" or SPEC.search(name) and not drafter:
            continue
        value = value.replace("/drafter/$DRAFTER_FILE", f"{drafter}/drafter.safetensors")
        value = value.replace("/drafter/$DRAFT_VOCAB_FILE", f"{drafter}/draft_vocab.json")
        if ref := re.fullmatch(r'"\$(\w+)"', value):  # a variable of the script with a literal default
            default = r'=(?:"([^"$]*)"|([\w.]+)|\$\{\w+:-(\w+)\})'
            value = re.search("^" + ref[1] + default, script, re.M)
            if value is None:
                continue
            value = value[1] or value[2] or value[3]
        env[name] = value
    return env


def prompt_ids(model: str, count: int, vocab: int) -> list[int]:
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

    tok = Tekkenizer.from_file(os.path.join(model, "tekken.json"))
    ids = []
    for name in TEXT:
        with open(os.path.join(ROOT, name), encoding="utf-8") as f:
            ids += [i for i in tok.encode(f.read(), bos=False, eos=False) if i < vocab]
    return (ids * (count // len(ids) + 1))[:count]


def compare(old: dict, new: dict) -> None:
    for name, runs in old.items():
        for x, y in zip(runs, new[name], strict=True):
            same = next((i for i, (s, t) in enumerate(zip(x["tokens"], y["tokens"])) if s != t), len(x["tokens"]))
            first = max(abs(v - y["logprobs"][0].get(k, v)) for k, v in x["logprobs"][0].items())
            line = f"{name}: {same} of {len(x['tokens'])} tokens equal, first-token logprobs within {first:.1e}"
            if x["prompt"]:
                d = [abs(s - t) for s, t in zip(x["prompt"], y["prompt"], strict=True)]
                line += f", prompt logprobs: mean |diff| {sum(d) / len(d):.1e}, max {max(d):.1e}"
            print(line)
            for key in x.get("drafter", {}):
                s, t = (r["drafter"][key].float() for r in (x, y))
                print(f"  drafter {key}: relative difference {float((s - t).norm() / s.norm()):.4f}")


def watch_drafter(llm) -> dict:
    """Keep what the MTP drafter gets and returns in its latest step of more than 1 row per request."""
    worker = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker
    drafter, seen = worker.get_draft_model(), {}
    fuse, logits = drafter.fuse_target_hidden, drafter.compute_logits

    def watched_fuse(hidden_states):
        rows = hidden_states.shape[0]
        seen.clear()
        if rows > 16:
            seen["tap 3"], seen["tap 21"] = drafter.target_taps[:rows:16].unbind(1)
            seen["readout"] = hidden_states[::16]
            seen.update({k: v.cpu() for k, v in seen.items()})
        return fuse(hidden_states)

    def watched_logits(hidden_states):
        out = logits(hidden_states)
        if seen:
            seen.setdefault("first logits", out[:, drafter.draft_head[1]].cpu())
        return out

    drafter.fuse_target_hidden, drafter.compute_logits = watched_fuse, watched_logits
    return seen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/models/tiny-trunk")
    ap.add_argument("--env", nargs="*", default=[])
    ap.add_argument("--rows", nargs="+", type=int, default=[300, 3000, 9000])
    ap.add_argument("--max-num-batched-tokens", type=int, default=12288)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    ap.add_argument("--spec", action="store_true")
    ap.add_argument("--save", default="")
    ap.add_argument("--compare", default="")
    a = ap.parse_args()
    with open(os.path.join(ROOT, "scripts", "serve_gb10.sh"), encoding="utf-8") as f:
        script = f.read()
    env = serve_env(script, a.model if a.spec else None)
    os.environ.update(env | {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"} | dict(e.split("=", 1) for e in a.env))

    import torch

    from vllm import LLM, SamplingParams

    llm = LLM(
        a.model, skip_tokenizer_init=True, config_format="mistral", load_format="mistral", max_model_len=65536,
        max_num_batched_tokens=a.max_num_batched_tokens, max_num_seqs=8,
        gpu_memory_utilization=a.gpu_memory_utilization,
        enable_prefix_caching=True, disable_log_stats=False,
        speculative_config=json.loads(re.search(r"^SPEC_CFG='(.*)'", script, re.M)[1]) if a.spec else None,
    )  # fmt: skip
    drafter = watch_drafter(llm) if a.spec else {}
    ids = prompt_ids(a.model, max(a.rows) + 40000, 32768)
    results = {}

    def run(name: str, prompts: list[list[int]], tokens: int = 16, nll: bool = False) -> float:
        params = SamplingParams(
            temperature=0, max_tokens=tokens, ignore_eos=True, detokenize=False, logprobs=5,
            prompt_logprobs=0 if nll else None,
        )  # fmt: skip
        start = time.perf_counter()
        outs = llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)
        ms = (time.perf_counter() - start) * 1e3
        results[name] = [
            {
                "tokens": list(o.outputs[0].token_ids),
                "logprobs": [{k: v.logprob for k, v in lp.items()} for lp in o.outputs[0].logprobs],
                "prompt": [next(iter(d.values())).logprob for d in (o.prompt_logprobs or [])[1:]],
            }
            for o in outs
        ]
        return ms

    for j, rows in enumerate(a.rows):
        ms = []
        for i in range(5):
            start = 1000 * i + 100 * j + 17  # different text each time: no prefix-cache hits
            ms.append(run("time", [ids[start : start + rows]], tokens=1))
        print(f"prompt of {rows} tokens: {min(ms):.1f} ms to the first token (best of 5)", flush=True)
        run(f"prompt {rows}", [ids[:rows]], 1)
        results[f"prompt {rows}"][0]["drafter"] = dict(drafter)
        run(f"decode {rows}", [ids[:rows]], 64)
    del results["time"]
    run("nll", [ids[5000:11000]], 1, nll=True)
    run("mixed batch", [ids[20000 + 700 * k : 20400 + 1000 * k] for k in range(6)], 32)
    run("cached prefix", [ids[:2600] + ids[30000:30900]])
    nll = [-sum(r["prompt"]) / len(r["prompt"]) for r in results["nll"]][0]
    print(f"prompt NLL {nll:.5f}")
    if a.spec:
        print({m.name[17:]: m.value for m in llm.get_metrics() if re.search(r"spec_decode_num_\w+s$", m.name)
               and hasattr(m, "value")})
    if a.save:
        torch.save(results, a.save)
    if a.compare:
        compare(torch.load(a.compare), results)


if __name__ == "__main__":
    main()
