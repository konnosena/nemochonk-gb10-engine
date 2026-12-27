# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""The engine on make_tiny.py's checkpoint with the flags of scripts/serve_gb10.sh: prefill time, prompt NLL, tokens.

Usage: tiny_engine.py [--env NAME=VALUE ...] [--rows 300 3000 9000] [--spec] [--save FILE] [--compare FILE]
--compare prints how far tokens and log-probabilities are from a run saved earlier with other --env.
--spec: speculative decoding as the script sets it up (needs make_tiny.py --mtp). A cut-down model accepts few drafts, so
the comparison also covers what the drafter reads after a prefill, taps and final readout, and its first logits.
Prompts of different length that are prefilled in one step are also compared, by the states they leave, with each alone.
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
    script = re.sub(r'^elif \[ "\$SPEC" = "dflash2" \].*?^(?=else|fi)', "", script, flags=re.M | re.S)  # another drafter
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


def watch_states(llm) -> list:
    """Collect, per prefill step, the conv and recurrent states in the slots of its requests (first and last GDP)."""
    worker = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker
    gdps = [m for m in worker.get_model().modules() if hasattr(m, "_conv_state_and_weight")]
    steps = []

    def keep(gdp, args, output):
        metadata = gdp._metadata()
        if metadata is not None and metadata.num_prefills and not metadata.num_decode_tokens:
            slots = metadata.prefill_state_indices.long()
            conv, recurrent = gdp._conv_state_and_weight()[0][slots, :, :3], gdp.kv_cache[1][slots]
            steps.append([(c.float(), r.float()) for c, r in zip(conv, recurrent)])

    for gdp in (gdps[0], gdps[-1]):
        gdp.register_forward_hook(keep)
    return steps


def watch_drafter(llm) -> dict:
    """Keep what the MTP drafter gets in the latest prefill, and the logits of its first draft after it."""
    worker = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker
    drafter, seen = worker.get_draft_model(), {}
    fuse, logits = drafter.fuse_target_hidden, drafter.compute_logits

    def watched_fuse(hidden_states):
        rows = hidden_states.shape[0]
        if rows > 16:
            seen.clear()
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
    ap.add_argument("--max-model-len", type=int, default=65536)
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
        a.model, skip_tokenizer_init=True, config_format="mistral", load_format="mistral", max_model_len=a.max_model_len,
        max_num_batched_tokens=a.max_num_batched_tokens, max_num_seqs=8,
        gpu_memory_utilization=a.gpu_memory_utilization,
        enable_prefix_caching=True, disable_log_stats=False,
        speculative_config=json.loads(re.search(r"^SPEC_CFG='(.*)'", script, re.M)[1]) if a.spec else None,
    )  # fmt: skip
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
                "cached": o.num_cached_tokens,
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
    drafter = watch_drafter(llm) if a.spec else {}
    for rows in a.rows:
        run(f"prompt {rows}", [ids[:rows]], 64)
        results[f"prompt {rows}"][0]["drafter"] = dict(drafter)
    del results["time"]
    run("nll", [ids[5000:11000]], 1, nll=True)
    batch = [ids[20000 + 700 * k : 20400 + 1000 * k] for k in range(6)]
    steps = watch_states(llm)
    run("mixed batch", batch, 32)
    together = steps[:2]
    print(f"mixed batch: {len(together[0])} of {len(batch)} prompts prefilled in one step; states of each against alone")

    def after(prompt: list[int]) -> list:
        steps.clear()
        run("alone", [prompt], 1)
        return [layer[0] for layer in steps[:2]]

    def show(name: str, x: list, y: list) -> None:
        d = [float((s - t).norm() / t.norm()) for a, b in zip(x, y) for s, t in zip(a, b)]
        print(f"  {name}: first GDP conv {d[0]:.3f} recurrent {d[1]:.3f}, last GDP conv {d[2]:.3f} recurrent {d[3]:.3f}")

    for k in range(len(together[0])):
        runs = []
        for _ in range(2):
            assert llm.reset_prefix_cache()
            runs.append(after(batch[k]))
        show(f"{len(batch[k])} tokens, batch", [layer[k] for layer in together], runs[0])
        show(f"{len(batch[k])} tokens, alone", runs[1], runs[0])
    prompt = ids[:2600] + ids[30000:30900]
    after(ids[:2600])
    hit = after(prompt)
    print(f"cached prefix: {results['alone'][0]['cached']} of {len(prompt)} tokens; states against no cache")
    assert llm.reset_prefix_cache()
    show("cached", hit, after(prompt))
    del results["alone"]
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
