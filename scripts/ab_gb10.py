#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""A/B of engine flags on one GB10: speed and quality of each flag set in one table (standard library only).

  csrc_gb10/build.sh                                # once: the server needs the kernel libraries
  MODEL_DIR=... DRAFTER_DIR=... WORK_DIR=... python3 scripts/ab_gb10.py
  python3 scripts/ab_gb10.py --configs base,previous,dflash2,base

`base` is serve_gb10.sh with its defaults. `previous` is the older configuration: the flags of the fused prefill
kernels off, SPEC=1 with its KV cache size, steps of up to 12288 tokens and no smaller budget while requests decode.

For each configuration it starts scripts/serve_gb10.sh in a container of its own (CONTAINER, default nemochonk-ab;
the other settings of that script apply as usual), measures and stops the container. It refuses to start while PORT
or the container name is taken. Stop any other GPU work first: the server needs most of the memory.
--base URL measures a server that is already running instead, once per entry of --configs (for tests).

A second `base` run shows the drift between identical runs; it is the noise that speed differences are held against.
The NLL change is relative to `base`, not to an unquantized reference.
"""

import argparse
import json
import math
import os
import random
import re
import signal
import socket
import statistics
import subprocess
import threading
import time
import urllib.request

from bench_gb10 import PROMPTS, model_id, stream_chat

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPTS)

# the settings of serve_gb10.sh that `previous` turns off
PREVIOUS_ENV = [f"VLLM_ML5_{n}=0" for n in (
    "GDP_FUSE_IN", "GDP_FUSE_WY", "GDP_FUSE_NORM", "WIDE_S8", "W1_FUSE", "UP_W2_FUSE", "DECAY_BETA_FP4", "ROUTER_MX8",
    "SMQA_UNION")] + ["SW2_SCALE4=0", "SW2_FUSED_V7=0", "SW2_FUSED_V7_PF2=0", "SW2_FUSED_V7_WIDE_MIN_M=0",
                      "NEMO_BUSY_BUDGET=0"]
# name: (settings of serve_gb10.sh, EXTRA_ENV, extra `vllm serve` arguments)
CONFIGS = {
    "base": ({}, [], []),
    "previous": ({"SPEC": "1", "KV_BYTES": "41666288693"}, PREVIOUS_ENV, ["--max-num-batched-tokens", "12288"]),
    "dflash2": ({"SPEC": "dflash2"}, [], []),
}

DECODE_PROMPTS = {
    "ja": PROMPTS[0],
    "en": PROMPTS[1],
    "code": "Write a Python LRU cache class with type hints, docstrings and unit tests. Show the complete code.",
}
EDIT_FILE = "scripts/bench_gb10.py"  # its text follows the question: the answer repeats it
EDIT_QUESTION = ("Rename the function stream_chat to chat_stream in this file. Do not plan or explain. "
                 "Reply with the whole changed file only.")
NLL_TEXTS = {
    "en": "docs/features/speculative_decoding/README.md",
    "code": "vllm/config/model.py",
    "ja": "scripts/ab_ja.txt",
}
TOGETHER = (300, 700, 1200, 1800, 2600, 3500, 4600, 6000)  # prompt tokens


def post(base, path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def read(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        return f.read()


def corpus():
    """Real code to build long prompts from (about 1 MB)."""
    folder = os.path.join(ROOT, "vllm", "config")
    return "".join(read(os.path.join(folder, n)) for n in sorted(os.listdir(folder)) if n.endswith(".py"))


def spec_counters(base):
    with urllib.request.urlopen(base + "/metrics", timeout=60) as r:
        text = r.read().decode()
    return {k: sum(float(v) for v in re.findall(rf"^vllm:spec_decode_num_{k}_total\{{.*\}} (\S+)", text, re.M))
            for k in ("drafts", "accepted_tokens")}


def decode_rate(r):
    return (r["completion_tokens"] - 1) / (r["t_last"] - r["t_first"]) if r["t_first"] != r["t_last"] else 0.0


def prefill(base, model, a, text, chars_per_token):
    out = {}
    for size, reps in zip(a.sizes, (3, 2, 1)):
        runs = []
        for _ in range(reps):
            # a new first line: no prefix-cache hit
            prompt = f"[{time.time_ns()}]\n" + text[: int(size * chars_per_token)]
            r = stream_chat(base, model, prompt, 1, 0.0, {"ignore_eos": True})
            runs.append({"prompt_tokens": r["prompt_tokens"], "seconds": r["ttft"]})
        out[str(size)] = runs
    return out


def decode(base, model, a):
    out = {}
    for temperature in (0.0, 1.0):
        before = spec_counters(base)
        rates = {}
        edit = f"{EDIT_QUESTION}\n\n{read(EDIT_FILE)}"
        for name, question in (DECODE_PROMPTS | {"edit": edit}).items():
            prompt = f"[{time.time_ns()}] {question}"
            r = stream_chat(base, model, prompt, a.max_tokens, temperature, {"ignore_eos": True})
            rates[name] = {"completion_tokens": r["completion_tokens"], "tok_s": decode_rate(r)}
        time.sleep(1)  # let the engine record the last step
        after = spec_counters(base)
        out[f"t{temperature:g}"] = {"requests": rates, "spec": {k: after[k] - before[k] for k in after}}
    return out


def decode_users(base, model, a, users=8):
    results = []

    def user(u):
        prompt = f"[{u}-{time.time_ns()}] {PROMPTS[u % len(PROMPTS)]}"
        results.append(stream_chat(base, model, prompt, a.max_tokens, 1.0, {"ignore_eos": True}))

    threads = [threading.Thread(target=user, args=(u,), daemon=True) for u in range(users)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    if len(results) < users:
        raise RuntimeError(f"{users - len(results)} of {users} concurrent requests failed")
    return {"completion_tokens": sum(r["completion_tokens"] for r in results), "seconds": wall}


def prompt_nll(base, model, a):
    out = {}
    for name, path in NLL_TEXTS.items():
        ids = post(base, "/tokenize", {"model": model, "prompt": read(path)})["tokens"][: a.nll_tokens]
        d = post(base, "/v1/completions", {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0,
                                           "prompt_logprobs": 0})
        logprobs = [next(iter(p.values()))["logprob"] for p in d["choices"][0]["prompt_logprobs"][1:]]
        out[name] = {"tokens": len(logprobs), "nll": -math.fsum(logprobs) / len(logprobs)}
    return out


def has_code(answer, code):
    return code in re.sub(r"[\s,\-]", "", answer)


def together_cases(text, chars_per_token):
    """(code, prompt) of different lengths, the code near the start and the question for it at the end."""
    cases = []
    for i, size in enumerate(TOGETHER):
        code = str(random.randrange(10**7, 10**8))
        filler = text[i * 40000 :][: int(size * chars_per_token)]
        question = "What is the access code given at the very start? Answer with the code only."
        cases.append((code, f"The access code of this file is {code}.\n\n{filler}\n\n{question}"))
    return cases


def together(base, model, cases):
    out = {}
    for mode in ("together", "alone"):
        answers = [None] * len(cases)
        nonce = time.time_ns()  # the second pass must not hit the prefix cache of the first
        start = threading.Barrier(len(cases) if mode == "together" else 1)

        def ask(i, nonce=nonce, start=start, answers=answers):
            body = {"model": model, "temperature": 0, "max_tokens": 128,
                    "messages": [{"role": "user", "content": f"[{nonce}-{i}] {cases[i][1]}"}]}
            start.wait()
            m = post(base, "/v1/chat/completions", body)["choices"][0]["message"]
            answers[i] = "".join(m.get(k) or "" for k in ("reasoning", "reasoning_content", "content"))

        threads = [threading.Thread(target=ask, args=(i,), daemon=True) for i in range(len(cases))]
        for t in threads:
            t.start()
            if mode == "alone":
                t.join()
        for t in threads:
            t.join()
        if None in answers:
            raise RuntimeError(f"{answers.count(None)} of {len(cases)} requests failed ({mode})")
        out[mode] = {"correct": sum(has_code(x, c) for x, (c, _) in zip(answers, cases)), "of": len(cases),
                     "answers": answers}
    return out


def measure(base, a, cases_cache):
    model, text = model_id(base), corpus()
    sample = text[:100000]
    chars_per_token = len(sample) / post(base, "/tokenize", {"model": model, "prompt": sample})["count"]
    if not cases_cache:
        cases_cache += together_cases(text, chars_per_token)  # the same prompts for every configuration
    # one unmeasured long prompt: first-use costs of the large prefill paths
    stream_chat(base, model, f"[{time.time_ns()}]\n" + text[: int(a.sizes[-1] // 4 * chars_per_token)], 1, 0.0)
    res = {}
    for key, fn in (("prefill", lambda: prefill(base, model, a, text, chars_per_token)),
                    ("decode", lambda: decode(base, model, a)),
                    ("decode8", lambda: decode_users(base, model, a)),
                    ("nll", lambda: prompt_nll(base, model, a)),
                    ("together", lambda: together(base, model, cases_cache))):
        t0 = time.perf_counter()
        res[key] = fn()
        print(f"  {key}: {time.perf_counter() - t0:.0f} s", flush=True)
    return res


# ---------------------------------------------------------------- server

def docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True)


def check_free(host, port, container):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError as e:
            raise SystemExit(f"ab_gb10: port {host}:{port} is in use ({e}). Stop that server or set PORT.") from e
    if docker("container", "inspect", container).returncode == 0:
        raise SystemExit(f"ab_gb10: a container named {container} exists. Remove it or set CONTAINER.")


def stop(container, marker):
    """Stop and remove the container, only if it is the one this run started."""
    old = signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl-C must not leave the container running
    try:
        if marker in docker("container", "inspect", "-f", "{{json .Config.Env}}", container).stdout:
            print(f"ab_gb10: stopping {container}", flush=True)
            docker("stop", "-t", "30", container)
            docker("rm", "-f", container)
            for _ in range(60):
                if docker("container", "inspect", container).returncode != 0:
                    return
                time.sleep(1)
            raise SystemExit(f"ab_gb10: could not remove {container}")
    finally:
        signal.signal(signal.SIGINT, old)


def run_config(name, a, cases):
    settings, extra_env, vllm_args = CONFIGS[name]
    host, port = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", "8080"))
    container = os.environ.get("CONTAINER", "nemochonk-ab")
    marker = f"AB_RUN={os.getpid()}-{time.time_ns()}"
    env = os.environ | settings | {"DETACH": "1", "CONTAINER": container, "PORT": str(port), "HOST": host,
                                   "EXTRA_ENV": " ".join([*extra_env, marker])}
    check_free(host, port, container)
    try:
        t0 = time.perf_counter()
        if subprocess.run(["bash", os.path.join(SCRIPTS, "serve_gb10.sh"), *vllm_args], env=env).returncode:
            raise RuntimeError("the server did not start (see the log named above)")
        startup = time.perf_counter() - t0
        res = measure(f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}", a, cases)
        return res | {"startup_seconds": startup}
    finally:
        stop(container, marker)


# ---------------------------------------------------------------- report

def mean_nll(run):
    return sum(x["nll"] * x["tokens"] for x in run["nll"].values()) / sum(x["tokens"] for x in run["nll"].values())


def rows(run):
    """Table rows of one run: label -> (value, digits); None digits = text."""
    out = {}
    for size, reqs in run["prefill"].items():
        seconds = statistics.median(r["seconds"] for r in reqs)
        out[f"prefill {size} s"] = (seconds, 3)
        out[f"prefill {size} tok/s"] = (statistics.median(r["prompt_tokens"] for r in reqs) / seconds, 0)
    for t, group in run["decode"].items():
        for name, r in group["requests"].items():
            out[f"decode {t} {name} tok/s"] = (r["tok_s"], 1)
        drafts = group["spec"]["drafts"]
        out[f"decode {t} accepted/draft"] = (group["spec"]["accepted_tokens"] / drafts if drafts else 0.0, 3)
    out["decode 8 users tok/s"] = (run["decode8"]["completion_tokens"] / run["decode8"]["seconds"], 1)
    for name, x in run["nll"].items():
        out[f"NLL {name} ({x['tokens']} tok)"] = (x["nll"], 4)
    out["NLL all"] = (mean_nll(run), 4)
    for mode, x in run["together"].items():
        out[f"own code, {mode}"] = (f"{x['correct']}/{x['of']}", None)
    return out


def change(new, old):
    return (new / old - 1) * 100 if old else 0.0


def report(runs):
    good = [r for r in runs if "error" not in r]
    for r in runs:
        if "error" in r:
            print(f"{r['label']}: FAILED: {r['error']}")
    if not good:
        return
    bases = [r for r in good if r["config"] == "base"]
    base = rows(bases[0]) if bases else {}
    drift = rows(bases[1]) if len(bases) > 1 else {}
    table = [["", *(r["label"] for r in good), *(["noise"] if drift else [])]]
    for label, (_, digits) in rows(good[0]).items():
        line = [label]
        for r in good:
            value = rows(r)[label][0]
            cell = value if digits is None else f"{value:.{digits}f}"
            if digits is not None and label in base and r is not bases[0]:
                cell += f" ({change(value, base[label][0]):+.1f}%)"
            line.append(cell)
        if drift:
            line.append("" if digits is None else f"{abs(change(drift[label][0], base[label][0])):.1f}%")
        table.append(line)
    widths = [max(len(line[i]) for line in table) for i in range(len(table[0]))]
    print()
    for line in table:
        print("  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(line, widths))))
    if not base:
        return
    print("\nAgainst base (NLL relative to base; prefill faster = time down by more than the base-to-base difference):")
    for r in good:
        if r["config"] == "base":
            continue
        cur, faster = rows(r), []
        for label in (x for x in base if x.startswith("prefill") and x.endswith(" s")):
            delta = change(cur[label][0], base[label][0])
            if drift:
                noise = abs(change(drift[label][0], base[label][0]))
                verdict = f"{'yes' if -delta > noise else 'no'} ({delta:+.1f} %, noise {noise:.1f} %)"
            else:
                verdict = f"unknown ({delta:+.1f} %, no second base run)"
            faster.append(f"{label.split()[1]} {verdict}")
        print(f"{r['label']}: NLL {change(mean_nll(r), mean_nll(bases[0])):+.2f} % (limit 1 %); "
              f"prefill faster than noise: {', '.join(faster)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default="base,previous,base", help="comma-separated: " + ", ".join(CONFIGS))
    ap.add_argument("--base", default="", help="measure this running server; no containers")
    ap.add_argument("--out", default=f"ab_gb10_{time.strftime('%Y%m%d_%H%M%S')}.json")
    ap.add_argument("--sizes", default="8192,32768,131072", help="three prefill sizes in tokens")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--nll-tokens", type=int, default=4096)
    a = ap.parse_args()
    a.sizes = [int(x) for x in a.sizes.split(",")]
    names = a.configs.split(",")
    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        ap.error(f"unknown configuration: {', '.join(unknown)}")

    def interrupt(*_):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM)):
        signal.signal(sig, interrupt)
    runs, cases = [], []
    try:
        for i, name in enumerate(names):
            seen = names[:i].count(name)
            run = {"label": name + (str(seen + 1) if seen else ""), "config": name}
            run["settings"], run["extra_env"], run["vllm_args"] = CONFIGS[name]
            print(f"ab_gb10: {run['label']} ({i + 1}/{len(names)})", flush=True)
            try:
                run |= measure(a.base, a, cases) if a.base else run_config(name, a, cases)
            except Exception as e:  # noqa: BLE001 - one failed configuration must not lose the others
                run["error"] = f"{type(e).__name__}: {e}"
                print(f"ab_gb10: {run['label']} failed: {run['error']}", flush=True)
            runs.append(run)
            with open(a.out, "w", encoding="utf-8") as f:
                json.dump({"runs": runs, "together_prompts": cases}, f, ensure_ascii=False, indent=1)
    finally:
        if runs:
            report(runs)
            print(f"\nraw values: {a.out}")
    raise SystemExit(any("error" in r for r in runs))


if __name__ == "__main__":
    main()
