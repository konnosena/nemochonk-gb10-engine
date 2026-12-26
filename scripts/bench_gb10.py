#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Small benchmark for a running server (standard library only).

  python3 scripts/bench_gb10.py decode  --base http://127.0.0.1:8080 --levels 1,8,16,32
  python3 scripts/bench_gb10.py prefill --base http://127.0.0.1:8080 --sizes 8192,32768,131072

decode : N concurrent users, each sends --rounds streaming chat requests of --max-tokens tokens.
         Prints the aggregate generation rate (completion tokens / wall time) and the median per-user rate
         (tokens after the first one / time from the first to the last token).
prefill: one request per size with a fresh prompt of about that many tokens and max_tokens 1.
         Prints the time to first token and the prompt length the server counted.
Numbers depend on prompts, sampling and the drafter's acceptance; use them for relative comparisons.
"""
import argparse
import json
import statistics
import threading
import time
import urllib.request

PROMPTS = [
    "日本の四季の行事について、それぞれの由来と現代での過ごし方を詳しく説明してください。",
    "Explain how a hash map handles collisions, with examples in Python, and discuss the trade-offs.",
    "東京から大阪まで旅行する三日間の計画を、移動手段・食事・観光地を含めて具体的に作ってください。",
    "Write a detailed tutorial on writing unit tests for a REST API, including fixtures and mocking.",
    "少子高齢化が地方の経済に与える影響と、考えられる対策を論点ごとに整理して説明してください。",
    "Describe the history of the printing press and its effects on science, religion and politics.",
    "Pythonで簡単なToDoアプリのCLIを作る手順を、コード例と解説付きで書いてください。",
    "Compare three approaches to caching in web applications and when to choose each one.",
]


def stream_chat(base, model, content, max_tokens, temperature, extra=None):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": temperature, "stream": True, "stream_options": {"include_usage": True}}
    body.update(extra or {})
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = t_last = None
    usage = {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
    return {"t0": t0, "ttft": (t_first or time.perf_counter()) - t0, "t_first": t_first, "t_last": t_last,
            "completion_tokens": usage.get("completion_tokens", 0), "prompt_tokens": usage.get("prompt_tokens", 0)}


def model_id(base):
    with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
        return json.load(r)["data"][0]["id"]


def decode(a, model):
    for n in [int(x) for x in a.levels.split(",")]:
        results, lock = [], threading.Lock()

        def user(u):
            for k in range(a.rounds):
                prompt = f"[{u}-{k}-{time.time_ns()}] " + PROMPTS[(u + k) % len(PROMPTS)]
                r = stream_chat(a.base, model, prompt, a.max_tokens, a.temperature, {"ignore_eos": True})
                with lock:
                    results.append(r)

        t0 = time.perf_counter()
        th = [threading.Thread(target=user, args=(u,)) for u in range(n)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        wall = time.perf_counter() - t0
        toks = sum(r["completion_tokens"] for r in results)
        per_user = [(r["completion_tokens"] - 1) / (r["t_last"] - r["t_first"]) for r in results
                    if r["t_first"] and r["t_last"] and r["t_last"] > r["t_first"]]
        print(f"c{n:<3d} requests {len(results):3d}  aggregate {toks / wall:7.1f} tok/s  "
              f"per-user p50 {statistics.median(per_user) if per_user else 0:6.1f} tok/s  "
              f"ttft p50 {statistics.median(r['ttft'] for r in results):.3f} s", flush=True)


def prefill(a, model):
    line = "The quick brown fox jumps over the lazy dog near the quiet river bank. "   # ~16 tokens
    for size in [int(x) for x in a.sizes.split(",")]:
        text = f"[{time.time_ns()}]\n" + line * max(1, size // 16)
        r = stream_chat(a.base, model, text + "\nHow many sentences are above? Answer with a number.", 1, 0.0)
        print(f"target {size:6d}  prompt_tokens {r['prompt_tokens']:6d}  ttft {r['ttft']:.3f} s  "
              f"({r['prompt_tokens'] / max(r['ttft'], 1e-9):.0f} tok/s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["decode", "prefill"])
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="")
    ap.add_argument("--levels", default="1,8,16,32")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--sizes", default="8192,32768,131072")
    a = ap.parse_args()
    model = a.model or model_id(a.base)
    (decode if a.mode == "decode" else prefill)(a, model)


if __name__ == "__main__":
    main()
