#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""warmup.py --base http://127.0.0.1:PORT : post-start warm-up of the server.

Started by scripts/serve_gb10.sh. It never affects the server: every error is printed and ignored and the
exit status is always 0. Steps, in order:
  1. wait until /v1/models answers (up to --timeout s; the model id comes from it unless --model is given);
  2. 16 short chat requests at once (max_tokens 8): the first mixed prefill + decode batches of a fresh process
     pay a one-time preparation cost of about 1 s each, which this moves off the first real users;
  3. one ~33K-token chat request (max_tokens 8), which fills a whole step of 32K tokens: the large-batch prefill
     paths take their first-use cost and get their memory here instead of on a user's first long prompt.
Standard library only.
"""
import argparse
import json
import sys
import threading
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://127.0.0.1:8080")
ap.add_argument("--model", default="")
ap.add_argument("--timeout", type=float, default=2400)
ap.add_argument("--burst", type=int, default=16)
ap.add_argument("--long-lines", type=int, default=2200)  # ~15 tokens per line -> ~33K tokens
a = ap.parse_args()


def log(msg):
    print(f"warmup: {msg}", flush=True)


def post(body, timeout=600):
    req = urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def chat(model, content, out, i):
    t0 = time.perf_counter()
    try:
        d = post({"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": 8,
                  "temperature": 0})
        out[i] = (round(time.perf_counter() - t0, 3), (d.get("usage") or {}).get("prompt_tokens"), None)
    except Exception as e:  # noqa: BLE001 - a warm-up failure is only logged
        out[i] = (round(time.perf_counter() - t0, 3), None, f"{type(e).__name__}: {str(e)[:120]}")


def main():
    t_start = time.time()
    model = a.model
    while True:
        try:
            with urllib.request.urlopen(a.base + "/v1/models", timeout=5) as r:
                ids = [m["id"] for m in json.load(r).get("data", [])]
            model = model or (ids[0] if ids else "")
            break
        except Exception:  # noqa: BLE001 - not up yet
            if time.time() - t_start > a.timeout:
                log(f"server not ready after {a.timeout:.0f} s, giving up")
                return
            time.sleep(5)
    log(f"server ready after {time.time() - t_start:.0f} s, model {model!r}")

    filler = "Please answer briefly and clearly. "
    res = [None] * a.burst
    th = [threading.Thread(target=chat, args=(model, f"Warm-up request {i}. " + filler * (5 + 10 * (i % 4)) +
                                              "Say hello.", res, i), daemon=True) for i in range(a.burst)]
    t0 = time.perf_counter()
    for t in th:
        t.start()
    for t in th:
        t.join(700)
    errs = [r[2] for r in res if r and r[2]]
    log(f"burst x{a.burst}: {time.perf_counter() - t0:.2f} s, max request {max((r[0] for r in res if r), default=0):.2f} s,"
        f" errors {len(errs)}" + (f" ({errs[0]})" if errs else ""))

    colors = ["red", "blue", "green", "yellow", "white", "black", "silver", "golden"]
    things = ["river", "mountain", "harbor", "forest", "village", "desert", "island", "valley"]
    text = "".join(f"Line {i}: the {colors[i % 8]} boat reached the {things[(i * 3) % 8]} after {(i * 37) % 1000} days.\n"
                   for i in range(a.long_lines))
    one = [None]
    chat(model, f"[warm-up {int(t_start)}]\n{text}\nWhich line mentions 500 days? Answer with the line number only.", one, 0)
    log(f"long prompt: {one[0][0]:.2f} s, prompt_tokens {one[0][1]}" + (f", error {one[0][2]}" if one[0][2] else ""))
    log(f"done in {time.time() - t_start:.0f} s")


try:
    main()
except Exception as e:  # noqa: BLE001
    log(f"failed: {type(e).__name__}: {e}")
sys.exit(0)
