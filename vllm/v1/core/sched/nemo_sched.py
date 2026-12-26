# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Decode-protecting prefill control for the V1 scheduler (NemoChonk on DGX Spark).

Problem: a long prompt (e.g. 100K tokens) is prefilled in chunks of up to
max_num_batched_tokens; every step that carries a chunk takes 0.5-2.5 s, and the
decoding users get one token per step, so they drop from ~17-25 tok/s to ~1 tok/s
for the whole prefill.

This controller engages only while a *long* prompt (> NEMO_SHORT_PROMPT tokens) is
being prefilled and at least one request is decoding.  Two modes:

duty (NEMO_DUTY=1, default)
    One step carries a long-prefill chunk of NEMO_PREFILL_CHUNK tokens, then K
    decode-only steps follow (CUDA-graph decode).  K is recomputed from the
    measured step times so that decoders keep NEMO_DECODE_SHARE of their solo
    speed:  (K+1)/(K*d + T_p) >= s/d  ->  K = ceil((s*T_p - d) / (d*(1-s)))
    where d = decode-only step time and T_p = time of a step with a chunk.  Both
    are learned online (EMA), so K follows context depth (deeper chunks cost more)
    and batch size.  NEMO_DUTY_K > 0 fixes K instead.

mix (NEMO_DUTY=0)
    Every step carries at most NEMO_PREFILL_CAP long-prefill tokens; with
    NEMO_PREFILL_CAP=0 the cap is steered so that a step takes d / share
    (multiplicative feedback on the measured step time).

Short prompts (<= NEMO_SHORT_PROMPT) are never throttled and are served before
the remaining chunks of long prompts (their tokens are reserved out of the
step's token budget), so a new user's TTFT does not queue behind a long prefill.

NEMO_BUSY_BUDGET > 0 caps a step's tokens while a request is decoding.  A server can then
run with a larger max_num_batched_tokens (every prefill step reads all routed-expert
weights once, so fewer, larger steps cost less per token) and decoders still never wait
longer for a step than with max_num_batched_tokens = NEMO_BUSY_BUDGET.

Knobs come from the environment and may be changed at runtime through the JSON
file named by NEMO_SCHED_FILE (re-read when its mtime changes).
"""

from __future__ import annotations

import json
import math
import os
import time

from vllm.logger import init_logger

logger = init_logger(__name__)

_DEFAULTS = {
    "NEMO_SCHED": 0.0,  # 1 enables
    "NEMO_DUTY": 1.0,  # 1 duty-cycle mode, 0 per-step cap mode
    "NEMO_DECODE_SHARE": 0.5,  # fraction of decode speed kept (duty mode)
    "NEMO_DUTY_K": 0.0,  # >0: fixed number of decode-only steps per chunk
    "NEMO_DUTY_KMAX": 64.0,  # upper bound for the adaptive K
    "NEMO_PREFILL_CHUNK": 1408.0,  # long-prefill tokens per prefill step (duty)
    "NEMO_PREFILL_CAP": 0.0,  # mix mode: fixed long-prefill tokens per step, 0 = adaptive
    "NEMO_SHORT_PROMPT": 8192.0,  # prompts up to this are never throttled
    "NEMO_BUSY_BUDGET": 0.0,  # >0: token budget of a step while requests decode
}


class NemoSchedCtl:
    def __init__(self, block_size: int, alignment: int):
        self.block_size = block_size
        self.alignment = max(1, alignment)
        self.k = dict(_DEFAULTS)
        for name in _DEFAULTS:
            if name in os.environ:
                try:
                    self.k[name] = float(os.environ[name])
                except ValueError:
                    pass
        self.file = os.environ.get("NEMO_SCHED_FILE")
        self._file_mtime = 0.0
        self._file_check = 0.0
        self._reload()
        self.dec_ms = 0.0  # EMA of decode-only step time (0 = unknown)
        self.pf_ms = 0.0  # last estimate of a step carrying a full chunk
        self.pf_tok_ms = 0.0  # EMA of (chunk step time) / (chunk tokens)
        self.hold_left = 0  # decode-only steps still to run before next chunk
        # cycle-based T_p estimate: with async scheduling part of a prefill
        # step's time shows up in the neighbouring step's observation, so T_p is
        # taken as (time between two chunk steps) - (decode-only steps) * d.
        self.last_pf_obs: float | None = None
        self.mix_cap = 512.0
        self.n_hold_obs = 0
        self.last_obs: float | None = None
        self.pending: dict[int, tuple] = {}
        self.logf = None
        path = os.environ.get("NEMO_LOG")
        if path:
            try:
                self.logf = open(path, "a", buffering=1)  # noqa: SIM115
                self.logf.write("t,dt_ms,n_dec,long_tok,other_tok,dec_ms,pf_ms,K,tp,mix_cap\n")
            except OSError:
                self.logf = None
        # per-step state
        self.active = False
        self.hold = False
        self.long_cap: int | None = None
        self.n_dec = 0
        self.long_tok = 0
        self.other_tok = 0
        self.K = 0
        logger.info(
            "NemoSched: knobs=%s block_size=%d alignment=%d",
            self.k,
            block_size,
            self.alignment,
        )

    # ------------------------------------------------------------------ knobs
    def _reload(self) -> None:
        if not self.file:
            return
        now = time.monotonic()
        if now - self._file_check < 0.5:
            return
        self._file_check = now
        try:
            m = os.path.getmtime(self.file)
        except OSError:
            return
        if m == self._file_mtime:
            return
        self._file_mtime = m
        try:
            with open(self.file) as f:
                d = json.load(f)
            for name, v in d.items():
                if name in self.k:
                    self.k[name] = float(v)
            logger.info("NemoSched: reloaded knobs %s", self.k)
        except Exception as e:  # noqa: BLE001
            logger.warning("NemoSched: bad knob file: %s", e)

    @property
    def enabled(self) -> bool:
        return self.k["NEMO_SCHED"] > 0

    def is_long(self, r, remaining: int | None = None) -> bool:
        """Long = more than NEMO_SHORT_PROMPT tokens left to prefill when the
        request is first seen with its prefix-cache hit applied (so a follow-up
        turn of a long, cached conversation is short).  Sticky per request, so
        the tail of a long prompt stays throttled."""
        flag = getattr(r, "_nemo_long", None)
        if flag is not None:
            return flag
        if remaining is None:
            return False
        flag = remaining > self.k["NEMO_SHORT_PROMPT"]
        r._nemo_long = flag
        return flag

    @staticmethod
    def pending_prefill(r) -> int:
        """Prompt (or replay) tokens r still has to prefill; 0 if decoding."""
        p = r.num_tokens + r.num_output_placeholders - r.num_computed_tokens
        return p if p > 1 else 0

    def _target_k(self) -> int:
        if self.k["NEMO_DUTY_K"] > 0:
            return int(self.k["NEMO_DUTY_K"])
        s = min(max(self.k["NEMO_DECODE_SHARE"], 0.0), 0.95)
        d = self.dec_ms
        tp = self.pf_tok_ms * self.k["NEMO_PREFILL_CHUNK"]
        if s <= 0:
            return 0
        if d <= 0 or tp <= 0:
            # not measured yet: decode ~60 ms, chunk step ~60 ms + 0.32 ms/token
            d = d or 60.0
            tp = tp or (60.0 + 0.32 * self.k["NEMO_PREFILL_CHUNK"])
        k = math.ceil((s * tp - d) / (d * (1.0 - s)))
        return int(min(max(k, 0), self.k["NEMO_DUTY_KMAX"]))

    # ------------------------------------------------------------- per step
    def begin_step(self, sched, token_budget: int) -> int:
        """Set the step's caps; returns its token budget."""
        self._reload()
        self.active = False
        self.hold = False
        self.long_cap = None
        self.n_dec = 0
        self.long_tok = 0
        self.other_tok = 0
        if not self.enabled:
            return token_budget
        n_dec = 0
        long_pf = False
        short_tok = 0
        for r in sched.running:
            p = self.pending_prefill(r)
            if p == 0:
                # count only decoders the running loop will actually schedule
                if sched._needs_no_more_steps(r):
                    continue
                if sched.current_step < r.next_decode_eligible_step:
                    continue
                n_dec += 1
            elif self.is_long(r, p):
                long_pf = True
            else:
                short_tok += p
        for i, r in enumerate(sched.waiting):
            if i >= 32:
                break
            if r.num_tokens - r.num_computed_tokens > self.k["NEMO_SHORT_PROMPT"]:
                # may turn out short after its prefix-cache hit (see grant)
                long_pf = True
            else:
                short_tok += max(r.num_tokens - r.num_computed_tokens, 1)
        self.n_dec = n_dec
        if n_dec and self.k["NEMO_BUSY_BUDGET"] > 0:
            token_budget = min(token_budget, int(self.k["NEMO_BUSY_BUDGET"]))
        if not long_pf:
            self.hold_left = 0
            return token_budget
        self.active = True
        if short_tok > 0:
            # short prompts first: long chunks only get what they leave
            self.long_cap = max(token_budget - short_tok, 0)
        if n_dec == 0:
            self.hold_left = 0
            return token_budget
        if self.k["NEMO_DUTY"] > 0:
            if self.hold_left > 0:
                self.hold_left -= 1
                self.hold = True
            else:
                self.K = self._target_k()
                self.hold_left = self.K
            chunk = int(self.k["NEMO_PREFILL_CHUNK"])
        else:
            chunk = int(self.k["NEMO_PREFILL_CAP"]) or int(self.mix_cap)
        if self.hold:
            self.long_cap = 0
        else:
            chunk = max(chunk, 2)
            self.long_cap = chunk if self.long_cap is None else min(
                self.long_cap, chunk
            )
        return token_budget

    def grant(self, r, start: int, want: int) -> int:
        """Cap `want` prefill tokens of request r (long prompts only)."""
        if not self.enabled or want <= 1 or self.pending_prefill(r) == 0:
            return want
        if not self.is_long(r, r.num_tokens - start):
            return want
        if not self.active or self.long_cap is None:
            return want
        n = min(want, self.long_cap)
        if n < want and self.alignment > 1:
            n = n // self.alignment * self.alignment
        return n if n >= 2 else 0

    def consume(self, r, start: int, n: int) -> None:
        if not self.enabled or n <= 0:
            return
        if n <= 1 and self.pending_prefill(r) == 0:
            return
        if self.is_long(r):
            self.long_tok += n
            if self.long_cap is not None:
                self.long_cap = max(self.long_cap - n, 0)
        else:
            self.other_tok += n

    # ------------------------------------------------------------ feedback
    def end_step(self, scheduler_output) -> None:
        if not self.enabled:
            return
        if len(self.pending) > 64:
            self.pending.clear()
        self.pending[id(scheduler_output)] = (
            time.monotonic(),
            self.n_dec,
            self.long_tok,
            self.other_tok,
        )

    def observe(self, scheduler_output) -> None:
        info = self.pending.pop(id(scheduler_output), None)
        now = time.monotonic()
        last = self.last_obs
        self.last_obs = now
        if info is None or last is None:
            return
        if scheduler_output.total_num_scheduled_tokens == 0:
            return
        t_sched, n_dec, long_tok, other_tok = info
        dt = (now - max(last, t_sched)) * 1000.0
        if dt > 30000:
            return
        tp = 0.0
        if long_tok == 0 and other_tok == 0 and n_dec > 0:
            if self.dec_ms <= 0:
                self.dec_ms = dt
            elif dt < 4 * self.dec_ms:
                self.dec_ms += 0.1 * (dt - self.dec_ms)
            self.n_hold_obs += 1
        elif long_tok > 0 and other_tok == 0 and n_dec > 0:
            if (
                self.last_pf_obs is not None
                and self.dec_ms > 0
                and self.n_hold_obs <= self.k["NEMO_DUTY_KMAX"] + 4
            ):
                cyc = (now - self.last_pf_obs) * 1000.0
                tp = cyc - self.n_hold_obs * self.dec_ms
                if 0 < tp < 30000:
                    x = tp / long_tok
                    self.pf_tok_ms = (
                        x
                        if self.pf_tok_ms <= 0
                        else self.pf_tok_ms + 0.5 * (x - self.pf_tok_ms)
                    )
                    self.pf_ms = self.pf_tok_ms * self.k["NEMO_PREFILL_CHUNK"]
            self.last_pf_obs = now
            self.n_hold_obs = 0
            if self.k["NEMO_DUTY"] <= 0 and self.k["NEMO_PREFILL_CAP"] <= 0:
                s = min(max(self.k["NEMO_DECODE_SHARE"], 0.05), 0.95)
                target = (self.dec_ms or 60.0) / s
                r = min(max(target / max(dt, 1.0), 0.6), 1.6) ** 0.5
                self.mix_cap = min(
                    max(self.mix_cap * r, 32.0), self.k["NEMO_PREFILL_CHUNK"]
                )
        else:
            self.last_pf_obs = None
            self.n_hold_obs = 0
        if self.logf is not None:
            self.logf.write(
                f"{now:.3f},{dt:.1f},{n_dec},{long_tok},{other_tok},"
                f"{self.dec_ms:.1f},{self.pf_ms:.1f},{self.K},{tp:.0f},"
                f"{self.mix_cap:.0f}\n"
            )
