# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""Prompt NLL of the real model on a small GPU: one sublayer's weights at a time, several variants side by side.

Every variant carries its own residual streams through the same weights, so one pass over the checkpoint compares
approximations of the prefill trunk (fake-quantized operands, FP32-accumulating GEMMs) on real activations.

    python stream_model.py --ckpt DIR --text a.txt b.txt --tokens 8192 --variants ref prod prod+router8 ...

A variant is `ref` (BF16 trunk, MXFP4 experts) or `prod` (the quantized production trunk) plus any of the switches
in `SWITCHES`. `--save` / `--start` / `--stop` split the pass into pieces (streams kept on disk in between); a piece only
starts from a state that ends at its `--start` and holds the same variants.
"""

import argparse
import json
import math
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

SWITCHES = {
    "fp4in": "GDP input GEMM in NVFP4 W4A4",
    "fp4w1": "shared-expert w1 in NVFP4 W4A4",
    "fp8": "the other trunk GEMMs in MXFP8 W8A8",
    "h4": "routed-expert activations in MXFP4 (else MXFP8)",
    "qk8": "normalized GDP q / k in INT8 with one scale per vector",
    "router8": "router GEMM in MXFP8 W8A8",
    "s8": "residual streams stored in INT8 with a BF16 scale per 32",
    "s8p2": "residual streams stored in INT8 with a power-of-two scale per 32",
    "db8": "decay / beta projection fed by the MXFP8 mixer input",
    "db4": "decay / beta projection fed by the NVFP4 mixer input, weights in two NVFP4 terms",
    "mq8": "sparse MQA queries in MXFP8",
    "d4": "dense w1 in NVFP4",
    "a4": "sparse MQA input projection in NVFP4",
    "idx8": "indexer k / weights projections fed by the MXFP8 mixer input",
}
PROD = ("fp4in", "fp4w1", "fp8", "h4")
DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8, "F16": torch.float16,
          "F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.uint8, "I32": torch.int32, "I64": torch.int64}
MMA_DT = torch.bfloat16
NOCLIP = 1 << 30


class Ckpt:
    def __init__(self, path: str, device: str = "cuda") -> None:
        self.path, self.device = path, device
        with open(os.path.join(path, "consolidated.safetensors.index.json")) as f:
            self.where = json.load(f)["weight_map"]
        self.heads: dict = {}
        self.fds: dict = {}
        self.pool = ThreadPoolExecutor(8)

    def _head(self, shard: str):
        if shard not in self.heads:
            fd = os.open(os.path.join(self.path, shard), os.O_RDONLY)
            n = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            self.heads[shard] = (json.loads(os.pread(fd, n, 8)), 8 + n)
            self.fds[shard] = fd
        return self.heads[shard]

    def _read(self, name: str) -> torch.Tensor:
        head, base = self._head(self.where[name])
        e = head[name]
        a, b = e["data_offsets"]
        buf = bytearray()
        while len(buf) < b - a:  # short reads on network-like mounts
            buf += os.pread(self.fds[self.where[name]], b - a - len(buf), base + a + len(buf))
        return torch.frombuffer(buf, dtype=DTYPES[e["dtype"]]).view(e["shape"])

    def get(self, *names: str) -> list[torch.Tensor]:
        for n in names:
            self._head(self.where[n])
        return [t.to(self.device) for t in self.pool.map(self._read, names)]

    def experts(self, layer: int, num: int = 512):
        """[E, out, in / 2] packed e2m1 and [E, out, in / 32] E8M0 of w1 and w2."""
        out = []
        for w in ("w1", "w2"):
            ns = [f"layers.{layer}.experts.{e}.{w}.weight" for e in range(num)]
            for n in ns[:1] + [ns[0] + "_scale"]:
                self._head(self.where[n])
            for leaf in ("", "_scale"):
                for n in ns:
                    self._head(self.where[n + leaf])
                ts = list(self.pool.map(self._read, [n + leaf for n in ns]))
                out.append(torch.stack([t.view(torch.uint8) if t.dtype != torch.uint8 else t for t in ts]))
        return [t.to(self.device) for t in out]


# ---- fake quantization (values stay exactly representable in BF16 up to a per-token factor)
def mxfp8(x: torch.Tensor) -> torch.Tensor:
    g = x.float().unflatten(-1, (-1, 32))
    s = torch.exp2(torch.ceil(torch.log2(g.abs().amax(-1, keepdim=True).clamp(min=1e-30) / 448.0)))
    return ((g / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s).flatten(-2).to(MMA_DT)


E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def e2m1(v: torch.Tensor) -> torch.Tensor:
    lut = E2M1.to(v.device)
    mid = (lut[1:] + lut[:-1]) / 2
    return lut[torch.bucketize(v.abs(), mid)] * v.sign()


def nvfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of `x` in NVFP4 (BF16 values, FP32 row factor)."""
    x = x.float()
    ts = x.abs().amax(-1, keepdim=True).clamp(min=1e-30) / (448.0 * 6.0)
    g = (x / ts).unflatten(-1, (-1, 16))
    s = (g.abs().amax(-1, keepdim=True) / 6.0).clamp(min=2.0**-9).to(torch.float8_e4m3fn).float()
    return (e2m1((g / s).clamp(-6, 6)) * s).flatten(-2).to(MMA_DT), ts


def mxfp4_rows(x: torch.Tensor) -> torch.Tensor:
    g = x.float().unflatten(-1, (-1, 32))
    s = torch.exp2(torch.ceil(torch.log2(g.abs().amax(-1, keepdim=True).clamp(min=1e-30) / 6.0)))
    return (e2m1((g / s).clamp(-6, 6)) * s).flatten(-2).to(MMA_DT)


def int8_blocks(x: torch.Tensor, block: int, p2: bool = False) -> torch.Tensor:
    g = x.float().unflatten(-1, (-1, block))
    s = g.abs().amax(-1, keepdim=True).clamp(min=1e-30) / 127.0
    s = torch.exp2(torch.ceil(torch.log2(s))) if p2 else (s * (1 + 2.0**-8)).to(torch.bfloat16).float()
    return (torch.round(g / s).clamp(-127, 127) * s).flatten(-2).to(x.dtype)


class Lin:
    """One trunk GEMM with lazily quantized weight copies."""

    def __init__(self, w: torch.Tensor) -> None:
        self.w, self.q = w, {}

    def __call__(self, x: torch.Tensor, kind: str) -> torch.Tensor:
        if kind == "bf16":
            return torch.mm(x, self.w.T)
        if kind not in self.q:
            if kind == "fp8":
                self.q[kind] = (mxfp8(self.w), 1.0)
            elif kind == "fp4x2":
                a = Lin(self.w)
                a.q["fp4"] = a.fp4(self.w)
                b = Lin(self.w)
                b.q["fp4"] = b.fp4((self.w.float() - a.q["fp4"][0].float() * a.q["fp4"][1]).to(MMA_DT))
                self.q[kind] = (a, b)
            else:
                self.q[kind] = self.fp4(self.w)
        if kind == "fp4x2":
            return self.q[kind][0](x, "fp4") + self.q[kind][1](x, "fp4")
        wq, f = self.q[kind]
        if kind == "fp8":
            return torch.mm(mxfp8(x), wq.T)
        xq, ts = nvfp4(x)
        return (torch.mm(xq, wq.T, out_dtype=torch.float32) * (ts * f)).to(torch.bfloat16)

    @staticmethod
    def fp4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        from vllm.models.mistral.mistral_large5.nvidia.trunk_mx8 import quantize_nvfp4_rows

        p, s, gs = quantize_nvfp4_rows(w, w.device)
        lut = torch.cat([E2M1, -E2M1]).to(p.device)
        v = lut[torch.stack([p & 15, p >> 4], -1).flatten(-2).long()].unflatten(-1, (-1, 16))
        return (v * s.float().unsqueeze(-1)).flatten(-2).to(MMA_DT), 1.0 / gs.float()


def relu2(x: torch.Tensor) -> torch.Tensor:
    return torch.relu((16.0 * torch.tanh(x.float() / 16.0)).to(torch.bfloat16)).square()


def rms(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.to(torch.bfloat16).float()
    return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(torch.bfloat16)


def read(streams: torch.Tensor, logit: torch.Tensor) -> torch.Tensor:
    f = torch.sigmoid(logit.float()).to(torch.bfloat16).float()
    return sum(streams[:, s].float() * f[s] for s in range(3))


class Model:
    def __init__(self, ck: Ckpt, probes: "Probes") -> None:
        self.ck, self.pr = ck, probes
        with open(os.path.join(ck.path, "params.json")) as f:
            self.pattern = json.load(f)["hybrid_layer_pattern"]

    def write(self, st: dict, sw: set, upd: torch.Tensor, conn) -> None:
        wl, rl = conn
        x = st["s"]
        for s in range(3):
            keep = 1.0 - 0.1 * torch.sigmoid(-rl[s].float())
            y = (upd.float() * (2.0 * torch.sigmoid(wl[s].float())) + x[:, s].float() * keep).to(torch.bfloat16)
            if "s8" in sw:
                y = int8_blocks(y, 32)
            elif "s8p2" in sw:
                y = int8_blocks(y, 32, True)
            x[:, s] = y

    # ---- mixers
    def gdp(self, i: int):
        p = f"layers.{i}.attention."
        names = ["wq", "wk", "wv", "wo_gate", "w_decay", "w_beta", "wo"]
        w = self.ck.get(*[p + n + ".weight" for n in names])
        cq, ck_, cv, on, al, dt = self.ck.get(p + "q_conv1d.weight", p + "k_conv1d.weight", p + "v_conv1d.weight",
                                              p + "o_norm.weight", p + "decay.A_log", p + "decay.dt_bias")
        lin = Lin(torch.cat(w[:4]))
        db = torch.cat([w[4], w[5]])
        ldb = Lin(db)
        wo = Lin(w[6])
        conv = torch.cat([cq, ck_, cv]).float()
        from vllm.models.mistral.mistral_large5.nvidia import gdp_wy_prefill as gwy

        def run(x: torch.Tensor, sw: set) -> torch.Tensor:
            T = x.shape[0]
            y = lin(x, "fp4" if "fp4in" in sw else "bf16")
            raw, gate = y[:, :16896], y[:, 16896:]
            d = ldb(x, "fp4x2") if "db4" in sw else torch.mm(mxfp8(x) if "db8" in sw else x, db.T)
            pad = F.pad(raw, (0, 0, 3, 0))
            acc = sum(pad[j : j + T].float() * conv[:, j] for j in range(4))
            post = (acc * torch.sigmoid(acc)).to(torch.bfloat16)
            del acc, pad, raw
            if "qk8" in sw:
                qk = post[:, :12288].float().unflatten(-1, (-1, 128))
                n = qk * torch.rsqrt(qk.pow(2).sum(-1, keepdim=True) + 1e-6)
                a = n.abs().amax(-1, keepdim=True).clamp(min=1e-30) / 127
                post[:, :12288] = (torch.round(n / a) * a).flatten(-2).to(torch.bfloat16)
                del qk, n
            q = post[:, :3072].view(T, 24, 128)
            k = post[:, 3072:12288].view(T, 24, 3, 128)
            v = post[:, 12288:].view(T, 24, 3, 64)
            out = torch.zeros(T, 24, 64, dtype=torch.bfloat16, device=x.device)
            pool = torch.zeros(1, 24, 64, 128, device=x.device)
            gwy.gdp_wy_prefill(q, k, v, d[:, :24], d[:, 24:].view(T, 24, 3), al.float(), dt.float(), None, pool,
                               torch.zeros(1, dtype=torch.int32, device=x.device),
                               torch.zeros(1, dtype=torch.bool, device=x.device),
                               torch.tensor([0, T], dtype=torch.int32, device=x.device), out)
            o = out.view(T, 1536).float() * F.silu(gate.float())
            o = o.view(T, 24, 64)
            o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-5)
            o = (o.view(T, 1536) * on.float()).to(torch.bfloat16)
            return wo(o, "fp8" if "fp8" in sw else "bf16")

        return run

    def attn(self, i: int):
        p = f"layers.{i}.attention."
        wq, wk, wv, wo = self.ck.get(*[p + n + ".weight" for n in ("wq", "wk", "wv", "wo")])
        d = p + "indexer."
        qb, ik, ip, kn, knb, qn, qnb = self.ck.get(
            d + "wq_b.weight", d + "wk.weight", d + "weights_proj.weight", d + "k_norm.weight", d + "k_norm.bias",
            d + "q_input_norm.weight", d + "q_input_norm.bias")
        lin, lo, lqb = Lin(torch.cat([wq, wk, wv])), Lin(wo), Lin(qb)

        def run(x: torch.Tensor, sw: set) -> torch.Tensor:
            T = x.shape[0]
            y = lin(x, "fp4" if "a4" in sw else "fp8")
            q, k, v = y[:, :4096].view(T, 16, 256), mxfp8_kv(y[:, 4096:4352]), mxfp8_kv(y[:, 4352:])
            if "mq8" in sw:
                q = mxfp8(q)
            iq = F.layer_norm(x.float(), (3072,), qn.float(), qnb.float(), 1e-6).to(torch.bfloat16)
            iq = mxfp8_kv(lqb(iq, "fp8")).float().view(T, 4, 128)
            xi = mxfp8(x) if "idx8" in sw else x
            ikv = mxfp8_kv(F.layer_norm(torch.mm(xi, ik.T).float(), (128,), kn.float(), knb.float(), 1e-6)).float()
            iw = torch.mm(xi, ip.T).float()
            out = torch.empty(T, 4096, dtype=torch.bfloat16, device=x.device)
            idx_all = []
            kf, vf = k.float(), v.float()
            for a in range(0, T, 1024):
                b = min(a + 1024, T)
                sc = torch.zeros(b - a, b, device=x.device)
                for h in range(4):
                    sc += torch.relu(iq[a:b, h] @ ikv[:b].T) * iw[a:b, h : h + 1]
                pos = torch.arange(b, device=x.device)
                sc.masked_fill_(pos[None] > torch.arange(a, b, device=x.device)[:, None], -math.inf)
                kk = min(2048, b)
                val, idx = sc.topk(kk, dim=-1)
                m = torch.isinf(val)
                for c in range(0, b - a, 64):  # 64 queries at a time
                    ii = idx[c : c + 64]
                    kc, vc = kf[ii], vf[ii]
                    att = torch.einsum("qhd,qnd->qhn", q[a + c : a + c + 64].float(), kc) / 16.0
                    att = att.masked_fill(m[c : c + 64, None], -math.inf).softmax(-1)
                    out[a + c : a + c + 64] = torch.einsum("qhn,qnd->qhd", att, vc).flatten(1).to(torch.bfloat16)
                if self.pr.on:
                    idx_all.append(torch.where(m, -1, idx).to(torch.int32).cpu())
            if self.pr.on:
                self.pr.topk(i, idx_all)
            return lo(out, "fp8" if "fp8" in sw else "bf16")

        return run

    # ---- feed-forward blocks
    def dense(self, i: int):
        w1, w2 = (Lin(w) for w in self.ck.get(f"layers.{i}.ffn.ffn.w1.weight", f"layers.{i}.ffn.ffn.w2.weight"))

        def run(x: torch.Tensor, sw: set) -> torch.Tensor:
            kind = "fp8" if "fp8" in sw else "bf16"
            return w2(relu2(w1(x, "fp4" if "d4" in sw else kind)), kind)

        return run

    def moe(self, i: int):
        p = f"layers.{i}."
        gate, down, up, rn, sw1, sw2, bias = self.ck.get(
            p + "gate.weight", p + "routed_expert_down_proj.weight", p + "routed_expert_up_proj.weight",
            p + "routed_expert_norm.weight", p + "shared_experts.w1.weight", p + "shared_experts.w2.weight",
            p + "router_biases")
        lg, ld, lu, l1, l2 = Lin(gate), Lin(down), Lin(up), Lin(sw1), Lin(sw2)
        e1, s1, e2, s2 = self.ck.experts(i)
        lut = torch.cat([E2M1, -E2M1]).to(MMA_DT).cuda()

        def unpack(e: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            v = lut[torch.stack([e & 15, e >> 4], -1).flatten(-2).int()].unflatten(-1, (-1, 32))
            return (v * torch.exp2(s.float() - 127.0).to(MMA_DT).unsqueeze(-1)).flatten(-2)

        def run(ffn_in: torch.Tensor, short: torch.Tensor, sw: set) -> torch.Tensor:
            fp8 = "fp8" if "fp8" in sw else "bf16"
            if "router8" in sw:
                xq = mxfp8(short)
                if "fp8" not in lg.q:
                    lg(short, "fp8")
                logits = torch.mm(xq, lg.q["fp8"][0].T, out_dtype=torch.float32)
            else:
                logits = torch.mm(short, gate.T, out_dtype=torch.float32)
            sc = torch.sigmoid(logits)
            ids = torch.topk(sc + bias.float(), 10, dim=-1).indices
            wts = sc.gather(1, ids)
            wts = wts / wts.sum(-1, keepdim=True) * 3.16
            if self.pr.on:
                self.pr.route(i, ids, wts)
            z = ld(short, fp8)
            zq = mxfp8(z)
            T = z.shape[0]
            out = torch.zeros(T, 768, device=z.device)
            order = torch.argsort(ids.flatten(), stable=True)
            cnt = torch.bincount(ids.flatten(), minlength=512).tolist()
            pos = 0
            for e in range(512):
                if not cnt[e]:
                    continue
                sl = order[pos : pos + cnt[e]]
                pos += cnt[e]
                tok, slot = sl // 10, sl % 10
                h = relu2(torch.mm(zq[tok], unpack(e1[e], s1[e]).T))
                h = mxfp4_rows(h) if "h4" in sw else mxfp8(h)
                o = torch.mm(h, unpack(e2[e], s2[e]).T)
                out.index_add_(0, tok, o.float() * wts[tok, slot][:, None])
            r = lu(rms(out, rn), fp8)
            s = l2(relu2(l1(ffn_in, "fp4" if "fp4w1" in sw else "bf16")), fp8)
            return r.float() + s.float()

        return run


def mxfp8_kv(x: torch.Tensor) -> torch.Tensor:
    """FP8 rows with one power-of-two scale per 128 values (the KV and indexer cache format)."""
    g = x.float().unflatten(-1, (-1, 128))
    s = torch.exp2(torch.ceil(torch.log2(g.abs().amax(-1, keepdim=True).clamp(min=1e-30) / 448.0)))
    return ((g / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s).flatten(-2).to(x.dtype)


class Probes:
    """Statistics of the first text: router agreement with the first variant, top-k overlap of neighbouring queries."""

    def __init__(self) -> None:
        self.on, self.name = False, ""
        self.ids: dict = {}
        self.lines: list[str] = []

    def route(self, i: int, ids: torch.Tensor, wts: torch.Tensor) -> None:
        d = torch.zeros(ids.shape[0], 512, device=ids.device).scatter_(1, ids, wts)
        if i not in self.ids:
            self.ids[i] = d
            return
        r = self.ids[i]
        same = ((d > 0) & (r > 0)).sum(-1).float().mean().item() / 10
        self.lines.append(f"router L{i} {self.name}: top-10 agreement {same:.4f}, weight error "
                          f"{((d - r).norm() / r.norm()).item():.4f}")

    def topk(self, i: int, idx: list[torch.Tensor]) -> None:
        if self.name != "0":
            return
        n = sum(t.shape[0] for t in idx)
        res = []
        for g in (2, 4, 8, 16, 32):
            u = c = 0
            for t in idx:
                for a in range(0, t.shape[0] - g + 1, max(g, t.shape[0] // 16)):
                    r = t[a : a + g]
                    u += torch.unique(r[r >= 0]).numel()
                    c += int((r >= 0).sum())
            res.append(f"{g}: {u * g / max(c, 1):.2f}")
        self.lines.append(f"topk L{i} T={n}: union of g queries / set size  " + "  ".join(res))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="/models/NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--text", nargs="+", required=True)
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--variants", nargs="+", default=["ref", "prod"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=NOCLIP)
    ap.add_argument("--save", default="")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--dump", default="", help="LAYER:FILE, save the normed inputs of that sublayer (first variant)")
    a = ap.parse_args()
    sws = []
    for v in a.variants:
        base, *rest = v.split("+")
        s = set(PROD if base == "prod" else ())
        for r in rest:
            s = s - {r[1:]} if r[0] == "-" else s | {r}
        assert s <= set(SWITCHES), s
        sws.append(s)
    ck, pr = Ckpt(a.ckpt), Probes()
    m = Model(ck, pr)
    t0 = time.time()
    if a.start:
        d = torch.load(a.save)
        if (d["next"], d["variants"]) != (a.start, a.variants):
            raise SystemExit(f"{a.save} continues at sublayer {d['next']} with variants {d['variants']}")
        toks, states, pr.ids = d["toks"], d["states"], {k: v.cuda() for k, v in d["ids"].items()}
    else:
        from mistral_common.tokens.tokenizers.tekken import Tekkenizer

        tk = Tekkenizer.from_file(os.path.join(a.ckpt, "tekken.json"))
        toks = []
        for f in a.text:
            ids = tk.encode(open(f, encoding="utf8").read(), bos=True, eos=False)[: a.tokens]
            assert len(ids) == a.tokens, (f, len(ids))
            toks.append(torch.tensor(ids))
        (emb,) = ck.get("tok_embeddings.weight")
        states = [[{"s": emb[t.cuda()][:, None].repeat(1, 3, 1).cpu()} for t in toks] for _ in sws]
        del emb
    stop = min(a.stop, len(m.pattern))
    pat = m.pattern
    # MoE blocks read their shortcut before the mixer that precedes them
    with torch.no_grad():
        i = a.start
        while i < stop:
            kind = pat[i]
            has_moe = i + 1 < len(pat) and pat[i + 1] == "E"
            p = f"layers.{i}."
            f = m.gdp(i) if kind == "M" else m.attn(i)
            nw, rl, wl, tl = ck.get(p + "attention_norm.weight", p + "attention_connection.reader.read_logit",
                                    p + "attention_connection.writer.write_logit",
                                    p + "attention_connection.writer.discount.retention_logit")
            j = i + 1
            two = j < len(pat) and pat[j] in "E-"
            if two:
                pj = f"layers.{i if has_moe else j}."  # a MoE is stored under its mixer's index
                g = m.moe(i) if has_moe else m.dense(j)
                fn, frl, fwl, ftl = ck.get(pj + "ffn_norm.weight", pj + "ffn_connection.reader.read_logit",
                                           pj + "ffn_connection.writer.write_logit",
                                           pj + "ffn_connection.writer.discount.retention_logit")
                if has_moe:
                    sn, srl = ck.get(pj + "shortcut_moe_pre_norm.weight", pj + "shortcut_moe_reader.read_logit")
            for vi, sw in enumerate(sws):
                for ti in range(len(toks)):
                    st = {"s": states[vi][ti]["s"].cuda()}
                    pr.on, pr.name = a.probe and ti == 0, str(vi)
                    x = rms(read(st["s"], rl), nw)
                    if has_moe:
                        sh = rms(read(st["s"], srl), sn)
                    if a.dump and vi == 0 and ti == 0 and int(a.dump.split(":")[0]) == i:
                        torch.save({"x": x.cpu(), "sh": sh.cpu() if has_moe else None, "s": st["s"].cpu()},
                                   a.dump.split(":", 1)[1])
                    m.write(st, sw, f(x, sw), (wl, tl))
                    if two:
                        y = rms(read(st["s"], frl), fn)
                        m.write(st, sw, g(y, sh, sw) if has_moe else g(y, sw), (fwl, ftl))
                    states[vi][ti]["s"] = st["s"].cpu()
            i += 2 if two else 1
            del f
            if two:
                del g
            if vi or ti:
                e = [(states[v][0]["s"].float() - states[0][0]["s"].float()).norm()
                     / states[0][0]["s"].float().norm() for v in range(len(sws))]
                print(f"{time.time() - t0:6.1f}s through {i}: stream error vs {a.variants[0]}: "
                      + " ".join(f"{x:.4f}" for x in e), flush=True)
    for s in pr.lines:
        print(s)
    if stop < len(pat):
        if a.save:
            ids = {k: v.cpu() for k, v in pr.ids.items()}
            torch.save({"next": i, "variants": a.variants, "toks": toks, "states": states, "ids": ids}, a.save + ".part")
            os.replace(a.save + ".part", a.save)  # a killed run leaves the previous piece's state
            print(f"saved the state after sublayer {i} to {a.save}")
        return
    rl, nw, head = ck.get("wide_residual_readout.read_logit", "norm.weight", "output.weight")
    res = []
    with torch.no_grad():
        ref_lp: list = []
        for vi in range(len(sws)):
            row = []
            for ti, t in enumerate(toks):
                x = rms(read(states[vi][ti]["s"].cuda(), rl), nw)
                nll = 0.0
                tgt = t.cuda()
                for b in range(0, x.shape[0] - 1, 512):
                    lp = torch.mm(x[b : b + 512], head.T, out_dtype=torch.float32).log_softmax(-1)
                    n = min(512, x.shape[0] - 1 - b)
                    nll -= lp[:n].gather(1, tgt[b + 1 : b + 1 + n, None]).sum().item()
                row.append(nll / (x.shape[0] - 1))
            res.append(row)
            if vi == 0:
                ref_lp = row
            print(f"{a.variants[vi]:40s} NLL " + " ".join(f"{v:.4f} ({(v / r - 1) * 100:+.2f} %)"
                                                          for v, r in zip(row, ref_lp))
                  + f"  mean {(sum(row) / sum(ref_lp) - 1) * 100:+.2f} %", flush=True)


if __name__ == "__main__":
    main()
