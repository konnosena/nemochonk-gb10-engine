# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
"""scripts/ab_gb10.py with a stub `docker` whose container is a small fake server (Linux, no GPU)."""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="needs bash and POSIX signals")

DOCKER = r'''#!/usr/bin/env python3
import json, os, signal, subprocess, sys
state, argv = os.environ["STUB"], sys.argv[1:]
box = os.path.join(state, "container.json")
with open(os.path.join(state, "calls"), "a") as f:
    f.write(json.dumps(argv) + "\n")
if argv[0] == "run":
    envs = [argv[i + 1] for i, x in enumerate(argv) if x == "-e"]
    mode = os.environ.get("STUB_MODE", "")
    if mode == "run_fails":
        sys.exit(125)
    pid = 0
    if mode not in ("exits", "never_ready"):
        port = argv[argv.index("--port") + 1]
        pid = subprocess.Popen([sys.executable, os.path.join(state, "server.py"), port], start_new_session=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid
    json.dump({"env": envs, "pid": pid, "running": mode != "exits"}, open(box, "w"))
elif argv[0] in ("inspect", "container"):
    if not os.path.exists(box):
        sys.exit(1)
    c = json.load(open(box))
    print(json.dumps(c["env"]) if "Env" in " ".join(argv) else str(c["running"]).lower())
elif argv[0] in ("stop", "rm", "kill") and os.path.exists(box):
    pid = json.load(open(box))["pid"]
    if pid:
        os.kill(pid, signal.SIGKILL)
    os.remove(box)
'''

# answers every request at once; the chat reply repeats the access code of the prompt
SERVER = r'''
import json, os, re, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
drafts = [0]

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body):
        data = body if isinstance(body, str) else json.dumps(body)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(data.encode())

    def do_GET(self):
        if self.path == "/metrics":
            drafts[0] += 10
            self.send("".join(f'vllm:spec_decode_num_{k}_total{{engine="0"}} {v}\n' for k, v in
                              (("drafts", drafts[0]), ("accepted_tokens", drafts[0] * 1.5))))
        else:
            self.send({"data": [{"id": "stub"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if os.environ.get("STUB_MODE") == "measure_hangs":
            time.sleep(60)
        if os.environ.get("STUB_MODE") == "measure_fails":
            self.send_error(500)
        elif self.path == "/tokenize":
            n = len(body["prompt"]) // 4
            self.send({"count": n, "tokens": list(range(n))})
        elif self.path == "/v1/completions":
            lp = [None] + [{str(i): {"logprob": -2.0}} for i in body["prompt"][1:]]
            self.send({"choices": [{"prompt_logprobs": lp}]})
        elif body.get("stream"):
            chunk = {"choices": [{"delta": {"content": "x"}}]}
            usage = {"choices": [], "usage": {"completion_tokens": 3, "prompt_tokens": 100}}
            self.send_response(200)
            self.end_headers()
            for d in (chunk, chunk, usage):
                time.sleep(0.01)
                self.wfile.write(f"data: {json.dumps(d)}\n\n".encode())
                self.wfile.flush()
        else:
            code = re.search(r"access code of this file is (\d+)", body["messages"][0]["content"])[1]
            self.send({"choices": [{"message": {"content": f"The code is {code}."}}]})

ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
'''


@pytest.fixture
def box(tmp_path):
    """A copy of what ab_gb10.py and serve_gb10.sh read, with stand-ins for the model, the venv and the kernels."""
    engine = tmp_path / "engine"
    for part in ("scripts", "vllm/config", "docs/features/speculative_decoding"):
        shutil.copytree(REPO / part, engine / part)
    nv = "vllm/models/mistral/mistral_large5/nvidia"
    files = [f"engine/{nv}/{so}" for so in ("sw2/_sw2_C.so", "sw2/_sw2p_C.so", "sw2/_fpf_C.so", "sw2/_fpf6_C.so",
                                             "sw2/_fpf7_C.so", "sw2/_fpf7w_C.so", "fidx/_fidx_C.so", "wyp/_wyp_C.so",
                                             "wyp/_wyr_C.so", "wyp/_wyf_C.so", "tpf/_tpf_C.so", "smqa/_smqa_C.so")]
    files += ["model/tekken.json", "work/venv/bin/vllm", "dr/nemochonk-nano-ja-mtp-drafter.safetensors",
              "dr/draft_vocab_32k.json", "df/model.safetensors"]
    for name in files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch(mode=0o755)
    (tmp_path / "df/config.json").write_text('{"architectures": ["DFlash2DraftModel"]}')
    for name, text in (("bin/docker", DOCKER), ("server.py", SERVER)):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text)
    (tmp_path / "bin/docker").chmod(0o755)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = os.environ | {
        "PATH": f"{tmp_path}/bin:{os.environ['PATH']}", "STUB": str(tmp_path), "PORT": str(port), "WARMUP": "0",
        "MODEL_DIR": str(tmp_path / "model"), "WORK_DIR": str(tmp_path / "work"), "DRAFTER_DIR": str(tmp_path / "dr"),
        "DFLASH_DIR": str(tmp_path / "df"), "MIN_AVAIL_GIB": "0",
    }  # fmt: skip
    cmd = [sys.executable, str(engine / "scripts/ab_gb10.py"), "--out", str(tmp_path / "out.json"),
           "--sizes", "256,512,1024", "--max-tokens", "8", "--nll-tokens", "200"]  # fmt: skip
    return tmp_path, cmd, env


def ab(box, *args, **env):
    tmp, cmd, base_env = box
    return subprocess.run([*cmd, *args], env=base_env | env, capture_output=True, text=True, timeout=120)


def calls(tmp):
    path = tmp / "calls"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def test_runs_each_configuration_and_stops_it(box):
    tmp = box[0]
    r = ab(box, "--configs", "base,previous,dflash2,base")
    print(r.stdout, r.stderr)
    assert r.returncode == 0
    assert not (tmp / "container.json").exists()
    base, previous, dflash2, base2 = [c for c in calls(tmp) if c[0] == "run"]
    envs = [x for i, x in enumerate(previous) if previous[i - 1] == "-e"]
    # the last value of a name wins
    assert envs.index("SW2_FUSED_V7=1") < envs.index("SW2_FUSED_V7=0")
    assert envs.index("NEMO_BUSY_BUDGET=8192") < envs.index("NEMO_BUSY_BUDGET=0")
    assert envs[-1].startswith("AB_RUN=")
    assert previous[-2:] == ["--max-num-batched-tokens", "12288"]
    assert previous[previous.index("--kv-cache-memory-bytes") + 1] == "41666288693"
    assert base[base.index("--kv-cache-memory-bytes") + 1] == "32212254720"
    assert '"copy_min_match"' in base[base.index("--speculative-config") + 1]
    assert '"method":"dflash"' in dflash2[dflash2.index("--speculative-config") + 1]
    assert "SW2_FUSED_V7=0" not in base
    assert "own code, together" in r.stdout and "8/8" in r.stdout
    assert "previous: NLL +0.00 % (limit 1 %); prefill faster than noise: 256 " in r.stdout
    runs = json.loads((tmp / "out.json").read_text())["runs"]
    assert runs[0]["nll"]["en"] == {"tokens": 199, "nll": 2.0}
    assert runs[0]["decode"]["t1"]["spec"] == {"drafts": 10, "accepted_tokens": 15}
    assert [len(x) for x in runs[0]["prefill"].values()] == [3, 2, 1]


def test_port_in_use(box):
    tmp, _, env = box
    with socket.socket() as s:
        s.bind(("127.0.0.1", int(env["PORT"])))
        s.listen()
        r = ab(box)
    assert r.returncode and "is in use" in r.stderr
    assert not calls(tmp)


def test_container_name_in_use(box):
    tmp = box[0]
    (tmp / "container.json").write_text('{"env": [], "pid": 0, "running": true}')
    r = ab(box)
    assert r.returncode and "a container named nemochonk-ab exists" in r.stderr
    assert (tmp / "container.json").exists()
    assert {c[0] for c in calls(tmp)} == {"container"}


@pytest.mark.parametrize("mode", ["run_fails", "exits", "measure_fails"])
def test_failure_leaves_no_container(box, mode):
    tmp = box[0]
    r = ab(box, "--configs", "base,previous", STUB_MODE=mode)
    print(r.stdout, r.stderr)
    assert r.returncode == 1
    assert "base: FAILED" in r.stdout and "previous: FAILED" in r.stdout
    assert not (tmp / "container.json").exists()


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("mode", ["never_ready", "measure_hangs"])
def test_interrupt_stops_the_container(box, sig, mode):
    tmp, cmd, env = box
    p = subprocess.Popen(cmd, env=env | {"STUB_MODE": mode}, start_new_session=True)
    for _ in range(100):
        if (tmp / "container.json").exists():
            break
        time.sleep(0.1)
    time.sleep(2)
    # Ctrl-C reaches the whole process group, a plain kill only the script
    os.killpg(p.pid, sig) if sig == signal.SIGINT else p.send_signal(sig)
    assert p.wait(timeout=30) != 0
    assert not (tmp / "container.json").exists()
    assert ["stop", "-t", "30", "nemochonk-ab"] in calls(tmp)
