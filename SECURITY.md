<!-- Rewritten in 2026 by NemoChonk GB10 contributors; replaces the upstream vLLM security policy. -->

# Security Policy

This repository is a modified vLLM tree for NVIDIA GB10. It is not maintained by the vLLM project.

## Reporting a vulnerability

Please report security issues in this repository privately with
[GitHub's vulnerability report form](https://github.com/konnosena/nemochonk-gb10-engine/security/advisories/new).
Do not open a public issue.

If the problem also exists in unmodified vLLM, report it to
[the vLLM project](https://github.com/vllm-project/vllm/security/advisories/new) instead.

Only the latest commit on `main` receives fixes. This is a volunteer project with no guaranteed response time.

## Running the server safely

- The API has no authentication. `scripts/serve_gb10.sh` listens on `127.0.0.1` by default.
- `HOST=0.0.0.0` exposes the API to every network the machine is on. Use it only on a trusted network, behind
  a firewall or an authenticating reverse proxy, and never directly on the internet.
- Load weights and drafter files only from sources you trust.
- See the [vLLM security guide](https://docs.vllm.ai/en/latest/usage/security.html) for the assumptions vLLM makes.
