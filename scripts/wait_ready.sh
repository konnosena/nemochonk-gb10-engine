#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 NemoChonk GB10 contributors
#
# wait_ready.sh <container> <host> <port> [timeout_s]
# Exits 0 once /v1/models answers. Exits 1 if the container stops, on timeout (default 1800 s), or when
# MemAvailable drops below MIN_AVAIL_GIB (default 8): GB10 memory is shared with the OS, so the container is
# stopped before the host runs out of memory.
C=$1; H=$2; P=$3; T=${4:-1800}; MIN=${MIN_AVAIL_GIB:-8}; t0=$(date +%s)
while true; do
  if curl -sf -m 3 "http://$H:$P/v1/models" >/dev/null; then echo "ready after $(( $(date +%s) - t0 )) s"; exit 0; fi
  if [ "$(docker inspect -f '{{.State.Running}}' "$C" 2>/dev/null)" != "true" ]; then echo "container $C is not running"; exit 1; fi
  ma=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  if [ "$ma" -lt "$MIN" ]; then echo "MemAvailable ${ma} GiB < ${MIN} GiB, stopping $C"; docker kill "$C" >/dev/null; exit 1; fi
  if [ $(( $(date +%s) - t0 )) -gt "$T" ]; then echo "not ready after $T s"; exit 1; fi
  sleep 2
done
