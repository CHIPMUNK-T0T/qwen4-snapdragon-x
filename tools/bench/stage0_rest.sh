#!/usr/bin/env bash
cd "$(dirname "$0")/../.."; PY="~/AppData/Roaming/uv/python/cpython-3.13-windows-x86_64-none/python.exe"
for c in t8n2 t8n1 t8n4 t10n3 t8n3; do for k in 1 2 3 4 5; do
  r=$(QUIET_WAIT_S=900 "$PY" -I tools/bench/spec_bench.py results/stage0/spec.jsonl $c); echo "$r"; echo "$r" | grep -qE "CONTAMINATED|SKIPPED" || break; done; done
bash tools/bench/kv_quality.sh f16 q8_0 q4_0 q4_1
