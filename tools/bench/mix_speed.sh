#!/usr/bin/env bash
# 元 / mixA / mixB の decode 速度を同条件で比べる。発熱の偏りを打ち消すため 元→A→B→B→A→元 の順に測る。
# 使い方: bash mix_speed.sh <uvのpython.exe>
set -u; cd "$(dirname "$0")/../.."; PY=$1; O=results/quant/speed; export QUIET_WAIT_S=${QUIET_WAIT_S:-120}
declare -A M=([orig]=models/qwen4-ggml-org/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf [mixA]=models/qwen4-mixA/Qwen4-35B-A3B-mixA.gguf [mixB]=models/qwen4-mixB/Qwen4-35B-A3B-mixB.gguf)
mkdir -p $O
i=0; for m in orig mixA mixB mixB mixA orig; do i=$((i+1)); printf '%s %s: ' "$i" "$m"; QWEN_MODEL=${M[$m]} "$PY" -I tools/bench/spec_bench.py $O/$i-$m.jsonl t8n0 t8n3; done
