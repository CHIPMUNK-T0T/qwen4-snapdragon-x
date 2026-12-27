#!/usr/bin/env bash
# 量子化配分を変えたモデルを、元の Q4_K_M (KV f16) の logits を基準に KLD / 第1候補一致率 / PPL で比べる。
# 条件は kv_quality.sh と同じ (同一ビルド・同一入力・KV f16)。使い方: bash mix_quality.sh A B
set -u; cd "$(dirname "$0")/../.."
B=third_party/llama.cpp-b13689-win-cpu-arm64/llama-perplexity.exe; K=results/stage0/kv; O=results/quant
[ -f $K/base.bin ] || { echo "base.bin が無い: 先に kv_quality.sh を実行"; exit 1; }
for x in "$@"; do
  "$B" -m models/qwen4-mix$x/Qwen4-35B-A3B-mix$x.gguf -lm none -f $K/mixed.txt -c 8192 -b 2048 -ub 512 --chunks 1 -t 10 -tb 10 -fa on \
    --kl-divergence-base $K/base.bin --kl-divergence -ctk f16 -ctv f16 > $O/kld-mix$x.log 2>&1
  echo "== mix$x exit $?"; grep -E "Mean +KLD|Median|99\.0%|Maximum KLD|Same top|PPL|error|fail" $O/kld-mix$x.log | cut -c1-160
done
