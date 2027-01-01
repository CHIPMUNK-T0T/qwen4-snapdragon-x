#!/usr/bin/env bash
# Q4_K_M を元に、毎回読む重みの量子化配分だけを変えたモデルを作る。使い方: make_mix.sh A|B
set -eu; cd "$(dirname "$0")/../.."; x=$1; mkdir -p results/quant
[ ! -e models/qwen4-mix$x/Qwen4-35B-A3B-mix$x.gguf ] || { echo "already exists: models/qwen4-mix$x"; exit 1; }
bash tools/quant/quantize.sh models/qwen4-ggml-org/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf models/qwen4-mix$x/Qwen4-35B-A3B-mix$x.gguf tools/quant/mix$x.txt 2>&1 | tee results/quant/mix$x.log
exit ${PIPESTATUS[0]}
