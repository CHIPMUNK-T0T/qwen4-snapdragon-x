#!/usr/bin/env bash
# 配分Aを BF16 原本から作り直す。A2 = imatrix なし、A3 = imatrix あり。使い方: make_mixA2.sh A2|A3
set -eu; cd "$(dirname "$0")/../.."; x=$1; I=(); mkdir -p results/quant
case $x in A2) ;; A3) I=(--imatrix models/qwen4-bf16-dense/imatrix-bartowski.gguf);; *) echo "A2 か A3"; exit 1;; esac
[ ! -e models/qwen4-mix$x/Qwen4-35B-A3B-mix$x.gguf ] || { echo "already exists: models/qwen4-mix$x"; exit 1; }
bash tools/quant/quantize.sh models/qwen4-bf16-dense/spliced.gguf models/qwen4-mix$x/Qwen4-35B-A3B-mix$x.gguf tools/quant/mixA.txt "${I[@]}" 2>&1 | tee results/quant/mix$x.log
exit ${PIPESTATUS[0]}
