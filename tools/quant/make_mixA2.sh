#!/usr/bin/env bash
# 配分Aを BF16 原本から作り直す。A2 = imatrix なし、A3 = imatrix あり。使い方: make_mixA2.sh A2|A3
set -eu; cd "$(dirname "$0")/../.."; x=$1; D=models/qwen4-mix$x; I=(); mkdir -p $D
case $x in A2) ;; A3) I=(--imatrix models/qwen4-bf16-dense/imatrix-bartowski.gguf);; *) echo "A2 か A3"; exit 1;; esac
[ ! -e $D/Qwen4-35B-A3B-mix$x.gguf ] || { echo "already exists: $D"; exit 1; }
third_party/llama.cpp-b13689-win-cpu-arm64/llama-quantize.exe --allow-requantize --max-buffer-size 2048 "${I[@]}" --output-tensor-type q4_K \
  --token-embedding-type q8_0 --tensor-type-file tools/quant/mixA.txt models/qwen4-bf16-dense/spliced.gguf $D/Qwen4-35B-A3B-mix$x.gguf Q4_K_M 5 > results/quant/mix$x.log 2>&1
