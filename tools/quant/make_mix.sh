#!/usr/bin/env bash
# Q4_K_M を元に、毎回読む重みの量子化配分だけを変えたモデルを作る。使い方: make_mix.sh A|B
set -eu; cd "$(dirname "$0")/../.."; x=$1
S=models/qwen4-ggml-org/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf; D=models/qwen4-mix$x; mkdir -p $D results/quant
[ ! -e $D/Qwen4-35B-A3B-mix$x.gguf ] || { echo "already exists: $D"; exit 1; }
third_party/llama.cpp-b13689-win-cpu-arm64/llama-quantize.exe --allow-requantize --max-buffer-size 2048 --output-tensor-type q4_K \
  --token-embedding-type q8_0 --tensor-type-file tools/quant/mix$x.txt $S $D/Qwen4-35B-A3B-mix$x.gguf Q4_K_M 5 > results/quant/mix$x.log 2>&1
