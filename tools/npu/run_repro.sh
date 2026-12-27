#!/usr/bin/env bash
# npu_repro.exe (build.sh で作る) を動かす。引数はそのまま渡す。使い方は docs/npu.md
cd "$(dirname "$0")/../.."; D=third_party/geniex-v0.14.0/sdk/sdk-windows-arm64/lib/llama_cpp; export GGML_HEXAGON_MM_SELECT=${GGML_HEXAGON_MM_SELECT:-2}
PATH="$PWD/$D:$PATH" build/npu/npu_repro.exe $D models/qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf results/engine/p512.tok "$@"
