#!/usr/bin/env bash
# 自作 CPU 版と NPU 版の Prefill の速度と電力を、長さごとに CPU→NPU の順に測る (どちらもエンジン本体を使う)
# 使い方: bash tools/npu/compare.sh [長さの並び]    出力の "cores other" が 1 を超える回は、他の作業が混ざっているので使わない。電力計の更新は1秒ごとなので、電力は 2048 トークンの行で比べる
set -u; cd "$(dirname "$0")/../.."; O=results/npu/compare; mkdir -p $O
{ date; build/release/qwen4.exe models/qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf results/engine/p2048.tok --npu third_party/geniex-v0.14.0/sdk/sdk-windows-arm64/lib/llama_cpp --bench ${1:-512,2048,2048} 2>&1 | grep -E "METER|error"; date; } | tee $O/meter.log
