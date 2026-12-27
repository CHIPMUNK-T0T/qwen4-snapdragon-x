#!/usr/bin/env bash
# KVキャッシュ型ごとに、f16 を基準とした KLD / 第1候補一致率を測る (同一ビルド・同一重み・同一入力)
# 文脈の後半だけを採点する。QSA の選択 (2048トークン) が働くよう CTX は 4096 以上にする。
set -u; cd "$(dirname "$0")/../.."; CTX=${CTX:-8192}
B=third_party/llama.cpp-b13689-win-cpu-arm64/llama-perplexity.exe; M=models/qwen4-ggml-org/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf; O=results/stage0/kv
run(){ local tag=$1; shift; "$B" -m "$M" -lm none -f $O/mixed.txt -c $CTX -b 2048 -ub 512 --chunks 1 -t 10 -tb 10 -fa on --kl-divergence-base $O/base.bin "$@" > $O/$tag.log 2>&1
  echo "== $tag exit $?"; grep -E "Final estimate|Mean +KLD|99\.0%|Maximum KLD|Same top|PPL\(Q\)/PPL|error|not supported|at least" $O/$tag.log | cut -c1-160; }
[ -f $O/base.bin ] || run f16-base -ctk f16 -ctv f16
for t in "$@"; do run $t --kl-divergence -ctk $t -ctv $t; done
