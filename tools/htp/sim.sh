#!/bin/bash
# 自作の NPU カーネルを、Hexagon のシミュレーターで確かめる (NPU も PC の設定も使わない)
# 入力は、エンジンが results/engine/p512.tok の末尾 48 トークンで計算した MoE と DeltaNet の入力 (build/htp/{ffn,hc}_mixed-<層>.bin)。無ければ作る
cd "$(dirname "$0")/../.." || exit 1
H=$(ls -d third_party/hexagon-sdk/*/tools/HEXAGON_Tools/*/Tools | tail -1); O=build/htp; mkdir -p $O; M=models/qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf
if [ ! -f $O/ffn_mixed-39.bin ] || [ ! -f $O/hc_mixed-38.bin ]; then
  build/release/qwen4.exe $M results/engine/p512.tok --dump $O/dump.bin --dump-from 464 | tail -1
  uv run --no-project --with numpy python tools/htp/inputs.py $O/dump.bin $O ffn_mixed-{0,20,39} hc_mixed-{0,20,38} && rm $O/dump.bin || exit 1
fi
for n in htp_vectors htp_vectors_delta; do
  "/c/Program Files/LLVM/bin/clang++.exe" -std=c++20 -O2 -march=armv8.6-a+i8mm+bf16+dotprod+fp16+fp16fml -D_CRT_SECURE_NO_WARNINGS -Isrc tests/$n.cpp -o $O/$n.exe || exit 1
done
"$H/bin/hexagon-clang.exe" -mv73 -O2 -mhvx -mhvx-length=128B -mhmx -Wall -Wno-unused-function -Isrc/htp -Itools/htp/device tests/htp_sim.c -lm -o $O/htp_sim.elf || exit 1
sim() { (cd $O && timeout 100 "../../$H/bin/hexagon-sim.exe" --mv73 --simulated_returnval htp_sim.elf -- "$@" 2>&1 | grep -vE "INFO|^$|T[0-9]:|Done|Total"); }
rm -f $O/s[0-9].txt; n=0; for t in "0 36 36 0 14" "20 34 2 0 40" "39 1 1 0 110"; do   # MoE: 層、トークン数、入力の種類、Expert の範囲
  n=$((n + 1)); set -- $t
  (echo "== layer $1, MoE: tokens, kinds, experts from, to: $2 $3 $4 $5"; $O/htp_vectors.exe $M $1 $O/ffn_mixed-$1.bin $2 $3 $4 $5 $O/v$n.bin && sim v$n.bin) > $O/s$n.txt & done
n=3; for t in "0 36 5 6 0 2" "20 65 0 1 62 64" "38 1 15 16 30 32"; do   # DeltaNet: 層、トークン数、ヘッドの組の範囲、出力の32列ごとの組の範囲
  n=$((n + 1)); set -- $t
  (echo "== layer $1, DeltaNet: tokens, heads from, to, outputs from, to: $2 $3 $4 $5 $6"; $O/htp_vectors_delta.exe $M $1 $O/hc_mixed-$1.bin 48 $2 $3 $4 $5 $6 $O/v$n.bin && sim v$n.bin) > $O/s$n.txt & done
# 実機だけで使う、DeltaNet の1層全体
$O/htp_vectors_delta.exe $M 20 $O/hc_mixed-20.bin 48 160 0 16 0 64 $O/v7.bin &
($O/htp_vectors.exe $M 0 $O/ffn_mixed-0.bin 1 1 0 0 $O/w.bin && sim w.bin work) > $O/s9.txt & wait   # 実機の速さの測定に使う仕事
cat $O/s[0-9].txt; ! grep -q FAIL $O/s[0-9].txt && [ "$(cat $O/s[0-9].txt | grep -c '^ok')" = 25 ]
