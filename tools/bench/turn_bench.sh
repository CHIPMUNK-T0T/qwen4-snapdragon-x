#!/bin/bash
# 会話に足した入力を、NPU と CPU のどちらで読むのが速いかを測る。使い方 (他の作業が無いときに。約2分):
#   build/release/turn_bench.exe <model.gguf> <mtp.gguf> <NPU の DLL のフォルダー> results/engine/all.tok 5000 256,512,1024,2048 5
# turn_bench をビルドする (エンジンのビルド結果を使うので、先に cmake --build --preset release)
cd "$(dirname "$0")/../.."; O=build/release/CMakeFiles/qwen4.dir/src
"/c/Program Files/LLVM/bin/clang++.exe" -O3 -std=c++20 "-march=armv8.6-a+i8mm+bf16+dotprod+fp16+fp16fml" -D_CRT_SECURE_NO_WARNINGS -fms-runtime-lib=dll tools/bench/turn_bench.cpp $(ls $O/*.obj | grep -v -e main -e options -e probe -e server -e http -e conversations -e vision) -o build/release/turn_bench.exe
