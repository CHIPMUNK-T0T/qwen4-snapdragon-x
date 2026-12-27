#!/usr/bin/env bash
# GenieX SDK (Microsoft 署名済みの NPU ライブラリ入り) の DLL を使う測定ツールを build/npu/ に作る。DLL は SDK の場所から読むので PATH に足して実行する
set -eu; cd "$(dirname "$0")/../.."; L="/c/Program Files/LLVM/bin"; D=third_party/geniex-v0.14.0/sdk/sdk-windows-arm64/lib/llama_cpp; O=build/npu; mkdir -p $O
for n in llama ggml ggml-base; do { echo "LIBRARY $n.dll"; echo EXPORTS; "$L/llvm-readobj.exe" --coff-exports $D/$n.dll | sed -n 's/^ *Name: \([A-Za-z_][A-Za-z0-9_]*\)\r*$/  \1/p'; } > $O/$n.def; "$L/llvm-dlltool.exe" -m arm64 -d $O/$n.def -l $O/$n.lib; done
for t in tools/npu/*.cpp; do "$L/clang++.exe" -O3 -std=c++20 -march=armv8.6-a+i8mm+bf16+dotprod+fp16 -D_CRT_SECURE_NO_WARNINGS -Wno-deprecated-declarations -Ithird_party/llama.cpp-223a76a1f-headers -DLLAMA_SHARED -DGGML_SHARED -DGGML_BACKEND_SHARED $t $O/llama.lib $O/ggml.lib $O/ggml-base.lib -o $O/$(basename $t .cpp).exe; done; ls $O/*.exe
