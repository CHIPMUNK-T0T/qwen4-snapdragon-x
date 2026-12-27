#!/usr/bin/env bash
# vision_ref.exe を作る。mtmd.h は配布物に無いので、llama.cpp b13689 の tools/mtmd/mtmd.h を置いたフォルダーを渡す。出力は build/ref/
set -eu; H=$(cd "$1" && pwd -W); T=$(cd "${2:-$(dirname "$0")/../../third_party}" && pwd -W); cd "$(dirname "$0")/../.."; L="/c/Program Files/LLVM/bin"; D=$T/llama.cpp-b13689-win-cpu-arm64; O=build/ref; mkdir -p $O
for n in llama ggml ggml-base mtmd; do { echo "LIBRARY $n.dll"; echo EXPORTS; "$L/llvm-readobj.exe" --coff-exports $D/$n.dll | sed -n 's/^ *Name: \([A-Za-z_][A-Za-z0-9_]*\)\r*$/  \1/p'; } > $O/$n.def; "$L/llvm-dlltool.exe" -m arm64 -d $O/$n.def -l $O/$n.lib; done
"$L/clang++.exe" -O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS -Wno-deprecated-declarations -I$T/llama.cpp-b13689-headers -I$H -DLLAMA_SHARED -DGGML_SHARED -DGGML_BACKEND_SHARED tools/ref/vision_ref.cpp $O/llama.lib $O/ggml.lib $O/ggml-base.lib $O/mtmd.lib -o $O/vision_ref.exe
cp -n $D/llama.dll $D/mtmd.dll $D/ggml*.dll $D/libomp.dll $O/
