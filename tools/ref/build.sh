#!/usr/bin/env bash
# dump_ref.exe を、配布 DLL と同じ版のヘッダーで作る。出力は build/ref/ (DLL も同じ場所へ複製する)
set -eu; cd "$(dirname "$0")/../.."; L="/c/Program Files/LLVM/bin"; D=third_party/llama.cpp-b13689-win-cpu-arm64; O=build/ref; mkdir -p $O
for n in llama ggml ggml-base; do { echo "LIBRARY $n.dll"; echo EXPORTS; "$L/llvm-readobj.exe" --coff-exports $D/$n.dll | sed -n 's/^ *Name: \([A-Za-z_][A-Za-z0-9_]*\)\r*$/  \1/p'; } > $O/$n.def; "$L/llvm-dlltool.exe" -m arm64 -d $O/$n.def -l $O/$n.lib; done
"$L/clang++.exe" -O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS -Wno-deprecated-declarations -Ithird_party/llama.cpp-b13689-headers -DLLAMA_SHARED -DGGML_SHARED -DGGML_BACKEND_SHARED tools/ref/dump_ref.cpp $O/llama.lib $O/ggml.lib $O/ggml-base.lib -o $O/dump_ref.exe
"$L/clang++.exe" -O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS -Ithird_party/llama.cpp-b13689-headers -DLLAMA_SHARED -DGGML_SHARED -DGGML_BACKEND_SHARED tools/ref/mtp_ref.cpp $O/llama.lib $O/ggml.lib $O/ggml-base.lib -o $O/mtp_ref.exe
cp -n $D/llama.dll $D/ggml*.dll $D/libomp.dll $O/; ls $O
