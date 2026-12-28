#!/bin/bash
# 自作の NPU プログラムを実機のドライバーが読むかを確かめる。署名した .cat が build/htp/load に無いと、open が 0x80000406 で断られる
cd "$(dirname "$0")/../.." || exit 1
K=$(ls -d $PWD/third_party/hexagon-sdk/*/ | tail -1); K=$(cygpath -m "$K"); H=$(ls -d "$K"/tools/HEXAGON_Tools/*/Tools | tail -1); O=build/htp/load; mkdir -p $O; cp tools/htp/load/* $O/; cd $O || exit 1; I="-I$K/incs -I$K/incs/stddef"
"$K/ipc/fastrpc/qaic/bin/qaic.exe" -mdll $I q4npu.idl && "$H/bin/hexagon-clang.exe" -mv73 -O2 -mhvx -mhvx-length=128B -fPIC -shared -G0 -Wno-everything -Wl,-soname,libq4npu_skel.so $I npu.c q4npu_skel.c -lc -o libq4npu_skel.so && "/c/Program Files/LLVM/bin/clang++.exe" -O1 -Wno-everything -D_CRT_SECURE_NO_WARNINGS $I host.cpp -x c q4npu_stub.c -o host.exe 2>/dev/null || exit 1
D=$(ls /c/Windows/System32/DriverStore/FileRepository/qcnspmcdm8380.inf_arm64_*/libcdsprpc.dll | tail -1)
timeout 40 ./host.exe "$(cygpath -w "$D")" "$(cygpath -w "$PWD")" 1 "file:///libq4npu_skel.so?q4npu_skel_handle_invoke&_modver=1.0&_dom=cdsp"
