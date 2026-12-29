#!/bin/bash
# 自作の NPU プログラムを実機で動かし、照合と、部品ごとの速さと電力の測定をする (約1分)
#   device.sh moe: MoE 1層分 (本物の重み 256 Expert、512 トークン) の速さ、電力、精度を測る (約1分)
# 署名した libq4npu.cat が build/htp/device に無いと、open が 0x80000406 で断られる。署名は tools/htp/sign.sh
cd "$(dirname "$0")/../.." || exit 1
K=$(ls -d $PWD/third_party/hexagon-sdk/*/ | tail -1); K=$(cygpath -m "$K"); H=$(ls -d "$K"/tools/HEXAGON_Tools/*/Tools | tail -1); R=$(cygpath -m "$PWD"); O=build/htp/device; mkdir -p $O; cd $O || exit 1
I="-I$K/incs -I$K/incs/stddef"; S=$R/tools/htp/device
"$K/ipc/fastrpc/qaic/bin/qaic.exe" -mdll $I $S/q4npu.idl || exit 1
"$H/bin/hexagon-clang.exe" -mv73 -O2 -mhvx -mhvx-length=128B -mhmx -fPIC -G0 -Wall -Wno-unused-function $I -I$K/rtos/qurt/computev73/include -I$K/rtos/qurt/computev73/include/qurt -I. -I$S -I$R/src/htp -I$R/tests $S/npu.c -c -o npu.o || exit 1
"$H/bin/hexagon-clang.exe" -mv73 -O2 -fPIC -w $I -I. q4npu_skel.c -c -o skel.o || exit 1
# リンカーは同じ .o からでも違うバイト列を出すことがある。.o が同じなら作り直さない (作り直すと、署名もし直しになる)
[ -f libq4npu_skel.so ] && [ "$(cat npu.o skel.o | md5sum)" = "$(cat linked 2>/dev/null)" ] || { "$H/bin/hexagon-clang.exe" -mv73 -shared -fPIC -G0 -Wl,-soname,libq4npu_skel.so npu.o skel.o "$H/target/hexagon/lib/v73/G0/pic/libgcc.a" -lc -lm -o libq4npu_skel.so && cat npu.o skel.o | md5sum > linked || exit 1; }
C="/c/Program Files/LLVM/bin/clang"; "$C.exe" -O1 -w $I -I. -c q4npu_stub.c -o stub.o && "$C++.exe" -std=c++20 -O1 -w -D_CRT_SECURE_NO_WARNINGS $I -I. -I$R/src -I$S $S/host.cpp stub.o -o host.exe || exit 1
[ "$1" = build ] && exit 0
D=$(ls /c/Windows/System32/DriverStore/FileRepository/qcnspmcdm8380.inf_arm64_*/libcdsprpc.dll | tail -1)
V=$(ls $R/build/htp/v[0-9].bin 2>/dev/null)
if [ "$1" = moe ]; then   # 入力は、エンジンが p512.tok の全 512 トークンで計算した層 20 の MoE の入力。正解のファイルは先に sim.sh を流して htp_vectors.exe を作っておく
  B=$R/build/htp; M=$R/models/qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf; V="--moe $B/moe20.bin"
  [ -f $B/ffn_all-20.bin ] || { $R/build/release/qwen4.exe $M $R/results/engine/p512.tok --dump $B/dump.bin --dump-from 0 | tail -1; mkdir -p $B/all
    uv run --no-project --with numpy python $R/tools/htp/inputs.py $B/dump.bin $B/all ffn_mixed-20 && mv $B/all/ffn_mixed-20.bin $B/ffn_all-20.bin && rm -r $B/dump.bin $B/all || exit 1; }
  [ -f $B/moe20.bin ] || $B/htp_vectors.exe $M 20 $B/ffn_all-20.bin 512 512 0 256 $B/moe20.bin || exit 1
fi
timeout ${LIMIT:-110} ./host.exe "$(cygpath -w "$D")" "$(cygpath -w "$PWD")" $V
