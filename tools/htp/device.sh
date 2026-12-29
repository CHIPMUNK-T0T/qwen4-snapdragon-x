#!/bin/bash
# 自作の NPU プログラムを実機で動かし、照合と、部品ごとの速さと電力の測定をする (約1分)
#   device.sh moe / delta / qsa / qsa-long / hc: 1層分 (層 20、QSA は層 23 の、本物の重みと入力) の速さ、電力、精度を測る (約1分)
#   device.sh pass [層の数] [1: DMA を使わない] [一度に読む数]: 全体を通しで計算し、CPU の残差と比べ、速さと電力を測る (約1分。共有するメモリは 20GB)
#     1層分は、MoE が 512 トークン、ほかは 256。qsa は位置 1,792 から、qsa-long は 7,936 から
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
"$C++.exe" -std=c++20 -O2 -march=armv8.6-a+i8mm+bf16+dotprod+fp16+fp16fml -w -D_CRT_SECURE_NO_WARNINGS $I -I. -I$R/src $S/pass.cpp stub.o -o pass.exe 2>/dev/null || exit 1
[ "$1" = build ] && exit 0
D=$(ls /c/Windows/System32/DriverStore/FileRepository/qcnspmcdm8380.inf_arm64_*/libcdsprpc.dll | tail -1)
V=$(ls $R/build/htp/{v[0-9],q[12],h[12],n[12]}.bin 2>/dev/null)   # q3 は、1回に渡せる 32MB を超える
if [ "$1" = moe ] || [ "$1" = delta ]; then   # 入力は、エンジンが p512.tok の全 512 トークンで計算した層 20 の値。正解のファイルを作る htp_vectors*.exe は、先に sim.sh を流して作っておく
  B=$R/build/htp; M=$R/models/qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf; V="--layer $B/${1}20.bin"
  [ -f $B/ffn_all-20.bin ] && [ -f $B/hc_all-20.bin ] || { $R/build/release/qwen4.exe $M $R/results/engine/p512.tok --dump $B/dump.bin --dump-from 0 | tail -1; mkdir -p $B/all
    uv run --no-project --with numpy python $R/tools/htp/inputs.py $B/dump.bin $B/all ffn_mixed-20 hc_mixed-20 && for k in ffn hc; do mv $B/all/${k}_mixed-20.bin $B/${k}_all-20.bin; done && rm -r $B/dump.bin $B/all || exit 1; }
  [ -f $B/moe20.bin ] || $B/htp_vectors.exe $M 20 $B/ffn_all-20.bin 512 512 0 256 $B/moe20.bin || exit 1
  [ -f $B/delta20.bin ] || $B/htp_vectors_delta.exe $M 20 $B/hc_all-20.bin 512 256 0 16 0 64 $B/delta20.bin || exit 1
fi
case "$1" in qsa*)   # 入力の作り方は sim.sh
  B=$R/build/htp; V="--layer $B/${1}23.bin"
  [ -f $B/${1}23.bin ] || $B/htp_vectors_qsa.exe $R/models/qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf 23 $B/qsa_all-23.bin $([ "$1" = qsa ] && echo 1792 || echo 7936) 256 0 16 0 64 $B/${1}23.bin || exit 1 ;;
esac
if [ "$1" = hc ]; then
  B=$R/build/htp; V="--layer $B/hc20.bin"
  [ -f $B/hc20.bin ] || $B/htp_vectors_hc.exe $R/models/qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf 20 attn $B/res_all-19.bin 256 0 32 $B/hc20.bin || exit 1
fi
if [ "$1" = pass ]; then   # 正解は、エンジンの CPU 版が p512.tok で計算した l_last-<最後の層>
  L=${2:-40}; B=$R/build/htp/all; M=$R/models/qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf; A=l_last-$((L - 1)); mkdir -p $B
  [ -f $B/$A.bin ] || { $R/build/release/qwen4.exe $M $R/results/engine/p512.tok --dump $B/dump.bin --dump-from 0 | tail -1; uv run --no-project --with numpy python $R/tools/htp/inputs.py $B/dump.bin $B $A && rm $B/dump.bin || exit 1; }
  timeout ${LIMIT:-110} ./pass.exe "$(cygpath -w "$D")" "$(cygpath -w "$PWD")" $M $R/results/engine/p512.tok $L $B/$A.bin ${3:-0} ${4:-512} ${5:+$5 256}; exit
fi
timeout ${LIMIT:-110} ./host.exe "$(cygpath -w "$D")" "$(cygpath -w "$PWD")" $V
