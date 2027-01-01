#!/bin/bash
# 試験の入口: check.sh <種類> [引数...]。先に cmake --build --preset release。記録は results/check/
#   unit            単体と、モデルの要らない API の試験 (約30秒)
#   step            1トークンずつの計算と、まとめ計算・検証の一致。文章と画像 (約1分)
#   long            同じことを、QSA の選別が働く2,400トークンで (約3分)
#   multi           まとめての生成が、1本ずつの出力と同じか (約2分)
#   same <版>       全層の出力と logits が、前の版のフォルダー (自分で残しておいたもの) と同じか (約30秒)
#   cpu [試験...]   CPU だけのサーバーで test_api.py を流す。省くと全部 (約12分)
#   npu [試験...]   NPU 構成のサーバーで流す。省くと全部 (約11分)
#   handoff         NPU だけ、途中から再開、CPU の続きを NPU で読んだ会話が、CPU だけの会話と合うか。NPU が読む間の生成が、単独と同じか (約3分)
#   deep [長さ] [間隔]  長い会話を1回で読み、その間も短い会話を続ける。省くと25万トークン、45秒ごと (約17分)。結果は results/deep/
#   stop            サーバーの二重起動と終了 (約20秒)
#   speed <版>      生成の速さを、前の版と交互に測る (約3分。他の作業が無いときに)
cd "$(dirname "$0")/.."; X=build/release/qwen4.exe; M=models/qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf; G=models/qwen4-ggml-org/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf; E=results/engine; P=results/mtp/prompts; T=results/check; mkdir -p $T; bad=0
PY="uv run --no-project --python cpython-3.12-windows-aarch64 --with openai --with jsonschema --with pillow --with numpy python -X utf8"
# モデルは1つ18〜22GB。2つ載せるとメモリが尽きるので、モデルを使う試験は1つずつ順番に行う。持ち主が消えていたら引き取る
L=build/.model.lock; server=
[ -d build/release ] || { echo "build first: cmake --build --preset release"; exit 1; }
turn() {
  local p w=0 none=0
  until mkdir $L 2>/dev/null; do
    p=$(cat $L/pid 2>/dev/null); [ -n "$p" ] && none=0 || none=$((none + 1))
    if [ -n "$p" ] && ! kill -0 "$p" 2>/dev/null || [ $none -gt 5 ]; then rm -f $L/pid; rmdir $L 2>/dev/null; none=0; continue; fi
    [ $w = 0 ] && echo "waiting for another test (process ${p:-unknown})"; w=1; sleep 3
  done
  echo $$ > $L/pid
  if tasklist //FI "IMAGENAME eq qwen4.exe" 2>/dev/null | grep -q '^qwen4'; then echo "qwen4.exe is already running, stop it first (two models do not fit in memory)"; exit 1; fi
}
finish() { [ -n "$server" ] && bash tools/api/stop.sh $server; [ "$(cat $L/pid 2>/dev/null)" = $$ ] && rm -f $L/pid && rmdir $L; }
trap finish EXIT; trap 'exit 1' INT TERM
result() { [ "$1" = 0 ] && echo "ok   $2" || { echo "FAIL $2"; bad=1; }; }
exact() { "$X" $M "${@:2}" > $T/$1.txt 2>&1; grep -q 'bit-exact' $T/$1.txt; result $? "$1: $(grep -m1 'bit-exact\|error\|differ' $T/$1.txt | cut -c1-120)"; }
api() { local port=$1 t; shift; for t in "$@"; do s=$SECONDS; timeout 400 $PY tools/api/test_api.py $t $port > $T/$server-$t.txt 2>&1; result $? "$server $t: $(grep -c '^ok' $T/$server-$t.txt) ok, $((SECONDS - s)) s"; grep '^FAIL' $T/$server-$t.txt | cut -c1-250; done; }
# 他のプログラムが1コアを超えて使っていた回には * を付ける (その値は使わない)
speeds() { paste -d' ' <(sed -n 's#.*/\([a-z0-9]*\).tok draft \([0-9]\): \([0-9.]*\) tok/s.*#\1 \2 \3#p' $T/speed$1.txt) <(sed -n 's/^METER.*other *\([0-9.]*\).*/\1/p' $T/speed$1.err) | awk '{ printf "  %s 先読み%s個 %s tok/s%s", $1, $2, $3, ($4 > 1 ? " *他の作業 " $4 " コア" : "") } END { print "" }'; }
fake() { build/release/fake_server.exe $G $1 "${@:3}" > $T/$2.log 2>&1 & f=$!; sleep 3; kill -0 $f 2>/dev/null || result 1 "fake_server did not start on port $1"; }
serve() { turn; server=$1; [ $1 = npu ] && export NPU=1; bash tools/api/serve.sh $2 $1 "${@:3}" || exit 1; }
k=$1; shift
case $k in
unit)
  build/release/kernel_test.exe > $T/kernel.txt 2>&1 & a=$!; build/release/call_test.exe > $T/call.txt 2>&1 & b=$!; build/release/grammar_test.exe $G $T/grammar.jsonl > $T/grammar.txt 2>&1 & c=$!
  wait $a; result $? "kernel_test: $(grep -c '^ok' $T/kernel.txt) ok"; wait $b; result $? call_test; wait $c; result $? "grammar_test: $(tail -1 $T/grammar.txt)"
  $PY tests/grammar_check.py $T/grammar.jsonl > $T/grammar-check.txt 2>&1; result $? "grammar_check: $(tail -1 $T/grammar-check.txt)"; rm -f $T/grammar.jsonl
  $PY tests/image_check.py $T > $T/image-check.txt 2>&1; result $? "image_check: $(grep -c '^ok' $T/image-check.txt) ok"
  for o in '-t 0' '--kv 5' '--mtp 8' '--ctx 256K' '--ctx 262145' '-n 0' '--check yes' '--image-max 100'; do timeout 5 $X none.gguf --serve 8110 $o 2>&1 | grep -q "^error: ${o% *} must be"; result $? "refuses $o"; done
  timeout 5 $X none.gguf $E/a.tok --chat 1 2>&1 | grep -q '^error: a token file takes no'; result $? "refuses a token file with --chat"
  timeout 5 $X none.gguf --chat 1 -b 0 2>&1 | grep -q '^error: -b 0 cannot'; result $? "refuses -b 0 with --chat"
  fake 8107 fake; server=fake; api 8107 calls; kill $f; fake 8108 fake-memory 20 900; api 8108 memory queue; server=; kill $f;;
step) turn; exact step $E/p300.tok --check 1; exact step-mtp $E/p300.tok --check 1 --mtp 2; exact step-image -p '色は?' --image results/vision/shapes.png,results/vision/text.png --check 1 --mtp 2 --npu off;;
long) turn; exact long $E/long.tok --check 1;;
multi) turn; "$X" $M $E/p300.tok,$E/p512.tok,$P/ja1.tok,$P/code.tok -n 32 --multi 2,1 > $T/multi.txt 2>&1; n=$(grep -c 'same output' $T/multi.txt); [ "$n" = 10 ]; result $? "multi: $n of 10 the same as one by one";;
same) turn; a=$T/old.dump; b=$T/new.dump; rm -f $a $b; dump() { $1/qwen4.exe $M $E/p300.tok --dump $2 --dump-from 280 --mtp 0 -n 2 > /dev/null 2>&1; }; dump "$1" $a && dump build/release $b && [ -s $a ] && cmp $a $b; result $? "layers and logits equal $1 ($(stat -c %s $a) bytes)"; rm -f $a $b;;
cpu) serve cpu 8105 --npu off; [ $# = 0 ] && set -- basic http image combo json tools exact slots share mix agent team queue; api 8105 "$@";;
npu) serve npu 8106; [ $# = 0 ] && set -- basic http image combo json tools share both long agent; api 8106 "$@"; $PY tools/api/policy.py 8106; r=$?; p=$(grep '^slot' results/api/npu.log | tail -4 | awk '{ printf "%d", !/ 0 of them on the NPU/ }'); [ $r = 0 ] && [ "$p" = 0110 ]; result $? "NPU reads 600 tokens, and 100 while another is written ($p)"; ! grep -i 'NPU failed' results/api/npu.log; result $? "no NPU failure";;
deep) serve deep 8109; $PY tools/api/test_deep.py 8109 "$(go env GOROOT)/src" ${1:-250000} ${2:-45} deep${1:-250000} 2>&1 | tee $T/deep.txt; tail -1 $T/deep.txt | grep -q '^all passed'; result $? "deep ${1:-250000}"
  set -- $(sed -n 's/.* kept, \([0-9]*\) read in [0-9.]* s, \([0-9]*\) of them on the NPU.*/\1 \2/p' results/api/deep.log | sort -n | tail -1); [ $((${2:-0} * 10)) -ge $((${1:-1} * 9)) ]; result $? "the NPU read ${2:-0} of the ${1:-0} tokens"; ! grep 'NPU failed' results/api/deep.log; result $? "no NPU failure";;
handoff) turn; tr -s ' \n' ' ' < $E/all.tok | cut -d' ' -f1-5400 > $T/edge.tok
  "$X" $M $T/edge.tok --npu on --npu-check 5117 > $T/npu-check.txt 2>&1; result $? "$(tail -1 $T/npu-check.txt | cut -c1-150)"; "$X" $M $E/p2048.tok --npu on --both 256 > $T/npu-both.txt 2>&1; result $? "$(grep '^alone' $T/npu-both.txt)";;
stop) turn; $PY tools/api/test_stop.py; result $? stop;;
speed) turn; n=0; for x in "$1" build/release build/release "$1"; do n=$((n + 1)); $x/qwen4.exe $M $P/ja1.tok,$P/en1.tok,$P/code.tok -n 96 --mtp-bench 0,2 > $T/speed$n.txt 2> $T/speed$n.err; echo "== $x"; speeds $n; done;;
*) sed -n 2,13p "$0"; exit 1;;
esac
exit $bad
