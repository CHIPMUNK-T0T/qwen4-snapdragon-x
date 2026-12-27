#!/bin/bash
# 試験用にサーバーを裏で起動し、使えるようになるまで待つ: serve.sh <ポート> <記録の名前> [追加の引数...]。止めるのは stop.sh <名前>
cd "$(dirname "$0")/../.."; port=$1; name=$2; shift 2; mkdir -p results/api; rm -f results/api/$name.pid
curl -s -m 2 http://127.0.0.1:$port/health > /dev/null && { echo "port $port is already used by another server, stop it first"; exit 1; }   # 残っていた古いサーバーを試さない
build/release/qwen4.exe models/qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf --serve $port "$@" > results/api/$name.out 2> results/api/$name.log < /dev/null & p=$!; echo $p > results/api/$name.pid
for i in $(seq 90); do kill -0 $p 2>/dev/null || break; curl -s -m 2 http://127.0.0.1:$port/health > /dev/null && exit 0; sleep 1; done; tail -5 results/api/$name.log; exit 1
