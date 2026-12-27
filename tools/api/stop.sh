#!/bin/bash
# serve.sh で起動したサーバーを止め、終わるまで待つ (メモリの解放に数秒かかる。待たずにビルドすると exe を書き換えられない): stop.sh <記録の名前>
cd "$(dirname "$0")/../.."; p=$(cat results/api/$1.pid) || exit 1; kill $p 2>/dev/null; for i in $(seq 30); do kill -0 $p 2>/dev/null || { sleep 1; exit 0; }; sleep 1; done; echo "still running: $p"; exit 1
