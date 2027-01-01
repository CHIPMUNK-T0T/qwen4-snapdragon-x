#!/usr/bin/env bash
# 量子化する。完成した重みだけを最終の名前に移すので、中断後も同じコマンドを再実行できる。
# 使い方: quantize.sh <元の GGUF> <出力> <配分のファイル> [llama-quantize の引数...]
set -eu
src=$1
out=$2
types=$3
shift 3
mkdir -p "$(dirname "$out")"
if [[ -e "$out" ]]; then
  echo "already exists: $out" >&2
  exit 1
fi

tmp=$(mktemp -d "$out.tmp.XXXXXXXX")
trap 'rm -f "$tmp/model.gguf" && rmdir "$tmp"' EXIT
third_party/llama.cpp-b13689-win-cpu-arm64/llama-quantize.exe \
  --allow-requantize --max-buffer-size 2048 "$@" --output-tensor-type q4_K \
  --token-embedding-type q8_0 --tensor-type-file "$types" \
  "$src" "$tmp/model.gguf" Q4_K_M 5
[[ -s "$tmp/model.gguf" ]] || { echo "no quantized data: $out" >&2; exit 1; }
# 別の実行が先に完了していた場合も上書きしない。
mv -nT "$tmp/model.gguf" "$out"
[[ ! -e "$tmp/model.gguf" ]] || { echo "already exists: $out" >&2; exit 1; }
