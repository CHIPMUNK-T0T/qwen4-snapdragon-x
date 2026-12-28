#!/bin/bash
# 自作の NPU プログラムのカタログ (libq4npu.cat) を作り、この PC だけの鍵で署名する。ファイルを作るだけで、PC の設定は変えない
# 証明書を信頼させるのは tools/htp/trust.ps1 (利用者が実行する。管理者の確認画面が出る)。プログラムを作り直すたびに、これも流し直す
#   sign.sh [libq4npu_skel.so のあるフォルダー] [鍵のフォルダー]
cd "$(dirname "$0")/../.." || exit 1
O=${1:-build/htp/device}; K=${2:-build/htp/key}; W=$(ls -d "/c/Program Files (x86)/Windows Kits/10/bin/"10.*/arm64 | sort -V | tail -1); mkdir -p $K; K=$(cd $K && pwd)
[ -f $O/libq4npu_skel.so ] || { echo "no $O/libq4npu_skel.so"; exit 1; }
if [ ! -f $K/q4npu.pfx ]; then   # 用途はコードの署名だけ、期限は1年
  MSYS_NO_PATHCONV=1 openssl req -x509 -newkey rsa:3072 -nodes -days 365 -subj "/CN=q4npu local test" -addext "basicConstraints=critical,CA:FALSE" -addext "keyUsage=critical,digitalSignature" \
    -addext "extendedKeyUsage=critical,codeSigning" -keyout "$(cygpath -m $K)/key.pem" -out "$(cygpath -m $K)/cert.pem" 2>/dev/null &&
  openssl pkcs12 -export -passout pass: -inkey $K/key.pem -in $K/cert.pem -out $K/q4npu.pfx && openssl x509 -in $K/cert.pem -outform der -out $K/q4npu.cer && rm $K/key.pem $K/cert.pem || exit 1
fi
cd $O && printf '%s\r\n' '[CatalogHeader]' 'Name=libq4npu.cat' 'CatalogVersion=2' 'HashAlgorithms=SHA256' 'CATATTR1=0x10010001:OSAttr:2:10.0' '[CatalogFiles]' \
  '<HASH>libq4npu_skel.so=libq4npu_skel.so' '<HASH>libq4npu_skel.soATTR1=0x10010001:File:libq4npu_skel.so' > q4npu.cdf && "$W/makecat.exe" q4npu.cdf | tr -d '\r' | grep -v "^$" &&
MSYS_NO_PATHCONV=1 "$W/signtool.exe" sign /fd sha256 /f "$(cygpath -w $K/q4npu.pfx)" libq4npu.cat | tr -d '\r' | grep -v "^$"
exit ${PIPESTATUS[0]}
