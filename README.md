# Qwen4-35B-A3B を Snapdragon X Elite で動かす推論エンジン

Surface Laptop 7(Snapdragon X Elite X1E80100、メモリ 64GB、Windows 11 ARM64)専用に書いた、`Qwen4-35B-A3B` の推論エンジンと OpenAI 互換サーバーです。他のモデルや PC に合わせる作りにはしていません。

- 長い入力は NPU(Hexagon)で読み、生成は CPU 8 スレッドで行います。重みも KV キャッシュも NPU と CPU で共有し、二重に持ちません。NPU の計算部品(HVX / HMX)も自作で、llama.cpp や ggml は使っていません。
- 先読み(MTP)を使います。出力は、先読みなしの greedy と完全に同じです。
- KV キャッシュは 16 / 8 / 4 bit から選べます(既定は 8)。
- サーバーは会話を 4 本まで、1 本 256K トークンまで保持します。画像の入力、ツール呼び出し、構造化出力(JSON Schema)に対応しています。

## 速さ

AC 電源、KV 8 bit での実測です。生成は先読み 2 個(4 本同時のときは 1 個)です。

| 場面 | 速さ |
|---|---|
| 生成(短い会話) | 日本語 32〜44、英語 47〜49、コード 57〜61 tok/s |
| 4 本同時の生成 | 合計 約 80 tok/s |
| NPU の読み込み | 2K で約 485、12.5 万の位置で約 300、25 万で約 260 tok/s(長いほうは、短い会話を同時に生成しながらの値) |

測り方と条件、llama.cpp との比較は、生成が [docs/engine.md](docs/engine.md)、NPU の読み込みと電力が [docs/npu.md](docs/npu.md)、4 本同時が [docs/api.md](docs/api.md) にあります。

## 必要なもの

- Visual Studio の C++ ツールと Windows SDK、LLVM 23、CMake 3.28 以上、Ninja、Git Bash(手順の `bash` はこれです)
- `uv`(試験と、モデルを作る道具の Python)。長い会話の試験(`check.sh deep`)には Go も使います
- モデル(どれも Apache-2.0)。`models/` に次の名前で置きます。

| 置き場所 | 入手先 |
|---|---|
| `qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf` | 配布していません。[docs/baseline.md](docs/baseline.md) の「mixA3 の作り方」で作ります |
| `qwen4-ggml-org/`(Q4_K_M、3 ファイル) | `ggml-org/Qwen4-35B-A3B-GGUF` |
| `qwen4-mtp/mtp-Qwen4-35B-A3B-Q4_0.gguf` | 同上 |
| `qwen4-mmproj/mmproj-Qwen4-35B-A3B-Q8_0.gguf`(画像を使うとき) | 同上 |

- NPU を使うとき: Hexagon SDK 6.7.0.0 を `third_party/hexagon-sdk/` に展開します(入手先は [docs/npu.md](docs/npu.md))。エンジンのビルドにも、この SDK のヘッダーが要ります。NPU 側のカーネルは自作なので、自分の鍵で署名し、Secure Boot を切ってテスト署名モードにする必要があります。手順と注意は [docs/npu.md](docs/npu.md) の「自作カーネル」の「実機で動かす条件」にあります。使えないときは CPU だけで動きます。

`mixA3` は、毎回読む重みの量子化だけを変えたモデルです。選んだ理由は [docs/baseline.md](docs/baseline.md) の「量子化配分の比較」にあります。

## ビルドと使い方

```bash
# 初回だけ。NPU のプログラムと、エンジンが使う呼び出し口を作る (Hexagon SDK が要る)
bash tools/htp/device.sh build

cmake --preset release && cmake --build --preset release

# 質問を 1 つ
build/release/qwen4.exe models/qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf -p "質問"
# 会話
build/release/qwen4.exe models/qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf --chat 1
# サーバー (http://127.0.0.1:8080/v1)
build/release/qwen4.exe models/qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf --serve 8080
```

サーバーは 127.0.0.1 だけで待ち受けます。認証はありません。モデルを載せると、メモリを 18〜22GB 使います。

## 試験

`bash tools/check.sh` で種類の一覧が出ます。`unit` は重みを載せずに動きますが、語彙を読むので、`qwen4-ggml-org/` の 1 つ目のファイル(11MB)が要ります。`same` と `speed` は、比べる前の版のフォルダーを自分で用意します。照合の手順と合否の決め方は [docs/testing.md](docs/testing.md) にあります。

## 文書

- [docs/engine.md](docs/engine.md): 計算、KV、先読み、トークナイザー
- [docs/npu.md](docs/npu.md): NPU での読み込みと、CPU への受け渡し
- [docs/api.md](docs/api.md): サーバー
- [docs/baseline.md](docs/baseline.md): llama.cpp の値と、量子化の比較
- [docs/testing.md](docs/testing.md): 照合の手順と合否の決め方
- [docs/history.md](docs/history.md): 試してやめたことと、確かめていないこと

## ライセンス

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) です。

`third_party/` のヘッダーは [llama.cpp](https://github.com/ggml-org/llama.cpp) のもので、比較用の道具(`tools/ref/`)だけが使います。こちらは MIT ライセンスです(各フォルダーの `LICENSE`)。
