# Qwen4-35B-A3B を Snapdragon X Elite で動かす推論エンジン

Surface Laptop 7(Snapdragon X Elite X1E80100、メモリ 64GB、Windows 11 ARM64)専用に書いた、`Qwen4-35B-A3B` の推論エンジンと OpenAI 互換サーバーです。他のモデルや PC に合わせる作りにはしていません。

> **English**: A from-scratch inference engine and OpenAI-compatible server for `Qwen4-35B-A3B` on Snapdragon X Elite (Windows on Arm). Long prompts are read on the Hexagon NPU with hand-written HVX / HMX kernels, and tokens are generated on the CPU, sharing the same weights and KV cache in memory. The engine does not use llama.cpp or ggml. The documentation is in Japanese.

```mermaid
flowchart LR
    A["OpenAI 互換<br>API<br>会話 4 本"] --> B{"振り分け"}
    B -->|"長い文章"| N["NPU<br>HVX / HMX<br>読み込み"]
    B -->|"短い文章<br>画像"| C["CPU<br>読み込み"]
    N --> G["CPU<br>8 スレッド<br>先読み (MTP)<br>生成"]
    C --> G
    M[("共有メモリ<br>重み<br>KV キャッシュ")] <--> N
    M <--> C
    M <--> G
```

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

同じ PC での llama.cpp(b13689、CPU)との比較です。

| 場面 | このエンジン | llama.cpp |
|---|---|---|
| 8,647 トークンの入力の、最初の文字まで(短い会話を続けながら) | 24.9 秒 | 73〜80 秒 |
| その間に終わった短い会話 | 10 件 | 0 件 |
| 長い入力 4 本を同時に(合計 36,388 トークン) | 101 秒、2.1 kJ | 346 秒、15.6 kJ |
| 生成(日本語 / 英語 / コード) | 43〜44 / 48〜49 / 60〜61 tok/s | 26 / 27 / 34 tok/s |
| 生成 1 トークンの電力量(同上) | 1.12〜1.21 / 0.99〜1.29 / 0.78〜1.04&nbsp;J | 1.81 / 1.84 / 1.52&nbsp;J |

電力量は PC 全体の値です。このエンジンは各 2 回、llama.cpp は 1 行目と 2 行目が 2 回、ほかは 1 回の測定です。生成の llama.cpp は、先読みの有無で良いほうの値です。

25 万トークンの入力は 13.8 分で読みます。NPU の計算に GenieX の llama.cpp を使っていた前の版では 54〜56 分でした。

測り方と条件は、生成が [docs/engine.md](docs/engine.md)、NPU の読み込みと電力が [docs/npu.md](docs/npu.md)、4 本同時が [docs/api.md](docs/api.md) にあります。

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
# 初回だけ。NPU のプログラムと、エンジンが使う呼び出し口を作る
# Hexagon SDK を使う。CPU だけで使うときも要る
bash tools/htp/device.sh build
# NPU を使うときだけ。先に docs/npu.md の「実機で動かす条件」を読む
bash tools/htp/sign.sh

cmake --preset release && cmake --build --preset release

# 質問を 1 つ
build/release/qwen4.exe models/qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf -p "質問"
# 会話
build/release/qwen4.exe models/qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf --chat 1
# サーバー (http://127.0.0.1:8080/v1)
build/release/qwen4.exe models/qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf --serve 8080
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": true
  }'
```

NPU を使わないときは `--npu off` を付けます。署名も、テスト署名モードも要りません。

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
