# llama.cpp の基準値と量子化の比較

自作エンジンが超えるべき値と、使うモデル(mixA3)を選んだ根拠。

## llama.cpp の基準値

自作エンジンはこの値を超える必要がある。生ログは `results/stage0/`。

- decode: MTP なしで約 21 tok/s(6 コアでも 8 コアでも同じ)。MTP 先読み 1 / 2 / 3 / 4 個で 22.9 / 21.4 / 27.8 / 23.8 tok/s(8 コア)。いずれも 64 トークン生成 × 3 プロンプト、greedy。
- 1 トークンの読み出しは約 3.4GB なので、MTP なしの実効帯域は約 70 GB/s。実測帯域 111 GB/s の約 6 割。
- KV キャッシュを f16 から変えたときの差(8K 文脈の後半約 4K トークン): q8_0 は平均 KLD 0.013・第1候補一致 96.5%、q4_1 は 0.020・95.8%、q4_0 は 0.022・95.4%。PPL はどれも誤差範囲。長文の記憶は未測定。

再測定の手順(`PY` は uv の python.exe):
- MTP の比較: `$PY -I tools/bench/spec_bench.py results/<名前>.jsonl t8n0 t8n3`(t=スレッド数、n=先読み数)
- KV の比較: `bash tools/bench/kv_quality.sh q8_0 q4_1`(1 形式で約 3 分)

測定の落とし穴:
- 既定の mmap では、初めて触る Expert のディスク読み込みが混ざる。`-lm none` で全量を読み込んでから測る。
- 生成開始から数秒で 95〜96℃ に達し、CPU の性能上限が 100% から 60% 前後まで下がる。
- 同じ PC で別の作業がよく動き、速度が半分以下になる。`spec_bench.py` は他プロセスが 1 コアを超えると CONTAMINATED と表示するので、その値は使わない。他のプロセスは止めない。
- リクエストごとの `speculative.n_max` は無視される。先読み数は起動時に指定する。

## 量子化配分の比較

元の Q4_K_M(dense 部分が Q8/BF16)から `tools/quant/make_mix.sh A|B` で再量子化したもの。Expert と N-gram 表は元と同じ。

- mixA: DeltaNet の主な重みと出力層を Q4_K、Hyper-Connections を Q8 に下げる。
- mixB: さらに QSA、共有 Expert、Hyper-Connections も Q4_K に下げる。

2026-12-25 の測定(llama.cpp b13689、AC・最適なパフォーマンス、8 スレッド、64 トークン × 3 プロンプト、元→A→B→B→A→元 の順):

| | 元 | mixA | mixB |
|---|---|---|---|
| 1 トークンの読み出し(計算値) | 3.27 GB | 2.35 GB | 1.98 GB |
| decode、MTP なし | 19.9 | 24.3 | 26.5 tok/s |
| decode、MTP 先読み 3 | 26.7 | 30.6 | 31.7 tok/s |
| 元に対する平均 KLD | 0 | 0.045 | 0.097 |
| 第1候補の一致率 | 100% | 93.3% | 89.6% |
| PPL の悪化 | - | 0.7% ± 0.6 | 2.1% ± 0.8 |

- 精度は 1 文章・約 4K トークンのみ(KV は f16)。回答の質や長文の記憶は未測定。
- 先読み 3 での A と B の差(約 3%)は、同じ構成を 2 回測ったときの差(約 8%)より小さい。
- mixA / mixB は MTP の有無で greedy の出力が途中から変わることがある(毎回同じ箇所。元のモデルでは一致)。原因は未確認。
- mixA を BF16 原本から作り直しても、精度はほぼ変わらない。平均 KLD は mixA 0.0451、A2(原本から)0.0446、A3(原本 + imatrix)0.0426 で、標準誤差は約 0.0017。型の構成は同じなので速度は測っていない。
- mixA、A2、mixB と中間ファイルは削除済みで、残っているのは A3。`splice_bf16.py` の土台には A3 を使える。
- 作り直しの手順: `fetch_dense_bf16.py`(必要な約 3.4GB だけ取得)→ `splice_bf16.py`(元の Q8 と全要素を照合してから差し替え)→ `make_mixA2.sh A2|A3`。いずれも `tools/quant/`。
- 再測定(先に `kv_quality.sh` で基準の `base.bin` を作る): `bash tools/bench/mix_quality.sh A B`(約 6 分)、`bash tools/bench/mix_speed.sh $PY`(約 10 分)。生ログは `results/quant/`。
