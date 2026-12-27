# 照合の手順と合否の決め方

普段の試験は `tools/check.sh`。ここには、その中身、llama.cpp との層ごとの照合、合否の考え方をまとめる。

`PY` は uv の python.exe(`uv python list --only-installed`)。シェルは Git Bash。

- 調査に使う: `build/release/qwen4.exe <model.gguf> <トークンID列.txt> -n 32`。トークン ID は `llama-tokenize.exe --ids` で作る。
- 整形: `"C:/Program Files/LLVM/bin/clang-format.exe" -i <ファイル>`(設定は `.clang-format`。`unicode_class.hpp` は除く)。整形だけの変更は、前後のコンパイル結果が同じことで確かめる。
- トークナイザーの照合: `uv run --no-project --with tiktoken python -X utf8 tools/tokenizer/check.py <公式ファイルのフォルダー> <model.gguf> [文章...]`(数十秒)。公式の `tiktoken.model` と `encoding_qwen4.py` を基準にする。画像を含む会話も比べる。
- まとめ計算の確認: `build/release/qwen4.exe <model> results/engine/p300.tok --check 1`(`step` と logits・状態がビット単位で一致するか。わざと外した先読みを `verify` して戻す試験も含む)。prefill や mtp を変えたら必ず行う。`--mtp 2` を付けた版も行う(出力層の行の並びが変わるため)。選別が働く長さは `results/engine/long.tok`(約 2 分以上。裏で動かす)。
- 深い位置の生成の速さ: `QWEN4_PROF=1 build/release/qwen4.exe <model> results/engine/long.tok --deep 2048,2048,245760 --mtp 2`(1 つの深さで約 15 秒)。起動直後の 1 回目は生成が遅く出ることがあるので、最初の深さは 2 回書く。2 つの版を比べるときは、出力のハッシュが同じことも見る。
- 計算部品のテスト: `build/release/kernel_test.exe`(数秒)。
- 層ごとの照合: `bash tools/ref/build.sh` で llama.cpp 側の書き出しツールを作り、`build/ref/dump_ref.exe` と `qwen4.exe --dump` の出力を `uv run --no-project --with numpy python tools/ref/compare.py <基準> <対象>...` で比べる。計算を変えたら必ず行う。
- 合否は llama.cpp 同士のずれと比べて決める。53 トークンの文章では、同じ llama.cpp でも計算方法の違いで KLD 0.021〜0.027 ずれ、自作エンジンは 0.024〜0.035。
- 2,400 トークンの文章の末尾 64 トークン(QSA の選別が働く長さ)では、llama.cpp 同士が 0.0270、自作エンジンが 0.0272。選別に使う点数(`indexer_score`)も、53 トークンの文章で全 QSA 層が llama.cpp 同士と同程度の差。
- 速度は、同じ実行ファイルでも測る時間帯で 5〜7% 変わることがある。小さな差は、2 つの版を交互に 2 巡以上測って比べる(ビルドの失敗で同じ実行ファイルを比べていないかも確かめる)。
- KLD は偶然でも大きく動く。入力に 100 万分の 1 の揺らぎを加えただけで、同じ版の 512 トークン平均が 0.035〜0.042 の間で変わった(2,400 トークンの文章の末尾 64 では、現行版 0.036、初版 0.027)。0.01 程度の差で良し悪しを決めず、揺らぎを変えた数回の平均で比べる。
- 生成文が自然でも正しいとは限らない。N-gram 表の復号を間違えた版(KLD 2.8)でも、もっともらしい文章が出た。
