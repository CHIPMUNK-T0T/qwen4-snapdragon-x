"""MTP の測定に使う会話形式の入力 (思考オフ) を作り、トークン番号の列にする。使い方: python -I -X utf8 tools/bench/make_prompts.py"""

import os, subprocess, re

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
O = os.path.join(R, "results", "mtp", "prompts")
os.makedirs(O, exist_ok=True)
P = {
    "ja1": "日本の四季の特徴を、それぞれの季節の行事や食べ物を交えて説明してください。",
    "ja2": "在宅勤務を始めたばかりの友人に、集中力を保つ工夫を手紙のような文体で伝えてください。",
    "ja3": "冷蔵庫が食べ物を冷やす仕組みを、中学生にも分かるように順を追って説明してください。",
    "ja4": "雨の日の小さな喫茶店を舞台に、店主と常連客の会話を中心にした短い物語を書いてください。",
    "en1": "Explain how vaccines train the immune system, for a curious high school student.",
    "en2": "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "code": "Write a Python class implementing an LRU cache with get and put in O(1), with type hints and a short usage example.",
    "math": "A train travels 120 km at 80 km/h, then 90 km at 60 km/h. What is its average speed for the whole trip? Show each step.",
}
for k, v in P.items():
    t = os.path.join(O, k + ".txt")
    open(t, "w", encoding="utf-8", newline="\n").write(
        f"<|im_start|>user\n{v}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    r = subprocess.run(
        [
            os.path.join(R, "third_party", "llama.cpp-b13689-win-cpu-arm64", "llama-tokenize.exe"),
            "-m",
            os.path.join(R, "models", "qwen4-mixA3", "Qwen4-35B-A3B-mixA3.gguf"),
            "-f",
            t,
            "--ids",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    ids = re.findall(r"\d+", r.stdout[r.stdout.rindex("[") :])
    assert ids[0] == "248045" and ids[-1] == "248069", ids
    open(os.path.join(O, k + ".tok"), "w").write("\n".join(ids) + "\n")
    print(k, len(ids))
