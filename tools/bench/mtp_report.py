"""qwen4.exe --mtp-bench の結果を、文章ごと・先読み数ごとの中央値にまとめる。出力文のひらがな比率も出す。
使い方: python -I -X utf8 tools/bench/mtp_report.py <model.gguf> <標準出力> <標準エラー>
他のプログラムが 1 コアを超えて使った回は除く"""

import re, statistics, struct, sys


def vocab(path):
    f = open(path, "rb")
    rd = lambda t: struct.unpack("<" + t, f.read(struct.calcsize("<" + t)))
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    s = lambda: f.read(rd("Q")[0]).decode("utf8", "replace")
    f.read(4)
    _, _, nk = rd("IQQ")
    for _ in range(nk):
        k = s()
        (t,) = rd("I")
        if t == 8:
            s()
            continue
        if t != 9:
            f.read(size[t])
            continue
        et, n = rd("IQ")
        if et != 8:
            f.read(size[et] * n)
            continue
        v = [s() for _ in range(n)]
        if k == "tokenizer.ggml.tokens":
            return v


def byte_map():  # GPT-2 形式: 表示できないバイトを別の文字に置き換えて保存している
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    m = {chr(b): b for b in keep}
    n = 0
    for b in range(256):
        if b not in keep:
            m[chr(256 + n)] = b
            n += 1
    return m


V, B = vocab(sys.argv[1]), byte_map()
text = lambda ids: b"".join(
    bytes(B[c] for c in V[i]) if all(c in B for c in V[i]) else V[i].encode() for i in ids
).decode("utf8", "replace")
other = [float(m) for m in re.findall(r"METER d\d.*?other\s+([\d.]+)", open(sys.argv[3], encoding="utf8").read())]
rows = re.findall(
    r"^(\S+) draft (\d): ([\d.]+) tok/s, (\d+) tokens, (.*?), accepted ([\d.]+) per round, hit([^[\n]*)(?: \[.*\])?$",
    open(sys.argv[2], encoding="utf8").read(),
    re.M,
)
assert len(rows) == len(other), (len(rows), len(other))
d, bad, diff = {}, 0, 0
for r, o in zip(rows, other):
    diff += r[4] != "same output"
    if o > 1:
        bad += 1
        continue
    d.setdefault(r[0], {}).setdefault(int(r[1]), []).append((float(r[2]), float(r[5]), r[6].strip()))
print(f"{len(rows)} runs, {bad} dropped (other programs busy), {diff} with a different output")
for f, x in d.items():
    t = text([int(i) for i in open(f + ".out")])
    c = [ch for ch in t if not ch.isspace()]
    h = sum("ぁ" <= ch <= "ん" for ch in c) / len(c)
    base = statistics.median(v[0] for v in x[0]) if 0 in x else float("nan")
    print(f"\n{f}  hiragana {h:.0%}, {len(t)} chars: {t[:90]!r}")
    for k in sorted(x):
        s = [v[0] for v in x[k]]
        m = statistics.median(s)
        print(
            f"  draft {k}: {m:5.1f} tok/s ({m / base - 1:+4.0%})  runs {' '.join(f'{v:.1f}' for v in s)} | {(x[k][0][1] + 1) / m * 1e3:4.1f} ms/round | accepted {x[k][0][1]:.2f} | hit {x[k][0][2]}"
        )
