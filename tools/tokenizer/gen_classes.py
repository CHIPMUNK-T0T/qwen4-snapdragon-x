"""src/unicode_class.hpp を作る。使い方: uv run --no-project --with tiktoken python tools/tokenizer/gen_classes.py src/unicode_class.hpp"""

import tiktoken, sys

ranks = {bytes([i]): i for i in range(256)}
N = 0x110000
cps = [c for c in range(N) if not 0xD800 <= c < 0xE000]
s = "".join(map(chr, cps))


def cls(p):
    e = tiktoken.Encoding("x", pat_str=p, mergeable_ranks=ranks, special_tokens={})
    return set(bytes(e.encode_ordinary(s)).decode("utf8"))


L, M, Nn, W = cls(r"\p{L}"), cls(r"\p{M}"), cls(r"\p{N}"), cls(r"\s")
print(len(L), len(M), len(Nn), len(W), tiktoken.__version__, file=sys.stderr)
assert not (L & M or L & Nn or M & Nn or W & (L | M | Nn))
runs = []
prev = -1
for c in range(N):
    ch = chr(c) if not 0xD800 <= c < 0xE000 else None
    k = 0 if ch is None else 1 if ch in L else 2 if ch in M else 3 if ch in Nn else 4 if ch in W else 0
    if k != prev:
        runs.append(c << 3 | k)
        prev = k
out = [
    "// 文字の分類 (0: その他, 1: \\p{L}, 2: \\p{M}, 3: \\p{N}, 4: \\s)。公式のトークナイザーが使う tiktoken の正規表現エンジンから tools/tokenizer/gen_classes.py で作った。手で直さないこと",
    "// 値は 開始番号 << 3 | 分類。次の値の開始番号の手前まで同じ分類が続く",
    "#pragma once",
    "#include <cstdint>",
    f"inline constexpr uint32_t UNICODE_RUNS[{len(runs)}] = {{",
]
for i in range(0, len(runs), 16):
    out.append("    " + ", ".join(hex(x) for x in runs[i : i + 16]) + ",")
out.append("};")
open(sys.argv[1], "w", encoding="utf8", newline="\n").write("\n".join(out) + "\n")
print(len(runs), "runs", file=sys.stderr)
