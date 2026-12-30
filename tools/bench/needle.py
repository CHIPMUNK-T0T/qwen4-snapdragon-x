import sys, glob

src = "".join(open(f, encoding="utf8", errors="replace").read() for f in sorted(glob.glob(sys.argv[1] + "/*.cpp")))
N = int(sys.argv[3])
src = src[:N]
facts = [
    (0.03, "秘密の合言葉その1は「青い灯台」です。"),
    (0.27, "秘密の合言葉その2は「七匹の狐」です。"),
    (0.5, "秘密の合言葉その3は「銀の歯車」です。"),
    (0.73, "秘密の合言葉その4は「雨の図書館」です。"),
    (0.96, "秘密の合言葉その5は「砂の時計」です。"),
]
out = ""
last = 0
for p, f in facts:
    i = src.index("\n", int(p * len(src)))
    out += src[last:i] + "\n// " + f + "\n"
    last = i
out += src[last:]
open(sys.argv[2], "w", encoding="utf8").write(
    "次の長いコードの中に、秘密の合言葉が5つ書かれています。\n\n"
    + out
    + "\n\n上のコードの中に書かれていた秘密の合言葉その1からその5までを、番号順にすべて答えてください。"
)
