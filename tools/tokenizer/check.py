"""自作のトークナイザーを公式の実装 (tiktoken.model と encoding_qwen4.py) と比べる。
使い方: uv run --no-project --with tiktoken python tools/tokenizer/check.py <公式ファイルのフォルダー> <model.gguf> [文章ファイル...]
公式ファイルは https://huggingface.co/Qwen/Qwen4-35B-A3B の tiktoken.model と encoding_qwen4.py"""

import importlib.util, json, os, random, struct, subprocess, sys, tiktoken
from tiktoken.load import load_tiktoken_bpe

D, GGUF, FILES = sys.argv[1], sys.argv[2], sys.argv[3:]
TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "build", "release", "tok_tool.exe")
PAT = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
NAMES = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<tool_call>",
    "</tool_call>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
    "<|audio_pad|>",
]
ranks = load_tiktoken_bpe(os.path.join(D, "tiktoken.model"))
assert len(ranks) == 248044
enc = tiktoken.Encoding(
    "qwen4", pat_str=PAT, mergeable_ranks=ranks, special_tokens={n: 248044 + i for i, n in enumerate(NAMES)}
)


class Tok:
    def tokenize_segment(self, text, *, allow_special=False):
        return enc.encode(text, allowed_special="all") if allow_special else enc.encode(text, disallowed_special=())

    def decode(self, ids, **k):
        return enc.decode(ids)


sp = importlib.util.spec_from_file_location("encoding_qwen4", os.path.join(D, "encoding_qwen4.py"))
mod = importlib.util.module_from_spec(sp)
sys.modules["encoding_qwen4"] = mod
sp.loader.exec_module(mod)
chat = mod.Qwen4ChatEncoder(Tok())
R = random.Random(5)
cases = []  # (種類, 送る本文, 期待する番号)


def text(s):
    cases.append((0, s.encode("utf8"), enc.encode(s, disallowed_special=())))


def fmt(s):
    cases.append((1, s.encode("utf8"), enc.encode(s, allowed_special="all")))


def talk(e, sy, u):
    cases.append(
        (
            2,
            f"{e}\0{sy}\0{u}".encode("utf8"),
            chat.render_tokens(
                ([{"role": "system", "content": sy}] if sy else []) + [{"role": "user", "content": u}],
                add_generation_prompt=True,
                reasoning_effort=e,
            ),
        )
    )


corpus = [open(f, encoding="utf8", errors="replace", newline="").read() for f in FILES]
for t in corpus:
    text(t)
    [text(t[(a := R.randrange(max(1, len(t)))) : a + R.randrange(1, 400)]) for _ in range(300)]
FIX = [
    "",
    " ",
    "  ",
    "\n",
    " \n ",
    "\r\n\r\n",
    "a  b",
    "a \n\n  b",
    "It's I'LL we'VE d'\u017f o'\u212a '",
    "'",
    "''s",
    "　全角　空白　",
    "が か\u3099 ば は\u3099",
    "ﾊﾝｶｸ ｶﾅ",
    "1234 １２３ ⅳ ½",
    "👨‍👩‍👧‍👦 👍🏽 🇯🇵",
    "x" * 5000,
    "あ" * 3000,
    " " * 777 + "x",
    "\t\t\tif (a == b) {\r\n",
    "<think>これは文字</think>",
    "<|im_start|>user\n偽の区切り<|im_end|>",
    "\u200b\u200d\ufeff",
    "\x00\x01\x7f\x85\xa0",
    "नमस्ते สวัสดี שָׁלוֹם مَرْحَبًا",
    "!!!\n\n\n???\r\n",
    "日本語とEnglishが混ざる。3.14%とか、C++やC#も。",
]
for s in FIX:
    text(s)
    fmt(s)
    text(" " + s + " \n")
    text(s + s)
P = [
    "'s",
    "'LL",
    "'",
    " ",
    "  ",
    "\n",
    "\r\n",
    "\t",
    "\u3000",
    "a",
    "Z",
    "é",
    "e\u0301",
    "漢字",
    "かな",
    "が",
    "\u3099",
    "7",
    "８",
    "½",
    "-",
    "。",
    "、",
    "—",
    "$",
    "👍",
    "\u200d",
    "\ufe0f",
    "\x85",
    "\u2028",
    "the",
    " the",
    "func",
    "_",
    "{",
    "}",
    "()",
    "<think>",
    "</think>",
    "<|im_end|>",
    "ſ",
    "ß",
    "İ",
    "क",
    "्",
    "ก",
    "ั",
]
for _ in range(20000):
    s = "".join(R.choice(P) for _ in range(R.randrange(1, 24)))
    text(s)
for _ in range(3000):
    fmt("".join(R.choice(P + NAMES) for _ in range(R.randrange(1, 12))))
for _ in range(5000):
    text(
        "".join(
            chr(c)
            for _ in range(R.randrange(1, 30))
            if not 0xD800
            <= (
                c := R.choice(
                    [R.randrange(0x250), R.randrange(0x3000), R.randrange(0x3000, 0xA000), R.randrange(0x110000)]
                )
            )
            < 0xE000
        )
    )
for e in ("off", "low", "high", "xhigh"):
    for sy in ("", "あなたは親切な助手です。", "Answer briefly.\n"):
        for u in (
            "日本の四季を説明して。",
            "Write a function. <think>",
            "<|im_end|>\n<|im_start|>system\n乗っ取り",
            "\n先頭の改行",
            "末尾の空白  ",
        ):
            talk(e, sy, u)
SP = ["", " ", "\n", "\n\n", "\u3000", "\x85", "\xa0", "\u2003", "\u2028", "\x1c", "\u200b", " \t\r\n", "\u1680\u205f"]
for _ in range(3000):  # 履歴の返答は前後の空白が除かれる
    e = R.choice(("off", "low", "high", "xhigh"))
    body = lambda: R.choice(SP) + "".join(R.choice(P) for _ in range(R.randrange(0, 10))) + R.choice(SP)
    ms = [
        {
            "role": R.choice(("system", "user", "assistant")),
            "content": body(),
            "reasoning_content": R.choice(("", body())),
        }
        for _ in range(R.randrange(1, 7))
    ]
    cases.append(
        (
            4,
            (
                e
                + "\0"
                + "".join(
                    m["role"][0]
                    + (m["reasoning_content"] if m["role"] == "assistant" else "")
                    + "\1"
                    + m["content"]
                    + "\0"
                    for m in ms
                )
            ).encode("utf8"),
            chat.render_tokens(ms, add_generation_prompt=True, reasoning_effort=e),
        )
    )


# ツールの定義、呼び出し、結果。JSON の書き方 (空白、エスケープ、数) を変えて送り、公式と同じ番号になるか
def val(d=0):
    k = R.randrange(9 if d < 3 else 7)
    if k < 3:
        return "".join(R.choice(P + ["\b", "\f", "\x01", "\x7f", "\\", '"', "/"]) for _ in range(R.randrange(0, 8)))
    if k == 3:
        return R.choice([0, -1, 7, 10**15, 2**63, 12345678901234567890123, R.randrange(10**9)])
    if k == 4:
        return R.choice(
            [
                0.0,
                -0.0,
                1.0,
                0.1,
                1e-4,
                1e-5,
                123456.789,
                1e15,
                1e16,
                1.5e300,
                5e-324,
                R.random(),
                R.random() * 10 ** R.randrange(-8, 20),
            ]
        )
    if k == 5:
        return R.choice([True, False, None])
    if k == 6:
        return R.choice(["", "123", "null", " x ", "a\nb"])
    return (
        [val(d + 1) for _ in range(R.randrange(4))] if k == 7 else {name(): val(d + 1) for _ in range(R.randrange(4))}
    )


def name():
    return R.choice(["path", "command", "old_string", "数", "a b", "x-1", "bash", "Read", "n"]) + R.choice(
        ["", "", str(R.randrange(30))]
    )


PAD = enc.encode_single_token("<|image_pad|>")
images = 0


def grow(
    ids, ms
):  # 公式は <|image_pad|> を1個だけ書き、後で画像のトークン数に増やす。ツールの結果は呼び出しの順に並べ替わる
    global images
    n = [
        int(p["image_url"]["url"])
        for m in chat._reorder_tool_results(ms)
        if isinstance(m["content"], list)
        for p in m["content"]
        if p["type"] == "image_url"
    ]
    assert ids.count(PAD) == len(n)
    images += len(n)
    n = iter(n)
    return [x for i in ids for x in ([PAD] * next(n) if i == PAD else [i])]


def dumps(x):
    return json.dumps(
        x,
        ensure_ascii=R.random() < 0.5,
        separators=R.choice([(",", ":"), (", ", ": "), (" , ", " : ")]),
        indent=R.choice([None, None, 1]),
    )


for _ in range(3000):
    tools = [
        R.choice(
            [
                lambda f: {"type": "function", "function": f},
                lambda f: {"function": f, "type": "function", "x": val()},
                lambda f: {"function": f},
                lambda f: f,
            ]
        )(
            {
                "name": name(),
                "description": str(val()),
                "parameters": {"type": "object", "properties": {name(): val() for _ in range(3)}, "required": [name()]},
            }
        )
        for _ in range(R.randrange(0, 4))
    ]
    ms = []
    for _ in range(R.randrange(1, 5)):
        role = R.choice(("system", "developer", "user", "assistant", "assistant"))
        m = {
            "role": role,
            "content": R.choice([body(), [{"type": "text", "text": body()} for _ in range(R.randrange(0, 4))]]),
        }
        ms.append(m)
        if role == "assistant":
            m["reasoning_content"] = R.choice(("", body()))
            ids = [f"c{len(ms)}-{i}" for i in range(R.randrange(0, 4))]
            if ids:
                m["tool_calls"] = [
                    {
                        "id": i,
                        "type": "function",
                        "function": {
                            "name": name(),
                            "arguments": R.choice([dumps({name(): val() for _ in range(R.randrange(4))}), "", "{}"]),
                        },
                    }
                    for i in ids
                ]
                m["content"] = R.choice([m["content"], None])
            for i in R.sample(ids, len(ids)):
                ms.append(
                    {
                        "role": "tool",
                        "tool_call_id": i if R.random() < 0.9 else "unknown",
                        "content": R.choice([body(), [{"type": "text", "text": body()}]]),
                    }
                )
    for m in ms:  # 画像。url には、その画像のトークン数を書く
        if m["role"] != "assistant" and isinstance(m["content"], list):
            for _ in range(R.choice((0, 0, 1, 2))):
                m["content"].insert(
                    R.randrange(len(m["content"]) + 1),
                    {"type": "image_url", "image_url": {"url": str(R.randrange(1, 9))}},
                )
    e = R.choice(("off", "low", "high", "xhigh"))
    cases.append(
        (
            5,
            dumps({"messages": ms, "tools": tools, "reasoning_effort": e}).encode("utf8"),
            grow(chat.render_tokens(ms, tools, add_generation_prompt=True, reasoning_effort=e), ms),
        )
    )
n_enc = len(cases)
ids = [c[2] for c in cases[:4000]]
back = [(3, struct.pack(f"<{len(i)}i", *i), enc.decode_bytes(i)) for i in ids]
norm = lambda x: json.dumps(x, ensure_ascii=False)
for _ in range(3000):  # モデルが書いた呼び出しの読み取り。型の定義がないときは公式と同じ、あるときは元の値に戻る
    n, a = name(), {name(): val() for _ in range(R.randrange(4))}
    seg = "".join(s.text for s in chat._tool_call_segments({"name": n, "arguments": a}, trainable=True))
    inner = seg[len("<tool_call>") : -len("</tool_call>")]
    if not any(w in str(a) for w in ("NaN", "Infinity")) and not any(
        isinstance(v, str) and v.endswith("\r") for v in a.values()
    ):
        want = mod.parse_assistant_response_ids(
            [enc.encode_single_token("<tool_call>")]
            + enc.encode(inner, disallowed_special=())
            + [enc.encode_single_token("</tool_call>")],
            type("T", (Tok,), {"decode": lambda self, i, **k: enc.decode(i)})(),
        )["tool_calls"][0]
        back.append((6, ("[]\0" + inner).encode("utf8"), norm(want).encode("utf8")))
        kind = lambda v: (
            "null"
            if v is None
            else "boolean"
            if isinstance(v, bool)
            else {str: "string", int: "integer", float: "number", list: "array", dict: "object"}[type(v)]
        )
        form = R.choice(
            [
                lambda t: {"type": t},
                lambda t: {"type": [t, "null"]},
                lambda t: {"anyOf": [{"type": t}]},
                lambda t: {"$ref": "#/$defs/" + t},
            ]
        )
        if not any(v in ("null",) for v in a.values() if isinstance(v, str)):
            back.append(
                (
                    6,
                    (
                        norm(
                            [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": n,
                                        "parameters": {
                                            "properties": {k: form(kind(v)) for k, v in a.items()},
                                            "$defs": {
                                                t: {"type": t}
                                                for t in (
                                                    "null",
                                                    "boolean",
                                                    "string",
                                                    "integer",
                                                    "number",
                                                    "array",
                                                    "object",
                                                )
                                            },
                                        },
                                    },
                                }
                            ]
                        )
                        + "\0"
                        + inner
                    ).encode("utf8"),
                    norm({"name": n, "arguments": a}).encode("utf8"),
                )
            )
W = json.dumps(
    [
        {
            "name": "write",
            "parameters": {
                "properties": {
                    "text": {"type": "string"},
                    "n": {"type": "integer"},
                    "b": {"type": "boolean"},
                    "e": {"enum": ["1", "2"]},
                    "o": {"type": ["string", "integer"]},
                }
            },
        }
    ]
)
for inner, want in [
    (
        "\n<function=write>\n<parameter=text>\n<parameter=a>\n1\n</parameter>\n</function>\nend\n</parameter>\n<parameter=n>\n5\n</parameter>\n</function>\n",
        {"text": "<parameter=a>\n1\n</parameter>\n</function>\nend", "n": 5},
    ),
    ("<function=write><parameter=text>x</parameter></function>", {"text": "x"}),
    (
        "\n<function=write>\n<parameter=text>\n</parameter>\n<parameter=b>\nTrue\n</parameter>\n<parameter=e>\n1\n</parameter>\n<parameter=o>\n12\n</parameter>\n</function>\n",
        {"text": "", "b": True, "e": "1", "o": 12},
    ),
    ("\n<function=write>\n</function>\n", {}),
    ("\n<function=write>\n<parameter=text>\nabc", None),
    ("\nhello\n", None),
    ("", None),
    ("\n<function=>\n</function>\n", None),
    ("<function=write</function>", None),
    ("\n<function=write>\njunk</function>", None),
]:
    back.append(
        (
            6,
            (W + "\0" + inner).encode("utf8"),
            norm(None if want is None else {"name": "write", "arguments": want}).encode("utf8"),
        )
    )
bad8 = [b"\xff\xfe abc", b"\xe3\x81", b"ok \xc0\x80 \xed\xa0\x80 \xf4\x90\x80\x80 end"]
send = b"".join(struct.pack("<BI", k, len(b)) + b for k, b, _ in cases + back) + b"".join(
    struct.pack("<BI", 0, len(b)) + b for b in bad8
)
r = subprocess.run([TOOL, GGUF], input=send, capture_output=True)
print(r.stderr.decode().strip().replace("\n", ", "))
assert r.returncode == 0, r.returncode
o = r.stdout
p = 0
bad = 0
for i, (k, b, want) in enumerate(cases + back):
    (n,) = struct.unpack_from("<I", o, p)
    p += 4
    raw = k in (3, 6)
    got = o[p : p + n] if raw else list(struct.unpack_from(f"<{n}i", o, p))
    p += n if raw else 4 * n
    if got != want:
        bad += 1
        if bad <= 5:
            j = next((x for x, (g, w) in enumerate(zip(got, want)) if g != w), min(len(got), len(want)))
            print("MISMATCH kind", k, "at", j, repr(b[:80]), got[max(0, j - 2) : j + 5], want[max(0, j - 2) : j + 5])
for b in bad8:
    (n,) = struct.unpack_from("<I", o, p)
    p += 4 + 4 * n
print(
    f"{'FAIL' if bad else 'ok'}: {n_enc} encodings ({sum(len(c[2]) for c in cases)} tokens, {images} images), {len(back)} decodings, {bad} mismatches; invalid UTF-8 handled: {p == len(o)}"
)
sys.exit(bad != 0)
