"""長い会話と、長時間の連続使用の試験: test_deep.py <ポート> <原文のフォルダー> [トークン数=250000] [短い会話の間隔 秒=45、0 なら会話なし] [記録の名前=deep]
原文 (*.go) に合言葉などを埋めて1回で読ませ、その間も短い会話を続ける。読み終えたら、同じ会話で続けて質問する。
空きメモリ、他のプログラムが使ったコア数、CPU の性能上限を5秒ごとに results/deep/<名前>.csv へ書く。25万トークンで約17分"""

import ctypes, glob, http.client, json, os, re, statistics, struct, subprocess, sys, threading, time
from ctypes import wintypes as W

port = int(sys.argv[1])
src = sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 250000
gap = float(sys.argv[4]) if len(sys.argv) > 4 else 45
name = sys.argv[5] if len(sys.argv) > 5 else "deep"
os.makedirs("results/deep", exist_ok=True)
bad = 0
T0 = time.time()
GB = 1 << 30


def check(what, ok, info=""):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", what, info, flush=True)


# ---- 原文 ----
def tokens(texts):
    r = subprocess.run(
        [
            os.path.abspath("build/release/tok_tool.exe"),
            "models/qwen4-ggml-org/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        ],
        input=b"".join(struct.pack("<BI", 0, len(b)) + b for b in (t.encode() for t in texts)),
        capture_output=True,
        check=True,
    ).stdout
    n = []
    p = 0
    while p < len(r):
        k = struct.unpack_from("<I", r, p)[0]
        n.append(k)
        p += 4 + 4 * k
    return n


files = [
    open(f, encoding="utf-8").read()
    for d in (
        "net/http",
        "go/types",
        "go/parser",
        "go/printer",
        "go/ast",
        "go/doc",
        "reflect",
        "encoding/json",
        "text/template",
    )
    for f in sorted(glob.glob(f"{src}/{d}/*.go"))
    if not f.endswith("_test.go")
]
size = tokens(files)
text = ""
left = N - 600
for f, n in zip(files, size):
    if n > left:
        text += f[: f.rindex("\n", 0, int(len(f) * left / n)) + 1] if left > 200 else ""
        left = 0
        break
    text += f
    left -= n
assert left < 1000, "the source is too short"
WORDS = ["青い灯台", "七匹の狐", "銀の歯車", "雨の図書館", "砂の時計", "赤い橋", "眠る鯨", "硝子の靴"]
facts = [
    (p, f"秘密の合言葉その{i + 1}は「{w}」です。")
    for i, (p, w) in enumerate(zip((0.02, 0.14, 0.28, 0.42, 0.56, 0.70, 0.84, 0.97), WORDS))
] + [(0.2, "倉庫Aの在庫は137箱です。"), (0.8, "倉庫Bの在庫は265箱です。")]
for p, f in sorted(facts, reverse=True):
    i = text.index("\n", int(p * len(text))) + 1
    text = text[:i] + "// " + f + "\n" + text[i:]
const = "DefaultMaxIdleConnsPerHost = 2"
has = text.count(const) == 1
text = text.replace(const, const[:-1] + "37")  # 知識で答えると間違える

# ---- 見張り ----
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
pdh = ctypes.WinDLL("pdh")


class Mem(ctypes.Structure):
    _fields_ = [("n", W.DWORD), ("load", W.DWORD)] + [
        (x, ctypes.c_uint64) for x in ("total", "free", "page", "commit", "v", "vf", "ext")
    ]


class Val(ctypes.Structure):
    _fields_ = [("s", W.DWORD), ("d", ctypes.c_double)]


k32.OpenProcess.restype = W.HANDLE
sec = lambda f: ((f.dwHighDateTime << 32) + f.dwLowDateTime) * 1e-7
pid = next(
    int(l.split()[-1])
    for l in subprocess.run(
        ["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, errors="replace"
    ).stdout.splitlines()
    if f"127.0.0.1:{port} " in l and "LISTEN" in l
)
proc = W.HANDLE(k32.OpenProcess(0x1000, False, pid))
q = W.HANDLE()
pdh.PdhOpenQueryW(None, 0, ctypes.byref(q))
cnt = []
for c in ("% Performance Limit", "% Processor Performance"):
    h = W.HANDLE()
    pdh.PdhAddEnglishCounterW(q, "\\Processor Information(_Total)\\" + c, 0, ctypes.byref(h))
    cnt.append(h)


def cpu():
    f = [W.FILETIME() for _ in range(7)]
    k32.GetSystemTimes(*map(ctypes.byref, f[:3]))
    k32.GetProcessTimes(proc, *map(ctypes.byref, f[3:]))
    return time.time(), sec(f[1]) + sec(f[2]) - sec(f[0]), sec(f[5]) + sec(f[6])


rows = []
read = [0]
over = False


def watch():
    a = cpu()
    pdh.PdhCollectQueryData(q)
    with open(f"results/deep/{name}.csv", "w") as o:
        print("t,read,free_gb,commit_gb,server_cores,other_cores,limit,perf", file=o)
        while not over:
            time.sleep(5)
            b = cpu()
            m = Mem()
            m.n = ctypes.sizeof(m)
            k32.GlobalMemoryStatusEx(ctypes.byref(m))
            pdh.PdhCollectQueryData(q)
            v = []
            for h in cnt:
                x = Val()
                pdh.PdhGetFormattedCounterValue(h, 0x200, None, ctypes.byref(x))
                v.append(x.d)
            d = b[0] - a[0]
            own = (b[2] - a[2]) / d
            rows.append((b[0] - T0, read[0], m.free / GB, m.commit / GB, own, (b[1] - a[1]) / d - own, *v))
            a = b
            print(",".join(f"{x:.2f}" for x in rows[-1]), file=o, flush=True)


threading.Thread(target=watch, daemon=True).start()


# ---- 会話 ----
def ask(ms, n, track=False):  # 逐次出力。本文、最初の文字までの秒、その後の tok/s、使った量
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    t = time.time()
    first = None
    s = ""
    use = err = None
    c.request(
        "POST",
        "/v1/chat/completions",
        json.dumps(dict(messages=ms, temperature=0, max_tokens=n, stream=True, stream_options={"include_usage": True})),
    )
    r = c.getresponse()
    if r.status != 200:
        return f"{r.status} " + r.read().decode(), 0, 0, None
    for l in r:
        l = l.decode().strip()
        if track and (m := re.match(r": read (\d+)", l)):
            read[0] = int(m[1])
            marks.append((time.time(), read[0]))
        if not l.startswith("data: {"):
            continue
        x = json.loads(l[6:])
        err = x.get("error") or err
        use = x.get("usage") or use
        for h in x.get("choices", []):
            if h["delta"].get("content"):
                first = first or time.time()
                s += h["delta"]["content"]
    e = time.time()
    first = first or e
    return (
        s if not err else str(err),
        first - t,
        (use["completion_tokens"] - 1) / max(e - first, 1e-3) if use else 0,
        use,
    )


CHAT = [
    "日本の四季の特徴を、季節ごとに1文ずつ説明してください。",
    "Write a Python function that merges two sorted lists, with a short docstring.",
    "Explain what a mutex is in three sentences.",
]
base = [ask([{"role": "user", "content": x}], 128) for x in CHAT]
print("alone:", ", ".join(f"{b[2]:.1f} tok/s" for b in base), flush=True)
talks = []
busy = gap > 0
mid = []
ended = []


def notes(a, b, word):
    return "".join(f"{i}日目は{i * 7 % 31}ページ読みました。" for i in range(a, b)) + f"新しい合言葉は「{word}」です。"


def chat():
    i = 0
    while busy:
        t = time.time()
        a = ask([{"role": "user", "content": CHAT[i % 3]}], 128)
        talks.append((t - T0, i % 3, a[1], a[2], a[0] == base[i % 3][0], read[0]))
        i += 1
        i == 4 and not mid and mid.append(
            ask([{"role": "user", "content": notes(1, 300, "白い帆船") + "新しい合言葉を答えてください。"}], 40)
            + (time.time(),)
        )
        time.sleep(max(0, gap - (time.time() - t)))
    ended.append(1)


marks = [(time.time(), 0)]
th = threading.Thread(target=chat)
ms = [
    {
        "role": "user",
        "content": "次の長いコードを読んでください。\n\n"
        + text
        + "\n\n上のコードのコメントに書かれていた、秘密の合言葉その1からその8までを、番号順にすべて答えてください。",
    }
]


def deep(q, n, want, what, keep=True):
    global ms
    if q:
        ms = ms + [{"role": "user", "content": q}]
    a = ask(ms, n)
    ok = all(w in a[0] for w in want)
    check(
        what,
        ok,
        f"{a[0][:160]!r} {a[3] and (a[3]['prompt_tokens'], a[3]['prompt_tokens_details']['cached_tokens'])} first {a[1]:.1f} s, {a[2]:.1f} tok/s",
    )
    if keep:
        ms = ms + [{"role": "assistant", "content": a[0]}]
    elif q:
        ms = ms[:-1]
    return a


t = time.time()
th.start()
a = ask(ms, 300, True)
d = time.time() - t
busy = False
th.join()
u = a[3] or {}
check(
    f"recall at 8 depths of {u.get('prompt_tokens')} tokens",
    all(w in a[0] for w in WORDS),
    f"{sum(w in a[0] for w in WORDS)}/8 in {d / 60:.1f} min, {a[2]:.1f} tok/s: {a[0][:300]!r}",
)
ms.append({"role": "assistant", "content": a[0]})
print("reading speed by depth:")
step = max(N // 8, 1)
for i in range(8):
    p = [m for m in marks if i * step <= m[1] <= (i + 1) * step]
    if len(p) > 1:
        print(f"  {p[0][1]:>7} - {p[-1][1]:>7}: {(p[-1][1] - p[0][1]) / max(p[-1][0] - p[0][0], 1e-3):.0f} tok/s")
print(f"{len(talks)} chats while reading:")
for k in range(3):
    v = [x for x in talks if x[1] == k]
    if v:
        print(
            f"  {CHAT[k][:24]}: {statistics.median(x[3] for x in v):.1f} tok/s (min {min(x[3] for x in v):.1f}, max {max(x[3] for x in v):.1f}, alone {base[k][2]:.1f}), first text {statistics.median(x[2] for x in v):.2f} s (max {max(x[2] for x in v):.2f})"
        )
check("chats ran until the end", not gap or (ended and talks and (mid or len(talks) < 4)), len(talks))
if talks:
    check(
        "chats do not stall", max(x[2] for x in talks) < 1, f"first text within {max(x[2] for x in talks):.2f} s"
    )  # 長い会話の KV を取る間 (25万トークンで約 2 秒) も止まらないこと
check("chats equal the ones alone", all(x[4] for x in talks), f"{sum(x[4] for x in talks)}/{len(talks)}")
if mid:
    a = mid[0]
    check(
        "a longer question does not wait for the long one",
        "白い帆船" in a[0] and a[1] < 120,
        f"{a[3] and a[3]['prompt_tokens']} tokens, first {a[1]:.1f} s, {a[0]!r}",
    )
deep("倉庫Aと倉庫Bの在庫の合計は何箱ですか?", 200, ["402"], "adding two distant numbers")
if has:
    deep(
        "このコードの DefaultMaxIdleConnsPerHost の値はいくつですか?数字だけ答えてください。",
        20,
        ["37"],
        "a changed constant",
    )
extra = notes(1, 130, "緑の羅針盤")
a = deep(extra + "新しい合言葉を答えてください。", 40, ["緑の羅針盤"], "a long addition")
deep("最初の合言葉(その1)と、一番新しい合言葉を答えてください。", 60, [WORDS[0], "緑の羅針盤"], "first and last")
x = ms[-2:]
ms = ms[:-2]
deep("合言葉その5だけを答えてください。", 40, [WORDS[4]], "edited question")
ask([{"role": "user", "content": CHAT[0]}], 20)
a = deep(
    "このコードの net/http の部分で、接続の使い回しがどう実現されているかを、日本語で3文で説明してください。",
    250,
    ["接続"],
    "explanation",
)
print(a[0])
side = []
w = threading.Timer(4, lambda: side.append(ask([{"role": "user", "content": CHAT[1]}], 128)))
w.start()  # 読んでいる途中で他の会話が始まる
a = deep(
    notes(130, 480, "金の風見鶏") + "今足した、一番新しい合言葉を答えてください。",
    40,
    ["金の風見鶏"],
    "an addition while another starts",
)
w.join()
b = side[0]
check("the other one", b[0] == base[1][0], f"first {b[1]:.2f} s, {b[2]:.1f} tok/s")
n = a[3]["total_tokens"] if a[3] else N
a = ask(ms + [{"role": "user", "content": "あ い " * (262144 - n)}], 5)
check("over the context limit is refused", a[0].startswith("400") if N > 200000 else True, a[0][:200])
over = True
time.sleep(0.1)
lo = min(rows, key=lambda r: r[2])
print(
    f"free memory: {rows[0][2]:.1f} GB at the start, lowest {lo[2]:.1f} GB at {lo[1]} tokens, {rows[-1][2]:.1f} GB at the end; can be allocated: {rows[0][3]:.1f}, lowest {min(r[3] for r in rows):.1f} GB; others used more than 1 core in {sum(r[5] > 1 for r in rows)}/{len(rows)} samples"
)
json.dump(dict(marks=[(a - T0, b) for a, b in marks], talks=talks), open(f"results/deep/{name}.json", "w"))
print("failed" if bad else "all passed", bad)
sys.exit(bool(bad))
