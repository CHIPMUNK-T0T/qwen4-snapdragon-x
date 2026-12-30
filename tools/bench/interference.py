"""長い入力を読んでいる間に、他の会話の生成がどれだけ遅くなるかを、サーバーの種類ごとに同じ負荷で測る。
使い方: interference.py <出力.jsonl> <構成> [<構成> ...]     構成: own-npu own-cpu llama llama-b256
どの構成も、起動 → 暖機 → 短い質問を単独で3種類 → 長い入力 (約8Kトークン) を送り、読み終わるまで短い質問を間を空けずに続ける"""

import ctypes, http.client, json, os, subprocess, sys, threading, time
from ctypes import wintypes as W

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PORT = 8131
M = f"{ROOT}/models/qwen4-mixA3/Qwen4-35B-A3B-mixA3.gguf"
OWN = [f"{ROOT}/build/release/qwen4.exe", M, "--serve", str(PORT)]
LL = [
    f"{ROOT}/third_party/llama.cpp-b13689-win-cpu-arm64/llama-server.exe",
    "-m",
    M,
    "-c",
    "65536",
    "-np",
    "4",
    "--port",
    str(PORT),
    "--host",
    "127.0.0.1",
    "-t",
    "8",
    "-tb",
    "12",
    "--reasoning-budget",
    "0",
    "--cache-ram",
    "1024",
]
CONF = {"own-npu": OWN, "own-cpu": OWN + ["--npu", "off"], "llama": LL, "llama-b256": LL + ["-b", "256", "-ub", "256"]}
SRC = open("C:/Program Files/Go/src/net/http/server.go", encoding="utf-8").read()[:31000]
CHAT = [
    "日本の四季の特徴を、季節ごとに1文ずつ説明してください。",
    "Write a Python function that merges two sorted lists, with a short docstring.",
    "Explain what a mutex is in three sentences.",
]
k = ctypes.windll.kernel32
k.OpenProcess.restype = W.HANDLE
k.GetCurrentProcess.restype = W.HANDLE
k.GetProcessTimes.argtypes = [W.HANDLE] + [ctypes.POINTER(W.FILETIME)] * 4
sec = lambda f: ((f.dwHighDateTime << 32) | f.dwLowDateTime) / 1e7


class Mem(ctypes.Structure):
    _fields_ = [("n", W.DWORD), ("load", W.DWORD)] + [
        (x, ctypes.c_uint64) for x in ("total", "free", "page", "commit", "v", "vf", "ext")
    ]


def mem():
    m = Mem()
    m.n = ctypes.sizeof(m)
    k.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.free / 2**30, m.commit / 2**30


def cpu(h):
    a = [W.FILETIME() for _ in range(7)]
    k.GetSystemTimes(*map(ctypes.byref, a[:3]))
    k.GetProcessTimes(W.HANDLE(h), *map(ctypes.byref, a[3:]))
    return time.time(), sec(a[1]) + sec(a[2]) - sec(a[0]), sec(a[5]) + sec(a[6])


def ask(text, n, stop=None):
    """(開始, 最初の文字, 終わり, 生成数, 本文, [(時刻, 文字数)])"""
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
    t = time.time()
    ev = []
    s = ""
    use = None
    c.request(
        "POST",
        "/v1/chat/completions",
        json.dumps(
            dict(
                model="x",
                messages=[{"role": "user", "content": text}],
                temperature=0,
                max_tokens=n,
                stream=True,
                stream_options={"include_usage": True},
            )
        ),
        {"Content-Type": "application/json"},
    )
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(r.read().decode()[:300])
    for l in r:
        l = l.decode().strip()
        if not l.startswith("data: {"):
            continue
        x = json.loads(l[6:])
        use = x.get("usage") or use
        for h in x.get("choices", []):
            d = h["delta"].get("content") or h["delta"].get("reasoning_content") or ""
            if d:
                ev.append((time.time(), len(d)))
                s += d
        if stop and stop():
            break  # 長い入力が終わったら切る
    c.close()
    return t, ev, time.time(), use, s


def rate(ev, use, end=None):
    """生成の速さ。end があれば、それより前に届いた文字の割合で数える"""
    if len(ev) < 2:
        return 0.0
    total = sum(n for _, n in ev[1:])
    tok = (use["completion_tokens"] - 1) if use else None
    e = [x for x in ev[1:] if end is None or x[0] <= end]
    if not e:
        return 0.0
    n = sum(x[1] for x in e)
    n = n * tok / total if tok else n / 3.0
    return n / max((end or e[-1][0]) - ev[0][0], 1e-3)


def run(name, out):
    log = open(f"{out}.{name}.log", "a", encoding="utf-8")
    f0 = mem()
    t0 = time.time()
    p = subprocess.Popen(CONF[name], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    try:
        while True:
            if p.poll() is not None or time.time() - t0 > 200:
                raise RuntimeError("server start failed: " + name)
            try:
                c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=2)
                c.request("GET", "/health")
                if c.getresponse().status == 200:
                    break
            except OSError:
                pass
            time.sleep(0.5)
        load = time.time() - t0
        ask("Say hi.", 16)
        [ask(x, 96) for x in CHAT]
        time.sleep(3)
        alone = []
        for x in CHAT:
            a = ask(x, 96)
            alone.append((round(rate(a[1], a[3]), 2), round(a[1][0][0] - a[0], 3), a[4]))
        time.sleep(3)
        done = [None]
        big = []

        def long():
            big.append(
                ask("次のコードを読んで、最初に定義されているエラー変数の名前を1つ答えてください。\n\n" + SRC, 24)
            )
            done[0] = big[0][1][0][0]

        a0 = cpu(int(p._handle))
        th = threading.Thread(target=long)
        th.start()
        time.sleep(1)
        talks = []
        low = [99, 99]
        i = 0
        while done[0] is None and th.is_alive():
            r = ask(CHAT[i % 3], 96, lambda: done[0] is not None)
            m = mem()
            low = [min(low[0], m[0]), min(low[1], m[1])]
            end = done[0]
            ev = r[1]
            gaps = [b[0] - a[0] for a, b in zip(ev, ev[1:]) if end is None or b[0] <= end]
            talks.append(
                dict(
                    q=i % 3,
                    first=round(ev[0][0] - r[0], 3) if ev else None,
                    tps=round(rate(ev, r[3], end), 2),
                    whole=r[3] is not None,
                    chunks=len(ev),
                    maxgap=round(max(gaps), 3) if gaps else None,
                    same=r[4] == alone[i % 3][2] if r[3] else None,
                )
            )
            i += 1
        th.join()
        a1 = cpu(int(p._handle))
        d = a1[0] - a0[0]
        b = big[0]
        row = dict(
            conf=name,
            load=round(load, 1),
            alone=[x[:2] for x in alone],
            long_tokens=b[3] and b[3]["prompt_tokens"],
            long_first=round(b[1][0][0] - b[0], 2),
            long_answer=b[4][:80],
            talks=talks,
            server_cores=round((a1[2] - a0[2]) / d, 2),
            other_cores=round(((a1[1] - a0[1]) - (a1[2] - a0[2])) / d, 2),
            free_before=[round(x, 1) for x in f0],
            lowest=[round(x, 1) for x in low],
            t=time.strftime("%H:%M:%S"),
        )
        open(out, "a", encoding="utf-8").write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"{row['t']} {name}: long {row['long_tokens']} tokens, first {row['long_first']} s | alone {[x[0] for x in alone]} | {len(talks)} chats, tps {[t['tps'] for t in talks]}, first {[t['first'] for t in talks]}, maxgap {[t['maxgap'] for t in talks]} | same {[t['same'] for t in talks]} | cores own {row['server_cores']} other {row['other_cores']} | mem {row['free_before']} low {row['lowest']}",
            flush=True,
        )
        return row["other_cores"]
    finally:
        p.terminate()
        p.wait(60)
        log.close()
        time.sleep(4)


def quiet(limit=3600):
    """他のプログラムの使うコア数が、15秒続けて 0.7 未満になるまで待つ"""
    t = time.time()
    n = 0
    me = k.GetCurrentProcess()
    while time.time() - t < limit:
        a = cpu(me)
        time.sleep(5)
        b = cpu(me)
        o = ((b[1] - a[1]) - (b[2] - a[2])) / (b[0] - a[0])
        n = n + 1 if o < 0.7 else 0
        if n >= 3:
            return True
    return False


import re

P = f"{ROOT}/results/mtp/prompts"
KEYS = ["ja1", "en1", "code"]
N = 192


def decode(name, out):
    """同じトークン列からの生成の速さ。測る前に、CPU の性能上限が戻るまでの時間を置く"""
    if name == "d-own":
        r = subprocess.run(
            [OWN[0], M, ",".join(f"{P}/{x}.tok" for x in KEYS), "-n", str(N), "--mtp-bench", "0,2"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=ROOT,
        )
        rows = re.findall(r"(\w+)\.tok draft (\d): ([\d.]+) tok/s", r.stdout)
        oth = [float(x) for x in re.findall(r"^METER.*?other\s+([\d.]+)", r.stderr, re.M)]
        res = [dict(key=a, draft=int(b), tps=float(c), other=o) for (a, b, c), o in zip(rows, oth)]
    else:
        d = int(name[-1])
        log = open(f"{out}.{name}.log", "a", encoding="utf-8")
        a = [
            LL[0],
            "-m",
            M,
            "-c",
            "4096",
            "-np",
            "1",
            "--port",
            str(PORT),
            "--host",
            "127.0.0.1",
            "-t",
            "8",
            "-tb",
            "8",
        ] + (
            [
                "-md",
                f"{ROOT}/models/qwen4-mtp/mtp-Qwen4-35B-A3B-Q4_0.gguf",
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                str(d),
            ]
            if d
            else []
        )
        p = subprocess.Popen(a, stdout=log, stderr=subprocess.STDOUT)
        res = []
        t0 = time.time()

        def comp(ids, n):
            c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
            c.request(
                "POST",
                "/completion",
                json.dumps(dict(prompt=ids, n_predict=n, temperature=0, cache_prompt=False)),
                {"Content-Type": "application/json"},
            )
            return json.loads(c.getresponse().read())

        try:
            while True:
                if p.poll() is not None or time.time() - t0 > 200:
                    raise RuntimeError("server start failed: " + name)
                try:
                    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=2)
                    c.request("GET", "/health")
                    if c.getresponse().status == 200:
                        break
                except OSError:
                    pass
                time.sleep(0.5)
            ids = {x: [int(y) for y in open(f"{P}/{x}.tok").read().split()] for x in KEYS}
            for x in KEYS:
                comp(ids[x], 48)  # 暖機 (mmap のページを読み込む)
            for x in KEYS:
                time.sleep(12)
                a0 = cpu(int(p._handle))
                r = comp(ids[x], N)
                a1 = cpu(int(p._handle))
                g = a1[0] - a0[0]
                res.append(
                    dict(
                        key=x,
                        draft=d,
                        tps=round(r["timings"]["predicted_per_second"], 2),
                        other=round(((a1[1] - a0[1]) - (a1[2] - a0[2])) / g, 2),
                    )
                )
        finally:
            p.terminate()
            p.wait(60)
            log.close()
            time.sleep(4)
    open(out, "a", encoding="utf-8").write(
        json.dumps(dict(conf=name, res=res, t=time.strftime("%H:%M:%S")), ensure_ascii=False) + "\n"
    )
    print(time.strftime("%H:%M:%S"), name, [(r["key"], r["draft"], r["tps"], r["other"]) for r in res], flush=True)
    return max([r["other"] for r in res] or [99])


if __name__ == "__main__":
    out = sys.argv[1]
    for n in sys.argv[2:]:
        for t in range(3):
            if not quiet():
                print("gave up waiting for a quiet machine")
                sys.exit(1)
            if mem()[0] < 30 or mem()[1] < 34:
                print("stop: not enough free memory", mem())
                sys.exit(1)
            try:
                o = decode(n, out) if n.startswith("d-") else run(n, out)
            except Exception as e:
                print(n, "error", repr(e)[:300], flush=True)
                break
            if (o or 0) <= 1:
                break
            print("  other programs used", o, "cores; again", flush=True)
