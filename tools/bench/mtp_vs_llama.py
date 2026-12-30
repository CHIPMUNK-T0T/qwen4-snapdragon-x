"""自作エンジンと llama.cpp (b13689) の MTP を、同じトークン列・同じモデルで比べる。言語ごとの当たりやすさと速度の比を見る。
使い方: python -I -X utf8 tools/bench/mtp_vs_llama.py run <出力.jsonl> <先読み数...>     llama.cpp 側を測る (自作側は qwen4.exe --mtp-bench)
        python -I -X utf8 tools/bench/mtp_vs_llama.py report <llama.jsonl> <自作の標準出力> <自作の標準エラー>
測定の前に、熱による CPU の性能上限が戻るまで待つ。測定後の上限が 75% 未満 (急落) か、他のプログラムが1コアを超えた回の速度は使わない (受理率は速度に関係ないので使う)"""

import ctypes, importlib.util, json, os, re, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
P = os.path.join(ROOT, "results", "mtp", "prompts")
KEYS = ["ja1", "ja2", "ja3", "ja4", "en1", "en2", "code", "math"]
N = 256


def run(out, drafts):
    os.environ.setdefault("QWEN_MODEL", os.path.join(ROOT, "models", "qwen4-mixA3", "Qwen4-35B-A3B-mixA3.gguf"))
    sp = importlib.util.spec_from_file_location("sb", os.path.join(HERE, "server_bench.py"))
    sb = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(sb)
    from ctypes import wintypes as w

    k = ctypes.windll.kernel32
    k.GetProcessTimes.argtypes = [w.HANDLE] + [ctypes.POINTER(w.FILETIME)] * 4
    v = lambda f: ((f.dwHighDateTime << 32) | f.dwLowDateTime) / 1e7

    def cpu(h):
        a = [w.FILETIME() for _ in range(7)]
        k.GetSystemTimes(*map(ctypes.byref, a[:3]))
        k.GetProcessTimes(h, *map(ctypes.byref, a[3:]))
        return time.time(), v(a[1]) + v(a[2]) - v(a[0]), v(a[5]) + v(a[6])

    class Val(ctypes.Structure):
        _fields_ = [("status", w.DWORD), ("value", ctypes.c_double)]

    pdh = ctypes.windll.pdh
    q, c = ctypes.c_void_p(), ctypes.c_void_p()
    assert pdh.PdhOpenQueryW(None, None, ctypes.byref(q)) == 0
    pdh.PdhAddEnglishCounterW.argtypes = [ctypes.c_void_p, w.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    assert (
        pdh.PdhAddEnglishCounterW(q, r"\Processor Information(_Total)\% Performance Limit", None, ctypes.byref(c)) == 0
    )

    def limit():
        pdh.PdhCollectQueryData(q)
        x = Val()
        return -1 if pdh.PdhGetFormattedCounterValue(c, 0x200, None, ctypes.byref(x)) else x.value

    def cool():
        t = time.time()
        time.sleep(4)
        while limit() < 99 and time.time() - t < 25:
            time.sleep(1)
        return limit()

    for d in drafts:
        log = open(f"{out}.d{d}.log", "w", encoding="utf-8")
        a = [
            sb.BIN,
            "-m",
            sb.MODEL,
            "-c",
            "4096",
            "-np",
            "1",
            "--port",
            str(sb.PORT),
            "-lm",
            "none",
            "-t",
            "8",
            "-tb",
            "8",
        ] + (sb.mtp(d) if d else [])
        p = subprocess.Popen(a, stdout=log, stderr=subprocess.STDOUT)
        try:
            t0 = time.time()
            while True:
                if p.poll() is not None or time.time() - t0 > 150:
                    raise RuntimeError("server start failed: " + log.name)
                try:
                    if sb.call("/health", timeout=2).get("status") == "ok":
                        break
                except OSError:
                    time.sleep(0.3)
            ask = lambda ids, n: sb.call(
                "/completion",
                {"prompt": ids, "n_predict": n, "temperature": 0, "cache_prompt": False, "return_tokens": True},
            )
            ask([248045, 846, 198], 32)  # 暖機
            for key in os.environ.get("KEYS", ",".join(KEYS)).split(","):
                ids = [int(x) for x in open(os.path.join(P, key + ".tok"))]
                before = cool()
                a = cpu(int(p._handle))
                r = ask(ids, N)
                b = cpu(int(p._handle))
                after = limit()
                t = r["timings"]
                row = {
                    "draft": d,
                    "key": key,
                    "tps": t["predicted_per_second"],
                    "n": t["predicted_n"],
                    "drafted": t.get("draft_n", 0),
                    "acc": t.get("draft_n_accepted", 0),
                    "other": round(((b[1] - a[1]) - (b[2] - a[2])) / (b[0] - a[0]), 2),
                    "before": before,
                    "after": after,
                    "tokens": r.get("tokens", []),
                }
                open(out, "a", encoding="utf-8").write(json.dumps(row) + "\n")
                print({x: y for x, y in row.items() if x != "tokens"}, flush=True)
        finally:
            p.terminate()
            p.wait(30)
            log.close()


def report(lj, so, se):
    L, S = {}, {}
    ok = lambda o, a: o <= 1 and a >= 75
    for r in map(json.loads, open(lj, encoding="utf8")):
        L.setdefault((r["key"], r["draft"]), []).append(
            (r["tps"] if ok(r["other"], r["after"]) else None, r["acc"], r["drafted"], r["n"])
        )
    rows = re.findall(
        r"([^/\\\s]+)\.tok draft (\d): ([\d.]+) tok/s, (\d+) tokens, (.*?), accepted ([\d.]+) per round, hit(.*) \[(\d+)/(\d+)\]",
        open(so, encoding="utf8").read(),
    )
    e = open(se, encoding="utf8").read()
    oth = [float(x) for x in re.findall(r"METER d\d.*?other\s+([\d.]+)", e)]
    aft = [float(x) for x in re.findall(r"LIMIT before \S+ after (\S+)", e)]
    assert len(rows) == len(oth) == len(aft)
    print("different output:", sum(r[4] != "same output" for r in rows))
    for r, o, a in zip(rows, oth, aft):
        S.setdefault((r[0], int(r[1])), []).append((float(r[2]) if ok(o, a) else None, int(r[7]), int(r[8]), int(r[3])))
    med = lambda x: statistics.median(y) if (y := [i[0] for i in x if i[0]]) else float("nan")
    f = lambda x: f"{x:5.1f}" if x == x else "    -"
    ds = sorted({d for _, d in L} & {d for _, d in S} - {0})
    G = {"日本語": KEYS[:4], "英語など": KEYS[4:]}
    for name, X in ("llama.cpp", L), ("自作", S):
        print(f"\n{name}\n  {'':6s} 先読みなし" + "".join(f" | {d}個: tok/s (比) 受理率" for d in ds))
        for k in KEYS:
            print(
                f"  {k:6s} {f(med(X[k, 0]))}     "
                + "".join(
                    f" | {f(med(X[k, d]))} (x{med(X[k, d]) / med(X[k, 0]):.2f}) {100 * X[k, d][0][1] / X[k, d][0][2]:3.0f}%"
                    for d in ds
                )
            )
        for g, ks in G.items():
            print(
                f"  {g}: "
                + " | ".join(
                    f"{d}個 速度比 x{statistics.geometric_mean([m for k in ks if (m := med(X[k, d]) / med(X[k, 0])) == m] or [float('nan')]):.2f}, 受理率 {100 * (s := sum(X[k, d][0][1] for k in ks)) / (t := sum(X[k, d][0][2] for k in ks)):.1f}% (n={t}, 標準誤差 {100 * (s / t * (1 - s / t) / t) ** 0.5:.1f})"
                    for d in ds
                )
            )


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(os.path.abspath(sys.argv[2]), [int(x) for x in sys.argv[3:]])
    else:
        report(*sys.argv[2:5])
