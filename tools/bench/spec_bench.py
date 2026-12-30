"""投機的デコードの設定を1つずつ起動して比べる。他プロセスが1コア超を使ったリクエストは測り直す。
使い方: python -I spec_bench.py <出力.jsonl> <設定> ...   設定 = t<スレッド数>[m<16進マスク>]n<MTP先読み数>  例: t8n2, t6m333n2"""

import ctypes, importlib.util, json, os, re, subprocess, sys, time
from ctypes import wintypes as w

spec = importlib.util.spec_from_file_location(
    "sb", os.path.join(os.path.dirname(os.path.abspath(__file__)), "server_bench.py")
)
sb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sb)
k32 = ctypes.windll.kernel32
k32.GetProcessTimes.argtypes = [w.HANDLE] + [ctypes.POINTER(w.FILETIME)] * 4
v = lambda f: ((f.dwHighDateTime << 32) | f.dwLowDateTime) / 1e7


def cpu(h):
    i, k, u = w.FILETIME(), w.FILETIME(), w.FILETIME()
    k32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u))
    c, e, pk, pu = (w.FILETIME() for _ in range(4))
    k32.GetProcessTimes(h, *(ctypes.byref(x) for x in (c, e, pk, pu)))
    return time.time(), v(k) + v(u) - v(i), v(pk) + v(pu)  # 壁時計, 全体のbusy, サーバーのbusy


N = 64


def wait_quiet(limit=float(os.environ.get("QUIET_WAIT_S", "45"))):
    """全体のCPU使用が5秒続けて1コア未満になるまで待つ (測定対象が動いていないときに呼ぶ)"""
    h = k32.GetCurrentProcess()
    t0 = time.time()
    ok = 0
    a = cpu(h)
    while ok < 5:
        if time.time() - t0 > limit:
            return False
        time.sleep(1)
        b = cpu(h)
        ok = ok + 1 if (b[1] - a[1]) / (b[0] - a[0]) < 1.0 else 0
        a = b
    return True


k32.GetCurrentProcess.restype = w.HANDLE
out = os.path.abspath(sys.argv[1])
for cfg in sys.argv[2:]:
    if not wait_quiet():
        print(cfg, "SKIPPED: other processes stay busy", flush=True)
        continue
    nt, mask, n = re.fullmatch(r"t(\d+)(?:m([0-9a-f]+))?n(\d)", cfg).groups()
    args = [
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
        nt,
        "-tb",
        nt,
    ]
    if mask:
        args += ["-C", "0x" + mask, "--cpu-strict", "1", "-Cb", "0x" + mask, "--cpu-strict-batch", "1"]
    if n != "0":
        args += sb.mtp(int(n))
    log = open(f"{out}.{cfg}.log", "w", encoding="utf-8")
    p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    rows = []
    bad = 0
    try:
        t0 = time.time()
        while True:
            if p.poll() is not None or time.time() - t0 > 120:
                raise RuntimeError("server start failed: " + log.name)
            try:
                if sb.call("/health", timeout=2).get("status") == "ok":
                    break
            except OSError:
                time.sleep(0.3)
        ask = lambda text, m: sb.call(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": m, "cache_prompt": False},
        )
        ask("Hello", 48)  # 暖機
        for key, text in sb.PROMPTS.items():
            for attempt in range(2):
                a = cpu(int(p._handle))
                r = ask(text, N)
                b = cpu(int(p._handle))
                t = r["timings"]
                other = ((b[1] - a[1]) - (b[2] - a[2])) / (b[0] - a[0])
                row = {
                    "cfg": cfg,
                    "prompt": key,
                    "tps": t["predicted_per_second"],
                    "n": t["predicted_n"],
                    "pp": t["prompt_per_second"],
                    "draft": t.get("draft_n", 0),
                    "acc": t.get("draft_n_accepted", 0),
                    "other_cores": round(other, 2),
                    "attempt": attempt,
                    "text": (r["choices"][0]["message"].get("reasoning_content") or "")
                    + (r["choices"][0]["message"].get("content") or ""),
                }
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if other <= 1.0:
                    break
                bad += 1
            rows.append(row)
        dirty = [r["prompt"] for r in rows if r["other_cores"] > 1.0]
        print(
            f"{cfg:10s} {sum(r['n'] for r in rows) / sum(r['n'] / r['tps'] for r in rows):5.2f} tok/s  ["
            + "  ".join(
                f"{r['prompt']} {r['tps']:.1f} acc {r['acc']}/{r['draft']} other {r['other_cores']}" for r in rows
            )
            + f"]  retries {bad}"
            + (f"  !! CONTAMINATED {dirty}" if dirty else "")
            + f"  {time.time() - t0:.0f}s",
            flush=True,
        )
    except Exception as e:
        print(cfg, "FAILED", e, flush=True)
    finally:
        p.terminate()
        p.wait(30)
        log.close()
